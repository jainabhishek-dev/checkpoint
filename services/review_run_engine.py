"""Category-by-Category Complete Full-PDF background engine for Document Review.

- Downloads the complete PDF via fast streaming httpx straight to a temp file,
  stream-uploads it once to Gemini or OpenAI, and immediately deletes the local
  temp file from Railway (zero Railway RAM/disk retained).
- Saves the remote file identifier (`_uploaded_file`) in Supabase so if a run
  fails or is cancelled, clicking Retry verifies whether the remote file is
  still active and reuses it in <1 second (skipping Drive download + AI upload).
- Deletes the remote AI file automatically as soon as the run completes.
- Runs strictly one selected checkpoint category at a time on the complete PDF.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from functools import partial
import json
import os
import uuid

import fitz

import db
import state
from services.ai_client import (
    UploadedPDF,
    delete_remote_pdf_by_ref,
    delete_uploaded_pdf,
    reuse_uploaded_pdf,
    upload_pdf_from_path,
)
from services.drive_service import download_file_to_path, get_file_metadata
from services.model_catalog import get_model_spec, normalize_settings
from services.review_ai import (
    build_full_review_prompt,
    run_full_pdf_check,
    run_full_pdf_double_check,
)

MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_user_ai_settings(email: str) -> dict:
    try:
        raw = db.fetch_user_settings(email)
    except Exception as exc:
        print(f"[settings] Could not read checkpoint_user_settings for {email}: {exc}")
        raw = None
    return normalize_settings(raw)


def _set_stage(job_id: str, stage: str) -> None:
    state.set_task_stage(job_id, stage)
    state.publish(job_id, "stage", {"stage": stage})


def _safe_unlink(path: str | None) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _pack_stored_settings(
    settings: dict,
    completed_categories: list[str],
    uploaded_file: dict | None,
) -> dict:
    packed = {**settings, "_completed_categories": completed_categories}
    if uploaded_file:
        packed["_uploaded_file"] = uploaded_file
    return packed


def group_selected_by_category(selected_checkpoints: list[dict]) -> list[tuple[str, list[dict]]]:
    """Group ONLY the selected checkpoints by category, preserving checkpoint sort_order.
    Unselected categories never appear here and never trigger AI calls."""
    ordered = sorted(selected_checkpoints, key=lambda cp: cp.get("sort_order", 0))
    grouped: dict[str, list[dict]] = {}
    for cp in ordered:
        cat = (cp.get("category") or "General").strip() or "General"
        grouped.setdefault(cat, []).append(cp)
    return list(grouped.items())


def _serialize_category_prompts(category_prompts: dict[str, str]) -> str:
    if len(category_prompts) == 1:
        return next(iter(category_prompts.values()))
    return json.dumps({"__category_prompts__": category_prompts}, ensure_ascii=False)


def _deserialize_category_prompts(raw: str | None, categories: list[str]) -> dict[str, str]:
    if not raw:
        return {}
    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict) and isinstance(parsed.get("__category_prompts__"), dict):
                return {str(k): str(v) for k, v in parsed["__category_prompts__"].items()}
        except json.JSONDecodeError:
            pass
    if len(categories) == 1:
        return {categories[0]: stripped}
    return {}


async def create_run(
    token: dict,
    checked_by: str,
    drive_url: str,
    workflow: dict,
    selected_checkpoints: list[dict],
    custom_prompt: str | None = None,
    category_prompts: dict[str, str] | None = None,
) -> dict:
    """Validate Drive metadata, insert the run row, and launch background processing."""
    loop = asyncio.get_running_loop()
    file_data = await loop.run_in_executor(None, partial(get_file_metadata, token, drive_url))

    size_bytes = file_data.get("size_bytes")
    if size_bytes is not None and size_bytes > MAX_FILE_SIZE_BYTES:
        size_mb = size_bytes / (1024 * 1024)
        raise ValueError(
            f"'{file_data['title']}' is {size_mb:.0f} MB, which exceeds the 100 MB limit. "
            "Please split it into smaller sections and run each separately."
        )

    settings = await loop.run_in_executor(None, partial(get_user_ai_settings, checked_by))
    wf_persona = workflow.get("persona") or None
    grouped = group_selected_by_category(selected_checkpoints)

    resolved_prompts: dict[str, str] = {}
    for cat_name, cps in grouped:
        edited = (category_prompts or {}).get(cat_name)
        if not edited and len(grouped) == 1 and custom_prompt:
            edited = custom_prompt
        resolved_prompts[cat_name] = (
            edited.strip()
            if (edited and edited.strip())
            else build_full_review_prompt(cps, persona=wf_persona, category_name=cat_name)
        )

    job_id = uuid.uuid4().hex
    now = _now_iso()
    run_row = {
        "id": job_id,
        "workflow_id": workflow.get("id", ""),
        "workflow_name": workflow.get("name", ""),
        "checked_by": checked_by,
        "document_name": file_data["title"],
        "drive_url": drive_url,
        "file_type": file_data["file_type"],
        "drive_folder_id": None,
        "checkpoint_ids": [cp["id"] for cp in selected_checkpoints],
        "total_pages": 0,
        "total_findings": 0,
        "valid_findings": 0,
        "invalid_findings": 0,
        "page_prompt": _serialize_category_prompts(resolved_prompts),
        "doc_prompt": None,
        "status": "processing",
        "last_successful_page": None,
        "doc_check_done": False,
        "error_message": None,
        "model_id": settings["model_id"],
        "model_settings": _pack_stored_settings(settings, [], None),
        "current_stage": "Queued",
        "updated_at": now,
    }
    await loop.run_in_executor(None, partial(db.insert_run, run_row))
    start_run_task(
        job_id,
        token,
        document_name=file_data["title"],
        workflow_name=workflow.get("name", ""),
        checked_by=checked_by,
        model_id=settings["model_id"],
    )
    return {"job_id": job_id, "title": file_data["title"], "model_id": settings["model_id"]}


async def resume_run(job_id: str, token: dict, user_email: str | None = None) -> dict:
    """Resume a failed/cancelled/stalled review run from the first unfinished category,
    picking up the user's latest saved AI Settings while preserving both
    `_completed_categories` and `_uploaded_file` for instant Retry."""
    loop = asyncio.get_running_loop()
    run = await loop.run_in_executor(None, partial(db.fetch_run, job_id))
    if not run:
        raise LookupError("Run not found")
    if run.get("status") == "completed":
        raise ValueError("Run already completed")

    if job_id not in state._ACTIVE_JOBS:
        prev_settings = run.get("model_settings") or {}
        completed_cats = list(prev_settings.get("_completed_categories") or [])
        uploaded_file = prev_settings.get("_uploaded_file")

        effective_email = user_email or run.get("checked_by") or ""
        fresh_settings = (
            await loop.run_in_executor(None, partial(get_user_ai_settings, effective_email))
            if effective_email
            else normalize_settings(prev_settings)
        )
        updated_settings = _pack_stored_settings(fresh_settings, completed_cats, uploaded_file)

        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "status": "processing",
            "error_message": None,
            "model_id": fresh_settings["model_id"],
            "model_settings": updated_settings,
            "current_stage": "Restarting…",
            "updated_at": _now_iso(),
        }))
        start_run_task(
            job_id,
            token,
            document_name=run.get("document_name") or "Untitled",
            workflow_name=run.get("workflow_name") or "",
            checked_by=run.get("checked_by") or "",
            model_id=fresh_settings["model_id"],
        )
    return {"job_id": job_id}


def start_run_task(
    job_id: str,
    token: dict,
    *,
    document_name: str,
    workflow_name: str,
    checked_by: str,
    model_id: str,
) -> None:
    if job_id in state._ACTIVE_JOBS:
        return
    state._ACTIVE_JOBS.add(job_id)
    task = asyncio.create_task(process_run(job_id, token))
    state.register_task(
        job_id,
        task,
        job_type="review",
        document_name=document_name,
        workflow_name=workflow_name,
        checked_by=checked_by,
        started_at=_now_iso(),
        model_id=model_id,
        current_stage="Queued",
    )


def _finding_row(run_id: str, f: dict) -> dict:
    page_num = f.get("page_num")
    if isinstance(page_num, str) and page_num.isdigit():
        page_num = int(page_num)
    elif not isinstance(page_num, int) or page_num <= 0:
        page_num = None
    location = (f.get("location") or "").strip() or (f"Page {page_num}" if page_num else "Document")
    return {
        "run_id": run_id,
        "page_num": page_num,
        "checkpoint_id": f.get("checkpoint_id"),
        "quote": f.get("quote") or "",
        "location": location,
        "issue": f.get("issue") or "",
        "suggestion": f.get("suggestion") or "",
        "review_status": None,
        "review_comment": None,
    }


async def process_run(job_id: str, token: dict) -> None:
    """Process a complete Full-PDF review run strictly one selected category at a time."""
    loop = asyncio.get_running_loop()
    pdf_handle: UploadedPDF | None = None
    succeeded = False
    try:
        run = await loop.run_in_executor(None, partial(db.fetch_run, job_id))
        if not run:
            return

        raw_model_settings = run.get("model_settings") or {}
        completed_categories: list[str] = list(raw_model_settings.get("_completed_categories") or [])
        saved_file: dict | None = raw_model_settings.get("_uploaded_file")
        settings = normalize_settings(raw_model_settings or {"model_id": run.get("model_id")})
        active_provider = get_model_spec(settings["model_id"])["provider"]

        checkpoint_ids = run.get("checkpoint_ids") or []
        selected_checkpoints = [
            state.CHECKPOINT_MAP[cid] for cid in checkpoint_ids if cid in state.CHECKPOINT_MAP
        ]
        grouped_categories = group_selected_by_category(selected_checkpoints)
        all_category_names = [cat for cat, _ in grouped_categories]
        prompt_map = _deserialize_category_prompts(run.get("page_prompt"), all_category_names)

        wf_obj = next((w for w in state.WORKFLOWS if w["id"] == run.get("workflow_id")), {})
        wf_persona = wf_obj.get("persona") or None

        total_pages = run.get("total_pages") or 0
        uploaded_file_meta: dict | None = None

        # Step 1: Instant Retry — check if previously uploaded remote file is still active
        if isinstance(saved_file, dict) and saved_file.get("name"):
            if saved_file.get("provider") == active_provider:
                _set_stage(job_id, "Checking previously uploaded PDF…")
                reused = await loop.run_in_executor(
                    None, partial(reuse_uploaded_pdf, active_provider, saved_file["name"])
                )
                if reused is not None:
                    pdf_handle = reused
                    uploaded_file_meta = {"provider": reused.provider, "name": reused.name}
                    _set_stage(job_id, "Reusing already-uploaded PDF…")
                    state.publish(job_id, "start", {
                        "total_pages": total_pages,
                        "title": run.get("document_name", ""),
                        "model_id": settings["model_id"],
                        "model_settings": settings,
                    })
            else:
                # User switched provider (e.g. Gemini <-> OpenAI) before Retry: clean up old remote file
                await loop.run_in_executor(
                    None,
                    partial(delete_remote_pdf_by_ref, saved_file.get("provider", ""), saved_file["name"]),
                )

        # Step 2: Otherwise stream-download via httpx -> stream-upload to AI -> immediately delete local file
        if pdf_handle is None:
            tmp_pdf_path: str | None = None
            try:
                _set_stage(job_id, "Downloading complete PDF from Google Drive…")
                await loop.run_in_executor(None, partial(db.update_run, job_id, {
                    "current_stage": "Downloading complete PDF from Google Drive…",
                    "updated_at": _now_iso(),
                }))
                downloaded = await loop.run_in_executor(
                    None, partial(download_file_to_path, token, run["drive_url"])
                )
                tmp_pdf_path = downloaded["path"]

                pdf_doc = fitz.open(tmp_pdf_path)
                total_pages = len(pdf_doc)
                pdf_doc.close()

                _set_stage(job_id, "Uploading complete PDF to AI…")
                await loop.run_in_executor(None, partial(db.update_run, job_id, {
                    "total_pages": total_pages,
                    "current_stage": "Uploading complete PDF to AI…",
                    "updated_at": _now_iso(),
                }))
                state.publish(job_id, "start", {
                    "total_pages": total_pages,
                    "title": run.get("document_name", ""),
                    "model_id": settings["model_id"],
                    "model_settings": settings,
                })

                pdf_handle = await loop.run_in_executor(
                    None,
                    partial(
                        upload_pdf_from_path,
                        tmp_pdf_path,
                        settings,
                        f"{run.get('document_name') or 'document'}.pdf",
                    ),
                )
            finally:
                # Immediately delete local temp file from Railway (zero RAM/disk kept)
                _safe_unlink(tmp_pdf_path)

            uploaded_file_meta = {"provider": pdf_handle.provider, "name": pdf_handle.name}
            await loop.run_in_executor(None, partial(db.update_run, job_id, {
                "model_settings": _pack_stored_settings(settings, completed_categories, uploaded_file_meta),
                "updated_at": _now_iso(),
            }))

        # Step 3: Run strictly ONE selected category at a time on the COMPLETE PDF
        total_cats = len(grouped_categories)
        for idx, (cat_name, cat_checkpoints) in enumerate(grouped_categories, 1):
            if cat_name in completed_categories:
                continue

            cat_cp_ids = [cp["id"] for cp in cat_checkpoints]
            await loop.run_in_executor(
                None, partial(db.delete_run_findings_by_checkpoints, job_id, cat_cp_ids)
            )

            review_stage = (
                f'Reviewing "{cat_name}" ({idx}/{total_cats}) across full PDF…'
                if total_cats > 1
                else f'Reviewing "{cat_name}" across full PDF…'
            )
            _set_stage(job_id, review_stage)
            await loop.run_in_executor(None, partial(db.update_run, job_id, {
                "current_stage": review_stage,
                "updated_at": _now_iso(),
            }))

            raw_findings = await loop.run_in_executor(
                None,
                partial(
                    run_full_pdf_check,
                    pdf_handle,
                    cat_checkpoints,
                    settings,
                    prompt_map.get(cat_name),
                    wf_persona,
                    cat_name,
                ),
            )
            raw_findings.sort(key=lambda f: (f.get("page_num") is None, f.get("page_num") or 999999))

            inserted_cat: list[dict] = []
            if raw_findings:
                rows = [_finding_row(job_id, f) for f in raw_findings]
                inserted_cat = await loop.run_in_executor(None, partial(db.insert_run_findings, rows))
                state.publish(job_id, "findings", {"findings": inserted_cat})

            if inserted_cat and settings.get("enable_double_check", True):
                dc_stage = f'Double-checking {len(inserted_cat)} "{cat_name}" findings (Pass 2)…'
                _set_stage(job_id, dc_stage)
                await loop.run_in_executor(None, partial(db.update_run, job_id, {
                    "current_stage": dc_stage,
                    "updated_at": _now_iso(),
                }))
                reviews = await loop.run_in_executor(
                    None,
                    partial(run_full_pdf_double_check, pdf_handle, inserted_cat, settings, wf_persona),
                )
                review_map = {r["finding_id"]: r for r in reviews}
                for f in inserted_cat:
                    rev = review_map.get(f["id"])
                    if rev:
                        f["review_status"] = rev["verdict"]
                        f["review_comment"] = rev["reason"]
                        await loop.run_in_executor(
                            None,
                            partial(db.update_finding_review, str(f["id"]), rev["verdict"], rev["reason"]),
                        )
                state.publish(job_id, "reviews", {"reviews": reviews})

            completed_categories.append(cat_name)
            all_so_far = await loop.run_in_executor(None, partial(db.fetch_run_findings, job_id))
            await loop.run_in_executor(None, partial(db.update_run, job_id, {
                "model_settings": _pack_stored_settings(settings, completed_categories, uploaded_file_meta),
                "total_findings": len(all_so_far),
                "valid_findings": sum(1 for f in all_so_far if f.get("review_status") == "valid"),
                "invalid_findings": sum(1 for f in all_so_far if f.get("review_status") == "invalid"),
                "updated_at": _now_iso(),
            }))

        # Step 4: Mark completed & clear _uploaded_file (remote file deleted in finally)
        all_findings = await loop.run_in_executor(None, partial(db.fetch_run_findings, job_id))
        total_findings = len(all_findings)
        valid = sum(1 for f in all_findings if f.get("review_status") == "valid")
        invalid = sum(1 for f in all_findings if f.get("review_status") == "invalid")
        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "status": "completed",
            "last_successful_page": total_pages,
            "doc_check_done": True,
            "total_findings": total_findings,
            "valid_findings": valid,
            "invalid_findings": invalid,
            "model_settings": _pack_stored_settings(settings, completed_categories, None),
            "current_stage": "Completed",
            "error_message": None,
            "updated_at": _now_iso(),
        }))
        succeeded = True
        state.publish(job_id, "all_done", {
            "total_findings": total_findings,
            "valid_findings": valid,
            "invalid_findings": invalid,
        })

    except asyncio.CancelledError:
        try:
            await loop.run_in_executor(None, partial(db.update_run, job_id, {
                "status": "cancelled",
                "current_stage": "Cancelled",
                "error_message": "Cancelled by admin",
                "updated_at": _now_iso(),
            }))
            state.publish(job_id, "error", {"message": "Cancelled by admin"})
        except Exception:
            pass
        raise
    except Exception as exc:
        try:
            await loop.run_in_executor(None, partial(db.update_run, job_id, {
                "status": "failed",
                "current_stage": "Failed",
                "error_message": str(exc),
                "updated_at": _now_iso(),
            }))
        except Exception:
            pass
        state.publish(job_id, "error", {"message": str(exc)})
    finally:
        # Only delete remote AI file once completed; keep it alive on fail/cancel for instant Retry
        if succeeded and pdf_handle is not None:
            await loop.run_in_executor(None, partial(delete_uploaded_pdf, pdf_handle))
        state._ACTIVE_JOBS.discard(job_id)
        state._RUN_TASKS.pop(job_id, None)
