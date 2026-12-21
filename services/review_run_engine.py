"""Category-by-Category Complete Full-PDF background engine for Document Review.

Runs execute as independent asyncio tasks on the backend — closing the browser
window never stops a run. The COMPLETE untouched PDF is downloaded once and
uploaded ONCE to Gemini or OpenAI (with best-effort Gemini Context Caching).
Only checkpoint categories that have selected checkpoints run — strictly one
category at a time — checking both page-level and document-level checkpoints
in that category together against the full PDF.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from functools import partial
from io import BytesIO
import json
import uuid

import fitz

import db
import state
from services.ai_client import (
    UploadedPDF,
    create_pdf_cache,
    delete_pdf_cache,
    delete_uploaded_pdf,
    upload_pdf,
)
from services.drive_service import get_file_as_pdf, get_file_metadata
from services.model_catalog import normalize_settings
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
    # Legacy or single-category plain text prompt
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
    stored_settings = {**settings, "_completed_categories": []}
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
        "model_settings": stored_settings,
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
    picking up the user's latest saved AI Settings while keeping completed categories intact."""
    loop = asyncio.get_running_loop()
    run = await loop.run_in_executor(None, partial(db.fetch_run, job_id))
    if not run:
        raise LookupError("Run not found")
    if run.get("status") == "completed":
        raise ValueError("Run already completed")

    if job_id not in state._ACTIVE_JOBS:
        prev_settings = run.get("model_settings") or {}
        completed_cats = list(prev_settings.get("_completed_categories") or [])

        effective_email = user_email or run.get("checked_by") or ""
        fresh_settings = (
            await loop.run_in_executor(None, partial(get_user_ai_settings, effective_email))
            if effective_email
            else normalize_settings(prev_settings)
        )
        updated_settings = {**fresh_settings, "_completed_categories": completed_cats}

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
    cache_name: str | None = None
    try:
        run = await loop.run_in_executor(None, partial(db.fetch_run, job_id))
        if not run:
            return

        raw_model_settings = run.get("model_settings") or {}
        completed_categories: list[str] = list(raw_model_settings.get("_completed_categories") or [])
        settings = normalize_settings(raw_model_settings or {"model_id": run.get("model_id")})

        checkpoint_ids = run.get("checkpoint_ids") or []
        selected_checkpoints = [
            state.CHECKPOINT_MAP[cid] for cid in checkpoint_ids if cid in state.CHECKPOINT_MAP
        ]
        grouped_categories = group_selected_by_category(selected_checkpoints)
        all_category_names = [cat for cat, _ in grouped_categories]
        prompt_map = _deserialize_category_prompts(run.get("page_prompt"), all_category_names)

        wf_obj = next((w for w in state.WORKFLOWS if w["id"] == run.get("workflow_id")), {})
        wf_persona = wf_obj.get("persona") or None

        # Step 1: Download the COMPLETE PDF once from Google Drive
        _set_stage(job_id, "Downloading complete PDF from Google Drive…")
        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "current_stage": "Downloading complete PDF from Google Drive…",
            "updated_at": _now_iso(),
        }))
        file_data = await loop.run_in_executor(None, partial(get_file_as_pdf, token, run["drive_url"]))
        pdf_bytes = file_data["pdf_bytes"]

        # Read total page count only (zero JPEG rendering, zero PDF slicing)
        pdf_doc = fitz.open(stream=BytesIO(pdf_bytes), filetype="pdf")
        total_pages = len(pdf_doc)
        pdf_doc.close()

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

        # Step 2: Upload the COMPLETE PDF ONCE to Gemini / OpenAI Files API
        _set_stage(job_id, "Uploading complete PDF to AI…")
        pdf_handle = await loop.run_in_executor(
            None, partial(upload_pdf, pdf_bytes, settings, f"{run.get('document_name') or 'document'}.pdf")
        )
        del pdf_bytes  # Free memory immediately after upload

        # Step 3: Best-effort Gemini Context Cache when >1 call will hit the same PDF
        remaining = [
            (cat, cps) for cat, cps in grouped_categories if cat not in completed_categories
        ]
        needs_multiple_calls = len(remaining) > 1 or settings.get("enable_double_check", True)
        if needs_multiple_calls and pdf_handle.provider == "gemini":
            cache_name = await loop.run_in_executor(
                None, partial(create_pdf_cache, pdf_handle, settings)
            )

        # Step 4: Run strictly ONE selected category at a time on the COMPLETE PDF
        total_cats = len(grouped_categories)
        for idx, (cat_name, cat_checkpoints) in enumerate(grouped_categories, 1):
            if cat_name in completed_categories:
                continue

            cat_cp_ids = [cp["id"] for cp in cat_checkpoints]
            # Clear any partial findings from a previously failed attempt of THIS category only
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
                    cache_name,
                ),
            )
            raw_findings.sort(key=lambda f: (f.get("page_num") is None, f.get("page_num") or 999999))

            inserted_cat: list[dict] = []
            if raw_findings:
                rows = [_finding_row(job_id, f) for f in raw_findings]
                inserted_cat = await loop.run_in_executor(None, partial(db.insert_run_findings, rows))
                state.publish(job_id, "findings", {"findings": inserted_cat})

            # Optional Pass 2 Double-Check on this category's findings using the SAME full PDF
            if inserted_cat and settings.get("enable_double_check", True):
                dc_stage = f'Double-checking {len(inserted_cat)} "{cat_name}" findings (Pass 2)…'
                _set_stage(job_id, dc_stage)
                await loop.run_in_executor(None, partial(db.update_run, job_id, {
                    "current_stage": dc_stage,
                    "updated_at": _now_iso(),
                }))
                reviews = await loop.run_in_executor(
                    None,
                    partial(run_full_pdf_double_check, pdf_handle, inserted_cat, settings, wf_persona, cache_name),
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

            # Mark this category complete in Supabase so Retry never re-runs finished categories
            completed_categories.append(cat_name)
            all_so_far = await loop.run_in_executor(None, partial(db.fetch_run_findings, job_id))
            await loop.run_in_executor(None, partial(db.update_run, job_id, {
                "model_settings": {**settings, "_completed_categories": completed_categories},
                "total_findings": len(all_so_far),
                "valid_findings": sum(1 for f in all_so_far if f.get("review_status") == "valid"),
                "invalid_findings": sum(1 for f in all_so_far if f.get("review_status") == "invalid"),
                "updated_at": _now_iso(),
            }))

        # Step 5: Mark run completed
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
            "model_settings": {**settings, "_completed_categories": completed_categories},
            "current_stage": "Completed",
            "error_message": None,
            "updated_at": _now_iso(),
        }))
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
        if cache_name is not None:
            await loop.run_in_executor(None, partial(delete_pdf_cache, cache_name))
        if pdf_handle is not None:
            await loop.run_in_executor(None, partial(delete_uploaded_pdf, pdf_handle))
        state._ACTIVE_JOBS.discard(job_id)
        state._RUN_TASKS.pop(job_id, None)
