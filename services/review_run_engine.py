"""Full-PDF background engine for the Document Review workflow.

Runs execute as independent asyncio tasks on the backend — closing the browser
window never stops a run. The full PDF is downloaded once, uploaded once to
the user's chosen AI provider (Gemini or OpenAI), reviewed in one structured
full-document pass (plus optional Pass 2 double-check), and saved directly to
Supabase as tabular findings (no page-by-page JPEG splitting or Drive uploads).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from functools import partial
from io import BytesIO
import uuid

import fitz

import db
import state
from services.ai_client import UploadedPDF, delete_uploaded_pdf, upload_pdf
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


async def create_run(
    token: dict,
    checked_by: str,
    drive_url: str,
    workflow: dict,
    selected_checkpoints: list[dict],
    custom_prompt: str | None = None,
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
    prompt_text = (custom_prompt or "").strip() or build_full_review_prompt(selected_checkpoints, persona=wf_persona)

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
        "page_prompt": prompt_text,
        "doc_prompt": None,
        "status": "processing",
        "last_successful_page": None,
        "doc_check_done": False,
        "error_message": None,
        "model_id": settings["model_id"],
        "model_settings": settings,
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


async def resume_run(job_id: str, token: dict) -> dict:
    """Restart a failed, cancelled, or stalled full-PDF review run cleanly."""
    loop = asyncio.get_running_loop()
    run = await loop.run_in_executor(None, partial(db.fetch_run, job_id))
    if not run:
        raise LookupError("Run not found")
    if run.get("status") == "completed":
        raise ValueError("Run already completed")

    if job_id not in state._ACTIVE_JOBS:
        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "status": "processing",
            "error_message": None,
            "current_stage": "Restarting…",
            "updated_at": _now_iso(),
        }))
        start_run_task(
            job_id,
            token,
            document_name=run.get("document_name") or "Untitled",
            workflow_name=run.get("workflow_name") or "",
            checked_by=run.get("checked_by") or "",
            model_id=run.get("model_id") or "",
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
    """Process a full-PDF review run in the background, saving results to Supabase."""
    loop = asyncio.get_running_loop()
    pdf_handle: UploadedPDF | None = None
    try:
        run = await loop.run_in_executor(None, partial(db.fetch_run, job_id))
        if not run:
            return

        settings = normalize_settings(run.get("model_settings") or {"model_id": run.get("model_id")})
        checkpoint_ids = run.get("checkpoint_ids") or []
        selected_checkpoints = [
            state.CHECKPOINT_MAP[cid] for cid in checkpoint_ids if cid in state.CHECKPOINT_MAP
        ]
        wf_obj = next((w for w in state.WORKFLOWS if w["id"] == run.get("workflow_id")), {})
        wf_persona = wf_obj.get("persona") or None

        # Clear any partial findings if this is a retry
        await loop.run_in_executor(None, partial(db.delete_all_run_findings, job_id))

        # Step 1: Download full PDF from Drive once
        _set_stage(job_id, "Downloading PDF from Google Drive…")
        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "current_stage": "Downloading PDF from Google Drive…",
            "updated_at": _now_iso(),
        }))
        file_data = await loop.run_in_executor(None, partial(get_file_as_pdf, token, run["drive_url"]))
        pdf_bytes = file_data["pdf_bytes"]

        # Read page count only (zero JPEG rendering)
        pdf_doc = fitz.open(stream=BytesIO(pdf_bytes), filetype="pdf")
        total_pages = len(pdf_doc)
        pdf_doc.close()

        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "total_pages": total_pages,
            "current_stage": "Uploading full PDF to AI…",
            "updated_at": _now_iso(),
        }))
        state.publish(job_id, "start", {
            "total_pages": total_pages,
            "title": run.get("document_name", ""),
            "model_id": settings["model_id"],
            "model_settings": settings,
        })

        # Step 2: Upload full PDF once to Gemini / OpenAI Files API
        _set_stage(job_id, "Uploading full PDF to AI…")
        pdf_handle = await loop.run_in_executor(
            None, partial(upload_pdf, pdf_bytes, settings, f"{run.get('document_name') or 'document'}.pdf")
        )
        del pdf_bytes  # Free memory immediately after upload

        # Step 3: Full-PDF review pass
        _set_stage(job_id, "Reviewing full PDF document…")
        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "current_stage": "Reviewing full PDF document…",
            "updated_at": _now_iso(),
        }))

        raw_findings = await loop.run_in_executor(
            None,
            partial(
                run_full_pdf_check,
                pdf_handle,
                selected_checkpoints,
                settings,
                run.get("page_prompt") or None,
                wf_persona,
            ),
        )

        # Sort findings by page_num ascending (None/document-wide last)
        raw_findings.sort(key=lambda f: (f.get("page_num") is None, f.get("page_num") or 999999))

        inserted_findings: list[dict] = []
        if raw_findings:
            rows = [_finding_row(job_id, f) for f in raw_findings]
            inserted_findings = await loop.run_in_executor(None, partial(db.insert_run_findings, rows))

        state.publish(job_id, "findings", {"findings": inserted_findings})

        # Step 4: Optional Pass 2 Double-Check (reuses the same uploaded PDF handle)
        if inserted_findings and settings.get("enable_double_check", True):
            _set_stage(job_id, f"Double-checking {len(inserted_findings)} findings (Pass 2)…")
            await loop.run_in_executor(None, partial(db.update_run, job_id, {
                "current_stage": f"Double-checking {len(inserted_findings)} findings (Pass 2)…",
                "updated_at": _now_iso(),
            }))
            reviews = await loop.run_in_executor(
                None,
                partial(run_full_pdf_double_check, pdf_handle, inserted_findings, settings, wf_persona),
            )
            review_map = {r["finding_id"]: r for r in reviews}
            for f in inserted_findings:
                rev = review_map.get(f["id"])
                if rev:
                    f["review_status"] = rev["verdict"]
                    f["review_comment"] = rev["reason"]
                    await loop.run_in_executor(
                        None,
                        partial(db.update_finding_review, str(f["id"]), rev["verdict"], rev["reason"]),
                    )
            state.publish(job_id, "reviews", {"reviews": reviews})

        # Step 5: Mark completed
        total_findings = len(inserted_findings)
        valid = sum(1 for f in inserted_findings if f.get("review_status") == "valid")
        invalid = sum(1 for f in inserted_findings if f.get("review_status") == "invalid")
        await loop.run_in_executor(None, partial(db.update_run, job_id, {
            "status": "completed",
            "last_successful_page": total_pages,
            "doc_check_done": True,
            "total_findings": total_findings,
            "valid_findings": valid,
            "invalid_findings": invalid,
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
        if pdf_handle is not None:
            await loop.run_in_executor(None, partial(delete_uploaded_pdf, pdf_handle))
        state._ACTIVE_JOBS.discard(job_id)
        state._RUN_TASKS.pop(job_id, None)
