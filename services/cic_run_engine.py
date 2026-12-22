"""Full-PDF background engine for the CIC (Comment Incorporation Check) workflow.

Runs independently in the background — closing the browser tab never stops it.
Downloads Original + Revised PDFs once, uploads both full PDFs once to the
user's selected AI provider (Gemini or OpenAI), evaluates all unresolved
comments across both complete PDFs (handling content shifted across pages),
and persists results directly to Supabase for tabular display.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from functools import partial
import os
import re
import uuid

import fitz

import db
import state
from services.ai_client import UploadedPDF, delete_uploaded_pdf, upload_pdf_from_path
from services.cic_ai import run_full_cic_check
from services.drive_service import (
    download_file_to_path,
    extract_pdf_annotations_from_path,
    fetch_drive_comments_with_pages,
    get_file_metadata,
)
from services.model_catalog import normalize_settings
from services.review_run_engine import MAX_FILE_SIZE_BYTES, get_user_ai_settings

_CIC_BATCH_SIZE = 40


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_stage(job_id: str, stage: str) -> None:
    state.set_task_stage(job_id, stage)
    state.publish(job_id, "cic_stage", {"stage": stage})


async def create_cic_run(
    token: dict,
    checked_by: str,
    workflow: dict,
    commented_url: str,
    revised_url: str,
) -> dict:
    """Validate CIC files (metadata only — no double download), fetch comments,
    insert the cic_runs row, and launch background processing."""
    loop = asyncio.get_running_loop()

    f1_meta = await loop.run_in_executor(None, partial(get_file_metadata, token, commented_url))
    f2_meta = await loop.run_in_executor(None, partial(get_file_metadata, token, revised_url))

    if f1_meta["file_type"] != "pdf":
        raise ValueError("Commented file must be a PDF.")
    if f2_meta["file_type"] != "pdf":
        raise ValueError("Revised file must be a PDF.")

    for label, meta in (("Commented file", f1_meta), ("Revised file", f2_meta)):
        sz = meta.get("size_bytes")
        if sz is not None and sz > MAX_FILE_SIZE_BYTES:
            raise ValueError(f"{label} '{meta['title']}' is {sz / (1024 * 1024):.0f} MB (over 100 MB limit).")

    comments = await loop.run_in_executor(
        None, partial(fetch_drive_comments_with_pages, token, f1_meta["file_id"])
    )
    if not comments:
        raise ValueError("No unresolved comments found on the commented file.")

    settings = await loop.run_in_executor(None, partial(get_user_ai_settings, checked_by))
    job_id = uuid.uuid4().hex
    now = _now_iso()

    await loop.run_in_executor(None, partial(db.insert_cic_run, {
        "id": job_id,
        "workflow_id": workflow.get("id", ""),
        "workflow_name": workflow.get("name", ""),
        "checked_by": checked_by,
        "commented_file_name": f1_meta["title"],
        "commented_drive_url": commented_url,
        "revised_file_name": f2_meta["title"],
        "revised_drive_url": revised_url,
        "drive_folder_id": None,
        "total_pages": 0,
        "total_comments": len(comments),
        "fixed_count": 0,
        "not_fixed_count": 0,
        "not_sure_count": 0,
        "status": "processing",
        "error_message": None,
        "model_id": settings["model_id"],
        "model_settings": settings,
        "current_stage": "Queued",
        "updated_at": now,
    }))

    start_cic_task(
        job_id,
        token,
        comments=comments,
        document_name=f"{f1_meta['title']} vs {f2_meta['title']}",
        workflow_name=workflow.get("name", ""),
        checked_by=checked_by,
        model_id=settings["model_id"],
    )

    return {
        "job_id": job_id,
        "commented_title": f1_meta["title"],
        "revised_title": f2_meta["title"],
        "total_comments": len(comments),
        "model_id": settings["model_id"],
    }


def start_cic_task(
    job_id: str,
    token: dict,
    *,
    comments: list[dict],
    document_name: str,
    workflow_name: str,
    checked_by: str,
    model_id: str,
) -> None:
    if job_id in state._ACTIVE_JOBS:
        return
    state._ACTIVE_JOBS.add(job_id)
    task = asyncio.create_task(process_cic_run(job_id, token, comments))
    state.register_task(
        job_id,
        task,
        job_type="cic",
        document_name=document_name,
        workflow_name=workflow_name,
        checked_by=checked_by,
        started_at=_now_iso(),
        model_id=model_id,
        current_stage="Queued",
    )


async def process_cic_run(job_id: str, token: dict, comments: list[dict]) -> None:
    loop = asyncio.get_running_loop()
    orig_handle: UploadedPDF | None = None
    rev_handle: UploadedPDF | None = None
    try:
        run = await loop.run_in_executor(None, partial(db.fetch_cic_run, job_id))
        if not run:
            return

        settings = normalize_settings(run.get("model_settings") or {"model_id": run.get("model_id")})
        await loop.run_in_executor(None, partial(db.delete_cic_comments, job_id))

        # Step 1 & 2: Stream-download both PDFs via httpx, extract page hints, stream-upload, delete local temp files
        f1_path: str | None = None
        f2_path: str | None = None
        try:
            _set_stage(job_id, "Downloading original and revised PDFs…")
            await loop.run_in_executor(None, partial(db.update_cic_run, job_id, {
                "current_stage": "Downloading original and revised PDFs…",
                "updated_at": _now_iso(),
            }))
            f1_dl = await loop.run_in_executor(None, partial(download_file_to_path, token, run["commented_drive_url"]))
            f1_path = f1_dl["path"]
            f2_dl = await loop.run_in_executor(None, partial(download_file_to_path, token, run["revised_drive_url"]))
            f2_path = f2_dl["path"]

            try:
                fitz_annots = await loop.run_in_executor(None, partial(extract_pdf_annotations_from_path, f1_path))
                if fitz_annots:
                    def _norm(s: str) -> str:
                        return re.sub(r"\s+", " ", (s or "").strip())

                    unmatched = list(fitz_annots)
                    for c in comments:
                        if c.get("page_num") is not None:
                            continue
                        key = _norm(c.get("content", ""))
                        if not key:
                            continue
                        for idx, annot in enumerate(unmatched):
                            if _norm(annot["content"]) == key:
                                c["page_num"] = annot["page_num"]
                                unmatched.pop(idx)
                                break
            except Exception as exc:
                print(f"[cic] Annotation page-hint extraction failed for {job_id}: {exc}")

            d1 = fitz.open(f1_path)
            d2 = fitz.open(f2_path)
            total_pages = max(len(d1), len(d2))
            d1.close()
            d2.close()

            state.publish(job_id, "cic_start", {
                "total_comments": len(comments),
                "total_pages": total_pages,
                "commented_title": run.get("commented_file_name") or "",
                "revised_title": run.get("revised_file_name") or "",
                "model_id": settings["model_id"],
                "model_settings": settings,
            })

            _set_stage(job_id, "Uploading both full PDFs to AI…")
            await loop.run_in_executor(None, partial(db.update_cic_run, job_id, {
                "total_pages": total_pages,
                "current_stage": "Uploading both full PDFs to AI…",
                "updated_at": _now_iso(),
            }))
            orig_handle = await loop.run_in_executor(
                None, partial(upload_pdf_from_path, f1_path, settings, f"original_{run.get('commented_file_name') or 'doc'}.pdf")
            )
            rev_handle = await loop.run_in_executor(
                None, partial(upload_pdf_from_path, f2_path, settings, f"revised_{run.get('revised_file_name') or 'doc'}.pdf")
            )
        finally:
            for p in (f1_path, f2_path):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

        # Step 3: Evaluate comments across both complete PDFs (batched if > 40 comments)
        comment_by_id = {c["id"]: c for c in comments}
        verdicts_by_id: dict[str, dict] = {}
        total_batches = max(1, (len(comments) + _CIC_BATCH_SIZE - 1) // _CIC_BATCH_SIZE)

        for batch_idx in range(total_batches):
            chunk = comments[batch_idx * _CIC_BATCH_SIZE : (batch_idx + 1) * _CIC_BATCH_SIZE]
            stage_msg = (
                f"Checking comments against revised PDF (batch {batch_idx + 1}/{total_batches})…"
                if total_batches > 1
                else f"Checking {len(comments)} comments against revised full PDF…"
            )
            _set_stage(job_id, stage_msg)
            await loop.run_in_executor(None, partial(db.update_cic_run, job_id, {
                "current_stage": stage_msg,
                "updated_at": _now_iso(),
            }))
            batch_results = await loop.run_in_executor(
                None, partial(run_full_cic_check, orig_handle, rev_handle, chunk, settings)
            )
            for item in batch_results:
                verdicts_by_id[item["comment_id"]] = item

        # Assemble final rows in original order
        comment_rows: list[dict] = []
        for c in comments:
            cid = c["id"]
            res = verdicts_by_id.get(cid)
            verdict = res["verdict"] if res and res.get("verdict") in ("fixed", "not_fixed", "not_sure") else "not_sure"
            reason = (res.get("reason") or "") if res else "No verdict returned by AI."
            page_resolved = res.get("page_resolved") if res else None
            comment_rows.append({
                "run_id": job_id,
                "comment_id": cid,
                "author": c.get("author", ""),
                "content": c.get("content", ""),
                "verdict": verdict,
                "reason": reason,
                "page_resolved": page_resolved,
                "original_page": c.get("page_num"),
            })

        if comment_rows:
            await loop.run_in_executor(None, partial(db.insert_cic_comments, comment_rows))

        fixed_count = sum(1 for r in comment_rows if r["verdict"] == "fixed")
        not_fixed_count = sum(1 for r in comment_rows if r["verdict"] == "not_fixed")
        not_sure_count = sum(1 for r in comment_rows if r["verdict"] == "not_sure")

        await loop.run_in_executor(None, partial(db.update_cic_run, job_id, {
            "status": "completed",
            "total_pages": total_pages,
            "total_comments": len(comment_rows),
            "fixed_count": fixed_count,
            "not_fixed_count": not_fixed_count,
            "not_sure_count": not_sure_count,
            "current_stage": "Completed",
            "error_message": None,
            "updated_at": _now_iso(),
        }))

        state.publish(job_id, "cic_verdicts", {"comments": comment_rows})
        state.publish(job_id, "cic_done", {
            "run_id": job_id,
            "total_comments": len(comment_rows),
            "fixed": fixed_count,
            "not_fixed": not_fixed_count,
            "not_sure": not_sure_count,
        })

    except asyncio.CancelledError:
        try:
            await loop.run_in_executor(None, partial(db.update_cic_run, job_id, {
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
            await loop.run_in_executor(None, partial(db.update_cic_run, job_id, {
                "status": "failed",
                "current_stage": "Failed",
                "error_message": str(exc),
                "updated_at": _now_iso(),
            }))
        except Exception:
            pass
        state.publish(job_id, "error", {"message": str(exc)})
    finally:
        for h in (orig_handle, rev_handle):
            if h is not None:
                await loop.run_in_executor(None, partial(delete_uploaded_pdf, h))
        state._ACTIVE_JOBS.discard(job_id)
        state._RUN_TASKS.pop(job_id, None)
