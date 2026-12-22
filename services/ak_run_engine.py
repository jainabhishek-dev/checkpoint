"""Full-PDF background engine for the AK (Answer Key) Review workflow.

Runs independently in the background — closing the browser tab never stops it.
Uploads Chapter PDF and Answer Key PDF ONCE via the active provider's Files API
(eliminating 25-40x redundant base64 PDF uploads), persists per-exercise
question results to Supabase as each exercise completes, and supports live SSE
replay/tailing plus Ongoing Tasks cancellation.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from functools import partial
import os
import re
import uuid

import db
import state
from services.ai_client import UploadedPDF, delete_uploaded_pdf, upload_pdf_from_path
from services.ak_ai import (
    AK_REVIEW_DEFAULT_PROMPT,
    extract_exercise_questions,
    list_exercises,
    review_ak_exercise,
    verify_exercise_questions,
)
from services.drive_service import download_file_to_path, get_file_metadata
from services.model_catalog import normalize_settings
from services.review_run_engine import MAX_FILE_SIZE_BYTES, get_user_ai_settings

_AK_REVIEW_CHUNK_SIZE = 15
_MAX_VERIFY_PASSES = 2


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_stage(job_id: str, stage: str) -> None:
    state.set_task_stage(job_id, stage)
    state.publish(job_id, "ak_stage", {"stage": stage})


def _sort_key_exercise(name: str) -> tuple:
    name_lower = name.lower()
    if "additional" in name_lower:
        return (1, 0, name_lower)
    m = re.search(r"(\d+)\s*([a-zA-Z]*)", name)
    if m:
        return (0, int(m.group(1)), m.group(2).lower())
    return (0, 999, name_lower)


def _sort_key_question(qno: str) -> str:
    return re.sub(r"\d+", lambda m: m.group().zfill(4), (qno or "").lower())


async def create_ak_run(
    token: dict,
    checked_by: str,
    workflow: dict,
    chapter_url: str,
    ak_url: str,
    custom_prompt: str | None = None,
) -> dict:
    """Validate both files via metadata only (no double download), insert ak_runs row,
    and start background processing."""
    loop = asyncio.get_running_loop()

    ch_meta = await loop.run_in_executor(None, partial(get_file_metadata, token, chapter_url))
    ak_meta = await loop.run_in_executor(None, partial(get_file_metadata, token, ak_url))

    if ch_meta["file_type"] != "pdf":
        raise ValueError("Chapter file must be a PDF.")
    if ak_meta["file_type"] != "pdf":
        raise ValueError("Answer key file must be a PDF.")

    for label, meta in (("Chapter file", ch_meta), ("Answer Key file", ak_meta)):
        sz = meta.get("size_bytes")
        if sz is not None and sz > MAX_FILE_SIZE_BYTES:
            raise ValueError(f"{label} '{meta['title']}' is {sz / (1024 * 1024):.0f} MB (over 100 MB limit).")

    settings = await loop.run_in_executor(None, partial(get_user_ai_settings, checked_by))
    job_id = uuid.uuid4().hex
    now = _now_iso()

    await loop.run_in_executor(None, partial(db.insert_ak_run, {
        "id": job_id,
        "workflow_id": workflow.get("id", ""),
        "workflow_name": workflow.get("name", ""),
        "checked_by": checked_by,
        "chapter_file_name": ch_meta["title"],
        "chapter_drive_url": chapter_url,
        "ak_file_name": ak_meta["title"],
        "ak_drive_url": ak_url,
        "prompt": custom_prompt or AK_REVIEW_DEFAULT_PROMPT,
        "total_questions": 0,
        "present_in_ak": 0,
        "missing_from_ak": 0,
        "incorrect_answers": 0,
        "manual_review_cases": 0,
        "status": "processing",
        "error_message": None,
        "model_id": settings["model_id"],
        "model_settings": settings,
        "current_stage": "Queued",
        "updated_at": now,
    }))

    start_ak_task(
        job_id,
        token,
        document_name=f"{ch_meta['title']} / {ak_meta['title']}",
        workflow_name=workflow.get("name", ""),
        checked_by=checked_by,
        model_id=settings["model_id"],
    )

    return {
        "job_id": job_id,
        "chapter_title": ch_meta["title"],
        "ak_title": ak_meta["title"],
        "model_id": settings["model_id"],
    }


def start_ak_task(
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
    task = asyncio.create_task(process_ak_run(job_id, token))
    state.register_task(
        job_id,
        task,
        job_type="ak",
        document_name=document_name,
        workflow_name=workflow_name,
        checked_by=checked_by,
        started_at=_now_iso(),
        model_id=model_id,
        current_stage="Queued",
    )


async def process_ak_run(job_id: str, token: dict) -> None:
    loop = asyncio.get_running_loop()
    chapter_handle: UploadedPDF | None = None
    ak_handle: UploadedPDF | None = None
    try:
        run = await loop.run_in_executor(None, partial(db.fetch_ak_run, job_id))
        if not run:
            return

        settings = normalize_settings(run.get("model_settings") or {"model_id": run.get("model_id")})
        await loop.run_in_executor(None, partial(db.delete_ak_question_results, job_id))

        # Step 1 & 2: Stream-download both PDFs via httpx, stream-upload to AI, delete local temp files immediately
        ch_path: str | None = None
        ak_path: str | None = None
        try:
            _set_stage(job_id, "Downloading Chapter and Answer Key PDFs…")
            await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
                "current_stage": "Downloading Chapter and Answer Key PDFs…",
                "updated_at": _now_iso(),
            }))
            ch_dl = await loop.run_in_executor(None, partial(download_file_to_path, token, run["chapter_drive_url"]))
            ch_path = ch_dl["path"]
            ak_dl = await loop.run_in_executor(None, partial(download_file_to_path, token, run["ak_drive_url"]))
            ak_path = ak_dl["path"]

            _set_stage(job_id, "Uploading PDFs to AI…")
            await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
                "current_stage": "Uploading PDFs to AI…",
                "updated_at": _now_iso(),
            }))
            chapter_handle = await loop.run_in_executor(
                None, partial(upload_pdf_from_path, ch_path, settings, f"chapter_{run.get('chapter_file_name') or 'doc'}.pdf")
            )
            ak_handle = await loop.run_in_executor(
                None, partial(upload_pdf_from_path, ak_path, settings, f"ak_{run.get('ak_file_name') or 'doc'}.pdf")
            )
        finally:
            for p in (ch_path, ak_path):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

        # Step 3: Phase 1 — List exercises
        _set_stage(job_id, "Scanning chapter for exercises…")
        await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
            "current_stage": "Scanning chapter for exercises…",
            "updated_at": _now_iso(),
        }))
        exercise_names = await loop.run_in_executor(None, partial(list_exercises, chapter_handle, settings))
        if not exercise_names:
            raise ValueError("No exercises found in the chapter PDF.")

        exercise_names = [re.sub(r"(\d)\s+([A-Za-z])", r"\1\2", n) for n in exercise_names]
        exercise_names = sorted(dict.fromkeys(exercise_names), key=_sort_key_exercise)
        state.publish(job_id, "ak_exercises_found", {"exercises": exercise_names})

        # Step 4: Phase 2 — Extract + verify questions per exercise
        exercise_map: dict[str, list[dict]] = {}
        for idx, exercise_no in enumerate(exercise_names, 1):
            stage_msg = f"Extracting questions: {exercise_no} ({idx}/{len(exercise_names)})…"
            _set_stage(job_id, stage_msg)
            await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
                "current_stage": stage_msg,
                "updated_at": _now_iso(),
            }))
            questions = await loop.run_in_executor(
                None, partial(extract_exercise_questions, chapter_handle, exercise_no, settings)
            )
            for _ in range(_MAX_VERIFY_PASSES):
                try:
                    missed = await loop.run_in_executor(
                        None, partial(verify_exercise_questions, chapter_handle, exercise_no, questions, settings)
                    )
                except Exception:
                    break
                seen = {q.get("question_no", "") for q in questions}
                new_qs = [q for q in missed if q.get("question_no", "") not in seen]
                if not new_qs:
                    break
                questions = questions + new_qs

            questions = sorted(questions, key=lambda q: _sort_key_question(q.get("question_no", "")))
            exercise_map[exercise_no] = questions
            state.publish(job_id, "ak_exercise_extracted", {
                "exercise_no": exercise_no,
                "question_count": len(questions),
            })

        total_questions = sum(len(qs) for qs in exercise_map.values())
        if total_questions == 0:
            raise ValueError("No questions found in any exercise.")

        state.publish(job_id, "ak_start", {
            "exercises": exercise_names,
            "total_questions": total_questions,
        })

        # Step 5: Phase 3 — Review each exercise in clean chunks & persist as we go
        review_prompt = run.get("prompt") or AK_REVIEW_DEFAULT_PROMPT
        all_results: list[dict] = []

        for idx, exercise_no in enumerate(exercise_names, 1):
            questions = exercise_map[exercise_no]
            if not questions:
                continue
            stage_msg = f"Reviewing {exercise_no} ({len(questions)} questions, {idx}/{len(exercise_names)})…"
            _set_stage(job_id, stage_msg)
            await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
                "current_stage": stage_msg,
                "updated_at": _now_iso(),
            }))
            state.publish(job_id, "ak_exercise_start", {
                "exercise_no": exercise_no,
                "question_count": len(questions),
            })

            exercise_results: list[dict] = []
            for start in range(0, len(questions), _AK_REVIEW_CHUNK_SIZE):
                chunk = questions[start : start + _AK_REVIEW_CHUNK_SIZE]
                chunk_res = await loop.run_in_executor(
                    None,
                    partial(review_ak_exercise, chapter_handle, ak_handle, exercise_no, chunk, review_prompt, settings),
                )
                exercise_results.extend(chunk_res)

            if exercise_results:
                db_rows = [
                    {
                        "run_id": job_id,
                        "page_no": r.get("page_no"),
                        "exercise_no": r.get("exercise_no") or exercise_no,
                        "question_no": r.get("question_no"),
                        "present_in_ak": r.get("present_in_ak"),
                        "answer_correct": r.get("answer_correct"),
                        "suggestions": r.get("suggestions"),
                    }
                    for r in exercise_results
                ]
                await loop.run_in_executor(None, partial(db.insert_ak_question_results, db_rows))
                for r in db_rows:
                    all_results.append(r)
                    state.publish(job_id, "ak_question", r)

            state.publish(job_id, "ak_exercise_done", {"exercise_no": exercise_no})

        # Step 6: Complete run with summary totals
        total = len(all_results)
        present = sum(1 for r in all_results if r.get("present_in_ak") == "Yes")
        missing = sum(1 for r in all_results if r.get("present_in_ak") == "No")
        incorrect = sum(1 for r in all_results if r.get("answer_correct") == "No")
        manual = sum(1 for r in all_results if r.get("answer_correct") == "Manual Review Required")

        await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
            "status": "completed",
            "total_questions": total,
            "present_in_ak": present,
            "missing_from_ak": missing,
            "incorrect_answers": incorrect,
            "manual_review_cases": manual,
            "current_stage": "Completed",
            "error_message": None,
            "updated_at": _now_iso(),
        }))
        state.publish(job_id, "ak_done", {
            "run_id": job_id,
            "total_questions": total,
            "present_in_ak": present,
            "missing_from_ak": missing,
            "incorrect_answers": incorrect,
            "manual_review_cases": manual,
        })

    except asyncio.CancelledError:
        try:
            await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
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
            await loop.run_in_executor(None, partial(db.update_ak_run, job_id, {
                "status": "failed",
                "current_stage": "Failed",
                "error_message": str(exc),
                "updated_at": _now_iso(),
            }))
        except Exception:
            pass
        state.publish(job_id, "error", {"message": str(exc)})
    finally:
        for h in (chapter_handle, ak_handle):
            if h is not None:
                await loop.run_in_executor(None, partial(delete_uploaded_pdf, h))
        state._ACTIVE_JOBS.discard(job_id)
        state._RUN_TASKS.pop(job_id, None)
