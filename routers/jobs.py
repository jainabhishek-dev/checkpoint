"""Review workflow SSE route: /stream/{job_id}.

Processing itself lives in services/review_run_engine.py as a background task
independent of any request — this route exposes a read-only SSE view (replay
of what's already in Supabase, then a live tail).
"""

import asyncio
import json

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import Request

import auth
import db
import state

router = APIRouter()


async def _stream_view(job_id: str):
    """Reconstruct a run's progress from Supabase for a newly-attached viewer,
    then — if it's still processing — subscribe to live updates from whatever
    background task (if any) is currently working on it."""
    loop = asyncio.get_running_loop()
    q = None
    try:
        run = await loop.run_in_executor(None, db.fetch_run, job_id)
        if not run:
            yield f"event: error\ndata: {json.dumps({'message': 'Job not found'})}\n\n"
            return

        if run.get("status") == "processing":
            q = state.subscribe(job_id)
            run = await loop.run_in_executor(None, db.fetch_run, job_id)

        total_pages = run.get("total_pages") or 0
        title = run.get("document_name", "")
        if total_pages:
            yield f"event: start\ndata: {json.dumps({'total_pages': total_pages, 'title': title})}\n\n"

        pages = await loop.run_in_executor(None, db.fetch_run_pages, job_id)
        findings = await loop.run_in_executor(None, db.fetch_run_findings, job_id)

        image_by_page = {p["page_num"]: p["drive_file_id"] for p in pages}
        findings_by_page: dict[int, list] = {}
        doc_findings: list = []
        for f in findings:
            if f.get("page_num") is None:
                doc_findings.append(f)
            else:
                findings_by_page.setdefault(f["page_num"], []).append(f)

        last_successful_page = run.get("last_successful_page") or 0
        for page_num in range(1, last_successful_page + 1):
            drive_file_id = image_by_page.get(page_num)
            yield f"event: page_ready\ndata: {json.dumps({'page': page_num, 'total_pages': total_pages, 'drive_file_id': drive_file_id})}\n\n"
            yield f"event: page_findings\ndata: {json.dumps({'page': page_num, 'findings': findings_by_page.get(page_num, [])})}\n\n"

        if doc_findings:
            yield f"event: document_findings\ndata: {json.dumps({'findings': doc_findings})}\n\n"

        status = run.get("status")

        if status == "completed":
            yield f"event: all_done\ndata: {json.dumps({'total_findings': run.get('total_findings', 0)})}\n\n"
            return

        if status in ("failed", "cancelled"):
            yield (
                f"event: partial_complete\ndata: "
                f"{json.dumps({'last_successful_page': last_successful_page, 'total_pages': total_pages, 'error_message': run.get('error_message') or 'Stopped'})}\n\n"
            )
            return

        if q is None:
            q = state.subscribe(job_id)
        terminal = {"all_done", "error", "partial_complete"}
        while True:
            event, data = await q.get()
            yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
            if event in terminal:
                return
    finally:
        if q is not None:
            state.unsubscribe(job_id, q)


@router.get("/stream/{job_id}")
async def stream_processing(request: Request, job_id: str):
    """SSE endpoint: replays saved progress, then live-tails if still processing."""
    user = auth.get_current_user(request)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    return StreamingResponse(
        _stream_view(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
