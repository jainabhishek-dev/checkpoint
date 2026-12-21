"""CIC workflow SSE route: /cic-stream/{job_id}.

Processing runs independently in services/cic_run_engine.py — closing or
refreshing the browser tab never interrupts or duplicates a run. This route
simply replays saved state from Supabase and live-tails if still processing.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import Request

import auth
import db
import state

router = APIRouter()


async def _stream_cic_view(job_id: str):
    loop = asyncio.get_running_loop()
    q = None
    try:
        run = await loop.run_in_executor(None, db.fetch_cic_run, job_id)
        if not run:
            yield f"event: error\ndata: {json.dumps({'message': 'CIC run not found'})}\n\n"
            return

        if run.get("status") == "processing":
            q = state.subscribe(job_id)
            run = await loop.run_in_executor(None, db.fetch_cic_run, job_id)

        yield f"event: cic_start\ndata: {json.dumps({'total_comments': run.get('total_comments') or 0, 'total_pages': run.get('total_pages') or 0, 'commented_title': run.get('commented_file_name') or '', 'revised_title': run.get('revised_file_name') or '', 'model_id': run.get('model_id'), 'model_settings': run.get('model_settings')})}\n\n"

        if run.get("current_stage"):
            yield f"event: cic_stage\ndata: {json.dumps({'stage': run['current_stage']})}\n\n"

        comments = await loop.run_in_executor(None, db.fetch_cic_comments, job_id)
        if comments:
            yield f"event: cic_verdicts\ndata: {json.dumps({'comments': comments})}\n\n"

        status = run.get("status")
        if status == "completed":
            yield f"event: cic_done\ndata: {json.dumps({'run_id': job_id, 'total_comments': run.get('total_comments', len(comments)), 'fixed': run.get('fixed_count', 0), 'not_fixed': run.get('not_fixed_count', 0), 'not_sure': run.get('not_sure_count', 0)})}\n\n"
            return

        if status in ("failed", "cancelled"):
            yield f"event: error\ndata: {json.dumps({'message': run.get('error_message') or 'CIC run stopped'})}\n\n"
            return

        if q is None:
            q = state.subscribe(job_id)
        terminal = {"cic_done", "error"}
        while True:
            event, data = await q.get()
            yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
            if event in terminal:
                return
    finally:
        if q is not None:
            state.unsubscribe(job_id, q)


@router.get("/cic-stream/{job_id}")
async def stream_cic_processing(request: Request, job_id: str):
    """Read-only SSE viewer for a background CIC run."""
    user = auth.get_current_user(request)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    return StreamingResponse(
        _stream_cic_view(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
