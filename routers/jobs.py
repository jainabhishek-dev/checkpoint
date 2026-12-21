"""Review workflow SSE route: /stream/{job_id}.

Processing runs independently in services/review_run_engine.py — closing or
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


async def _stream_view(job_id: str):
    loop = asyncio.get_running_loop()
    q = None
    try:
        run = await loop.run_in_executor(None, db.fetch_run, job_id)
        if not run:
            yield f"event: error\ndata: {json.dumps({'message': 'Run not found'})}\n\n"
            return

        if run.get("status") == "processing":
            q = state.subscribe(job_id)
            run = await loop.run_in_executor(None, db.fetch_run, job_id)

        yield f"event: start\ndata: {json.dumps({'total_pages': run.get('total_pages') or 0, 'title': run.get('document_name') or '', 'model_id': run.get('model_id'), 'model_settings': run.get('model_settings')})}\n\n"

        if run.get("current_stage"):
            yield f"event: stage\ndata: {json.dumps({'stage': run['current_stage']})}\n\n"

        findings = await loop.run_in_executor(None, db.fetch_run_findings, job_id)
        if findings:
            yield f"event: findings\ndata: {json.dumps({'findings': findings})}\n\n"

        status = run.get("status")
        if status == "completed":
            yield f"event: all_done\ndata: {json.dumps({'total_findings': run.get('total_findings', len(findings)), 'valid_findings': run.get('valid_findings', 0), 'invalid_findings': run.get('invalid_findings', 0)})}\n\n"
            return

        if status in ("failed", "cancelled"):
            yield f"event: error\ndata: {json.dumps({'message': run.get('error_message') or 'Run stopped'})}\n\n"
            return

        if q is None:
            q = state.subscribe(job_id)
        terminal = {"all_done", "error"}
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
    """Read-only SSE viewer for a background Review run."""
    user = auth.get_current_user(request)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    return StreamingResponse(
        _stream_view(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
