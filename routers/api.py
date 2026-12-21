"""JSON API router — all /api/* endpoints consumed by the React SPA.

Every endpoint returns JSON. Auth is enforced via the shared session cookie
(set by /login/google → /auth/callback).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from functools import partial
import json

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import Request

import auth
import db
import state
from services.ak_ai import AK_REVIEW_DEFAULT_PROMPT
from services.ak_run_engine import create_ak_run
from services.cic_run_engine import create_cic_run
from services.drive_service import extract_file_id, post_selected_comments
from services.model_catalog import MODELS, normalize_settings, provider_status
from services.review_ai import build_full_review_prompt
from services.review_run_engine import (
    create_run,
    get_user_ai_settings,
    group_selected_by_category,
    resume_run,
)
from services.workflow_gen import generate_workflow_content
from utils import (
    cascade_delete_workflow,
    filter_by_workflow,
    group_by_category,
    next_checkpoint_id,
    slugify,
    to_ist,
)

router = APIRouter()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _require_user(request: Request) -> dict:
    user = auth.get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


def _require_token(request: Request) -> dict:
    token = auth.get_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return token


def _require_admin(request: Request) -> dict:
    user = _require_user(request)
    if not state.is_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


def _require_super_admin(request: Request) -> dict:
    user = _require_user(request)
    if not state.is_super_admin(user):
        raise HTTPException(status_code=403, detail="Super admin access required")
    return user


# ── Auth ───────────────────────────────────────────────────────────────────────

@router.get("/auth/me")
async def get_me(request: Request):
    """Return the current user's profile and role flags, or 401."""
    user = auth.get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {
        "user": user,
        "is_admin": state.is_admin(user),
        "is_super_admin": state.is_super_admin(user),
    }


# ── Per-User AI Settings ──────────────────────────────────────────────────────

@router.get("/settings")
async def api_get_settings(request: Request):
    """Return the model catalog, API key configuration badges (zero API calls),
    and the signed-in user's saved AI settings."""
    user = _require_user(request)
    loop = asyncio.get_running_loop()
    settings = await loop.run_in_executor(None, partial(get_user_ai_settings, user["email"]))
    return {
        "models": MODELS,
        "providers": provider_status(),
        "settings": settings,
    }


@router.post("/settings")
async def api_save_settings(request: Request, body: dict = Body(...)):
    """Validate and save per-user AI model settings in Supabase."""
    user = _require_user(request)
    normalized = normalize_settings(body)
    row = {
        "email": user["email"].strip().lower(),
        **normalized,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, partial(db.upsert_user_settings, row))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not save settings: {exc}")
    return {"ok": True, "settings": normalized}


# ── Workflows & checkpoints ────────────────────────────────────────────────────

@router.get("/workflows")
async def get_workflows(request: Request):
    _require_user(request)
    return {
        "workflows": state.WORKFLOWS,
        "review_workflows": [w for w in state.WORKFLOWS if w.get("type", "review") == "review"],
        "cic_workflows": [w for w in state.WORKFLOWS if w.get("type") == "cic"],
        "ak_workflows": [w for w in state.WORKFLOWS if w.get("type") == "ak_review"],
    }


@router.get("/checkpoints")
async def get_checkpoints(request: Request, workflow_id: str = ""):
    _require_user(request)
    filtered = filter_by_workflow(state.CHECKPOINTS, workflow_id) if workflow_id else state.CHECKPOINTS
    return {
        "checkpoints": filtered,
        "categories": group_by_category(filtered),
    }


# ── Full-PDF Review job ───────────────────────────────────────────────────────

@router.post("/preview-prompt")
async def api_preview_prompt(request: Request, body: dict = Body(...)):
    """Build and return per-category Full-PDF review prompts for ONLY selected categories."""
    _require_user(request)
    checkpoint_ids: list[str] = body.get("checkpoint_ids") or []
    workflow_id = (body.get("workflow_id") or "").strip()
    wf = next((w for w in state.WORKFLOWS if w["id"] == workflow_id), {})
    wf_persona = wf.get("persona") or None
    checkpoints = [state.CHECKPOINT_MAP[cid] for cid in checkpoint_ids if cid in state.CHECKPOINT_MAP]
    grouped = group_selected_by_category(checkpoints)

    categories: list[str] = []
    category_prompts: dict[str, str] = {}
    for cat_name, cps in grouped:
        categories.append(cat_name)
        category_prompts[cat_name] = build_full_review_prompt(
            cps, persona=wf_persona, category_name=cat_name
        )

    first_prompt = category_prompts[categories[0]] if categories else ""
    return {
        "categories": categories,
        "category_prompts": category_prompts,
        "prompt": first_prompt,
        "page_prompt": first_prompt,
        "doc_prompt": "",
    }


@router.post("/check")
async def api_run_check(request: Request, body: dict = Body(...)):
    """Validate input, create and launch a background Category-by-Category Full-PDF review run."""
    user = _require_user(request)
    token = _require_token(request)

    drive_url = (body.get("drive_url") or "").strip()
    workflow_id = (body.get("workflow_id") or "").strip()
    checkpoint_ids: list[str] = body.get("checkpoint_ids") or []
    custom_prompt: str | None = body.get("custom_prompt") or body.get("custom_page_prompt") or None
    category_prompts: dict[str, str] | None = body.get("category_prompts") or None

    if not workflow_id or workflow_id not in [w["id"] for w in state.WORKFLOWS]:
        raise HTTPException(status_code=400, detail="Please select a valid workflow.")
    if not checkpoint_ids:
        raise HTTPException(status_code=400, detail="Please select at least one checkpoint.")
    if not drive_url:
        raise HTTPException(status_code=400, detail="Please enter a Google Drive file URL.")

    selected_checkpoints = [
        state.CHECKPOINT_MAP[cid] for cid in checkpoint_ids if cid in state.CHECKPOINT_MAP
    ]
    workflow = next((w for w in state.WORKFLOWS if w["id"] == workflow_id), {})

    try:
        return await create_run(
            token=token,
            checked_by=user["email"],
            drive_url=drive_url,
            workflow=workflow,
            selected_checkpoints=selected_checkpoints,
            custom_prompt=custom_prompt,
            category_prompts=category_prompts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        err = str(exc)
        if "invalid_grant" in err or "Token has been expired" in err:
            raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
        raise HTTPException(status_code=400, detail=f"Could not read the file: {err}")


@router.post("/retry-check/{job_id}")
async def api_retry_check(request: Request, job_id: str):
    user = _require_user(request)
    token = _require_token(request)
    try:
        return await resume_run(job_id, token, user_email=user["email"])
    except LookupError:
        raise HTTPException(status_code=404, detail="Job not found")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/insert-comments/{job_id}")
async def api_insert_comments(request: Request, job_id: str, body: dict = Body(...)):
    """Post selected findings as Drive comments on Google Docs/Slides."""
    _require_user(request)
    token = _require_token(request)

    loop = asyncio.get_running_loop()
    run = await loop.run_in_executor(None, db.fetch_run, job_id)
    if not run:
        raise HTTPException(status_code=404, detail="Job not found")

    all_findings = await loop.run_in_executor(None, db.fetch_run_findings, job_id)
    finding_ids = [int(fid) for fid in (body.get("finding_ids") or []) if str(fid).isdigit()]
    selected = [f for f in all_findings if f.get("id") in finding_ids]

    file_data = {
        "file_id": extract_file_id(run["drive_url"]),
        "file_type": run["file_type"],
        "title": run["document_name"],
    }
    try:
        posted = await loop.run_in_executor(
            None, partial(post_selected_comments, token, file_data, selected, state.CHECKPOINT_MAP)
        )
        return {"posted": posted, "total_selected": len(selected)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Full-PDF CIC job ──────────────────────────────────────────────────────────

@router.post("/cic-check")
async def api_run_cic_check(request: Request, body: dict = Body(...)):
    """Validate CIC inputs, fetch comments, and launch a background Full-PDF CIC run."""
    user = _require_user(request)
    token = _require_token(request)

    workflow_id = (body.get("workflow_id") or "").strip()
    commented_url = (body.get("commented_url") or "").strip()
    revised_url = (body.get("revised_url") or "").strip()

    workflow = next((w for w in state.WORKFLOWS if w["id"] == workflow_id), None)
    if not workflow or workflow.get("type") != "cic":
        raise HTTPException(status_code=400, detail="Invalid CIC workflow.")
    if not commented_url or not revised_url:
        raise HTTPException(status_code=400, detail="Both file URLs are required.")

    try:
        return await create_cic_run(
            token=token,
            checked_by=user["email"],
            workflow=workflow,
            commented_url=commented_url,
            revised_url=revised_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        err = str(exc)
        if "invalid_grant" in err or "Token has been expired" in err:
            raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
        raise HTTPException(status_code=400, detail=f"CIC error: {err}")


# ── Full-PDF AK Review job ────────────────────────────────────────────────────

@router.get("/ak-default-prompt")
async def api_ak_default_prompt(request: Request):
    _require_user(request)
    return {"prompt": AK_REVIEW_DEFAULT_PROMPT}


@router.post("/ak-check")
async def api_start_ak_job(request: Request, body: dict = Body(...)):
    """Validate AK Review inputs and launch a background Full-PDF AK run."""
    user = _require_user(request)
    token = _require_token(request)

    workflow_id = (body.get("workflow_id") or "").strip()
    chapter_url = (body.get("chapter_url") or "").strip()
    ak_url = (body.get("ak_url") or "").strip()
    custom_prompt = body.get("custom_prompt") or None

    workflow = next((w for w in state.WORKFLOWS if w["id"] == workflow_id), None)
    if not workflow or workflow.get("type") != "ak_review":
        raise HTTPException(status_code=400, detail="Invalid AK Review workflow.")
    if not chapter_url or not ak_url:
        raise HTTPException(status_code=400, detail="Both chapter URL and answer key URL are required.")

    try:
        return await create_ak_run(
            token=token,
            checked_by=user["email"],
            workflow=workflow,
            chapter_url=chapter_url,
            ak_url=ak_url,
            custom_prompt=custom_prompt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        err = str(exc)
        if "invalid_grant" in err or "Token has been expired" in err:
            raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
        raise HTTPException(status_code=400, detail=f"AK Review error: {err}")


async def _stream_ak_view(job_id: str):
    """Read-only SSE viewer for a background AK Review run."""
    loop = asyncio.get_running_loop()
    q = None
    try:
        run = await loop.run_in_executor(None, db.fetch_ak_run, job_id)
        if not run:
            yield f"event: error\ndata: {json.dumps({'message': 'AK run not found'})}\n\n"
            return

        if run.get("status") == "processing":
            q = state.subscribe(job_id)
            run = await loop.run_in_executor(None, db.fetch_ak_run, job_id)

        if run.get("current_stage"):
            yield f"event: ak_stage\ndata: {json.dumps({'stage': run['current_stage']})}\n\n"

        existing_qs = await loop.run_in_executor(None, db.fetch_ak_question_results, job_id)
        for r in existing_qs:
            yield f"event: ak_question\ndata: {json.dumps(r)}\n\n"

        status = run.get("status")
        if status == "completed":
            yield f"event: ak_done\ndata: {json.dumps({'run_id': job_id, 'total_questions': run.get('total_questions', len(existing_qs)), 'present_in_ak': run.get('present_in_ak', 0), 'missing_from_ak': run.get('missing_from_ak', 0), 'incorrect_answers': run.get('incorrect_answers', 0), 'manual_review_cases': run.get('manual_review_cases', 0)})}\n\n"
            return

        if status in ("failed", "cancelled"):
            yield f"event: error\ndata: {json.dumps({'message': run.get('error_message') or 'AK run stopped'})}\n\n"
            return

        if q is None:
            q = state.subscribe(job_id)
        terminal = {"ak_done", "error"}
        while True:
            event, data = await q.get()
            yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
            if event in terminal:
                return
    finally:
        if q is not None:
            state.unsubscribe(job_id, q)


@router.get("/ak-stream/{job_id}")
async def stream_ak_processing(request: Request, job_id: str):
    """Read-only SSE viewer for a background AK Review run."""
    user = auth.get_current_user(request)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    return StreamingResponse(
        _stream_ak_view(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── History ────────────────────────────────────────────────────────────────────

@router.get("/history")
async def api_get_history(
    request: Request, tab: str = "review", workflow: str = "", page: int = 1, limit: int = 20,
):
    _require_user(request)
    workflow_id = workflow or None
    if tab not in ("review", "cic", "ak"):
        tab = "review"
    page = max(page, 1)
    limit = max(1, min(limit, 100))
    offset = (page - 1) * limit

    review_workflows = [w for w in state.WORKFLOWS if w.get("type", "review") == "review"]
    cic_workflows = [w for w in state.WORKFLOWS if w.get("type") == "cic"]
    ak_workflows = [w for w in state.WORKFLOWS if w.get("type") == "ak_review"]
    base = {
        "active_tab": tab,
        "review_workflows": review_workflows,
        "cic_workflows": cic_workflows,
        "ak_workflows": ak_workflows,
        "page": page,
        "limit": limit,
    }
    loop = asyncio.get_running_loop()
    if tab == "cic":
        cic_runs, total = await loop.run_in_executor(None, partial(db.fetch_cic_runs_page, workflow_id, limit, offset))
        for r in cic_runs:
            r["created_at"] = to_ist(r.get("created_at"))
        return {**base, "runs": [], "cic_runs": cic_runs, "ak_runs": [], "total": total}
    if tab == "ak":
        ak_runs, total = await loop.run_in_executor(None, partial(db.fetch_ak_runs_page, workflow_id, limit, offset))
        for r in ak_runs:
            r["created_at"] = to_ist(r.get("created_at"))
        return {**base, "runs": [], "cic_runs": [], "ak_runs": ak_runs, "total": total}
    runs, total = await loop.run_in_executor(None, partial(db.fetch_runs_page, workflow_id, limit, offset))
    for r in runs:
        r["created_at"] = to_ist(r.get("created_at"))
    return {**base, "runs": runs, "cic_runs": [], "ak_runs": [], "total": total}


@router.get("/history/cic/{run_id}")
async def api_get_cic_run(request: Request, run_id: str):
    _require_user(request)
    loop = asyncio.get_running_loop()
    run = await loop.run_in_executor(None, db.fetch_cic_run, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="CIC run not found")
    run["created_at"] = to_ist(run.get("created_at"))
    comments = await loop.run_in_executor(None, db.fetch_cic_comments, run_id)
    return {
        "run": run,
        "comments": comments,
        "total_pages": run.get("total_pages", 0),
    }


@router.get("/history/ak/{run_id}")
async def api_get_ak_run(request: Request, run_id: str):
    _require_user(request)
    loop = asyncio.get_running_loop()
    run = await loop.run_in_executor(None, db.fetch_ak_run, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="AK run not found")
    run["created_at"] = to_ist(run.get("created_at"))
    questions = await loop.run_in_executor(None, db.fetch_ak_question_results, run_id)
    return {"run": run, "questions": questions}


@router.get("/history/{run_id}")
async def api_get_run(request: Request, run_id: str):
    _require_user(request)
    loop = asyncio.get_running_loop()
    run = await loop.run_in_executor(None, db.fetch_run, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    run["created_at"] = to_ist(run.get("created_at"))
    findings = await loop.run_in_executor(None, db.fetch_run_findings, run_id)
    checkpoint_map = {cp["id"]: cp["category"] for cp in state.CHECKPOINTS}
    return {
        "run": run,
        "findings": findings,
        "checkpoint_map": checkpoint_map,
        "total_pages": run.get("total_pages", 0),
    }


@router.post("/findings/{finding_id}/review")
async def api_update_finding_review(request: Request, finding_id: str, body: dict = Body(...)):
    _require_user(request)
    review_status = (body.get("review_status") or "").strip()
    review_comment = (body.get("review_comment") or "").strip()
    if review_status not in ("valid", "invalid"):
        raise HTTPException(status_code=400, detail="review_status must be 'valid' or 'invalid'")
    if not review_comment:
        raise HTTPException(status_code=400, detail="review_comment is required")
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, partial(db.update_finding_review, finding_id, review_status, review_comment))
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Admin — ongoing tasks (ALL 3 workflow types) ──────────────────────────────

@router.get("/admin/ongoing-tasks")
async def api_admin_ongoing_tasks(request: Request):
    """List ALL active background tasks (Review, CIC, and AK Review)."""
    _require_admin(request)
    tasks = []
    for job_id, meta in list(state._RUN_TASKS.items()):
        tasks.append({
            "job_id": job_id,
            "job_type": meta.get("job_type", "review"),
            "document_name": meta.get("document_name"),
            "workflow_name": meta.get("workflow_name"),
            "checked_by": meta.get("checked_by"),
            "model_id": meta.get("model_id"),
            "current_stage": meta.get("current_stage") or "Processing…",
            "started_at": to_ist(meta.get("started_at")),
        })
    return {"tasks": tasks}


@router.post("/admin/ongoing-tasks/{job_id}/cancel")
async def api_admin_cancel_task(request: Request, job_id: str):
    _require_admin(request)
    entry = state._RUN_TASKS.get(job_id)
    if not entry:
        raise HTTPException(status_code=404, detail="No running task with this id")
    entry["task"].cancel()
    return {"cancelling": True}


# ── Admin — workflows ──────────────────────────────────────────────────────────

@router.get("/admin/workflows")
async def api_admin_get_workflows(request: Request):
    _require_admin(request)
    checkpoint_counts: dict[str, int] = {}
    for cp in state.CHECKPOINTS:
        for wf_id in cp.get("workflows", []):
            checkpoint_counts[wf_id] = checkpoint_counts.get(wf_id, 0) + 1
    return {"workflows": state.WORKFLOWS, "checkpoint_counts": checkpoint_counts}


@router.post("/admin/workflows/add")
async def api_admin_add_workflow(request: Request, body: dict = Body(...)):
    user = _require_admin(request)
    name = (body.get("name") or "").strip()
    description = (body.get("description") or "").strip()
    persona = (body.get("persona") or "").strip() or None
    ai_notes = (body.get("ai_notes") or "").strip()
    action = body.get("action", "manual")
    wf_type = body.get("type", "review")

    if not name:
        raise HTTPException(status_code=400, detail="Workflow name is required.")

    wf_id = slugify(name)
    if not wf_id:
        raise HTTPException(status_code=400, detail="Could not generate a valid ID from that name.")
    if any(w["id"] == wf_id for w in state.WORKFLOWS):
        raise HTTPException(status_code=409, detail=f'A workflow with id "{wf_id}" already exists.')

    sort_order = max((w.get("sort_order", 0) for w in state.WORKFLOWS), default=0) + 1

    if action == "generate":
        if not ai_notes:
            raise HTTPException(status_code=400, detail="AI notes are required for AI generation.")
        loop = asyncio.get_running_loop()
        user_settings = await loop.run_in_executor(None, partial(get_user_ai_settings, user["email"]))
        try:
            result = await loop.run_in_executor(
                None, partial(generate_workflow_content, name, ai_notes, user_settings)
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

        db.insert_workflow({
            "id": wf_id,
            "name": name,
            "description": description,
            "persona": persona,
            "sort_order": sort_order,
            "created_by": user["email"],
            "type": wf_type if wf_type in ("review", "cic", "ak_review") else "review",
        })

        existing_nums = [
            int(cp["id"].split("_")[1])
            for cp in state.CHECKPOINTS
            if cp["id"].startswith("cp_") and cp["id"].split("_")[1].isdigit()
        ]
        next_num = max(existing_nums, default=0) + 1
        next_sort = max((cp.get("sort_order", 0) for cp in state.CHECKPOINTS), default=0) + 1
        for cp_data in result.get("checkpoints", []):
            try:
                db.insert_checkpoint({
                    "id": f"cp_{next_num:03d}",
                    "category": cp_data["category"].strip(),
                    "instructions": cp_data["instructions"].strip(),
                    "type": cp_data["type"],
                    "scope": cp_data["scope"],
                    "workflows": [wf_id],
                    "sort_order": next_sort,
                })
                next_num += 1
                next_sort += 1
            except Exception:
                pass
        state.reload_checkpoints()
        state.reload_workflows()
        return {"ok": True, "workflow_id": wf_id, "checkpoint_count": len(result.get("checkpoints", []))}

    db.insert_workflow({
        "id": wf_id,
        "name": name,
        "description": description,
        "persona": persona,
        "sort_order": sort_order,
        "created_by": user["email"],
        "type": wf_type if wf_type in ("review", "cic", "ak_review") else "review",
    })
    state.reload_workflows()
    return {"ok": True, "workflow_id": wf_id}


@router.post("/admin/workflows/{wf_id}/edit")
async def api_admin_edit_workflow(request: Request, wf_id: str, body: dict = Body(...)):
    _require_admin(request)
    name = (body.get("name") or "").strip()
    description = (body.get("description") or "").strip()
    persona = (body.get("persona") or "").strip() or None
    if not name:
        raise HTTPException(status_code=400, detail="Workflow name is required.")
    try:
        fields: dict = {"name": name, "description": description}
        if "persona" in body:
            fields["persona"] = persona
        db.update_workflow(wf_id, fields)
        state.reload_workflows()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/admin/workflows/{wf_id}/delete")
async def api_admin_delete_workflow(request: Request, wf_id: str):
    user = _require_admin(request)
    workflow = next((w for w in state.WORKFLOWS if w["id"] == wf_id), None)
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    if not state.is_super_admin(user) and workflow.get("created_by") != user.get("email"):
        raise HTTPException(status_code=403, detail="Only the super admin or workflow creator can delete this.")
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, partial(cascade_delete_workflow, wf_id))
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Admin — checkpoints ────────────────────────────────────────────────────────

@router.post("/admin/checkpoints/add")
async def api_admin_add_checkpoint(request: Request, body: dict = Body(...)):
    _require_admin(request)
    new_id = next_checkpoint_id()
    sort_order = max((cp["sort_order"] for cp in state.CHECKPOINTS), default=0) + 1
    try:
        db.insert_checkpoint({
            "id": new_id,
            "category": (body.get("category") or "").strip(),
            "instructions": (body.get("instructions") or "").strip(),
            "type": body.get("type", "rule"),
            "scope": body.get("scope", "page"),
            "workflows": body.get("workflows") or [],
            "sort_order": sort_order,
        })
        state.reload_checkpoints()
        return {"ok": True, "checkpoint_id": new_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/admin/checkpoints/{cp_id}/edit")
async def api_admin_edit_checkpoint(request: Request, cp_id: str, body: dict = Body(...)):
    _require_admin(request)
    try:
        db.update_checkpoint(cp_id, {
            "instructions": (body.get("instructions") or "").strip(),
            "type": body.get("type", "rule"),
            "scope": body.get("scope", "page"),
            "workflows": body.get("workflows") or [],
        })
        state.reload_checkpoints()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/admin/checkpoints/{cp_id}/delete")
async def api_admin_delete_checkpoint(request: Request, cp_id: str):
    _require_admin(request)
    try:
        db.delete_checkpoint(cp_id)
        state.reload_checkpoints()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Admin — admins ─────────────────────────────────────────────────────────────

@router.get("/admin/admins")
async def api_admin_get_admins(request: Request):
    _require_admin(request)
    return {"admins": db.fetch_all_admins()}


@router.post("/admin/admins/add")
async def api_admin_add_admin(request: Request, body: dict = Body(...)):
    user = _require_admin(request)
    email = (body.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="Email is required.")
    try:
        db.insert_admin({"email": email, "added_by": user["email"]})
        state.reload_admins()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/admin/admins/{email}/delete")
async def api_admin_delete_admin(request: Request, email: str):
    _require_super_admin(request)
    try:
        db.delete_admin(email)
        state.reload_admins()
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
