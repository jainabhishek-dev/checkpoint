"""Global in-memory state: caches for workflows, checkpoints, admins, active jobs."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

import db

# ── Constants ─────────────────────────────────────────────────────────────────

_DEFAULT_SUPER_ADMINS = "abhishek.jain@leadschool.in,jainabhishek356@gmail.com"


def _load_super_admins() -> set[str]:
    raw = os.getenv("SUPER_ADMINS", _DEFAULT_SUPER_ADMINS)
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


SUPER_ADMINS: set[str] = _load_super_admins()

# Temp directory for per-job files (CIC/AK job.json until Phase 3 moves them to Supabase)
_JOBS_DIR = Path(tempfile.gettempdir()) / "checkpoint_jobs"
_JOBS_DIR.mkdir(exist_ok=True)

# Job IDs with a background processing task currently running in THIS process.
# Assumes a single backend worker (--workers 1 in Dockerfile / railway.json).
_ACTIVE_JOBS: set[str] = set()

# Live-view fan-out for review runs: each SSE connection that attaches while a
# run is still processing gets its own queue, fed by the background task via
# publish(). Closing every browser tab watching a run does not stop it.
_JOB_SUBSCRIBERS: dict[str, list["asyncio.Queue"]] = {}

# Task handles for currently-running background runs, keyed by job_id — lets
# the "Ongoing tasks" admin page cancel an active task via task.cancel().
_RUN_TASKS: dict[str, "asyncio.Task"] = {}


def subscribe(job_id: str) -> "asyncio.Queue":
    q: asyncio.Queue = asyncio.Queue()
    _JOB_SUBSCRIBERS.setdefault(job_id, []).append(q)
    return q


def unsubscribe(job_id: str, q: "asyncio.Queue") -> None:
    subs = _JOB_SUBSCRIBERS.get(job_id)
    if not subs:
        return
    if q in subs:
        subs.remove(q)
    if not subs:
        _JOB_SUBSCRIBERS.pop(job_id, None)


def publish(job_id: str, event: str, data: dict) -> None:
    """Fan an event out to every live SSE viewer currently attached to job_id.
    No-op if nobody is watching — the background task never blocks on this."""
    for q in _JOB_SUBSCRIBERS.get(job_id, []):
        q.put_nowait((event, data))


# ── In-memory caches (populated at FastAPI lifespan startup, refreshed on mutation) ─

WORKFLOWS: list[dict] = []
CHECKPOINTS: list[dict] = []
CHECKPOINT_MAP: dict[str, dict] = {}
CATEGORIES: dict[str, list[dict]] = {}
ADMINS: set[str] = set()


# ── Reload helpers ─────────────────────────────────────────────────────────────

def _group_by_cat(checkpoints: list[dict]) -> dict[str, list[dict]]:
    """Internal — avoids importing utils (which imports state) and causing a cycle."""
    result: dict[str, list[dict]] = {}
    for cp in checkpoints:
        result.setdefault(cp["category"], []).append(cp)
    return result


def reload_checkpoints() -> None:
    global CHECKPOINTS, CHECKPOINT_MAP, CATEGORIES
    CHECKPOINTS = db.fetch_all_checkpoints()
    CHECKPOINT_MAP = {cp["id"]: cp for cp in CHECKPOINTS}
    CATEGORIES = _group_by_cat(CHECKPOINTS)


def reload_workflows() -> None:
    global WORKFLOWS
    WORKFLOWS = db.fetch_all_workflows()


def reload_admins() -> None:
    global ADMINS
    ADMINS = {a["email"].strip().lower() for a in db.fetch_all_admins() if a.get("email")}


def init_caches() -> None:
    """Load super admins and Supabase caches at application startup."""
    global SUPER_ADMINS
    SUPER_ADMINS = _load_super_admins()
    reload_workflows()
    reload_checkpoints()
    reload_admins()


# ── Role helpers ───────────────────────────────────────────────────────────────

def is_super_admin(user: dict | None) -> bool:
    email = (user or {}).get("email", "").strip().lower()
    return bool(email) and email in SUPER_ADMINS


def is_admin(user: dict | None) -> bool:
    email = (user or {}).get("email", "").strip().lower()
    return bool(email) and (email in SUPER_ADMINS or email in ADMINS)
