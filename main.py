"""CheckPoint FastAPI application entry point.

All route logic lives in routers/. This file wires up middleware, lifecycle,
healthcheck, and API/auth/SSE routers for the React SPA.
"""

from contextlib import asynccontextmanager
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware

load_dotenv()

import db
import state
from routers import auth_routes, jobs, cic
from routers import api as api_router

_is_prod = os.getenv("ENV") == "production"
_frontend_origins = [
    o.strip().rstrip("/")
    for o in os.getenv("FRONTEND_URL", "http://localhost:5173").split(",")
    if o.strip()
]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        state.init_caches()
    except Exception as exc:
        print(f"[startup] Failed to load Supabase caches: {exc}")
        raise
    yield
    db.close_client()


app = FastAPI(title="CheckPoint", lifespan=lifespan)

# CORS — required for the React SPA (Vercel) to talk to this backend (Railway).
# Credentials (session cookie) need explicit origin(s) + allow_credentials=True.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_frontend_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session cookie.
# SameSite=None is required so the Vercel SPA can send the cookie to the
# Railway backend on cross-origin API calls (fetch/axios with withCredentials).
# SameSite=None requires Secure=True, which works because Railway serves HTTPS.
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SECRET_KEY", ""),
    session_cookie="checkpoint_session",
    max_age=3600,
    https_only=_is_prod,
    same_site="none" if _is_prod else "lax",
)


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Routers ────────────────────────────────────────────────────────────────────

# JSON API (consumed by the React SPA)
app.include_router(api_router.router, prefix="/api")

# OAuth & SSE/stream routes used by the React SPA
app.include_router(auth_routes.router)
app.include_router(jobs.router)
app.include_router(cic.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
