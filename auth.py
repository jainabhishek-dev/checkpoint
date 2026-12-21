from __future__ import annotations

import os
from urllib.parse import quote_plus
from dotenv import load_dotenv
from authlib.integrations.starlette_client import OAuth

load_dotenv()

from starlette.requests import Request
from fastapi.responses import RedirectResponse

oauth = OAuth()
oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={
        "scope": (
            "openid email profile "
            "https://www.googleapis.com/auth/drive "
            "https://www.googleapis.com/auth/documents.readonly "
            "https://www.googleapis.com/auth/presentations.readonly"
        ),
        "prompt": "select_account consent",
        "access_type": "offline",
    },
)


def _primary_frontend_url() -> str:
    raw = os.getenv("FRONTEND_URL", "")
    first = raw.split(",")[0].strip().rstrip("/") if raw else ""
    return first


async def login(request: Request) -> RedirectResponse:
    redirect_uri = str(request.url_for("auth_callback"))
    # Railway terminates TLS at its proxy — force https:// in production so
    # redirect_uri always matches Google's registered Authorized Redirect URI.
    if os.getenv("ENV") == "production" and redirect_uri.startswith("http://"):
        redirect_uri = "https://" + redirect_uri[7:]
    return await oauth.google.authorize_redirect(request, redirect_uri)


async def auth_callback(request: Request) -> RedirectResponse:
    frontend_url = _primary_frontend_url()
    try:
        token = await oauth.google.authorize_access_token(request)
    except Exception as exc:
        error_msg = quote_plus(f"Authentication failed: {str(exc)[:120]}")
        request.session.clear()
        return RedirectResponse(url=f"{frontend_url}/login?error={error_msg}")

    user_info = token.get("userinfo") or {}
    request.session["token"] = dict(token)
    request.session["user"] = {
        "email": user_info.get("email", ""),
        "name": user_info.get("name", ""),
        "picture": user_info.get("picture", ""),
    }
    return RedirectResponse(url=f"{frontend_url}/" if frontend_url else "/")


def logout(request: Request) -> RedirectResponse:
    request.session.clear()
    frontend_url = _primary_frontend_url()
    return RedirectResponse(url=f"{frontend_url}/login" if frontend_url else "/login")


def get_current_user(request: Request) -> dict | None:
    return request.session.get("user")


def get_token(request: Request) -> dict | None:
    return request.session.get("token")
