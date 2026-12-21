"""Authentication routes: /login/google, /auth/callback, /logout."""

from fastapi import APIRouter
from starlette.requests import Request

import auth

router = APIRouter()


@router.get("/login/google")
async def login_google(request: Request):
    return await auth.login(request)


@router.get("/auth/callback", name="auth_callback")
async def auth_callback(request: Request):
    return await auth.auth_callback(request)


@router.get("/logout")
def logout(request: Request):
    return auth.logout(request)
