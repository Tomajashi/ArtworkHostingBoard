"""Auth modes and shared FastAPI dependencies (spec section 9)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time
from contextlib import suppress
from dataclasses import dataclass

from fastapi import HTTPException, Request

from ..settings import settings

SESSION_COOKIE = "board_session"
SAFE_MODE_COOKIE = "safe_mode"
SESSION_MAX_AGE = 60 * 60 * 24 * 30
PBKDF2_ITERATIONS = 240_000


@dataclass(frozen=True)
class Principal:
    name: str
    authenticated: bool


ANONYMOUS = Principal("anonymous", authenticated=False)


# --------------------------------------------------------------------------- password mode


def hash_password(password: str) -> str:
    """Store as ``pbkdf2_sha256$iterations$salt$hash`` so the hash is self-describing."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    salt_b64 = base64.urlsafe_b64encode(salt).decode()
    digest_b64 = base64.urlsafe_b64encode(digest).decode()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_b64}${digest_b64}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored or not password:
        return False
    try:
        scheme, iterations, salt, digest = stored.split("$", 3)
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), base64.urlsafe_b64decode(salt), int(iterations)
    )
    return hmac.compare_digest(base64.urlsafe_b64encode(candidate).decode(), digest)


def _secret() -> bytes:
    if settings.session_secret:
        return settings.session_secret.encode("utf-8")
    # Not secret material: a per-install key derived at first use, persisted in the data dir.
    key_file = settings.cache_dir / "session.key"
    key_file.parent.mkdir(parents=True, exist_ok=True)
    if key_file.is_file():
        return key_file.read_bytes()
    key = secrets.token_bytes(32)
    key_file.write_bytes(key)
    with suppress(OSError):
        os.chmod(key_file, 0o600)
    return key


def make_token(user: str) -> str:
    payload = f"{user}|{int(time.time()) + SESSION_MAX_AGE}".encode()
    body = base64.urlsafe_b64encode(payload)
    signature = hmac.new(_secret(), body, hashlib.sha256).digest()
    return body.decode() + "." + base64.urlsafe_b64encode(signature).decode()


def read_token(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    body, _, signature = token.rpartition(".")
    expected = base64.urlsafe_b64encode(
        hmac.new(_secret(), body.encode("utf-8"), hashlib.sha256).digest()
    ).decode()
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = base64.urlsafe_b64decode(body.encode("utf-8")).decode("utf-8")
        user, expires = payload.rsplit("|", 1)
    except (ValueError, UnicodeDecodeError):
        return None
    if int(expires) < int(time.time()):
        return None
    return user


# --------------------------------------------------------------------------- request auth


def current_user(request: Request) -> Principal:
    mode = settings.auth_mode
    if mode == "none":
        return ANONYMOUS
    if mode == "proxy-header":
        header = settings.proxy_user_header or "x-forwarded-user"
        name = request.headers.get(header)
        if not name:
            raise HTTPException(status_code=401, detail=f"missing auth header {header!r}")
        return Principal(name, authenticated=True)
    if mode == "password":
        name = read_token(request.cookies.get(SESSION_COOKIE))
        if not name:
            raise HTTPException(status_code=401, detail="login required")
        return Principal(name, authenticated=True)
    raise HTTPException(status_code=500, detail=f"unknown AUTH_MODE {mode!r}")


def public_routes(path: str) -> bool:
    """Endpoints reachable before login."""
    return path in {
        "/healthz",
        "/api/config",
        "/api/login",
        "/docs",
        "/redoc",
        "/openapi.json",
    } or path.startswith("/thumbs/")


def safe_mode_default(request: Request) -> bool:
    value = request.cookies.get(SAFE_MODE_COOKIE)
    if value is None:
        return settings.safe_mode_default
    return value == "1"
