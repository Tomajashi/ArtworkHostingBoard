"""Auth modes and shared FastAPI dependencies (spec section 9)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import logging
import os
import secrets
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache

from fastapi import HTTPException, Request

from ..settings import settings

log = logging.getLogger(__name__)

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


_key_lock = threading.Lock()
_generated_key: bytes | None = None


def _secret() -> bytes:
    """The cookie-signing key.

    A SESSION_SECRET left at the value shipped in .env.example is public knowledge, so it is
    ignored in favour of a random per-install key persisted in the data volume (shared by
    every API replica that mounts the same /data).
    """
    global _generated_key
    if settings.session_secret_is_set:
        return settings.session_secret.encode("utf-8")
    with _key_lock:
        if _generated_key is not None:
            return _generated_key
        key_file = settings.cache_dir / "session.key"
        try:
            key_file.parent.mkdir(parents=True, exist_ok=True)
            if key_file.is_file() and key_file.stat().st_size >= 32:
                _generated_key = key_file.read_bytes()
                return _generated_key
            key = secrets.token_bytes(32)
            key_file.write_bytes(key)
            with suppress(OSError):
                os.chmod(key_file, 0o600)
            _generated_key = key
        except OSError as exc:  # read-only /data: sessions last until the next restart
            log.warning("cannot persist session key (%s); logins reset on restart", exc)
            _generated_key = secrets.token_bytes(32)
        return _generated_key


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


@lru_cache(maxsize=8)
def _trusted_networks(raw: str) -> tuple:
    nets = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            nets.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            log.warning("ignoring invalid TRUSTED_PROXIES entry %r", part)
    return tuple(nets)


def from_trusted_proxy(request: Request) -> bool:
    nets = _trusted_networks(settings.trusted_proxies)
    if not nets:
        return True  # documented: only safe when the port is reachable via the proxy alone
    host = request.client.host if request.client else ""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(addr in net for net in nets)


def current_user(request: Request) -> Principal:
    mode = settings.auth_mode
    if mode == "none":
        return ANONYMOUS
    if mode == "proxy-header":
        header = settings.proxy_user_header or "x-forwarded-user"
        name = request.headers.get(header)
        if not name or not from_trusted_proxy(request):
            raise HTTPException(status_code=401, detail=f"missing auth header {header!r}")
        return Principal(name, authenticated=True)
    if mode == "password":
        name = read_token(request.cookies.get(SESSION_COOKIE))
        if not name:
            raise HTTPException(status_code=401, detail="login required")
        return Principal(name, authenticated=True)
    raise HTTPException(status_code=500, detail=f"unknown AUTH_MODE {mode!r}")


PUBLIC_PATHS = frozenset(
    {
        "/healthz",
        "/api/config",
        "/api/login",
        "/api/logout",
        "/api/setup",
        "/api/phone/ca.crt",  # a certificate is public; the phone needs it before signing in
        "/docs",
        "/redoc",
        "/openapi.json",
    }
)
# Everything that returns library content. The SPA shell and its JS/CSS stay public so the
# login page can load; images, crops and originals never do (except with AUTH_MODE=none).
PROTECTED_PREFIXES = ("/api/", "/thumbs/", "/crops/", "/files/")


def public_routes(path: str) -> bool:
    """Endpoints reachable before login."""
    return path in PUBLIC_PATHS or path.startswith("/docs/")


def needs_auth(path: str) -> bool:
    return not public_routes(path) and path.startswith(PROTECTED_PREFIXES)


def safe_mode_default(request: Request) -> bool:
    value = request.cookies.get(SAFE_MODE_COOKIE)
    if value is None:
        return settings.safe_mode_default
    return value == "1"
