"""Auth modes and shared FastAPI dependencies (spec section 9)."""

from __future__ import annotations

import base64
import collections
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
from urllib.parse import urlsplit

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
            key = secrets.token_bytes(32)
            try:
                fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                existing = b""
                for _ in range(10):
                    existing = key_file.read_bytes()
                    if len(existing) >= 32:
                        break
                    time.sleep(0.02)
                if len(existing) >= 32:
                    _generated_key = existing
                    return _generated_key
                key_file.write_bytes(key)
                with suppress(OSError):
                    os.chmod(key_file, 0o600)
                _generated_key = key
                return _generated_key
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(key)
            except Exception:
                with suppress(OSError):
                    key_file.unlink()
                raise
            with suppress(OSError):
                os.chmod(key_file, 0o600)
            _generated_key = key
        except OSError as exc:  # read-only /data: sessions last until the next restart
            log.warning("cannot persist session key (%s); logins reset on restart", exc)
            _generated_key = secrets.token_bytes(32)
        return _generated_key


_revoked_lock = threading.Lock()
_revoked_order: collections.deque[str] = collections.deque()
_revoked_sigs: set[str] = set()
_MAX_REVOKED = 2048

_pw_cache_lock = threading.Lock()
_pw_cache: tuple[float, str] | None = None
_PW_CACHE_TTL = 2.0


def _pw_tag(pw_hash: str) -> str:
    return hmac.new(_secret(), pw_hash.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def invalidate_password_cache() -> None:
    global _pw_cache
    with _pw_cache_lock:
        _pw_cache = None


def current_password_hash() -> str:
    """Return the active password hash with a short TTL cache to avoid per-thumb DB reads."""
    global _pw_cache
    if settings.password_hash:
        return settings.password_hash
    now = time.monotonic()
    with _pw_cache_lock:
        if _pw_cache is not None and now - _pw_cache[0] < _PW_CACHE_TTL:
            return _pw_cache[1]
    from ..db import SessionLocal
    from ..models import SettingKV

    with SessionLocal() as session:
        row = session.get(SettingKV, "password_hash")
        value = row.value if row else ""
    with _pw_cache_lock:
        _pw_cache = (now, value)
    return value


def _verify_signature_and_exp(token: str | None) -> tuple[str, str, str] | None:
    """Verify HMAC signature and expiry without consulting revocation or password tag."""
    if not token or "." not in token:
        return None
    body, _, signature = token.rpartition(".")
    if not signature:
        return None
    expected = base64.urlsafe_b64encode(
        hmac.new(_secret(), body.encode("utf-8"), hashlib.sha256).digest()
    ).decode()
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = base64.urlsafe_b64decode(body.encode("utf-8")).decode("utf-8")
        parts = payload.split("|")
        if len(parts) == 3:
            user, expires, tag = parts
        elif len(parts) == 2:
            user, expires = parts
            tag = ""
        else:
            return None
        exp_int = int(expires)
    except (ValueError, UnicodeDecodeError):
        return None
    if exp_int < int(time.time()):
        return None
    return user, tag, signature


def revoke_token(token: str | None) -> None:
    verified = _verify_signature_and_exp(token)
    if verified is None:
        return
    _, _, sig = verified
    with _revoked_lock:
        if sig in _revoked_sigs:
            return
        if len(_revoked_order) >= _MAX_REVOKED:
            oldest = _revoked_order.popleft()
            _revoked_sigs.discard(oldest)
        _revoked_order.append(sig)
        _revoked_sigs.add(sig)


def make_token(user: str, pw_hash: str = "") -> str:
    exp = int(time.time()) + SESSION_MAX_AGE
    raw = f"{user}|{exp}|{_pw_tag(pw_hash)}" if pw_hash else f"{user}|{exp}"
    body = base64.urlsafe_b64encode(raw.encode("utf-8"))
    signature = hmac.new(_secret(), body, hashlib.sha256).digest()
    return body.decode() + "." + base64.urlsafe_b64encode(signature).decode()


def read_token(token: str | None, expected_pw_hash: str | None = None) -> str | None:
    verified = _verify_signature_and_exp(token)
    if verified is None:
        return None
    user, tag, signature = verified
    with _revoked_lock:
        if signature in _revoked_sigs:
            return None
    if expected_pw_hash and (not tag or not hmac.compare_digest(tag, _pw_tag(expected_pw_hash))):
        return None
    return user


# --------------------------------------------------------------------------- request auth


@lru_cache(maxsize=8)
def _parse_trusted_proxies(raw: str) -> tuple[tuple, tuple[str, ...]]:
    nets = []
    invalid = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            nets.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            log.warning("invalid TRUSTED_PROXIES entry %r", part)
            invalid.append(part)
    return tuple(nets), tuple(invalid)


def _trusted_networks(raw: str) -> tuple:
    nets, _invalid = _parse_trusted_proxies(raw)
    return nets


def from_trusted_proxy(request: Request) -> bool:
    raw = settings.trusted_proxies.strip()
    if not raw:
        return True  # documented: only safe when the port is reachable via the proxy alone
    nets, invalid = _parse_trusted_proxies(settings.trusted_proxies)
    if invalid or not nets:
        log.error("TRUSTED_PROXIES=%r is invalid; failing closed", settings.trusted_proxies)
        return False
    host = request.client.host if request.client else ""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return any(addr in net for net in nets)


def is_trusted_proxy_peer(request: Request) -> bool:
    """True only when TRUSTED_PROXIES is explicitly configured and the peer matches it."""
    return bool(settings.trusted_proxies.strip()) and from_trusted_proxy(request)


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
        pw_hash = current_password_hash()
        if not pw_hash:
            raise HTTPException(status_code=401, detail="login required")
        name = read_token(request.cookies.get(SESSION_COOKIE), expected_pw_hash=pw_hash)
        if not name:
            raise HTTPException(status_code=401, detail="login required")
        return Principal(name, authenticated=True)
    raise HTTPException(status_code=500, detail=f"unknown AUTH_MODE {mode!r}")


def verify_csrf(request: Request) -> None:
    """Block cross-origin and cross-port (same-site) browser CSRF on mutating requests."""
    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return
    if request.headers.get("x-requested-with"):
        return
    sec_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_site and sec_site not in {"same-origin", "none"}:
        raise HTTPException(status_code=403, detail="cross-origin request blocked")
    allowed_origins = {o.strip().rstrip("/") for o in settings.cors_origins.split(",") if o.strip()}
    forwarded_host = (
        request.headers.get("x-forwarded-host") if is_trusted_proxy_peer(request) else ""
    )
    req_host = (forwarded_host or request.headers.get("host") or "").split(",")[0].strip().lower()
    origin = (request.headers.get("origin") or "").strip()
    if origin and origin.rstrip("/") not in allowed_origins:
        origin_host = urlsplit(origin).netloc.lower()
        if not origin_host or (req_host and origin_host != req_host):
            raise HTTPException(status_code=403, detail="cross-origin request blocked")
    elif not origin:
        referer = (request.headers.get("referer") or "").strip()
        if referer:
            ref_host = urlsplit(referer).netloc.lower()
            if not ref_host or (req_host and ref_host != req_host):
                raise HTTPException(status_code=403, detail="cross-origin request blocked")
    if SESSION_COOKIE in request.cookies:
        ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if ctype in {"text/plain", "application/x-www-form-urlencoded", "multipart/form-data"}:
            raise HTTPException(status_code=403, detail="csrf header required")


def cookie_secure_for(request: Request) -> bool:
    if settings.cookie_secure or request.url.scheme == "https":
        return True
    if not is_trusted_proxy_peer(request):
        return False
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return proto == "https"


def like_escape(value: str) -> str:
    """Escape SQL LIKE wildcards for ``escape='\\\\'`` clauses."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


PUBLIC_PATHS = frozenset(
    {
        "/healthz",
        "/api/config",
        "/api/login",
        "/api/logout",
        "/api/setup",
        "/api/phone/ca.crt",  # a certificate is public; the phone needs it before signing in
    }
)
# Everything that returns library content or API schema. The SPA shell and its JS/CSS stay
# public so the login page can load; images, crops and originals never do (except AUTH_MODE=none).
PROTECTED_PREFIXES = (
    "/api/",
    "/thumbs/",
    "/crops/",
    "/files/",
    "/docs",
    "/redoc",
    "/openapi.json",
)


def public_routes(path: str) -> bool:
    """Endpoints reachable before login."""
    return path in PUBLIC_PATHS


def needs_auth(path: str) -> bool:
    return not public_routes(path) and path.startswith(PROTECTED_PREFIXES)


def safe_mode_default(request: Request) -> bool:
    value = request.cookies.get(SAFE_MODE_COOKIE)
    if value is None:
        return settings.safe_mode_default
    return value == "1"
