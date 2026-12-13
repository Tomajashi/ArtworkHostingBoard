"""System endpoints: health, auth, stats, queue control, settings, models, rules."""

from __future__ import annotations

import collections
import datetime as dt
import hmac
import logging
import os
import secrets
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import overrides
from ..db import SessionLocal, engine, get_session
from ..enums import JobStatus, JobType, TagCategory
from ..ml.store import REGISTRY, delete_model, disk_usage, gpu_hardware_info, registry_summary
from ..models import ArtistRule, Cluster, Detection, Image, Job, SettingKV, Stats, Tag
from ..overrides import BOOL_KEYS, CHOICE_KEYS, DEFAULTS, NUMERIC_KEYS
from ..pipeline import queue
from ..pipeline.artist_rules import validate_regex
from ..pipeline.gc import last_gc_summary
from ..search.query import RATING_LEVELS, SORTS
from ..settings import settings
from ..tasks.handlers import compute_stats, reset_models
from ..tasks.worker import set_worker_paused, worker_paused, worker_status
from .deps import (
    SESSION_COOKIE,
    SESSION_MAX_AGE,
    _parse_trusted_proxies,
    cookie_secure_for,
    current_user,
    hash_password,
    invalidate_password_cache,
    is_trusted_proxy_peer,
    make_token,
    revoke_token,
    verify_password,
)
from .schemas import (
    ArtistRuleInput,
    EnqueueInput,
    JobOut,
    LoginInput,
    PasswordChange,
    SettingsPatch,
    SetupInput,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["system"])
Db = Annotated[Session, Depends(get_session)]

VERSION = "0.2.0"


# ---------------------------------------------------------------------------- health / auth


@router.get("/healthz")
def healthz() -> dict[str, str]:
    try:
        with engine.connect() as conn:
            conn.execute(text("select 1"))
    except Exception as exc:  # pragma: no cover - depends on infra
        log.warning("healthz database check failed: %s", exc)
        raise HTTPException(status_code=503, detail="database unavailable") from exc
    return {"status": "ok", "database": "ok"}


PASSWORD_KEY = "password_hash"

_auth_rate_lock = threading.Lock()
_auth_failures: collections.OrderedDict[str, collections.deque[float]] = collections.OrderedDict()
_AUTH_WINDOW_SECONDS = 60.0
_AUTH_MAX_FAILURES = 8

_setup_token_lock = threading.Lock()
_setup_token: str | None = None


def _setup_token_path() -> Path:
    return settings.cache_dir / "setup.token"


def ensure_setup_token() -> str:
    """Return the one-time first-run setup code, generating and logging it once."""
    global _setup_token
    with _setup_token_lock:
        if _setup_token is not None:
            return _setup_token
        token_file = _setup_token_path()
        with suppress(OSError):
            if token_file.is_file():
                existing = token_file.read_text(encoding="utf-8").strip()
                if existing:
                    _setup_token = existing
                    return _setup_token
        token = secrets.token_urlsafe(18)
        try:
            token_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(token)
            except Exception:
                with suppress(OSError):
                    token_file.unlink()
                raise
        except FileExistsError:
            with suppress(OSError):
                existing = token_file.read_text(encoding="utf-8").strip()
                if existing:
                    _setup_token = existing
                    return _setup_token
        except OSError:
            pass
        _setup_token = token
        log.warning(
            "FIRST-RUN SETUP CODE: %s (enter this in the browser to set the password, "
            "or pre-seed PASSWORD_HASH via `board passwd`)",
            token,
        )
        return token


def clear_setup_token() -> None:
    global _setup_token
    with _setup_token_lock:
        _setup_token = None
        with suppress(OSError):
            _setup_token_path().unlink()


def _client_ip(request: Request) -> str:
    if is_trusted_proxy_peer(request):
        xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        if xff:
            return xff
    return request.client.host if request.client else "unknown"


def _check_auth_rate(ip: str) -> None:
    now = time.monotonic()
    with _auth_rate_lock:
        bucket = _auth_failures.get(ip)
        if not bucket:
            return
        while bucket and now - bucket[0] > _AUTH_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= _AUTH_MAX_FAILURES:
            retry_after = max(1, int(_AUTH_WINDOW_SECONDS - (now - bucket[0])))
            raise HTTPException(
                status_code=429,
                detail="too many failed attempts; try again shortly",
                headers={"Retry-After": str(retry_after)},
            )


def _record_auth_failure(ip: str) -> None:
    now = time.monotonic()
    with _auth_rate_lock:
        bucket = _auth_failures.get(ip)
        if bucket is None:
            bucket = collections.deque()
            _auth_failures[ip] = bucket
        while bucket and now - bucket[0] > _AUTH_WINDOW_SECONDS:
            bucket.popleft()
        bucket.append(now)
        _auth_failures.move_to_end(ip)
        if len(_auth_failures) > 4096:
            expired = [
                k
                for k, dq in _auth_failures.items()
                if not dq or (now - dq[-1] > _AUTH_WINDOW_SECONDS)
            ]
            for k in expired:
                _auth_failures.pop(k, None)
            while len(_auth_failures) > 4096:
                _auth_failures.popitem(last=False)


def _clear_auth_failures(ip: str) -> None:
    with _auth_rate_lock:
        _auth_failures.pop(ip, None)


def stored_password_hash(session: Session) -> str:
    """PASSWORD_HASH from the environment wins; otherwise the one set in the first-run UI."""
    if settings.password_hash:
        return settings.password_hash
    row = session.get(SettingKV, PASSWORD_KEY)
    return row.value if row else ""


def _issue_session(request: Request, response: Response, pw_hash: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        make_token("owner", pw_hash),
        max_age=SESSION_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=cookie_secure_for(request),
    )


@router.get("/api/config")
def public_config(session: Db) -> dict[str, Any]:
    """Everything the SPA needs before it can authenticate."""
    overrides.refresh_overrides_if_stale(session)
    needs_setup = settings.auth_mode == "password" and not stored_password_hash(session)
    if needs_setup:
        ensure_setup_token()
    return {
        "version": VERSION,
        "auth_mode": settings.auth_mode,
        "needs_setup": needs_setup,
        # only the state: where the share is and why it fails is for signed-in users
        "library": _library_brief(session),
        "safe_mode_default": settings.safe_mode_default,
        "safe_rating_ceiling": settings.safe_rating_ceiling,
        "page_size_default": settings.page_size_default,
        "page_size_max": settings.page_size_max,
        "tag_categories": [c.value for c in TagCategory],
        "job_types": [j.value for j in JobType],
        "sorts": sorted(SORTS),
        "rating_levels": list(RATING_LEVELS),
        "safe_mode_style": settings.safe_mode_style,
        "thumb_size": settings.thumb_size,
        "preview_size": settings.preview_size,
        "inbox_min_size": settings.inbox_min_size,
        "tagger_models": sorted(k for k, s in REGISTRY.items() if s.kind == "tagger"),
    }


def _library_brief(session: Session) -> dict[str, Any]:
    from ..pipeline.location import library_state
    from .routes_location import needs_library_setup

    state = library_state()
    return {
        "state": state.get("state"),
        "managed": bool(state.get("managed")),
        "since": state.get("since"),
        "needs_setup": needs_library_setup(session),
    }


@router.get("/api/me")
def whoami(request: Request) -> dict[str, Any]:
    user = getattr(request.state, "user", None) or current_user(request)
    return {"user": user.name, "authenticated": user.authenticated, "auth_mode": settings.auth_mode}


@router.post("/api/login")
def login(request: Request, body: LoginInput, response: Response) -> dict[str, Any]:
    if settings.auth_mode != "password":
        raise HTTPException(
            status_code=400,
            detail=f"auth_mode is {settings.auth_mode}; the password login is disabled",
        )
    ip = _client_ip(request)
    _check_auth_rate(ip)
    with SessionLocal() as session:
        pw_hash = stored_password_hash(session)
    if not verify_password(body.password, pw_hash):
        log.warning("failed login attempt from %s", ip)
        _record_auth_failure(ip)
        raise HTTPException(status_code=401, detail="invalid password")
    _clear_auth_failures(ip)
    invalidate_password_cache()
    _issue_session(request, response, pw_hash)
    return {"ok": True, "user": "owner"}


@router.post("/api/setup")
def first_run_setup(
    request: Request, session: Db, body: SetupInput, response: Response
) -> dict[str, Any]:
    """First visit with AUTH_MODE=password and no PASSWORD_HASH: choose the password."""
    if settings.auth_mode != "password" or stored_password_hash(session):
        raise HTTPException(status_code=409, detail="a password is already configured")
    ip = _client_ip(request)
    _check_auth_rate(ip)
    expected = ensure_setup_token()
    if not body.setup_token or not hmac.compare_digest(body.setup_token.strip(), expected):
        _record_auth_failure(ip)
        raise HTTPException(status_code=403, detail="invalid setup code; check the server logs")
    if len(body.password) < 8:
        raise HTTPException(status_code=422, detail="use at least 8 characters")
    pw_hash = hash_password(body.password)
    session.add(SettingKV(key=PASSWORD_KEY, value=pw_hash))
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail="a password is already configured") from exc
    _clear_auth_failures(ip)
    clear_setup_token()
    invalidate_password_cache()
    _issue_session(request, response, pw_hash)
    return {"ok": True, "user": "owner"}


@router.post("/api/password")
def change_password(request: Request, body: PasswordChange, response: Response) -> dict[str, Any]:
    """Change the UI-managed password (a PASSWORD_HASH from .env must be changed there)."""
    if settings.password_hash:
        raise HTTPException(status_code=409, detail="password is set by PASSWORD_HASH in .env")
    ip = _client_ip(request)
    _check_auth_rate(ip)
    with SessionLocal() as session:
        current_hash = stored_password_hash(session)
    if not verify_password(body.current, current_hash):
        _record_auth_failure(ip)
        raise HTTPException(status_code=401, detail="current password is wrong")
    if len(body.new) < 8:
        raise HTTPException(status_code=422, detail="use at least 8 characters")
    new_hash = hash_password(body.new)
    with SessionLocal() as session:
        row = session.get(SettingKV, PASSWORD_KEY)
        if row is None:
            session.add(SettingKV(key=PASSWORD_KEY, value=new_hash))
        else:
            row.value = new_hash
        session.commit()
    _clear_auth_failures(ip)
    invalidate_password_cache()
    _issue_session(request, response, new_hash)
    return {"ok": True}


@router.post("/api/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    revoke_token(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(
        SESSION_COOKIE,
        httponly=True,
        samesite="lax",
        secure=cookie_secure_for(request),
    )
    return {"ok": True}


# ---------------------------------------------------------------------------- stats / queue


def _queue_counts(session: Session) -> dict[str, int]:
    counts = {status.value: 0 for status in JobStatus}
    for status, total in session.execute(
        select(Job.status, func.count()).group_by(Job.status)
    ).all():
        key = status.value if hasattr(status, "value") else str(status)
        counts[key] = int(total)
    return counts


def _by_type(session: Session, statuses: list[JobStatus]) -> list[dict[str, Any]]:
    rows = session.execute(
        select(Job.type, func.count())
        .where(Job.status.in_(statuses))
        .group_by(Job.type)
        .order_by(func.count().desc())
    ).all()
    out = []
    for job_type, total in rows:
        key = job_type.value if hasattr(job_type, "value") else str(job_type)
        out.append({"type": key, "count": int(total)})
    return out


STATS_REFRESH_COOLDOWN_SECONDS = 20.0


@router.get("/api/stats")
def stats_snapshot(session: Db, refresh: bool = False) -> dict[str, Any]:
    row = session.get(Stats, 1)
    data = row.data if (row and row.data) else None
    should_refresh = data is None
    if refresh and not should_refresh and row is not None:
        updated = row.updated_at
        if updated is None:
            should_refresh = True
        else:
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=dt.UTC)
            age = (dt.datetime.now(dt.UTC) - updated).total_seconds()
            should_refresh = age >= STATS_REFRESH_COOLDOWN_SECONDS
    if should_refresh:
        data = compute_stats(session)
        now = dt.datetime.now(dt.UTC)
        if row is None:
            row = Stats(id=1, data=data, updated_at=now)
            session.add(row)
        else:
            row.data = data
            row.updated_at = now
        session.commit()
    data["queue"] = _queue_counts(session)
    data["by_stage"] = _by_type(session, [JobStatus.pending, JobStatus.running])
    data["failed_by_stage"] = _by_type(session, [JobStatus.failed])
    data["worker_paused"] = worker_paused(session)
    data["worker"] = worker_status(session)
    data["eta"] = _eta(session)
    return data


def _eta(session: Session) -> dict[str, Any]:
    """Rough throughput/ETA per stage from the last hour of finished jobs."""
    since = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1)
    out: dict[str, Any] = {}
    for job_type in (JobType.tag, JobType.detect, JobType.embed):
        done = session.execute(
            select(func.count())
            .select_from(Job)
            .where(Job.type == job_type, Job.status == JobStatus.done, Job.finished_at >= since)
        ).scalar_one()
        pending = session.execute(
            select(func.count())
            .select_from(Job)
            .where(Job.type == job_type, Job.status.in_([JobStatus.pending, JobStatus.running]))
        ).scalar_one()
        per_hour = int(done or 0)
        out[job_type.value] = {
            "per_hour": per_hour,
            "pending": int(pending or 0),
            "eta_hours": round(pending / per_hour, 1) if per_hour and pending else None,
        }
    return out


@router.get("/api/queue")
def list_queue(
    session: Db,
    status: str | None = Query(None),
    type: str | None = Query(None, alias="type"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    stmt = select(Job)
    if status:
        try:
            stmt = stmt.where(Job.status == JobStatus(status))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if type:
        try:
            stmt = stmt.where(Job.type == JobType(type))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    total = int(session.execute(select(func.count()).select_from(stmt.subquery())).scalar() or 0)
    rows = (
        session.execute(
            stmt.order_by(Job.priority.asc(), Job.run_after.asc(), Job.id.asc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "paused": worker_paused(session),
        "counts": _queue_counts(session),
        "items": [JobOut.model_validate(job) for job in rows],
    }


@router.get("/api/queue/running")
def running_jobs(session: Db) -> list[JobOut]:
    rows = (
        session.execute(
            select(Job).where(Job.status == JobStatus.running).order_by(Job.started_at.desc())
        )
        .scalars()
        .all()
    )
    return [JobOut.model_validate(job) for job in rows]


def _set_paused(session: Session, value: bool) -> dict[str, Any]:
    set_worker_paused(session, value)
    return {"paused": value, "worker_paused": worker_paused(session)}


@router.post("/api/queue/pause")
def pause_queue(session: Db) -> dict[str, Any]:
    """Stop claiming new work and park every queued job (spec section 8)."""
    parked = queue.pause_all(session)
    session.commit()
    result = _set_paused(session, True)
    result["parked"] = parked
    return result


@router.post("/api/queue/resume")
def resume_queue(session: Db) -> dict[str, Any]:
    restored = queue.resume_all(session)
    session.commit()
    result = _set_paused(session, False)
    result["resumed"] = restored
    return result


@router.post("/api/queue/cancel")
def cancel_queue(session: Db) -> dict[str, Any]:
    cancelled = queue.cancel_all(session)
    session.commit()
    return {"cancelled": cancelled}


@router.post("/api/queue/retry-failed")
def retry_failed(session: Db) -> dict[str, int]:
    now = dt.datetime.now(dt.UTC)
    open_keys = set(
        session.execute(
            select(Job.dedupe_key).where(
                Job.dedupe_key.isnot(None),
                Job.status.in_([JobStatus.pending, JobStatus.running, JobStatus.paused]),
            )
        ).scalars()
    )
    failed_rows = (
        session.execute(select(Job).where(Job.status == JobStatus.failed).order_by(Job.id.desc()))
        .scalars()
        .all()
    )
    retried = 0
    seen_keys: set[str] = set()
    for job in failed_rows:
        if job.dedupe_key:
            if job.dedupe_key in open_keys or job.dedupe_key in seen_keys:
                continue
            seen_keys.add(job.dedupe_key)
        job.status = JobStatus.pending
        job.attempts = 0
        job.error = None
        job.run_after = now
        retried += 1
    session.commit()
    return {"retried": retried}


@router.delete("/api/queue/failed")
def clear_failed(session: Db) -> dict[str, int]:
    result = session.execute(delete(Job).where(Job.status == JobStatus.failed))
    session.commit()
    return {"deleted": int(result.rowcount or 0)}


@router.get("/api/jobs/{job_id}", response_model=JobOut)
def get_job(session: Db, job_id: int) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@router.post("/api/jobs/{job_id}/cancel", response_model=JobOut)
def cancel_job(session: Db, job_id: int) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status not in (JobStatus.pending, JobStatus.running):
        raise HTTPException(status_code=409, detail=f"job is {job.status.value}")
    job.status = JobStatus.cancelled
    job.finished_at = dt.datetime.now(dt.UTC)
    session.commit()
    return job


@router.post("/api/jobs/{job_id}/retry", response_model=JobOut)
def retry_job(session: Db, job_id: int) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status not in (JobStatus.failed, JobStatus.cancelled):
        raise HTTPException(status_code=409, detail=f"job is {job.status.value}")
    if job.dedupe_key and queue.has_open(session, job.dedupe_key):
        raise HTTPException(status_code=409, detail="an equivalent job is already queued")
    job.status = JobStatus.pending
    job.attempts = 0
    job.error = None
    job.run_after = dt.datetime.now(dt.UTC)
    session.commit()
    return job


@router.delete("/api/jobs/{job_id}")
def delete_job(session: Db, job_id: int) -> dict[str, Any]:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job.status in (JobStatus.pending, JobStatus.running):
        raise HTTPException(status_code=409, detail="cancel the job before deleting it")
    session.delete(job)
    session.commit()
    return {"ok": True}


# ---------------------------------------------------------------------------- enqueue


def _enqueue(
    session: Session,
    job_type: JobType,
    payload: dict[str, Any],
    *,
    priority: int = 50,
    dedupe_key: str | None = None,
) -> dict[str, Any]:
    job = queue.enqueue(session, job_type, payload, priority=priority, dedupe_key=dedupe_key)
    session.commit()
    if job is None:
        return {"queued": False, "reason": "an identical job is already waiting"}
    return {"queued": True, "job": JobOut.model_validate(job)}


_ALLOWED_ENQUEUE_TYPES = frozenset({JobType.stats, JobType.cluster, JobType.gc})


@router.post("/api/enqueue")
def enqueue_generic(session: Db, body: EnqueueInput) -> dict[str, Any]:
    try:
        job_type = JobType(body.type)
    except ValueError as exc:
        choices = ", ".join(sorted(j.value for j in _ALLOWED_ENQUEUE_TYPES))
        raise HTTPException(status_code=422, detail=f"unknown job type; use: {choices}") from exc
    if job_type not in _ALLOWED_ENQUEUE_TYPES:
        choices = ", ".join(sorted(j.value for j in _ALLOWED_ENQUEUE_TYPES))
        raise HTTPException(status_code=422, detail=f"unsupported job type; use: {choices}")
    return _enqueue(
        session,
        job_type,
        {},
        priority=body.priority,
        dedupe_key=f"api:{job_type.value}",
    )


@router.post("/api/scan")
def scan_now(
    session: Db,
    rescan: bool = Query(False, description="re-hash every file, ignoring size/mtime"),
    force_missing: bool = Query(
        False, description="flag missing files even if the unmounted-share guard trips"
    ),
    folder: str | None = Query(None, description="only this library-relative folder"),
) -> dict[str, Any]:
    payload: dict[str, Any] = {"force_missing": force_missing}
    if folder:
        from ..search.query import library_prefix

        root = library_prefix(folder)
        lib_root = settings.library_path.resolve()
        resolved = Path(root).resolve()
        if ".." in root.split("/") or not resolved.is_relative_to(lib_root):
            raise HTTPException(status_code=422, detail="folder must stay inside the library")
        payload["root"] = resolved.as_posix()
    job_type = JobType.rescan if rescan else JobType.scan
    key = "rescan" if rescan else ("scan" if not folder else f"scan:{folder}")
    # The scheduler keeps a future-dated scan queued; "scan now" just pulls it forward.
    pending = session.execute(
        select(Job).where(Job.dedupe_key == key, Job.status == JobStatus.pending)
    ).scalar_one_or_none()
    if pending is not None:
        pending.run_after = dt.datetime.now(dt.UTC)
        pending.payload = {**(pending.payload or {}), **payload}
        pending.priority = 20
        session.commit()
        return {"queued": True, "job": JobOut.model_validate(pending)}
    return _enqueue(session, job_type, payload, priority=20, dedupe_key=key)


@router.post("/api/backfill")
def backfill(
    session: Db,
    stages: str = Query("tag,detect,embed"),
    limit: int | None = Query(None, ge=1),
    outdated: bool = Query(False, description="also re-run images made by an older model"),
) -> dict[str, Any]:
    wanted = tuple(s.strip() for s in stages.split(",") if s.strip())
    valid = {s.value for s in (JobType.tag, JobType.detect, JobType.embed)}
    bad = [s for s in wanted if s not in valid]
    if bad:
        raise HTTPException(status_code=422, detail=f"unknown stage(s): {', '.join(bad)}")
    return _enqueue(
        session,
        JobType.backfill,
        {"stages": list(wanted), "limit": limit, "outdated": outdated},
        priority=60,
        dedupe_key="backfill",
    )


@router.post("/api/export")
def export_now(
    session: Db,
    by: str = Query("character", description="comma list: character,artist,series"),
    sidecars: bool = Query(False, description="also write <id>.json tag files"),
    limit: int | None = Query(None, ge=1),
) -> dict[str, Any]:
    if not settings.export_path:
        raise HTTPException(status_code=409, detail="EXPORT_PATH is not configured")
    wanted = [b.strip() for b in by.split(",") if b.strip()]
    bad = [b for b in wanted if b not in ("character", "artist", "series")]
    if bad or not wanted:
        raise HTTPException(status_code=422, detail="by must be character, artist and/or series")
    return _enqueue(
        session,
        JobType.export,
        {"by": wanted, "sidecars": sidecars, "limit": limit},
        priority=40,
        dedupe_key="export",
    )


@router.post("/api/dedup")
def dedup_now(session: Db) -> dict[str, Any]:
    return _enqueue(session, JobType.dedup, {}, priority=30, dedupe_key="dedup")


@router.post("/api/cluster")
def cluster_now(session: Db, limit: int | None = Query(None, ge=1)) -> dict[str, Any]:
    return _enqueue(session, JobType.cluster, {"limit": limit}, priority=70, dedupe_key="cluster")


def _pull_or_enqueue_gc(session: Session, reason: str, *, priority: int) -> tuple[bool, Job | None]:
    """Pull a scheduled future GC job forward, or enqueue a new one."""
    pending = session.execute(
        select(Job).where(Job.dedupe_key == "gc", Job.status == JobStatus.pending)
    ).scalar_one_or_none()
    if pending is not None:
        pending.run_after = dt.datetime.now(dt.UTC)
        pending.payload = {**(pending.payload or {}), "reason": reason}
        pending.priority = min(pending.priority, priority)
        return True, pending
    job = queue.enqueue(session, JobType.gc, {"reason": reason}, dedupe_key="gc", priority=priority)
    return job is not None, job


@router.post("/api/gc")
def gc_now(session: Db) -> dict[str, Any]:
    queued, job = _pull_or_enqueue_gc(session, "manual", priority=35)
    session.commit()
    if not queued or job is None:
        return {"queued": False, "reason": "an identical job is already waiting"}
    return {"queued": True, "job": JobOut.model_validate(job)}


# ---------------------------------------------------------------------------- settings


def _settings_schema() -> list[dict[str, Any]]:
    """Describes each tunable so the UI can render the right input."""
    fields: list[dict[str, Any]] = []
    for key, (_kind, low, high) in NUMERIC_KEYS.items():
        kind = "int" if _kind == "int" else "float"
        fields.append(
            {
                "key": key,
                "kind": kind,
                "min": low,
                "max": high,
                "default": DEFAULTS.get(key),
            }
        )
    for key, choices in CHOICE_KEYS.items():
        fields.append(
            {
                "key": key,
                "kind": "choice",
                "choices": list(choices),
                "default": DEFAULTS.get(key),
            }
        )
    for key in BOOL_KEYS:
        fields.append({"key": key, "kind": "bool", "default": DEFAULTS.get(key)})
    fields.sort(key=lambda f: f["key"])
    return fields


@router.get("/api/settings")
def get_settings_page(session: Db) -> dict[str, Any]:
    stored = overrides.apply_overrides(session)
    live = overrides.current_values()
    return {
        "values": live,
        "overrides": stored,
        "defaults": dict(DEFAULTS),
        "schema": _settings_schema(),
    }


@router.put("/api/settings")
def patch_settings(session: Db, body: SettingsPatch) -> dict[str, Any]:
    if not body.values:
        raise HTTPException(status_code=422, detail="no values supplied")
    applied, rejected = overrides.set_overrides(session, body.values)
    if any(key in overrides.RELOAD_KEYS for key in applied):
        reset_models()
    jobs: dict[str, Any] = {}
    if any(key in overrides.RETHRESHOLD_KEYS for key in applied):
        job = queue.enqueue(
            session,
            JobType.backfill,
            {"rethreshold": True},
            dedupe_key="rethreshold",
            priority=55,
        )
        jobs["rethreshold"] = job.id if job else None
    if "scan_folders" in applied:  # index newly chosen folders, regroup what is visible
        # the scheduler keeps a future-dated scan queued: pull it forward
        pending = session.execute(
            select(Job).where(Job.dedupe_key == "scan", Job.status == JobStatus.pending)
        ).scalar_one_or_none()
        if pending is not None:
            pending.run_after = dt.datetime.now(dt.UTC)
            jobs["scan"] = pending.id
        else:
            job = queue.enqueue(
                session, JobType.scan, {"reason": "folders changed"}, dedupe_key="scan", priority=20
            )
            jobs["scan"] = job.id if job else None
        job = queue.enqueue(session, JobType.dedup, {}, dedupe_key="dedup", priority=26)
        jobs["dedup"] = job.id if job else None
    if applied.get("saucenao_enabled") is False:  # switched off: nothing more is uploaded
        from ..pipeline import saucenao

        jobs["saucenao_cancelled"] = saucenao.cancel_queued(
            session, "SauceNAO search was switched off"
        )
    if any(key.startswith("assign_") for key in applied):
        job = queue.enqueue(
            session,
            JobType.assign,
            {"reason": "thresholds changed"},
            dedupe_key="assign",
            priority=40,
        )
        jobs["assign"] = job.id if job else None
    if any(
        key in applied
        for key in ("thumb_size", "preview_size", "preview_cache_max_mb", "gc_prune_missing_days")
    ):
        _queued, gc_job = _pull_or_enqueue_gc(session, "settings changed", priority=60)
        jobs["gc"] = gc_job.id if gc_job else None
    session.commit()
    return {"applied": applied, "rejected": rejected, "jobs": jobs}


@router.delete("/api/settings/{key}")
def reset_setting(session: Db, key: str) -> dict[str, Any]:
    if key not in overrides.RUNTIME_KEYS:
        raise HTTPException(status_code=404, detail="unknown setting")
    removed = overrides.clear_override(session, key)
    setattr(settings, key, overrides.DEFAULTS[key])
    overrides.apply_overrides(session)
    if key in overrides.RELOAD_KEYS:
        reset_models()
    return {"ok": removed}


# ---------------------------------------------------------------------------- models


@router.get("/api/models")
def list_models() -> dict[str, Any]:
    return {
        "models": registry_summary(),
        "disk_bytes": disk_usage(),
        "models_path": str(settings.models_path),
        "allow_download": settings.allow_model_download,
        "use_gpu": settings.use_gpu,
        "providers": list(settings.onnx_providers),
        "selected": {key: getattr(settings, key) for key in overrides.MODEL_KEYS},
        "keys": {
            kind: sorted(k for k, s in REGISTRY.items() if s.kind == kind)
            for kind in ("tagger", "detector", "embedder")
        },
    }


@router.delete("/api/models/{key}")
def remove_model(key: str) -> dict[str, Any]:
    if key not in REGISTRY:
        raise HTTPException(status_code=404, detail="unknown model key")
    if not delete_model(key):
        raise HTTPException(status_code=404, detail="model directory not found")
    reset_models()
    return {"ok": True}


@router.post("/api/models/reset")
def reload_models() -> dict[str, bool]:
    """Drop cached ONNX sessions so the next job picks up new model settings."""
    reset_models()
    return {"ok": True}


# --------------------------------------------------------------------- artist rules


@router.get("/api/rules")
def list_rules(session: Db) -> list[dict[str, Any]]:
    rows = (
        session.execute(
            select(ArtistRule).order_by(ArtistRule.priority.asc(), ArtistRule.name.asc())
        )
        .scalars()
        .all()
    )
    return [_rule_out(rule) for rule in rows]


def _rule_out(rule: ArtistRule) -> dict[str, Any]:
    return {
        "id": rule.id,
        "name": rule.name,
        "kind": rule.kind,
        "pattern": rule.pattern,
        "group": rule.group,
        "enabled": rule.enabled,
        "priority": rule.priority,
    }


@router.post("/api/rules")
def create_rule(session: Db, body: ArtistRuleInput) -> dict[str, Any]:
    try:
        validate_regex(body.pattern)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"invalid regex: {exc}") from exc
    rule = ArtistRule(
        name=body.name,
        kind=body.kind,
        pattern=body.pattern,
        group=body.group,
        enabled=body.enabled,
        priority=body.priority,
    )
    session.add(rule)
    session.commit()
    return _rule_out(rule)


@router.put("/api/rules/{rule_id}")
def update_rule(session: Db, rule_id: int, body: ArtistRuleInput) -> dict[str, Any]:
    rule = session.get(ArtistRule, rule_id)
    if rule is None:
        raise HTTPException(status_code=404, detail="rule not found")
    try:
        validate_regex(body.pattern)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"invalid regex: {exc}") from exc
    rule.name = body.name
    rule.kind = body.kind
    rule.pattern = body.pattern
    rule.group = body.group
    rule.enabled = body.enabled
    rule.priority = body.priority
    session.commit()
    return _rule_out(rule)


@router.delete("/api/rules/{rule_id}")
def delete_rule(session: Db, rule_id: int) -> dict[str, bool]:
    rule = session.get(ArtistRule, rule_id)
    if rule is None:
        raise HTTPException(status_code=404, detail="rule not found")
    session.delete(rule)
    session.commit()
    return {"ok": True}


@router.post("/api/rules/apply")
def apply_rule(session: Db, limit: int | None = Query(None, ge=1)) -> dict[str, Any]:
    return _enqueue(
        session,
        JobType.artist_import,
        {"limit": limit},
        priority=45,
        dedupe_key="artist_import",
    )


@router.post("/api/rules/bulk-assign")
def bulk_assign(
    session: Db,
    folder: str = Query(..., min_length=1),
    artist: str = Query(..., min_length=1),
    limit: int | None = Query(None, ge=1),
) -> dict[str, Any]:
    from ..pipeline.artist_rules import bulk_assign_folder

    try:
        tagged = bulk_assign_folder(session, folder, artist, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"images": tagged, "artist": artist, "folder": folder}


# --------------------------------------------------------------------- system info


@router.get("/api/system/info")
def system_info(session: Db, user: Annotated[Any, Depends(current_user)]) -> dict[str, Any]:
    overrides.refresh_overrides_if_stale(session)
    return {
        "version": VERSION,
        "user": user.name,
        "authenticated": user.authenticated,
        "auth_mode": settings.auth_mode,
        "paths": {
            "library": str(settings.library_path),
            "data": str(settings.data_path),
            "models": str(settings.models_path),
            "export": str(settings.export_path) if settings.export_path else None,
            "thumbs": str(settings.thumb_dir),
        },
        "database": engine.dialect.name,
        "library_readable": _library_readable(),
        "warnings": _config_warnings(),
        "gpu": settings.use_gpu,
        "gpu_info": gpu_hardware_info(),
        "providers": list(settings.onnx_providers),
        "models": {key: getattr(settings, key) for key in overrides.MODEL_KEYS},
        "worker": {
            **worker_status(session),
            "paused": worker_paused(session),
            "concurrency": settings.worker_concurrency,
            "throttle_ms": settings.worker_throttle_ms,
            "scan_interval_minutes": settings.scan_interval_minutes,
        },
        "gc": last_gc_summary(session),
        "counts": {
            "images": int(session.execute(select(func.count(Image.id))).scalar() or 0),
            "tags": int(session.execute(select(func.count(Tag.id))).scalar() or 0),
            "detections": int(session.execute(select(func.count(Detection.id))).scalar() or 0),
            "clusters": int(session.execute(select(func.count(Cluster.id))).scalar() or 0),
        },
        "queue": _queue_counts(session),
    }


def _library_readable() -> bool:
    try:
        return settings.library_path.is_dir() and os.access(
            settings.library_path, os.R_OK | os.X_OK
        )
    except OSError:
        return False


def _config_warnings() -> list[str]:
    """Things an operator should fix, shown on the settings page."""
    out: list[str] = []
    if not _library_readable():
        out.append(
            f"Library {settings.library_path} is missing or unreadable (share not mounted, "
            "or PUID/PGID/EXTRA_GIDS cannot read it)."
        )
    if "change-this-password" in settings.database_url or ":board@" in settings.database_url:
        out.append("The database still uses the example password; set POSTGRES_PASSWORD.")
    if settings.auth_mode == "none":
        out.append("AUTH_MODE=none: anyone who can reach this port can see the whole library.")
    if settings.auth_mode == "proxy-header":
        if not settings.trusted_proxies.strip():
            out.append("AUTH_MODE=proxy-header without TRUSTED_PROXIES trusts any client's header.")
        else:
            nets, invalid = _parse_trusted_proxies(settings.trusted_proxies)
            if invalid or not nets:
                bad = ", ".join(invalid) if invalid else "empty"
                out.append(
                    f"TRUSTED_PROXIES contains invalid IP/CIDR entry ({bad}); "
                    "proxy-header authentication is failing closed."
                )
    if settings.export_path and not os.access(settings.export_path, os.W_OK):
        out.append(f"EXPORT_PATH {settings.export_path} is not writable.")
    return out
