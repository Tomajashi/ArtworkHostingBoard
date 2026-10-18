"""The worker process: claim jobs from the queue and run their handler.

Same image as the API, different command (spec section 9). Concurrency is a small thread
pool of claim loops: ONNX sessions are shared and onnxruntime already parallelises inside a
single inference, so more than a couple of concurrent stages mostly costs memory.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import socket
import threading
import time
from collections.abc import Sequence

from sqlalchemy import update

from ..db import SessionLocal, wait_for_database
from ..enums import JobStatus, JobType
from ..models import Job, SettingKV
from ..overrides import RELOAD_KEYS, apply_overrides
from ..pipeline import queue
from ..settings import settings
from .handlers import StageError, handler_for, reset_models

log = logging.getLogger(__name__)

IDLE_FLOOR = 1.0
IDLE_CEILING = 20.0
PAUSE_KEY = "worker_paused"
HEARTBEAT_KEY = "worker_heartbeat"
HEARTBEAT_SECONDS = 30
SCHEDULE_SECONDS = 60
STALE_MINUTES = 45
STATS_INTERVAL_MINUTES = 10


def heartbeat_file():
    return settings.cache_dir / "worker.heartbeat"


# --------------------------------------------------------------------------- controls


def worker_paused(session) -> bool:
    row = session.get(SettingKV, PAUSE_KEY)
    return bool(row and str(row.value).lower() in {"1", "true", "yes", "on"})


def set_worker_paused(session, value: bool) -> None:
    """Soft pause: running jobs finish, nothing new is claimed."""
    row = session.get(SettingKV, PAUSE_KEY)
    if row is None:
        session.add(SettingKV(key=PAUSE_KEY, value="1" if value else "0"))
    else:
        row.value = "1" if value else "0"
    session.commit()


def worker_status(session) -> dict:
    """What the API shows: is a worker alive, and what is it doing."""
    row = session.get(SettingKV, HEARTBEAT_KEY)
    if row is None:
        return {"online": False, "last_seen": None}
    try:
        data = json.loads(row.value)
    except ValueError:
        return {"online": False, "last_seen": None}
    age = time.time() - float(data.get("ts", 0))
    data["online"] = age < HEARTBEAT_SECONDS * 4
    data["age_seconds"] = round(age, 1)
    return data


def reap_stale_jobs(session, *, minutes: int = STALE_MINUTES) -> int:
    """Recover jobs orphaned by a crashed worker so the queue never wedges."""
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=minutes)
    result = session.execute(
        update(Job)
        .where(
            Job.status == JobStatus.running,
            Job.started_at.isnot(None),
            Job.started_at < cutoff,
            # scans of a large NAS share legitimately run for hours
            Job.type.notin_([JobType.scan, JobType.rescan, JobType.export, JobType.cluster]),
        )
        .values(status=JobStatus.pending, started_at=None)
    )
    if result.rowcount:
        log.warning("requeued %d stale running jobs", result.rowcount)
    session.commit()
    return int(result.rowcount)


def requeue_own_running(session) -> int:
    """At worker start nothing can be running yet: anything marked running was ours."""
    result = session.execute(
        update(Job)
        .where(Job.status == JobStatus.running)
        .values(status=JobStatus.pending, started_at=None)
    )
    session.commit()
    return int(result.rowcount or 0)


def _schedule(session, job_type: JobType, interval_minutes: int, *, priority: int, key: str):
    if interval_minutes <= 0 or queue.has_open(session, key):
        return
    now = dt.datetime.now(dt.UTC)
    last = queue.last_finished(session, job_type)
    if last is not None and last.tzinfo is None:
        last = last.replace(tzinfo=dt.UTC)
    run_after = max(now, last + dt.timedelta(minutes=interval_minutes)) if last else now
    queue.enqueue(
        session,
        job_type,
        {"reason": "scheduled"},
        priority=priority,
        dedupe_key=key,
        run_after=run_after,
        max_attempts=2,
    )


def schedule_periodic(session) -> None:
    """Keep the periodic jobs queued at their configured intervals (not back-to-back)."""
    from ..ml.cluster import pending_count

    _schedule(session, JobType.scan, settings.scan_interval_minutes, priority=90, key="scan")
    _schedule(session, JobType.stats, STATS_INTERVAL_MINUTES, priority=95, key="stats")
    if pending_count(session) >= settings.cluster_min_size:
        _schedule(
            session,
            JobType.cluster,
            settings.cluster_interval_minutes,
            priority=70,
            key="cluster",
        )
    session.commit()


# --------------------------------------------------------------------------- the loop


class Worker:
    def __init__(self, *, types: Sequence[JobType] | None = None, name: str | None = None) -> None:
        self.types = list(types) if types else None
        self.name = name or f"worker-{os.getpid()}"
        self._stop = threading.Event()
        self._model_keys: tuple[str, ...] | None = None
        self.current: str | None = None

    def stop(self, *_args) -> None:
        self._stop.set()

    # -- one queue cycle ----------------------------------------------------
    def run_once(self) -> bool:
        """Process at most one job. Returns True if work was found."""
        session = SessionLocal()
        try:
            if worker_paused(session):
                return False
            job = queue.claim(session, self.types)
            if job is None:
                session.commit()
                return False
            session.commit()  # make the claim visible before a long-running handler
            self._run_job(session, job)
            return True
        except Exception:  # never let one bad transaction kill the loop
            session.rollback()
            log.exception("%s: queue cycle failed", self.name)
            return False
        finally:
            self.current = None
            session.close()

    def _run_job(self, session, job: Job) -> None:
        handler = handler_for(job)
        job_id = int(job.id)
        label = f"{job.type.value}#{job_id}"
        self.current = label
        if handler is None:
            queue.fail(session, job, f"no handler for job type {job.type}")
            session.commit()
            return

        # Settings can be retuned from the UI while this process runs.
        apply_overrides(session)
        model_keys = tuple(str(getattr(settings, key)) for key in RELOAD_KEYS)
        if self._model_keys is not None and self._model_keys != model_keys:
            reset_models()
            log.info("%s: model selection changed, dropped cached models", label)
        self._model_keys = model_keys

        log.debug("%s %s starting (attempt %d)", self.name, label, job.attempts)
        try:
            handler(session, job)
        except StageError as exc:
            session.rollback()
            self._fail(session, job_id, label, str(exc))
        except KeyboardInterrupt:
            self._stop.set()
            session.rollback()
            self._fail(session, job_id, label, "interrupted")
        except Exception as exc:
            session.rollback()
            log.exception("%s failed", label)
            self._fail(session, job_id, label, f"{type(exc).__name__}: {exc}")
        else:
            session.commit()
            log.debug("%s finished", label)

    def _fail(self, session, job_id: int, label: str, message: str) -> None:
        job = session.get(Job, job_id)
        if job is None:
            session.commit()
            return
        queue.fail(session, job, message)
        session.commit()
        log.warning(
            "%s -> %s (attempt %d/%d): %s",
            label,
            job.status.value,
            job.attempts,
            job.max_attempts,
            message[:300],
        )

    # -- the loop -----------------------------------------------------------
    def run(self) -> None:
        log.info(
            "%s starting (types=%s, throttle=%dms)",
            self.name,
            self.types or "all",
            settings.worker_throttle_ms,
        )
        idle = 0
        while not self._stop.is_set():
            if self.run_once():
                idle = 0
                if settings.worker_throttle_ms:
                    self._stop.wait(settings.worker_throttle_ms / 1000.0)
            else:
                idle += 1
                delay = min(IDLE_CEILING, IDLE_FLOOR * (2 ** min(idle, 4)))
                self._stop.wait(delay)
        log.info("%s stopping", self.name)


def _write_heartbeat(workers: list[Worker]) -> None:
    payload = {
        "ts": time.time(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "threads": len(workers),
        "current": [w.current for w in workers if w.current],
        "providers": settings.onnx_providers,
    }
    try:
        path = heartbeat_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as exc:
        log.debug("heartbeat file not writable: %s", exc)
    with SessionLocal() as session:
        row = session.get(SettingKV, HEARTBEAT_KEY)
        if row is None:
            session.add(SettingKV(key=HEARTBEAT_KEY, value=json.dumps(payload)))
        else:
            row.value = json.dumps(payload)
        session.commit()


def run_worker(*, types: Sequence[JobType] | None = None, concurrency: int | None = None) -> int:
    """Entry point for the ``worker`` command (also used by ``docker compose``)."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    wait_for_database()
    _log_environment()

    count = max(1, concurrency or settings.worker_concurrency)
    workers = [Worker(types=types, name=f"worker-{i}") for i in range(count)]

    def stop_all(*_args) -> None:
        for worker in workers:
            worker.stop()

    try:
        import signal

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop_all)
    except (ValueError, OSError):  # not the main thread, or unsupported on this platform
        pass

    with SessionLocal() as session:
        apply_overrides(session)
        # A container restart keeps its hostname (and pid 1), so a fresh heartbeat with the
        # same identity is our previous life; anything else means another worker is alive.
        status = worker_status(session)
        other_alive = status.get("online") and (status.get("host"), status.get("pid")) != (
            socket.gethostname(),
            os.getpid(),
        )
        requeued = (
            reap_stale_jobs(session) if (other_alive or types) else requeue_own_running(session)
        )
        if requeued:
            log.info("requeued %d job(s) left running by a previous worker", requeued)
        schedule_periodic(session)

    threads = [threading.Thread(target=w.run, name=w.name, daemon=True) for w in workers]
    for thread in threads:
        thread.start()
    last_beat = last_schedule = 0.0
    try:
        while any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(timeout=1.0)
            now = time.monotonic()
            try:
                if now - last_beat >= HEARTBEAT_SECONDS:
                    _write_heartbeat(workers)
                    last_beat = now
                if now - last_schedule >= SCHEDULE_SECONDS:
                    with SessionLocal() as session:
                        apply_overrides(session)
                        reap_stale_jobs(session)
                        schedule_periodic(session)
                    last_schedule = now
            except Exception:  # database blip: keep the workers running, retry next tick
                log.exception("periodic maintenance failed")
    except KeyboardInterrupt:
        stop_all()
    for thread in threads:
        thread.join(timeout=10.0)
    return 0


def _log_environment() -> None:
    """One line an operator can paste into a bug report."""
    library = settings.library_path
    try:
        readable = library.is_dir() and os.access(library, os.R_OK | os.X_OK)
    except OSError:
        readable = False
    log.info(
        "library=%s (readable=%s) data=%s models=%s providers=%s threads=%s uid=%s gid=%s",
        library,
        readable,
        settings.data_path,
        settings.models_path,
        settings.onnx_providers,
        settings.onnx_threads or "auto",
        os.getuid() if hasattr(os, "getuid") else "-",
        os.getgid() if hasattr(os, "getgid") else "-",
    )
    if not readable:
        log.error(
            "The library at %s is not readable. Check the bind mount / NFS / SMB volume and "
            "that PUID/PGID (or EXTRA_GIDS) can read it.",
            library,
        )
