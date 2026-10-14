"""The worker process: claim jobs from the queue and run their handler.

Same image as the API, different command (spec section 9). Concurrency is a small thread
pool of claim loops: ONNX sessions are shared and onnxruntime already parallelises inside a
single inference, so more than a couple of concurrent stages mostly costs memory.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import threading
from collections.abc import Sequence

from sqlalchemy import update

from ..db import SessionLocal, init_db
from ..enums import JobStatus, JobType
from ..models import Job, SettingKV
from ..overrides import MODEL_KEYS, apply_overrides
from ..pipeline import queue
from ..settings import settings
from .handlers import StageError, handler_for, reset_models

log = logging.getLogger(__name__)

IDLE_FLOOR = 1.0
IDLE_CEILING = 20.0
PAUSE_KEY = "worker_paused"
STALE_MINUTES = 45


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


def reap_stale_jobs(session, *, minutes: int = STALE_MINUTES) -> int:
    """Recover jobs orphaned by a crashed worker so the queue never wedges."""
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=minutes)
    result = session.execute(
        update(Job)
        .where(Job.status == JobStatus.running, Job.started_at.isnot(None), Job.started_at < cutoff)
        .values(status=JobStatus.pending, started_at=None)
    )
    if result.rowcount:
        log.warning("requeued %d stale running jobs", result.rowcount)
    session.commit()
    return int(result.rowcount)


def schedule_periodic(session) -> None:
    """Keep a scan queued so an idle install still notices new files."""
    if settings.scan_interval_minutes <= 0:
        return
    queue.enqueue(
        session,
        JobType.scan,
        {},
        priority=90,
        dedupe_key="scan",
        max_attempts=2,
    )
    queue.enqueue(session, JobType.stats, {}, priority=95, dedupe_key="stats", max_attempts=2)
    session.commit()


# --------------------------------------------------------------------------- the loop


class Worker:
    def __init__(self, *, types: Sequence[JobType] | None = None, name: str | None = None) -> None:
        self.types = list(types) if types else None
        self.name = name or f"worker-{os.getpid()}"
        self._stop = threading.Event()
        self._model_keys: tuple[str, ...] | None = None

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
            self._run_job(session, job)
            return True
        except Exception:  # never let one bad transaction kill the loop
            session.rollback()
            log.exception("%s: queue cycle failed", self.name)
            return False
        finally:
            session.close()

    def _run_job(self, session, job: Job) -> None:
        handler = handler_for(job)
        job_id = int(job.id)
        label = f"{job.type.value}#{job_id}"
        if handler is None:
            queue.fail(session, job, f"no handler for job type {job.type}")
            session.commit()
            return

        # Settings can be retuned from the UI while this process runs.
        apply_overrides(session)
        model_keys = tuple(str(getattr(settings, key)) for key in MODEL_KEYS)
        if self._model_keys is not None and self._model_keys != model_keys:
            reset_models()
            log.info("%s: model selection changed, dropped cached models", label)
        self._model_keys = model_keys

        log.info("%s %s starting (attempt %d)", self.name, label, job.attempts)
        try:
            handler(session, job)
        except StageError as exc:
            session.rollback()
            self._fail(session, job_id, label, str(exc))
        except KeyboardInterrupt:
            self._stop.set()
            self._fail(session, job_id, label, "interrupted")
        except Exception as exc:
            session.rollback()
            log.exception("%s failed", label)
            self._fail(session, job_id, label, f"{type(exc).__name__}: {exc}")
        else:
            session.commit()
            log.info("%s finished", label)

    def _fail(self, session, job_id: int, label: str, message: str) -> None:
        job = session.get(Job, job_id)
        if job is None:
            session.commit()
            return
        queue.fail(session, job, message)
        session.commit()
        log.warning(
            "%s -> %s (attempt %d/%d)", label, job.status.value, job.attempts, job.max_attempts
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


def run_worker(*, types: Sequence[JobType] | None = None, concurrency: int | None = None) -> int:
    """Entry point for the ``worker`` command (also used by ``docker compose``)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    init_db()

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
        reap_stale_jobs(session)
        schedule_periodic(session)

    threads = [threading.Thread(target=w.run, name=w.name, daemon=True) for w in workers]
    for thread in threads:
        thread.start()
    try:
        while any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(timeout=1.0)
            with SessionLocal() as session:
                schedule_periodic(session)
    except KeyboardInterrupt:
        stop_all()
    for thread in threads:
        thread.join(timeout=10.0)
    return 0
