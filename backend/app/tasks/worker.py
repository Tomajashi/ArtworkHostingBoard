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

from sqlalchemy import select, update

from .. import memory, native
from ..db import SessionLocal, wait_for_database
from ..enums import JobStatus, JobType
from ..models import Job, SettingKV
from ..overrides import RELOAD_KEYS, apply_overrides
from ..pipeline import queue
from ..pipeline.location import library_online, library_state
from ..settings import settings
from .handlers import StageError, handler_for, reset_models, set_claimed_callback

log = logging.getLogger(__name__)

# Job types that never read the pictures: the only ones that run while the NAS is offline.
OFFLINE_SAFE = frozenset(
    {JobType.stats, JobType.cluster, JobType.assign, JobType.calibrate, JobType.gc}
)

IDLE_FLOOR = 1.0
IDLE_CEILING = 20.0
PAUSE_KEY = "worker_paused"
HEARTBEAT_KEY = "worker_heartbeat"  # one row per worker host: worker_heartbeat:<hostname>
HEARTBEAT_SECONDS = 30
HEARTBEAT_ALIVE_SECONDS = HEARTBEAT_SECONDS * 4
SCHEDULE_SECONDS = 60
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


def heartbeats(session) -> list[dict]:
    """Every worker's last heartbeat, newest first, with ``age_seconds`` and ``online``."""
    out = []
    for value in session.execute(
        select(SettingKV.value).where(SettingKV.key.like(f"{HEARTBEAT_KEY}%"))
    ).scalars():
        try:
            data = json.loads(value)
        except ValueError:
            continue
        age = time.time() - float(data.get("ts", 0))
        data["age_seconds"] = round(age, 1)
        data["online"] = age < HEARTBEAT_ALIVE_SECONDS
        out.append(data)
    out.sort(key=lambda d: d["age_seconds"])
    return out


def worker_status(session) -> dict:
    """What the API shows: is a worker alive, and what is it doing."""
    beats = heartbeats(session)
    if not beats:
        return {"online": False, "last_seen": None}
    data = dict(beats[0])
    data["workers_online"] = sum(1 for b in beats if b["online"])
    return data


def reap_orphaned_jobs(session, *, grace_seconds: int = HEARTBEAT_SECONDS * 2) -> int:
    """Requeue running jobs that no live worker claims in its heartbeat.

    Container restarts change the hostname and kill jobs mid-flight; a crashed worker never
    finishes its jobs. Each heartbeat lists the job ids its threads are running, so a
    running job missing from every live heartbeat (after a short grace period for jobs
    claimed since the last beat) is an orphan, however long it legitimately takes.
    """
    live: set[int] = set()
    for beat in heartbeats(session):
        if beat["online"]:
            live.update(int(i) for i in beat.get("jobs", []))
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(seconds=grace_seconds)
    stmt = update(Job).where(
        Job.status == JobStatus.running,
        Job.started_at.isnot(None),
        Job.started_at < cutoff,
    )
    if live:
        stmt = stmt.where(Job.id.notin_(live))
    result = session.execute(stmt.values(status=JobStatus.pending, started_at=None))
    if result.rowcount:
        log.warning("requeued %d orphaned running job(s)", result.rowcount)
    session.commit()
    return int(result.rowcount or 0)


# kept for callers that predate heartbeat-based ownership
reap_stale_jobs = reap_orphaned_jobs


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

    # Scans go first: they are cheap when nothing changed, and on a first run they put every
    # file in the grid (with a thumbnail) long before inference catches up. With two or more
    # worker threads one scans while the others keep the GPU busy.
    _schedule(session, JobType.scan, settings.scan_interval_minutes, priority=25, key="scan")
    _schedule(session, JobType.stats, STATS_INTERVAL_MINUTES, priority=95, key="stats")
    _schedule(session, JobType.gc, settings.gc_interval_minutes, priority=90, key="gc")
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
    def __init__(
        self,
        *,
        types: Sequence[JobType] | None = None,
        name: str | None = None,
        ignore_pause: bool = False,
    ) -> None:
        self.types = list(types) if types else None
        self.ignore_pause = ignore_pause
        self.name = name or f"worker-{os.getpid()}"
        self._stop = threading.Event()
        self._model_keys: tuple[str, ...] | None = None
        self.current: str | None = None
        self.current_id: int | None = None
        self._owned_lock = threading.Lock()
        self._owned_ids: set[int] = set()
        self._online: bool | None = None

    def add_owned_ids(self, ids: Sequence[int]) -> None:
        with self._owned_lock:
            self._owned_ids.update(int(i) for i in ids)

    def snapshot_owned_ids(self) -> set[int]:
        with self._owned_lock:
            out = set(self._owned_ids)
        if self.current_id is not None:
            out.add(self.current_id)
        return out

    def stop(self, *_args) -> None:
        self._stop.set()

    def claimable(self) -> list[JobType] | None:
        """Job types to claim now (None = all): with the NAS offline only OFFLINE_SAFE ones."""
        online = library_online()
        if online != self._online:
            if not online:
                log.warning("%s: the NAS is offline; jobs that read pictures wait", self.name)
            elif self._online is not None:
                log.info("%s: the NAS is back; all jobs run again", self.name)
            self._online = online
        if online:
            return self.types
        return [t for t in (self.types or list(JobType)) if t in OFFLINE_SAFE]

    # -- one queue cycle ----------------------------------------------------
    def run_once(self) -> bool:
        """Process at most one job. Returns True if work was found."""
        session = SessionLocal()
        try:
            if not self.ignore_pause and worker_paused(session):
                return False
            types = self.claimable()
            if types is not None and not types:
                return False
            job = queue.claim(session, types)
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
            self.current_id = None
            with self._owned_lock:
                self._owned_ids.clear()
            session.close()

    def _run_job(self, session, job: Job) -> None:
        handler = handler_for(job)
        job_id = int(job.id)
        label = f"{job.type.value}#{job_id}"
        self.current = label
        self.current_id = job_id
        with self._owned_lock:
            self._owned_ids = {job_id}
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
            set_claimed_callback(self.add_owned_ids)
            try:
                self._handle(handler, session, job)
            finally:
                set_claimed_callback(None)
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

    @staticmethod
    def _handle(handler, session, job: Job) -> None:
        try:
            handler(session, job)
        finally:
            # decoded images and model buffers are freed by now: hand the pages back
            memory.release()

    def _fail(self, session, job_id: int, label: str, message: str) -> None:
        job = session.get(Job, job_id)
        if job is None:
            session.commit()
            return
        if queue.fail_or_wait(session, job, message):
            session.commit()
            log.info("%s waits for the NAS: %s", label, message[:300])
            return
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
    owned_jobs: list[int] = []
    for w in workers:
        owned_jobs.extend(sorted(w.snapshot_owned_ids()))
    payload = {
        "ts": time.time(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "threads": len(workers),
        "current": [w.current for w in workers if w.current],
        # job ids owned by this process: anything else marked running is an orphan
        "jobs": owned_jobs,
        "providers": settings.onnx_providers,
        # the worker container mounts the library on its own; the UI shows both
        "library": library_state().get("state"),
    }
    try:
        path = heartbeat_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as exc:
        log.debug("heartbeat file not writable: %s", exc)
    key = f"{HEARTBEAT_KEY}:{socket.gethostname()}"[:64]
    with SessionLocal() as session:
        row = session.get(SettingKV, key)
        if row is None:
            session.add(SettingKV(key=key, value=json.dumps(payload)))
        else:
            row.value = json.dumps(payload)
        # forget workers that have been gone for a day (old container hostnames)
        for old in heartbeats(session):
            if old["age_seconds"] > 86400 and old.get("host"):
                stale = session.get(SettingKV, f"{HEARTBEAT_KEY}:{old['host']}"[:64])
                if stale is not None:
                    session.delete(stale)
        session.commit()


def build_workers(types: Sequence[JobType] | None, count: int) -> list[Worker]:
    """``count`` claim loops for the pipeline, plus one of their own for SauceNAO searches.

    SauceNAO jobs are network calls that wait on a rate limit: on their own loop they never
    queue behind a tagging backlog, never hold an ONNX loop, and run one at a time.
    """
    wanted = list(types) if types else list(JobType)
    pipeline = [t for t in wanted if t not in (JobType.saucenao, JobType.delete)]
    workers = [Worker(types=pipeline, name=f"worker-{i}") for i in range(count)] if pipeline else []
    if JobType.saucenao in wanted:
        workers.append(Worker(types=[JobType.saucenao], name="worker-saucenao"))
    if JobType.delete in wanted:
        # Someone is waiting for a delete: it never queues behind a scan or tagging, runs
        # one at a time in the order asked, and also while the queue is paused.
        workers.append(Worker(types=[JobType.delete], name="worker-delete", ignore_pause=True))
    return workers


def run_worker(*, types: Sequence[JobType] | None = None, concurrency: int | None = None) -> int:
    """Entry point for the ``worker`` command (also used by ``docker compose``)."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    wait_for_database()
    _log_environment()

    workers = build_workers(types, max(1, concurrency or settings.worker_concurrency))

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
        requeued = reap_orphaned_jobs(session)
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
                        reap_orphaned_jobs(session)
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
        "library=%s (readable=%s) data=%s models=%s providers=%s threads=%s native=%s "
        "uid=%s gid=%s",
        library,
        readable,
        settings.data_path,
        settings.models_path,
        settings.onnx_providers,
        settings.onnx_threads or "auto",
        native.describe(),
        os.getuid() if hasattr(os, "getuid") else "-",
        os.getgid() if hasattr(os, "getgid") else "-",
    )
    if not readable:
        log.error(
            "The library at %s is not readable. Check the bind mount / NFS / SMB volume and "
            "that PUID/PGID (or EXTRA_GIDS) can read it.",
            library,
        )
