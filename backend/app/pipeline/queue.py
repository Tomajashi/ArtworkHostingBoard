"""Postgres-backed job queue. No Redis: `SELECT ... FOR UPDATE SKIP LOCKED`."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..enums import JobStatus, JobType
from ..models import Job

log = logging.getLogger(__name__)

BACKOFF_BASE_SECONDS = 5


def enqueue(
    session: Session,
    type_: JobType,
    payload: dict[str, Any] | None = None,
    *,
    priority: int = 50,
    run_after: dt.datetime | None = None,
    dedupe_key: str | None = None,
    max_attempts: int = 4,
) -> Job | None:
    """Add a job. Returns None when an equivalent job is already queued/running."""
    if dedupe_key and has_open(session, dedupe_key):
        return None
    job = Job(
        type=type_,
        payload=payload or {},
        priority=priority,
        dedupe_key=dedupe_key,
        run_after=run_after or dt.datetime.now(dt.UTC),
        max_attempts=max_attempts,
    )
    if dedupe_key:
        try:
            with session.begin_nested():
                session.add(job)
                session.flush()
        except IntegrityError:
            return None
        return job
    session.add(job)
    session.flush()
    return job


def enqueue_many(
    session: Session, jobs: Iterable[tuple[JobType, dict[str, Any], str | None]]
) -> int:
    count = 0
    for type_, payload, dedupe in jobs:
        if enqueue(session, type_, payload, dedupe_key=dedupe) is not None:
            count += 1
    return count


def claim(session: Session, types: Sequence[JobType] | None = None) -> Job | None:
    """Atomically take the next runnable job. Safe with several workers."""
    now = dt.datetime.now(dt.UTC)
    stmt = (
        select(Job.id)
        .where(Job.status == JobStatus.pending, Job.run_after <= now)
        .order_by(Job.priority.asc(), Job.run_after.asc(), Job.id.asc())
        .limit(1)
    )
    if types:
        stmt = stmt.where(Job.type.in_(list(types)))
    if session.bind is not None and session.bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=True)

    row = session.execute(stmt).first()
    if row is None:
        return None

    job = session.get(Job, row[0])
    if job is None:
        return None
    job.status = JobStatus.running
    job.started_at = now
    job.attempts += 1
    session.flush()
    return job


def set_progress(
    session: Session,
    job: Job,
    done: int,
    total: int,
    *,
    elapsed: float | None = None,
    remaining: int | None = None,
) -> None:
    job.progress_done = done
    job.progress_total = total
    if elapsed and done > 0:
        rate = done / elapsed
        if rate > 0 and remaining is not None:
            job.eta_seconds = round(remaining / rate, 1)
    session.flush()


def complete(session: Session, job: Job) -> None:
    job.status = JobStatus.done
    job.finished_at = dt.datetime.now(dt.UTC)
    job.error = None
    session.flush()


def fail(session: Session, job: Job, error: str) -> None:
    """Retry with exponential backoff until max_attempts."""
    job.error = error[:4000]
    if job.attempts >= job.max_attempts:
        job.status = JobStatus.failed
        job.finished_at = dt.datetime.now(dt.UTC)
    else:
        delay = BACKOFF_BASE_SECONDS * (2 ** (job.attempts - 1))
        job.status = JobStatus.pending
        job.run_after = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=delay)
    session.flush()


# While the NAS is offline, jobs that need the pictures wait this long between looks.
OFFLINE_RETRY_SECONDS = 120


def defer(session: Session, job: Job, seconds: float, note: str | None = None) -> None:
    """Put a job back to run later without spending an attempt (e.g. the NAS is offline)."""
    job.status = JobStatus.pending
    job.started_at = None
    job.attempts = max(0, job.attempts - 1)
    job.run_after = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=seconds)
    job.error = note[:4000] if note else None
    session.flush()


def fail_or_wait(session: Session, job: Job, error: str) -> bool:
    """``fail`` - unless the library is offline, then the job waits for it (returns True).

    A picture that can't be read because the NAS went away is not the picture's fault, so
    it must not use up the job's attempts and end as failed.
    """
    from .location import library_online

    if library_online():
        fail(session, job, error)
        return False
    defer(session, job, OFFLINE_RETRY_SECONDS, f"waiting for the NAS: {error}")
    return True


def release(session: Session, job: Job) -> None:
    """Hand a claimed-but-unstarted job back to the queue without spending an attempt."""
    job.status = JobStatus.pending
    job.started_at = None
    job.attempts = max(0, job.attempts - 1)
    session.flush()


def last_finished(session: Session, type_: JobType) -> dt.datetime | None:
    return session.execute(
        select(func.max(Job.finished_at)).where(
            Job.type == type_, Job.status.in_([JobStatus.done, JobStatus.failed])
        )
    ).scalar_one_or_none()


def has_open(session: Session, dedupe_key: str) -> bool:
    return (
        session.execute(
            select(Job.id).where(
                Job.dedupe_key == dedupe_key,
                Job.status.in_([JobStatus.pending, JobStatus.running, JobStatus.paused]),
            )
        ).first()
        is not None
    )


def prune_finished(session: Session, *, keep_days: int = 7) -> int:
    """Finished jobs pile up at ~3 per image; keep a week of history."""
    cutoff = dt.datetime.now(dt.UTC) - dt.timedelta(days=keep_days)
    return session.execute(
        delete(Job).where(
            Job.status.in_([JobStatus.done, JobStatus.cancelled]),
            Job.finished_at.isnot(None),
            Job.finished_at < cutoff,
        )
    ).rowcount


def pause_all(session: Session) -> int:
    """Park queued work. Jobs already running finish normally.

    Deletes asked for in the UI are not backlog: their pictures are already hidden, so
    pausing or cancelling the queue leaves them alone.
    """
    return session.execute(
        update(Job)
        .where(Job.status == JobStatus.pending, Job.type != JobType.delete)
        .values(status=JobStatus.paused)
    ).rowcount


def resume_all(session: Session) -> int:
    return session.execute(
        update(Job).where(Job.status == JobStatus.paused).values(status=JobStatus.pending)
    ).rowcount


def cancel_all(session: Session) -> int:
    return session.execute(
        update(Job)
        .where(Job.status.in_([JobStatus.pending, JobStatus.paused]), Job.type != JobType.delete)
        .values(status=JobStatus.cancelled)
    ).rowcount
