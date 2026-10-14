"""Postgres-backed job queue. No Redis: `SELECT ... FOR UPDATE SKIP LOCKED`."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import select, update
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
    if dedupe_key:
        existing = session.execute(
            select(Job.id).where(
                Job.dedupe_key == dedupe_key,
                Job.status.in_([JobStatus.pending, JobStatus.running]),
            )
        ).first()
        if existing:
            return None
    job = Job(
        type=type_,
        payload=payload or {},
        priority=priority,
        dedupe_key=dedupe_key,
        run_after=run_after or dt.datetime.now(dt.UTC),
        max_attempts=max_attempts,
    )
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


def pause_all(session: Session) -> int:
    return session.execute(
        update(Job)
        .where(Job.status.in_([JobStatus.pending, JobStatus.running]))
        .values(status=JobStatus.paused)
    ).rowcount


def resume_all(session: Session) -> int:
    return session.execute(
        update(Job).where(Job.status == JobStatus.paused).values(status=JobStatus.pending)
    ).rowcount


def cancel_all(session: Session) -> int:
    return session.execute(
        update(Job)
        .where(Job.status.in_([JobStatus.pending, JobStatus.paused]))
        .values(status=JobStatus.cancelled)
    ).rowcount
