"""Deletes asked for in the UI, run by the worker instead of inside the HTTP request.

Moving a file into the trash is a handful of round trips to the NAS per file (is it there,
which sidecars belong to it, the rename); a selection of a few hundred pictures kept the
request, and with it the delete dialog, open for minutes.

So the request only does what needs no file access: it checks that deleting is allowed,
hides the pictures (``Image.trashed_at``, the mark every listing already filters on) and
queues a ``delete`` job. The job does the file work with the same functions as before
(:func:`trash.delete_images`, :func:`trash.resolve_duplicates`). Whatever it could not
delete still has a live path, so it loses the mark and is back in the library; the job
keeps the counts and problems for the UI (``GET /api/delete/jobs``).

If a job never runs, nothing is lost either: the files were not touched, and the next scan
un-trashes every image that still has a live path.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..enums import JobStatus, JobType, PathFlag
from ..models import Image, Job
from ..settings import settings
from . import queue
from .trash import TrashError, delete_images, forget_resolved_group, resolve_duplicates

log = logging.getLogger(__name__)

PRIORITY = 5  # someone is waiting for it: ahead of every pipeline job
CHUNK = 25  # pictures per commit: progress shows, and a crash loses little
OPEN = (JobStatus.pending, JobStatus.running, JobStatus.paused)


def _chunks(ids: list[int], size: int = 900):
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def hide(session: Session, image_ids: list[int]) -> None:
    """Take the pictures out of every listing now; the files follow in the job."""
    now = dt.datetime.now(dt.UTC)
    for chunk in _chunks(image_ids):
        session.execute(
            update(Image)
            .where(Image.id.in_(chunk), Image.trashed_at.is_(None))
            .values(trashed_at=now)
            .execution_options(synchronize_session=False)
        )


def unhide(session: Session, image_ids: list[int]) -> None:
    """Drop the mark from pictures whose files are still in the library."""
    for chunk in _chunks(image_ids):
        for image in session.execute(
            select(Image).where(Image.id.in_(chunk), Image.trashed_at.isnot(None))
        ).scalars():
            if any(p.flag == PathFlag.ok for p in image.paths):
                image.trashed_at = None
    session.flush()


def queue_delete(session: Session, image_ids: list[int], *, permanent: bool) -> Job:
    ids = list(dict.fromkeys(int(i) for i in image_ids))
    hide(session, ids)
    return _enqueue(
        session,
        {"op": "delete", "image_ids": ids, "permanent": permanent, "confirm": True},
    )


def queue_resolve(
    session: Session,
    *,
    keep: int | None,
    trash_images: list[int],
    trash_paths: list[int],
    merge: bool,
) -> Job:
    """Queue one duplicate group. Raises TrashError for what can be refused up front."""
    images = list(dict.fromkeys(int(i) for i in trash_images))
    if keep is not None and session.get(Image, keep) is None:
        raise TrashError(f"image {keep} not found")
    if keep is not None and keep in images:
        raise TrashError("the image to keep cannot also be deleted")
    hide(session, images)
    return _enqueue(
        session,
        {
            "op": "resolve",
            "keep": keep,
            "image_ids": images,
            "path_ids": list(dict.fromkeys(int(i) for i in trash_paths)),
            "merge": merge,
            "confirm": True,
        },
    )


def _enqueue(session: Session, payload: dict[str, Any]) -> Job:
    # one attempt: run() settles every outcome itself (done, failed, or waiting for the NAS)
    job = queue.enqueue(session, JobType.delete, payload, priority=PRIORITY, max_attempts=1)
    assert job is not None  # no dedupe key
    return job


def run(session: Session, job: Job) -> None:
    """The ``delete`` job handler. Never raises: a failure un-hides what is still there."""
    from .location import library_online

    job_id = int(job.id)
    payload: dict[str, Any] = dict(job.payload or {})
    ids = [int(i) for i in payload.get("image_ids") or []]
    result: dict[str, Any] = {}
    try:
        if not settings.allow_delete:
            raise TrashError("Deleting is disabled (ALLOW_DELETE=false).")
        if not payload.get("confirm"):
            raise TrashError("Delete job missing confirmation.")
        if len(ids) > 5000:
            raise TrashError("Delete job exceeds maximum batch size (5000).")
        if payload.get("op") == "resolve":
            _run_resolve(session, payload, ids, result)
        else:
            _run_delete(session, job, payload, ids, result)
    except Exception as exc:  # noqa: BLE001 - the pictures must not stay hidden
        session.rollback()
        job = session.get(Job, job_id)
        if job is None:
            return
        if not library_online():  # not the request's fault: do it when the share is back
            queue.defer(session, job, queue.OFFLINE_RETRY_SECONDS, f"waiting for the NAS: {exc}")
            session.commit()
            log.info("delete#%d waits for the NAS: %s", job_id, exc)
            return
        unhide(session, ids)
        message = str(exc) if isinstance(exc, TrashError) else f"{type(exc).__name__}: {exc}"
        job.payload = {**payload, "result": result}
        queue.fail(session, job, message)
        session.commit()
        if isinstance(exc, TrashError):
            log.warning("delete#%d refused: %s", job_id, message)
        else:
            log.exception("delete#%d failed", job_id)
        return
    job.payload = {**payload, "result": result}
    queue.complete(session, job)
    session.commit()
    log.info("delete#%d: %s", job_id, {k: v for k, v in result.items() if k != "errors"})


def _run_delete(
    session: Session, job: Job, payload: dict[str, Any], ids: list[int], result: dict[str, Any]
) -> None:
    permanent = bool(payload.get("permanent"))
    result.update(
        requested=len(ids),
        trashed_files=0,
        trashed_images=0,
        deleted_files=0,
        removed_images=0,
        errors=[],
    )
    for start in range(0, len(ids), CHUNK):
        chunk = ids[start : start + CHUNK]
        unhide(session, chunk)  # so delete_images sees them as they were when selected
        part = delete_images(session, chunk, permanent=permanent)
        for key in ("trashed_files", "trashed_images", "deleted_files", "removed_images"):
            result[key] += part[key]
        result["errors"] = (result["errors"] + part["errors"])[:50]
        queue.set_progress(session, job, min(start + CHUNK, len(ids)), len(ids))
        session.commit()


def _run_resolve(
    session: Session, payload: dict[str, Any], ids: list[int], result: dict[str, Any]
) -> None:
    keep = payload.get("keep")
    unhide(session, ids)
    outcome = resolve_duplicates(
        session,
        keep=keep,
        trash_images=ids,
        trash_paths=[int(i) for i in payload.get("path_ids") or []],
        merge=bool(payload.get("merge", True)),
    )
    if keep is not None and ids:
        forget_resolved_group(session, int(keep))
    result.update(outcome.as_dict())
    session.commit()


def report(session: Session, job_ids: list[int]) -> list[dict[str, Any]]:
    """Where these delete jobs stand, for the UI that queued them."""
    rows = {
        int(job.id): job
        for job in session.execute(
            select(Job).where(Job.id.in_(job_ids), Job.type == JobType.delete)
        ).scalars()
    }
    out = []
    for job_id in job_ids:
        job = rows.get(job_id)
        if job is None:  # pruned with the finished jobs, or the queue was cleared
            out.append({"id": job_id, "status": "gone", "finished": True})
            continue
        payload = job.payload or {}
        out.append(
            {
                "id": job_id,
                "status": job.status.value,
                "finished": job.status not in OPEN,
                "op": payload.get("op", "delete"),
                "permanent": bool(payload.get("permanent")),
                "error": job.error if job.status != JobStatus.done else None,
                "waiting": job.error if job.status == JobStatus.pending else None,
                "progress_done": job.progress_done,
                "progress_total": job.progress_total,
                "result": payload.get("result"),
            }
        )
    return out
