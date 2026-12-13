"""Duplicate review: find identical / near-identical artwork and delete the extra copies.

Two kinds of duplicates:

* ``exact``   - byte-identical files at several paths (one ``images`` row, several
                ``image_paths``). Deleting removes one *path*; the artwork stays.
* ``similar`` - different files of the same image (re-encodes, resized or recompressed
                versions), pHash candidates verified pixel by pixel. Deleting removes one
                *image*.
* ``variants`` - same base art with a local difference (edits, censored/uncensored, text
                versions). Review only by default; nothing is preselected.

"Deleting" moves files into the trash folder on the share (see pipeline/trash.py).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from ..db import get_session
from ..enums import JobType, PathFlag, TagStatus
from ..models import Image, ImagePath, ImageTag
from ..pipeline import queue, trash_jobs
from ..pipeline.dup_bulk import KINDS, group_column, groups_query, summary, visible_filters
from ..pipeline.trash import (
    TrashError,
    delete_status,
    empty_trash,
    ensure_enabled,
    recommend_keep,
    restore_image,
)
from ..settings import settings

router = APIRouter(tags=["duplicates"])
Db = Annotated[Session, Depends(get_session)]


class ResolveInput(BaseModel):
    keep: int | None = None
    trash_images: list[int] = Field(default_factory=list, max_length=500)
    trash_paths: list[int] = Field(default_factory=list, max_length=500)
    merge_metadata: bool = True


class ResolveAllInput(BaseModel):
    kind: str = "similar"  # similar | variants
    merge_metadata: bool = True
    confirm: bool = False


class KeepAllInput(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=500)


class EmptyInput(BaseModel):
    image_ids: list[int] | None = Field(default=None, max_length=5000)
    confirm: bool = False


class DeleteInput(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=5000)
    permanent: bool = False  # True: erase from the NAS now instead of moving to its trash
    confirm: bool = False  # required with permanent


def _bits(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return None
    return bin((int(a) ^ int(b)) & 0xFFFFFFFFFFFFFFFF).count("1")


def _member(image: Image, tag_counts: dict[int, int], best: int, best_hash: int | None) -> dict:
    return {
        "id": image.id,
        "width": image.width,
        "height": image.height,
        "size_bytes": image.size_bytes,
        "format": image.format,
        "rating": image.rating,
        "favorite": image.favorite,
        "file_mtime": image.file_mtime,
        "tags": tag_counts.get(image.id, 0),
        "recommended": image.id == best,
        "distance": _bits(image.phash_int, best_hash),
        "paths": [
            {"id": p.id, "path": p.path, "size_bytes": p.size_bytes, "mtime": p.mtime}
            for p in image.paths
            if p.flag == PathFlag.ok
        ],
    }


def _tag_counts(session: Session, ids: list[int]) -> dict[int, int]:
    if not ids:
        return {}
    return dict(
        session.execute(
            select(ImageTag.image_id, func.count())
            .where(ImageTag.image_id.in_(ids), ImageTag.status == TagStatus.confirmed)
            .group_by(ImageTag.image_id)
        ).all()
    )


@router.get("/api/duplicates")
def list_duplicates(
    session: Db,
    kind: Annotated[str, Query(description="similar | variants | exact")] = "similar",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Duplicate groups, biggest first, each with a recommended version to keep."""
    if kind not in ("similar", "variants", "exact"):
        raise HTTPException(status_code=422, detail="kind must be similar, variants or exact")
    out: dict[str, Any] = {"kind": kind, "delete": delete_status()}

    if kind == "exact":
        multi = (
            select(ImagePath.image_id)
            .where(ImagePath.flag == PathFlag.ok)
            .group_by(ImagePath.image_id)
            .having(func.count() > 1)
        )
        out["total"] = int(
            session.execute(select(func.count()).select_from(multi.subquery())).scalar_one()
        )
        ids = list(
            session.execute(multi.order_by(ImagePath.image_id).limit(limit).offset(offset))
            .scalars()
            .all()
        )
        images = (
            session.execute(
                select(Image).where(Image.id.in_(ids)).options(selectinload(Image.paths))
            )
            .scalars()
            .all()
        )
        counts = _tag_counts(session, ids)
        out["groups"] = [
            {"group": f"exact:{img.id}", "items": [_member(img, counts, img.id, img.phash_int)]}
            for img in sorted(images, key=lambda i: i.id)
        ]
        return out

    column = group_column(kind)
    visible = visible_filters()
    groups_q = groups_query(kind)
    out["total"] = int(
        session.execute(select(func.count()).select_from(groups_q.subquery())).scalar_one()
    )
    labels = list(session.execute(groups_q.limit(limit).offset(offset)).scalars().all())
    members = (
        session.execute(
            select(Image).where(column.in_(labels), *visible).options(selectinload(Image.paths))
        )
        .scalars()
        .all()
    )
    counts = _tag_counts(session, [m.id for m in members])
    by_group: dict[str, list[Image]] = {}
    for image in members:
        label = image.dup_group if kind == "similar" else image.variant_group
        by_group.setdefault(label, []).append(image)
    groups = []
    for label in labels:
        items = by_group.get(label, [])
        if len(items) < 2:
            continue
        best = recommend_keep(items)
        best_hash = next(i.phash_int for i in items if i.id == best)
        groups.append(
            {
                "group": label,
                "items": [
                    _member(i, counts, best, best_hash)
                    for i in sorted(items, key=lambda i: (i.id != best, i.id))
                ],
            }
        )
    out["groups"] = groups
    out["max_distance"] = settings.dedup_max_distance
    return out


def _queued(session: Session, job) -> dict[str, Any]:
    """Answer of a delete that now runs in the worker (see pipeline/trash_jobs.py)."""
    from ..tasks.worker import worker_status

    return {
        "queued": True,
        "job": int(job.id),
        "worker_online": bool(worker_status(session).get("online")),
    }


@router.post("/api/duplicates/resolve")
def resolve(session: Db, body: ResolveInput):
    """Keep one version; the selected images / copies move to the trash in a worker job.

    What can be refused without touching the files is refused here (409); the pictures are
    hidden at once, and ``GET /api/delete/jobs`` says how the job went.
    """
    if not body.trash_images and not body.trash_paths:
        raise HTTPException(status_code=422, detail="nothing selected to delete")
    try:
        ensure_enabled()
        job = trash_jobs.queue_resolve(
            session,
            keep=body.keep,
            trash_images=body.trash_images,
            trash_paths=body.trash_paths,
            merge=body.merge_metadata,
        )
    except TrashError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return _queued(session, job)


@router.get("/api/duplicates/summary")
def duplicates_summary(
    session: Db, kind: Annotated[str, Query(description="similar | variants")] = "similar"
):
    """Groups and versions a "delete in all groups" would touch (for its confirmation)."""
    if kind not in KINDS:
        raise HTTPException(status_code=422, detail="kind must be similar or variants")
    return {"kind": kind, **summary(session, kind), "delete": delete_status()}


@router.post("/api/duplicates/resolve-all")
def resolve_all_groups(session: Db, body: ResolveAllInput):
    """Queue: in every group of a tab keep the recommended version, trash the others."""
    if body.kind not in KINDS:
        raise HTTPException(status_code=422, detail="kind must be similar or variants")
    if not body.confirm:
        raise HTTPException(status_code=422, detail="confirm=true is required")
    status = delete_status()
    if not status["enabled"]:
        raise HTTPException(status_code=409, detail=status["reason"])
    counts = summary(session, body.kind)
    job = queue.enqueue(
        session,
        JobType.resolve_duplicates,
        {"kind": body.kind, "merge": body.merge_metadata, "confirm": True},
        dedupe_key=f"resolve-all:{body.kind}",
        priority=22,
    )
    session.commit()
    return {"queued": job is not None, "job": job.id if job else None, **counts}


@router.get("/api/duplicates/diff")
def difference_image(
    session: Db,
    a: Annotated[int, Query(description="reference image id")],
    b: Annotated[int, Query(description="image to highlight")],
):
    """``b`` in grey with the regions that differ from ``a`` in red."""
    from ..pipeline.dedup import diff_png

    if session.get(Image, a) is None or session.get(Image, b) is None:
        raise HTTPException(status_code=404, detail="image not found")
    try:
        blob = diff_png(a, b)
    except OSError as exc:
        raise HTTPException(status_code=410, detail=f"thumbnail unavailable: {exc}") from exc
    return Response(
        blob, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"}
    )


@router.post("/api/duplicates/keep-all")
def keep_all(session: Db, body: KeepAllInput):
    """Not duplicates (or wanted anyway): dismiss the group for good."""
    session.execute(
        update(Image)
        .where(Image.id.in_(body.image_ids))
        .values(dup_keep=True, dup_group=None, variant_group=None)
    )
    session.commit()
    return {"kept": len(body.image_ids)}


@router.post("/api/duplicates/regroup")
def regroup(session: Db):
    job = queue.enqueue(session, JobType.dedup, {}, dedupe_key="dedup", priority=20)
    session.commit()
    return {"job": job.id if job else None}


# --------------------------------------------------------------------------- trash


@router.get("/api/trash")
def list_trash(
    session: Db,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    total = session.execute(
        select(func.count()).select_from(ImagePath).where(ImagePath.flag == PathFlag.trashed)
    ).scalar_one()
    total_bytes = session.execute(
        select(func.coalesce(func.sum(ImagePath.size_bytes), 0)).where(
            ImagePath.flag == PathFlag.trashed
        )
    ).scalar_one()
    rows = (
        session.execute(
            select(ImagePath)
            .options(selectinload(ImagePath.image))
            .where(ImagePath.flag == PathFlag.trashed)
            .order_by(ImagePath.last_seen_at.desc(), ImagePath.id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return {
        "total": int(total),
        "total_bytes": int(total_bytes or 0),
        "offset": offset,
        "delete": delete_status(),
        "items": [
            {
                "path_id": r.id,
                "image_id": r.image_id,
                "path": r.path,
                "trash_path": r.trash_path,
                "size_bytes": r.size_bytes,
                "trashed": r.last_seen_at,
                "image_still_in_library": r.image.trashed_at is None,
                "rating": r.image.rating,
            }
            for r in rows
        ],
    }


@router.post("/api/trash/{image_id}/restore")
def restore(session: Db, image_id: int):
    image = session.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="image not found")
    try:
        restored = restore_image(session, image)
    except TrashError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return {"restored": restored}


@router.get("/api/delete/status")
def deletion_status():
    """Whether deleting is possible, and if not, why (shown next to delete buttons)."""
    return delete_status()


@router.post("/api/images/delete")
def delete_selected(session: Db, body: DeleteInput):
    """Delete the selected artwork from the NAS (to its trash, or permanently).

    The pictures leave the library view now; a worker job moves the files.
    """
    if body.permanent and not body.confirm:
        raise HTTPException(
            status_code=422, detail="permanent deletion needs confirm=true: it cannot be undone"
        )
    try:
        ensure_enabled()
    except TrashError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    job = trash_jobs.queue_delete(session, body.image_ids, permanent=body.permanent)
    session.commit()
    return {**_queued(session, job), "requested": len(set(body.image_ids))}


@router.get("/api/delete/jobs")
def delete_jobs(session: Db, ids: Annotated[str, Query(description="job ids, comma separated")]):
    """How queued deletes went: status, counts and problems per job."""
    try:
        wanted = [int(part) for part in ids.split(",") if part.strip()][:200]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="ids must be numbers") from exc
    return {"jobs": trash_jobs.report(session, wanted)}


@router.post("/api/trash/empty")
def empty(session: Db, body: EmptyInput):
    """Permanently delete trashed files. Requires ``confirm: true``."""
    if not body.confirm:
        raise HTTPException(status_code=422, detail="set confirm=true: this cannot be undone")
    try:
        result = empty_trash(session, body.image_ids)
    except TrashError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return result


__all__ = ["router"]
