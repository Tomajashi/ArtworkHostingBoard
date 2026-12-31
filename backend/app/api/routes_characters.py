"""Character pipeline endpoints: the review inbox, cluster actions, character browse.

Spec section 6 in API form. Every action that changes a detection re-syncs the character
tags of the affected images in the same transaction, so search results follow at once.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import case, func, or_, select, update
from sqlalchemy.orm import Session, joinedload, selectinload

from ..db import get_session
from ..enums import (
    ClusterState,
    DetectionStatus,
    JobStatus,
    JobType,
    TagCategory,
    TagSource,
    TagStatus,
)
from ..ml.assign import (
    apply_cluster_name,
    bulk_accept,
    character_stats,
    review_queue,
    spot_check,
)
from ..ml.cluster import FROZEN_STATES, pending_count, recompute_centroid
from ..models import Cluster, Detection, Image, ImageTag, Job, SettingKV, Tag, TagAlias, TagCount
from ..pipeline import thumbs
from ..pipeline.queue import enqueue
from ..pipeline.tags import (
    add_alias,
    bump_counts,
    get_tag,
    reject_tag,
    set_manual_tag,
    sync_character_tags,
)
from ..settings import settings
from .routes_library import detection_out, image_out
from .schemas import (
    AssignInput,
    BulkAcceptInput,
    DetectionBox,
    DetectionPatch,
    MasterDetectionInput,
    MasterImagesInput,
    MoveImagesInput,
    NameClusterInput,
    PruneCharacterTagsInput,
    ReviewDecision,
    SplitInput,
    VerifyImagesInput,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["characters"])
Db = Annotated[Session, Depends(get_session)]


def get_cluster_or_404(session: Session, cluster_id: int) -> Cluster:
    cluster = session.get(Cluster, cluster_id)
    if cluster is None:
        raise HTTPException(status_code=404, detail=f"cluster {cluster_id} not found")
    return cluster


def get_character_or_404(session: Session, tag_id: int) -> Tag:
    tag = session.get(Tag, tag_id)
    if tag is None or tag.category != TagCategory.character:
        raise HTTPException(status_code=404, detail="character not found")
    return tag


def get_detection_or_404(session: Session, detection_id: int) -> Detection:
    detection = session.get(Detection, detection_id)
    if detection is None:
        raise HTTPException(status_code=404, detail=f"detection {detection_id} not found")
    return detection


def character_tag(session: Session, name: str, series: str | None = None) -> Tag:
    try:
        tag = get_tag(session, name, TagCategory.character)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if series:
        tag.series_tag_id = get_tag(session, series, TagCategory.series).id
    return tag


def clusters_out(session: Session, rows: list[Cluster], samples: int = 8) -> list[dict[str, Any]]:
    """Serialize ``rows`` with batched crop samples and distinct image counts (2 queries total)."""
    if not rows:
        return []
    cids = [c.id for c in rows]
    crops_by_cluster: dict[int, list[tuple[int, int]]] = {cid: [] for cid in cids}
    counts_by_cluster: dict[int, int] = {}
    ranked = (
        select(
            Detection.cluster_id.label("cluster_id"),
            Detection.id.label("det_id"),
            Detection.image_id.label("image_id"),
            func.row_number()
            .over(
                partition_by=Detection.cluster_id,
                order_by=(
                    Detection.confidence.desc(),
                    Detection.detector_score.desc(),
                    Detection.id,
                ),
            )
            .label("rn"),
        )
        .where(
            Detection.cluster_id.in_(cids),
            Detection.status.notin_([DetectionStatus.rejected, DetectionStatus.ignored]),
        )
        .subquery()
    )
    for cid, did, iid in session.execute(
        select(ranked.c.cluster_id, ranked.c.det_id, ranked.c.image_id)
        .where(ranked.c.rn <= samples)
        .order_by(ranked.c.cluster_id, ranked.c.rn)
    ).all():
        crops_by_cluster[int(cid)].append((int(did), int(iid)))
    for cid, cnt in session.execute(
        select(Detection.cluster_id, func.count(func.distinct(Detection.image_id)))
        .where(Detection.cluster_id.in_(cids))
        .group_by(Detection.cluster_id)
    ).all():
        counts_by_cluster[int(cid)] = int(cnt or 0)
    return [
        {
            "id": c.id,
            "size": c.size,
            "image_count": counts_by_cluster.get(c.id, 0),
            "state": c.state.value,
            "cohesion": c.cohesion,
            "suggested_name": c.suggested_name,
            "suggested_score": c.suggested_score,
            "review_needed": c.review_needed,
            "named_tag_id": c.named_tag_id,
            "named_tag": c.named_tag.name if c.named_tag else None,
            "samples": [
                {"detection_id": d, "image_id": i} for d, i in crops_by_cluster.get(c.id, [])
            ],
            "sample_image_ids": list(dict.fromkeys(i for _d, i in crops_by_cluster.get(c.id, []))),
        }
        for c in rows
    ]


def cluster_out(session: Session, cluster: Cluster, samples: int = 8) -> dict[str, Any]:
    return clusters_out(session, [cluster], samples=samples)[0]


def cluster_image_ids(session: Session, cluster_id: int) -> list[int]:
    return list(
        session.execute(
            select(Detection.image_id).where(Detection.cluster_id == cluster_id).distinct()
        ).scalars()
    )


def resync_images(session: Session, image_ids) -> None:
    """Character tags on images must follow whatever we just did to their detections."""
    for image_id in sorted(set(image_ids)):
        sync_character_tags(session, int(image_id))


def queue_assign(session: Session, reason: str) -> int | None:
    job = enqueue(session, JobType.assign, {"reason": reason}, dedupe_key="assign", priority=35)
    return job.id if job else None


def queue_character_recheck(session: Session, tag: Tag, reason: str) -> int | None:
    """Queue a high-priority assignment pass that re-checks one character's images first."""
    dedupe_key = f"assign:char:{tag.id}"
    job = session.execute(
        select(Job)
        .where(
            Job.dedupe_key == dedupe_key,
            Job.status.in_([JobStatus.pending, JobStatus.running]),
        )
        .order_by(Job.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    if job is None:
        job = enqueue(
            session,
            JobType.assign,
            {"reason": reason, "character_tag_id": tag.id, "recheck_character": True},
            dedupe_key=dedupe_key,
            priority=RECHECK_PRIORITY,
        )
    elif job.status == JobStatus.pending:
        job.run_after = dt.datetime.now(dt.UTC)
        job.priority = min(job.priority, RECHECK_PRIORITY)
    return job.id if job else None


def _master_image_count(session: Session, tag_id: int) -> int:
    return int(
        session.execute(
            select(func.count(func.distinct(Detection.image_id)))
            .join(Image, Image.id == Detection.image_id)
            .where(
                Detection.character_tag_id == tag_id,
                Detection.status == DetectionStatus.confirmed,
                Detection.is_master.is_(True),
                Image.trashed_at.is_(None),
            )
        ).scalar_one()
        or 0
    )


def _suggested_image_count(session: Session, tag_id: int) -> int:
    return int(
        session.execute(
            select(func.count(func.distinct(ImageTag.image_id)))
            .join(Image, Image.id == ImageTag.image_id)
            .where(
                ImageTag.tag_id == tag_id,
                ImageTag.status == TagStatus.suggested,
                Image.trashed_at.is_(None),
            )
        ).scalar_one()
        or 0
    )


def _has_character_reference(session: Session, tag_id: int) -> bool:
    return (
        session.execute(
            select(Cluster.id)
            .where(
                Cluster.named_tag_id == tag_id,
                Cluster.state == ClusterState.named,
                Cluster.centroid.isnot(None),
            )
            .limit(1)
        ).first()
        is not None
    )


def named_cluster_for(session: Session, tag: Tag) -> Cluster:
    """The character's main cluster (created on demand), where manual crops are filed."""
    cluster = session.execute(
        select(Cluster)
        .where(Cluster.named_tag_id == tag.id, Cluster.state == ClusterState.named)
        .order_by(Cluster.size.desc(), Cluster.id)
        .limit(1)
    ).scalar_one_or_none()
    if cluster is None:
        cluster = Cluster(state=ClusterState.named, named_tag_id=tag.id, size=0)
        session.add(cluster)
        session.flush()
    return cluster


# --------------------------------------------------------------------------- inbox


@router.get("/api/inbox")
def inbox(
    session: Db,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[str, Query(description="review|unassigned")] = "review",
):
    """The "needs review" queue: suggested detections, most ambiguous first."""
    if status == "unassigned":
        rows = (
            session.execute(
                select(Detection)
                .options(joinedload(Detection.character_tag), joinedload(Detection.cluster))
                .where(Detection.status == DetectionStatus.unassigned)
                .where(Detection.cluster_id.is_(None), Detection.embedding.isnot(None))
                .order_by(Detection.detector_score.desc(), Detection.id.desc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
        total_status = DetectionStatus.unassigned
    else:
        rows = review_queue(session, limit=limit, offset=offset)
        total_status = DetectionStatus.suggested

    # Everything the page needs, in a handful of queries instead of 4+ per row: the images
    # with their paths, the top character hints of every image, and each distinct cluster
    # once (rows of one character usually share a cluster).
    image_ids = list({d.image_id for d in rows})
    images = {
        i.id: i
        for i in session.execute(
            select(Image).where(Image.id.in_(image_ids)).options(selectinload(Image.paths))
        ).scalars()
    }
    hints = _character_hints(session, image_ids)
    distinct_clusters = list(
        {d.cluster.id: d.cluster for d in rows if d.cluster is not None}.values()
    )
    clusters = {c["id"]: c for c in clusters_out(session, distinct_clusters, samples=6)}
    items = []
    for detection in rows:
        image = images.get(detection.image_id)
        if image is None:
            continue
        cluster = clusters.get(detection.cluster_id) if detection.cluster_id is not None else None
        items.append(
            {
                "detection": detection_out(detection),
                "image": image_out(image),
                "cluster": cluster,
                "candidates": hints.get(detection.image_id, []),
            }
        )
    counted = select(func.count()).select_from(Detection).where(Detection.status == total_status)
    if total_status == DetectionStatus.unassigned:
        counted = counted.where(Detection.cluster_id.is_(None), Detection.embedding.isnot(None))
    elif total_status == DetectionStatus.suggested:  # like review_queue: trashed pictures wait
        counted = counted.join(Image, Image.id == Detection.image_id).where(
            Image.trashed_at.is_(None)
        )
    total = session.execute(counted).scalar_one()
    return {"total": int(total), "offset": offset, "items": items}


def _character_hints(session: Session, image_ids: list[int], per_image: int = 5):
    """The top WD14 character tags of each image (one query for all of them)."""
    if not image_ids:
        return {}
    ranked = (
        select(
            ImageTag.image_id.label("image_id"),
            Tag.id.label("tag_id"),
            Tag.name.label("name"),
            ImageTag.confidence.label("confidence"),
            func.row_number()
            .over(partition_by=ImageTag.image_id, order_by=ImageTag.confidence.desc())
            .label("rank"),
        )
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(
            ImageTag.image_id.in_(image_ids),
            Tag.category == TagCategory.character,
            ImageTag.status != TagStatus.rejected,
        )
        .subquery()
    )
    out: dict[int, list[dict[str, Any]]] = {}
    for image_id, tag_id, name, confidence in session.execute(
        select(ranked.c.image_id, ranked.c.tag_id, ranked.c.name, ranked.c.confidence)
        .where(ranked.c.rank <= per_image)
        .order_by(ranked.c.image_id, ranked.c.rank)
    ).all():
        out.setdefault(int(image_id), []).append(
            {"id": tag_id, "name": name, "confidence": confidence}
        )
    return out


@router.get("/api/inbox/stats")
def inbox_stats(session: Db):
    stats = character_stats(session)
    stats["unclustered"] = pending_count(session)
    stats["clusters_new"] = int(
        session.execute(
            select(func.count())
            .select_from(Cluster)
            .where(Cluster.state == ClusterState.new, Cluster.size >= settings.inbox_min_size)
        ).scalar_one()
    )
    return stats


@router.post("/api/inbox/accept")
def accept_suggestions(session: Db, payload: BulkAcceptInput):
    """Bulk-accept confident suggestions (spec section 6)."""
    accepted = bulk_accept(session, min_confidence=payload.min_confidence)
    return {"accepted": accepted}


RECHECK_PRIORITY = 30  # ahead of tagging: the person is waiting on the review tab


@router.post("/api/inbox/recheck")
def recheck_suggestions(session: Db) -> dict[str, Any]:
    """Match every open suggestion again against the characters as they are now.

    Confirming, naming and merging change the characters, so older suggestions can be stale.
    One assignment pass re-scores them: certain ones are confirmed and leave the queue, weak
    ones drop out, the rest get a fresh character and confidence. Reads no pictures. An
    assignment pass already waiting (e.g. debounced after new detections) is run now
    instead of queueing a second one.
    """
    from ..ml.assign import has_named_characters

    if not has_named_characters(session):
        raise HTTPException(
            status_code=409, detail="Name a character first; there is nothing to match against."
        )
    job = session.execute(
        select(Job)
        .where(
            Job.dedupe_key == "assign",
            Job.status.in_([JobStatus.pending, JobStatus.running]),
        )
        .order_by(Job.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    if job is None:
        job = enqueue(
            session,
            JobType.assign,
            {"reason": "re-check from the review tab"},
            dedupe_key="assign",
            priority=RECHECK_PRIORITY,
        )
    elif job.status == JobStatus.pending:
        job.run_after = dt.datetime.now(dt.UTC)
        job.priority = min(job.priority, RECHECK_PRIORITY)
    session.commit()
    suggested = session.execute(
        select(func.count())
        .select_from(Detection)
        .where(Detection.status == DetectionStatus.suggested)
    ).scalar_one()
    return {"job_id": job.id if job else None, "suggested": int(suggested)}


@router.post("/api/inbox/weak-labels")
def weak_labels(session: Db):
    """Re-derive weak labels (solo + confident WD14 character) and re-cluster."""
    job = enqueue(
        session,
        JobType.cluster,
        {"refresh_weak_labels": True},
        dedupe_key="cluster",
        priority=40,
    )
    session.commit()
    return {"cluster_job": job.id if job else None}


@router.post("/api/detections/{detection_id}/decision")
def detection_decision(session: Db, detection_id: int, payload: ReviewDecision):
    """Accept / reject / ignore / undo one detection (inbox, review queue, image overlay)."""
    detection = get_detection_or_404(session, detection_id)
    old_cluster = detection.cluster_id
    action = payload.action
    if action == "accept":
        tag: Tag | None = None
        if payload.tag is not None:
            tag = session.get(Tag, payload.tag)
            if tag is None or tag.category != TagCategory.character:
                raise HTTPException(status_code=404, detail="character tag not found")
        elif payload.name:
            tag = character_tag(session, payload.name)
        elif detection.character_tag_id is not None:
            tag = session.get(Tag, detection.character_tag_id)
        if tag is None:
            raise HTTPException(status_code=400, detail="accept needs a character (tag or name)")
        if detection.character_tag_id != tag.id:
            detection.is_master = False
        detection.character_tag_id = tag.id
        detection.status = DetectionStatus.confirmed
        detection.confidence = 1.0
        detection.source = TagSource.manual
        current = session.get(Cluster, detection.cluster_id) if detection.cluster_id else None
        if current is None or current.named_tag_id != tag.id:
            # file it with the character so it becomes a kNN sample for future matches
            detection.cluster_id = named_cluster_for(session, tag).id
    elif action == "reject":  # "not a character / false detection"
        detection.status = DetectionStatus.rejected
        detection.character_tag_id = None
        detection.is_master = False
    elif action == "ignore":  # a real person, but an extra / mob we do not care about
        detection.status = DetectionStatus.ignored
        detection.character_tag_id = None
        detection.is_master = False
    elif action == "undo":  # send it back through clustering
        detection.status = DetectionStatus.unassigned
        detection.cluster_id = None
        detection.character_tag_id = None
        detection.confidence = 0.0
        detection.is_master = False
    else:  # pragma: no cover - pydantic Literal guards this
        raise HTTPException(status_code=400, detail=f"unknown action {action!r}")
    session.flush()
    for cid in {old_cluster, detection.cluster_id} - {None}:
        recompute_centroid(session, cid, commit=False)
    sync_character_tags(session, detection.image_id)
    session.commit()
    session.refresh(detection)  # reload the character relationship for the response
    return {"detection": detection_out(detection)}


@router.post("/api/detections/{detection_id}/master")
def set_detection_master(session: Db, detection_id: int, payload: MasterDetectionInput):
    """Mark or unmark a single detection as a master reference crop for its character."""
    detection = get_detection_or_404(session, detection_id)
    if detection.character_tag_id is None:
        raise HTTPException(
            status_code=400, detail="Assign this box to a character before marking it as master."
        )
    tag = get_character_or_404(session, int(detection.character_tag_id))
    touched: set[int] = set()
    if detection.cluster_id is not None:
        touched.add(int(detection.cluster_id))
    if payload.is_master:
        detection.status = DetectionStatus.confirmed
        detection.source = TagSource.manual
        detection.confidence = 1.0
        detection.is_master = True
        current = session.get(Cluster, detection.cluster_id) if detection.cluster_id else None
        if current is None or current.named_tag_id != tag.id:
            detection.cluster_id = named_cluster_for(session, tag).id
            touched.add(int(detection.cluster_id))
        set_manual_tag(session, detection.image_id, tag)
        sync_character_tags(session, detection.image_id)
        if detection.embedding is None:
            enqueue(
                session,
                JobType.embed,
                {"image_id": detection.image_id},
                dedupe_key=f"embed:{detection.image_id}",
                priority=15,
            )
    else:
        detection.is_master = False
    session.flush()
    for cid in sorted(touched):
        recompute_centroid(session, cid, commit=False)
    job_id = (
        queue_character_recheck(session, tag, f"master crop updated for {tag.name}")
        if payload.rerun
        else None
    )
    session.commit()
    session.refresh(detection)
    return {
        "detection": detection_out(detection),
        "master_count": _master_image_count(session, tag.id),
        "job_id": job_id,
    }


# --------------------------------------------------------------------------- clusters


@router.get("/api/clusters")
def list_clusters(
    session: Db,
    state: Annotated[str, Query(description="new|named|ignored|review|all")] = "new",
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
    min_size: Annotated[int | None, Query(ge=1)] = None,
    q: Annotated[str, Query(description="filter by suggested/named name")] = "",
):
    """Characters inbox: clusters sorted by size, small ones hidden (spec default N=3)."""
    stmt = select(Cluster)
    if state == "review":
        stmt = stmt.where(Cluster.review_needed > 0, Cluster.state == ClusterState.new)
    elif state != "all":
        try:
            stmt = stmt.where(Cluster.state == ClusterState(state))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown state {state!r}") from exc
    default_floor = settings.inbox_min_size if state in ("new", "review") else 1
    floor = min_size if min_size is not None else default_floor
    stmt = stmt.where(Cluster.size >= floor)
    if q:
        from ..search.query import token_like_clause

        clause = token_like_clause(func.coalesce(Tag.name, Cluster.suggested_name, ""), q)
        if clause is not None:
            stmt = stmt.outerjoin(Tag, Tag.id == Cluster.named_tag_id).where(clause)
    total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    stmt = stmt.options(joinedload(Cluster.named_tag)).order_by(
        Cluster.size.desc(), Cluster.suggested_score.desc(), Cluster.id.desc()
    )
    rows = session.execute(stmt.limit(limit).offset(offset)).scalars().all()
    return {
        "total": int(total),
        "offset": offset,
        "min_size": floor,
        "items": clusters_out(session, list(rows), samples=8),
    }


@router.get("/api/clusters/{cluster_id}")
def cluster_detail(session: Db, cluster_id: int, limit: Annotated[int, Query(ge=1, le=2000)] = 500):
    cluster = get_cluster_or_404(session, cluster_id)
    out = cluster_out(session, cluster, samples=24)
    out["detections"] = [
        detection_out(d)
        for d in session.execute(
            select(Detection)
            .options(joinedload(Detection.character_tag))
            .where(Detection.cluster_id == cluster_id)
            .order_by(Detection.status, Detection.confidence.desc(), Detection.id)
            .limit(limit)
        ).scalars()
    ]
    return out


@router.post("/api/clusters/{cluster_id}/name")
def name_cluster(session: Db, cluster_id: int, payload: NameClusterInput):
    """Name a cluster: creates (or reuses) the character tag and tags every member image.

    Naming with an existing character's name is how a cluster is merged into a character
    the library already knows (same character, another outfit or art style).
    """
    cluster = get_cluster_or_404(session, cluster_id)
    tag = character_tag(session, payload.name.strip(), payload.series)
    for alias in payload.aliases:
        add_alias(session, tag, alias)
    if payload.create_alias and cluster.suggested_name and cluster.suggested_name != tag.name:
        add_alias(session, tag, cluster.suggested_name)
    confirmed = apply_cluster_name(session, cluster, tag)
    job = queue_assign(session, f"named cluster {cluster_id}")
    session.commit()
    return {
        "cluster": cluster_out(session, cluster),
        "tag": {"id": tag.id, "name": tag.name},
        "confirmed": confirmed,
        "assign_job": job,
    }


@router.post("/api/clusters/{cluster_id}/assign")
def assign_cluster(session: Db, cluster_id: int, payload: AssignInput):
    """Attach a cluster to an existing character tag instead of creating a new one."""
    cluster = get_cluster_or_404(session, cluster_id)
    tag = session.get(Tag, payload.tag)
    if tag is None:
        raise HTTPException(status_code=404, detail="tag not found")
    if tag.category != TagCategory.character:
        raise HTTPException(status_code=400, detail="tag must be category=character")
    confirmed = apply_cluster_name(session, cluster, tag)
    job = queue_assign(session, f"assigned cluster {cluster_id}")
    session.commit()
    return {"cluster": cluster_out(session, cluster), "confirmed": confirmed, "assign_job": job}


@router.post("/api/clusters/{cluster_id}/ignore")
def ignore_cluster(session: Db, cluster_id: int):
    """Extras, mobs, non-characters: park the cluster and freeze its undecided crops."""
    cluster = get_cluster_or_404(session, cluster_id)
    cluster.state = ClusterState.ignored
    session.execute(
        update(Detection)
        .where(
            Detection.cluster_id == cluster_id,
            Detection.status.in_([DetectionStatus.unassigned, DetectionStatus.suggested]),
        )
        .values(status=DetectionStatus.ignored, character_tag_id=None)
    )
    resync_images(session, cluster_image_ids(session, cluster_id))
    session.commit()
    return {"cluster": cluster_out(session, cluster)}


@router.post("/api/clusters/{cluster_id}/unignore")
def unignore_cluster(session: Db, cluster_id: int):
    cluster = get_cluster_or_404(session, cluster_id)
    session.execute(
        update(Detection)
        .where(Detection.cluster_id == cluster_id, Detection.status == DetectionStatus.ignored)
        .values(status=DetectionStatus.unassigned)
    )
    if cluster.named_tag_id:
        tag = session.get(Tag, cluster.named_tag_id)
        if tag is not None:
            apply_cluster_name(session, cluster, tag)
    else:
        cluster.state = ClusterState.new
    job = queue_assign(session, f"unignored cluster {cluster_id}")
    session.commit()
    return {"cluster": cluster_out(session, cluster), "assign_job": job}


@router.post("/api/clusters/{cluster_id}/merge")
def merge_clusters(
    session: Db, cluster_id: int, into: Annotated[int, Query(description="target cluster id")]
):
    """Merge this cluster into another one (cheap, per spec section 12)."""
    source = get_cluster_or_404(session, cluster_id)
    target = get_cluster_or_404(session, into)
    if source.id == target.id:
        raise HTTPException(status_code=400, detail="cannot merge a cluster into itself")
    if source.named_tag_id and target.named_tag_id and source.named_tag_id != target.named_tag_id:
        raise HTTPException(
            status_code=409,
            detail="both clusters are named after different characters; rename one first",
        )
    affected = set(cluster_image_ids(session, source.id)) | set(
        cluster_image_ids(session, target.id)
    )
    name_id = target.named_tag_id or source.named_tag_id
    session.execute(
        update(Detection).where(Detection.cluster_id == source.id).values(cluster_id=target.id)
    )
    session.delete(source)
    session.flush()
    if name_id:
        tag = session.get(Tag, name_id)
        if tag is not None:
            apply_cluster_name(session, target, tag)
    else:
        recompute_centroid(session, target.id, commit=False)
    resync_images(session, affected)
    queue_assign(session, f"merged {cluster_id} into {into}")
    session.commit()
    return {"target": cluster_out(session, target)}


@router.post("/api/clusters/{cluster_id}/split")
def split_cluster(session: Db, cluster_id: int, payload: SplitInput):
    """Pull selected crops out of a cluster (spec section 6, "split / reject crops")."""
    cluster = get_cluster_or_404(session, cluster_id)
    ids = list(
        session.execute(
            select(Detection.id).where(
                Detection.id.in_(payload.detection_ids), Detection.cluster_id == cluster_id
            )
        ).scalars()
    )
    if not ids:
        raise HTTPException(status_code=400, detail="none of those detections are in the cluster")
    affected = set(
        session.execute(select(Detection.image_id).where(Detection.id.in_(ids))).scalars()
    )
    moved_to: int | None = None
    if payload.action == "reject":
        session.execute(
            update(Detection)
            .where(Detection.id.in_(ids))
            .values(status=DetectionStatus.rejected, character_tag_id=None, is_master=False)
        )
    elif payload.action == "unassign":
        session.execute(
            update(Detection)
            .where(Detection.id.in_(ids))
            .values(
                cluster_id=None,
                status=DetectionStatus.unassigned,
                character_tag_id=None,
                confidence=0.0,
                is_master=False,
            )
        )
    else:
        new_cluster = Cluster(state=ClusterState.new, size=len(ids))
        session.add(new_cluster)
        session.flush()
        session.execute(
            update(Detection)
            .where(Detection.id.in_(ids))
            .values(
                cluster_id=new_cluster.id,
                status=DetectionStatus.unassigned,
                character_tag_id=None,
                confidence=0.0,
                is_master=False,
            )
        )
        session.flush()
        if payload.name:
            apply_cluster_name(session, new_cluster, character_tag(session, payload.name))
        else:
            recompute_centroid(session, new_cluster.id, commit=False)
        moved_to = new_cluster.id

    recompute_centroid(session, cluster_id, commit=False)
    resync_images(session, affected)
    session.commit()
    return {
        "moved": len(ids),
        "new_cluster": moved_to,
        "cluster": cluster_out(session, cluster),
    }


# --------------------------------------------------------------------------- manual boxes


@router.post("/api/images/{image_id}/detections", status_code=201)
def create_detection(session: Db, image_id: int, payload: DetectionBox):
    """Human-drawn box (spec section 6: add a missed character manually)."""
    image = session.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail=f"image {image_id} not found")
    if payload.x + payload.w > 1.0001 or payload.y + payload.h > 1.0001:
        raise HTTPException(status_code=400, detail="box extends past the image")
    tag: Tag | None = None
    if payload.tag is not None:
        tag = session.get(Tag, payload.tag)
        if tag is None or tag.category != TagCategory.character:
            raise HTTPException(status_code=400, detail="tag must be an existing character tag")
    elif payload.name:
        tag = character_tag(session, payload.name)
    detection = Detection(
        image_id=image_id,
        x=payload.x,
        y=payload.y,
        w=payload.w,
        h=payload.h,
        detector="manual",
        detector_score=1.0,
        status=DetectionStatus.confirmed if tag else DetectionStatus.unassigned,
        source=TagSource.manual,
        confidence=1.0 if tag else 0.0,
        character_tag_id=tag.id if tag else None,
        cluster_id=named_cluster_for(session, tag).id if tag else None,
    )
    session.add(detection)
    image.person_count = (image.person_count or 0) + 1
    session.flush()
    sync_character_tags(session, image_id)
    job = enqueue(
        session, JobType.embed, {"image_id": image_id}, dedupe_key=f"embed:{image_id}", priority=15
    )
    session.commit()
    return {"detection": detection_out(detection), "embed_job": job.id if job else None}


@router.patch("/api/detections/{detection_id}")
def update_detection(session: Db, detection_id: int, payload: DetectionPatch):
    detection = get_detection_or_404(session, detection_id)
    box = payload.model_dump(exclude_none=True)
    new = {k: box.get(k, getattr(detection, k)) for k in ("x", "y", "w", "h")}
    if min(new.values()) < 0 or new["w"] <= 0 or new["h"] <= 0:
        raise HTTPException(status_code=400, detail="invalid box")
    if new["x"] + new["w"] > 1.0001 or new["y"] + new["h"] > 1.0001:
        raise HTTPException(status_code=400, detail="box extends past the image")
    for key, value in new.items():
        setattr(detection, key, value)
    detection.embedding = None  # the crop changed: re-embed
    thumbs.drop_crop_cache(detection.id)
    enqueue(
        session,
        JobType.embed,
        {"image_id": detection.image_id},
        dedupe_key=f"embed:{detection.image_id}",
        priority=15,
    )
    session.commit()
    return {"detection": detection_out(detection)}


@router.delete("/api/detections/{detection_id}", status_code=204)
def delete_detection(session: Db, detection_id: int):
    detection = get_detection_or_404(session, detection_id)
    image_id, cluster_id = detection.image_id, detection.cluster_id
    session.delete(detection)
    session.flush()
    thumbs.drop_crop_cache(detection_id)
    image = session.get(Image, image_id)
    if image is not None:
        image.person_count = int(
            session.execute(
                select(func.count()).select_from(Detection).where(Detection.image_id == image_id)
            ).scalar_one()
        )
    if cluster_id is not None:
        recompute_centroid(session, cluster_id, commit=False)
    sync_character_tags(session, image_id)
    session.commit()


# --------------------------------------------------------------------------- characters


@router.get("/api/characters")
def list_characters(
    session: Db,
    q: Annotated[str, Query()] = "",
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
    sort: Annotated[str, Query(description="count|name")] = "count",
):
    stmt = (
        select(Tag, TagCount.confirmed)
        .outerjoin(TagCount, TagCount.tag_id == Tag.id)
        .where(Tag.category == TagCategory.character, Tag.merged_into_id.is_(None))
    )
    if q:
        from sqlalchemy import or_
        from sqlalchemy.orm import aliased

        from ..search.query import token_like_clause

        series_tag = aliased(Tag)
        name_clause = token_like_clause(Tag.name, q)
        series_clause = token_like_clause(series_tag.name, q)
        if name_clause is not None and series_clause is not None:
            stmt = stmt.outerjoin(series_tag, series_tag.id == Tag.series_tag_id).where(
                or_(name_clause, series_clause)
            )
    total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    if sort == "name":
        stmt = stmt.order_by(Tag.name)
    else:
        stmt = stmt.order_by(func.coalesce(TagCount.confirmed, 0).desc(), Tag.name)
    rows = session.execute(stmt.limit(limit).offset(offset)).all()
    tag_ids = [tag.id for tag, _count in rows]
    samples: dict[int, list[int]] = {tid: [] for tid in tag_ids}
    if tag_ids:
        ranked = (
            select(
                ImageTag.tag_id.label("tag_id"),
                ImageTag.image_id.label("image_id"),
                func.row_number()
                .over(partition_by=ImageTag.tag_id, order_by=ImageTag.image_id.desc())
                .label("rn"),
            )
            .where(ImageTag.tag_id.in_(tag_ids), ImageTag.status == TagStatus.confirmed)
            .subquery()
        )
        for tid, iid in session.execute(
            select(ranked.c.tag_id, ranked.c.image_id)
            .where(ranked.c.rn <= 4)
            .order_by(ranked.c.tag_id, ranked.c.rn)
        ).all():
            samples[int(tid)].append(int(iid))
    items = [
        {
            "id": tag.id,
            "name": tag.name,
            "display_name": tag.display_name,
            "count": int(count or 0),
            "series": tag.series_tag_id,
            "sample_image_ids": samples[tag.id],
        }
        for tag, count in rows
    ]
    return {"total": int(total), "offset": offset, "items": items}


@router.get("/api/characters/calibration")
def calibration_result(session: Db):
    row = session.get(SettingKV, "calibration")
    if row is None:
        return {"ok": False, "reason": "not run yet"}
    try:
        return json.loads(row.value)
    except ValueError:
        return {"ok": False, "reason": "stored result unreadable"}


@router.post("/api/characters/calibrate")
def calibrate(session: Db):
    """Queue threshold calibration from confirmed detections (runs in the worker)."""
    job = enqueue(session, JobType.calibrate, {}, dedupe_key="calibrate", priority=20)
    session.commit()
    return {"job": job.id if job else None}


@router.post("/api/characters/calibration/apply")
def apply_calibration(session: Db):
    from .. import overrides

    result = calibration_result(session)
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail="no usable calibration result yet")
    values = {**result.get("confirm_setting", {}), **result.get("suggest_setting", {})}
    applied, rejected = overrides.set_overrides(session, values)
    queue_assign(session, "calibrated thresholds")
    session.commit()
    return {"applied": applied, "rejected": rejected}


@router.get("/api/characters/{tag_id}")
def character_detail(session: Db, tag_id: int):
    tag = session.get(Tag, tag_id)
    if tag is None or tag.category != TagCategory.character:
        raise HTTPException(status_code=404, detail="character not found")
    aliases = [
        row
        for row in session.execute(
            select(TagAlias.alias).where(TagAlias.tag_id == tag_id)
        ).scalars()
    ]
    series = None
    if tag.series_tag_id:
        parent = session.get(Tag, tag.series_tag_id)
        series = {"id": parent.id, "name": parent.name} if parent else None
    cluster_rows = list(
        session.execute(
            select(Cluster)
            .options(joinedload(Cluster.named_tag))
            .where(Cluster.named_tag_id == tag_id)
            .order_by(Cluster.size.desc())
        )
        .scalars()
        .all()
    )
    clusters = clusters_out(session, cluster_rows, samples=6)
    count = session.execute(
        select(func.count())
        .select_from(ImageTag)
        .where(ImageTag.tag_id == tag_id, ImageTag.status == TagStatus.confirmed)
    ).scalar_one()
    by_source = dict(
        session.execute(
            select(Detection.source, func.count())
            .where(
                Detection.character_tag_id == tag_id,
                Detection.status == DetectionStatus.confirmed,
            )
            .group_by(Detection.source)
        ).all()
    )
    return {
        "id": tag.id,
        "name": tag.name,
        "display_name": tag.display_name,
        "description": tag.description,
        "series": series,
        "aliases": aliases,
        "image_count": int(count),
        "master_count": _master_image_count(session, tag_id),
        "master_weight": float(settings.master_weight),
        "detections_by_source": {
            (k.value if hasattr(k, "value") else str(k)): int(v) for k, v in by_source.items()
        },
        "suggested": _suggested_image_count(session, tag_id),
        "clusters": clusters,
    }


@router.get("/api/characters/{tag_id}/detections")
def character_detections(
    session: Db,
    tag_id: int,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
    status: Annotated[str | None, Query()] = None,
):
    stmt = select(Detection).where(Detection.character_tag_id == tag_id)
    if status:
        try:
            stmt = stmt.where(Detection.status == DetectionStatus(status))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown status {status!r}") from exc
    rows = (
        session.execute(
            stmt.options(joinedload(Detection.character_tag))
            .order_by(Detection.confidence.asc(), Detection.id.desc())
            .limit(limit)
        )
        .scalars()
        .all()
    )
    return [detection_out(d) for d in rows]


@router.get("/api/characters/{tag_id}/images")
def character_images(
    session: Db,
    tag_id: int,
    limit: Annotated[int, Query(ge=1, le=500)] = 120,
    offset: Annotated[int, Query(ge=0)] = 0,
    verified: Annotated[str, Query(description="all|master|verified|unverified|suggested")] = "all",
    sort: Annotated[str, Query(description="newest|oldest|confidence_desc|confidence_asc")] = (
        "newest"
    ),
):
    """Every picture tagged (or suggested) as this character, with filter and sort."""
    if verified not in ("all", "master", "verified", "unverified", "suggested"):
        raise HTTPException(status_code=400, detail=f"unknown verified filter {verified!r}")
    if sort not in ("newest", "oldest", "confidence_desc", "confidence_asc"):
        raise HTTPException(status_code=400, detail=f"unknown sort {sort!r}")
    get_character_or_404(session, tag_id)

    is_suggestions = verified == "suggested"
    target_det_status = DetectionStatus.suggested if is_suggestions else DetectionStatus.confirmed
    target_tag_status = TagStatus.suggested if is_suggestions else TagStatus.confirmed

    det_stats = (
        select(
            Detection.image_id.label("image_id"),
            func.count().label("people"),
            func.max(
                case(
                    (Detection.status == target_det_status, Detection.confidence),
                    else_=None,
                )
            ).label("det_confidence"),
            func.max(
                case(
                    (
                        (Detection.status == DetectionStatus.confirmed)
                        & (Detection.source == TagSource.manual),
                        1,
                    ),
                    else_=0,
                )
            ).label("has_manual_det"),
            func.max(
                case(
                    (
                        (Detection.status == DetectionStatus.confirmed)
                        & Detection.is_master.is_(True),
                        1,
                    ),
                    else_=0,
                )
            ).label("has_master_det"),
        )
        .where(Detection.character_tag_id == tag_id)
        .group_by(Detection.image_id)
        .subquery()
    )

    is_master_expr = func.coalesce(det_stats.c.has_master_det, 0) == 1
    is_verified_expr = (
        (ImageTag.source == TagSource.manual)
        | (func.coalesce(det_stats.c.has_manual_det, 0) == 1)
        | is_master_expr
    )
    confidence_expr = case(
        (is_verified_expr & (ImageTag.status == TagStatus.confirmed), 1.0),
        (
            ImageTag.source.in_([TagSource.knn, TagSource.cluster]),
            func.coalesce(det_stats.c.det_confidence, ImageTag.confidence, 0.0),
        ),
        (
            det_stats.c.det_confidence.is_not(None)
            & (det_stats.c.det_confidence > func.coalesce(ImageTag.confidence, 0.0)),
            det_stats.c.det_confidence,
        ),
        else_=func.coalesce(ImageTag.confidence, 0.0),
    )

    linked = (
        select(
            ImageTag.image_id.label("image_id"),
            ImageTag.source.label("source"),
            func.coalesce(det_stats.c.people, 0).label("people"),
            is_verified_expr.label("verified"),
            is_master_expr.label("is_master"),
            confidence_expr.label("confidence"),
        )
        .join(Image, Image.id == ImageTag.image_id)
        .outerjoin(det_stats, det_stats.c.image_id == ImageTag.image_id)
        .where(
            ImageTag.tag_id == tag_id,
            ImageTag.status == target_tag_status,
            Image.trashed_at.is_(None),
        )
    )
    if verified == "master":
        linked = linked.where(is_master_expr)
    elif verified == "verified":
        linked = linked.where(is_verified_expr)
    elif verified == "unverified":
        linked = linked.where(~is_verified_expr)

    total = session.execute(select(func.count()).select_from(linked.subquery())).scalar_one()

    if sort == "oldest":
        order_cols = (ImageTag.image_id.asc(),)
    elif sort == "confidence_desc":
        order_cols = (confidence_expr.desc(), ImageTag.image_id.desc())
    elif sort == "confidence_asc":
        order_cols = (confidence_expr.asc(), ImageTag.image_id.desc())
    else:
        order_cols = (ImageTag.image_id.desc(),)

    rows = session.execute(linked.order_by(*order_cols).limit(limit).offset(offset)).all()
    ids = [int(r.image_id) for r in rows]
    images = (
        {
            i.id: i
            for i in session.execute(
                select(Image).where(Image.id.in_(ids)).options(selectinload(Image.paths))
            ).scalars()
        }
        if ids
        else {}
    )
    items = [
        {
            "image": image_out(images[int(r.image_id)]),
            "source": r.source.value if hasattr(r.source, "value") else str(r.source),
            "people": int(r.people or 0),
            "verified": False if is_suggestions else bool(r.verified),
            "is_master": False if is_suggestions else bool(r.is_master),
            "suggested": is_suggestions,
            "confidence": round(float(r.confidence or 0.0), 4),
        }
        for r in rows
        if int(r.image_id) in images
    ]
    return {"total": int(total), "offset": offset, "items": items}


@router.post("/api/characters/{tag_id}/images/master")
def set_character_master_images(session: Db, tag_id: int, payload: MasterImagesInput):
    """Apply or remove master picture status for a character and re-run its images."""
    tag = get_character_or_404(session, tag_id)
    unique_ids = list(dict.fromkeys(int(i) for i in payload.image_ids))
    updated = 0
    skipped_no_detection = 0
    touched_clusters: set[int] = set()
    need_embed: set[int] = set()
    default_cluster: Cluster | None = None

    if payload.is_master:
        for image_id in unique_ids:
            if session.get(Image, image_id) is None:
                continue
            dets = (
                session.execute(
                    select(Detection).where(
                        Detection.image_id == image_id,
                        Detection.character_tag_id == tag.id,
                        Detection.status.notin_(
                            [DetectionStatus.rejected, DetectionStatus.ignored]
                        ),
                    )
                )
                .scalars()
                .all()
            )
            if not dets:
                # If the picture has one unassigned/suggested person, adopt it as this character.
                candidates = (
                    session.execute(
                        select(Detection).where(
                            Detection.image_id == image_id,
                            Detection.status.in_(
                                [DetectionStatus.unassigned, DetectionStatus.suggested]
                            ),
                        )
                    )
                    .scalars()
                    .all()
                )
                if len(candidates) == 1:
                    dets = candidates
            if not dets:
                skipped_no_detection += 1
                continue

            for d in dets:
                old_cid = d.cluster_id
                current_cluster = session.get(Cluster, old_cid) if old_cid else None
                if current_cluster is None or current_cluster.named_tag_id != tag.id:
                    if default_cluster is None:
                        default_cluster = named_cluster_for(session, tag)
                    d.cluster_id = default_cluster.id
                d.character_tag_id = tag.id
                d.status = DetectionStatus.confirmed
                d.source = TagSource.manual
                d.confidence = 1.0
                d.is_master = True
                if old_cid:
                    touched_clusters.add(int(old_cid))
                if d.cluster_id:
                    touched_clusters.add(int(d.cluster_id))
                if d.embedding is None:
                    need_embed.add(image_id)
            set_manual_tag(session, image_id, tag)
            session.flush()
            sync_character_tags(session, image_id)
            updated += 1
    else:
        for image_id in unique_ids:
            dets = (
                session.execute(
                    select(Detection).where(
                        Detection.image_id == image_id,
                        Detection.character_tag_id == tag.id,
                        Detection.is_master.is_(True),
                    )
                )
                .scalars()
                .all()
            )
            if not dets:
                continue
            for d in dets:
                d.is_master = False
                if d.cluster_id:
                    touched_clusters.add(int(d.cluster_id))
            updated += 1

    session.flush()
    for cid in sorted(touched_clusters):
        recompute_centroid(session, cid, commit=False)
    for iid in sorted(need_embed):
        enqueue(session, JobType.embed, {"image_id": iid}, dedupe_key=f"embed:{iid}", priority=15)

    job_id = (
        queue_character_recheck(session, tag, f"master pictures updated for {tag.name}")
        if payload.rerun and updated > 0
        else None
    )
    session.commit()
    return {
        "updated": updated,
        "skipped_no_detection": skipped_no_detection,
        "master_count": _master_image_count(session, tag.id),
        "job_id": job_id,
    }


@router.post("/api/characters/{tag_id}/recheck")
def recheck_character_images(session: Db, tag_id: int):
    """Re-run recognition on this character's images and search unverified ones for suggestions."""
    tag = get_character_or_404(session, tag_id)
    if not _has_character_reference(session, tag.id):
        raise HTTPException(
            status_code=409,
            detail=(
                "This character has no reference crops yet; "
                "mark a master picture or confirm a crop first."
            ),
        )
    job_id = queue_character_recheck(session, tag, f"re-run character {tag.name}")
    session.commit()
    return {"job_id": job_id}


@router.post("/api/characters/{tag_id}/images/suggestions/accept")
def accept_character_suggestions(session: Db, tag_id: int, payload: VerifyImagesInput):
    """Accept suggested pictures for this character, confirming their detections and tags."""
    tag = get_character_or_404(session, tag_id)
    unique_ids = list(dict.fromkeys(int(i) for i in payload.image_ids))
    accepted = 0
    touched_clusters: set[int] = set()
    default_cluster: Cluster | None = None

    for image_id in unique_ids:
        if session.get(Image, image_id) is None:
            continue
        dets = (
            session.execute(
                select(Detection).where(
                    Detection.image_id == image_id,
                    Detection.character_tag_id == tag.id,
                    Detection.status == DetectionStatus.suggested,
                )
            )
            .scalars()
            .all()
        )
        img_tag = session.execute(
            select(ImageTag).where(
                ImageTag.image_id == image_id,
                ImageTag.tag_id == tag.id,
                ImageTag.status == TagStatus.suggested,
            )
        ).scalar_one_or_none()
        if not dets and img_tag is None:
            continue
        for d in dets:
            old_cid = d.cluster_id
            current_cluster = session.get(Cluster, old_cid) if old_cid else None
            if current_cluster is None or current_cluster.named_tag_id != tag.id:
                if default_cluster is None:
                    default_cluster = named_cluster_for(session, tag)
                d.cluster_id = default_cluster.id
            d.status = DetectionStatus.confirmed
            d.source = TagSource.manual
            d.confidence = 1.0
            if old_cid:
                touched_clusters.add(int(old_cid))
            if d.cluster_id:
                touched_clusters.add(int(d.cluster_id))
        set_manual_tag(session, image_id, tag)
        session.flush()
        sync_character_tags(session, image_id)
        accepted += 1

    for cid in sorted(touched_clusters):
        recompute_centroid(session, cid, commit=False)
    job_id = (
        queue_character_recheck(session, tag, f"accepted suggestions for {tag.name}")
        if accepted > 0 and _has_character_reference(session, tag.id)
        else None
    )
    session.commit()
    return {"accepted": accepted, "job_id": job_id}


@router.post("/api/characters/{tag_id}/images/verify")
def verify_character_images(session: Db, tag_id: int, payload: VerifyImagesInput):
    """Mark tagged pictures of this character as manually verified and search for suggestions."""
    tag = get_character_or_404(session, tag_id)
    matched_ids = list(
        session.execute(
            select(ImageTag.image_id).where(
                ImageTag.image_id.in_(payload.image_ids),
                ImageTag.tag_id == tag_id,
                ImageTag.status == TagStatus.confirmed,
            )
        ).scalars()
    )
    job_id: int | None = None
    if matched_ids:
        session.execute(
            update(ImageTag)
            .where(
                ImageTag.image_id.in_(matched_ids),
                ImageTag.tag_id == tag_id,
                ImageTag.status == TagStatus.confirmed,
            )
            .values(source=TagSource.manual, confidence=1.0)
        )
        session.execute(
            update(Detection)
            .where(
                Detection.image_id.in_(matched_ids),
                Detection.character_tag_id == tag_id,
                Detection.status == DetectionStatus.confirmed,
            )
            .values(source=TagSource.manual, confidence=1.0)
        )
        session.flush()
        if _has_character_reference(session, tag.id):
            job_id = queue_character_recheck(session, tag, f"verified pictures for {tag.name}")
        session.commit()
    return {"verified": len(matched_ids), "job_id": job_id}


@router.post("/api/characters/{tag_id}/images/move")
def move_character_images(session: Db, tag_id: int, payload: MoveImagesInput):
    """Take pictures off this character, and give them to another one if it is named.

    The removal is remembered (like removing the tag by hand), so neither WD14 nor the
    character matcher puts the picture back. The people found in it that carried this
    character go to the new one as confirmed crops, or back to the pool when there is none.
    """
    source = get_character_or_404(session, tag_id)
    target: Tag | None = None
    if payload.tag is not None:
        target = get_character_or_404(session, payload.tag)
    elif payload.name and payload.name.strip():
        target = character_tag(session, payload.name.strip())
    if target is not None and target.id == source.id:
        raise HTTPException(status_code=400, detail="that is already this character")
    cluster: Cluster | None = None
    touched: set[int] = set()
    moved = 0
    linked = set(
        session.execute(
            select(ImageTag.image_id).where(
                ImageTag.image_id.in_(payload.image_ids),
                ImageTag.tag_id == source.id,
                ImageTag.status != TagStatus.rejected,
            )
        ).scalars()
    ) | set(
        session.execute(
            select(Detection.image_id).where(
                Detection.image_id.in_(payload.image_ids),
                Detection.character_tag_id == source.id,
            )
        ).scalars()
    )
    for image_id in sorted(linked):
        carried = (
            session.execute(
                select(Detection).where(
                    Detection.image_id == image_id, Detection.character_tag_id == source.id
                )
            )
            .scalars()
            .all()
        )
        touched.update(d.cluster_id for d in carried if d.cluster_id is not None)
        reject_tag(session, image_id, source.id)  # also sends its crops back to the pool
        if target is not None:
            set_manual_tag(session, image_id, target)
            if carried and cluster is None:
                cluster = named_cluster_for(session, target)
            for detection in carried:
                detection.character_tag_id = target.id
                detection.status = DetectionStatus.confirmed
                detection.source = TagSource.manual
                detection.confidence = 1.0
                detection.is_master = False
                detection.cluster_id = cluster.id
            if cluster is not None and carried:
                touched.add(cluster.id)
        session.flush()
        sync_character_tags(session, image_id)
        moved += 1
    for cluster_id in sorted(touched):
        recompute_centroid(session, cluster_id, commit=False)
    session.commit()
    return {
        "moved": moved,
        "to": {"id": target.id, "name": target.name} if target is not None else None,
    }


@router.get("/api/characters/{tag_id}/spot-check")
def character_spot_check(
    session: Db,
    tag_id: int,
    n: Annotated[int, Query(ge=1, le=200)] = 24,
    seed: Annotated[int | None, Query()] = None,
):
    """Random sample of a character's confirmed crops, to estimate precision by eye."""
    tag = session.get(Tag, tag_id)
    if tag is None:
        raise HTTPException(status_code=404, detail="character not found")
    rows = spot_check(session, tag_id, n=n, seed=seed)
    return {"tag": {"id": tag.id, "name": tag.name}, "items": [detection_out(d) for d in rows]}


@router.post("/api/characters/{tag_id}/alias", status_code=201)
def add_character_alias(
    session: Db, tag_id: int, alias: Annotated[str, Query(min_length=1, max_length=256)]
):
    tag = session.get(Tag, tag_id)
    if tag is None:
        raise HTTPException(status_code=404, detail="tag not found")
    if not add_alias(session, tag, alias):
        session.rollback()
        raise HTTPException(status_code=409, detail="alias already exists or equals the tag name")
    session.commit()
    return {"tag_id": tag.id, "alias": alias.strip()}


@router.post("/api/characters/recluster")
def recluster(session: Db, full: Annotated[bool, Query()] = False):
    """Queue clustering + assignment.

    ``full`` dissolves every *unnamed* cluster and re-clusters its undecided crops. Named
    clusters and every confirmed / rejected / ignored detection are left untouched: human
    decisions are ground truth (spec section 6).
    """
    if full:
        new_ids = select(Cluster.id).where(Cluster.state == ClusterState.new)
        session.execute(
            update(Detection)
            .where(Detection.cluster_id.in_(new_ids))
            .where(Detection.status.notin_(FROZEN_STATES))
            .values(cluster_id=None, clustered_at=None)
        )
        session.execute(
            update(Detection)
            .where(Detection.cluster_id.is_(None))
            .where(Detection.status == DetectionStatus.unassigned)
            .values(clustered_at=None)
        )
        orphaned = select(Detection.cluster_id).where(Detection.cluster_id.isnot(None))
        session.execute(
            Cluster.__table__.delete().where(
                Cluster.state == ClusterState.new, Cluster.id.notin_(orphaned)
            )
        )
    cluster_job = enqueue(
        session, JobType.cluster, {"full": full}, priority=30, dedupe_key="cluster"
    )
    session.commit()
    return {"cluster_job": cluster_job.id if cluster_job else None}


@router.post("/api/characters/prune-missing")
def prune_missing_character_tags(
    session: Db, payload: PruneCharacterTagsInput | None = None
) -> dict[str, Any]:
    """Check detected images and remove non-manual character tags not present on the image.

    Manually verified tags (``source == manual``) and images that have not been run through
    person detection yet are never touched. By default, a character tag is removed when the
    image has no matching confirmed/suggested detection for that character and either:
    - no live people were detected in the image,
    - every live person in the image is already confirmed as another character, or
    - the tag is a stale derived face-match (``knn`` / ``cluster``) with no backing detection.

    With ``include_unassigned=True``, any non-manual character tag lacking a matching
    detection on a detected image is removed even when unassigned people are present.
    """
    opts = payload or PruneCharacterTagsInput()
    if opts.tag_id is not None:
        get_character_or_404(session, opts.tag_id)

    live_statuses = (
        DetectionStatus.unassigned,
        DetectionStatus.suggested,
        DetectionStatus.confirmed,
    )
    open_statuses = (DetectionStatus.unassigned, DetectionStatus.suggested)
    det_summary = (
        select(
            Detection.image_id.label("image_id"),
            func.sum(case((Detection.status.in_(live_statuses), 1), else_=0)).label("live_count"),
            func.sum(case((Detection.status.in_(open_statuses), 1), else_=0)).label("open_count"),
        )
        .group_by(Detection.image_id)
        .subquery()
    )

    has_matching_det = (
        select(Detection.id)
        .where(
            Detection.image_id == ImageTag.image_id,
            Detection.character_tag_id == ImageTag.tag_id,
            Detection.status.in_([DetectionStatus.confirmed, DetectionStatus.suggested]),
        )
        .exists()
    )

    live_count = func.coalesce(det_summary.c.live_count, 0)
    open_count = func.coalesce(det_summary.c.open_count, 0)

    checked_stmt = (
        select(func.count(func.distinct(ImageTag.image_id)))
        .join(Image, Image.id == ImageTag.image_id)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(
            Image.trashed_at.is_(None),
            Image.detected_at.is_not(None),
            ImageTag.status == TagStatus.confirmed,
            Tag.category == TagCategory.character,
        )
    )
    if opts.tag_id is not None:
        checked_stmt = checked_stmt.where(ImageTag.tag_id == opts.tag_id)
    images_checked = int(session.execute(checked_stmt).scalar_one() or 0)

    cand_stmt = (
        select(
            ImageTag.id.label("link_id"),
            ImageTag.image_id.label("image_id"),
            ImageTag.tag_id.label("tag_id"),
            Tag.name.label("character"),
            ImageTag.source.label("source"),
            live_count.label("live_count"),
            open_count.label("open_count"),
        )
        .join(Image, Image.id == ImageTag.image_id)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .outerjoin(det_summary, det_summary.c.image_id == ImageTag.image_id)
        .where(
            Image.trashed_at.is_(None),
            Image.detected_at.is_not(None),
            ImageTag.status == TagStatus.confirmed,
            ImageTag.source != TagSource.manual,
            Tag.category == TagCategory.character,
            ~has_matching_det,
        )
    )
    if opts.tag_id is not None:
        cand_stmt = cand_stmt.where(ImageTag.tag_id == opts.tag_id)
    if not opts.include_unassigned:
        cand_stmt = cand_stmt.where(
            or_(
                live_count == 0,
                open_count == 0,
                ImageTag.source.in_([TagSource.knn, TagSource.cluster]),
            )
        )

    rows = session.execute(cand_stmt.order_by(ImageTag.image_id.desc(), ImageTag.tag_id)).all()

    reasons = {
        "no_people": 0,
        "other_characters_only": 0,
        "stale_derived": 0,
        "no_matching_detection": 0,
    }
    samples: list[dict[str, Any]] = []
    link_ids: list[int] = []
    affected_images: set[int] = set()
    tag_ids_to_decrement: list[int] = []

    for r in rows:
        src = r.source.value if hasattr(r.source, "value") else str(r.source)
        if int(r.live_count or 0) == 0:
            reason = "no_people"
        elif src in (TagSource.knn.value, TagSource.cluster.value):
            reason = "stale_derived"
        elif int(r.open_count or 0) == 0:
            reason = "other_characters_only"
        else:
            reason = "no_matching_detection"
        reasons[reason] += 1
        link_ids.append(int(r.link_id))
        affected_images.add(int(r.image_id))
        tag_ids_to_decrement.append(int(r.tag_id))
        if len(samples) < 20:
            samples.append(
                {
                    "image_id": int(r.image_id),
                    "tag_id": int(r.tag_id),
                    "character": r.character,
                    "source": src,
                    "reason": reason,
                }
            )

    if not opts.dry_run and link_ids:
        for start in range(0, len(link_ids), 900):
            chunk = link_ids[start : start + 900]
            session.execute(
                update(ImageTag)
                .where(ImageTag.id.in_(chunk))
                .values(status=TagStatus.rejected)
                .execution_options(synchronize_session=False)
            )
        bump_counts(session, tag_ids_to_decrement, -1, status=TagStatus.confirmed)
        session.commit()

    return {
        "dry_run": opts.dry_run,
        "images_checked": images_checked,
        "images_affected": len(affected_images),
        "tags_removed": len(link_ids),
        "reasons": reasons,
        "samples": samples,
    }


__all__ = ["router"]
