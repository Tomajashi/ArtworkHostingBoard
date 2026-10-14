"""Character pipeline endpoints: the review inbox, cluster actions, character browse."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..db import get_session
from ..enums import (
    ClusterState,
    DetectionStatus,
    JobType,
    TagCategory,
    TagSource,
)
from ..ml.assign import (
    apply_weak_labels,
    bulk_accept,
    character_stats,
    propagate_cluster_names,
    review_queue,
)
from ..ml.cluster import pending_count, recompute_centroid
from ..models import Cluster, Detection, Image, ImageTag, Tag, TagAlias, TagCount
from ..pipeline.queue import enqueue
from ..pipeline.tags import add_alias, get_tag, sync_character_tags
from .routes_library import detection_out, image_out
from .schemas import (
    AssignInput,
    BulkAcceptInput,
    NameClusterInput,
    ReviewDecision,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["characters"])
Db = Annotated[Session, Depends(get_session)]


def get_cluster_or_404(session: Session, cluster_id: int) -> Cluster:
    cluster = session.get(Cluster, cluster_id)
    if cluster is None:
        raise HTTPException(status_code=404, detail=f"cluster {cluster_id} not found")
    return cluster


def get_detection_or_404(session: Session, detection_id: int) -> Detection:
    detection = session.get(Detection, detection_id)
    if detection is None:
        raise HTTPException(status_code=404, detail=f"detection {detection_id} not found")
    return detection


def cluster_out(session: Session, cluster: Cluster, samples: int = 8) -> dict[str, Any]:
    image_ids = [
        row
        for row in session.execute(
            select(Detection.image_id)
            .where(Detection.cluster_id == cluster.id)
            .group_by(Detection.image_id)
            .order_by(func.count(Detection.id).desc())
            .limit(samples)
        ).scalars()
    ]
    return {
        "id": cluster.id,
        "size": cluster.size,
        "state": cluster.state.value,
        "cohesion": cluster.cohesion,
        "suggested_name": cluster.suggested_name,
        "suggested_score": cluster.suggested_score,
        "review_needed": cluster.review_needed,
        "named_tag_id": cluster.named_tag_id,
        "named_tag": cluster.named_tag.name if cluster.named_tag else None,
        "sample_image_ids": image_ids,
    }


def image_tag_ids(session: Session, cluster_id: int) -> list[int]:
    return list(
        session.execute(
            select(Detection.image_id).where(Detection.cluster_id == cluster_id).distinct()
        ).scalars()
    )


def resync_images(session: Session, image_ids: list[int]) -> None:
    """Character tags on images must follow whatever we just did to their detections."""
    for image_id in image_ids:
        sync_character_tags(session, image_id)
    session.commit()


# --------------------------------------------------------------------------- inbox


@router.get("/api/inbox")
def inbox(
    session: Db,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[str, Query(description="suggested|unassigned|review")] = "suggested",
):
    """The review queue: ambiguous detections first, with the hints we have about them."""
    if status == "review":
        rows = (
            session.execute(
                select(Detection)
                .where(Detection.status == DetectionStatus.suggested)
                .order_by(Detection.confidence.asc(), Detection.id.desc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
    elif status == "unassigned":
        rows = (
            session.execute(
                select(Detection)
                .where(Detection.status == DetectionStatus.unassigned)
                .where(Detection.cluster_id.isnot(None))
                .order_by(Detection.id.desc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
    else:
        rows = review_queue(session, limit=limit, offset=offset)

    items = []
    for detection in rows:
        image = detection.image
        if image is None:
            continue
        hints = [
            {"id": tag.id, "name": tag.name, "confidence": it.confidence}
            for tag, it in session.execute(
                select(Tag, ImageTag)
                .join(ImageTag, ImageTag.tag_id == Tag.id)
                .where(
                    ImageTag.image_id == detection.image_id, Tag.category == TagCategory.character
                )
                .order_by(ImageTag.confidence.desc())
                .limit(5)
            ).all()
        ]
        items.append(
            {
                "detection": detection_out(detection),
                "image": image_out(image),
                "cluster": cluster_out(session, detection.cluster, samples=4)
                if detection.cluster
                else None,
                "candidates": hints,
            }
        )
    total = session.execute(
        select(func.count())
        .select_from(Detection)
        .where(Detection.status == DetectionStatus.suggested)
    ).scalar_one()
    return {"total": int(total), "offset": offset, "items": items}


@router.get("/api/inbox/stats")
def inbox_stats(session: Db):
    stats = character_stats(session)
    stats["unclustered"] = pending_count(session)
    return stats


@router.post("/api/inbox/accept")
def accept_suggestions(session: Db, payload: BulkAcceptInput):
    """Bulk-accept confident suggestions. Off by default in the UI (spec section 12)."""
    image_ids = list(
        session.execute(
            select(Detection.image_id)
            .where(
                Detection.status == DetectionStatus.suggested,
                Detection.confidence >= payload.min_confidence,
            )
            .distinct()
        ).scalars()
    )
    accepted = bulk_accept(session, min_confidence=payload.min_confidence)
    resync_images(session, image_ids)
    return {"accepted": accepted, "images": len(image_ids)}


@router.post("/api/inbox/weak-labels")
def weak_labels(session: Db):
    """Re-derive WD14 character hints for detections (used before clustering runs)."""
    return {"updated": apply_weak_labels(session)}


@router.post("/api/detections/{detection_id}/decision")
def detection_decision(session: Db, detection_id: int, payload: ReviewDecision):
    detection = get_detection_or_404(session, detection_id)
    action = payload.action
    if action == "accept":
        detection.status = DetectionStatus.confirmed
        if payload.tag is not None:
            tag = session.get(Tag, payload.tag)
            if tag is None:
                raise HTTPException(status_code=404, detail="tag not found")
            detection.character_tag_id = tag.id
            detection.source = TagSource.manual
        detection.confidence = max(detection.confidence, 1.0)
    elif action == "reject":
        detection.status = DetectionStatus.rejected
        detection.character_tag_id = None
    elif action == "ignore":
        detection.status = DetectionStatus.ignored
        detection.character_tag_id = None
    elif action == "undo":
        # send it back through clustering
        detection.status = DetectionStatus.unassigned
        detection.cluster_id = None
        detection.character_tag_id = None
        detection.confidence = 0.0
    else:  # pragma: no cover - pydantic Literal guards this
        raise HTTPException(status_code=400, detail=f"unknown action {action!r}")
    session.commit()
    if detection.cluster_id is not None:
        recompute_centroid(session, detection.cluster_id)
    sync_character_tags(session, detection.image_id)
    session.commit()
    return {"detection": detection_out(detection)}


# --------------------------------------------------------------------------- clusters


@router.get("/api/clusters")
def list_clusters(
    session: Db,
    state: Annotated[str, Query(description="new|named|ignored|review")] = "new",
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    stmt = select(Cluster)
    if state == "review":
        stmt = stmt.where(Cluster.review_needed > 0)
    elif state == "all":
        pass
    else:
        try:
            stmt = stmt.where(Cluster.state == ClusterState(state))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown state {state!r}") from exc
    total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    if state == "new":
        stmt = stmt.order_by(Cluster.size.desc(), Cluster.suggested_score.desc(), Cluster.id.desc())
    else:
        stmt = stmt.order_by(Cluster.size.desc(), Cluster.id.desc())
    rows = session.execute(stmt.limit(limit).offset(offset)).scalars().all()
    return {"total": int(total), "offset": offset, "items": [cluster_out(session, c) for c in rows]}


@router.get("/api/clusters/{cluster_id}")
def cluster_detail(session: Db, cluster_id: int):
    cluster = get_cluster_or_404(session, cluster_id)
    out = cluster_out(session, cluster, samples=24)
    out["detections"] = [
        detection_out(d)
        for d in session.execute(
            select(Detection)
            .where(Detection.cluster_id == cluster_id)
            .order_by(Detection.confidence.desc(), Detection.id)
        ).scalars()
    ]
    return out


@router.post("/api/clusters/{cluster_id}/name")
def name_cluster(session: Db, cluster_id: int, payload: NameClusterInput):
    """Naming is a human action: it creates the character tag and propagates it (spec section 6)."""
    cluster = get_cluster_or_404(session, cluster_id)
    tag = get_tag(session, payload.name.strip(), TagCategory.character)
    if payload.series:
        series = get_tag(session, payload.series.strip(), TagCategory.series)
        tag.series_tag_id = series.id
    if payload.create_alias and cluster.suggested_name and cluster.suggested_name != tag.name:
        add_alias(session, tag, cluster.suggested_name)
    cluster.named_tag_id = tag.id
    cluster.state = ClusterState.named
    session.commit()

    propagated = propagate_cluster_names(session)
    image_ids = image_tag_ids(session, cluster_id)
    resync_images(session, image_ids)
    job = enqueue(
        session, JobType.assign, {"reason": f"named cluster {cluster_id}"}, dedupe_key="assign"
    )
    session.commit()
    return {
        "cluster": cluster_out(session, cluster),
        "tag": {"id": tag.id, "name": tag.name},
        "propagated": propagated,
        "assign_job": job.id if job else None,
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
    cluster.named_tag_id = tag.id
    cluster.state = ClusterState.named
    session.commit()
    propagated = propagate_cluster_names(session)
    resync_images(session, image_tag_ids(session, cluster_id))
    return {"cluster": cluster_out(session, cluster), "propagated": propagated}


@router.post("/api/clusters/{cluster_id}/ignore")
def ignore_cluster(session: Db, cluster_id: int):
    cluster = get_cluster_or_404(session, cluster_id)
    cluster.state = ClusterState.ignored
    session.commit()
    return {"cluster": cluster_out(session, cluster)}


@router.post("/api/clusters/{cluster_id}/unignore")
def unignore_cluster(session: Db, cluster_id: int):
    cluster = get_cluster_or_404(session, cluster_id)
    cluster.state = ClusterState.named if cluster.named_tag_id else ClusterState.new
    session.commit()
    job = enqueue(
        session, JobType.assign, {"reason": f"unignored cluster {cluster_id}"}, dedupe_key="assign"
    )
    session.commit()
    return {"cluster": cluster_out(session, cluster), "assign_job": job.id if job else None}


@router.post("/api/clusters/{cluster_id}/merge")
def merge_clusters(
    session: Db, cluster_id: int, into: Annotated[int, Query(description="target cluster id")]
):
    """Merge this cluster into another one."""
    source = get_cluster_or_404(session, cluster_id)
    target = get_cluster_or_404(session, into)
    if source.id == target.id:
        raise HTTPException(status_code=400, detail="cannot merge a cluster into itself")
    affected = set(image_tag_ids(session, source.id)) | set(image_tag_ids(session, target.id))
    session.execute(
        update(Detection).where(Detection.cluster_id == source.id).values(cluster_id=target.id)
    )
    session.delete(source)
    session.commit()
    recompute_centroid(session, target.id)
    if target.named_tag_id:
        propagate_cluster_names(session)
    resync_images(session, sorted(affected))
    return {"target": cluster_out(session, target)}


@router.post("/api/clusters/{cluster_id}/split")
def split_cluster(
    session: Db,
    cluster_id: int,
    detection_ids: Annotated[list[int], Query(description="detections to move out")],
    name: Annotated[str | None, Query(description="optional name for the new cluster")] = None,
):
    """Pull detections out of a cluster; they either form a named cluster or re-cluster later."""
    cluster = get_cluster_or_404(session, cluster_id)
    ids = [int(d) for d in detection_ids]
    if not ids:
        raise HTTPException(status_code=400, detail="detection_ids required")
    affected = set(image_tag_ids(session, cluster_id))
    if name:
        new_cluster = Cluster(state=ClusterState.new, size=0)
        session.add(new_cluster)
        session.commit()
        tag = get_tag(session, name.strip(), TagCategory.character)
        new_cluster.named_tag_id = tag.id
        new_cluster.state = ClusterState.named
        session.execute(
            update(Detection)
            .where(Detection.id.in_(ids), Detection.cluster_id == cluster_id)
            .values(
                cluster_id=new_cluster.id, status=DetectionStatus.confirmed, character_tag_id=tag.id
            )
        )
        session.commit()
        recompute_centroid(session, new_cluster.id)
        moved_to = new_cluster.id
    else:
        session.execute(
            update(Detection)
            .where(Detection.id.in_(ids), Detection.cluster_id == cluster_id)
            .values(
                cluster_id=None,
                status=DetectionStatus.unassigned,
                character_tag_id=None,
                confidence=0.0,
            )
        )
        session.commit()
        moved_to = None

    recompute_centroid(session, cluster_id)
    if cluster.named_tag_id:
        propagate_cluster_names(session)
    resync_images(session, sorted(affected))
    job = enqueue(
        session, JobType.cluster, {"reason": f"split from {cluster_id}"}, dedupe_key="cluster"
    )
    session.commit()
    return {
        "moved": len(ids),
        "new_cluster": moved_to,
        "cluster": cluster_out(session, cluster),
        "cluster_job": job.id if job else None,
    }


# --------------------------------------------------------------------------- manual boxes


@router.post("/api/images/{image_id}/detections", status_code=201)
def create_detection(
    session: Db,
    image_id: int,
    x: Annotated[float, Query(ge=0, le=1)],
    y: Annotated[float, Query(ge=0, le=1)],
    w: Annotated[float, Query(gt=0, le=1)],
    h: Annotated[float, Query(gt=0, le=1)],
    tag: Annotated[int | None, Query(description="character tag id")] = None,
):
    """Human-drawn box (spec section 6: manual correction of missed detections)."""
    image = session.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail=f"image {image_id} not found")
    if x + w > 1.0001 or y + h > 1.0001:
        raise HTTPException(status_code=400, detail="box extends past the image")
    character_tag_id: int | None = None
    if tag is not None:
        character = session.get(Tag, tag)
        if character is None or character.category != TagCategory.character:
            raise HTTPException(status_code=400, detail="tag must be an existing character tag")
        character_tag_id = character.id
    detection = Detection(
        image_id=image_id,
        x=x,
        y=y,
        w=w,
        h=h,
        detector="manual",
        detector_score=1.0,
        status=DetectionStatus.confirmed if character_tag_id else DetectionStatus.unassigned,
        source=TagSource.manual,
        confidence=1.0 if character_tag_id else 0.0,
        character_tag_id=character_tag_id,
    )
    session.add(detection)
    image.person_count = (image.person_count or 0) + 1
    session.commit()
    sync_character_tags(session, image_id)
    session.commit()
    job = enqueue(session, JobType.embed, {"image_id": image_id}, dedupe_key=f"embed:{image_id}")
    session.commit()
    return {"detection": detection_out(detection), "embed_job": job.id if job else None}


@router.patch("/api/detections/{detection_id}")
def update_detection(
    session: Db,
    detection_id: int,
    x: Annotated[float | None, Query(ge=0, le=1)] = None,
    y: Annotated[float | None, Query(ge=0, le=1)] = None,
    w: Annotated[float | None, Query(gt=0, le=1)] = None,
    h: Annotated[float | None, Query(gt=0, le=1)] = None,
):
    detection = get_detection_or_404(session, detection_id)
    new_x = detection.x if x is None else x
    new_y = detection.y if y is None else y
    new_w = detection.w if w is None else w
    new_h = detection.h if h is None else h
    if new_x + new_w > 1.0001 or new_y + new_h > 1.0001:
        raise HTTPException(status_code=400, detail="box extends past the image")
    detection.x, detection.y, detection.w, detection.h = new_x, new_y, new_w, new_h
    session.commit()
    return {"detection": detection_out(detection)}


@router.delete("/api/detections/{detection_id}", status_code=204)
def delete_detection(session: Db, detection_id: int):
    detection = get_detection_or_404(session, detection_id)
    image_id, cluster_id = detection.image_id, detection.cluster_id
    image = session.get(Image, image_id)
    session.delete(detection)
    session.commit()
    if image is not None:
        remaining = session.execute(
            select(func.count()).select_from(Detection).where(Detection.image_id == image_id)
        ).scalar_one()
        image.person_count = int(remaining)
        session.commit()
    if cluster_id is not None:
        recompute_centroid(session, cluster_id)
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
        select(Tag, TagCount.total)
        .outerjoin(TagCount, TagCount.tag_id == Tag.id)
        .where(Tag.category == TagCategory.character)
    )
    if q:
        stmt = stmt.where(Tag.name.ilike(f"{q}%"))
    total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    if sort == "name":
        stmt = stmt.order_by(Tag.name)
    else:
        stmt = stmt.order_by(func.coalesce(TagCount.total, 0).desc(), Tag.name)
    rows = session.execute(stmt.limit(limit).offset(offset)).all()
    items = []
    for tag, count in rows:
        sample = (
            session.execute(
                select(ImageTag.image_id)
                .where(ImageTag.tag_id == tag.id)
                .order_by(ImageTag.image_id.desc())
                .limit(4)
            )
            .scalars()
            .all()
        )
        items.append(
            {
                "id": tag.id,
                "name": tag.name,
                "display_name": tag.display_name,
                "count": int(count or 0),
                "series": tag.series_tag_id,
                "sample_image_ids": list(sample),
            }
        )
    return {"total": int(total), "offset": offset, "items": items}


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
    clusters = [
        cluster_out(session, cluster, samples=4)
        for cluster in session.execute(
            select(Cluster).where(Cluster.named_tag_id == tag_id).order_by(Cluster.size.desc())
        ).scalars()
    ]
    count = session.execute(
        select(func.count())
        .select_from(ImageTag)
        .where(ImageTag.tag_id == tag_id, ImageTag.status != "rejected")
    ).scalar_one()
    return {
        "id": tag.id,
        "name": tag.name,
        "display_name": tag.display_name,
        "description": tag.description,
        "series": series,
        "aliases": aliases,
        "image_count": int(count),
        "clusters": clusters,
    }


@router.get("/api/characters/{tag_id}/detections")
def character_detections(
    session: Db, tag_id: int, limit: Annotated[int, Query(ge=1, le=500)] = 200
):
    rows = (
        session.execute(
            select(Detection)
            .where(Detection.character_tag_id == tag_id)
            .order_by(Detection.confidence.desc(), Detection.id.desc())
            .limit(limit)
        )
        .scalars()
        .all()
    )
    return [detection_out(d) for d in rows]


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
    """Queue clustering + assignment. ``full`` resets cluster membership for every detection."""
    if full:
        session.execute(update(Detection).values(cluster_id=None))
        session.execute(
            update(Cluster)
            .where(Cluster.state != ClusterState.ignored)
            .values(named_tag_id=None, state=ClusterState.new, centroid=None, size=0, cohesion=0.0)
        )
        session.commit()
    cluster_job = enqueue(
        session, JobType.cluster, {"full": full}, priority=30, dedupe_key="cluster"
    )
    assign_job = enqueue(
        session, JobType.assign, {"after_cluster": True}, priority=40, dedupe_key="assign"
    )
    session.commit()
    return {
        "cluster_job": cluster_job.id if cluster_job else None,
        "assign_job": assign_job.id if assign_job else None,
    }


__all__ = ["router"]
