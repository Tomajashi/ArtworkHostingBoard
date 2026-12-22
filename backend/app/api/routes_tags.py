"""Tag management: browse, rename, merge, aliases, implications, counts."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from ..db import get_session
from ..enums import JobType, TagCategory
from ..models import (
    Cluster,
    Detection,
    ImageTag,
    Tag,
    TagAlias,
    TagCount,
    TagImplication,
)
from ..pipeline.queue import enqueue
from ..pipeline.tags import (
    add_alias,
    canonical_name,
    get_tag,
    refresh_tag_counts,
    sync_character_tags,
)
from .schemas import (
    AliasInput,
    ImplicationInput,
    MergeInput,
    TagInput,
)

router = APIRouter(tags=["tags"])
Db = Annotated[Session, Depends(get_session)]


def get_tag_or_404(session: Session, tag_id: int) -> Tag:
    tag = session.get(Tag, tag_id)
    if tag is None:
        raise HTTPException(status_code=404, detail=f"tag {tag_id} not found")
    return tag


def tag_payload(session: Session, tag: Tag) -> dict:
    counts = session.get(TagCount, tag.id)
    return {
        "id": tag.id,
        "name": tag.name,
        "category": tag.category.value,
        "display_name": tag.display_name,
        "description": tag.description,
        "series_tag_id": tag.series_tag_id,
        "merged_into_id": tag.merged_into_id,
        "total": int(counts.total) if counts else 0,
        "confirmed": int(counts.confirmed) if counts else 0,
        "suggested": int(counts.suggested) if counts else 0,
    }


# --------------------------------------------------------------------------- browse


@router.get("/api/tags")
def list_tags(
    session: Db,
    q: Annotated[str, Query()] = "",
    category: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    sort: Annotated[str, Query(description="count|name")] = "count",
):
    stmt = select(
        Tag,
        func.coalesce(TagCount.total, 0),
        func.coalesce(TagCount.confirmed, 0),
        func.coalesce(TagCount.suggested, 0),
    ).outerjoin(TagCount, TagCount.tag_id == Tag.id)
    stmt = stmt.where(Tag.merged_into_id.is_(None))  # merged tags are redirect tombstones
    if q:
        from .deps import like_escape

        needle = f"%{like_escape(q.replace(' ', '_').lower())}%"
        stmt = stmt.where(func.lower(Tag.name).like(needle, escape="\\"))
    if category:
        try:
            stmt = stmt.where(Tag.category == TagCategory(category))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown category {category!r}") from exc
    total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    if sort == "name":
        stmt = stmt.order_by(Tag.name)
    else:
        stmt = stmt.order_by(func.coalesce(TagCount.total, 0).desc(), Tag.name)
    rows = session.execute(stmt.limit(limit).offset(offset)).all()
    return {
        "total": int(total),
        "offset": offset,
        "items": [
            {
                "id": tag.id,
                "name": tag.name,
                "category": tag.category.value,
                "display_name": tag.display_name,
                "description": tag.description,
                "series_tag_id": tag.series_tag_id,
                "merged_into_id": tag.merged_into_id,
                "total": int(t),
                "confirmed": int(c),
                "suggested": int(s),
            }
            for tag, t, c, s in rows
        ],
    }


@router.get("/api/tags/{tag_id}")
def tag_detail(session: Db, tag_id: int):
    tag = get_tag_or_404(session, tag_id)
    aliases = [
        {"id": a.id, "alias": a.alias}
        for a in session.execute(select(TagAlias).where(TagAlias.tag_id == tag_id)).scalars()
    ]
    implies = [
        {"id": t.id, "name": t.name, "category": t.category.value}
        for t in session.execute(
            select(Tag)
            .join(TagImplication, TagImplication.implied_tag_id == Tag.id)
            .where(TagImplication.tag_id == tag_id)
        ).scalars()
    ]
    series = None
    if tag.series_tag_id:
        parent = session.get(Tag, tag.series_tag_id)
        series = {"id": parent.id, "name": parent.name} if parent else None
    out = tag_payload(session, tag)
    out["aliases"] = aliases
    out["implies"] = implies
    out["series"] = series
    return out


@router.get("/api/tags/{tag_id}/images")
def tag_images(
    session: Db,
    tag_id: int,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    before: Annotated[int | None, Query(description="keyset cursor: last image id")] = None,
):
    get_tag_or_404(session, tag_id)
    stmt = (
        select(ImageTag.image_id, ImageTag.status, ImageTag.confidence, ImageTag.source)
        .where(ImageTag.tag_id == tag_id)
        .order_by(ImageTag.image_id.desc())
        .limit(limit)
    )
    if before is not None:
        stmt = stmt.where(ImageTag.image_id < before)
    rows = session.execute(stmt).all()
    return [
        {
            "image_id": image_id,
            "status": status.value,
            "confidence": confidence,
            "source": source.value,
        }
        for image_id, status, confidence, source in rows
    ]


@router.post("/api/tags", status_code=201)
def create_tag(session: Db, payload: TagInput):
    try:
        category = TagCategory(payload.category)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"unknown category {payload.category!r}"
        ) from exc
    try:
        tag = get_tag(session, payload.name, category)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    return tag_payload(session, tag)


@router.patch("/api/tags/{tag_id}")
def update_tag(
    session: Db,
    tag_id: int,
    name: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    display_name: Annotated[str | None, Query()] = None,
    description: Annotated[str | None, Query()] = None,
    series: Annotated[str | None, Query(description="series tag name; empty string clears")] = None,
):
    tag = get_tag_or_404(session, tag_id)
    if name:
        name = canonical_name(name)
    if name and name != tag.name:
        clash = session.execute(
            select(Tag.id).where(Tag.name == name, Tag.category == tag.category, Tag.id != tag_id)
        ).first()
        if clash:
            raise HTTPException(status_code=409, detail="a tag with that name already exists")
        add_alias(session, tag, tag.name)  # old spelling stays searchable
        tag.name = name
    if display_name is not None:
        tag.display_name = display_name or None
    if description is not None:
        tag.description = description or None
    if series is not None:
        if series == "":
            tag.series_tag_id = None
        else:
            parent = get_tag(session, series, TagCategory.series)
            tag.series_tag_id = parent.id
    session.commit()
    return tag_payload(session, tag)


@router.delete("/api/tags/{tag_id}", status_code=204)
def delete_tag(session: Db, tag_id: int):
    """Hard delete is only allowed for unused tags; use merge for anything with images."""
    tag = get_tag_or_404(session, tag_id)
    used = session.execute(
        select(func.count()).select_from(ImageTag).where(ImageTag.tag_id == tag_id)
    ).scalar_one()
    if used:
        raise HTTPException(
            status_code=409, detail=f"tag is used by {int(used)} images; merge it instead"
        )
    session.delete(tag)
    session.commit()


# --------------------------------------------------------------------------- merge


def retarget_image_tags(session: Session, from_id: int, into_id: int) -> int:
    """Move tag links, skipping pairs that already exist on the target tag."""
    existing = set(
        session.execute(select(ImageTag.image_id).where(ImageTag.tag_id == into_id)).scalars()
    )
    rows = session.execute(
        select(ImageTag.image_id, ImageTag.source, ImageTag.status, ImageTag.confidence).where(
            ImageTag.tag_id == from_id
        )
    ).all()
    moved = 0
    for image_id, source, status, confidence in rows:
        if image_id in existing:
            continue
        session.add(
            ImageTag(
                image_id=image_id,
                tag_id=into_id,
                source=source,
                status=status,
                confidence=confidence,
            )
        )
        moved += 1
    session.execute(delete(ImageTag).where(ImageTag.tag_id == from_id))
    return moved


@router.post("/api/tags/merge")
def merge_tags(session: Db, payload: MergeInput):
    """Merge one tag into another (booru-style): links, aliases, detections and clusters follow."""
    source = get_tag_or_404(session, payload.from_tag)
    target = get_tag_or_404(session, payload.into_tag)
    if source.id == target.id:
        raise HTTPException(status_code=400, detail="cannot merge a tag into itself")
    if source.merged_into_id is not None:
        raise HTTPException(status_code=409, detail="source tag is already merged")
    if target.merged_into_id is not None:
        raise HTTPException(status_code=409, detail="target tag is already merged")
    if source.category != target.category:
        raise HTTPException(
            status_code=400,
            detail=(
                f"category mismatch: {source.category.value} cannot merge into "
                f"{target.category.value}"
            ),
        )

    moved = retarget_image_tags(session, source.id, target.id)
    session.execute(
        update(Detection)
        .where(Detection.character_tag_id == source.id)
        .values(character_tag_id=target.id)
    )
    session.execute(
        update(Cluster).where(Cluster.named_tag_id == source.id).values(named_tag_id=target.id)
    )
    session.execute(update(TagAlias).where(TagAlias.tag_id == source.id).values(tag_id=target.id))
    session.execute(
        update(Tag).where(Tag.series_tag_id == source.id).values(series_tag_id=target.id)
    )
    session.execute(
        update(Tag).where(Tag.merged_into_id == source.id).values(merged_into_id=target.id)
    )
    session.execute(
        delete(TagImplication).where(
            (TagImplication.tag_id == source.id) | (TagImplication.implied_tag_id == source.id)
        )
    )
    if source.series_tag_id and not target.series_tag_id:
        target.series_tag_id = source.series_tag_id
    # Keep the source as a redirect tombstone: searches for the old name and future WD14
    # runs that predict it both land on the target (get_tag / resolve_tag follow merges).
    source.merged_into_id = target.id
    add_alias(session, target, source.name)
    session.commit()

    refresh_tag_counts(session, [target.id, source.id])
    affected = list(
        session.execute(
            select(Detection.image_id).where(Detection.character_tag_id == target.id).distinct()
        ).scalars()
    )
    for image_id in affected:
        sync_character_tags(session, int(image_id))
    job = enqueue(
        session,
        JobType.stats,
        {"reason": f"merge {payload.from_tag} -> {payload.into_tag}"},
        dedupe_key="stats",
    )
    session.commit()
    return {
        "merged": source.id,
        "into": tag_payload(session, target),
        "links_moved": moved,
        "stats_job": job.id if job else None,
    }


# --------------------------------------------------------------------------- aliases


@router.post("/api/tags/{tag_id}/alias", status_code=201)
def create_alias(session: Db, tag_id: int, payload: AliasInput):
    tag = get_tag_or_404(session, tag_id)
    if not add_alias(session, tag, payload.alias):
        session.rollback()
        raise HTTPException(status_code=409, detail="alias already exists or equals the tag name")
    session.commit()
    return {"tag_id": tag.id, "alias": payload.alias.strip()}


@router.get("/api/tags/{tag_id}/aliases")
def list_aliases(session: Db, tag_id: int):
    get_tag_or_404(session, tag_id)
    return [
        {"id": a.id, "alias": a.alias}
        for a in session.execute(select(TagAlias).where(TagAlias.tag_id == tag_id)).scalars()
    ]


@router.delete("/api/aliases/{alias_id}", status_code=204)
def delete_alias(session: Db, alias_id: int):
    alias = session.get(TagAlias, alias_id)
    if alias is None:
        raise HTTPException(status_code=404, detail="alias not found")
    session.delete(alias)
    session.commit()


# --------------------------------------------------------------------------- implications


@router.post("/api/tags/{tag_id}/implication", status_code=201)
def create_implication(session: Db, tag_id: int, payload: ImplicationInput):
    tag = get_tag_or_404(session, tag_id)
    implied = get_tag_or_404(session, payload.implies)
    if tag.id == implied.id:
        raise HTTPException(status_code=400, detail="a tag cannot imply itself")
    exists = session.execute(
        select(TagImplication.id).where(
            TagImplication.tag_id == tag.id, TagImplication.implied_tag_id == implied.id
        )
    ).first()
    if exists is None:
        session.add(TagImplication(tag_id=tag.id, implied_tag_id=implied.id))
        session.commit()
    return {"tag_id": tag.id, "implies": implied.id}


@router.delete("/api/tags/{tag_id}/implications/{implied_id}", status_code=204)
def delete_implication(session: Db, tag_id: int, implied_id: int):
    session.execute(
        delete(TagImplication).where(
            TagImplication.tag_id == tag_id, TagImplication.implied_tag_id == implied_id
        )
    )
    session.commit()


@router.post("/api/tags/refresh-counts")
def recount(session: Db):
    return {"tags": refresh_tag_counts(session)}


@router.post("/api/tags/rethreshold")
def rethreshold(session: Db):
    """Re-apply the current WD14 thresholds to every image from stored raw scores."""
    job = enqueue(
        session,
        JobType.backfill,
        {"rethreshold": True},
        dedupe_key="rethreshold",
        priority=55,
    )
    session.commit()
    return {"job": job.id if job else None}


__all__ = ["router"]
