"""Image series: read one in order, reorder, take pictures out, rename, make one by hand."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from ..db import get_session
from ..enums import JobType, SeriesMemberStatus, TagCategory, TagSource, TagStatus
from ..models import Image, ImageTag, Series, SeriesImage, Tag
from ..pipeline import queue
from ..pipeline import series as series_layer
from ..pipeline.tags import get_tag, reject_tag_bulk, set_manual_tag_bulk, sync_character_tags
from .routes_library import image_out
from .schemas import (
    JobOut,
    SeriesBulkCharactersInput,
    SeriesBulkInput,
    SeriesCharacterRef,
    SeriesCharactersInput,
    SeriesCreateInput,
    SeriesImagesInput,
    SeriesListOut,
    SeriesOut,
    SeriesPatch,
    SeriesRemoveCharactersInput,
    SeriesSummary,
)

router = APIRouter(tags=["series"])
Db = Annotated[Session, Depends(get_session)]

REMOVED_SHOWN = 200


def get_series_or_404(session: Session, series_id: int) -> Series:
    series = session.get(Series, series_id)
    if series is None:
        raise HTTPException(status_code=404, detail=f"series {series_id} not found")
    return series


def series_out(session: Session, series: Series) -> SeriesOut:
    members = [image for _row, image in series_layer.visible_members(session, series.id)]
    removed = (
        session.execute(
            select(Image)
            .join(SeriesImage, SeriesImage.image_id == Image.id)
            .where(
                SeriesImage.series_id == series.id,
                SeriesImage.status == SeriesMemberStatus.removed,
                Image.trashed_at.is_(None),
            )
            .options(selectinload(Image.paths))
            .order_by(SeriesImage.id)
            .limit(REMOVED_SHOWN)
        )
        .scalars()
        .all()
    )
    member_ids = [image.id for image in members]
    characters: list[SeriesCharacterRef] = []
    if member_ids:
        char_rows = session.execute(
            select(
                Tag.id,
                Tag.name,
                Tag.display_name,
                func.count(func.distinct(ImageTag.image_id)).label("cnt"),
            )
            .join(ImageTag, ImageTag.tag_id == Tag.id)
            .where(
                ImageTag.image_id.in_(member_ids),
                ImageTag.status == TagStatus.confirmed,
                Tag.category == TagCategory.character,
                Tag.merged_into_id.is_(None),
            )
            .group_by(Tag.id, Tag.name, Tag.display_name)
            .order_by(func.count(func.distinct(ImageTag.image_id)).desc(), Tag.name)
        ).all()
        characters = [
            SeriesCharacterRef(
                id=int(tag_id),
                name=name,
                display_name=display_name,
                count=int(cnt),
            )
            for tag_id, name, display_name, cnt in char_rows
        ]
    return SeriesOut(
        id=series.id,
        title=series.title,
        kind=series.kind.value,
        custom_order=series.custom_order,
        size=len(members),
        images=[image_out(image) for image in members],
        removed=[image_out(image) for image in removed],
        characters=characters,
        created_at=series.created_at,
        updated_at=series.updated_at,
    )


def _commit_and_show(session: Session, series_id: int) -> SeriesOut:
    session.commit()
    series = session.get(Series, series_id)
    if series is None:  # pragma: no cover - deleted by a concurrent request
        raise HTTPException(status_code=404, detail=f"series {series_id} not found")
    session.refresh(series)
    return series_out(session, series)


def _assign_characters_to_images(
    session: Session, image_ids: list[int], names: list[str]
) -> tuple[int, list[Tag]]:
    """Resolve character tags and manually assign them to every image in ``image_ids``."""
    tags: list[Tag] = []
    seen_ids: set[int] = set()
    for raw in names:
        cleaned = raw.strip()
        if not cleaned:
            continue
        try:
            tag = get_tag(session, cleaned, TagCategory.character)
        except ValueError:
            continue
        if tag.id not in seen_ids:
            seen_ids.add(tag.id)
            tags.append(tag)
    if not tags:
        raise HTTPException(status_code=400, detail="at least one character name is required")
    applied = 0
    if image_ids:
        for tag in tags:
            applied += set_manual_tag_bulk(session, image_ids, tag)
            for start in range(0, len(image_ids), 900):
                chunk = image_ids[start : start + 900]
                session.execute(
                    update(ImageTag)
                    .where(
                        ImageTag.tag_id == tag.id,
                        ImageTag.image_id.in_(chunk),
                        ImageTag.status == TagStatus.confirmed,
                        ImageTag.source != TagSource.manual,
                    )
                    .values(source=TagSource.manual, confidence=1.0)
                    .execution_options(synchronize_session=False)
                )
    return applied, tags


@router.get("/api/series", response_model=SeriesListOut)
def browse_series(
    session: Db,
    q: Annotated[str, Query(description="part of the title")] = "",
    sort: Annotated[str, Query(description="pages | newest | title")] = "pages",
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Every series, biggest first by default, each with its first page as the cover."""
    total, rows = series_layer.list_series(session, q=q, sort=sort, limit=limit, offset=offset)
    return SeriesListOut(
        total=total,
        offset=offset,
        items=[
            SeriesSummary(
                id=series.id,
                title=series.title,
                kind=series.kind.value,
                size=size,
                cover=image_out(cover) if cover is not None else None,
                updated_at=series.updated_at,
            )
            for series, size, cover in rows
        ],
    )


@router.get("/api/series/ids")
def all_series_ids(
    session: Db, q: Annotated[str, Query(description="part of the title")] = ""
) -> dict[str, list[int]]:
    """Ids of every series the list shows for ``q`` (select all, beyond the loaded pages)."""
    return {"ids": series_layer.series_ids(session, q=q)}


@router.post("/api/series/bulk/images")
def bulk_series_images(session: Db, payload: SeriesBulkInput) -> dict[str, list[int]]:
    """The pictures of the selected series, e.g. to delete them all."""
    return {"image_ids": series_layer.member_ids(session, payload.series_ids)}


@router.post("/api/series/bulk/dissolve")
def bulk_dissolve(session: Db, payload: SeriesBulkInput) -> dict[str, int]:
    """Remove the selected series; their pictures stay. Detected ones are not proposed again."""
    rows = session.execute(select(Series).where(Series.id.in_(payload.series_ids))).scalars().all()
    for series in rows:
        series_layer.dissolve(session, series)
    session.commit()
    return {"removed": len(rows)}


@router.post("/api/series/bulk/characters")
def bulk_assign_series_characters(
    session: Db, payload: SeriesBulkCharactersInput
) -> dict[str, Any]:
    """Manually assign one or more characters to every picture in the selected series."""
    image_ids = series_layer.member_ids(session, payload.series_ids)
    applied, tags = _assign_characters_to_images(session, image_ids, payload.characters)
    session.commit()
    return {
        "applied": applied,
        "images": len(image_ids),
        "series": len(set(payload.series_ids)),
        "characters": [{"id": t.id, "name": t.name} for t in tags],
    }


@router.get("/api/series/{series_id}", response_model=SeriesOut)
def read_series(session: Db, series_id: int):
    return series_out(session, get_series_or_404(session, series_id))


@router.post("/api/series", response_model=SeriesOut, status_code=201)
def make_series(session: Db, payload: SeriesCreateInput):
    """A series from a grid selection, ordered like the detector would (page, mtime, name)."""
    try:
        series = series_layer.create_series(session, payload.image_ids, payload.title)
    except series_layer.SeriesError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _commit_and_show(session, series.id)


@router.patch("/api/series/{series_id}", response_model=SeriesOut)
def rename_series(session: Db, series_id: int, payload: SeriesPatch):
    series = get_series_or_404(session, series_id)
    series.title = payload.title.strip()[: series_layer.MAX_TITLE] or series.title
    return _commit_and_show(session, series_id)


@router.put("/api/series/{series_id}/order", response_model=SeriesOut)
def reorder_series(session: Db, series_id: int, payload: SeriesImagesInput):
    series = get_series_or_404(session, series_id)
    try:
        series_layer.reorder(session, series, payload.image_ids)
    except series_layer.SeriesError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _commit_and_show(session, series_id)


@router.post("/api/series/{series_id}/images", response_model=SeriesOut)
def add_to_series(session: Db, series_id: int, payload: SeriesImagesInput):
    """Append pictures; also puts back pictures that were taken out."""
    series = get_series_or_404(session, series_id)
    series_layer.add_images(session, series, payload.image_ids)
    return _commit_and_show(session, series_id)


@router.post("/api/series/{series_id}/images/remove", response_model=SeriesOut)
def remove_from_series(session: Db, series_id: int, payload: SeriesImagesInput):
    """Take pictures out. Remembered: detection never adds them back."""
    series = get_series_or_404(session, series_id)
    series_layer.remove_images(session, series, payload.image_ids)
    return _commit_and_show(session, series_id)


@router.post("/api/series/{series_id}/characters")
def assign_series_characters(
    session: Db, series_id: int, payload: SeriesCharactersInput
) -> dict[str, Any]:
    """Manually assign one or more characters to all (or selected) pages of a series."""
    get_series_or_404(session, series_id)
    member_ids = [image.id for _row, image in series_layer.visible_members(session, series_id)]
    if payload.image_ids is not None:
        wanted = set(payload.image_ids)
        target_ids = [iid for iid in member_ids if iid in wanted]
    else:
        target_ids = member_ids
    applied, tags = _assign_characters_to_images(session, target_ids, payload.characters)
    session.commit()
    return {
        "applied": applied,
        "images": len(target_ids),
        "characters": [{"id": t.id, "name": t.name} for t in tags],
    }


@router.post("/api/series/{series_id}/characters/remove")
def remove_series_characters(
    session: Db, series_id: int, payload: SeriesRemoveCharactersInput
) -> dict[str, Any]:
    """Remove one or more characters from all (or selected) pages of a series."""
    get_series_or_404(session, series_id)
    member_ids = [image.id for _row, image in series_layer.visible_members(session, series_id)]
    if payload.image_ids is not None:
        wanted = set(payload.image_ids)
        target_ids = [iid for iid in member_ids if iid in wanted]
    else:
        target_ids = member_ids
    tags = (
        session.execute(
            select(Tag).where(
                Tag.id.in_(set(payload.tag_ids)),
                Tag.category == TagCategory.character,
            )
        )
        .scalars()
        .all()
    )
    if not tags or not target_ids:
        return {"removed": 0, "images": 0, "characters": []}
    removed = 0
    changed_images: set[int] = set()
    for tag in tags:
        delta, changed = reject_tag_bulk(session, target_ids, tag)
        removed += delta
        changed_images.update(changed)
    for image_id in sorted(changed_images):
        sync_character_tags(session, image_id)
    session.commit()
    return {
        "removed": removed,
        "images": len(changed_images),
        "characters": [{"id": t.id, "name": t.name} for t in tags],
    }


@router.delete("/api/series/{series_id}", status_code=204)
def dissolve_series(session: Db, series_id: int):
    series_layer.dissolve(session, get_series_or_404(session, series_id))
    session.commit()


@router.post("/api/series/detect")
def detect_now(
    session: Db, everything: Annotated[bool, Query(alias="all")] = False
) -> dict[str, Any]:
    """Queue series detection: folders with new files, or ``all`` folders."""
    job = queue.enqueue(
        session, JobType.series, {"all": everything}, priority=40, dedupe_key="series"
    )
    session.commit()
    if job is None:
        return {"queued": False, "reason": "an identical job is already waiting"}
    return {"queued": True, "job": JobOut.model_validate(job)}


__all__ = ["router"]
