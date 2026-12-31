"""Library endpoints: search, image detail, tag editing, media serving, collections."""

from __future__ import annotations

import logging
import os
import time
from contextlib import suppress
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session, joinedload, selectinload

from ..db import SessionLocal, get_session
from ..enums import JobType, PathFlag, TagCategory, TagStatus
from ..models import (
    Collection,
    CollectionImage,
    Detection,
    Image,
    ImageTag,
    SavedSearch,
    Tag,
)
from ..pipeline import thumbs
from ..pipeline.hashing import ImageReadError
from ..pipeline.location import client_path, library_online, offline_message
from ..pipeline.queue import enqueue
from ..pipeline.series import membership
from ..pipeline.tags import (
    get_tag,
    reject_tag,
    reject_tag_bulk,
    set_manual_tag,
    set_manual_tag_bulk,
)
from ..pipeline.video import MEDIA_TYPES as VIDEO_MEDIA_TYPES
from ..search.query import (
    CursorError,
    QueryError,
    autocomplete,
    count_matches,
    encode_cursor,
    parse_query,
    search_statement,
)
from ..settings import settings
from ..tasks.handlers import StageError, resolve_source
from .deps import SAFE_MODE_COOKIE
from .schemas import (
    CollectionInput,
    ImageDetail,
    ImageOut,
    SavedSearchInput,
    SearchResponse,
    SeriesRef,
    TagBulkInput,
    TagInput,
    TagRef,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["library"])
Db = Annotated[Session, Depends(get_session)]

MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".avif": "image/avif",
    ".heic": "image/heic",
    ".heif": "image/heif",
    **VIDEO_MEDIA_TYPES,
}
CACHE_IMMUTABLE = {"Cache-Control": "private, max-age=86400"}


# --------------------------------------------------------------------------- serialisation


def image_out(image: Image) -> ImageOut:
    ok = [p for p in image.paths if p.flag == PathFlag.ok]
    missing = not ok
    path = ok[0].path if ok else (image.paths[0].path if image.paths else None)
    return ImageOut(
        id=image.id,
        sha256=image.sha256,
        path=path,
        width=image.width,
        height=image.height,
        format=image.format,
        has_alpha=image.has_alpha,
        size_bytes=image.size_bytes,
        rating=image.rating,
        rating_general=image.rating_general,
        rating_sensitive=image.rating_sensitive,
        rating_questionable=image.rating_questionable,
        rating_explicit=image.rating_explicit,
        favorite=image.favorite,
        dup_group=image.dup_group,
        person_count=image.person_count,
        missing=missing and image.trashed_at is None,
        trashed=image.trashed_at is not None,
        added_at=image.added_at,
        tag_model=image.tag_model,
        detect_model=image.detect_model,
        media_kind=image.media_kind or "image",
        duration_ms=image.duration_ms,
    )


def tags_by_image(
    session: Session, image_ids: list[int], *, status: TagStatus = TagStatus.confirmed
) -> dict[int, dict[str, list[TagRef]]]:
    """One query for the whole page: tags of one status grouped by category.

    Series are also *derived* from the confirmed characters (character -> series
    implication), so an image of ``rem_(re:zero)`` shows ``re:zero`` even if nothing
    tagged the series directly.
    """
    if not image_ids:
        return {}
    rows = session.execute(
        select(
            ImageTag.image_id, Tag.id, Tag.name, Tag.category, ImageTag.source, Tag.series_tag_id
        )
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(ImageTag.image_id.in_(image_ids), ImageTag.status == status)
        .order_by(ImageTag.image_id, Tag.category, Tag.name)
    ).all()
    out: dict[int, dict[str, list[TagRef]]] = {i: {} for i in image_ids}
    series_wanted: dict[int, set[int]] = {}
    for image_id, tag_id, name, category, source, series_id in rows:
        bucket = out[image_id].setdefault(category.value, [])
        bucket.append(TagRef(id=tag_id, name=name, category=category.value, source=source.value))
        if status == TagStatus.confirmed and category == TagCategory.character and series_id:
            series_wanted.setdefault(image_id, set()).add(int(series_id))
    if series_wanted:
        all_ids = set().union(*series_wanted.values())
        names = dict(session.execute(select(Tag.id, Tag.name).where(Tag.id.in_(all_ids))).all())
        for image_id, ids in series_wanted.items():
            bucket = out[image_id].setdefault("series", [])
            have = {t.id for t in bucket}
            for sid in sorted(ids):
                if sid not in have and sid in names:
                    bucket.append(
                        TagRef(id=sid, name=names[sid], category="series", source="implied")
                    )
    return out


def get_image_or_404(session: Session, image_id: int) -> Image:
    image = session.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail=f"image {image_id} not found")
    return image


def rating_ceiling(request: Request, explicit: str | None) -> str | None:
    """Safe mode is a per-request filter so the grid can blur without hiding rows server-side."""
    if explicit is not None:
        return None if explicit in {"all", "*", ""} else explicit
    cookie = request.cookies.get(SAFE_MODE_COOKIE)
    safe = (cookie == "1") if cookie is not None else settings.safe_mode_default
    return settings.safe_rating_ceiling if safe else None


# --------------------------------------------------------------------------- search


def with_series(session: Session, items: list[ImageOut]) -> list[ImageOut]:
    """Mark the pictures of a grid page that belong to a series (for the card badge)."""
    from ..pipeline.series import pages_of

    pages = pages_of(session, [item.id for item in items])
    for item in items:
        found = pages.get(item.id)
        if found is not None:
            item.series = SeriesRef(**found)
    return items


@router.get("/api/search", response_model=SearchResponse)
def search(
    request: Request,
    session: Db,
    q: Annotated[str, Query(description="booru-style query")] = "",
    cursor: Annotated[str | None, Query()] = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
    rating: Annotated[str | None, Query(description="rating ceiling, or 'all'")] = None,
    with_total: Annotated[bool | None, Query(description="default: first page only")] = None,
):
    page_size = min(limit or settings.page_size_default, settings.page_size_max)
    ceiling = rating_ceiling(request, rating)
    try:
        parsed = parse_query(q)
        stmt = search_statement(session, parsed, cursor, rating_max=ceiling).options(
            selectinload(Image.paths)
        )
        rows = session.execute(stmt.limit(page_size + 1)).all()
        # Counting is the expensive half of a search; later pages reuse the first total.
        # Cap automatic first-page counts at 10k so 500k-image libraries stay fast; callers
        # passing ``with_total=true`` explicitly still receive an exact count.
        want_total = with_total if with_total is not None else cursor is None
        count_exact = want_total
        if want_total:
            cap = None if with_total is True else 10_000
            raw_total = count_matches(session, parsed, rating_max=ceiling, cap=cap)
            if cap is not None and raw_total > cap:
                total = cap
                count_exact = False
            else:
                total = raw_total
        else:
            total = -1
    except CursorError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except QueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    has_more = len(rows) > page_size
    page = rows[:page_size]
    next_cursor = None
    if has_more and page:
        last_image, last_key = page[-1][0], page[-1][1]
        next_cursor = encode_cursor(last_image, last_key, parsed)

    return SearchResponse(
        query=q,
        parsed_warnings=list(dict.fromkeys(parsed.warnings)),
        total=total,
        count_exact=count_exact,
        items=with_series(session, [image_out(row[0]) for row in page]),
        next_cursor=next_cursor,
        limit=page_size,
        seed=parsed.seed,
    )


@router.get("/api/search/count")
def search_count(
    request: Request,
    session: Db,
    q: str = "",
    rating: str | None = None,
):
    try:
        parsed = parse_query(q)
        total = count_matches(session, parsed, rating_max=rating_ceiling(request, rating))
    except CursorError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except QueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"total": total}


@router.get("/api/autocomplete")
def suggest(session: Db, q: str = "", limit: Annotated[int, Query(ge=1, le=50)] = 10):
    return autocomplete(session, q, limit=limit)


# --------------------------------------------------------------------------- image detail


def detection_out(detection: Detection) -> dict[str, Any]:
    return {
        "id": detection.id,
        "image_id": detection.image_id,
        "x": detection.x,
        "y": detection.y,
        "w": detection.w,
        "h": detection.h,
        "status": detection.status.value,
        "source": detection.source.value if detection.source else None,
        "confidence": detection.confidence,
        "is_master": bool(detection.is_master),
        "detector": detection.detector,
        "detector_score": detection.detector_score,
        "character_tag_id": detection.character_tag_id,
        "character": detection.character_tag.name if detection.character_tag else None,
        "weak_label": detection.weak_label,
        "cluster_id": detection.cluster_id,
        "has_embedding": detection.embedding is not None,
        "frame_ms": detection.frame_ms,
    }


def similar_image_ids(session: Session, image_id: int, k: int = 12) -> list[int]:
    """kNN over detection embeddings using the HNSW index. Postgres only."""
    if session.get_bind().dialect.name != "postgresql":
        return []
    rows = session.execute(
        text(
            """
            SELECT n.image_id, min(n.dist) AS dist
            FROM detections d
            CROSS JOIN LATERAL (
                SELECT o.image_id, o.embedding <=> d.embedding AS dist
                FROM detections o
                WHERE o.embedding IS NOT NULL AND o.image_id <> d.image_id
                ORDER BY o.embedding <=> d.embedding
                LIMIT :k
            ) n
            WHERE d.image_id = :image_id AND d.embedding IS NOT NULL
            GROUP BY n.image_id
            ORDER BY dist ASC
            LIMIT :k
            """
        ).params(image_id=image_id, k=k)
    ).all()
    return [int(r[0]) for r in rows]


@router.get("/api/images/{image_id}", response_model=ImageDetail)
def image_detail(
    session: Db,
    image_id: int,
    similar: Annotated[bool, Query()] = True,
    exif: Annotated[bool, Query()] = False,
):
    image = session.execute(
        select(Image)
        .options(selectinload(Image.detections).joinedload(Detection.character_tag))
        .where(Image.id == image_id)
    ).scalar_one_or_none()
    if image is None:
        raise HTTPException(status_code=404, detail=f"image {image_id} not found")
    grouped = tags_by_image(session, [image_id]).get(image_id, {})
    suggested = tags_by_image(session, [image_id], status=TagStatus.suggested).get(image_id, {})
    detections = [detection_out(d) for d in image.detections]
    collections = [
        row
        for row in session.execute(
            select(Collection.name)
            .join(CollectionImage, CollectionImage.collection_id == Collection.id)
            .where(CollectionImage.image_id == image_id)
        ).scalars()
    ]
    paths = [
        {
            "path": p.path,
            "client_path": client_path(p.path),
            "flag": p.flag.value,
            "size_bytes": p.size_bytes,
            "mtime": p.mtime,
            "error": p.error,
        }
        for p in image.paths
    ]
    exif_data: dict[str, str] = {}
    if exif and image.media_kind != "video":
        from ..pipeline.hashing import exif_summary, png_text_chunks

        try:
            source = resolve_source(image)
            exif_data = {**exif_summary(source), **png_text_chunks(source)}
        except StageError:
            exif_data = {}
    versions: list[int] = []
    if image.dup_group:
        versions = [
            int(i)
            for i in session.execute(
                select(Image.id)
                .where(Image.dup_group == image.dup_group, Image.id != image_id)
                .order_by(Image.id)
                .limit(50)
            ).scalars()
        ]

    detail = image_out(image).model_dump()
    detail.update(
        tags=grouped,
        suggested_tags=suggested,
        detections=detections,
        collections=collections,
        similar=similar_image_ids(session, image_id) if similar else [],
        exif=exif_data,
        paths=paths,
        versions=versions,
        series=membership(session, image_id),
    )
    return ImageDetail(**detail)


@router.get("/api/images/{image_id}/detections")
def image_detections(session: Db, image_id: int):
    get_image_or_404(session, image_id)
    rows = (
        session.execute(
            select(Detection)
            .options(joinedload(Detection.character_tag))
            .where(Detection.image_id == image_id)
        )
        .scalars()
        .all()
    )
    return [detection_out(d) for d in rows]


@router.get("/api/images/{image_id}/similar")
def image_similar(session: Db, image_id: int, k: Annotated[int, Query(ge=1, le=100)] = 24):
    get_image_or_404(session, image_id)
    ids = similar_image_ids(session, image_id, k)
    if not ids:
        return []
    rows = (
        session.execute(select(Image).where(Image.id.in_(ids)).options(selectinload(Image.paths)))
        .scalars()
        .all()
    )
    order = {i: n for n, i in enumerate(ids)}
    rows.sort(key=lambda img: order.get(img.id, 0))
    return [image_out(img) for img in rows]


# --------------------------------------------------------------------------- editing


def _category(value: str) -> TagCategory:
    try:
        return TagCategory(value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"unknown category {value!r}") from exc


@router.post("/api/images/{image_id}/tags", status_code=201)
def add_tag(session: Db, image_id: int, payload: TagInput):
    get_image_or_404(session, image_id)
    try:
        tag = get_tag(session, payload.name, _category(payload.category))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    set_manual_tag(session, image_id, tag)
    session.commit()
    return {"image_id": image_id, "tag_id": tag.id, "name": tag.name}


@router.delete("/api/images/{image_id}/tags/{tag_id}", status_code=204)
def remove_tag(session: Db, image_id: int, tag_id: int):
    """Remove a tag and remember the decision (spec: rejected tags are never re-applied)."""
    if session.get(Image, image_id) is None:
        return
    reject_tag(session, image_id, tag_id)
    from ..pipeline.tags import sync_character_tags

    sync_character_tags(session, image_id)
    session.commit()


class BulkRemoveInput(BaseModel):
    image_ids: list[int] = Field(default_factory=list, max_length=5000)
    tag_ids: list[int] = Field(default_factory=list, max_length=200)


@router.post("/api/bulk/tags")
def bulk_tags(session: Db, payload: TagBulkInput):
    """Batch tag apply from the grid selection (spec section 7: bulk add)."""
    if not payload.image_ids or not payload.tags:
        raise HTTPException(status_code=400, detail="image_ids and tags are both required")
    existing = list(
        session.execute(select(Image.id).where(Image.id.in_(set(payload.image_ids)))).scalars()
    )
    resolved = []
    for item in payload.tags:
        try:
            resolved.append(get_tag(session, item.name, _category(item.category)))
        except ValueError:
            continue
    applied = 0
    if existing:
        for tag in resolved:
            applied += set_manual_tag_bulk(session, existing, tag)
    session.commit()
    return {"applied": applied, "images": len(existing)}


@router.post("/api/bulk/tags/remove")
def bulk_remove_tags(session: Db, payload: BulkRemoveInput):
    """Batch tag removal from the grid selection (stored as rejections)."""
    from ..pipeline.tags import sync_character_tags

    if not payload.image_ids or not payload.tag_ids:
        raise HTTPException(status_code=400, detail="image_ids and tag_ids are both required")
    existing_images = list(
        session.execute(select(Image.id).where(Image.id.in_(set(payload.image_ids)))).scalars()
    )
    existing_tags = list(
        session.execute(select(Tag).where(Tag.id.in_(set(payload.tag_ids)))).scalars()
    )
    if not existing_images or not existing_tags:
        return {"removed": 0}
    removed = 0
    char_changed_images: set[int] = set()
    for tag in existing_tags:
        delta, changed_ids = reject_tag_bulk(session, existing_images, tag)
        removed += delta
        if delta and tag.category == TagCategory.character:
            char_changed_images.update(changed_ids)
    for image_id in sorted(char_changed_images):
        sync_character_tags(session, image_id)
    session.commit()
    return {"removed": removed}


@router.post("/api/bulk/favorite")
def bulk_favorite(
    session: Db,
    image_ids: Annotated[list[int], Body(embed=True, max_length=5000)],
    favorite: Annotated[bool, Body(embed=True)] = True,
):
    rows = session.execute(select(Image).where(Image.id.in_(image_ids))).scalars().all()
    for image in rows:
        image.favorite = favorite
    session.commit()
    return {"updated": len(rows)}


@router.post("/api/images/{image_id}/favorite")
def set_favorite(session: Db, image_id: int, favorite: Annotated[bool, Query()] = True):
    image = get_image_or_404(session, image_id)
    image.favorite = favorite
    session.commit()
    return {"image_id": image_id, "favorite": favorite}


@router.post("/api/images/{image_id}/reprocess")
def reprocess(
    session: Db, image_id: int, stages: Annotated[list[str], Query()] = ("tag", "detect")
):
    get_image_or_404(session, image_id)
    queued = []
    for stage in stages:
        if stage not in ("tag", "detect", "embed"):
            raise HTTPException(status_code=400, detail=f"unknown stage {stage!r}")
        job = enqueue(
            session,
            JobType(stage),
            {"image_id": image_id, "force": True},
            priority=10,
            dedupe_key=f"{stage}:{image_id}",
        )
        if job is not None:
            queued.append(job.id)
    session.commit()
    return {"image_id": image_id, "jobs": queued}


# --------------------------------------------------------------------------- media


def allowed_sizes() -> set[int]:
    return {settings.thumb_size, settings.preview_size}


def gone_or_offline(exc: Exception) -> HTTPException:
    """410 when the file is really gone; 503 while the NAS is offline (it will be back)."""
    if not library_online():
        return HTTPException(
            status_code=503, detail=offline_message(), headers={"Retry-After": "60"}
        )
    return HTTPException(status_code=410, detail=str(exc))


def _touch_preview(path) -> None:
    """Keep recently viewed previews hot for LRU cache eviction without every-hit writes."""
    with suppress(OSError):
        if (time.time() - path.stat().st_mtime) >= 3600:
            os.utime(path, None)


def thumb_response(session: Session, image_id: int, size: int) -> FileResponse:
    path = thumbs.thumb_path(image_id, size)
    if not path.is_file():
        image = get_image_or_404(session, image_id)
        try:
            thumbs.build_thumbs(resolve_source(image), image_id, (size,))
        except StageError as exc:
            raise gone_or_offline(exc) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"thumbnail failed: {exc}") from exc
    elif size == settings.preview_size and size != settings.thumb_size:
        _touch_preview(path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="thumbnail unavailable")
    return FileResponse(path, media_type="image/jpeg", headers=CACHE_IMMUTABLE)


@router.get("/thumbs/{image_id}/{size}")
def thumbnail(image_id: int, size: int):
    if size not in allowed_sizes():
        raise HTTPException(
            status_code=400, detail=f"size must be one of {sorted(allowed_sizes())}"
        )
    path = thumbs.thumb_path(image_id, size)
    if path.is_file():
        if size == settings.preview_size and size != settings.thumb_size:
            _touch_preview(path)
        return FileResponse(path, media_type="image/jpeg", headers=CACHE_IMMUTABLE)
    with SessionLocal() as session:
        image = get_image_or_404(session, image_id)
        if (image.format or "").lower() == "gif" and size >= settings.preview_size:
            # animated sources keep their animation only at full size
            return file_response(session, image_id, inline=True)
        try:
            source = resolve_source(image)
        except StageError as exc:
            raise gone_or_offline(exc) from exc
    try:
        thumbs.build_thumbs(source, image_id, (size,))
    except StageError as exc:
        raise gone_or_offline(exc) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"thumbnail failed: {exc}") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="thumbnail unavailable")
    return FileResponse(path, media_type="image/jpeg", headers=CACHE_IMMUTABLE)


@router.get("/thumbs/{image_id}/crop/{detection_id}")
def detection_crop(image_id: int, detection_id: int, size: int = 224):
    if size not in thumbs.ALLOWED_CROP_SIZES:
        raise HTTPException(
            status_code=400,
            detail=f"size must be one of {sorted(thumbs.ALLOWED_CROP_SIZES)}",
        )
    cached = thumbs.crop_path(image_id, detection_id, size)
    if cached.is_file():
        return FileResponse(cached, media_type="image/jpeg", headers=CACHE_IMMUTABLE)
    with SessionLocal() as session:
        detection = session.get(Detection, detection_id)
        if detection is None or detection.image_id != image_id:
            raise HTTPException(status_code=404, detail="detection not found")
        image = get_image_or_404(session, image_id)
        try:
            source = resolve_source(image)
        except StageError as exc:
            raise gone_or_offline(exc) from exc
        x, y, w, h = detection.x, detection.y, detection.w, detection.h
        det_id = detection.id
        frame_ms = detection.frame_ms if image.media_kind == "video" else None
    try:
        blob = thumbs.crop_jpeg(
            source,
            x,
            y,
            w,
            h,
            size,
            det_id,
            frame_ms=frame_ms,
            image_id=image_id,
        )
    except (StageError, ImageReadError) as exc:
        raise gone_or_offline(exc) from exc
    return Response(content=blob, media_type="image/jpeg", headers=CACHE_IMMUTABLE)


def file_response(session: Session, image_id: int, *, inline: bool) -> FileResponse:
    image = get_image_or_404(session, image_id)
    try:
        source = resolve_source(image)
    except StageError as exc:
        raise gone_or_offline(exc) from exc
    media = MEDIA_TYPES.get(source.suffix.lower(), "application/octet-stream")
    return FileResponse(
        source,
        media_type=media,
        filename=None if inline else source.name,
        content_disposition_type="inline" if inline else "attachment",
    )


@router.get("/api/images/{image_id}/file")
def image_file(image_id: int, download: Annotated[bool, Query()] = False):
    """Resolve path in a short DB session so streaming large files never pins a pool slot."""
    with SessionLocal() as session:
        return file_response(session, image_id, inline=not download)


# --------------------------------------------------------------------------- collections


@router.get("/api/collections")
def list_collections(session: Db):
    rows = session.execute(
        select(Collection, func.count(CollectionImage.id).label("n"))
        .outerjoin(CollectionImage, CollectionImage.collection_id == Collection.id)
        .group_by(Collection.id)
        .order_by(Collection.name)
    ).all()
    return [
        {
            "id": c.id,
            "name": c.name,
            "description": c.description,
            "image_count": n,
            "created_at": c.created_at,
        }
        for c, n in rows
    ]


@router.post("/api/collections", status_code=201)
def create_collection(session: Db, payload: CollectionInput):
    existing = session.execute(
        select(Collection).where(Collection.name == payload.name)
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail="collection already exists")
    collection = Collection(name=payload.name, description=payload.description)
    session.add(collection)
    session.commit()
    return {"id": collection.id, "name": collection.name}


@router.delete("/api/collections/{collection_id}", status_code=204)
def delete_collection(session: Db, collection_id: int):
    collection = session.get(Collection, collection_id)
    if collection is None:
        raise HTTPException(status_code=404, detail="collection not found")
    session.delete(collection)
    session.commit()


@router.get("/api/collections/{collection_id}/images")
def collection_images(
    session: Db,
    collection_id: int,
    before: Annotated[int | None, Query(description="keyset cursor: last image id")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
):
    stmt = (
        select(Image)
        .join(CollectionImage, CollectionImage.image_id == Image.id)
        .where(CollectionImage.collection_id == collection_id)
        .options(selectinload(Image.paths))
        .order_by(Image.id.desc())
        .limit(limit)
    )
    if before is not None:
        stmt = stmt.where(Image.id < before)
    rows = session.execute(stmt).scalars().all()
    return [image_out(img) for img in rows]


@router.post("/api/collections/{collection_id}/images", status_code=201)
def add_to_collection(
    session: Db,
    collection_id: int,
    image_ids: Annotated[list[int], Body(embed=True, max_length=5000)],
):
    if session.get(Collection, collection_id) is None:
        raise HTTPException(status_code=404, detail="collection not found")
    have = set(session.execute(select(Image.id).where(Image.id.in_(image_ids))).scalars())
    already = set(
        session.execute(
            select(CollectionImage.image_id).where(
                CollectionImage.collection_id == collection_id, CollectionImage.image_id.in_(have)
            )
        ).scalars()
    )
    added = 0
    for image_id in have - already:
        session.add(CollectionImage(collection_id=collection_id, image_id=image_id))
        added += 1
    session.commit()
    return {"added": added}


@router.delete("/api/collections/{collection_id}/images/{image_id}", status_code=204)
def remove_from_collection(session: Db, collection_id: int, image_id: int):
    session.execute(
        delete(CollectionImage).where(
            CollectionImage.collection_id == collection_id, CollectionImage.image_id == image_id
        )
    )
    session.commit()


# --------------------------------------------------------------------------- saved searches


@router.get("/api/saved-searches")
def list_saved(session: Db):
    rows = session.execute(select(SavedSearch).order_by(SavedSearch.name)).scalars().all()
    return [
        {"id": r.id, "name": r.name, "query": r.query, "created_at": r.created_at} for r in rows
    ]


@router.post("/api/saved-searches", status_code=201)
def create_saved(session: Db, payload: SavedSearchInput):
    try:
        parse_query(payload.query)
    except CursorError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except QueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if session.execute(
        select(SavedSearch).where(SavedSearch.name == payload.name)
    ).scalar_one_or_none():
        raise HTTPException(status_code=409, detail="saved search already exists")
    row = SavedSearch(name=payload.name, query=payload.query)
    session.add(row)
    session.commit()
    return {"id": row.id, "name": row.name, "query": row.query}


@router.delete("/api/saved-searches/{saved_id}", status_code=204)
def delete_saved(session: Db, saved_id: int):
    row = session.get(SavedSearch, saved_id)
    if row is None:
        raise HTTPException(status_code=404, detail="saved search not found")
    session.delete(row)
    session.commit()


__all__ = ["router"]
