"""Library endpoints: search, image detail, tag editing, media serving, collections."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session, selectinload

from ..db import get_session
from ..enums import JobType, PathFlag, TagCategory, TagSource, TagStatus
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
from ..pipeline.queue import enqueue
from ..pipeline.tags import bump_counts, get_tag
from ..search.query import (
    QueryError,
    autocomplete,
    count_matches,
    decode_cursor,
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
}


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
        missing=missing,
        added_at=image.added_at,
        tag_model=image.tag_model,
        detect_model=image.detect_model,
    )


def tags_by_image(session: Session, image_ids: list[int]) -> dict[int, dict[str, list[TagRef]]]:
    """One query for the whole page: tags grouped by category, confirmed first."""
    if not image_ids:
        return {}
    rows = session.execute(
        select(ImageTag.image_id, Tag.id, Tag.name, Tag.category, ImageTag.status)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(ImageTag.image_id.in_(image_ids))
        .order_by(ImageTag.image_id, Tag.category, Tag.name)
    ).all()
    out: dict[int, dict[str, list[TagRef]]] = {i: {} for i in image_ids}
    for image_id, tag_id, name, category, status in rows:
        if status == TagStatus.suggested:
            continue  # suggested tags are surfaced in the review UI, not the grid
        bucket = out[image_id].setdefault(category.value, [])
        bucket.append(TagRef(id=tag_id, name=name, category=category.value))
    return out


def get_image_or_404(session: Session, image_id: int) -> Image:
    image = session.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail=f"image {image_id} not found")
    return image


def rating_ceiling(request: Request, explicit: str | None) -> str | None:
    """Safe mode is a per-request filter so the grid can blur without hiding rows server-side."""
    if explicit is not None:
        return None if explicit in {"all", "*"} else explicit
    cookie = request.cookies.get(SAFE_MODE_COOKIE)
    safe = (cookie == "1") if cookie is not None else settings.safe_mode_default
    return settings.safe_rating_ceiling if safe else None


# --------------------------------------------------------------------------- search


@router.get("/api/search", response_model=SearchResponse)
def search(
    request: Request,
    session: Db,
    q: Annotated[str, Query(description="booru-style query")] = "",
    cursor: Annotated[str | None, Query()] = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
    rating: Annotated[str | None, Query(description="rating ceiling, or 'all'")] = None,
):
    try:
        parsed = parse_query(q)
    except QueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    page_size = min(limit or settings.page_size_default, settings.page_size_max)
    ceiling = rating_ceiling(request, rating)
    stmt = search_statement(session, parsed, cursor, rating_max=ceiling).options(
        selectinload(Image.paths)
    )
    rows = session.execute(stmt.limit(page_size + 1)).scalars().all()
    has_more = len(rows) > page_size
    page = rows[:page_size]

    total = count_matches(session, parsed, rating_max=ceiling)
    next_cursor = None
    if has_more and page:
        next_cursor = encode_cursor(page[-1], parsed, len(page) + _cursor_offset(cursor))

    return SearchResponse(
        query=q,
        parsed_warnings=parsed.warnings,
        total=total,
        items=[image_out(img) for img in page],
        next_cursor=next_cursor,
        limit=page_size,
    )


def _cursor_offset(cursor: str | None) -> int:
    data = decode_cursor(cursor)
    return int(data.get("off", 0)) if data else 0


@router.get("/api/search/count")
def search_count(
    request: Request,
    session: Db,
    q: str = "",
    rating: str | None = None,
):
    try:
        parsed = parse_query(q)
    except QueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"total": count_matches(session, parsed, rating_max=rating_ceiling(request, rating))}


@router.get("/api/autocomplete")
def suggest(session: Db, q: str = "", limit: Annotated[int, Query(ge=1, le=50)] = 10):
    return autocomplete(session, q, limit=limit)


@router.get("/api/duplicates")
def duplicate_groups(session: Db, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    """Exact phash groups (spec section 8: duplicates are grouped, never auto-deleted)."""
    rows = session.execute(
        select(Image.phash, func.count(Image.id))
        .where(Image.phash.is_not(None))
        .group_by(Image.phash)
        .having(func.count(Image.id) > 1)
        .order_by(func.count(Image.id).desc())
        .limit(limit)
    ).all()
    groups = []
    for phash, count in rows:
        ids = (
            session.execute(select(Image.id).where(Image.phash == phash).order_by(Image.id))
            .scalars()
            .all()
        )
        groups.append({"phash": phash, "count": count, "image_ids": list(ids)})
    return {"groups": groups}


# --------------------------------------------------------------------------- image detail


def detection_out(detection: Detection) -> dict[str, Any]:
    return {
        "id": detection.id,
        "x": detection.x,
        "y": detection.y,
        "w": detection.w,
        "h": detection.h,
        "status": detection.status.value,
        "confidence": detection.confidence,
        "detector_score": detection.detector_score,
        "character_tag_id": detection.character_tag_id,
        "character": detection.character_tag.name if detection.character_tag else None,
        "weak_label": detection.weak_label,
        "cluster_id": detection.cluster_id,
        "has_embedding": detection.embedding is not None,
    }


def similar_image_ids(session: Session, image_id: int, k: int = 12) -> list[int]:
    """kNN over detection embeddings. pgvector only; SQLite dev mode returns nothing."""
    if session.get_bind().dialect.name != "postgresql":
        return []
    rows = session.execute(
        text(
            """
            SELECT o.image_id, min(d.embedding <=> o.embedding) AS dist
            FROM detections d
            JOIN detections o ON o.embedding IS NOT NULL AND o.image_id <> d.image_id
            WHERE d.image_id = :image_id AND d.embedding IS NOT NULL
            GROUP BY o.image_id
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
    image = get_image_or_404(session, image_id)
    grouped = tags_by_image(session, [image_id]).get(image_id, {})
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
            "flag": p.flag.value,
            "size_bytes": p.size_bytes,
            "mtime": p.mtime,
            "error": p.error,
        }
        for p in image.paths
    ]
    exif_data: dict[str, str] = {}
    if exif:
        from ..pipeline.hashing import exif_summary, png_text_chunks

        try:
            source = resolve_source(image)
            exif_data = {**exif_summary(source), **png_text_chunks(source)}
        except StageError:
            exif_data = {}

    detail = image_out(image).model_dump()
    detail.update(
        tags=grouped,
        detections=detections,
        collections=collections,
        similar=similar_image_ids(session, image_id) if similar else [],
        exif=exif_data,
        paths=paths,
    )
    return ImageDetail(**detail)


@router.get("/api/images/{image_id}/detections")
def image_detections(session: Db, image_id: int):
    get_image_or_404(session, image_id)
    rows = session.execute(select(Detection).where(Detection.image_id == image_id)).scalars().all()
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


@router.post("/api/images/{image_id}/tags", status_code=201)
def add_tag(session: Db, image_id: int, payload: TagInput):
    get_image_or_404(session, image_id)
    try:
        category = TagCategory(payload.category)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"unknown category {payload.category!r}"
        ) from exc
    tag = get_tag(session, payload.name, category)
    exists = session.execute(
        select(ImageTag.id).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag.id)
    ).first()
    if exists is None:
        session.add(
            ImageTag(
                image_id=image_id,
                tag_id=tag.id,
                source=TagSource.manual,
                status=TagStatus.confirmed,
                confidence=1.0,
            )
        )
        bump_counts(session, [tag.id], 1)
    session.commit()
    return {"image_id": image_id, "tag_id": tag.id, "name": tag.name}


@router.delete("/api/images/{image_id}/tags/{tag_id}", status_code=204)
def remove_tag(session: Db, image_id: int, tag_id: int):
    removed = session.execute(
        delete(ImageTag).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag_id)
    )
    if removed.rowcount:
        bump_counts(session, [tag_id], -1)
    session.commit()


@router.post("/api/bulk/tags")
def bulk_tags(session: Db, payload: TagBulkInput):
    """Batch tag apply from the grid selection (spec section 8: bulk actions)."""
    if not payload.image_ids or not payload.tags:
        raise HTTPException(status_code=400, detail="image_ids and tags are both required")
    existing = set(
        session.execute(select(Image.id).where(Image.id.in_(payload.image_ids))).scalars()
    )
    applied = 0
    touched: dict[int, int] = {}
    for image_id in payload.image_ids:
        if image_id not in existing:
            continue
        for item in payload.tags:
            try:
                category = TagCategory(item.category)
            except ValueError:
                continue
            tag = get_tag(session, item.name, category)
            has = session.execute(
                select(ImageTag.id).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag.id)
            ).first()
            if has is None:
                session.add(
                    ImageTag(
                        image_id=image_id,
                        tag_id=tag.id,
                        source=TagSource.manual,
                        status=TagStatus.confirmed,
                        confidence=1.0,
                    )
                )
                touched[tag.id] = touched.get(tag.id, 0) + 1
                applied += 1
    for tag_id, delta in touched.items():
        bump_counts(session, [tag_id], delta)
    session.commit()
    return {"applied": applied, "images": len(existing)}


@router.post("/api/images/{image_id}/favorite")
def set_favorite(session: Db, image_id: int, favorite: Annotated[bool, Query()] = True):
    image = get_image_or_404(session, image_id)
    image.favorite = favorite
    session.commit()
    return {"image_id": image_id, "favorite": favorite}


@router.post("/api/images/{image_id}/reprocess")
def reprocess(
    session: Db, image_id: int, stages: Annotated[list[str], Query()] = ("tag", "detect", "embed")
):
    get_image_or_404(session, image_id)
    queued = []
    for stage in stages:
        try:
            job_type = JobType(stage)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown stage {stage!r}") from exc
        job = enqueue(
            session, job_type, {"image_id": image_id}, priority=20, dedupe_key=f"{stage}:{image_id}"
        )
        if job is not None:
            queued.append(job.id)
    session.commit()
    return {"image_id": image_id, "jobs": queued}


# --------------------------------------------------------------------------- media


def allowed_sizes() -> set[int]:
    return {settings.thumb_size, settings.preview_size}


def thumb_response(session: Session, image_id: int, size: int) -> FileResponse:
    path = thumbs.thumb_path(image_id, size)
    if not path.is_file():
        image = get_image_or_404(session, image_id)
        try:
            thumbs.build_thumbs(resolve_source(image), image_id, (size,))
        except StageError as exc:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="thumbnail unavailable")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/thumbs/{image_id}/{size}")
def thumbnail(session: Db, image_id: int, size: int):
    if size not in allowed_sizes():
        raise HTTPException(
            status_code=400, detail=f"size must be one of {sorted(allowed_sizes())}"
        )
    image = session.get(Image, image_id)
    if (
        image is not None
        and (image.format or "").lower() == "gif"
        and size >= settings.preview_size
    ):
        # animated sources keep their animation only at full size
        return file_response(session, image_id, inline=True)
    return thumb_response(session, image_id, size)


@router.get("/thumbs/{image_id}/crop/{detection_id}")
def detection_crop(
    session: Db, image_id: int, detection_id: int, size: Annotated[int, Query(ge=32, le=1024)] = 224
):
    detection = session.get(Detection, detection_id)
    if detection is None or detection.image_id != image_id:
        raise HTTPException(status_code=404, detail="detection not found")
    image = get_image_or_404(session, image_id)
    try:
        source = resolve_source(image)
        blob = thumbs.crop_jpeg(source, detection.x, detection.y, detection.w, detection.h, size)
    except StageError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    return Response(content=blob, media_type="image/jpeg")


def file_response(session: Session, image_id: int, *, inline: bool) -> FileResponse:
    image = get_image_or_404(session, image_id)
    try:
        source = resolve_source(image)
    except StageError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    media = MEDIA_TYPES.get(source.suffix.lower(), "application/octet-stream")
    headers = {
        "Content-Disposition": "inline" if inline else f'attachment; filename="{source.name}"'
    }
    return FileResponse(source, media_type=media, headers=headers)


@router.get("/api/images/{image_id}/file")
def image_file(session: Db, image_id: int, download: Annotated[bool, Query()] = False):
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
    offset: int = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
):
    rows = (
        session.execute(
            select(Image)
            .join(CollectionImage, CollectionImage.image_id == Image.id)
            .where(CollectionImage.collection_id == collection_id)
            .options(selectinload(Image.paths))
            .order_by(Image.id.desc())
            .offset(offset)
            .limit(limit)
        )
        .scalars()
        .all()
    )
    return [image_out(img) for img in rows]


@router.post("/api/collections/{collection_id}/images", status_code=201)
def add_to_collection(
    session: Db, collection_id: int, image_ids: Annotated[list[int], Body(embed=True)]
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
