"""Artist / series import from the metadata downloaders already left behind.

There is no reliable pretrained artist tagger for anime art (spec section 7), so artists
come from four places, in priority order: folder/filename regex rules, sidecar ``.json``
files (gallery-dl / PixivUtil2 style), embedded PNG tEXt / EXIF fields, and manual bulk
assign from the UI. Imported tags are treated as authoritative (``confirmed``) but never
overwrite a tag a human set by hand.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from ..enums import TagCategory, TagSource, TagStatus
from ..models import ArtistRule, Image, ImagePath, ImageTag, Tag
from ..settings import settings
from . import tags as tag_layer
from .hashing import exif_summary, png_text_chunks

log = logging.getLogger(__name__)

# Keys seen in the wild across gallery-dl, PixivUtil2 and hydrus sidecars.
ARTIST_KEYS = ("artist", "creator", "user_name", "username", "author", "member_name", "uploader")
SERIES_KEYS = ("series", "series_title", "album", "source")
SIDECAR_TAG_KEYS = ("tags", "tag_list", "tags_translated", "tags_original")
EMBEDDED_ARTIST_KEYS = (
    "Artist",
    "Copyright",
    "author",
    "artist",
    "creator",
    "XMP:Creator",
    "dc creator",
)

MAX_NAME = 128


@dataclass
class ImportResult:
    images: int = 0
    artists: int = 0
    series: int = 0
    sidecar_tags: int = 0
    sidecars: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "images": self.images,
            "artists": self.artists,
            "series": self.series,
            "sidecar_tags": self.sidecar_tags,
            "sidecars": self.sidecars,
            "errors": self.errors[:20],
        }


def clean_name(value: Any) -> str:
    text = " ".join(str(value).split())
    return text[:MAX_NAME].strip()


def attach(session: Session, image_id: int, tag: Tag, *, confidence: float = 1.0) -> bool:
    """Attach a tag to an image unless it is already there (any source)."""
    exists = session.execute(
        select(ImageTag.id).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag.id)
    ).first()
    if exists:
        return False
    session.execute(insert_image_tag(image_id, tag.id, confidence))
    tag_layer.bump_counts(session, [tag.id], 1)
    return True


def insert_image_tag(image_id: int, tag_id: int, confidence: float) -> Any:
    from sqlalchemy import insert

    return insert(ImageTag).values(
        image_id=image_id,
        tag_id=tag_id,
        source=TagSource.import_,
        status=TagStatus.confirmed,
        confidence=round(float(confidence), 4),
    )


def relative_path(image: Image) -> str | None:
    """Library-relative path, used for rule matching and for reading sidecars."""
    raw = image.best_path
    if not raw:
        return None
    root = settings.library_path.resolve()
    try:
        return str(Path(raw).resolve(strict=False).relative_to(root))
    except (OSError, ValueError):
        return raw


def _regex_group(rule: ArtistRule, text: str, errors: list[str]) -> str | None:
    try:
        rx = re.compile(rule.pattern)
    except re.error as exc:
        errors.append(f"rule {rule.id} ({rule.name}): bad regex: {exc}")
        return None
    match = rx.search(text)
    if match is None:
        return None
    try:
        value = match.group(rule.group)
    except (IndexError, re.error):
        value = match.group(0)
    return clean_name(value) or None


def sidecar_path(rel: str) -> Path | None:
    """``foo.png`` -> ``foo.json`` next to it (also tries ``foo.png.json``)."""
    p = Path(rel)
    for candidate in (p.with_suffix(".json"), Path(str(p) + ".json")):
        if candidate.is_file():
            return candidate
    return None


def read_sidecar(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        log.debug("sidecar %s unreadable: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def _first_key(data: dict[str, Any], keys: Iterable[str]) -> str | None:
    lowered = {str(k).lower(): v for k, v in data.items()}
    for key in keys:
        value = lowered.get(key.lower())
        if isinstance(value, str) and clean_name(value):
            return clean_name(value)
    return None


def _list_values(data: dict[str, Any], keys: Iterable[str]) -> list[str]:
    lowered = {str(k).lower(): v for k, v in data.items()}
    out: list[str] = []
    for key in keys:
        value = lowered.get(key.lower())
        if isinstance(value, str):
            out += [clean_name(v) for v in re.split(r"[,;]\s+", value)]
        elif isinstance(value, list):
            out += [clean_name(v) for v in value if isinstance(v, str | int)]
    return [v for v in out if v]


# --------------------------------------------------------------------------- per-image import


def import_image(
    session: Session, image: Image, rules: list[ArtistRule], result: ImportResult
) -> None:
    """Apply every enabled source to one image. Idempotent: prior import tags are cleared."""
    raw = image.best_path
    if not raw:
        return
    abs_path = Path(raw)
    rel = (relative_path(image) or raw).replace("\\", "/")
    tag_layer.clear_imported_tags(session, image.id)

    artist: str | None = None
    series: str | None = None
    sidecar_tags: list[str] = []

    for rule in rules:
        if rule.kind in ("folder_regex", "folder"):
            artist = _regex_group(rule, rel, result.errors)
        elif rule.kind == "filename_regex":
            artist = _regex_group(rule, abs_path.name, result.errors)
        elif rule.kind == "series_regex":
            series = _regex_group(rule, rel, result.errors) or series
        else:
            continue  # sidecar/embedded rules are handled below, they need the file open
        if artist:
            break

    sidecar = sidecar_path(str(abs_path))
    if sidecar is not None:
        data = read_sidecar(sidecar)
        if data is not None:
            result.sidecars += 1
            artist = artist or _first_key(data, ARTIST_KEYS)
            series = series or _first_key(data, SERIES_KEYS)
            sidecar_tags = _list_values(data, SIDECAR_TAG_KEYS)

    if artist is None or sidecar is None:
        embedded = png_text_chunks(abs_path) if abs_path.suffix.lower() == ".png" else {}
        if not embedded:
            embedded = exif_summary(abs_path)
        if embedded:
            artist = artist or _first_key(embedded, EMBEDDED_ARTIST_KEYS)
            series = series or _first_key(embedded, SERIES_KEYS)

    if artist:
        tag = tag_layer.get_tag(session, artist, TagCategory.artist)
        if attach(session, image.id, tag):
            result.artists += 1
    if series:
        tag = tag_layer.get_tag(session, series, TagCategory.series)
        if attach(session, image.id, tag):
            result.series += 1
        # A series tag is the parent of the characters we already know on this image.
        for character in session.execute(
            select(ImageTag.tag_id)
            .join(Tag, Tag.id == ImageTag.tag_id)
            .where(ImageTag.image_id == image.id, Tag.category == TagCategory.character)
        ).scalars():
            link = session.get(Tag, character)
            if link is not None and link.series_tag_id is None:
                link.series_tag_id = tag.id
    for name in sidecar_tags[:200]:
        if name.lower() == (artist or "").lower():
            continue
        tag = tag_layer.get_tag(session, name, TagCategory.general)
        if attach(session, image.id, tag):
            result.sidecar_tags += 1
    result.images += 1


# --------------------------------------------------------------------------- driver


def images_without_artists(session: Session, *, limit: int | None = None) -> list[int]:
    has_artist = (
        select(ImageTag.id)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(ImageTag.image_id == Image.id, Tag.category == TagCategory.artist)
        .exists()
    )
    stmt: Select = select(Image.id).where(~has_artist).order_by(Image.id)
    if limit:
        stmt = stmt.limit(limit)
    return [int(row[0]) for row in session.execute(stmt).all()]


def apply_rules(
    session: Session, *, limit: int | None = None, job=None, commit_every: int = 200
) -> dict[str, Any]:
    """Import artist/series metadata for every image that still has no artist tag."""
    from . import queue

    rules = (
        session.execute(
            select(ArtistRule)
            .where(ArtistRule.enabled.is_(True))
            .order_by(ArtistRule.priority, ArtistRule.id)
        )
        .scalars()
        .all()
    )
    ids = images_without_artists(session, limit=limit)
    result = ImportResult()

    for index, image_id in enumerate(ids, start=1):
        image = session.get(Image, image_id)
        if image is None:
            continue
        try:
            import_image(session, image, rules, result)
        except OSError as exc:  # unreadable file: record and move on
            result.errors.append(f"image {image_id}: {exc}")
        if index % commit_every == 0:
            session.commit()
            if job is not None:
                queue.set_progress(session, job, index, len(ids))
    session.commit()
    if result.errors:
        log.warning("artist import hit %d problems: %s", len(result.errors), result.errors[:5])
    return result.as_dict()


def bulk_assign_folder(
    session: Session, folder: str, artist: str, *, limit: int | None = None
) -> int:
    """Manual fallback from the UI: 'everything under this folder is by this artist'."""
    name = clean_name(artist)
    if not name:
        raise ValueError("artist name required")
    prefix = folder.replace("\\", "/").rstrip("/")
    like = f"%{prefix}/%" if prefix else "%"
    rows = (
        session.execute(
            select(ImagePath.image_id)
            .where(ImagePath.path.replace("\\", "/").like(like))
            .limit(limit or 5000)
        )
        .scalars()
        .all()
    )
    tag = tag_layer.get_tag(session, name, TagCategory.artist)
    added = 0
    for image_id in dict.fromkeys(rows):
        if attach(session, int(image_id), tag):
            added += 1
    session.commit()
    return added
