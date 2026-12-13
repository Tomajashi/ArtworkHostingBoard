"""Artist / series import from the metadata downloaders already left behind.

There is no reliable pretrained artist tagger for anime art (spec section 7), so artists
come from, in priority order: folder/filename regex rules, sidecar ``.json`` files
(gallery-dl ``--write-metadata``, PixivUtil2, Danbooru dumps), embedded PNG text / EXIF /
XMP fields, Pixiv-style filenames (``<id>_p0``), and manual bulk assign from the UI.
Imported tags are ``confirmed`` but never overwrite a tag a human set or rejected.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from ..enums import TagCategory, TagSource, TagStatus
from ..models import ArtistRule, Image, ImagePath, ImageTag, SettingKV, Tag
from ..native import compile_regex as native_compile_regex
from ..native import enabled as native_enabled
from ..settings import settings
from . import tags as tag_layer
from .hashing import embedded_text

log = logging.getLogger(__name__)

# Dotted paths into sidecar JSON, most specific first. Keys are matched case-insensitively
# with spaces/underscores ignored, so "Artist Name" (PixivUtil2) matches "artist_name".
ARTIST_PATHS = (
    "tag_string_artist",  # danbooru / gelbooru dumps (space separated)
    "user.name",  # gallery-dl pixiv
    "author.name",  # gallery-dl twitter / deviantart
    "author.username",
    "artist_name",  # PixivUtil2
    "member_name",
    "artist",
    "creator",
    "author",
    "username",
    "user_name",
    "uploader",
)
ARTIST_ALIAS_PATHS = ("user.account", "author.nick", "artist_token", "member_token")
SERIES_PATHS = ("tag_string_copyright", "series", "series_title", "copyright")
CHARACTER_PATHS = ("tag_string_character",)
TAG_PATHS = ("tag_string_general", "tags", "tag_list", "tags_translated", "tags_original")
EMBEDDED_ARTIST_KEYS = ("artist", "author", "creator", "xmp:creator", "dc:creator", "copyright")

PIXIV_FILENAME = re.compile(r"(?:^|[^0-9])(?P<id>\d{5,10})_p(?P<page>\d{1,4})(?:[_.]|$)")
MAX_NAME = 128


@dataclass
class ImportResult:
    images: int = 0
    artists: int = 0
    series: int = 0
    characters: int = 0
    sidecar_tags: int = 0
    sidecars: int = 0
    pixiv_ids: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "images": self.images,
            "artists": self.artists,
            "series": self.series,
            "characters": self.characters,
            "sidecar_tags": self.sidecar_tags,
            "sidecars": self.sidecars,
            "pixiv_ids": self.pixiv_ids,
            "errors": self.errors[:20],
        }


def clean_name(value: Any) -> str:
    text = " ".join(str(value).split())
    return text[:MAX_NAME].strip()


def attach(session: Session, image_id: int, tag: Tag, *, confidence: float = 1.0) -> bool:
    """Attach an imported tag unless the image already has it (any source, any status)."""
    added = tag_layer._insert_links(
        session,
        [
            {
                "image_id": image_id,
                "tag_id": tag.id,
                "source": TagSource.import_,
                "status": TagStatus.confirmed,
                "confidence": round(float(confidence), 4),
            }
        ],
    )
    tag_layer.bump_counts(session, added, 1)
    return bool(added)


def relative_path(image: Image) -> str | None:
    """Library-relative path, used for rule matching."""
    raw = image.best_path
    if not raw:
        return None
    root = settings.library_path.resolve()
    try:
        return str(Path(raw).resolve(strict=False).relative_to(root))
    except (OSError, ValueError):
        return raw


def _inspect_ast(nodes: Any, in_repeat: bool = False, *, allow_multi_repeat: bool = True) -> None:
    """Reject nested repeats, backreferences, and unsafe unbounded repeats."""
    import re._parser as rp

    repeat_ops = (rp.MAX_REPEAT, rp.MIN_REPEAT, getattr(rp, "POSSESSIVE_REPEAT", None))
    groupref_ops = tuple(
        op
        for op in (
            getattr(rp, "GROUPREF", None),
            getattr(rp, "GROUPREF_EXISTS", None),
            getattr(rp, "GROUPREF_IGNORE", None),
        )
        if op is not None
    )
    unbounded_seq = 0
    for op, av in nodes:
        if op in groupref_ops:
            raise ValueError("backreferences are not allowed in artist rules")
        if op in repeat_ops:
            _lo, hi, sub = av
            is_rep = hi == rp.MAXREPEAT or hi > 1
            if in_repeat and is_rep:
                raise ValueError("nested repeating quantifiers are not allowed")
            if hi == rp.MAXREPEAT:
                unbounded_seq += 1
                if not allow_multi_repeat and unbounded_seq >= 3:
                    raise ValueError("too many adjacent unbounded quantifiers")
            else:
                unbounded_seq = 0
            _inspect_ast(sub, in_repeat or is_rep, allow_multi_repeat=allow_multi_repeat)
        elif op == rp.SUBPATTERN:
            unbounded_seq = 0
            _inspect_ast(av[3], in_repeat, allow_multi_repeat=allow_multi_repeat)
        elif op == rp.BRANCH:
            unbounded_seq = 0
            for branch in av[1]:
                _inspect_ast(branch, in_repeat, allow_multi_repeat=allow_multi_repeat)
        elif op in (rp.ASSERT, rp.ASSERT_NOT):
            unbounded_seq = 0
            if not allow_multi_repeat:
                raise ValueError("lookaround assertions are not allowed in artist rules")
            _inspect_ast(av[1], in_repeat, allow_multi_repeat=allow_multi_repeat)
        else:
            unbounded_seq = 0


@lru_cache(maxsize=256)
def _compile_rule_regex(pattern: str, use_native: bool):
    """Compile a user regex with Rust linear-time regex or guarded Python fallback."""
    try:
        import re._parser as rp

        parsed = rp.parse(pattern)
        _inspect_ast(parsed, allow_multi_repeat=use_native)
    except ImportError as exc:  # pragma: no cover - fail closed if internal parser missing
        if not use_native and re.search(r"[+*?{]|\\[1-9]", pattern):
            raise ValueError("regex safety parser unavailable for quantified pattern") from exc
    except re.error as exc:
        raise ValueError(str(exc)) from exc
    if use_native:
        return native_compile_regex(pattern)
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValueError(str(exc)) from exc


def validate_regex(pattern: str):
    """Compile a user regex with ReDoS protection (Rust linear-time engine when available)."""
    return _compile_rule_regex(pattern, native_enabled())


def _regex_group(rule: ArtistRule, text: str, errors: list[str]) -> str | None:
    try:
        rx = validate_regex(rule.pattern)
    except ValueError as exc:
        errors.append(f"rule {rule.id} ({rule.name}): bad regex: {exc}")
        return None
    match = rx.search(text)
    if match is None:
        return None
    try:
        value = match.group(rule.group)
    except (IndexError, re.error):
        value = match.group(0)
    if value is None:
        value = match.group(0)
    return clean_name(value) or None


class FolderListings:
    """Names in recently seen folders, so sidecar checks need no lookup per file.

    Asking an SMB server whether ``foo.png.json`` exists costs a round trip, and when it
    does not exist (almost always) Samba scans the whole folder to rule out a different
    case. Over a 100k-image library that was two folder scans per image. One listing per
    folder answers every check in it.
    """

    def __init__(self, size: int = 256) -> None:
        self.size = size
        self._names: dict[str, frozenset[str]] = {}

    def names(self, folder: Path) -> frozenset[str]:
        key = str(folder)
        found = self._names.pop(key, None)
        if found is None:
            try:
                found = frozenset(os.listdir(folder))
            except OSError:
                found = frozenset()
        self._names[key] = found  # most recently used last
        while len(self._names) > self.size:
            self._names.pop(next(iter(self._names)))
        return found


def sidecar_path(path: str, listings: FolderListings | None = None) -> Path | None:
    """``foo.png`` -> ``foo.png.json`` (gallery-dl) or ``foo.json`` next to it."""
    p = Path(path)
    candidates = (Path(str(p) + ".json"), p.with_suffix(".json"))
    if listings is not None:
        names = listings.names(p.parent)
        return next((c for c in candidates if c.name in names), None)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def read_sidecar(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > 5_000_000:
            return None
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        log.debug("sidecar %s unreadable: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def _norm_key(key: str) -> str:
    return re.sub(r"[\s_\-]+", "_", str(key).strip().lower())


def _dig(data: Any, dotted: str) -> Any:
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        if part in node:
            node = node[part]
        else:
            lowered = {_norm_key(k): v for k, v in node.items()}
            node = lowered.get(_norm_key(part))
        if node is None:
            return None
    return node


def _first_value(data: dict[str, Any], paths: Iterable[str]) -> str | None:
    for path in paths:
        value = _dig(data, path)
        if isinstance(value, str | int) and clean_name(value):
            text = clean_name(value)
            if path.startswith("tag_string"):
                text = text.split(" ")[0]  # booru dumps list several, space separated
            return text
    return None


def _list_values(data: dict[str, Any], paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for path in paths:
        value = _dig(data, path)
        if isinstance(value, str):
            sep = r"\s+" if path.startswith("tag_string") else r"[,;]\s*"
            out += [clean_name(v) for v in re.split(sep, value)]
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str | int):
                    out.append(clean_name(item))
                elif isinstance(item, dict):  # pixiv API style {"name":..,"translated_name":..}
                    name = item.get("translated_name") or item.get("name")
                    if name:
                        out.append(clean_name(name))
        if out:
            break
    return [v for v in out if v]


# --------------------------------------------------------------------------- per-image import


def import_image(
    session: Session,
    image: Image,
    rules: list[ArtistRule],
    result: ImportResult,
    listings: FolderListings | None = None,
) -> None:
    """Apply every enabled source to one image. Idempotent: prior import tags are cleared."""
    raw = image.best_path
    if not raw:
        return
    abs_path = Path(raw)
    rel = (relative_path(image) or raw).replace("\\", "/")
    tag_layer.clear_imported_tags(session, image.id)

    artist: str | None = None
    artist_alias: str | None = None
    series: str | None = None
    characters: list[str] = []
    sidecar_tags: list[str] = []

    for rule in rules:
        if rule.kind in ("folder_regex", "folder") and artist is None:
            artist = _regex_group(rule, rel, result.errors)
        elif rule.kind == "filename_regex" and artist is None:
            artist = _regex_group(rule, abs_path.name, result.errors)
        elif rule.kind == "series_regex" and series is None:
            series = _regex_group(rule, rel, result.errors)
        elif rule.kind == "character_regex":
            found = _regex_group(rule, rel, result.errors)
            if found:
                characters.append(found)

    sidecar = sidecar_path(str(abs_path), listings)
    if sidecar is not None:
        data = read_sidecar(sidecar)
        if data is not None:
            result.sidecars += 1
            artist = artist or _first_value(data, ARTIST_PATHS)
            artist_alias = _first_value(data, ARTIST_ALIAS_PATHS)
            series = series or _first_value(data, SERIES_PATHS)
            characters += _list_values(data, CHARACTER_PATHS)
            sidecar_tags = _list_values(data, TAG_PATHS)

    if artist is None:
        embedded = embedded_text(abs_path)  # one open for EXIF and PNG text
        if embedded:
            lowered = {_norm_key(k): v for k, v in embedded.items()}
            for key in EMBEDDED_ARTIST_KEYS:
                value = lowered.get(_norm_key(key))
                if value and clean_name(value):
                    artist = clean_name(value)
                    break

    pixiv = PIXIV_FILENAME.search(abs_path.name)
    if pixiv:
        tag = tag_layer.get_tag(session, f"pixiv_{pixiv.group('id')}", TagCategory.meta)
        if attach(session, image.id, tag):
            result.pixiv_ids += 1

    if artist:
        tag = tag_layer.get_tag(session, artist, TagCategory.artist)
        if artist_alias:
            tag_layer.add_alias(session, tag, artist_alias)
        if attach(session, image.id, tag):
            result.artists += 1
    series_tag: Tag | None = None
    if series:
        series_tag = tag_layer.get_tag(session, series, TagCategory.series)
        if attach(session, image.id, series_tag):
            result.series += 1
    for name in characters[:20]:
        tag = tag_layer.get_tag(session, name, TagCategory.character)
        if series_tag is not None and tag.series_tag_id is None:
            tag.series_tag_id = series_tag.id
        if attach(session, image.id, tag):
            result.characters += 1
    skip = {(artist or "").lower(), (series or "").lower()}
    for name in sidecar_tags[:200]:
        if name.lower() in skip:
            continue
        try:
            tag = tag_layer.get_tag(session, name, TagCategory.general)
        except ValueError:
            continue
        if attach(session, image.id, tag):
            result.sidecar_tags += 1
    result.images += 1


# --------------------------------------------------------------------------- driver


# Highest image id the import has looked at. After a scan only newer images are opened,
# instead of every image that still has no artist (often most of the library).
WATERMARK_KEY = "artist_import_last_image_id"


def _watermark(session: Session) -> int:
    row = session.get(SettingKV, WATERMARK_KEY)
    try:
        return int(row.value) if row is not None else 0
    except ValueError:
        return 0


def _set_watermark(session: Session, value: int) -> None:
    row = session.get(SettingKV, WATERMARK_KEY)
    if row is None:
        session.add(SettingKV(key=WATERMARK_KEY, value=str(value)))
    elif value > _watermark(session):
        row.value = str(value)


def images_without_artists(
    session: Session, *, limit: int | None = None, after_id: int = 0
) -> list[int]:
    has_artist = (
        select(ImageTag.id)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(ImageTag.image_id == Image.id, Tag.category == TagCategory.artist)
        .exists()
    )
    stmt: Select = select(Image.id).where(~has_artist, Image.id > after_id).order_by(Image.id)
    if limit:
        stmt = stmt.limit(limit)
    return [int(row[0]) for row in session.execute(stmt).all()]


def apply_rules(
    session: Session,
    *,
    limit: int | None = None,
    job=None,
    commit_every: int = 200,
    everything: bool = False,
    new_only: bool = False,
) -> dict[str, Any]:
    """Import metadata for images with no artist tag yet (``everything`` re-imports all).

    ``new_only`` (after a scan) only looks at images added since the previous run; a manual
    run or a rule change still goes over every image without an artist.
    """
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
    newest = int(session.execute(select(func.max(Image.id))).scalar() or 0)
    if everything:
        stmt = select(Image.id).order_by(Image.id)
        if limit:
            stmt = stmt.limit(limit)
        ids = [int(i) for i in session.execute(stmt).scalars()]
    else:
        after = _watermark(session) if new_only else 0
        ids = images_without_artists(session, limit=limit, after_id=after)
    result = ImportResult()
    valid_rules: list[ArtistRule] = []
    for rule in rules:
        try:
            validate_regex(rule.pattern)
        except ValueError as exc:
            msg = f"rule {rule.id} ({rule.name}): skipped invalid regex: {exc}"
            log.warning(msg)
            result.errors.append(msg)
            continue
        valid_rules.append(rule)
    listings = FolderListings()

    for index, image_id in enumerate(ids, start=1):
        image = session.get(Image, image_id)
        if image is None:
            continue
        try:
            import_image(session, image, valid_rules, result, listings)
        except OSError as exc:  # unreadable file: record and move on
            result.errors.append(f"image {image_id}: {exc}")
        if index % commit_every == 0:
            if not limit:  # ids ascend: everything up to here has been looked at
                _set_watermark(session, image_id)
            session.commit()
            if job is not None:
                queue.set_progress(session, job, index, len(ids))
                session.commit()
    if not limit:  # a capped run did not see everything up to ``newest``
        _set_watermark(session, newest)
    session.commit()
    if result.errors:
        log.warning("artist import hit %d problems: %s", len(result.errors), result.errors[:5])
    out = result.as_dict()
    out["images"] = len(ids)
    return out


def bulk_assign_folder(
    session: Session, folder: str, artist: str, *, limit: int | None = None
) -> int:
    """Manual fallback from the UI: 'everything under this folder is by this artist'."""
    from ..search.query import _like_escape, library_prefix

    name = clean_name(artist)
    if not name:
        raise ValueError("artist name required")
    prefix = library_prefix(folder).rstrip("/") + "/"
    rows = (
        session.execute(
            select(ImagePath.image_id)
            .where(ImagePath.path.like(_like_escape(prefix) + "%", escape="\\"))
            .limit(limit or 50_000)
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
