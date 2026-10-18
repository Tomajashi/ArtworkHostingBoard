"""Deleting duplicate artwork, safely.

The library is read-only unless the operator opts in (``ALLOW_DELETE=true`` and a
read-write mount). Even then nothing is deleted outright: a file is *moved* into
``<library>/<TRASH_DIR>/<original relative path>``. On the same share that is an instant
rename, the scanner never looks inside the trash folder, and :func:`restore_image` puts the
file back. Only :func:`empty_trash` removes files for good.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import shutil
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..enums import PathFlag, TagCategory, TagSource, TagStatus
from ..models import CollectionImage, Image, ImagePath, ImageTag, Tag
from ..settings import settings
from . import tags as tag_layer

log = logging.getLogger(__name__)


class TrashError(RuntimeError):
    """Deleting is disabled, unsafe, or failed; the message is shown to the user."""


@dataclass
class TrashResult:
    trashed_paths: int = 0
    trashed_images: int = 0
    merged_tags: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "trashed_paths": self.trashed_paths,
            "trashed_images": self.trashed_images,
            "merged_tags": self.merged_tags,
            "errors": self.errors[:20],
        }


def library_root() -> Path:
    return settings.library_path.resolve()


def trash_root() -> Path:
    return library_root() / settings.trash_dir


def delete_status() -> dict:
    """What the UI needs to know before offering a delete button."""
    root = settings.library_path
    writable = root.is_dir() and os.access(root, os.W_OK)
    reason = None
    if not settings.allow_delete:
        reason = "Deleting is turned off. Set ALLOW_DELETE=true and mount the library read-write."
    elif not writable:
        reason = (
            "ALLOW_DELETE is on but the library is mounted read-only. Set LIBRARY_MODE=rw "
            "(and give the NAS account write access), then recreate the containers."
        )
    return {
        "enabled": settings.allow_delete and writable,
        "allow_delete": settings.allow_delete,
        "library_writable": writable,
        "trash_dir": settings.trash_dir,
        "reason": reason,
    }


def ensure_enabled() -> None:
    status = delete_status()
    if not status["enabled"]:
        raise TrashError(status["reason"])


def _relative(path: Path) -> Path:
    """Library-relative path, refusing anything outside the library or inside the trash."""
    root = library_root()
    resolved = path.resolve(strict=False)
    try:
        rel = resolved.relative_to(root)
    except ValueError as exc:
        raise TrashError(f"{path} is outside the library") from exc
    if rel.parts and rel.parts[0] == settings.trash_dir:
        raise TrashError(f"{path} is already in the trash")
    return rel


def _move(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)  # same share: an atomic rename, no data copied
    except OSError:
        shutil.move(str(src), str(dst))


def trash_path_row(session: Session, row: ImagePath, now: dt.datetime) -> None:
    """Move one file into the trash and remember where it went."""
    src = Path(row.path)
    rel = _relative(src)
    if not src.is_file():
        raise TrashError(f"{row.path} no longer exists")
    dst = trash_root() / rel
    if dst.exists():  # the same name was trashed before
        dst = dst.with_name(f"{dst.stem}.{row.id}{dst.suffix}")
    _move(src, dst)
    row.flag = PathFlag.trashed
    row.trash_path = dst.as_posix()
    row.error = None
    row.last_seen_at = now


def _refresh_trashed_state(session: Session, image: Image, now: dt.datetime) -> bool:
    """An image is trashed once none of its paths is still in the library."""
    live = any(p.flag == PathFlag.ok for p in image.paths)
    if not live and image.trashed_at is None:
        image.trashed_at = now
        return True
    if live:
        image.trashed_at = None
    return False


def merge_metadata(session: Session, source: Image, target: Image) -> int:
    """Keep what a human added to the copy being deleted: tags, favourite, collections."""
    added = 0
    rows = session.execute(
        select(ImageTag.tag_id, ImageTag.source).where(
            ImageTag.image_id == source.id,
            ImageTag.status == TagStatus.confirmed,
            ImageTag.source.in_([TagSource.manual, TagSource.import_]),
        )
    ).all()
    for tag_id, _source in rows:
        tag = session.get(Tag, tag_id)
        if tag is not None and tag.category != TagCategory.meta:
            added += int(tag_layer.set_manual_tag(session, target.id, tag))
    if source.favorite:
        target.favorite = True
    have = set(
        session.execute(
            select(CollectionImage.collection_id).where(CollectionImage.image_id == target.id)
        ).scalars()
    )
    for collection_id in session.execute(
        select(CollectionImage.collection_id).where(CollectionImage.image_id == source.id)
    ).scalars():
        if collection_id not in have:
            session.add(CollectionImage(collection_id=collection_id, image_id=target.id))
    session.flush()
    return added


def resolve_duplicates(
    session: Session,
    *,
    keep: int | None,
    trash_images: list[int],
    trash_paths: list[int],
    merge: bool = True,
) -> TrashResult:
    """Trash whole images (near-duplicates) and/or single paths (identical copies)."""
    ensure_enabled()
    now = dt.datetime.now(dt.UTC)
    result = TrashResult()
    keeper = session.get(Image, keep) if keep is not None else None
    if keep is not None and keeper is None:
        raise TrashError(f"image {keep} not found")
    if keeper is not None and keeper.id in trash_images:
        raise TrashError("the image to keep cannot also be deleted")

    for image_id in dict.fromkeys(trash_images):
        image = session.get(Image, image_id)
        if image is None:
            result.errors.append(f"image {image_id} not found")
            continue
        if keeper is not None and merge:
            result.merged_tags += merge_metadata(session, image, keeper)
        for row in [p for p in image.paths if p.flag == PathFlag.ok]:
            try:
                trash_path_row(session, row, now)
                result.trashed_paths += 1
            except (TrashError, OSError) as exc:
                result.errors.append(f"{row.path}: {exc}")
        result.trashed_images += int(_refresh_trashed_state(session, image, now))

    for path_id in dict.fromkeys(trash_paths):
        row = session.get(ImagePath, path_id)
        if row is None or row.flag != PathFlag.ok:
            result.errors.append(f"path {path_id} is not a live file")
            continue
        others = [p for p in row.image.paths if p.flag == PathFlag.ok and p.id != row.id]
        if not others:
            result.errors.append(f"{row.path} is the last copy; delete the image instead")
            continue
        try:
            trash_path_row(session, row, now)
            result.trashed_paths += 1
        except (TrashError, OSError) as exc:
            result.errors.append(f"{row.path}: {exc}")
    session.flush()
    return result


def restore_image(session: Session, image: Image) -> int:
    """Move every trashed file of an image back to where it was."""
    ensure_enabled()
    restored = 0
    for row in [p for p in image.paths if p.flag == PathFlag.trashed and p.trash_path]:
        src, dst = Path(row.trash_path), Path(row.path)
        if dst.exists():
            raise TrashError(f"cannot restore: {row.path} exists again")
        if not src.is_file():
            raise TrashError(f"{row.trash_path} is gone from the trash")
        _relative(dst)  # still inside the library
        _move(src, dst)
        row.flag = PathFlag.ok
        row.trash_path = None
        restored += 1
    _refresh_trashed_state(session, image, dt.datetime.now(dt.UTC))
    session.flush()
    return restored


def empty_trash(session: Session, image_ids: list[int] | None = None) -> dict:
    """Permanently delete trashed files (all, or only these images). Cannot be undone."""
    from .thumbs import drop_crop_cache, thumb_path

    ensure_enabled()
    stmt = select(ImagePath).where(ImagePath.flag == PathFlag.trashed)
    if image_ids:
        stmt = stmt.where(ImagePath.image_id.in_(image_ids))
    rows = session.execute(stmt).scalars().all()
    deleted_files = 0
    errors: list[str] = []
    touched: set[int] = set()
    for row in rows:
        if row.trash_path:
            target = Path(row.trash_path)
            try:
                rel = target.resolve(strict=False).relative_to(trash_root())
            except ValueError:
                errors.append(f"{row.trash_path} is not inside the trash folder; skipped")
                continue
            if rel.parts and target.is_file():
                try:
                    target.unlink()
                    deleted_files += 1
                except OSError as exc:
                    errors.append(f"{row.trash_path}: {exc}")
                    continue
        touched.add(row.image_id)
        session.delete(row)
    session.flush()

    removed_images = 0
    tag_ids: set[int] = set()
    for image_id in touched:
        image = session.get(Image, image_id)
        if image is None or image.paths:
            continue  # other copies of this content are still in the library
        tag_ids.update(
            session.execute(select(ImageTag.tag_id).where(ImageTag.image_id == image_id)).scalars()
        )
        for detection in image.detections:
            drop_crop_cache(int(detection.id))
        for size in (settings.thumb_size, settings.preview_size):
            thumb_path(image_id, size).unlink(missing_ok=True)
        session.delete(image)
        removed_images += 1
    session.flush()
    if tag_ids:
        tag_layer.refresh_tag_counts(session, tag_ids)
    _prune_empty_dirs(trash_root())
    return {"deleted_files": deleted_files, "removed_images": removed_images, "errors": errors}


def _prune_empty_dirs(root: Path) -> None:
    if not root.is_dir():
        return
    for current, _dirs, _files in sorted(os.walk(root), key=lambda t: -len(t[0])):
        path = Path(current)
        if path != root:
            with suppress(OSError):  # not empty
                path.rmdir()


def recommend_keep(images: list[Image]) -> int:
    """Best version: most pixels, then a lossless format, then bigger file, then oldest."""
    lossless = {"png", "webp", "bmp", "gif"}

    def score(img: Image):
        return (
            img.width * img.height,
            (img.format or "").lower() in lossless,
            img.size_bytes or 0,
            -(img.file_mtime or 0),
            -img.id,
        )

    return max(images, key=score).id
