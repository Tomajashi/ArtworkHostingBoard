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

from sqlalchemy import delete, select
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


def sidecar_of(path: Path | str) -> Path:
    """gallery-dl / downloader metadata written next to the file: ``<file>.<ext>.json``."""
    return Path(str(path) + ".json")


def _own_sidecars(path: Path) -> list[tuple[Path, bool]]:
    """Metadata files that belong to this artwork alone: ``(sidecar, full_name_style)``.

    Matches :func:`artist_rules.sidecar_path`: ``art.png.json`` always, ``art.json`` only
    when no other image called ``art.*`` sits in the same folder (it would be theirs too).
    """
    from .hashing import SUPPORTED_EXTENSIONS

    out: list[tuple[Path, bool]] = []
    if sidecar_of(path).is_file():
        out.append((sidecar_of(path), True))
    stem = path.with_suffix(".json")
    if stem.is_file():
        others = {e for ext in SUPPORTED_EXTENSIONS for e in (ext, ext.upper())}
        others -= {path.suffix.lower(), path.suffix.upper(), path.suffix}
        if not any(path.with_suffix(ext).is_file() for ext in others):
            out.append((stem, False))
    return out


def _move_sidecars(sidecars: list[tuple[Path, bool]], artwork: Path) -> None:
    """Follow the artwork to its new path; a sidecar left behind never undoes the move."""
    for sidecar, full_name_style in sidecars:
        target = sidecar_of(artwork) if full_name_style else artwork.with_suffix(".json")
        if not target.exists():
            with suppress(OSError):
                _move(sidecar, target)


def trash_path_row(session: Session, row: ImagePath, now: dt.datetime) -> None:
    """Move one file (and its ``.json`` sidecar) into the trash; remember where it went."""
    src = Path(row.path)
    rel = _relative(src)
    if not src.is_file():
        raise TrashError(f"{row.path} no longer exists")
    dst = trash_root() / rel
    if dst.exists():  # the same name was trashed before
        dst = dst.with_name(f"{dst.stem}.{row.id}{dst.suffix}")
    sidecars = _own_sidecars(src)
    _move(src, dst)
    _move_sidecars(sidecars, dst)
    row.flag = PathFlag.trashed
    row.trash_path = dst.as_posix()
    row.error = None
    row.last_seen_at = now


def _refresh_trashed_state(session: Session, image: Image, now: dt.datetime) -> bool:
    """An image is trashed once none of its paths is still in the library."""
    live = any(p.flag == PathFlag.ok for p in image.paths)
    if not live and image.trashed_at is None:
        image.trashed_at = now
        _drop_queued_jobs(session, [image.id])  # its files are gone: tagging would only fail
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
        sidecars = _own_sidecars(src)
        _move(src, dst)
        _move_sidecars(sidecars, dst)
        row.flag = PathFlag.ok
        row.trash_path = None
        restored += 1
    _refresh_trashed_state(session, image, dt.datetime.now(dt.UTC))
    if restored:
        _queue_unfinished(session, image)
    session.flush()
    return restored


def empty_trash(
    session: Session, image_ids: list[int] | None = None, *, drop_dead_paths: bool = False
) -> dict:
    """Permanently delete trashed files (all, or only these images). Cannot be undone.

    ``drop_dead_paths`` also forgets paths of those images that are already gone from the
    NAS (missing / unreadable), so the artwork itself can be removed from the database.
    """
    from ..ml.cluster import recompute_centroid
    from ..models import Detection
    from .thumbs import drop_crop_cache, thumb_path

    ensure_enabled()
    touched: set[int] = set()
    if image_ids and drop_dead_paths:
        touched.update(image_ids)
        for dead in session.execute(
            select(ImagePath).where(
                ImagePath.image_id.in_(image_ids),
                ImagePath.flag.in_([PathFlag.missing, PathFlag.corrupt, PathFlag.too_large]),
            )
        ).scalars():
            session.delete(dead)
        session.flush()
    stmt = select(ImagePath).where(ImagePath.flag == PathFlag.trashed)
    if image_ids:
        stmt = stmt.where(ImagePath.image_id.in_(image_ids))
    rows = session.execute(stmt).scalars().all()
    deleted_files = 0
    errors: list[str] = []
    for row in rows:
        if row.trash_path:
            target = Path(row.trash_path)
            try:
                rel = target.resolve(strict=False).relative_to(trash_root())
            except ValueError:
                errors.append(f"{row.trash_path} is not inside the trash folder; skipped")
                continue
            if rel.parts and target.is_file():
                sidecars = _own_sidecars(target)
                try:
                    target.unlink()
                    deleted_files += 1
                except OSError as exc:
                    errors.append(f"{row.trash_path}: {exc}")
                    continue
                for sidecar, _kind in sidecars:
                    with suppress(OSError):
                        sidecar.unlink(missing_ok=True)
        touched.add(row.image_id)
        session.delete(row)
    session.flush()

    removed: list[int] = []
    tag_ids: set[int] = set()
    cluster_ids: set[int] = set()
    for image_id in touched:
        image = session.get(Image, image_id)
        if image is None:
            continue
        session.expire(image, ["paths"])
        if image.paths:
            continue  # other copies of this content are still in the library
        cluster_ids.update(
            session.execute(
                select(Detection.cluster_id).where(
                    Detection.image_id == image_id, Detection.cluster_id.isnot(None)
                )
            ).scalars()
        )
        tag_ids.update(
            session.execute(select(ImageTag.tag_id).where(ImageTag.image_id == image_id)).scalars()
        )
        for detection in image.detections:
            drop_crop_cache(int(detection.id))
        for size in (settings.thumb_size, settings.preview_size):
            thumb_path(image_id, size).unlink(missing_ok=True)
        session.delete(image)
        removed.append(image_id)
    session.flush()
    _drop_queued_jobs(session, removed)
    if tag_ids:
        tag_layer.refresh_tag_counts(session, tag_ids)
    # the deleted images' crops have left their clusters: refresh size and centroid
    for cluster_id in sorted(cluster_ids):
        recompute_centroid(session, cluster_id, commit=False)
    _prune_empty_dirs(trash_root())
    return {"deleted_files": deleted_files, "removed_images": len(removed), "errors": errors}


def _queue_unfinished(session: Session, image: Image) -> None:
    """A restored image picks up the tagging/detection it missed while in the trash."""
    from ..enums import JobType
    from . import queue

    for job_type, done in ((JobType.tag, image.tagged_at), (JobType.detect, image.detected_at)):
        if done is None:
            queue.enqueue(
                session,
                job_type,
                {"image_id": image.id},
                dedupe_key=f"{job_type.value}:{image.id}",
                priority=30,
            )


def _drop_queued_jobs(session: Session, image_ids: list[int]) -> None:
    """Queued tag/detect/embed work for deleted images would only fail: drop it."""
    from ..enums import JobStatus, JobType
    from ..models import Job

    stages = (JobType.tag.value, JobType.detect.value, JobType.embed.value)
    keys = [f"{stage}:{image_id}" for image_id in image_ids for stage in stages]
    for start in range(0, len(keys), 900):
        session.execute(
            delete(Job).where(
                Job.dedupe_key.in_(keys[start : start + 900]),
                Job.status.in_([JobStatus.pending, JobStatus.paused]),
            )
        )


def delete_images(session: Session, image_ids: list[int], *, permanent: bool) -> dict:
    """Delete artwork from the NAS: every copy of each image leaves its library folder.

    Without ``permanent`` the files go to the trash folder on the share (restorable from
    the Trash tab). With it they are erased from the NAS straight away and the artwork is
    removed from the database.
    """
    ensure_enabled()
    now = dt.datetime.now(dt.UTC)
    ids = list(dict.fromkeys(int(i) for i in image_ids))
    out: dict = {
        "requested": len(ids),
        "trashed_files": 0,
        "trashed_images": 0,
        "deleted_files": 0,
        "removed_images": 0,
        "errors": [],
    }
    found: list[int] = []
    for image_id in ids:
        image = session.get(Image, image_id)
        if image is None:
            out["errors"].append(f"image {image_id} not found")
            continue
        found.append(image_id)
        for row in [p for p in image.paths if p.flag == PathFlag.ok]:
            try:
                trash_path_row(session, row, now)
                out["trashed_files"] += 1
            except (TrashError, OSError) as exc:
                out["errors"].append(f"{row.path}: {exc}")
        out["trashed_images"] += int(_refresh_trashed_state(session, image, now))
    session.flush()
    if permanent and found:
        purged = empty_trash(session, found, drop_dead_paths=True)
        out["deleted_files"] = purged["deleted_files"]
        out["removed_images"] = purged["removed_images"]
        out["errors"] += purged["errors"]
    return out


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
