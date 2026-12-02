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
from .series import transfer_membership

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


def library_roots() -> list[Path]:
    """The art library and, when mounted, the video library; deepest first."""
    from .video import videos_enabled

    roots = [library_root()]
    if videos_enabled():
        roots.append(settings.video_path.resolve())
    return sorted(set(roots), key=lambda r: len(r.parts), reverse=True)


def trash_root(root: Path | None = None) -> Path:
    """Each library keeps its own trash folder, so a move never leaves its share."""
    return (root or library_root()) / settings.trash_dir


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


def _root_of(path: Path) -> tuple[Path, Path]:
    """(library root, relative path), refusing anything outside the libraries or in a trash."""
    resolved = path.resolve(strict=False)
    for root in library_roots():
        try:
            rel = resolved.relative_to(root)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] == settings.trash_dir:
            raise TrashError(f"{path} is already in the trash")
        return root, rel
    raise TrashError(f"{path} is outside the library")


def _relative(path: Path) -> Path:
    return _root_of(path)[1]


def _move(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)  # same share: an atomic rename, no data copied
    except OSError:
        shutil.move(str(src), str(dst))


def sidecar_of(path: Path | str) -> Path:
    """gallery-dl / downloader metadata written next to the file: ``<file>.<ext>.json``."""
    return Path(str(path) + ".json")


# files that travel with a video: subtitles (ep01.ass, ep01.en.srt) and media-center info
COMPANION_EXTENSIONS = frozenset({".ass", ".ssa", ".srt", ".vtt", ".sub", ".idx", ".sup", ".nfo"})


def _own_sidecars(path: Path) -> list[tuple[Path, str]]:
    """Files that belong to this artwork alone: ``(file, its name after the artwork's stem)``.

    Matches :func:`artist_rules.sidecar_path`: ``art.png.json`` always; ``art.json``, and
    for videos subtitles and ``.nfo`` (``ep01.en.ass``), only when no other picture or video
    called ``art.*`` / ``ep01.*`` sits in the same folder (they would be its files too).
    """
    from .hashing import SUPPORTED_EXTENSIONS
    from .video import VIDEO_EXTENSIONS, is_video

    stem = path.stem
    out: list[tuple[Path, str]] = []
    if sidecar_of(path).is_file():
        out.append((sidecar_of(path), path.suffix + ".json"))
    others = {e for ext in SUPPORTED_EXTENSIONS | VIDEO_EXTENSIONS for e in (ext, ext.upper())}
    others -= {path.suffix.lower(), path.suffix.upper(), path.suffix}
    if any(path.with_suffix(ext).is_file() for ext in others):
        return out  # shared name: the rest belongs to both
    if path.with_suffix(".json").is_file():
        out.append((path.with_suffix(".json"), ".json"))
    if is_video(path):
        with suppress(OSError):
            for entry in path.parent.iterdir():
                if (
                    entry.name.startswith(stem + ".")
                    and entry.suffix.lower() in COMPANION_EXTENSIONS
                    and entry.is_file()
                ):
                    out.append((entry, entry.name[len(stem) :]))
    return out


def _move_sidecars(sidecars: list[tuple[Path, str]], artwork: Path) -> None:
    """Follow the artwork to its new path; a sidecar left behind never undoes the move."""
    for sidecar, tail in sidecars:
        target = artwork.parent / (artwork.stem + tail)
        if not target.exists():
            with suppress(OSError):
                _move(sidecar, target)


def trash_path_row(session: Session, row: ImagePath, now: dt.datetime) -> None:
    """Move one file (and its sidecars) into its library's trash; remember where it went."""
    src = Path(row.path)
    root, rel = _root_of(src)
    if not src.is_file():
        raise TrashError(f"{row.path} no longer exists")
    if not os.access(root, os.W_OK):
        hint = "VIDEO_MODE=rw" if root == settings.video_path.resolve() else "LIBRARY_MODE=rw"
        raise TrashError(f"{root} is mounted read-only; set {hint} and recreate the containers")
    dst = trash_root(root) / rel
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
    live_paths = [p.path for p in image.paths if p.flag == PathFlag.ok]
    image.primary_path = min(live_paths) if live_paths else None
    if not live_paths and image.trashed_at is None:
        image.trashed_at = now
        _drop_queued_jobs(session, [image.id])  # its files are gone: tagging would only fail
        return True
    if live_paths:
        image.trashed_at = None
    return False


def merge_metadata(session: Session, source: Image, target: Image) -> int:
    """Keep what a human added to the copy being deleted: tags, favourite, collections and
    its page in a series."""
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
    transfer_membership(session, source.id, target.id)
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


def forget_resolved_group(session: Session, keep: int) -> None:
    """After a resolve: a kept version with nothing left to compare it with leaves its group."""
    from sqlalchemy import func

    keeper = session.get(Image, keep)
    if keeper is None or not keeper.dup_group:
        return
    remaining = session.execute(
        select(func.count())
        .select_from(Image)
        .where(Image.dup_group == keeper.dup_group, Image.trashed_at.is_(None))
    ).scalar_one()
    if remaining <= 1:
        keeper.dup_group = None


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
    trash_roots = [trash_root(root) for root in library_roots()]
    deleted_files = 0
    errors: list[str] = []
    for row in rows:
        if row.trash_path:
            target = Path(row.trash_path)
            resolved = target.resolve(strict=False)
            inside = [t for t in trash_roots if resolved.is_relative_to(t) and resolved != t]
            if not inside:
                errors.append(f"{row.trash_path} is not inside a trash folder; skipped")
                continue
            if target.is_file():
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
    for folder in trash_roots:
        _prune_empty_dirs(folder)
    return {"deleted_files": deleted_files, "removed_images": len(removed), "errors": errors}


def _queue_unfinished(session: Session, image: Image) -> None:
    """A restored image picks up the tagging/detection it missed while in the trash."""
    from ..enums import JobType
    from . import queue

    # the tag stage also finds people; a separate detect job only when tagging is done
    if image.tagged_at is None:
        job_type = JobType.tag
    elif image.detected_at is None:
        job_type = JobType.detect
    else:
        return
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
