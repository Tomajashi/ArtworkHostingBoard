"""Optional export: a folder tree of links, one folder per character (and/or artist).

The library itself is never touched (spec section 1). This is the escape hatch for people
who still want folders: a writable ``/export`` mount that mirrors the DB.

Link strategy, in order:

1. **hardlink** - no extra space; only possible when /export and the library are on the
   same filesystem *and* the library mount is writable at the inode level (bind mounts of
   one dataset). Read-only and network mounts usually refuse, which is fine.
2. **symlink** - pointing at ``EXPORT_SYMLINK_ROOT`` + the library-relative path, i.e. the
   path the files have *on the NAS*, so links open from SMB/NFS clients and the host, not
   only inside this container. Without that setting the container path is used.
3. **copy** - only with ``EXPORT_ALLOW_COPY=true``; never silently duplicate a library.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from ..enums import TagCategory, TagStatus
from ..models import Image, ImageTag, Tag
from ..settings import settings

log = logging.getLogger(__name__)

UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
MAX_SEGMENT = 80
FOLDERS = {"character": "characters", "artist": "artists", "series": "series"}


@dataclass
class ExportResult:
    linked: int = 0
    hardlinks: int = 0
    symlinks: int = 0
    copies: int = 0
    existing: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "linked": self.linked,
            "hardlinks": self.hardlinks,
            "symlinks": self.symlinks,
            "copies": self.copies,
            "existing": self.existing,
            "skipped": self.skipped,
            "errors": self.errors[:20],
        }


def safe_segment(value: str) -> str:
    text = UNSAFE.sub("_", value).strip(" .")
    return (text or "unnamed")[:MAX_SEGMENT]


def export_root() -> Path:
    if not settings.export_path:
        raise ValueError("export is disabled: set EXPORT_PATH to a writable directory")
    root = Path(settings.export_path)
    root.mkdir(parents=True, exist_ok=True)
    if not os.access(root, os.W_OK):
        raise ValueError(f"EXPORT_PATH {root} is not writable by this container user")
    return root


def symlink_target(src: Path) -> str:
    """Where a symlink should point so it resolves outside the container too."""
    if not settings.export_symlink_root:
        return str(src)
    try:
        rel = src.resolve(strict=False).relative_to(settings.library_path.resolve())
    except ValueError:
        return str(src)
    return str(PurePosixPath(settings.export_symlink_root) / PurePosixPath(*rel.parts))


def link(src: Path, dst: Path, result: ExportResult) -> None:
    if dst.exists() or dst.is_symlink():
        try:
            if dst.is_symlink() and os.readlink(dst) == symlink_target(src):
                result.existing += 1
                return
            if not dst.is_symlink() and dst.stat().st_size == src.stat().st_size:
                result.existing += 1
                return
            dst.unlink()
        except OSError as exc:
            result.errors.append(f"{dst}: {exc}")
            return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        result.linked += 1
        result.hardlinks += 1
        return
    except OSError:
        pass
    try:
        dst.symlink_to(symlink_target(src))
        result.linked += 1
        result.symlinks += 1
        return
    except OSError as exc:
        if not settings.export_allow_copy:
            result.errors.append(f"{dst}: cannot hardlink or symlink ({exc})")
            return
    try:
        shutil.copy2(src, dst)
        result.linked += 1
        result.copies += 1
    except OSError as exc:
        result.errors.append(f"{dst}: {exc}")


def unique_name(dst_dir: Path, name: str, image_id: int, ext: str) -> Path:
    """Collisions across artists are common (``image.png``), so the id is always appended."""
    return dst_dir / f"{name}-{image_id}{ext}"


def tags_for(session: Session, image_id: int, categories: tuple[TagCategory, ...]) -> list[Tag]:
    return list(
        session.execute(
            select(Tag)
            .join(ImageTag, ImageTag.tag_id == Tag.id)
            .where(
                ImageTag.image_id == image_id,
                Tag.category.in_(categories),
                ImageTag.status == TagStatus.confirmed,
            )
            .order_by(Tag.name)
        ).scalars()
    )


def build_link_tree(
    session: Session,
    *,
    by: tuple[str, ...] = ("character",),
    job=None,
    limit: int | None = None,
    include_unsorted: bool = True,
    commit_every: int = 200,
) -> dict[str, Any]:
    from . import queue

    root = export_root()
    result = ExportResult()
    categories = tuple(TagCategory(c) for c in by if c in FOLDERS)
    if not categories:
        raise ValueError(f"export 'by' must be some of {', '.join(FOLDERS)}")

    total = session.execute(select(func.count()).select_from(Image)).scalar_one()

    processed = 0
    last_id = 0
    remaining = limit
    while remaining is None or remaining > 0:
        chunk_limit = min(500, remaining) if remaining is not None else 500
        batch = list(
            session.scalars(
                select(Image)
                .options(selectinload(Image.paths))
                .where(Image.id > last_id)
                .order_by(Image.id)
                .limit(chunk_limit)
            ).all()
        )
        if not batch:
            break
        last_id = batch[-1].id
        if remaining is not None:
            remaining -= len(batch)
        _export_batch(session, batch, categories, root, include_unsorted, result)
        processed += len(batch)
        session.commit()
        if job is not None:
            queue.set_progress(session, job, processed, total)
            session.commit()
        session.expunge_all()

    session.commit()
    if result.errors:
        log.warning("export hit %d problems: %s", len(result.errors), result.errors[:5])
    return result.as_dict()


def _export_batch(
    session: Session,
    images: list[Image],
    categories: tuple[TagCategory, ...],
    root: Path,
    include_unsorted: bool,
    result: ExportResult,
) -> None:
    image_ids = [img.id for img in images]
    tags_by_image: dict[int, list[Tag]] = {iid: [] for iid in image_ids}
    for iid, tag in session.execute(
        select(ImageTag.image_id, Tag)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(
            ImageTag.image_id.in_(image_ids),
            ImageTag.status == TagStatus.confirmed,
            Tag.category.in_(categories),
        )
        .order_by(Tag.name)
    ).all():
        tags_by_image[int(iid)].append(tag)

    for image in images:
        raw = image.best_path
        src = Path(raw) if raw else None
        if src is None or not src.is_file():
            result.skipped += 1
            continue
        name = safe_segment(src.stem)
        ext = src.suffix[:12] or ".img"
        placed = False
        for tag in tags_by_image.get(image.id, ()):
            folder = root / FOLDERS[tag.category.value] / safe_segment(tag.name)
            link(src, unique_name(folder, name, image.id, ext), result)
            placed = True
        if not placed and include_unsorted:
            link(src, unique_name(root / "unsorted", name, image.id, ext), result)


def export_library(
    session: Session,
    *,
    sidecars: bool = False,
    by: tuple[str, ...] = ("character",),
    limit: int | None = None,
    job=None,
) -> dict[str, Any]:
    """Entry point used by the export job: link tree, plus optional tag sidecars."""
    out: dict[str, Any] = {"links": build_link_tree(session, by=by, job=job, limit=limit)}
    if sidecars:
        out["sidecars"] = write_sidecars(session, export_root() / "_tags", limit=limit)
    return out


def write_sidecars(session: Session, out_dir: Path, *, limit: int | None = None) -> dict[str, int]:
    """One ``<id>.json`` per image with its confirmed tags (inside the export root only)."""
    root = export_root().resolve()
    out_dir = out_dir.resolve()
    if root != out_dir and root not in out_dir.parents:
        raise ValueError("sidecars must be written inside EXPORT_PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    last_id = 0
    remaining = limit
    written = 0
    while remaining is None or remaining > 0:
        chunk_limit = min(500, remaining) if remaining is not None else 500
        images = list(
            session.scalars(
                select(Image)
                .options(selectinload(Image.paths))
                .where(Image.id > last_id)
                .order_by(Image.id)
                .limit(chunk_limit)
            ).all()
        )
        if not images:
            break
        last_id = images[-1].id
        if remaining is not None:
            remaining -= len(images)
        image_ids = [img.id for img in images]
        tags_by_image: dict[int, list[dict[str, str]]] = {iid: [] for iid in image_ids}
        for iid, tag_name, category in session.execute(
            select(ImageTag.image_id, Tag.name, Tag.category)
            .join(Tag, Tag.id == ImageTag.tag_id)
            .where(ImageTag.image_id.in_(image_ids), ImageTag.status == TagStatus.confirmed)
            .order_by(Tag.category, Tag.name)
        ).all():
            tags_by_image[int(iid)].append({"name": tag_name, "category": category.value})
        for image in images:
            payload = {
                "id": image.id,
                "path": image.best_path,
                "sha256": image.sha256,
                "rating": image.rating,
                "tags": tags_by_image.get(image.id, []),
            }
            target = out_dir / f"{image.id % 1000:03d}" / f"{image.id}.json"
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                written += 1
            except OSError as exc:
                log.warning("sidecar write failed for image %d: %s", image.id, exc)
        session.commit()
        session.expunge_all()
    return {"written": written}
