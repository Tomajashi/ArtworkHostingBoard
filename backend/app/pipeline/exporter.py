"""Optional export: a folder tree of links, one folder per character.

The library itself is never touched (spec section 1). This is the escape hatch for people
who still want folders: a writable ``/export`` mount that mirrors the DB using hardlinks
(same filesystem) or symlinks (different filesystem). Re-running is cheap and idempotent.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..enums import TagCategory, TagStatus
from ..models import Image, ImageTag, Tag
from ..settings import settings

log = logging.getLogger(__name__)

UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
MAX_SEGMENT = 80


@dataclass
class ExportResult:
    linked: int = 0
    existing: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "linked": self.linked,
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
    return root


def link(src: Path, dst: Path, result: ExportResult) -> None:
    """Hardlink when possible (no extra space), symlink otherwise, copy as a last resort."""
    if dst.exists() or dst.is_symlink():
        try:
            if dst.stat().st_size == src.stat().st_size:
                result.existing += 1
                return
            dst.unlink()
        except OSError as exc:
            result.errors.append(f"{dst}: {exc}")
            return
    try:
        os.link(src, dst)
        result.linked += 1
        return
    except OSError:
        pass
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
        result.linked += 1
        return
    except OSError:
        pass
    try:
        shutil.copy2(src, dst)
        result.linked += 1
    except OSError as exc:
        result.errors.append(f"{dst}: {exc}")


def unique_name(dst_dir: Path, name: str, image_id: int, ext: str) -> Path:
    """Collisions across artists are common (``image.png``), so disambiguate with the id."""
    candidate = dst_dir / f"{name}{ext}"
    if not candidate.exists():
        return candidate
    return dst_dir / f"{name}-{image_id}{ext}"


def character_tags_for(session: Session, image_id: int) -> list[Tag]:
    return list(
        session.execute(
            select(Tag)
            .join(ImageTag, ImageTag.tag_id == Tag.id)
            .where(
                ImageTag.image_id == image_id,
                Tag.category == TagCategory.character,
                ImageTag.status != TagStatus.rejected,
            )
            .order_by(Tag.name)
        ).scalars()
    )


def build_link_tree(
    session: Session,
    *,
    job=None,
    limit: int | None = None,
    include_unsorted: bool = True,
    commit_every: int = 200,
) -> dict[str, Any]:
    from . import queue

    root = export_root()
    result = ExportResult()

    stmt = select(Image.id).order_by(Image.id)
    if limit:
        stmt = stmt.limit(limit)

    for index, image_id in enumerate(session.execute(stmt).scalars(), start=1):
        image = session.get(Image, image_id)
        if image is None:
            continue
        raw = image.best_path
        if not raw:
            result.skipped += 1
            continue
        src = Path(raw)
        if not src.is_file():
            result.skipped += 1
            continue

        tags = character_tags_for(session, int(image_id))
        name = safe_segment(src.stem)
        ext = src.suffix[:12] or ".img"
        if tags:
            for tag in tags:
                folder = root / "characters" / safe_segment(tag.name)
                folder.mkdir(parents=True, exist_ok=True)
                link(src, unique_name(folder, name, int(image_id), ext), result)
        elif include_unsorted:
            folder = root / "unsorted"
            folder.mkdir(parents=True, exist_ok=True)
            link(src, unique_name(folder, name, int(image_id), ext), result)

        if index % commit_every == 0:
            session.commit()
            if job is not None:
                total = session.execute(select(func.count()).select_from(Image)).scalar_one()
                queue.set_progress(session, job, index, total)

    session.commit()
    if result.errors:
        log.warning("export hit %d problems: %s", len(result.errors), result.errors[:5])
    return result.as_dict()


def export_library(
    session: Session,
    *,
    sidecar_dir: str | None = None,
    webp: bool = False,
    limit: int | None = None,
    job=None,
) -> dict[str, Any]:
    """Entry point used by the export job: link tree, plus optional sidecar text files."""
    out = {"links": build_link_tree(session, job=job, limit=limit)}
    if sidecar_dir:
        out["sidecars"] = write_sidecars(session, Path(sidecar_dir), limit=limit)
    if webp:
        out["webp"] = {"skipped": "webp conversion is not implemented in this build"}
    return out


def write_sidecars(session: Session, out_dir: Path, *, limit: int | None = None) -> dict[str, int]:
    """One ``<name>.tags.txt`` per image in a writable directory (hydrus-compatible-ish)."""
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    stmt = select(Image.id).order_by(Image.id)
    if limit:
        stmt = stmt.limit(limit)
    written = 0
    for image_id in session.execute(stmt).scalars():
        image = session.get(Image, image_id)
        if image is None:
            continue
        rows = session.execute(
            select(Tag.name, Tag.category)
            .join(ImageTag, ImageTag.tag_id == Tag.id)
            .where(ImageTag.image_id == image.id, ImageTag.status != TagStatus.rejected)
            .order_by(Tag.category, Tag.name)
        ).all()
        payload = {
            "path": image.best_path,
            "sha256": image.sha256,
            "rating": image.rating,
            "tags": [
                {"name": n, "category": c.value if hasattr(c, "value") else c} for n, c in rows
            ],
        }
        target = out_dir / safe_segment(Path(image.best_path or str(image_id)).stem) / "tags.json"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            written += 1
        except OSError as exc:
            log.warning("sidecar write failed for image %d: %s", image.id, exc)
    session.commit()
    return {"written": written}
