"""Library scanner.

Identity is the content hash, never the path, so renames/moves preserve tags.
Rescans compare (size, mtime) first and only re-hash when those differ.
Missing files are soft-flagged; nothing is ever deleted from the DB silently.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..enums import JobType, PathFlag
from ..models import Image, ImagePath, Job
from ..settings import settings
from . import queue
from .hashing import ImageReadError, is_supported, probe

log = logging.getLogger(__name__)

BATCH = 500


@dataclass(slots=True)
class ScanStats:
    walked: int = 0
    new_images: int = 0
    moved: int = 0
    unchanged: int = 0
    rehashed: int = 0
    unreadable: int = 0
    missing: int = 0
    errors: list[str] = field(default_factory=list)


def iter_files(root: Path) -> Iterator[Path]:
    """Depth-first walk that never materialises the whole tree in memory."""
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False) and is_supported(
                            Path(entry.name)
                        ):
                            yield Path(entry.path)
                    except OSError:
                        continue
        except OSError as exc:
            log.warning("cannot read directory %s: %s", current, exc)


def _known_paths(session: Session, paths: list[str]) -> dict[str, tuple[int, float, int, int]]:
    """path -> (image_id, mtime, size, path_id) for the given batch."""
    rows = session.execute(
        select(
            ImagePath.path, ImagePath.image_id, ImagePath.mtime, ImagePath.size_bytes, ImagePath.id
        ).where(ImagePath.path.in_(paths))
    ).all()
    return {r[0]: (r[1], r[2], r[3], r[4]) for r in rows}


def _known_hashes(session: Session, hashes: list[str]) -> dict[str, int]:
    rows = session.execute(select(Image.sha256, Image.id).where(Image.sha256.in_(hashes))).all()
    return {r[0]: r[1] for r in rows}


def _attach_path(
    session: Session, image_id: int, path: str, mtime: float, size: int, now: dt.datetime
) -> None:
    existing = session.execute(select(ImagePath).where(ImagePath.path == path)).scalar_one_or_none()
    if existing:
        existing.image_id = image_id
        existing.mtime = mtime
        existing.size_bytes = size
        existing.flag = PathFlag.ok
        existing.last_seen_at = now
        existing.error = None
    else:
        session.add(
            ImagePath(
                image_id=image_id,
                path=path,
                mtime=mtime,
                size_bytes=size,
                flag=PathFlag.ok,
                first_seen_at=now,
                last_seen_at=now,
            )
        )


def _queue_work(session: Session, image_id: int) -> None:
    queue.enqueue(
        session, JobType.tag, {"image_id": image_id}, dedupe_key=f"tag:{image_id}", priority=40
    )
    queue.enqueue(
        session,
        JobType.detect,
        {"image_id": image_id},
        dedupe_key=f"detect:{image_id}",
        priority=30,
    )


def scan(
    session: Session,
    *,
    root: Path | None = None,
    job: Job | None = None,
    progress_cb=None,
) -> ScanStats:
    root = root or settings.library_path
    now = dt.datetime.now(dt.UTC)
    stats = ScanStats()
    buffer: list[tuple[Path, os.stat_result]] = []

    def flush() -> None:
        if not buffer:
            return
        _process_batch(session, buffer, now, stats)
        session.commit()
        buffer.clear()
        if job is not None:
            queue.set_progress(session, job, stats.walked, -1)
            session.commit()
        if progress_cb:
            progress_cb(stats)

    for path in iter_files(root):
        try:
            st = path.stat()
        except OSError:
            stats.unreadable += 1
            continue
        buffer.append((path, st))
        stats.walked += 1
        if len(buffer) >= BATCH:
            flush()
    flush()

    # Anything not seen during this scan is gone (moved off the mount, deleted, renamed).
    stats.missing = session.execute(
        update(ImagePath)
        .where(ImagePath.last_seen_at < now, ImagePath.flag == PathFlag.ok)
        .values(flag=PathFlag.missing)
    ).rowcount
    session.commit()
    return stats


def _process_batch(
    session: Session,
    batch: list[tuple[Path, os.stat_result]],
    now: dt.datetime,
    stats: ScanStats,
) -> None:
    paths = [str(p) for p, _ in batch]
    known = _known_paths(session, paths)

    # Fast path: unchanged files only need a last_seen bump.
    stale: list[tuple[Path, os.stat_result]] = []
    for path, st in batch:
        key = str(path)
        hit = known.get(key)
        if hit and abs(hit[1] - st.st_mtime) < 1e-3 and hit[2] == st.st_size:
            stats.unchanged += 1
            session.execute(
                update(ImagePath)
                .where(ImagePath.id == hit[3])
                .values(last_seen_at=now, flag=PathFlag.ok)
            )
        else:
            stale.append((path, st))
    if not stale:
        return
    stats.rehashed += len(stale)

    hashed: list[tuple[Path, os.stat_result, object]] = []
    for path, st in stale:
        try:
            p = probe(path)
        except ImageReadError as exc:
            stats.unreadable += 1
            stats.errors.append(f"{path}: {exc}")
            key = str(path)
            if key in known:
                session.execute(
                    update(ImagePath)
                    .where(ImagePath.id == known[key][3])
                    .values(flag=PathFlag.corrupt, error=str(exc)[:500], last_seen_at=now)
                )
            continue
        except Exception as exc:  # pragma: no cover - defensive
            stats.unreadable += 1
            stats.errors.append(f"{path}: {exc}")
            continue
        hashed.append((path, st, p))

    by_hash = _known_hashes(session, [h[2].sha256 for h in hashed])  # type: ignore[attr-defined]

    for path, st, p in hashed:
        key = str(path)
        sha: str = p.sha256  # type: ignore[attr-defined]
        image_id = by_hash.get(sha)
        if image_id is None:
            image = Image(
                sha256=sha,
                phash=p.phash,  # type: ignore[attr-defined]
                phash_int=p.phash_int,  # type: ignore[attr-defined]
                width=p.width,  # type: ignore[attr-defined]
                height=p.height,  # type: ignore[attr-defined]
                format=p.fmt,  # type: ignore[attr-defined]
                has_alpha=p.has_alpha,  # type: ignore[attr-defined]
                size_bytes=p.size_bytes,  # type: ignore[attr-defined]
            )
            session.add(image)
            session.flush()
            image_id = image.id
            by_hash[sha] = image_id
            stats.new_images += 1
            _queue_work(session, image_id)
        else:
            stats.moved += 1

        _attach_path(session, image_id, key, st.st_mtime, st.st_size, now)


def enqueue_missing_work(
    session: Session,
    stages: tuple[str, ...] = ("tag", "detect", "embed"),
    limit: int | None = None,
) -> int:
    """Queue work for images a stage has never produced results for."""
    count = 0
    stage_map = {
        "tag": (Image.tag_model, JobType.tag),
        "detect": (Image.detect_model, JobType.detect),
    }
    for stage in stages:
        if stage == "embed":
            stmt = (
                select(Image.id)
                .where(Image.has_embedding.is_(False), Image.person_count > 0)
                .order_by(Image.id)
            )
        else:
            col, job_type = stage_map[stage]
            stmt = select(Image.id).where(col.is_(None)).order_by(Image.id)
        if limit:
            stmt = stmt.limit(limit)
        for image_id in session.execute(stmt).scalars():
            jt = JobType.embed if stage == "embed" else stage_map[stage][1]
            if queue.enqueue(
                session, jt, {"image_id": int(image_id)}, dedupe_key=f"{stage}:{image_id}"
            ):
                count += 1
        session.commit()
    return count
