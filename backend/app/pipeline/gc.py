"""Cache garbage collection for /data/thumbs, /data/crops, /data/cache, and stale DB rows.

Never touches live library files, ``library.json``/``library.secret``, ``/data/tls``, or
protected runtime state (``session.key``, ``worker.heartbeat``).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from sqlalchemy import delete, exists, func, select
from sqlalchemy.orm import Session

from .. import native
from ..enums import ClusterState, JobStatus, PathFlag
from ..models import Cluster, Detection, Image, ImagePath, Job, SettingKV
from ..settings import settings
from . import queue
from .thumbs import ALLOWED_CROP_SIZES

GC_LAST_KEY = "gc_last"
TEMP_MAX_AGE_SECONDS = 3600
PROTECTED_CACHE_FILES = frozenset({"session.key", "worker.heartbeat"})

_THUMB_RE = re.compile(r"^(\d+)_(\d+)\.jpg$")
_CROP_RE = re.compile(r"^(\d+)_(\d+)_(\d+)\.jpg$")
_LEGACY_CROP_RE = re.compile(r"^(\d+)_(\d+)\.jpg$")


@dataclasses.dataclass
class GCStats:
    """Summary of one cache garbage-collection pass."""

    thumbs_removed: int = 0
    previews_evicted: int = 0
    crops_removed: int = 0
    temp_removed: int = 0
    empty_dirs_removed: int = 0
    bytes_freed: int = 0
    empty_clusters_removed: int = 0
    jobs_pruned: int = 0
    thumbs_bytes: int = 0
    crops_bytes: int = 0
    cache_bytes: int = 0

    def to_dict(self) -> dict[str, int]:
        return dataclasses.asdict(self)


def _as_utc(ts: dt.datetime | None) -> dt.datetime | None:
    if ts is None:
        return None
    return ts.replace(tzinfo=dt.UTC) if ts.tzinfo is None else ts


def _is_stale_temp(name: str, mtime: float, now_ts: float) -> bool:
    if name in PROTECTED_CACHE_FILES:
        return False
    if not (name.endswith(".tmp") or name.endswith(".part")):
        return False
    return (now_ts - mtime) >= TEMP_MAX_AGE_SECONDS


def _iter_files(root: Path) -> Iterator[Path]:
    if not root.is_dir():
        return
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in filenames:
            yield base / name


def _remove_file(
    path: Path,
    size: int,
    *,
    dry_run: bool,
    removed_paths: set[Path],
) -> int:
    if dry_run:
        removed_paths.add(path)
        return size
    try:
        path.unlink()
    except FileNotFoundError:
        return 0
    except OSError:
        return 0
    removed_paths.add(path)
    return size


def _prune_empty_subdirs(
    root: Path,
    *,
    dry_run: bool,
    removed_paths: set[Path],
) -> int:
    if not root.is_dir():
        return 0
    removed = 0
    removed_dirs: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        current = Path(dirpath)
        if current == root:
            continue
        remaining_files = [f for f in filenames if (current / f) not in removed_paths]
        remaining_dirs = [d for d in dirnames if (current / d) not in removed_dirs]
        if remaining_files or remaining_dirs:
            continue
        if not dry_run:
            try:
                current.rmdir()
            except OSError:
                continue
        removed_dirs.add(current)
        removed += 1
    return removed


def _image_sets(session: Session, now_utc: dt.datetime) -> tuple[set[int], set[int], set[int]]:
    """Partition images into active, trashed-only (keep grid thumb), and expired-missing."""
    image_rows = session.execute(select(Image.id, Image.trashed_at)).all()
    all_image_ids = {int(img_id) for img_id, _ in image_rows}
    trashed_marked = {int(img_id) for img_id, trashed_at in image_rows if trashed_at is not None}

    has_ok: set[int] = set()
    has_trashed: set[int] = set()
    latest_seen: dict[int, dt.datetime | None] = {}

    for img_id, flag, last_seen_at in session.execute(
        select(ImagePath.image_id, ImagePath.flag, ImagePath.last_seen_at)
    ).all():
        iid = int(img_id)
        if flag == PathFlag.ok:
            has_ok.add(iid)
        elif flag == PathFlag.trashed:
            has_trashed.add(iid)
        seen = _as_utc(last_seen_at)
        prev = latest_seen.get(iid)
        if seen is not None and (prev is None or seen > prev):
            latest_seen[iid] = seen

    trashed_only_ids = (trashed_marked | has_trashed) - has_ok
    prune_missing_ids: set[int] = set()
    if settings.gc_prune_missing_days >= 0:
        cutoff = now_utc - dt.timedelta(days=settings.gc_prune_missing_days)
        for iid in all_image_ids - has_ok - trashed_only_ids:
            seen = latest_seen.get(iid)
            if seen is None or seen <= cutoff:
                prune_missing_ids.add(iid)

    return all_image_ids, trashed_only_ids, prune_missing_ids


def _sweep_thumbs(
    stats: GCStats,
    *,
    all_image_ids: set[int],
    trashed_only_ids: set[int],
    prune_missing_ids: set[int],
    now_ts: float,
    dry_run: bool,
    removed_paths: set[Path],
) -> None:
    root = settings.thumb_dir
    if not root.is_dir():
        return

    allowed_sizes = {settings.thumb_size, settings.preview_size}
    preview_candidates: list[tuple[float, int, Path]] = []

    for path in _iter_files(root):
        try:
            st = path.stat()
        except OSError:
            continue
        if _is_stale_temp(path.name, st.st_mtime, now_ts):
            freed = _remove_file(path, st.st_size, dry_run=dry_run, removed_paths=removed_paths)
            if freed or dry_run:
                stats.temp_removed += 1
                stats.bytes_freed += freed
            continue

        match = _THUMB_RE.match(path.name)
        if match is None:
            continue
        image_id = int(match.group(1))
        size = int(match.group(2))

        should_delete = (
            image_id not in all_image_ids
            or image_id in prune_missing_ids
            or size not in allowed_sizes
            or (image_id in trashed_only_ids and size != settings.thumb_size)
        )
        if should_delete:
            freed = _remove_file(path, st.st_size, dry_run=dry_run, removed_paths=removed_paths)
            if freed or st.st_size == 0:
                stats.thumbs_removed += 1
                stats.bytes_freed += freed
            continue

        stats.thumbs_bytes += st.st_size
        if (
            settings.preview_cache_max_mb > 0
            and size == settings.preview_size
            and settings.preview_size != settings.thumb_size
        ):
            preview_candidates.append((st.st_mtime, st.st_size, path))

    if settings.preview_cache_max_mb > 0 and preview_candidates:
        limit_bytes = settings.preview_cache_max_mb * 1024 * 1024
        total_preview = sum(sz for _, sz, _ in preview_candidates)
        if total_preview > limit_bytes:
            preview_candidates.sort(key=lambda item: item[0])
            for _mtime, sz, path in preview_candidates:
                if total_preview <= limit_bytes:
                    break
                freed = _remove_file(path, sz, dry_run=dry_run, removed_paths=removed_paths)
                if freed or sz == 0:
                    total_preview -= sz
                    stats.thumbs_bytes = max(0, stats.thumbs_bytes - freed)
                    stats.previews_evicted += 1
                    stats.bytes_freed += freed

    stats.empty_dirs_removed += _prune_empty_subdirs(
        root, dry_run=dry_run, removed_paths=removed_paths
    )


def _sweep_crops(
    stats: GCStats,
    *,
    live_detection_ids: set[int],
    now_ts: float,
    dry_run: bool,
    removed_paths: set[Path],
) -> None:
    root = settings.crop_dir
    if not root.is_dir():
        return

    for path in _iter_files(root):
        try:
            st = path.stat()
        except OSError:
            continue
        if _is_stale_temp(path.name, st.st_mtime, now_ts):
            freed = _remove_file(path, st.st_size, dry_run=dry_run, removed_paths=removed_paths)
            if freed or dry_run:
                stats.temp_removed += 1
                stats.bytes_freed += freed
            continue

        match = _CROP_RE.match(path.name)
        if match is not None:
            detection_id = int(match.group(2))
            size = int(match.group(3))
            if detection_id not in live_detection_ids or size not in ALLOWED_CROP_SIZES:
                freed = _remove_file(path, st.st_size, dry_run=dry_run, removed_paths=removed_paths)
                if freed or st.st_size == 0:
                    stats.crops_removed += 1
                    stats.bytes_freed += freed
                continue
            stats.crops_bytes += st.st_size
            continue

        if _LEGACY_CROP_RE.match(path.name) is not None:
            freed = _remove_file(path, st.st_size, dry_run=dry_run, removed_paths=removed_paths)
            if freed or st.st_size == 0:
                stats.crops_removed += 1
                stats.bytes_freed += freed
            continue

    stats.empty_dirs_removed += _prune_empty_subdirs(
        root, dry_run=dry_run, removed_paths=removed_paths
    )


def _sweep_cache(
    stats: GCStats,
    *,
    now_ts: float,
    dry_run: bool,
    removed_paths: set[Path],
) -> None:
    root = settings.cache_dir
    if not root.is_dir():
        return

    for path in _iter_files(root):
        try:
            st = path.stat()
        except OSError:
            continue
        if _is_stale_temp(path.name, st.st_mtime, now_ts):
            freed = _remove_file(path, st.st_size, dry_run=dry_run, removed_paths=removed_paths)
            if freed or dry_run:
                stats.temp_removed += 1
                stats.bytes_freed += freed
            continue
        stats.cache_bytes += st.st_size


def _db_housekeeping(
    session: Session, stats: GCStats, now_utc: dt.datetime, *, dry_run: bool
) -> None:
    has_detection = exists(select(Detection.id).where(Detection.cluster_id == Cluster.id))
    empty_ids = [
        int(cid)
        for cid in session.execute(
            select(Cluster.id).where(
                Cluster.state == ClusterState.new,
                Cluster.size == 0,
                ~has_detection,
            )
        ).scalars()
    ]
    stats.empty_clusters_removed = len(empty_ids)
    if empty_ids and not dry_run:
        for start in range(0, len(empty_ids), 900):
            session.execute(delete(Cluster).where(Cluster.id.in_(empty_ids[start : start + 900])))

    if dry_run:
        cutoff = now_utc - dt.timedelta(days=7)
        stats.jobs_pruned = int(
            session.execute(
                select(func.count())
                .select_from(Job)
                .where(
                    Job.status.in_([JobStatus.done, JobStatus.cancelled]),
                    Job.finished_at.isnot(None),
                    Job.finished_at < cutoff,
                )
            ).scalar_one()
            or 0
        )
    else:
        stats.jobs_pruned = int(queue.prune_finished(session) or 0)


def _store_last_summary(session: Session, stats: GCStats, now_utc: dt.datetime) -> None:
    payload = json.dumps({"ran_at": now_utc.isoformat(), **stats.to_dict()})
    row = session.get(SettingKV, GC_LAST_KEY)
    if row is None:
        session.add(SettingKV(key=GC_LAST_KEY, value=payload))
    else:
        row.value = payload
    session.flush()


def last_gc_summary(session: Session) -> dict[str, Any] | None:
    """Return the last recorded GC summary from ``settings_kv`` without scanning disk."""
    row = session.get(SettingKV, GC_LAST_KEY)
    if row is None or not row.value:
        return None
    try:
        data = json.loads(row.value)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def collect_garbage(session: Session, *, dry_run: bool = False) -> GCStats:
    """Delete orphaned/stale cache files and tidy empty clusters and old finished jobs."""
    now_ts = time.time()
    now_utc = dt.datetime.now(dt.UTC)
    stats = GCStats()
    removed_paths: set[Path] = set()

    all_image_ids, trashed_only_ids, prune_missing_ids = _image_sets(session, now_utc)
    live_detection_ids = {
        int(det_id)
        for det_id, img_id in session.execute(select(Detection.id, Detection.image_id)).all()
        if int(img_id) not in prune_missing_ids
    }

    if native.enabled():
        (
            stats.thumbs_removed,
            stats.previews_evicted,
            stats.crops_removed,
            stats.temp_removed,
            stats.empty_dirs_removed,
            stats.bytes_freed,
            stats.thumbs_bytes,
            stats.crops_bytes,
            stats.cache_bytes,
        ) = native.gc_sweep(
            str(settings.thumb_dir),
            str(settings.crop_dir),
            str(settings.cache_dir),
            all_image_ids,
            trashed_only_ids,
            prune_missing_ids,
            live_detection_ids,
            ALLOWED_CROP_SIZES,
            settings.thumb_size,
            settings.preview_size,
            settings.preview_cache_max_mb,
            TEMP_MAX_AGE_SECONDS,
            now_ts,
            dry_run=dry_run,
        )
    else:
        _sweep_thumbs(
            stats,
            all_image_ids=all_image_ids,
            trashed_only_ids=trashed_only_ids,
            prune_missing_ids=prune_missing_ids,
            now_ts=now_ts,
            dry_run=dry_run,
            removed_paths=removed_paths,
        )
        _sweep_crops(
            stats,
            live_detection_ids=live_detection_ids,
            now_ts=now_ts,
            dry_run=dry_run,
            removed_paths=removed_paths,
        )
        _sweep_cache(stats, now_ts=now_ts, dry_run=dry_run, removed_paths=removed_paths)
    _db_housekeeping(session, stats, now_utc, dry_run=dry_run)

    if not dry_run:
        _store_last_summary(session, stats, now_utc)
    return stats
