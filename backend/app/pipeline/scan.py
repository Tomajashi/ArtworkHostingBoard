"""Library scanner.

Identity is the content hash, never the path, so renames/moves preserve tags.
Rescans compare (size, mtime) first and only re-hash when those differ; inotify is not
used because it does not work on NFS/SMB mounts.

Network shares fail in quiet ways (an NFS mount that did not come up, an SMB share that
went away mid-scan), so the scanner refuses to flag files missing when the library looks
unmounted, when a whole top-level folder vanished, or when an implausibly large fraction
of known files disappeared at once. Missing files are only ever soft-flagged.
"""

from __future__ import annotations

import datetime as dt
import fnmatch
import logging
import os
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image as PILImage
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..enums import JobType, PathFlag
from ..models import Image, ImagePath, Job
from ..settings import settings
from . import queue
from .hashing import ImageReadError, Probe, is_supported, probe

log = logging.getLogger(__name__)

BATCH = 500


class ScanAborted(RuntimeError):
    """The library does not look safely mounted; nothing was changed."""


class ScanOffline(ScanAborted):
    """The NAS is offline right now; the scan waits for it (it is not a failure)."""


@dataclass(slots=True)
class ScanStats:
    walked: int = 0
    new_images: int = 0
    moved: int = 0
    unchanged: int = 0
    rehashed: int = 0
    unreadable: int = 0
    missing: int = 0
    excluded: int = 0
    missing_skipped: int = 0
    errors: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- walking


def _excluded(name: str, patterns: list[str]) -> bool:
    if name.startswith("._"):  # macOS AppleDouble resource forks: "._foo.jpg" is not a JPEG
        return True
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def iter_files(
    root: Path, stats: ScanStats | None = None, accept=is_supported
) -> Iterator[tuple[Path, os.stat_result]]:
    """Depth-first walk that never materialises the whole tree in memory."""
    patterns = settings.scan_exclude_patterns
    follow = settings.scan_follow_symlinks
    seen_dirs: set[tuple[int, int]] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        if follow:
            try:
                st = current.stat()
                ident = (st.st_dev, st.st_ino)
                if ident in seen_dirs:  # symlink loop
                    continue
                seen_dirs.add(ident)
            except OSError:
                continue
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if _excluded(entry.name, patterns):
                            if stats is not None:
                                stats.excluded += 1
                            continue
                        if entry.is_dir(follow_symlinks=follow):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=follow) and accept(Path(entry.name)):
                            st = entry.stat(follow_symlinks=follow)
                            if st.st_size > 0:
                                yield Path(entry.path), st
                    except OSError:
                        continue
        except OSError as exc:
            log.warning("cannot read directory %s: %s", current, exc)


def check_library(root: Path) -> None:
    """Raise ScanAborted unless ``root`` looks like a mounted, populated library."""
    library = settings.library_path
    if root == library or library in root.parents:
        from .location import library_online, offline_message

        if not library_online():
            raise ScanOffline(offline_message())
    if not root.exists():
        raise ScanAborted(f"library path {root} does not exist (is the share mounted?)")
    if not root.is_dir():
        raise ScanAborted(f"library path {root} is not a directory")
    if not os.access(root, os.R_OK | os.X_OK):
        raise ScanAborted(
            f"library path {root} is not readable by this process; "
            "check PUID/PGID/EXTRA_GIDS and the share permissions"
        )
    if settings.library_sentinel and not (root / settings.library_sentinel).exists():
        raise ScanAborted(
            f"sentinel file {settings.library_sentinel!r} not found in {root}; "
            "refusing to scan what may be an empty mount point"
        )


def _top_level(path: str, root: Path) -> str:
    """First path component below ``root`` ('' for files directly in it)."""
    base = root.as_posix().rstrip("/") + "/"
    if not path.startswith(base):
        return ""
    rest = path[len(base) :]
    return rest.split("/", 1)[0] if "/" in rest else ""


# --------------------------------------------------------------------------- db helpers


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
    image = session.get(Image, image_id)
    if image is not None:
        if (image.file_mtime or 0) < mtime:
            image.file_mtime = mtime
        if image.primary_path is None or path < image.primary_path:
            image.primary_path = path


def _queue_work(session: Session, image_id: int, *, detect: bool = True) -> None:
    # Same priority, enqueued tag-then-detect: images flow through both stages in scan
    # order, so the character inbox fills while a big first run is still tagging. Weak
    # labels are refreshed by whichever of the two stages finishes second. New files only
    # get a tag job: it also finds the people in the picture or frames it decoded (reading
    # every file twice over the network was half the work). Re-runs still queue both.
    queue.enqueue(
        session, JobType.tag, {"image_id": image_id}, dedupe_key=f"tag:{image_id}", priority=30
    )
    if not detect:
        return
    queue.enqueue(
        session,
        JobType.detect,
        {"image_id": image_id},
        dedupe_key=f"detect:{image_id}",
        priority=30,
    )


# --------------------------------------------------------------------------- scan


def scan(
    session: Session,
    *,
    root: Path | None = None,
    job: Job | None = None,
    progress_cb=None,
    force: bool = False,
    force_missing: bool = False,
) -> ScanStats:
    """Walk ``root`` (default: the folders to index) and register new, changed and moved files.

    ``force`` re-hashes every file regardless of size/mtime. ``force_missing`` skips the
    "share looks unmounted" guard when flagging missing files (use after a real cleanup).
    """
    from .scope import scan_roots
    from .video import is_video, video_root

    library = settings.library_path.resolve()
    videos = video_root().resolve()
    # (folder to walk, library root it belongs to, which files count)
    targets: list[tuple[Path, Path, object]] = []
    full_scan = not root
    if root:
        root = Path(root).resolve()
        in_videos = root == videos or root.is_relative_to(videos)
        in_library = root == library or root.is_relative_to(library)
        if not (in_videos or in_library):
            raise ScanAborted(f"scan root {root} must stay inside library or video root")
        base = videos if in_videos else library
        targets.append((root, base, is_video if in_videos else is_supported))
    else:
        root = library
        targets += [(t, library, is_supported) for t in scan_roots()]
    check_library(root)

    known_ok = session.execute(
        select(func.count()).select_from(ImagePath).where(ImagePath.flag == PathFlag.ok)
    ).scalar_one()
    try:
        empty = not any(True for _ in os.scandir(root))
    except OSError as exc:
        raise ScanAborted(f"cannot list {root}: {exc}") from exc
    if empty and known_ok:
        raise ScanAborted(
            f"{root} is empty but {known_ok} files were indexed before; "
            "the share is probably not mounted. Nothing was changed."
        )

    now = dt.datetime.now(dt.UTC)
    stats = ScanStats()
    if full_scan and _videos_mounted(session, stats):
        targets.append((videos, videos, is_video))
    seen_top: dict[Path, Counter[str]] = {base: Counter() for _t, base, _a in targets}
    buffer: list[tuple[Path, os.stat_result]] = []
    pool = ThreadPoolExecutor(max_workers=max(1, settings.scan_threads))

    def flush() -> None:
        if not buffer:
            return
        _process_batch(session, buffer, now, stats, pool, force=force)
        session.commit()
        buffer.clear()
        if job is not None:
            queue.set_progress(session, job, stats.walked, -1)
            session.commit()
        if progress_cb:
            progress_cb(stats)
        if settings.scan_io_pause_ms:
            time.sleep(settings.scan_io_pause_ms / 1000.0)

    walked: list[tuple[Path, Path]] = []
    try:
        for target, base, accept in targets:
            if not target.is_dir():
                # a chosen folder that is gone (renamed?) must not flag its files missing
                log.warning("scan: folder %s not found; skipped", target)
                stats.errors.append(f"folder not found: {target}")
                continue
            walked.append((target, base))
            for path, st in iter_files(target, stats, accept):
                buffer.append((path, st))
                seen_top[base][_top_level(path.as_posix(), base)] += 1
                stats.walked += 1
                if len(buffer) >= BATCH:
                    flush()
        flush()
    finally:
        pool.shutdown(wait=True)

    for target, base in walked:
        _flag_missing(session, target, base, now, seen_top[base], stats, force=force_missing)
    # A trashed file put back by hand on the NAS is seen again: un-trash its image,
    # unless a background delete job is still moving newly hidden files into trash.
    from ..enums import JobStatus
    from ..models import Job

    delete_in_flight = (
        session.execute(
            select(Job.id)
            .where(
                Job.type == JobType.delete,
                Job.status.in_([JobStatus.pending, JobStatus.running]),
            )
            .limit(1)
        ).first()
        is not None
    )
    if not delete_in_flight:
        revived = select(ImagePath.image_id).where(ImagePath.flag == PathFlag.ok)
        session.execute(
            update(Image)
            .where(Image.trashed_at.isnot(None), Image.id.in_(revived))
            .values(trashed_at=None)
        )
    session.commit()
    return stats


def _videos_mounted(session: Session, stats: ScanStats) -> bool:
    """Scan the video root only when it looks mounted (same rails as the library)."""
    from .video import videos_enabled

    videos = settings.video_path
    if not videos_enabled():
        return False
    try:
        empty = not any(True for _ in os.scandir(videos))
    except OSError as exc:
        stats.errors.append(f"cannot list {videos}: {exc}")
        return False
    if empty:
        known = session.execute(
            select(func.count())
            .select_from(ImagePath)
            .where(
                ImagePath.flag == PathFlag.ok,
                ImagePath.path.like(
                    _like_prefix(videos.as_posix().rstrip("/") + "/") + "%", escape="\\"
                ),
            )
        ).scalar_one()
        if known:
            log.warning("scan: %s is empty but %d videos were indexed; skipped", videos, known)
            stats.errors.append(f"{videos} is empty (video share not mounted?); skipped")
        return False
    return True


def _flag_missing(
    session: Session,
    root: Path,
    library: Path,
    now: dt.datetime,
    seen_top: Counter[str],
    stats: ScanStats,
    *,
    force: bool,
) -> None:
    """Soft-flag paths under ``root`` that this scan did not see, with NAS safety rails."""
    prefix = root.as_posix().rstrip("/") + "/"  # "/library/a/" must not match "/library/ab/"
    unseen = session.execute(
        select(ImagePath.id, ImagePath.path).where(
            ImagePath.last_seen_at < now,
            ImagePath.flag == PathFlag.ok,
            ImagePath.path.like(_like_prefix(prefix) + "%", escape="\\"),
        )
    ).all()
    if not unseen:
        return

    to_flag: list[int] = []
    vanished: Counter[str] = Counter()
    for path_id, path in unseen:
        top = _top_level(path, library)
        if top and top not in seen_top and not force:
            vanished[top] += 1  # a whole folder (often a separate share) disappeared
            continue
        to_flag.append(path_id)
    for top, count in vanished.items():
        log.warning(
            "scan: folder %r was not seen at all; not flagging its %d file(s) missing "
            "(unmounted share?). Rescan with force_missing to override.",
            top,
            count,
        )
        stats.missing_skipped += count

    total_ok = session.execute(
        select(func.count())
        .select_from(ImagePath)
        .where(
            ImagePath.flag == PathFlag.ok,
            ImagePath.path.like(_like_prefix(prefix) + "%", escape="\\"),
        )
    ).scalar_one()
    ratio = len(to_flag) / max(total_ok, 1)
    if not force and len(to_flag) > 50 and ratio > settings.scan_missing_guard:
        log.error(
            "scan: %d of %d files (%.0f%%) vanished in one pass; refusing to flag them "
            "missing. Check the mount, or rescan with force_missing.",
            len(to_flag),
            total_ok,
            ratio * 100,
        )
        stats.missing_skipped += len(to_flag)
        stats.errors.append(f"missing-file guard tripped ({len(to_flag)} files)")
        return

    for start in range(0, len(to_flag), 1000):
        chunk = to_flag[start : start + 1000]
        session.execute(
            update(ImagePath).where(ImagePath.id.in_(chunk)).values(flag=PathFlag.missing)
        )
    stats.missing = len(to_flag)


def _like_prefix(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def _safe_probe(path: Path) -> Probe | ImageReadError:
    from .video import is_video, probe_video

    try:
        if is_video(path):
            return probe_video(path, want_thumb=settings.thumb_size)
        return probe(path, want_thumb=settings.thumb_size)
    except ImageReadError as exc:
        return exc
    except Exception as exc:  # pragma: no cover - defensive: never kill a scan on one file
        return ImageReadError(f"{type(exc).__name__}: {exc}")


def _process_batch(
    session: Session,
    batch: list[tuple[Path, os.stat_result]],
    now: dt.datetime,
    stats: ScanStats,
    pool: ThreadPoolExecutor,
    *,
    force: bool = False,
) -> None:
    from .thumbs import write_thumb

    paths = [p.as_posix() for p, _ in batch]
    known = _known_paths(session, paths)

    # Fast path: unchanged files only need a last_seen bump.
    stale: list[tuple[Path, os.stat_result]] = []
    unchanged_ids: list[int] = []
    for path, st in batch:
        hit = known.get(path.as_posix())
        if not force and hit and abs(hit[1] - st.st_mtime) < 1e-2 and hit[2] == st.st_size:
            # (a path row flagged "trashed" whose file reappeared becomes "ok" again here)
            stats.unchanged += 1
            unchanged_ids.append(hit[3])
        else:
            stale.append((path, st))
    if unchanged_ids:
        session.execute(
            update(ImagePath)
            .where(ImagePath.id.in_(unchanged_ids))
            .values(last_seen_at=now, flag=PathFlag.ok)
        )
    if not stale:
        return
    stats.rehashed += len(stale)

    # Hashing over NFS/SMB is latency-bound; a few parallel reads hide most of it.
    results = list(pool.map(_safe_probe, [p for p, _ in stale]))

    hashed: list[tuple[Path, os.stat_result, Probe]] = []
    for (path, st), result in zip(stale, results, strict=True):
        if isinstance(result, ImageReadError):
            stats.unreadable += 1
            stats.errors.append(f"{path}: {result}")
            key = path.as_posix()
            if key in known:
                session.execute(
                    update(ImagePath)
                    .where(ImagePath.id == known[key][3])
                    .values(flag=PathFlag.corrupt, error=str(result)[:500], last_seen_at=now)
                )
            continue
        hashed.append((path, st, result))

    by_hash = _known_hashes(session, [h[2].sha256 for h in hashed])
    thumbs_to_write: list[tuple[int, PILImage.Image]] = []

    for path, st, p in hashed:
        key = path.as_posix()
        image_id = by_hash.get(p.sha256)
        if image_id is None:
            image = Image(
                sha256=p.sha256,
                phash=p.phash,
                phash_int=p.phash_int,
                width=p.width,
                height=p.height,
                format=p.fmt,
                has_alpha=p.has_alpha,
                size_bytes=p.size_bytes,
                file_mtime=st.st_mtime,
                media_kind=p.kind,
                duration_ms=p.duration_ms,
            )
            session.add(image)
            session.flush()
            image_id = image.id
            by_hash[p.sha256] = image_id
            stats.new_images += 1
            _queue_work(session, image_id, detect=False)  # the tag stage detects people
            if p.thumb is not None:
                thumbs_to_write.append((image_id, p.thumb))
        else:
            stats.moved += 1

        _attach_path(session, image_id, key, st.st_mtime, st.st_size, now)

    # The grid can show new files immediately, long before CPU tagging reaches them.
    for image_id, thumb in thumbs_to_write:
        try:
            write_thumb(thumb, image_id, settings.thumb_size)
        except OSError as exc:
            log.warning("thumbnail write failed for image %d: %s", image_id, exc)


def enqueue_missing_work(
    session: Session,
    stages: tuple[str, ...] = ("tag", "detect", "embed"),
    limit: int | None = None,
    *,
    outdated: bool = False,
) -> int:
    """Queue work for images a stage has never produced results for.

    ``outdated`` also re-queues images processed by a different model than the one
    currently selected (spec section 8: upgrading a model re-runs only affected stages).
    """
    from ..models import Detection

    count = 0
    for stage in stages:
        if stage == "tag":
            cond = Image.tag_model.is_(None)
            if outdated:
                cond = cond | (Image.tag_model != settings.tagger_model)
            stmt = select(Image.id).where(cond)
            job_type = JobType.tag
        elif stage == "detect":
            cond = Image.detect_model.is_(None)
            if outdated:
                # stored as "<backend>:<model key>"
                cond = cond | ~Image.detect_model.like(f"%:{settings.detector_model}")
            stmt = select(Image.id).where(cond)
            job_type = JobType.detect
        elif stage == "embed":
            missing = select(Detection.image_id).where(Detection.embedding.is_(None))
            if outdated:
                missing = select(Detection.image_id).where(
                    Detection.embedding.is_(None) | (Detection.embed_model != settings.embed_model)
                )
            stmt = select(Image.id).where(Image.id.in_(missing.distinct()))
            job_type = JobType.embed
        else:
            continue
        stmt = stmt.order_by(Image.id)
        if limit:
            stmt = stmt.limit(limit)
        payload_extra = {"force": True} if outdated and stage != "tag" else {}
        image_ids = [int(i) for i in session.execute(stmt).scalars()]
        if not image_ids:
            continue
        from ..enums import JobStatus
        from ..models import Job

        prefix = f"{stage}:"
        open_keys = set(
            session.execute(
                select(Job.dedupe_key).where(
                    Job.dedupe_key.like(f"{prefix}%"),
                    Job.status.in_([JobStatus.pending, JobStatus.running]),
                )
            ).scalars()
        )
        now = dt.datetime.now(dt.UTC)
        to_add: list[Job] = []
        for image_id in image_ids:
            key = f"{stage}:{image_id}"
            if key in open_keys:
                continue
            open_keys.add(key)
            to_add.append(
                Job(
                    type=job_type,
                    payload={"image_id": image_id, **payload_extra},
                    priority=60,
                    dedupe_key=key,
                    run_after=now,
                    max_attempts=4,
                )
            )
            if len(to_add) >= 1000:
                session.add_all(to_add)
                session.flush()
                count += len(to_add)
                to_add.clear()
        if to_add:
            session.add_all(to_add)
            session.flush()
            count += len(to_add)
        session.commit()
    return count
