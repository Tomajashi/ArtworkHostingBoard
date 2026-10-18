"""Pipeline stages: one handler per job type.

Every handler re-reads its state from the DB rather than trusting the job payload, so a
crashed worker can simply retry, and re-running a stage never overwrites a human decision.

Flow for a new file::

    scan -> tag (WD14 + preview)            -> weak label refresh
         -> detect (boxes + CCIP embedding)  -> weak label refresh -> assign (debounced)
    periodic / after scans: cluster -> weak-label merge -> assign
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..enums import ClusterState, DetectionStatus, JobType, PathFlag
from ..models import Cluster, Detection, Image, ImagePath, Job, SettingKV, Stats
from ..pipeline import queue, scan, tags, thumbs
from ..pipeline.hashing import ImageReadError, open_image, read_crop, to_rgb
from ..settings import settings

log = logging.getLogger(__name__)

ASSIGN_DEBOUNCE_SECONDS = 60
CALIBRATION_KEY = "calibration"


class StageError(RuntimeError):
    """Recoverable, per-image problem: the job fails/retries, the worker keeps going."""


# --------------------------------------------------------------------- model singletons
# ONNX sessions are process-wide and safe to run from several threads; construction is
# guarded so two workers never download or load the same model twice.

_lock = threading.RLock()
_tagger = None
_detector = None
_embedder = None


def get_tagger():
    global _tagger
    with _lock:
        if _tagger is None:
            from ..ml.wd14 import Wd14Tagger

            tagger = Wd14Tagger()
            tagger.load()
            _tagger = tagger
        return _tagger


def get_detector():
    global _detector
    with _lock:
        if _detector is None:
            from ..ml.detect import build_detector

            _detector = build_detector()
        return _detector


def get_embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            from ..ml.embed import build_embedder

            _embedder = build_embedder()
        return _embedder


def reset_models() -> None:
    """Drop loaded models (used by the settings page after a model change)."""
    global _tagger, _detector, _embedder
    from ..ml.store import clear_sessions

    with _lock:
        _tagger = _detector = _embedder = None
        clear_sessions()


# --------------------------------------------------------------------- shared helpers


def library_root() -> Path:
    return settings.library_path.resolve()


def resolve_source(image: Image) -> Path:
    """Absolute path for an image, validated to stay inside the library mount."""
    candidates = [p.path for p in image.paths if p.flag == PathFlag.ok] or [
        p.path for p in image.paths
    ]
    if not candidates:
        raise StageError("image has no known path")
    root = library_root()
    last_error = "missing file"
    for raw in candidates:
        try:
            resolved = Path(raw).resolve(strict=False)
        except OSError as exc:
            last_error = f"cannot resolve {raw}: {exc}"
            continue
        if root != resolved and root not in resolved.parents:
            last_error = f"path {raw} escapes the library root"
            continue
        if resolved.is_file():
            return resolved
        last_error = f"missing file {raw}"
    raise StageError(last_error)


def load_image(session: Session, image_id: int) -> Image:
    image = session.get(Image, image_id)
    if image is None:
        raise StageError(f"image {image_id} no longer exists")
    return image


def open_source(image: Image):
    path = resolve_source(image)
    if image.size_bytes and image.size_bytes > settings.max_image_bytes:
        raise StageError(f"file too large ({image.size_bytes} bytes)")
    if image.width * image.height > settings.max_image_pixels:
        raise StageError(f"pixel budget exceeded ({image.width}x{image.height})")
    try:
        # EXIF orientation, transparency composited on white, CMYK/palette -> RGB:
        # every model sees the image the way a person does (spec section 4).
        return path, to_rgb(open_image(path))
    except ImageReadError as exc:
        raise StageError(str(exc)) from exc


def claim_more(session: Session, job_type: JobType, limit: int) -> list[Job]:
    """ONNX throughput is far better in batches, so opportunistically grab sibling jobs."""
    extra: list[Job] = []
    while len(extra) < limit:
        more = queue.claim(session, types=[job_type])
        if more is None:
            break
        extra.append(more)
    return extra


def apply_rating(image: Image, rating: dict[str, float]) -> None:
    """Materialise the four WD14 rating scores plus the argmax label."""
    from ..ml.wd14 import rating_from_scores

    g, s, q, e = rating_from_scores(rating)
    image.rating_general, image.rating_sensitive = g, s
    image.rating_questionable, image.rating_explicit = q, e
    scores = {"general": g, "sensitive": s, "questionable": q, "explicit": e}
    image.rating = max(scores, key=lambda k: scores[k])


def schedule_assign(session: Session, reason: str) -> None:
    """Debounced: many detect jobs in a row produce one assignment pass."""
    from ..ml.assign import has_named_characters

    if not has_named_characters(session):
        return
    queue.enqueue(
        session,
        JobType.assign,
        {"reason": reason},
        dedupe_key="assign",
        priority=60,
        run_after=dt.datetime.now(dt.UTC) + dt.timedelta(seconds=ASSIGN_DEBOUNCE_SECONDS),
    )


# --------------------------------------------------------------------- scan


def handle_scan(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    root = Path(payload["root"]) if payload.get("root") else None
    try:
        stats = scan.scan(
            session,
            root=root,
            job=job,
            force=bool(payload.get("force") or job.type == JobType.rescan),
            force_missing=bool(payload.get("force_missing")),
        )
    except scan.ScanAborted as exc:
        raise StageError(str(exc)) from exc
    session.commit()
    if stats.new_images or stats.moved:
        queue.enqueue(
            session,
            JobType.artist_import,
            {"reason": "post-scan"},
            dedupe_key="artist_import",
            priority=50,
        )
        queue.enqueue(session, JobType.dedup, {}, dedupe_key="dedup", priority=80)
    queue.set_progress(session, job, stats.walked, stats.walked)
    queue.complete(session, job)
    session.commit()
    log.info(
        "scan: walked=%d new=%d moved=%d unchanged=%d missing=%d (guarded %d) "
        "unreadable=%d excluded=%d",
        stats.walked,
        stats.new_images,
        stats.moved,
        stats.unchanged,
        stats.missing,
        stats.missing_skipped,
        stats.unreadable,
        stats.excluded,
    )


def rethreshold_all(session: Session, job: Job | None = None, *, batch: int = 500) -> int:
    """Re-materialise WD14 tags for every image from stored raw scores (no inference)."""
    from ..models import ImageScore

    thr = tags.effective_thresholds(session)
    total = session.execute(select(func.count()).select_from(ImageScore)).scalar_one()
    done = last = 0
    while True:
        ids = (
            session.execute(
                select(ImageScore.image_id)
                .where(ImageScore.image_id > last)
                .order_by(ImageScore.image_id)
                .limit(batch)
            )
            .scalars()
            .all()
        )
        if not ids:
            break
        for image_id in ids:
            image = session.get(Image, image_id)
            if image is not None:
                tags.rethreshold_image(session, image, thr)
        done += len(ids)
        last = int(ids[-1])
        if job is not None:
            queue.set_progress(session, job, done, total)
        session.commit()
    return done


def handle_backfill(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    if payload.get("rethreshold"):
        count = rethreshold_all(session, job)
        queue.complete(session, job)
        session.commit()
        log.info("re-thresholded WD14 tags on %d images", count)
        return
    stages = tuple(payload.get("stages", ("tag", "detect", "embed")))
    count = scan.enqueue_missing_work(
        session, stages, limit=payload.get("limit"), outdated=bool(payload.get("outdated"))
    )
    queue.complete(session, job)
    session.commit()
    log.info("backfill queued %d jobs", count)


# --------------------------------------------------------------------- tagging


def handle_tag(session: Session, job: Job) -> None:
    jobs = [job] + claim_more(session, JobType.tag, max(0, settings.batch_images - 1))
    try:
        tagger = get_tagger()
    except Exception:
        for sibling in jobs[1:]:
            queue.release(session, sibling)
        session.commit()
        raise
    thr = tags.effective_thresholds(session)

    ready: list[tuple[Job, Image, Path, Any]] = []
    for item in jobs:
        try:
            image = load_image(session, int(item.payload["image_id"]))
            path, pil = open_source(image)
        except (StageError, KeyError, TypeError, ValueError) as exc:
            queue.fail(session, item, str(exc))  # per-image retry; siblings carry on
            continue
        ready.append((item, image, path, pil))
    if not ready:
        session.commit()
        return

    started = time.monotonic()
    try:
        preds = tagger.run([item[3] for item in ready])
    except Exception:
        # Do not strand the siblings in "running" until the stale reaper finds them.
        for item, *_rest in ready:
            if item is not job:
                queue.release(session, item)
        session.commit()
        raise
    elapsed = time.monotonic() - started

    for (_job, image, path, pil), pred in zip(ready, preds, strict=True):
        tags.store_scores(session, image, pred, tagger.key)
        tags.apply_tag_predictions(session, image, pred, thresholds=thr)
        apply_rating(image, pred.rating)
        image.tag_model = tagger.key
        image.tagged_at = dt.datetime.now(dt.UTC)
        try:
            thumbs.build_thumbs(
                path, image.id, (settings.thumb_size, settings.preview_size), decoded=pil
            )
        except Exception as exc:  # non-fatal: the API builds missing thumbnails lazily
            log.warning("thumbnail build failed for image %d: %s", image.id, exc)
        from ..ml.assign import refresh_weak_label

        refresh_weak_label(session, image.id)

    for item, *_rest in ready:
        queue.set_progress(session, item, 1, 1, elapsed=elapsed, remaining=len(ready))
        queue.complete(session, item)
    session.commit()
    log.info("tagged %d images in %.2fs", len(ready), elapsed)


# --------------------------------------------------------------------- detection + embedding


def _iou(a, b) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def embed_detections(session: Session, image: Image, pil, detections: list[Detection]) -> int:
    """CCIP-embed the given detections from an image already in memory."""
    if not detections:
        return 0
    embedder = get_embedder()
    crops = []
    for d in detections:
        try:
            crop = read_crop(pil, d.x, d.y, d.w, d.h)
        except ImageReadError as exc:
            log.warning("crop failed for detection %s: %s", d.id, exc)
            continue
        crops.append((d, crop))
    if not crops:
        return 0
    features = embedder.embed([crop for _d, crop in crops])
    session.flush()  # detection ids name the crop cache files
    for (d, _crop), feature in zip(crops, features, strict=True):
        d.embedding = [float(v) for v in feature]
        d.embed_model = embedder.name
        # the crop cache is best-effort; the API rebuilds it on demand
        with suppress(OSError, ImageReadError):
            thumbs.write_crop(pil, int(d.id), (d.x, d.y, d.w, d.h))
    return len(crops)


def handle_detect(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    image = load_image(session, int(payload.get("image_id", 0)))

    existing = (
        session.execute(select(Detection).where(Detection.image_id == image.id)).scalars().all()
    )
    if existing and image.detect_model and not payload.get("force"):
        queue.complete(session, job)
        session.commit()
        return

    detector = get_detector()
    _path, pil = open_source(image)
    from ..ml.detect import select_crops

    boxes = select_crops(detector.detect(pil), pil.width, pil.height)

    # Human-touched detections survive a re-detect; untouched machine ones are replaced.
    keep = [
        d
        for d in existing
        if d.status != DetectionStatus.unassigned or d.detector == "manual" or d.cluster_id
    ]
    for d in existing:
        if d not in keep:
            thumbs.drop_crop_cache(int(d.id))
            session.delete(d)
    session.flush()

    added: list[Detection] = []
    for box in boxes:
        nx, ny, nw, nh = box.normalized(pil.width, pil.height)
        provisional = Detection(
            image_id=image.id,
            x=nx,
            y=ny,
            w=nw,
            h=nh,
            detector=detector.name,
            detector_score=box.score,
        )
        if any(_iou(provisional, d) > 0.5 for d in keep):
            continue  # already represented by a detection a human touched
        session.add(provisional)
        added.append(provisional)
    session.flush()

    # Embed straight away from the decoded image: one NAS read instead of two.
    to_embed = added + [d for d in keep if d.embedding is None]
    embedded = embed_detections(session, image, pil, to_embed)

    image.person_count = len(keep) + len(added)
    image.detect_model = detector.name
    image.detected_at = dt.datetime.now(dt.UTC)
    image.has_embedding = all(d.embedding is not None for d in keep + added)
    image.embed_model = get_embedder().name if (keep or added) else image.embed_model

    from ..ml.assign import refresh_weak_label

    refresh_weak_label(session, image.id)
    queue.set_progress(session, job, 1, 1)
    queue.complete(session, job)
    if embedded:
        schedule_assign(session, "new detections")
    session.commit()
    log.info(
        "detect image %d: %d new boxes via %s, %d embedded",
        image.id,
        len(added),
        detector.name,
        embedded,
    )


def handle_embed(session: Session, job: Job) -> None:
    """(Re-)embed detections of one image: manual boxes, or after an embedder change."""
    payload: dict[str, Any] = job.payload or {}
    image = load_image(session, int(payload.get("image_id", 0)))
    embedder = get_embedder()

    stmt = select(Detection).where(Detection.image_id == image.id)
    if not payload.get("force"):
        stmt = stmt.where(Detection.embedding.is_(None) | (Detection.embed_model != embedder.name))
    pending = session.execute(stmt).scalars().all()
    if not pending:
        image.has_embedding = True
        queue.complete(session, job)
        session.commit()
        return

    _path, pil = open_source(image)
    count = embed_detections(session, image, pil, list(pending))
    if count == 0:
        raise StageError("no readable crops")
    image.has_embedding = (
        session.execute(
            select(Detection.id)
            .where(Detection.image_id == image.id, Detection.embedding.is_(None))
            .limit(1)
        ).first()
        is None
    )
    image.embed_model = embedder.name
    queue.set_progress(session, job, count, len(pending))
    queue.complete(session, job)
    schedule_assign(session, "re-embedded")
    session.commit()
    log.info("embedded %d detections in image %d", count, image.id)


# --------------------------------------------------------------------- clustering / assignment


def handle_cluster(session: Session, job: Job) -> None:
    from ..ml.assign import apply_weak_labels
    from ..ml.cluster import merge_by_weak_label, pending_count, run_clustering

    payload: dict[str, Any] = job.payload or {}
    embedder = get_embedder()
    if payload.get("refresh_weak_labels"):
        apply_weak_labels(session)

    before = pending_count(session)
    total_clusters = 0
    passes = 0
    # Each pass takes one bounded batch (NxN distance matrix); keep going while the pool
    # shrinks so a large first run does not need dozens of separate jobs.
    while passes < int(payload.get("max_passes", 20)):
        stats = run_clustering(session, embedder, limit=payload.get("limit"))
        passes += 1
        total_clusters += stats.clusters
        queue.set_progress(session, job, before - pending_count(session), max(before, 1))
        session.commit()
        batch = payload.get("limit") or settings.cluster_batch
        if stats.detections < batch or not stats.clusters:
            break
    merged = merge_by_weak_label(session)
    queue.complete(session, job)
    schedule_assign(session, "after clustering")
    session.commit()
    log.info(
        "cluster: %d pass(es), %d new clusters, %d merged by weak label, %d still unclustered",
        passes,
        total_clusters,
        merged,
        pending_count(session),
    )


def handle_assign(session: Session, job: Job) -> None:
    from ..ml.assign import assign_pending, bulk_accept

    payload: dict[str, Any] = job.payload or {}
    embedder = get_embedder()
    totals = {"considered": 0, "confirmed": 0, "suggested": 0, "unmatched": 0}
    after_id = 0
    while True:
        stats, after_id = assign_pending(
            session, embedder, limit=payload.get("limit") or 500, after_id=after_id
        )
        for key in totals:
            totals[key] += getattr(stats, key)
        session.commit()
        if stats.considered == 0 or payload.get("limit"):
            break
    if payload.get("auto_accept", False):
        accepted = bulk_accept(session, min_confidence=settings.auto_accept_confidence)
        if accepted:
            log.info("auto-accepted %d high-confidence suggestions", accepted)
    queue.complete(session, job)
    session.commit()
    log.info("assign: %s", totals)


def handle_calibrate(session: Session, job: Job) -> None:
    """Derive assignment thresholds from the user's own confirmed detections."""
    from ..ml.assign import calibrate_thresholds

    result = calibrate_thresholds(session, get_embedder())
    row = session.get(SettingKV, CALIBRATION_KEY)
    blob = json.dumps(result)
    if row is None:
        session.add(SettingKV(key=CALIBRATION_KEY, value=blob))
    else:
        row.value = blob
    queue.complete(session, job)
    session.commit()
    log.info("calibration: %s", {k: v for k, v in result.items() if k != "histogram"})


# --------------------------------------------------------------------- artist import


def handle_artist_import(session: Session, job: Job) -> None:
    from ..pipeline.artist_rules import apply_rules

    payload: dict[str, Any] = job.payload or {}
    result = apply_rules(
        session, limit=payload.get("limit"), job=job, everything=bool(payload.get("all"))
    )
    queue.complete(session, job)
    session.commit()
    log.info("artist_import: %s", result)


# --------------------------------------------------------------------- export


def handle_export(session: Session, job: Job) -> None:
    from ..pipeline.exporter import export_library

    payload: dict[str, Any] = job.payload or {}
    result = export_library(
        session,
        sidecars=bool(payload.get("sidecars")),
        by=tuple(payload.get("by") or ("character",)),
        limit=payload.get("limit"),
        job=job,
    )
    queue.complete(session, job)
    session.commit()
    log.info("export: %s", result)


# --------------------------------------------------------------------- dedup


_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(values: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(values)
    as_bytes = values.astype(np.uint64).view(np.uint8).reshape(*values.shape, 8)
    return _POPCOUNT8[as_bytes].sum(axis=-1)


def near_duplicate_groups(rows: list[tuple[int, int]], max_distance: int) -> list[list[int]]:
    """Group image ids whose 64-bit pHashes differ in at most ``max_distance`` bits.

    Multi-index hashing: split each hash into ``max_distance + 1`` bands; by pigeonhole any
    two hashes within the distance share at least one identical band, so only hashes in
    the same (band, value) bucket are compared. Union-find joins the matches.
    """
    if not rows:
        return []
    ids = np.asarray([r[0] for r in rows], dtype=np.int64)
    hashes = np.asarray([int(r[1]) & 0xFFFFFFFFFFFFFFFF for r in rows], dtype=np.uint64)
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bands = max(1, max_distance + 1)
    width = 64 // bands
    for band in range(bands):
        shift = np.uint64(band * width)
        bits = 64 - band * width if band == bands - 1 else width
        mask = np.uint64((1 << bits) - 1)
        keys = (hashes >> shift) & mask
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        ends = np.r_[starts[1:], len(order)]
        for start, end in zip(starts, ends, strict=True):
            if end - start < 2:
                continue
            members = order[start:end]
            if len(members) > 5000:  # e.g. thousands of blank images; skip the bucket
                continue
            block = hashes[members]
            dist = _popcount64(block[:, None] ^ block[None, :])
            a_idx, b_idx = np.nonzero(np.triu(dist <= max_distance, k=1))
            for a, b in zip(members[a_idx], members[b_idx], strict=True):
                ra, rb = find(int(a)), find(int(b))
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

    groups: dict[int, list[int]] = {}
    for i in range(len(ids)):
        groups.setdefault(find(i), []).append(int(ids[i]))
    return [sorted(g) for g in groups.values() if len(g) > 1]


def handle_dedup(session: Session, job: Job) -> None:
    """Group near-duplicates as collapsible "versions". Never deletes anything."""
    rows = [
        (int(i), int(h))
        for i, h in session.execute(
            select(Image.id, Image.phash_int).where(Image.phash_int.isnot(None))
        ).all()
    ]
    groups = near_duplicate_groups(rows, settings.dedup_max_distance)
    session.execute(update(Image).where(Image.dup_group.isnot(None)).values(dup_group=None))
    grouped = 0
    for members in groups:
        label = f"dup:{members[0]}"
        for start in range(0, len(members), 1000):
            session.execute(
                update(Image)
                .where(Image.id.in_(members[start : start + 1000]))
                .values(dup_group=label)
            )
        grouped += len(members)
    queue.set_progress(session, job, len(rows), len(rows))
    queue.complete(session, job)
    session.commit()
    log.info("dedup: %d images in %d near-duplicate groups", grouped, len(groups))


# --------------------------------------------------------------------- stats


def compute_stats(session: Session) -> dict[str, Any]:
    """Single aggregate snapshot for the UI header. Cheap enough to refresh on a timer."""
    from ..ml.assign import character_stats
    from ..ml.cluster import pending_count

    def count(stmt) -> int:
        return int(session.execute(select(func.count()).select_from(stmt.subquery())).scalar() or 0)

    data: dict[str, Any] = {
        "images": count(select(Image.id)),
        "missing": count(select(ImagePath.id).where(ImagePath.flag == PathFlag.missing)),
        "corrupt": count(select(ImagePath.id).where(ImagePath.flag == PathFlag.corrupt)),
        "tagged": count(select(Image.id).where(Image.tagged_at.isnot(None))),
        "detected": count(select(Image.id).where(Image.detected_at.isnot(None))),
        "with_people": count(select(Image.id).where(Image.person_count > 0)),
        "detections": count(select(Detection.id)),
        "embedded": count(select(Detection.id).where(Detection.embedding.isnot(None))),
        "inbox": count(select(Detection.id).where(Detection.status == DetectionStatus.unassigned)),
        "suggested": count(
            select(Detection.id).where(Detection.status == DetectionStatus.suggested)
        ),
        "confirmed_characters": count(
            select(Detection.id).where(Detection.status == DetectionStatus.confirmed)
        ),
        "clusters": count(select(Cluster.id)),
        "clusters_new": count(select(Cluster.id).where(Cluster.state == ClusterState.new)),
        "pending_cluster_detections": pending_count(session),
        "duplicates": count(select(Image.id).where(Image.dup_group.isnot(None))),
        "queue": {},
    }
    for row in session.execute(
        select(Job.status, func.count())
        .where(Job.status.in_(["pending", "running", "failed"]))
        .group_by(Job.status)
    ).all():
        data["queue"][row[0].value if hasattr(row[0], "value") else row[0]] = row[1]
    data["characters"] = character_stats(session)
    return data


def handle_stats(session: Session, job: Job) -> None:
    row = session.get(Stats, 1)
    if row is None:
        row = Stats(id=1)
        session.add(row)
    row.data = compute_stats(session)
    row.updated_at = dt.datetime.now(dt.UTC)
    pruned = queue.prune_finished(session)
    queue.complete(session, job)
    session.commit()
    if pruned:
        log.info("pruned %d finished jobs", pruned)


# --------------------------------------------------------------------- registry


HANDLERS: dict[str, Callable[[Session, Job], None]] = {
    JobType.scan.value: handle_scan,
    JobType.rescan.value: handle_scan,
    JobType.backfill.value: handle_backfill,
    JobType.tag.value: handle_tag,
    JobType.detect.value: handle_detect,
    JobType.embed.value: handle_embed,
    JobType.cluster.value: handle_cluster,
    JobType.assign.value: handle_assign,
    JobType.calibrate.value: handle_calibrate,
    JobType.artist_import.value: handle_artist_import,
    JobType.export.value: handle_export,
    JobType.dedup.value: handle_dedup,
    JobType.stats.value: handle_stats,
}


def handler_for(job: Job):
    return HANDLERS.get(job.type.value if hasattr(job.type, "value") else str(job.type))
