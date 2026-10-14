"""Pipeline stages: one handler per job type.

Every handler re-reads its state from the DB rather than trusting the job payload, so a
crashed worker can simply retry, and re-running a stage never overwrites a human decision.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..enums import DetectionStatus, JobType, PathFlag
from ..models import Cluster, Detection, Image, ImagePath, Job, Stats
from ..pipeline import queue, scan, tags, thumbs
from ..pipeline.hashing import ImageReadError, open_image, read_crop
from ..settings import settings

log = logging.getLogger(__name__)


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

            _tagger = Wd14Tagger()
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
    with _lock:
        _tagger = _detector = _embedder = None


# --------------------------------------------------------------------- shared helpers


def library_root() -> Path:
    return settings.library_path.resolve()


def resolve_source(image: Image) -> Path:
    """Absolute path for an image, validated to stay inside the library mount."""
    raw = image.best_path
    if not raw:
        raise StageError("image has no known path")
    try:
        resolved = Path(raw).resolve(strict=False)
    except OSError as exc:
        raise StageError(f"cannot resolve {raw}: {exc}") from exc
    root = library_root()
    if root != resolved and root not in resolved.parents:
        raise StageError(f"path {raw} escapes the library root")
    if not resolved.is_file():
        raise StageError(f"missing file {raw}")
    return resolved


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
        return path, open_image(path)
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


# --------------------------------------------------------------------- scan


def handle_scan(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    root = Path(payload["root"]) if payload.get("root") else None
    stats = scan.scan(session, root=root, job=job)
    session.commit()
    if payload.get("backfill", True):
        queue.enqueue(
            session, JobType.cluster, {"reason": "post-scan"}, dedupe_key="cluster", priority=70
        )
    log.info(
        "scan: walked=%d new=%d moved=%d missing=%d unreadable=%d",
        stats.walked,
        stats.new_images,
        stats.moved,
        stats.missing,
        stats.unreadable,
    )


def handle_backfill(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    stages = tuple(payload.get("stages", ("tag", "detect", "embed")))
    count = scan.enqueue_missing_work(session, stages, limit=payload.get("limit"))
    log.info("backfill queued %d jobs", count)


# --------------------------------------------------------------------- tagging


def handle_tag(session: Session, job: Job) -> None:
    jobs = [job] + claim_more(session, JobType.tag, settings.batch_images - 1)
    tagger = get_tagger()
    thr = tags.effective_thresholds(session)

    ready: list[tuple[Job, Image, Path, Any]] = []
    for item in jobs:
        try:
            image = load_image(session, int(item.payload["image_id"]))
            path, pil = open_source(image)
        except (StageError, KeyError, TypeError) as exc:
            queue.fail(session, item, str(exc))
            continue
        ready.append((item, image, path, pil))
    if not ready:
        session.commit()
        return

    started = time.monotonic()
    preds = tagger.run([item[3] for item in ready])
    elapsed = time.monotonic() - started

    for (_job, image, path, _pil), pred in zip(ready, preds, strict=False):
        tags.store_scores(session, image, pred, tagger.key)
        tags.apply_tag_predictions(session, image, pred, thresholds=thr)
        apply_rating(image, pred.rating)
        image.tag_model = tagger.key
        image.tagged_at = dt.datetime.now(dt.UTC)
        try:
            thumbs.build_thumbs(path, image.id, (settings.thumb_size, settings.preview_size))
        except Exception as exc:  # non-fatal: the API falls back to the original file
            log.warning("thumbnail build failed for image %d: %s", image.id, exc)

    for item, _image, _path, _pil in ready:
        queue.set_progress(session, item, 1, 1, elapsed=elapsed, remaining=len(ready))
        queue.complete(session, item)
    session.commit()
    log.info("tagged %d images in %.2fs", len(ready), elapsed)


# --------------------------------------------------------------------- detection


def _iou(a, b) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def handle_detect(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    image = load_image(session, int(payload.get("image_id", 0)))

    existing = (
        session.execute(select(Detection).where(Detection.image_id == image.id)).scalars().all()
    )
    if existing and not payload.get("force"):
        queue.complete(session, job)
        session.commit()
        return

    detector = get_detector()
    _path, pil = open_source(image)
    from ..ml.detect import select_crops

    boxes = select_crops(detector.detect(pil), pil.width, pil.height)

    # Confirmed/ignored/rejected detections survive a re-detect; unassigned ones are replaced.
    keep = [d for d in existing if d.status != DetectionStatus.unassigned]
    for d in existing:
        if d.status == DetectionStatus.unassigned:
            session.delete(d)
    session.flush()

    added = 0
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
        added += 1

    image.person_count = len(keep) + added
    image.detect_model = detector.name
    image.detected_at = dt.datetime.now(dt.UTC)
    if image.person_count == 0:
        image.has_embedding = True  # nothing left to embed

    queue.set_progress(session, job, 1, 1)
    queue.complete(session, job)
    session.commit()
    log.info("detect image %d: %d boxes via %s", image.id, added, detector.name)


# --------------------------------------------------------------------- embedding


def handle_embed(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    image = load_image(session, int(payload.get("image_id", 0)))
    embedder = get_embedder()

    pending = (
        session.execute(
            select(Detection).where(Detection.image_id == image.id, Detection.embedding.is_(None))
        )
        .scalars()
        .all()
    )
    if not pending:
        image.has_embedding = True
        queue.complete(session, job)
        session.commit()
        return

    _path, pil = open_source(image)
    crops = []
    for d in pending:
        try:
            crop = read_crop(pil, d.x, d.y, d.w, d.h)
        except ImageReadError as exc:
            log.warning("crop failed for detection %d: %s", d.id, exc)
            continue
        crops.append((d, crop))
    if not crops:
        queue.fail(session, job, "no readable crops")
        return

    features = embedder.embed([crop for _d, crop in crops])
    for (d, _crop), feature in zip(crops, features, strict=False):
        d.embedding = [float(v) for v in feature]
        d.embed_model = embedder.name
    remaining = session.execute(
        select(Detection.id)
        .where(Detection.image_id == image.id, Detection.embedding.is_(None))
        .limit(1)
    ).first()
    image.has_embedding = remaining is None

    queue.set_progress(session, job, len(crops), len(pending))
    queue.complete(session, job)
    session.commit()
    log.info("embedded %d detections in image %d", len(crops), image.id)


# --------------------------------------------------------------------- clustering / assignment


def handle_cluster(session: Session, job: Job) -> None:
    from ..ml.cluster import pending_count, run_clustering

    embedder = get_embedder()
    before = pending_count(session)
    stats = run_clustering(session, embedder, limit=(job.payload or {}).get("limit"))
    queue.set_progress(session, job, before - pending_count(session), max(before, 1))
    queue.complete(session, job)
    session.commit()
    log.info(
        "cluster: %d detections -> %d clusters (%d named, %d noise)",
        stats.detections,
        stats.clusters,
        stats.named,
        stats.noise,
    )


def handle_assign(session: Session, job: Job) -> None:
    from ..ml.assign import assign_pending

    payload: dict[str, Any] = job.payload or {}
    embedder = get_embedder()
    stats = assign_pending(session, embedder, limit=payload.get("limit"))
    if payload.get("auto_accept", False):
        from ..ml.assign import bulk_accept

        accepted = bulk_accept(session, min_confidence=settings.auto_accept_confidence)
        if accepted:
            log.info("auto-accepted %d high-confidence suggestions", accepted)
    queue.complete(session, job)
    session.commit()
    log.info(
        "assign: considered=%d confirmed=%d suggested=%d unmatched=%d",
        stats.considered,
        stats.confirmed,
        stats.suggested,
        stats.unmatched,
    )


# --------------------------------------------------------------------- artist import


def handle_artist_import(session: Session, job: Job) -> None:
    from ..pipeline.artist_rules import apply_rules

    payload: dict[str, Any] = job.payload or {}
    result = apply_rules(session, limit=payload.get("limit"))
    queue.complete(session, job)
    session.commit()
    log.info("artist_import: %s", result)


# --------------------------------------------------------------------- export


def handle_export(session: Session, job: Job) -> None:
    from ..pipeline.exporter import export_library

    payload: dict[str, Any] = job.payload or {}
    result = export_library(
        session,
        sidecar_dir=payload.get("sidecar_dir"),
        webp=payload.get("webp", False),
        limit=payload.get("limit"),
        job=job,
    )
    queue.complete(session, job)
    session.commit()
    log.info("export: %s", result)


# --------------------------------------------------------------------- dedup


def handle_dedup(session: Session, job: Job) -> None:
    """Group near-duplicates by perceptual hash. Never deletes anything."""
    rows = session.execute(
        select(Image.id, Image.phash_int)
        .where(Image.phash_int.isnot(None))
        .order_by(Image.phash_int)
    ).all()
    by_hash: dict[int, list[int]] = {}
    for _image_id, phash_int in rows:
        by_hash.setdefault(int(phash_int), []).append(_image_id)

    grouped = 0
    for ids in by_hash.values():
        if len(ids) < 2:
            continue
        group = f"phash:{ids[0]}"
        for image_id in ids:
            image = session.get(Image, image_id)
            if image is not None:
                image.dup_group = group
        grouped += len(ids)

    queue.set_progress(session, job, len(rows), len(rows))
    queue.complete(session, job)
    session.commit()
    log.info(
        "dedup: %d images in %d exact-phash groups",
        grouped,
        sum(1 for v in by_hash.values() if len(v) > 1),
    )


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
        "tagged": count(select(Image.id).where(Image.tagged_at.isnot(None))),
        "with_people": count(select(Image.id).where(Image.person_count > 0)),
        "detections": count(select(Detection.id)),
        "inbox": count(select(Detection.id).where(Detection.status == DetectionStatus.unassigned)),
        "suggested": count(
            select(Detection.id).where(Detection.status == DetectionStatus.suggested)
        ),
        "confirmed_characters": count(
            select(Detection.id).where(Detection.status == DetectionStatus.confirmed)
        ),
        "clusters": count(select(Cluster.id)),
        "pending_cluster_detections": pending_count(session),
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
    queue.complete(session, job)
    session.commit()


# --------------------------------------------------------------------- registry


HANDLERS: dict[str, Callable[[Session, Job], None]] = {
    JobType.scan.value: handle_scan,
    JobType.backfill.value: handle_backfill,
    JobType.tag.value: handle_tag,
    JobType.detect.value: handle_detect,
    JobType.embed.value: handle_embed,
    JobType.cluster.value: handle_cluster,
    JobType.assign.value: handle_assign,
    JobType.artist_import.value: handle_artist_import,
    JobType.export.value: handle_export,
    JobType.dedup.value: handle_dedup,
    JobType.stats.value: handle_stats,
}


def handler_for(job: Job):
    return HANDLERS.get(job.type.value if hasattr(job.type, "value") else str(job.type))
