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
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..enums import ClusterState, DetectionStatus, JobStatus, JobType, PathFlag
from ..models import Cluster, Detection, Image, ImagePath, Job, SettingKV, Stats
from ..pipeline import queue, scan, tags, thumbs
from ..pipeline.dedup import near_duplicate_groups, regroup_duplicates  # noqa: F401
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
    """Absolute path for an image, validated to stay inside its library mount."""
    return _resolve_path(_candidates(image), video=image.media_kind == "video")


def _candidates(image: Image) -> tuple[str, ...]:
    return tuple(p.path for p in image.paths if p.flag == PathFlag.ok) or tuple(
        p.path for p in image.paths
    )


def _resolve_path(candidates: tuple[str, ...], *, video: bool) -> Path:
    if not candidates:
        raise StageError("image has no known path")
    root = settings.video_path.resolve() if video else library_root()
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
    return _open_picture(picture_source(image))


def picture_source(image: Image) -> tuple[str, ...]:
    """What reading a picture needs, as plain values another thread may use.

    Raises StageError for pictures over the size limits without touching the NAS.
    """
    if image.size_bytes and image.size_bytes > settings.max_image_bytes:
        raise StageError(f"file too large ({image.size_bytes} bytes)")
    if image.width * image.height > settings.max_image_pixels:
        raise StageError(f"pixel budget exceeded ({image.width}x{image.height})")
    return _candidates(image)


def _open_picture(candidates: tuple[str, ...]):
    path = _resolve_path(candidates, video=False)
    try:
        # EXIF orientation, transparency composited on white, CMYK/palette -> RGB:
        # every model sees the image the way a person does (spec section 4).
        return path, to_rgb(open_image(path))
    except ImageReadError as exc:
        raise StageError(str(exc)) from exc


# NAS reads overlap in a few long-lived threads shared by every runner (a pool per batch
# started and stopped threads hundreds of times an hour).
READ_THREADS = 8
# Decoded pictures one runner may have waiting. Artworks are often 35 megapixels (~100 MB
# decoded), so balanced/CPU mode keeps at most 2 ahead; Max GPU mode bumps this to keep
# larger GPU batches fed without stalling on NAS I/O.
READ_AHEAD = 2
READ_AHEAD_GPU_MAX = 6
_readers: ThreadPoolExecutor | None = None


def _reader_pool() -> ThreadPoolExecutor:
    global _readers
    with _lock:
        if _readers is None:
            _readers = ThreadPoolExecutor(max_workers=READ_THREADS, thread_name_prefix="reader")
        return _readers


def _read_one(source: tuple[str, ...]):
    try:
        return _open_picture(source)
    except StageError as exc:
        return exc


def _read_pictures(
    sources: list[tuple[str, ...]],
    *,
    read_ahead: int | None = None,
) -> Iterator:
    """Read and decode pictures (from picture_source()), in order: (path, pil) or the
    StageError per picture.

    Reading runs a little ahead of the caller, so at most ``read_ahead + 1`` decoded
    pictures of this batch are waiting in the read queue.
    """
    ahead = max(1, READ_AHEAD if read_ahead is None else read_ahead)
    pool = _reader_pool()
    rest = iter(sources)
    waiting = deque(pool.submit(_read_one, source) for source in islice(rest, ahead))
    while waiting:
        loaded = waiting.popleft().result()
        upcoming = next(rest, None)
        if upcoming is not None:
            waiting.append(pool.submit(_read_one, upcoming))
        yield loaded


def open_video_frames(image: Image):
    """The frames the models look at for a video (sampled across its whole length)."""
    from ..pipeline.video import sample_frames

    path = resolve_source(image)
    try:
        return path, sample_frames(path, settings.video_sample_frames)
    except ImageReadError as exc:
        raise StageError(str(exc)) from exc


_owned_jobs_local = threading.local()


def set_claimed_callback(cb: Callable[[Sequence[int]], None] | None) -> None:
    """Bind a per-thread callback so ``claim_more`` reports sibling IDs to the heartbeat."""
    _owned_jobs_local.cb = cb


def claim_more(session: Session, job_type: JobType, limit: int) -> list[Job]:
    """ONNX throughput is far better in batches, so opportunistically grab sibling jobs."""
    cb = getattr(_owned_jobs_local, "cb", None)
    extra: list[Job] = []
    while len(extra) < limit:
        more = queue.claim(session, types=[job_type])
        if more is None:
            break
        if cb is not None:
            cb([int(more.id)])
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
    from ..pipeline.video import video_root

    payload: dict[str, Any] = job.payload or {}
    root = Path(payload["root"]) if payload.get("root") else None
    if root is not None:
        resolved = root.resolve()
        lib_root = settings.library_path.resolve()
        vid_root = video_root().resolve()
        if not (resolved.is_relative_to(lib_root) or resolved.is_relative_to(vid_root)):
            raise StageError(f"scan root {root} must stay inside library or video root")
        root = resolved
    try:
        stats = scan.scan(
            session,
            root=root,
            job=job,
            force=bool(payload.get("force") or job.type == JobType.rescan),
            force_missing=bool(payload.get("force_missing")),
        )
    except scan.ScanOffline as exc:
        queue.defer(session, job, queue.OFFLINE_RETRY_SECONDS, str(exc))
        session.commit()
        log.info("scan: %s", exc)
        return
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
        queue.enqueue(session, JobType.series, {}, dedupe_key="series", priority=82)
    if stats.missing:
        queue.enqueue(session, JobType.gc, {"reason": "post-scan"}, dedupe_key="gc", priority=90)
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
    jobs = [job] + claim_more(session, JobType.tag, max(0, settings.effective_batch_images - 1))
    try:
        tagger = get_tagger()
    except Exception:
        for sibling in jobs[1:]:
            queue.release(session, sibling)
        session.commit()
        raise
    thr = tags.effective_thresholds(session)

    # each entry: the job, its image, the source path, and one picture (or a video's frames)
    ready: list[tuple[Job, Image, Path, list[Any]]] = []
    video_frames: dict[int, list] = {}  # image id -> sampled frames, reused for detection
    pictures: list[tuple[Job, Image]] = []
    sources: list[tuple[str, ...]] = []
    for item in jobs:
        try:
            image = load_image(session, int(item.payload["image_id"]))
            if image.media_kind == "video":
                path, frames = open_video_frames(image)
                video_frames[image.id] = frames
                ready.append((item, image, path, [f.image for f in frames]))
                continue
            sources.append(picture_source(image))
        except (StageError, KeyError, TypeError, ValueError) as exc:
            queue.fail_or_wait(session, item, str(exc))  # per-image retry; siblings carry on
            continue
        pictures.append((item, image))
    session.commit()  # a failed people detection below rolls back to here
    # Each picture is used as soon as it is read (thumbnails, people, the tagger's small
    # input) and then let go: never a whole batch of full-size artworks in memory.
    prepare = getattr(tagger, "preprocess", None)
    use_gpu_batch = settings.gpu_max_active and settings.effective_detector_batch_size > 1
    det_batch = settings.effective_detector_batch_size if use_gpu_batch else 1
    read_ahead = READ_AHEAD_GPU_MAX if settings.gpu_max_active else READ_AHEAD
    pending_detect: list[tuple[Image, Any]] = []
    embed_queue: list[tuple[Image, Detection, Any]] = []

    for (item, image), loaded in zip(
        pictures, _read_pictures(sources, read_ahead=read_ahead), strict=True
    ):
        if isinstance(loaded, Exception):
            queue.fail_or_wait(session, item, str(loaded))
            session.commit()
            continue
        path, pil = loaded
        del loaded
        _build_thumbs(path, image, pil)
        if not image.detect_model:
            if det_batch > 1:
                pending_detect.append((image, pil))
                if len(pending_detect) >= det_batch:
                    _detect_batch_collect(session, pending_detect, embed_queue)
                    pending_detect.clear()
            else:
                _detect_people(session, image, partial(detect_image, session, image, pil))
        ready.append((item, image, path, [prepare(pil) if prepare else pil]))
        del pil
    if pending_detect:
        _detect_batch_collect(session, pending_detect, embed_queue)
        pending_detect.clear()
    if embed_queue:
        _embed_collected(session, embed_queue)
    if not ready:
        session.commit()
        return

    from ..ml.wd14 import merge_predictions

    started = time.monotonic()
    try:
        flat = tagger.run([pic for item in ready for pic in item[3]])  # one batched pass
        preds, at = [], 0
        for item in ready:
            preds.append(merge_predictions(flat[at : at + len(item[3])]))
            at += len(item[3])
    except Exception:
        # Do not strand the siblings in "running" until the stale reaper finds them.
        for item, *_rest in ready:
            if item is not job:
                queue.release(session, item)
        session.commit()
        raise
    elapsed = time.monotonic() - started

    for (_job, image, path, _pics), pred in zip(ready, preds, strict=True):
        tags.store_scores(session, image, pred, tagger.key)
        tags.apply_tag_predictions(session, image, pred, thresholds=thr)
        apply_rating(image, pred.rating)
        image.tag_model = tagger.key
        image.tagged_at = dt.datetime.now(dt.UTC)
        if image.media_kind == "video":
            _build_thumbs(path, image, None)  # from the poster frame
        from ..ml.assign import refresh_weak_label

        refresh_weak_label(session, image.id)

    for item, *_rest in ready:
        queue.set_progress(session, item, 1, 1, elapsed=elapsed, remaining=len(ready))
        queue.complete(session, item)
    session.commit()
    log.info("tagged %d images in %.2fs", len(ready), elapsed)

    # Videos: find the people in the frames that are already decoded (pictures were done
    # as they were read).
    for _item, image, _path, _pics in ready:
        if image.media_kind == "video" and not image.detect_model:
            frames = video_frames[image.id]
            _detect_people(session, image, partial(detect_video_frames, session, image, frames))


def _build_thumbs(path: Path, image: Image, decoded) -> None:
    try:
        thumbs.build_thumbs(path, image.id, (settings.thumb_size,), decoded=decoded)
    except Exception as exc:  # non-fatal: the API builds missing thumbnails lazily
        log.warning("thumbnail build failed for image %d: %s", image.id, exc)


def _detect_people(session: Session, image: Image, detect: Callable[[], tuple[int, int]]) -> None:
    """Run detection inside the tag stage and commit it on its own.

    A detection problem only loses the detection (the detect job or a backfill retries
    it), never the tagging; everything before it must be committed already.
    """
    try:
        _added, embedded = detect()
        if embedded:
            schedule_assign(session, "new detections")
        session.commit()
    except Exception as exc:  # noqa: BLE001 - never lose the tagging over detection
        session.rollback()
        log.warning("%s %d: people detection failed: %s", image.media_kind, image.id, exc)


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
            thumbs.write_crop(pil, int(d.image_id), int(d.id), (d.x, d.y, d.w, d.h))
    return len(crops)


def handle_detect(session: Session, job: Job) -> None:
    payload: dict[str, Any] = job.payload or {}
    image = load_image(session, int(payload.get("image_id", 0)))
    if image.media_kind == "video":
        _detect_video(session, job, image, force=bool(payload.get("force")))
        return

    if image.detect_model and not payload.get("force"):  # new pictures: done by the tag stage
        queue.complete(session, job)
        session.commit()
        return
    _path, pil = open_source(image)
    _added, embedded = detect_image(session, image, pil)
    queue.set_progress(session, job, 1, 1)
    queue.complete(session, job)
    if embedded:
        schedule_assign(session, "new detections")
    session.commit()


def detect_image(session: Session, image: Image, pil) -> tuple[int, int]:
    """Find people in an already decoded picture and embed them. Does not commit.

    Returns (boxes added, crops embedded).
    """
    existing = (
        session.execute(select(Detection).where(Detection.image_id == image.id)).scalars().all()
    )
    detector = get_detector()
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
    log.info(
        "detect image %d: %d new boxes via %s, %d embedded",
        image.id,
        len(added),
        detector.name,
        embedded,
    )
    return len(added), embedded


def _detect_video(session: Session, job: Job, image: Image, *, force: bool) -> None:
    """Detect job for a video (re-runs, backfills); new videos are done by the tag stage."""
    if image.detect_model and not force:
        queue.complete(session, job)
        session.commit()
        return
    _path, frames = open_video_frames(image)
    _added, embedded = detect_video_frames(session, image, frames)
    queue.set_progress(session, job, 1, 1)
    queue.complete(session, job)
    if embedded:
        schedule_assign(session, "new detections")
    session.commit()


def _call_detect_batch(detector: Any, pics: list[Any]) -> list[list[Any]]:
    batch_fn = getattr(detector, "detect_batch", None)
    if callable(batch_fn):
        return batch_fn(pics)
    return [detector.detect(pic) for pic in pics]


def _detect_batch_collect(
    session: Session,
    items: list[tuple[Image, Any]],
    embed_queue: list[tuple[Image, Detection, Any]],
) -> None:
    """Detect people across a GPU mini-batch and stage resized crops for one embedder call."""
    if not items:
        return
    try:
        detector = get_detector()
        embedder = get_embedder()
        from ..ml.detect import select_crops

        pics = [pil for _image, pil in items]
        all_boxes = _call_detect_batch(detector, pics)
        prepare_crop = getattr(embedder, "preprocess", None)
        now = dt.datetime.now(dt.UTC)
        new_rows: list[tuple[Image, Detection, Any, tuple[float, float, float, float]]] = []

        for (image, pil), raw_boxes in zip(items, all_boxes, strict=True):
            existing = (
                session.execute(select(Detection).where(Detection.image_id == image.id))
                .scalars()
                .all()
            )
            boxes = select_crops(raw_boxes, pil.width, pil.height)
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
                    continue
                session.add(provisional)
                added.append(provisional)

            todo = added + [d for d in keep if d.embedding is None]
            for d in todo:
                new_rows.append((image, d, pil, (d.x, d.y, d.w, d.h)))

            image.person_count = len(keep) + len(added)
            image.detect_model = detector.name
            image.detected_at = now
            image.has_embedding = not todo

        session.flush()  # assign detection ids for crop cache paths before dropping pil
        for image, d, pil, box in new_rows:
            try:
                crop = read_crop(pil, *box)
            except ImageReadError as exc:
                log.warning("crop failed for detection %s: %s", d.id, exc)
                continue
            with suppress(OSError, ImageReadError):
                thumbs.write_crop(pil, int(image.id), int(d.id), box)
            crop_input = prepare_crop(crop) if callable(prepare_crop) else crop
            embed_queue.append((image, d, crop_input))
        session.commit()
    except Exception as exc:  # noqa: BLE001 - never lose tagging over detection
        session.rollback()
        log.warning("batched people detection failed: %s", exc)


def _embed_collected(session: Session, embed_queue: list[tuple[Image, Detection, Any]]) -> None:
    """Embed every staged crop from a tag batch in one GPU call."""
    if not embed_queue:
        return
    try:
        embedder = get_embedder()
        features = embedder.embed([item[2] for item in embed_queue])
        touched_images: list[Image] = []
        seen_ids: set[int] = set()
        for (image, detection, _crop), feature in zip(embed_queue, features, strict=True):
            detection.embedding = [float(v) for v in feature]
            detection.embed_model = embedder.name
            if image.id not in seen_ids:
                seen_ids.add(image.id)
                touched_images.append(image)

        from ..ml.assign import refresh_weak_label

        for image in touched_images:
            image.has_embedding = (
                session.execute(
                    select(Detection.id)
                    .where(Detection.image_id == image.id, Detection.embedding.is_(None))
                    .limit(1)
                ).first()
                is None
            )
            image.embed_model = embedder.name
            refresh_weak_label(session, image.id)
        schedule_assign(session, "new detections")
        session.commit()
    except Exception as exc:  # noqa: BLE001 - never lose tagging over embedding
        session.rollback()
        log.warning("batched crop embedding failed: %s", exc)


def detect_video_frames(session: Session, image: Image, frames) -> tuple[int, int]:
    """Find people in a video's sampled frames; every box remembers its frame.

    Returns (boxes added, crops embedded). Does not commit.
    """
    existing = (
        session.execute(select(Detection).where(Detection.image_id == image.id)).scalars().all()
    )
    detector = get_detector()
    from ..ml.detect import select_crops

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

    # (score, frame, box) for every person in every sampled frame; the best few per video
    found = []
    frame_boxes = _call_detect_batch(detector, [f.image for f in frames])
    for frame, raw in zip(frames, frame_boxes, strict=True):
        pic = frame.image
        for box in select_crops(raw, pic.width, pic.height):
            found.append((box.score, frame, box))
    found.sort(key=lambda item: item[0], reverse=True)
    found = found[: max(1, settings.detector_max_crops) * 2]

    added: dict[int, list[Detection]] = {}
    for _score, frame, box in found:
        nx, ny, nw, nh = box.normalized(frame.image.width, frame.image.height)
        provisional = Detection(
            image_id=image.id,
            x=nx,
            y=ny,
            w=nw,
            h=nh,
            frame_ms=frame.ms,
            detector=detector.name,
            detector_score=box.score,
        )
        if any(d.frame_ms == frame.ms and _iou(provisional, d) > 0.5 for d in keep):
            continue  # already represented by a detection a human touched
        session.add(provisional)
        added.setdefault(frame.ms, []).append(provisional)
    session.flush()

    # embed all frames' crops across one batched pass while the frames are still decoded
    embedder = get_embedder()
    prepare_crop = getattr(embedder, "preprocess", None)
    staged: list[tuple[Detection, Any]] = []
    for frame in frames:
        todo = added.get(frame.ms, []) + [
            d for d in keep if d.frame_ms == frame.ms and d.embedding is None
        ]
        for d in todo:
            try:
                crop = read_crop(frame.image, d.x, d.y, d.w, d.h)
            except ImageReadError as exc:
                log.warning("crop failed for detection %s: %s", d.id, exc)
                continue
            with suppress(OSError, ImageReadError):
                thumbs.write_crop(frame.image, int(d.image_id), int(d.id), (d.x, d.y, d.w, d.h))
            staged.append((d, prepare_crop(crop) if callable(prepare_crop) else crop))

    embedded = 0
    if staged:
        features = embedder.embed([item[1] for item in staged])
        for (d, _crop), feature in zip(staged, features, strict=True):
            d.embedding = [float(v) for v in feature]
            d.embed_model = embedder.name
            embedded += 1

    live = keep + [d for ds in added.values() for d in ds]
    per_frame: dict[int | None, int] = {}
    for d in live:
        per_frame[d.frame_ms] = per_frame.get(d.frame_ms, 0) + 1
    image.person_count = max(per_frame.values(), default=0)  # people on screen at once
    image.detect_model = detector.name
    image.detected_at = dt.datetime.now(dt.UTC)
    image.has_embedding = all(d.embedding is not None for d in live)
    image.embed_model = get_embedder().name if live else image.embed_model

    from ..ml.assign import refresh_weak_label

    refresh_weak_label(session, image.id)
    count = sum(len(ds) for ds in added.values())
    log.info(
        "detect video %d: %d boxes in %d frames via %s, %d embedded",
        image.id,
        count,
        len(frames),
        detector.name,
        embedded,
    )
    return count, embedded


def _embed_video(session: Session, image: Image, pending: list[Detection]) -> int:
    """(Re-)embed a video's detections, decoding each detection's own frame once."""
    from ..pipeline.video import frame_at

    path = resolve_source(image)
    by_frame: dict[int, list[Detection]] = {}
    for d in pending:
        by_frame.setdefault(int(d.frame_ms or 0), []).append(d)
    count = 0
    for ms, detections in sorted(by_frame.items()):
        try:
            pic = frame_at(path, ms)
        except ImageReadError as exc:
            log.warning("video %d: no frame at %d ms: %s", image.id, ms, exc)
            continue
        count += embed_detections(session, image, pic, detections)
    return count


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

    if image.media_kind == "video":
        count = _embed_video(session, image, list(pending))
    else:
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
    max_passes = min(max(1, int(payload.get("max_passes", 20))), 40)
    # Each pass takes one bounded batch (NxN distance matrix); keep going while the pool
    # shrinks so a large first run does not need dozens of separate jobs.
    while passes < max_passes:
        stats = run_clustering(session, embedder, limit=payload.get("limit"))
        passes += 1
        total_clusters += stats.clusters
        queue.set_progress(session, job, before - pending_count(session), max(before, 1))
        session.commit()
        batch = payload.get("limit") or settings.cluster_batch
        if stats.detections < batch:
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


ASSIGN_REFRESH_PAGES = 20  # reload named characters every 20 pages (10k detections)


def handle_assign(session: Session, job: Job) -> None:
    from ..ml.assign import (
        assign_pending,
        bulk_accept,
        find_character_suggestions,
        named_clusters,
        recheck_character,
    )

    payload: dict[str, Any] = job.payload or {}
    embedder = get_embedder()
    if payload.get("recheck_character") and payload.get("character_tag_id"):
        tag_id = int(payload["character_tag_id"])
        recheck_character(session, embedder, tag_id, job=job)
        find_character_suggestions(session, embedder, tag_id, job=job)
        queue.complete(session, job)
        session.commit()
        return
    totals = {"considered": 0, "confirmed": 0, "suggested": 0, "unmatched": 0}
    after_id = 0
    targets = None
    page = 0
    while True:
        # the named characters (centroids + reference crops) are the expensive part to load;
        # reuse them, refreshing now and then so this pass's own confirmations count
        if targets is None or page % ASSIGN_REFRESH_PAGES == 0:
            targets = named_clusters(session)
        page += 1
        stats, after_id = assign_pending(
            session,
            embedder,
            limit=payload.get("limit") or 500,
            after_id=after_id,
            targets=targets,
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
        session,
        limit=payload.get("limit"),
        job=job,
        everything=bool(payload.get("all")),
        new_only=payload.get("reason") == "post-scan",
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


def handle_dedup(session: Session, job: Job) -> None:
    """Group same-image copies and variants for the Duplicates page (never deletes)."""
    result = regroup_duplicates(session)
    queue.set_progress(session, job, result["considered"], result["considered"])
    queue.complete(session, job)
    session.commit()
    log.info("dedup: %s", result)


# --------------------------------------------------------------------- series


def handle_series(session: Session, job: Job) -> None:
    """Find picture series (comic pages, multi-page posts) in folders that gained files."""
    from ..pipeline.series import detect_series

    payload: dict[str, Any] = job.payload or {}
    result = detect_series(session, everything=bool(payload.get("all")), job=job)
    queue.complete(session, job)
    session.commit()
    log.info("series: %s", result)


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


def handle_gc(session: Session, job: Job) -> None:
    from ..pipeline import gc

    payload: dict[str, Any] = job.payload or {}
    stats = gc.collect_garbage(session, dry_run=bool(payload.get("dry_run")))
    queue.complete(session, job)
    session.commit()
    log.info(
        "gc: freed=%d bytes (thumbs=%d previews=%d crops=%d temp=%d dirs=%d clusters=%d jobs=%d)",
        stats.bytes_freed,
        stats.thumbs_removed,
        stats.previews_evicted,
        stats.crops_removed,
        stats.temp_removed,
        stats.empty_dirs_removed,
        stats.empty_clusters_removed,
        stats.jobs_pruned,
    )


# --------------------------------------------------------------------- registry


def handle_resolve_duplicates(session: Session, job: Job) -> None:
    """ "Delete in all groups" from the Duplicates page (keeps the recommended versions)."""
    from ..pipeline.dup_bulk import resolve_all

    payload: dict[str, Any] = job.payload or {}
    if not settings.allow_delete or not payload.get("confirm"):
        raise StageError("resolve_duplicates requires ALLOW_DELETE=true and confirm=True")
    result = resolve_all(
        session,
        str(payload.get("kind", "similar")),
        merge=bool(payload.get("merge", True)),
        job=job,
    )
    queue.complete(session, job)
    session.commit()
    log.info(
        "resolve_duplicates %s: %s",
        payload.get("kind"),
        {k: v for k, v in result.items() if k != "errors"},
    )


def handle_delete(session: Session, job: Job) -> None:
    """A delete from the UI: move the files (the request already hid the pictures)."""
    from ..pipeline import trash_jobs

    trash_jobs.run(session, job)


# --------------------------------------------------------------------- reverse search


def _skip_job(session: Session, job: Job, reason: str) -> None:
    """Finish a job that must not (or need not) run, saying why."""
    job.status = JobStatus.cancelled
    job.error = reason[:4000]
    job.finished_at = dt.datetime.now(dt.UTC)
    session.flush()


def handle_saucenao(session: Session, job: Job) -> None:
    """Reverse-search one picture on SauceNAO (queued from a grid selection).

    Limits never fail a job: a cool-down sends it, and every search queued behind it, back
    to the queue until the cool-down ends. Switching the feature off, a rejected key or a
    picture that may not be sent ends the job without uploading anything.
    """
    from ..pipeline import saucenao

    payload = job.payload or {}
    image = session.get(Image, int(payload.get("image_id") or 0))
    if image is None:
        _skip_job(session, job, "the picture is gone")
        return
    if not payload.get("refresh") and saucenao.cached(session, image.id) is not None:
        queue.complete(session, job)
        return
    try:
        saucenao.search_image(session, image)
    except saucenao.SauceNaoError as exc:
        if exc.kind in saucenao.WAIT_KINDS:
            active = saucenao.cooldown(session)
            until = (
                dt.datetime.fromisoformat(str(active["until"]))
                if active
                else dt.datetime.now(dt.UTC) + dt.timedelta(seconds=30)
            )
            saucenao.defer_queued(session, until)
            queue.release(session, job)
            job.run_after = until
            job.error = f"waiting: {exc.message}"
            return
        if exc.kind == "unavailable":
            raise StageError(exc.message) from None  # retried with backoff
        _skip_job(session, job, exc.message)
        if exc.kind in ("disabled", "no_key", "bad_key"):
            saucenao.cancel_queued(session, exc.message)
        return
    queue.complete(session, job)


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
    JobType.resolve_duplicates.value: handle_resolve_duplicates,
    JobType.series.value: handle_series,
    JobType.saucenao.value: handle_saucenao,
    JobType.delete.value: handle_delete,
    JobType.gc.value: handle_gc,
}


def handler_for(job: Job):
    return HANDLERS.get(job.type.value if hasattr(job.type, "value") else str(job.type))
