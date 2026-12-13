"""Thumbnail / preview / crop generation. Written under /data, never next to the source."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import suppress
from pathlib import Path

from PIL import Image

from ..settings import settings
from .hashing import encode_jpeg, read_crop, to_rgb

log = logging.getLogger(__name__)

try:  # optional: libvips is much cheaper on huge files, available in the container
    import pyvips  # type: ignore

    HAVE_VIPS = True
except Exception:  # pragma: no cover - depends on system lib
    HAVE_VIPS = False


ALLOWED_CROP_SIZES: frozenset[int] = frozenset({96, 160, 224, 384})


def thumb_path(image_id: int, size: int) -> Path:
    """Sharded path so no single directory grows to 500k entries."""
    shard = image_id % 1000
    return settings.thumb_dir / f"{shard:03d}" / f"{image_id}_{size}.jpg"


def crop_path(image_id: int, detection_id: int, size: int) -> Path:
    shard = detection_id % 1000
    return settings.crop_dir / f"{shard:03d}" / f"{image_id}_{detection_id}_{size}.jpg"


def ensure_dirs() -> None:
    settings.thumb_dir.mkdir(parents=True, exist_ok=True)
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    settings.crop_dir.mkdir(parents=True, exist_ok=True)


def _atomic_write(out: Path, blob: bytes) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(blob)
    tmp.replace(out)


def write_thumb(img: Image.Image, image_id: int, size: int) -> Path:
    """Write an already-decoded image as a ``size``-bounded JPEG (aspect ratio kept)."""
    out = thumb_path(image_id, size)
    rgb = to_rgb(img) if img.mode != "RGB" else img
    if max(rgb.size) > size:
        rgb = rgb.copy()
        rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
    _atomic_write(out, encode_jpeg(rgb))
    return out


def _resize_vips(src: Path, size: int) -> bytes | None:
    if not HAVE_VIPS:
        return None
    try:  # pragma: no cover - exercised only in the container
        # Fit inside size x size without cropping; previews must show the whole artwork.
        img = pyvips.Image.thumbnail(str(src), size, height=size, size="down")
        if img.hasalpha():
            img = img.flatten(background=[255, 255, 255])
        return img.write_to_buffer(".jpg", Q=82, strip=True)
    except Exception as exc:  # pragma: no cover
        log.debug("pyvips thumbnail failed, falling back to Pillow: %s", exc)
        return None


def build_thumbs(
    src: Path,
    image_id: int,
    sizes: tuple[int, ...] = (256, 1280),
    *,
    decoded: Image.Image | None = None,
) -> list[Path]:
    """Generate every requested size. Idempotent; reuses ``decoded`` to avoid a NAS re-read."""
    from .video import is_video, poster_frame

    ensure_dirs()
    made: list[Path] = []
    for size in sizes:
        out = thumb_path(image_id, size)
        if out.exists():
            made.append(out)
            continue
        if decoded is None and is_video(src):
            decoded = poster_frame(src)
        if decoded is not None:
            made.append(write_thumb(decoded, image_id, size))
            continue
        blob = _resize_vips(src, size)
        if blob is None:
            with Image.open(src) as img:
                if img.format == "JPEG":
                    img.draft("RGB", (size, size))
                rgb = to_rgb(img)
            rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
            blob = encode_jpeg(rgb)
        _atomic_write(out, blob)
        made.append(out)
    return made


def write_crop(img: Image.Image, image_id: int, detection_id: int, box, size: int = 224) -> Path:
    """Cache a detection crop from an image already in memory."""
    piece = read_crop(img, box[0], box[1], box[2], box[3])
    piece.thumbnail((size, size), Image.Resampling.LANCZOS)
    out = crop_path(image_id, detection_id, size)
    _atomic_write(out, encode_jpeg(piece, quality=85))
    return out


def crop_jpeg(
    src: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    size: int = 224,
    detection_id=None,
    frame_ms: int | None = None,
    image_id: int | None = None,
) -> bytes:
    """Crop thumbnail for the character inbox grid (cached under /data/crops)."""
    if detection_id is not None and image_id is not None:
        cached = crop_path(int(image_id), int(detection_id), size)
        if cached.is_file():
            return cached.read_bytes()
    if frame_ms is not None:  # a video: the frame the detection was found in
        from .video import frame_at

        rgb = frame_at(src, frame_ms)
    else:
        with Image.open(src) as img:
            rgb = to_rgb(img)
    piece = read_crop(rgb, x, y, w, h)
    piece.thumbnail((size, size), Image.Resampling.LANCZOS)
    blob = encode_jpeg(piece, quality=85)
    if detection_id is not None and image_id is not None:
        with suppress(OSError):  # the cache is best-effort
            _atomic_write(crop_path(int(image_id), int(detection_id), size), blob)
    return blob


def drop_crop_cache(detection_id: int) -> None:
    shard = f"{detection_id % 1000:03d}"
    for pattern in (f"{shard}/*_{detection_id}_*.jpg", f"{shard}/{detection_id}_*.jpg"):
        for path in settings.crop_dir.glob(pattern):
            with suppress(OSError):
                path.unlink()
