"""Thumbnail / preview generation. Written under /data/thumbs, never next to the source."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from ..settings import settings
from .hashing import encode_jpeg, to_rgb

log = logging.getLogger(__name__)

try:  # optional: libvips is much cheaper on huge libraries, available in the container
    import pyvips  # type: ignore

    HAVE_VIPS = True
except Exception:  # pragma: no cover - depends on system lib
    HAVE_VIPS = False


def thumb_path(image_id: int, size: int) -> Path:
    """Sharded path so no single directory grows to 500k entries."""
    shard = image_id % 1000
    return settings.thumb_dir / f"{shard:03d}" / f"{image_id}_{size}.jpg"


def ensure_dirs() -> None:
    settings.thumb_dir.mkdir(parents=True, exist_ok=True)
    settings.cache_dir.mkdir(parents=True, exist_ok=True)


def _resize_vips(src: Path, size: int) -> bytes | None:
    if not HAVE_VIPS:
        return None
    try:  # pragma: no cover - exercised only in the container
        img = pyvips.new_thumbnail(str(src), size, size, crop="attention")
        return img.write_to_buffer(".jpg", Q=82, strip=True)
    except Exception as exc:  # pragma: no cover
        log.debug("pyvips thumbnail failed, falling back to Pillow: %s", exc)
        return None


def build_thumbs(src: Path, image_id: int, sizes: tuple[int, ...] = (256, 1280)) -> list[Path]:
    """Generate every requested thumbnail size. Idempotent."""
    ensure_dirs()
    made: list[Path] = []
    for size in sizes:
        out = thumb_path(image_id, size)
        if out.exists():
            made.append(out)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        blob = _resize_vips(src, size)
        if blob is None:
            with Image.open(src) as img:
                rgb = to_rgb(img)
            rgb.thumbnail((size, size), Image.LANCZOS)
            blob = encode_jpeg(rgb)
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(out)
        made.append(out)
    return made


def crop_jpeg(src: Path, x: float, y: float, w: float, h: float, size: int = 224) -> bytes:
    """Crop thumbnail for the character inbox grid."""
    from .hashing import read_crop

    with Image.open(src) as img:
        rgb = to_rgb(img)
        piece = read_crop(rgb, x, y, w, h)
    piece.thumbnail((size, size), Image.LANCZOS)
    return encode_jpeg(piece, quality=85)
