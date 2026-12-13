"""Image decoding, hashing and probing. The library is read-only: we never write here."""

from __future__ import annotations

import hashlib
import io
import logging
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

from ..settings import settings

log = logging.getLogger(__name__)

# Pillow refuses to decode absurdly large images; keep a hard ceiling.
Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif", ".bmp", ".heic", ".heif", ".tif", ".tiff"}
)

# Register extra decoders when available; failures are non-fatal.
try:  # HEIF / HEIC / AVIF
    from pillow_heif import register_avif_opener, register_heif_opener

    register_heif_opener()
    register_avif_opener()
except Exception:  # pragma: no cover - optional dependency
    with suppress(Exception):
        from pillow_heif import register_heif_opener

        register_heif_opener()

with suppress(Exception):  # AVIF on Pillow >= 11.3 ships built-in; older builds need this plugin
    import pillow_avif  # noqa: F401


@dataclass(slots=True)
class Probe:
    width: int
    height: int
    fmt: str
    size_bytes: int
    has_alpha: bool
    sha256: str
    phash: str
    phash_int: int
    thumb: Image.Image | None = None  # small RGB rendition, so the grid works pre-tagging
    kind: str = "image"  # or "video"
    duration_ms: int | None = None


class ImageReadError(Exception):
    """Unreadable / corrupt / over-limit source file."""


def to_signed64(value: int) -> int:
    """Fold a 64-bit unsigned hash into the signed range both backends can store.

    A 16-hex-char phash can exceed ``2**63 - 1``, which neither SQLite nor Postgres
    can bind into a BIGINT. Compare values with ``(a ^ b) & 0xFFFFFFFFFFFFFFFF`` if
    bit distance is ever needed.
    """
    value &= 0xFFFFFFFFFFFFFFFF
    return value - (1 << 64) if value >= (1 << 63) else value


def _dct_ii_1d(x: np.ndarray, axis: int) -> np.ndarray:
    """Unnormalized 1D DCT-II matching ``scipy.fftpack.dct`` via Makhoul's real-FFT identity."""
    x = np.asarray(x, dtype=np.float64)
    if axis != -1:
        x = np.swapaxes(x, axis, -1)
    n = x.shape[-1]
    reordered = np.empty_like(x)
    reordered[..., : (n + 1) // 2] = x[..., ::2]
    reordered[..., (n + 1) // 2 :] = x[..., 1::2][..., ::-1]
    spectrum = np.fft.fft(reordered, axis=-1)
    weights = 2.0 * np.exp(-1j * np.pi * np.arange(n) / (2 * n))
    out = np.real(spectrum * weights)
    return out if axis == -1 else np.swapaxes(out, axis, -1)


def phash_image(img: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Compute a 64-bit DCT perceptual hash matching ``imagehash.phash`` without SciPy."""
    if hash_size < 2:
        raise ValueError("Hash size must be greater than or equal to 2")
    img_size = hash_size * highfreq_factor
    gray = img.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    dct = _dct_ii_1d(_dct_ii_1d(pixels, axis=0), axis=1)
    dct_low_freq = dct[:hash_size, :hash_size]
    med = np.median(dct_low_freq)
    diff = dct_low_freq > med
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size) // 4
    return f"{val:0{hex_len}x}"


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while block := fh.read(chunk):
                h.update(block)
    except OSError as exc:
        raise ImageReadError(f"read failed: {exc}") from exc
    return h.hexdigest()


def _apply_orientation(img: Image.Image) -> Image.Image:
    try:
        return ImageOps.exif_transpose(img)
    except Exception:  # pragma: no cover - malformed EXIF
        return img


def to_rgb(img: Image.Image) -> Image.Image:
    """Normalise for inference: honour orientation, flatten alpha onto white, drop CMYK/palette."""
    img = _apply_orientation(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def open_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as src:
            src.load()
            return src.copy()
    except Image.DecompressionBombError as exc:
        raise ImageReadError(f"decompression bomb: {exc}") from exc
    except Exception as exc:
        raise ImageReadError(f"decode failed: {exc}") from exc


def probe(path: Path, *, want_thumb: int | None = None) -> Probe:
    """Content hash + metadata + perceptual hash (+ small thumbnail).

    Streams SHA-256 in 1 MiB chunks so hashing large files never holds up to
    ``max_image_bytes`` in memory. JPEGs decode at reduced ``draft`` scale because
    a pHash and thumbnail never need full resolution.
    """
    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        raise ImageReadError(f"stat failed: {exc}") from exc
    if size_bytes > settings.max_image_bytes:
        raise ImageReadError(f"file too large ({size_bytes} bytes)")
    sha = sha256_file(path)

    thumb: Image.Image | None = None
    try:
        with Image.open(path) as img:
            width, height = img.size
            fmt = (img.format or path.suffix.lstrip(".")).lower()
            has_alpha = img.mode in ("RGBA", "LA", "PA") or (
                img.mode == "P" and "transparency" in img.info
            )
            if width * height > settings.max_image_pixels:
                raise ImageReadError(f"too many pixels ({width}x{height})")
            if img.format == "JPEG":
                target = max(want_thumb or 0, 64)
                img.draft("RGB", (target, target))
            img.load()
            rgb = to_rgb(img)
            phash = phash_image(rgb, hash_size=8)
            if want_thumb:
                rgb.thumbnail((want_thumb, want_thumb), Image.Resampling.LANCZOS)
                thumb = rgb
    except ImageReadError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageReadError(f"decompression bomb: {exc}") from exc
    except Exception as exc:
        raise ImageReadError(f"decode failed: {exc}") from exc

    return Probe(
        width=width,
        height=height,
        fmt=fmt,
        size_bytes=size_bytes,
        has_alpha=has_alpha,
        sha256=sha,
        phash=phash,
        phash_int=to_signed64(int(phash, 16)),
        thumb=thumb,
    )


def exif_summary(path: Path) -> dict[str, str]:
    """Small, safe subset of EXIF for the detail view."""
    out: dict[str, str] = {}
    try:
        with Image.open(path) as img:
            raw = img.getexif()
    except Exception:
        return out
    if not raw:
        return out
    tags = {v: k for k, v in ExifTags.TAGS.items()}
    for key in ("Make", "Model", "Software", "DateTime", "Artist", "Copyright"):
        tag_id = tags.get(key)
        if tag_id and tag_id in raw:
            out[key] = str(raw[tag_id])[:256]
    return out


def embedded_text(path: Path) -> dict[str, str]:
    """EXIF summary and PNG text chunks with ONE open of the file (a NAS round trip each)."""
    out: dict[str, str] = {}
    try:
        with Image.open(path) as img:
            raw = img.getexif()
            info = img.info or {}
    except Exception:
        return out
    if raw:
        tags = {v: k for k, v in ExifTags.TAGS.items()}
        for key in ("Make", "Model", "Software", "DateTime", "Artist", "Copyright"):
            tag_id = tags.get(key)
            if tag_id and tag_id in raw:
                out[key] = str(raw[tag_id])[:256]
    if path.suffix.lower() == ".png":
        out.update({str(k): str(v)[:2000] for k, v in info.items() if isinstance(v, str)})
    return out


def png_text_chunks(path: Path) -> dict[str, str]:
    """PNG tEXt chunks (PixivUtil2/gallery-dl often write artist info here)."""
    try:
        with Image.open(path) as img:
            info = img.info or {}
    except Exception:
        return {}
    return {str(k): str(v)[:2000] for k, v in info.items() if isinstance(v, str)}


def read_crop(
    img: Image.Image, x: float, y: float, w: float, h: float, pad: float = 0.05
) -> Image.Image:
    """Crop a normalised bbox out of an image with a little padding."""
    W, H = img.size
    px = max(0, int((x - pad * w) * W))
    py = max(0, int((y - pad * h) * H))
    pw = min(W - px, int((w + 2 * pad * w) * W))
    ph = min(H - py, int((h + 2 * pad * h) * H))
    if pw < 1 or ph < 1:
        raise ImageReadError("crop outside image")
    return img.crop((px, py, px + pw, py + ph))


def encode_jpeg(img: Image.Image, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
    return buf.getvalue()
