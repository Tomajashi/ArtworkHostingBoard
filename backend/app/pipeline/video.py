"""Videos: identity, probing and frame sampling (PyAV, which bundles FFmpeg).

Videos live in their own library root (``VIDEO_PATH``, default ``/videos``) and share the
``images`` table with ``media_kind = "video"``, so tags, characters, collections, search and
favourites work for them unchanged. The models never see a video: the worker samples a
handful of frames and treats each one as a picture.

Hashing a multi-gigabyte file over SMB would make every scan crawl, so a video's identity is
a *quick hash*: size plus three 1 MiB slices (start, middle, end). Renames and moves keep
their tags the same way images do.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import imagehash
from PIL import Image

from ..settings import settings
from .hashing import ImageReadError, Probe, to_rgb, to_signed64

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".m4v",
        ".mkv",
        ".webm",
        ".mov",
        ".avi",
        ".wmv",
        ".flv",
        ".mpg",
        ".mpeg",
        ".ts",
        ".m2ts",
    }
)
MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".wmv": "video/x-ms-wmv",
    ".flv": "video/x-flv",
    ".mpg": "video/mpeg",
    ".mpeg": "video/mpeg",
    ".ts": "video/mp2t",
    ".m2ts": "video/mp2t",
}
_SLICE = 1 << 20


class VideoReadError(ImageReadError):
    """The file is not a decodable video."""


@dataclass(slots=True)
class Frame:
    ms: int  # presentation time of this exact frame
    image: Image.Image  # RGB


def is_video(path: Path | str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def video_root() -> Path:
    return settings.video_path


def videos_enabled() -> bool:
    try:
        return settings.video_path.is_dir()
    except OSError:
        return False


def quick_hash(path: Path, size: int | None = None) -> str:
    """sha256 of the size and three 1 MiB slices: stable identity without reading it all."""
    size = path.stat().st_size if size is None else size
    h = hashlib.sha256(b"video-v1:" + str(size).encode())
    with path.open("rb") as fh:
        for offset in sorted({0, max(0, size // 2 - _SLICE // 2), max(0, size - _SLICE)}):
            fh.seek(offset)
            h.update(fh.read(_SLICE))
    return h.hexdigest()


def _open(path: Path):
    import av  # imported lazily: only scans and workers that meet a video need FFmpeg

    try:
        container = av.open(str(path), metadata_errors="ignore")
    except Exception as exc:  # av.error.* and OSError
        raise VideoReadError(f"cannot open video: {exc}") from exc
    stream = next(iter(container.streams.video), None)
    if stream is None:
        container.close()
        raise VideoReadError("no video stream")
    stream.thread_type = "AUTO"
    return container, stream


def _duration_ms(container, stream) -> int:
    if container.duration:
        return int(container.duration / 1000)  # AV_TIME_BASE is microseconds
    if stream.duration and stream.time_base:
        return int(stream.duration * stream.time_base * 1000)
    return 0


def _seek_decode(container, stream, ms: int, *, exact: bool) -> Frame | None:
    """The keyframe at or before ``ms`` (fast), or the frame shown at ``ms`` (exact)."""
    target = max(0, ms) / 1000.0
    if stream.time_base:
        try:
            container.seek(int(target / stream.time_base), stream=stream, backward=True)
        except Exception:  # unseekable stream: decode from the start
            container.seek(0)
    last: Frame | None = None
    for frame in container.decode(stream):
        t = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
        current = Frame(ms=int(round(t * 1000)), image=to_rgb(frame.to_image()))
        if not exact or t + 0.0005 >= target:
            return current
        last = current
    return last


def sample_frames(path: Path, count: int | None = None) -> list[Frame]:
    """``count`` frames spread over the whole video (keyframes, so seeking stays cheap)."""
    count = max(1, count or settings.video_sample_frames)
    container, stream = _open(path)
    try:
        duration = _duration_ms(container, stream)
        frames: list[Frame] = []
        seen: set[int] = set()
        for i in range(count):
            frame = _seek_decode(container, stream, int(duration * (i + 0.5) / count), exact=False)
            if frame is not None and frame.ms not in seen:
                seen.add(frame.ms)
                frames.append(frame)
    except VideoReadError:
        raise
    except Exception as exc:
        raise VideoReadError(f"decode failed: {exc}") from exc
    finally:
        container.close()
    if not frames:
        raise VideoReadError("no decodable frames")
    return frames


def frame_at(path: Path, ms: int) -> Image.Image:
    """The frame shown at ``ms`` (used to render detection crops and previews)."""
    container, stream = _open(path)
    try:
        frame = _seek_decode(container, stream, ms, exact=True)
    except Exception as exc:
        raise VideoReadError(f"decode failed: {exc}") from exc
    finally:
        container.close()
    if frame is None:
        raise VideoReadError(f"no frame at {ms} ms")
    return frame.image


def poster_frame(path: Path) -> Image.Image:
    """A representative still: the keyframe ~10 % in (past black openings and logos)."""
    container, stream = _open(path)
    try:
        duration = _duration_ms(container, stream)
        frame = _seek_decode(container, stream, int(duration * 0.1), exact=False)
    except Exception as exc:
        raise VideoReadError(f"decode failed: {exc}") from exc
    finally:
        container.close()
    if frame is None:
        raise VideoReadError("no decodable frames")
    return frame.image


def probe_video(path: Path, *, want_thumb: int | None = None) -> Probe:
    """Identity, size, duration and a poster frame, reading only a few MiB of the file."""
    try:
        size_bytes = path.stat().st_size
        sha = quick_hash(path, size_bytes)
    except OSError as exc:
        raise VideoReadError(f"read failed: {exc}") from exc
    container, stream = _open(path)
    try:
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        duration = _duration_ms(container, stream)
        frame = _seek_decode(container, stream, int(duration * 0.1), exact=False)
    except Exception as exc:
        raise VideoReadError(f"decode failed: {exc}") from exc
    finally:
        container.close()
    if frame is None:
        raise VideoReadError("no decodable frames")
    still = frame.image
    width, height = width or still.width, height or still.height
    phash = str(imagehash.phash(still, hash_size=8))
    thumb = None
    if want_thumb:
        thumb = still.copy()
        thumb.thumbnail((want_thumb, want_thumb), Image.Resampling.LANCZOS)
    return Probe(
        width=width,
        height=height,
        fmt=path.suffix.lstrip(".").lower(),
        size_bytes=size_bytes,
        has_alpha=False,
        sha256=sha,
        phash=phash,
        phash_int=to_signed64(int(phash, 16)),
        thumb=thumb,
        kind="video",
        duration_ms=duration,
    )
