"""Rust accelerators (``backend/native``, importable as ``board_native``).

Most of the heavy lifting in this app was native code all along: ONNX Runtime runs the
models, Pillow/libvips decode and resize, OpenSSL hashes, numpy does the matrix maths. The
Rust module only replaces the places where Python itself was the bottleneck:

* duplicate grouping - pHash candidates and the pixel-by-pixel thumbnail verification
  (``pipeline/dedup.py``), which ran on one core at about a millisecond per pair;
* OPTICS clustering of character crops (``ml/cluster.py``), where scikit-learn loops over
  the points in Python.

The module is optional. Without it (a plain ``pip install -e backend`` on a machine with no
Rust toolchain, or ``NATIVE_ACCEL=false``) the callers use their pure-Python versions,
which give the same results; ``tests/test_native.py`` holds the two to that.
"""

from __future__ import annotations

import numpy as np

from .settings import settings

try:
    import board_native as _mod
except ImportError:  # not built: every caller has a Python fallback
    _mod = None

_MASK64 = 0xFFFFFFFFFFFFFFFF


def available() -> bool:
    return _mod is not None


def enabled() -> bool:
    return _mod is not None and settings.native_accel


def describe() -> str:
    """For the worker's start-up log line."""
    if _mod is None:
        return "not installed"
    return f"board_native {_mod.__version__}" if settings.native_accel else "off"


def threads() -> int:
    """ONNX_THREADS caps these routines too (0 = every core): same reason, same knob."""
    return max(0, int(settings.onnx_threads or 0))


def near_duplicate_groups(
    ids: np.ndarray, hashes: np.ndarray, max_distance: int
) -> list[list[int]]:
    members, offsets = _mod.near_duplicate_groups(
        np.ascontiguousarray(ids, dtype=np.int64),
        np.ascontiguousarray(hashes, dtype=np.uint64),
        int(max_distance),
    )
    flat, bounds = members.tolist(), offsets.tolist()
    return [flat[start:end] for start, end in zip(bounds[:-1], bounds[1:], strict=True)]


def verify_pairs(
    thumbs: list[np.ndarray],
    hashes: np.ndarray,
    labels: np.ndarray,
    max_distance: int,
    region: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, mean, worst) for every close pair of thumbnails that share a label."""
    return _mod.verify_pairs(
        [np.ascontiguousarray(t, dtype=np.uint8) for t in thumbs],
        np.ascontiguousarray(hashes, dtype=np.uint64),
        np.ascontiguousarray(labels, dtype=np.int64),
        int(max_distance),
        int(region),
        threads(),
    )


def region_diff(a: np.ndarray, b: np.ndarray, region: int) -> tuple[float, float]:
    return _mod.region_diff(
        np.ascontiguousarray(a, dtype=np.uint8), np.ascontiguousarray(b, dtype=np.uint8), region
    )


def complete_linkage(members: list[int], same_pairs: set[tuple[int, int]]) -> list[list[int]]:
    if same_pairs:
        a = np.asarray([p[0] for p in same_pairs], dtype=np.int64)
        b = np.asarray([p[1] for p in same_pairs], dtype=np.int64)
    else:
        a = np.empty(0, dtype=np.int64)
        b = np.empty(0, dtype=np.int64)
    flat, offsets = _mod.complete_linkage(np.asarray(members, dtype=np.int64), a, b)
    flat_list, bounds = flat.tolist(), offsets.tolist()
    return [flat_list[start:end] for start, end in zip(bounds[:-1], bounds[1:], strict=True)]


def diff_heatmap(a: np.ndarray, b: np.ndarray, block: int = 8) -> np.ndarray:
    return _mod.diff_heatmap(
        np.ascontiguousarray(a, dtype=np.uint8),
        np.ascontiguousarray(b, dtype=np.uint8),
        int(block),
        threads(),
    )


def resize_bilinear(image: np.ndarray, height: int, width: int) -> np.ndarray:
    return _mod.resize_bilinear(np.ascontiguousarray(image, dtype=np.uint8), height, width)


def optics(dist: np.ndarray, min_samples: int, max_eps: float, min_cluster_size: int) -> np.ndarray:
    """``OPTICS(metric="precomputed").fit_predict(dist)`` with scikit-learn's defaults."""
    if dist.dtype == np.float32:
        return _mod.optics_f32(
            np.ascontiguousarray(dist, dtype=np.float32),
            int(min_samples),
            float(max_eps),
            int(min_cluster_size),
            0.05,
            threads(),
        )
    return _mod.optics(
        np.ascontiguousarray(dist, dtype=np.float64),
        int(min_samples),
        float(max_eps),
        int(min_cluster_size),
        0.05,
        threads(),
    )


def dbscan(dist: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    if dist.dtype == np.float64:
        return _mod.dbscan_f64(
            np.ascontiguousarray(dist, dtype=np.float64),
            float(eps),
            int(min_samples),
            threads(),
        )
    return _mod.dbscan_f32(
        np.ascontiguousarray(dist, dtype=np.float32),
        float(eps),
        int(min_samples),
        threads(),
    )


def symmetrize_distance(dist: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(dist, dtype=np.float32)
    if not arr.flags.writeable:
        arr = arr.copy()
    _mod.symmetrize_distance_f32(arr)
    return arr


def letterbox_nchw(
    rgb: np.ndarray, imgsz: int, pad_value: int = 114
) -> tuple[np.ndarray, float, int, int]:
    return _mod.letterbox_nchw(
        np.ascontiguousarray(rgb, dtype=np.uint8), int(imgsz), int(pad_value)
    )


def ccip_preprocess(
    rgb: np.ndarray, size: int, mean: tuple[float, float, float], std: tuple[float, float, float]
) -> np.ndarray:
    return _mod.ccip_preprocess(
        np.ascontiguousarray(rgb, dtype=np.uint8),
        int(size),
        [float(v) for v in mean],
        [float(v) for v in std],
    )


def _sorted_ids(ids: set[int]) -> np.ndarray:
    if not ids:
        return np.empty(0, dtype=np.int64)
    arr = np.fromiter(ids, dtype=np.int64, count=len(ids))
    arr.sort()
    return arr


def compile_regex(pattern: str):
    return _mod.NativeRegex(pattern)


def gc_sweep(
    thumb_dir: str,
    crop_dir: str,
    cache_dir: str,
    all_image_ids: set[int],
    trashed_only_ids: set[int],
    prune_missing_ids: set[int],
    live_detection_ids: set[int],
    allowed_crop_sizes: set[int] | frozenset[int],
    thumb_size: int,
    preview_size: int,
    preview_cache_max_mb: int,
    temp_max_age_secs: float,
    now_ts: float,
    *,
    dry_run: bool = False,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    return _mod.gc_sweep(
        thumb_dir,
        crop_dir,
        cache_dir,
        _sorted_ids(all_image_ids),
        _sorted_ids(trashed_only_ids),
        _sorted_ids(prune_missing_ids),
        _sorted_ids(live_detection_ids),
        _sorted_ids(set(allowed_crop_sizes)),
        int(thumb_size),
        int(preview_size),
        int(preview_cache_max_mb),
        float(temp_max_age_secs),
        float(now_ts),
        bool(dry_run),
        threads(),
    )
