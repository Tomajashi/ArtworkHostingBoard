"""Near-duplicate detection: perceptual-hash candidates, verified pixel by pixel.

A 64-bit pHash only sees an 8x8 summary of the image. Re-encodes and resizes of the same
file land within a few bits, but so do the pages of a variant set (same base illustration
with a changed expression, outfit, censor bar or text). Measured on a real 100k library,
pHash alone put 61 % of all images into "duplicate" groups, the largest a 116-page Fanbox
set. So candidates are verified on the 256 px grid thumbnails (local disk, no NAS reads):

* **same**    - every 16 px region of the thumbnails matches, for every pair in the group:
                re-saved, recompressed, resized or format-changed copies. Safe to keep one.
* **variant** - same composition, but some region differs clearly: edits of the same art.
                Shown separately and never preselected for deletion.

Finding the candidates and comparing the thumbnails pair by pair is the CPU-bound part; it
runs in Rust on every core when ``board_native`` is installed (``app/native.py``). The
numpy versions below are the reference and the fallback, and give the same groups.
"""

from __future__ import annotations

import io
import logging
import os
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image as PILImage
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from .. import native
from ..models import Image
from ..settings import settings
from .thumbs import thumb_path

log = logging.getLogger(__name__)

# Thresholds on the 256 px thumbnails, 0-255 scale. Calibrated on a 100k-image library
# (backend/scripts/dup_calibrate.py): re-encodes and resizes of one picture differ by
# 4-10 in their worst 16 px region, edits of a variant set by 20 and up.
SAME_MAX_REGION = 10.0  # worst region may differ this much and still be "same image"
SAME_MAX_MEAN = 4.0  # average difference ceiling for "same image"
VARIANT_MAX_MEAN = 45.0  # beyond this the pHash match was a coincidence: unrelated
ASPECT_TOLERANCE = 0.03  # relative aspect-ratio difference allowed for "same image"

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(values: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(values)
    as_bytes = values.astype(np.uint64).view(np.uint8).reshape(*values.shape, 8)
    return _POPCOUNT8[as_bytes].sum(axis=-1)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self, ids) -> list[list[int]]:
        out: dict[int, list[int]] = {}
        for i, value in enumerate(ids):
            out.setdefault(self.find(i), []).append(int(value))
        return [sorted(g) for g in out.values() if len(g) > 1]


def near_duplicate_groups(rows: list[tuple[int, int]], max_distance: int) -> list[list[int]]:
    """Group ids whose 64-bit pHashes differ in at most ``max_distance`` bits (candidates).

    Multi-index hashing: split each hash into ``max_distance + 1`` bands; by pigeonhole any
    two hashes within the distance share at least one identical band, so only hashes in
    the same (band, value) bucket are compared.
    """
    if not rows:
        return []
    ids = np.asarray([r[0] for r in rows], dtype=np.int64)
    hashes = np.asarray([int(r[1]) & 0xFFFFFFFFFFFFFFFF for r in rows], dtype=np.uint64)
    if native.enabled() and 0 <= max_distance < 64:
        return native.near_duplicate_groups(ids, hashes, max_distance)
    uf = _UnionFind(len(ids))
    bands = max(1, max_distance + 1)
    width = 64 // bands
    for band in range(bands):
        shift = np.uint64(band * width)
        bits = 64 - band * width if band == bands - 1 else width
        keys = (hashes >> shift) & np.uint64((1 << bits) - 1)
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
            dist = popcount64(block[:, None] ^ block[None, :])
            a_idx, b_idx = np.nonzero(np.triu(dist <= max_distance, k=1))
            for a, b in zip(members[a_idx], members[b_idx], strict=True):
                uf.union(int(a), int(b))
    return uf.groups(ids)


# --------------------------------------------------------------------------- verification


REGION = 16  # px of the 256 px thumbnail per compared region
# Thumbnails decoded at a time (~50 MB of pixels): components are verified in batches of
# about this many pictures; a bigger component goes alone, whatever its size.
VERIFY_BATCH = 256


def load_thumb_rgb(image_id: int) -> np.ndarray | None:
    """The 256 px grid thumbnail as uint8 RGB (local disk, written at scan time).

    Decoded by Pillow on purpose, also on the Rust path: the thresholds above were
    calibrated on libjpeg-turbo's pixels, and the Rust JPEG decoders round differently.
    One read of the file and a decode from memory skips most of Pillow's per-file overhead.
    """
    try:
        with open(thumb_path(image_id, settings.thumb_size), "rb") as fh:
            blob = fh.read()
        with PILImage.open(io.BytesIO(blob)) as img:
            return np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError):
        return None


def load_thumb(image_id: int) -> np.ndarray | None:
    """The thumbnail as int16 RGB, ready for signed arithmetic."""
    rgb = load_thumb_rgb(image_id)
    return None if rgb is None else rgb.astype(np.int16)


def region_diff_arrays(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(mean difference, worst 16 px region) between two thumbnails, 0-255 scale.

    Full thumbnail resolution keeps small edits (a changed expression is ~20 px wide here)
    visible; averaging per region keeps JPEG noise from looking like an edit.
    """
    if native.enabled():
        return native.region_diff(a, b, REGION)
    return _region_diff_numpy(a, b)


def _region_diff_numpy(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.int16)
    if a.shape != b.shape:
        b = np.asarray(
            PILImage.fromarray(b.astype(np.uint8)).resize(
                (a.shape[1], a.shape[0]), PILImage.Resampling.BILINEAR
            )
        )
    diff = np.abs(a - np.asarray(b, dtype=np.int16)).mean(axis=2)
    h, w = diff.shape
    pad = np.pad(diff, ((0, (-h) % REGION), (0, (-w) % REGION)), mode="edge")
    blocks = pad.reshape(pad.shape[0] // REGION, REGION, pad.shape[1] // REGION, REGION)
    return float(diff.mean()), float(blocks.mean(axis=(1, 3)).max())


def region_diff(a_id: int, b_id: int) -> float | None:
    a, b = load_thumb_rgb(a_id), load_thumb_rgb(b_id)
    if a is None or b is None:
        return None
    return region_diff_arrays(a, b)[1]


@dataclass(frozen=True)
class PairVerdict:
    kind: str  # same | variant | unrelated
    mean: float
    worst_block: float


def _verdict(mean: float, worst: float, aspect_a: float, aspect_b: float) -> PairVerdict:
    same_shape = abs(aspect_a - aspect_b) / max(aspect_a, aspect_b) <= ASPECT_TOLERANCE
    if same_shape and worst <= SAME_MAX_REGION and mean <= SAME_MAX_MEAN:
        return PairVerdict("same", mean, worst)
    if mean <= VARIANT_MAX_MEAN:
        return PairVerdict("variant", mean, worst)
    return PairVerdict("unrelated", mean, worst)


def compare(a: np.ndarray, b: np.ndarray, aspect_a: float, aspect_b: float) -> PairVerdict:
    mean, worst = region_diff_arrays(a, b)
    return _verdict(mean, worst, aspect_a, aspect_b)


def _complete_linkage(members: list[int], same_pairs: set[tuple[int, int]]) -> list[list[int]]:
    """Split a chain into groups where *every* pair is the same image.

    Union-find alone chains A~B~C even when A and C differ; for groups offered for
    deletion every member must match every other one.
    """
    if native.enabled() and len(members) > 1:
        return native.complete_linkage(members, same_pairs)
    remaining = sorted(members)
    groups: list[list[int]] = []
    while remaining:
        seed, rest = remaining[0], remaining[1:]
        group = [seed]
        for candidate in rest:
            if all((min(candidate, m), max(candidate, m)) in same_pairs for m in group):
                group.append(candidate)
        remaining = [m for m in remaining if m not in group]
        if len(group) > 1:
            groups.append(group)
    return groups


def _pair_stats(
    thumbs: list[np.ndarray], hashes: np.ndarray, labels: np.ndarray, max_distance: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, mean, worst) for every pair of thumbnails of one component with close hashes.

    ``a`` and ``b`` index into ``thumbs`` (a < b); ``labels`` says which component each
    thumbnail belongs to.
    """
    if native.enabled() and 0 <= max_distance < 64:
        return native.verify_pairs(thumbs, hashes, labels, max_distance, REGION)
    close = popcount64(hashes[:, None] ^ hashes[None, :]) <= max_distance
    close &= labels[:, None] == labels[None, :]
    a_idx, b_idx = np.nonzero(np.triu(close, k=1))
    stats = [_region_diff_numpy(thumbs[a], thumbs[b]) for a, b in zip(a_idx, b_idx, strict=True)]
    return (
        a_idx,
        b_idx,
        np.asarray([s[0] for s in stats], dtype=np.float64),
        np.asarray([s[1] for s in stats], dtype=np.float64),
    )


def _split_component(
    usable: list[int], pairs: list[tuple[int, int, float, float]], aspects: dict[int, float]
) -> tuple[list[list[int]], list[list[int]]]:
    """Same-image and variant groups of one component from its compared pairs."""
    position = {image_id: index for index, image_id in enumerate(usable)}
    same_uf, var_uf = _UnionFind(len(usable)), _UnionFind(len(usable))
    same_pairs: set[tuple[int, int]] = set()
    for ia, ib, mean, worst in pairs:
        verdict = _verdict(mean, worst, aspects[ia], aspects[ib])
        if verdict.kind == "same":
            same_uf.union(position[ia], position[ib])
            var_uf.union(position[ia], position[ib])
            same_pairs.add((min(ia, ib), max(ia, ib)))
        elif verdict.kind == "variant":
            var_uf.union(position[ia], position[ib])
    same = [g for chain in same_uf.groups(usable) for g in _complete_linkage(chain, same_pairs)]
    # a variant group that is exactly one same-image group adds no information
    same_sets = [set(g) for g in same]
    variants = [g for g in var_uf.groups(usable) if set(g) not in same_sets]
    return same, variants


def _classify_batch(
    components: list[list[int]],
    hashes: dict[int, int],
    aspects: dict[int, float],
    max_distance: int,
) -> list[tuple[list[list[int]], list[list[int]]]]:
    flat_refs = [
        (label, image_id) for label, component in enumerate(components) for image_id in component
    ]
    if len(flat_refs) >= 16:
        workers = min(8, max(1, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            loaded = list(pool.map(load_thumb_rgb, [iid for _, iid in flat_refs]))
    else:
        loaded = [load_thumb_rgb(iid) for _, iid in flat_refs]

    ids: list[int] = []
    thumbs: list[np.ndarray] = []
    labels: list[int] = []
    for (label, image_id), thumb in zip(flat_refs, loaded, strict=True):
        if thumb is not None:
            ids.append(image_id)
            thumbs.append(thumb)
            labels.append(label)
    usable: list[list[int]] = [[] for _ in components]
    for image_id, label in zip(ids, labels, strict=True):
        usable[label].append(image_id)
    pairs: list[list[tuple[int, int, float, float]]] = [[] for _ in components]
    if len(ids) > 1:
        h = np.asarray([hashes[i] & 0xFFFFFFFFFFFFFFFF for i in ids], dtype=np.uint64)
        a_idx, b_idx, means, worsts = _pair_stats(
            thumbs, h, np.asarray(labels, dtype=np.int64), max_distance
        )
        for a, b, mean, worst in zip(
            a_idx.tolist(), b_idx.tolist(), means.tolist(), worsts.tolist(), strict=True
        ):
            pairs[labels[a]].append((ids[a], ids[b], mean, worst))
    return [
        _split_component(members, found, aspects) if len(members) > 1 else ([], [])
        for members, found in zip(usable, pairs, strict=True)
    ]


MAX_COMPONENT_IN_MEMORY = 1024


def _bound_components(
    components: Iterable[list[int]], hashes: dict[int, int], max_distance: int
) -> Iterator[list[int]]:
    """Keep single-linkage pHash components bounded in RAM by tightening distance on huge ones."""
    for component in components:
        if len(component) <= MAX_COMPONENT_IN_MEMORY or max_distance <= 1:
            if len(component) <= MAX_COMPONENT_IN_MEMORY:
                yield component
            else:
                for i in range(0, len(component), MAX_COMPONENT_IN_MEMORY):
                    chunk = component[i : i + MAX_COMPONENT_IN_MEMORY]
                    if len(chunk) > 1:
                        yield chunk
            continue
        sub_pairs = [(i, hashes[i]) for i in component]
        tighter = near_duplicate_groups(sub_pairs, max_distance - 1)
        yield from _bound_components(tighter, hashes, max_distance - 1)


def classify_components(
    components: Iterable[list[int]],
    hashes: dict[int, int],
    aspects: dict[int, float],
    max_distance: int,
) -> Iterator[tuple[list[list[int]], list[list[int]]]]:
    """Same-image groups and variant groups of every pHash candidate component, in order."""
    batch: list[list[int]] = []
    size = 0
    for component in _bound_components(components, hashes, max_distance):
        if batch and size + len(component) > VERIFY_BATCH:
            yield from _classify_batch(batch, hashes, aspects, max_distance)
            batch, size = [], 0
        batch.append(component)
        size += len(component)
    if batch:
        yield from _classify_batch(batch, hashes, aspects, max_distance)


def classify_component(
    ids: list[int], hashes: dict[int, int], aspects: dict[int, float], max_distance: int
) -> tuple[list[list[int]], list[list[int]]]:
    """Split one pHash candidate component into same-image groups and variant groups."""
    return _classify_batch([ids], hashes, aspects, max_distance)[0]


def regroup_duplicates(session: Session) -> dict[str, int]:
    """Recompute ``dup_group`` (same image) and ``variant_group`` for the whole library.

    Trashed images and art outside the folders to index are left out, and groups a human
    dismissed ("keep all") stay dismissed until a new member joins them. Never deletes
    anything.
    """
    from .scope import in_scope_clause

    visible = [
        Image.phash_int.isnot(None),
        Image.trashed_at.is_(None),
        Image.media_kind == "image",  # a video poster frame is not a duplicate picture
    ]
    if (scope := in_scope_clause()) is not None:
        visible.append(scope)
    rows = session.execute(
        select(Image.id, Image.phash_int, Image.width, Image.height).where(*visible)
    ).all()
    hashes = {int(r[0]): int(r[1]) for r in rows}
    aspects = {int(r[0]): (r[2] or 1) / max(r[3] or 1, 1) for r in rows}
    candidates = near_duplicate_groups(list(hashes.items()), settings.dedup_max_distance)
    kept = set(session.execute(select(Image.id).where(Image.dup_keep.is_(True))).scalars())

    same_groups: list[list[int]] = []
    variant_groups: list[list[int]] = []
    for same, variants in classify_components(
        candidates, hashes, aspects, settings.dedup_max_distance
    ):
        same_groups += [g for g in same if not set(g) <= kept]
        variant_groups += [g for g in variants if not set(g) <= kept]

    changed = _apply_labels(session, same_groups, variant_groups)
    return {
        "considered": len(rows),
        "candidates": sum(len(c) for c in candidates),
        "same_groups": len(same_groups),
        "same_images": sum(len(g) for g in same_groups),
        "variant_groups": len(variant_groups),
        "variant_images": sum(len(g) for g in variant_groups),
        "rows_changed": changed,
    }


def _apply_labels(
    session: Session, same_groups: list[list[int]], variant_groups: list[list[int]]
) -> int:
    """Write only the labels that change, in id order, in short committed batches.

    Grouping runs while workers keep updating images; one long transaction that locks
    tens of thousands of rows deadlocks with them. Small sorted batches never hold many
    locks, and a batch that still loses a deadlock is simply retried.
    """
    desired: dict[int, tuple[str | None, str | None]] = {}
    for group in same_groups:
        for image_id in group:
            desired[image_id] = (f"dup:{group[0]}", None)
    for group in variant_groups:
        for image_id in group:
            dup, _ = desired.get(image_id, (None, None))
            desired[image_id] = (dup, f"var:{group[0]}")
    current = {
        int(i): (d, v)
        for i, d, v in session.execute(
            select(Image.id, Image.dup_group, Image.variant_group).where(
                (Image.dup_group.isnot(None)) | (Image.variant_group.isnot(None))
            )
        ).all()
    }
    session.commit()  # end the read transaction before writing
    changes = [
        (image_id, desired.get(image_id, (None, None)))
        for image_id in sorted(set(current) | set(desired))
        if desired.get(image_id, (None, None)) != current.get(image_id, (None, None))
    ]
    for start in range(0, len(changes), 500):
        chunk = changes[start : start + 500]
        by_value: dict[tuple[str | None, str | None], list[int]] = {}
        for image_id, value in chunk:
            by_value.setdefault(value, []).append(image_id)
        for attempt in range(5):
            try:
                for (dup, var), ids in sorted(by_value.items(), key=lambda kv: kv[1][0]):
                    session.execute(
                        update(Image)
                        .where(Image.id.in_(ids))
                        .values(dup_group=dup, variant_group=var)
                    )
                session.commit()
                break
            except OperationalError:
                session.rollback()
                if attempt == 4:
                    raise
                time.sleep(0.5 * (attempt + 1))
    return len(changes)


# --------------------------------------------------------------------------- diff image


def _diff_heatmap_numpy(a: np.ndarray, b: np.ndarray, k: int = 8) -> np.ndarray:
    arr_b = np.asarray(b, dtype=np.int16)
    if a.shape != b.shape:
        a = np.asarray(
            PILImage.fromarray(np.asarray(a, dtype=np.uint8)).resize(
                (b.shape[1], b.shape[0]), PILImage.Resampling.BILINEAR
            )
        )
    arr_a = np.asarray(a, dtype=np.int16)
    diff = np.abs(arr_a - arr_b).mean(axis=2)
    h, w = diff.shape
    pad = np.pad(diff, ((0, (-h) % k), (0, (-w) % k)), mode="edge")
    blocks = pad.reshape(pad.shape[0] // k, k, pad.shape[1] // k, k).mean(axis=(1, 3))
    heat = np.kron(blocks, np.ones((k, k)))[:h, :w]
    mask = np.clip((heat - 6.0) / 30.0, 0.0, 1.0)[..., None]
    gray = arr_b.mean(axis=2, keepdims=True) * 0.55
    red = np.array([255.0, 40.0, 60.0])
    out = gray * (1 - mask) + red * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def diff_png(a_id: int, b_id: int, size: int | None = None) -> bytes:
    """``b`` with the regions that differ from ``a`` highlighted in red (PNG)."""
    size = size or settings.preview_size
    paths = []
    for image_id in (a_id, b_id):
        preview = thumb_path(image_id, size)
        paths.append(preview if preview.is_file() else thumb_path(image_id, settings.thumb_size))
    with PILImage.open(paths[1]) as raw_b:
        b = np.asarray(raw_b.convert("RGB"), dtype=np.uint8)
    with PILImage.open(paths[0]) as raw_a:
        a = np.asarray(raw_a.convert("RGB"), dtype=np.uint8)
    rgb = native.diff_heatmap(a, b, 8) if native.enabled() else _diff_heatmap_numpy(a, b, 8)
    buf = io.BytesIO()
    PILImage.fromarray(rgb).save(buf, format="PNG", optimize=True)
    return buf.getvalue()
