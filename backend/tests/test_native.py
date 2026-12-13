"""The Rust routines (backend/native) against the Python code they stand in for.

Every accelerated path has to give the same answer as its pure-Python twin: duplicate
groups and character clusters must not depend on how the image was built. Skipped when
``board_native`` is not installed; the rest of the suite then covers the fallbacks.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from PIL import Image as PILImage
from PIL import ImageDraw

from app import native
from app.ml import cluster
from app.pipeline import dedup
from app.pipeline.hashing import to_signed64
from app.pipeline.thumbs import write_thumb
from app.settings import settings

pytestmark = pytest.mark.skipif(not native.available(), reason="board_native is not installed")


@pytest.fixture
def python_only(monkeypatch):
    """Switch to the fallbacks for the rest of a test: call ``python_only()``."""
    return lambda: monkeypatch.setattr(settings, "native_accel", False)


def test_the_switch_turns_the_rust_paths_off(python_only):
    assert native.enabled()
    python_only()
    assert not native.enabled() and native.describe() == "off"


def test_resize_matches_pillow_bit_for_bit():
    rng = np.random.default_rng(1)
    sizes = [((181, 256), (180, 256)), ((256, 181), (256, 180)), ((256, 256), (97, 143))]
    sizes += [((7, 300), (300, 7)), ((1, 1), (5, 9)), ((64, 64), (64, 64)), ((3, 200), (1, 1))]
    sizes += [
        (tuple(rng.integers(1, 280, 2).tolist()), tuple(rng.integers(1, 280, 2).tolist()))
        for _ in range(60)
    ]
    for (h, w), (out_h, out_w) in sizes:
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        expected = np.asarray(
            PILImage.fromarray(image).resize((out_w, out_h), PILImage.Resampling.BILINEAR)
        )
        got = native.resize_bilinear(image, out_h, out_w)
        assert np.array_equal(got, expected), ((h, w), (out_h, out_w))


def test_region_diff_matches_numpy():
    rng = np.random.default_rng(2)
    for case in range(80):
        h, w = (int(v) for v in rng.integers(1, 260, 2))
        a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        if case % 2:
            b = np.clip(a.astype(int) + rng.integers(-25, 25, a.shape), 0, 255).astype(np.uint8)
        else:  # another size: resized to a's first
            b = rng.integers(0, 256, (*rng.integers(1, 260, 2).tolist(), 3), dtype=np.uint8)
        assert native.region_diff(a, b, dedup.REGION) == pytest.approx(
            dedup._region_diff_numpy(a, b), abs=1e-9
        )
    # int16 input (what load_thumb returns) and a non-contiguous view
    a = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    assert dedup.region_diff_arrays(a.astype(np.int16), b[:, ::-1]) == pytest.approx(
        dedup._region_diff_numpy(a, b[:, ::-1]), abs=1e-9
    )


def _hash_rows(rng, n: int, blanks: int = 0) -> list[tuple[int, int]]:
    hashes: list[int] = []
    while len(hashes) < n:
        base = int(rng.integers(0, 2**63)) | (int(rng.integers(0, 2)) << 63)
        for _ in range(int(rng.integers(1, 5))):
            value = base
            for bit in rng.choice(64, size=int(rng.integers(0, 4)), replace=False):
                value ^= 1 << int(bit)
            hashes.append(value)
    hashes += [0] * blanks
    ids = rng.permutation(len(hashes)) + 1
    return [(int(i), to_signed64(h)) for i, h in zip(ids, hashes, strict=True)]


@pytest.mark.parametrize(("distance", "blanks"), [(4, 0), (0, 0), (1, 0), (10, 0), (4, 5200)])
def test_candidate_groups_match_the_numpy_version(python_only, distance, blanks):
    """Also with a bucket over the 5000 limit (thousands of blank pictures): both skip it."""
    rows = _hash_rows(np.random.default_rng(distance + 3), 4000, blanks)
    fast = dedup.near_duplicate_groups(rows, distance)
    python_only()
    assert fast == dedup.near_duplicate_groups(rows, distance)
    assert fast, "the test data should contain groups"


def _artwork(seed: int, size: tuple[int, int]) -> PILImage.Image:
    rng = np.random.default_rng(seed)
    img = PILImage.new("RGB", size, tuple(int(v) for v in rng.integers(170, 255, 3)))
    draw = ImageDraw.Draw(img)
    for _ in range(10):
        x, y = int(rng.integers(0, size[0] - 20)), int(rng.integers(0, size[1] - 20))
        box = (x, y, x + int(rng.integers(15, 80)), y + int(rng.integers(15, 80)))
        draw.ellipse(box, fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return img


def test_components_split_the_same_way_as_in_python(python_only):
    """Re-encodes, a one-pixel-off resize, edited variants and a missing thumbnail."""
    rng = np.random.default_rng(5)
    components: list[list[int]] = []
    hashes: dict[int, int] = {}
    aspects: dict[int, float] = {}
    next_id, missing = 910_000, 0
    for index, size in enumerate([2, 3, 2, 7, 12, 2, 40, 5]):
        base = _artwork(index, (256, 181) if index % 2 else (200, 256))
        members = []
        for k in range(size):
            img = base.copy()
            if k % 3 == 1:  # the same picture, resized by a pixel
                img = base.resize((base.width, base.height - 1), PILImage.Resampling.LANCZOS)
            elif k % 3 == 2:  # an edit: one region repainted
                x, y = int(rng.integers(0, 200)), int(rng.integers(0, 150))
                ImageDraw.Draw(img).rectangle((x, y, x + 30, y + 30), fill=(k * 5 % 255, 20, 90))
            if (index, k) == (3, 4):
                missing = next_id  # one picture without a thumbnail
            else:
                write_thumb(img, next_id, settings.thumb_size)
            hashes[next_id] = to_signed64(0xA5A5A5A5A5A5A5A5 ^ (index << 12) ^ (1 << (k % 3)))
            aspects[next_id] = img.width / img.height
            members.append(next_id)
            next_id += 1
        components.append(members)

    fast = list(dedup.classify_components(components, hashes, aspects, 4))
    single = [dedup.classify_component(c, hashes, aspects, 4) for c in components]
    python_only()
    slow = list(dedup.classify_components(components, hashes, aspects, 4))
    assert fast == slow == single
    assert any(same for same, _ in fast) and any(variants for _, variants in fast)
    assert all(missing not in group for result in fast for groups in result for group in groups)


def test_components_are_verified_in_batches(monkeypatch):
    """More pictures than one batch holds: every component still gets its own answer."""
    monkeypatch.setattr(dedup, "VERIFY_BATCH", 5)
    components, hashes, aspects = [], {}, {}
    next_id = 920_000
    for index in range(6):
        img = _artwork(100 + index, (120, 160))
        members = [next_id, next_id + 1, next_id + 2]
        for image_id in members:
            write_thumb(img, image_id, settings.thumb_size)
            hashes[image_id], aspects[image_id] = index, 0.75
        components.append(members)
        next_id += 3
    results = list(dedup.classify_components(components, hashes, aspects, 4))
    assert results == [([members], []) for members in components]


def _distances(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = max(1, n // int(rng.integers(3, 15)))
    feats = rng.normal(size=(centres, 24))[rng.integers(0, centres, n)]
    feats = feats + rng.uniform(0.05, 0.9) * rng.normal(size=(n, 24))
    if seed % 4 == 0:
        feats[: n // 3] = feats[0]  # identical crops: ties in every comparison
    unit = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    dist = np.clip(1.0 - unit @ unit.T, 0.0, None).astype(np.float32)
    dist = np.clip((dist + dist.T) / 2.0, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    return np.round(dist, 2) if seed % 5 == 0 else dist


def test_optics_labels_match_scikit_learn():
    from sklearn.cluster import OPTICS

    checked = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "all reachability values are inf" on tiny eps
        for seed in range(24):
            dist = _distances(seed, int(np.random.default_rng(seed).integers(4, 260)))
            for min_samples, eps, min_size in [(2, 0.1836, 3), (5, 0.5, 2), (3, 0.05, 6)]:
                if max(min_samples, min_size) > len(dist):
                    continue
                expected = OPTICS(
                    max_eps=eps,
                    min_samples=min_samples,
                    min_cluster_size=min_size,
                    metric="precomputed",
                ).fit_predict(dist)
                got = native.optics(dist, min_samples, eps, min_size)
                assert np.array_equal(got, expected), (seed, min_samples, eps, min_size)
                checked += 1
    assert checked > 60


def test_cluster_labels_do_not_depend_on_the_backend(python_only):
    class Embedder:
        has_metric = True
        optics_eps = 0.1836

    dist = _distances(11, 300) * 0.5
    fast = cluster._cluster_labels(dist, Embedder())
    python_only()
    slow = cluster._cluster_labels(dist, Embedder())
    assert np.array_equal(fast, slow) and fast.max() > 0


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="square"):
        native.optics(np.zeros((3, 4)), 2, 0.5, 2)
    with pytest.raises(ValueError, match="finite"):
        native.optics(np.full((4, 4), np.nan), 2, 0.5, 2)
    with pytest.raises(ValueError, match="min_samples"):
        native.optics(np.zeros((4, 4)), 9, 0.5, 2)
    with pytest.raises(ValueError, match="uint8"):
        native.region_diff(np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 3), np.uint8), 16)


def test_complete_linkage_matches_python(python_only):
    rng = np.random.default_rng(7)
    cases = []
    for _ in range(25):
        members = rng.choice(1000, size=int(rng.integers(2, 40)), replace=False).tolist()
        same_pairs: set[tuple[int, int]] = set()
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if rng.random() < 0.35:
                    same_pairs.add((min(a, b), max(a, b)))
        fast = dedup._complete_linkage(members, same_pairs)
        assert native.complete_linkage(members, same_pairs) == fast
        cases.append((members, same_pairs, fast))
    python_only()
    for members, same_pairs, fast in cases:
        assert dedup._complete_linkage(members, same_pairs) == fast


def test_diff_heatmap_matches_numpy():
    rng = np.random.default_rng(8)
    for case in range(12):
        h, w = (int(v) for v in rng.integers(16, 180, 2))
        b = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        if case % 2:
            a = np.clip(b.astype(int) + rng.integers(-40, 40, b.shape), 0, 255).astype(np.uint8)
        else:
            a = rng.integers(0, 256, (*rng.integers(16, 180, 2).tolist(), 3), dtype=np.uint8)
        expected = dedup._diff_heatmap_numpy(a, b, 8)
        got = native.diff_heatmap(a, b, 8)
        assert got.shape == expected.shape and got.dtype == np.uint8
        assert np.allclose(got, expected, atol=1)


def test_gc_sweep_matches_python(session, tmp_path, monkeypatch, python_only):
    import datetime as dt
    import os
    import shutil
    import time

    from app.enums import PathFlag
    from app.models import Detection, Image, ImagePath
    from app.pipeline import gc, thumbs

    now = dt.datetime.now(dt.UTC)
    active = Image(sha256="gc-active", width=100, height=100, format="png")
    active2 = Image(sha256="gc-active2", width=100, height=100, format="png")
    trashed = Image(sha256="gc-trashed", width=100, height=100, format="png", trashed_at=now)
    missing = Image(sha256="gc-missing", width=100, height=100, format="png")
    session.add_all([active, active2, trashed, missing])
    session.flush()
    session.add_all(
        [
            ImagePath(image_id=active.id, path="/lib/a.png", flag=PathFlag.ok, last_seen_at=now),
            ImagePath(image_id=active2.id, path="/lib/a2.png", flag=PathFlag.ok, last_seen_at=now),
            ImagePath(
                image_id=trashed.id, path="/lib/t.png", flag=PathFlag.trashed, last_seen_at=now
            ),
            ImagePath(
                image_id=missing.id,
                path="/lib/m.png",
                flag=PathFlag.missing,
                last_seen_at=now - dt.timedelta(days=20),
            ),
        ]
    )
    det = Detection(image_id=active.id, x=0.1, y=0.1, w=0.5, h=0.5)
    session.add(det)
    session.commit()

    monkeypatch.setattr(settings, "preview_cache_max_mb", 1)
    monkeypatch.setattr(settings, "gc_prune_missing_days", 7)

    def _populate(root):
        monkeypatch.setattr(settings, "data_path", root)
        thumbs.ensure_dirs()
        now_ts = time.time()

        def put(p, size, age=10.0):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"z" * size)
            ts = now_ts - age
            os.utime(p, (ts, ts))

        put(thumbs.thumb_path(active.id, 256), 100)
        put(thumbs.thumb_path(active.id, 1280), 700_000, age=100)
        put(thumbs.thumb_path(active2.id, 1280), 700_000, age=5000)
        put(thumbs.thumb_path(trashed.id, 256), 80)
        put(thumbs.thumb_path(trashed.id, 1280), 60)
        put(thumbs.thumb_path(missing.id, 256), 50)
        put(thumbs.thumb_path(missing.id, 1280), 900_000, age=5000)
        put(thumbs.thumb_path(999_111, 256), 40)
        put(thumbs.thumb_path(active.id, 512), 70)
        put(settings.thumb_dir / "777" / ".tmpfile.tmp", 30, age=7200)
        put(settings.thumb_dir / "777" / ".fresh.tmp", 30, age=60)
        put(thumbs.crop_path(active.id, det.id, 224), 45)
        put(thumbs.crop_path(active.id, det.id, 333), 21)
        put(settings.crop_dir / f"{det.id % 1000:03d}" / f"{det.id}_224.jpg", 19)
        put(thumbs.crop_path(999_222, 999_222, 224), 55)
        put(settings.cache_dir / "session.key", 32, age=99999)
        put(settings.cache_dir / "worker.heartbeat", 32, age=99999)
        put(settings.cache_dir / "old.part", 25, age=7200)

    def _snapshot(root):
        return sorted(str(p.relative_to(root)) for p in root.rglob("*"))

    rust_root = tmp_path / "rust"
    py_root = tmp_path / "py"
    _populate(rust_root)
    shutil.copytree(rust_root, py_root)

    monkeypatch.setattr(settings, "data_path", rust_root)
    rust_dry = gc.collect_garbage(session, dry_run=True)
    rust_real = gc.collect_garbage(session, dry_run=False)
    rust_tree = _snapshot(rust_root)

    python_only()
    monkeypatch.setattr(settings, "data_path", py_root)
    py_dry = gc.collect_garbage(session, dry_run=True)
    py_real = gc.collect_garbage(session, dry_run=False)
    py_tree = _snapshot(py_root)

    assert rust_dry == py_dry
    assert rust_real == py_real
    assert rust_tree == py_tree


def test_optics_f32_and_symmetrize_match_reference():
    from sklearn.cluster import OPTICS

    rng = np.random.default_rng(13)
    raw = rng.uniform(-0.1, 0.9, size=(80, 80)).astype(np.float32)
    sym_ref = np.clip((raw + raw.T) / 2.0, 0.0, None)
    np.fill_diagonal(sym_ref, 0.0)
    sym_got = native.symmetrize_distance(raw.copy())
    assert sym_got.dtype == np.float32
    assert np.array_equal(sym_got, sym_ref)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(12):
            dist_f32 = _distances(seed, 90).astype(np.float32)
            for min_samples, eps, min_size in [(2, 0.1836, 3), (5, 0.5, 2)]:
                expected = OPTICS(
                    max_eps=eps,
                    min_samples=min_samples,
                    min_cluster_size=min_size,
                    metric="precomputed",
                ).fit_predict(dist_f32.astype(np.float64))
                got = native.optics(dist_f32, min_samples, eps, min_size)
                assert np.array_equal(got, expected), (seed, min_samples, eps, min_size)


def test_dbscan_matches_scikit_learn():
    from sklearn.cluster import DBSCAN

    for seed in range(24):
        n = int(np.random.default_rng(seed).integers(3, 180))
        dist_f32 = _distances(seed, n)
        for dtype in (np.float32, np.float64):
            mat = dist_f32.astype(dtype)
            for eps, min_samples in [(0.15, 2), (0.35, 3), (1e-6, 2), (0.5, 1)]:
                expected = DBSCAN(
                    eps=eps, min_samples=min_samples, metric="precomputed"
                ).fit_predict(mat.astype(np.float64))
                got = native.dbscan(mat, eps, min_samples)
                assert np.array_equal(got, expected), (seed, dtype, eps, min_samples)


def test_ml_preprocessors_match_pillow(python_only):
    from app.ml.detect import OnnxYoloDetector
    from app.ml.embed import CcipEmbedder

    rng = np.random.default_rng(21)
    for size_hw in [(180, 320), (400, 120), (384, 384)]:
        arr = rng.integers(0, 256, (*size_hw, 3), dtype=np.uint8)
        pil = PILImage.fromarray(arr)

        det = OnnxYoloDetector("yolo")
        det._imgsz = 640
        fast_lb = det._letterbox(pil)

        emb = CcipEmbedder("ccip")
        emb.input_size = 384
        fast_ccip = emb._preprocess(pil)

        python_only()
        slow_lb = det._letterbox(pil)
        slow_ccip = emb._preprocess(pil)
        # restore native_accel for next iteration
        settings.native_accel = True

        assert fast_lb[1] == pytest.approx(slow_lb[1])
        assert fast_lb[2:] == slow_lb[2:]
        assert fast_lb[0].shape == slow_lb[0].shape and fast_lb[0].dtype == np.float32
        assert np.allclose(fast_lb[0], slow_lb[0], atol=1e-6)
        assert fast_ccip.shape == slow_ccip.shape and fast_ccip.dtype == np.float32
        assert np.allclose(fast_ccip, slow_ccip, atol=1e-6)


def test_symmetrize_preserves_nan_and_validation_rejects_bad_inputs():
    mat = np.zeros((5, 5), dtype=np.float32)
    mat[1, 3] = np.nan
    out = native.symmetrize_distance(mat)
    assert np.isnan(out[1, 3]) and np.isnan(out[3, 1])
    with pytest.raises(ValueError):
        native.optics(out, 2, 0.5, 2)

    valid = _distances(1, 10).astype(np.float32)
    for bad_xi in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            native._mod.optics_f32(valid, 2, 0.5, 2, bad_xi, 0)

    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        native.ccip_preprocess(rgb, 8, (float("nan"), 0.5, 0.5), (0.2, 0.2, 0.2))
    with pytest.raises(ValueError):
        native.ccip_preprocess(rgb, 8, (0.5, 0.5, 0.5), (0.0, 0.2, 0.2))


def test_native_regex_handles_overlapping_quantifiers_in_linear_time():
    from app.pipeline import artist_rules

    rx = artist_rules.validate_regex(r".*.*.*.*.*.*.*.*a")
    assert rx.search("b" * 200) is None
    m = rx.search("prefix/" + "b" * 50 + "a")
    assert m is not None and m.group(0).endswith("a")
    with pytest.raises(ValueError):
        artist_rules.validate_regex(r"(a)\1")
