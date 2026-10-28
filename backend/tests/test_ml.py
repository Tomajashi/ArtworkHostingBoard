"""Model pre/post-processing, checked without downloading any weights.

These pin the shapes and orientations that must match the upstream reference code
(SmilingWolf's tagger space, ``imgutils.metrics.ccip``, Ultralytics YOLOv8 exports). The
numeric equivalence against dghs-imgutils with real weights is in scripts/verify_models.py.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.ml.cluster import cohesion_of, merge_features
from app.ml.detect import OnnxYoloDetector
from app.ml.embed import CCIP_MEAN, CCIP_STD, CcipEmbedder, cosine_distance
from app.ml.wd14 import Wd14Tagger
from app.tasks.handlers import near_duplicate_groups


def test_wd14_pads_to_a_white_square_in_bgr():
    tagger = Wd14Tagger("wd-swinv2-tagger-v3")
    tagger._size = 448
    img = Image.new("RGB", (200, 100), (255, 0, 0))  # wide red image
    arr = tagger.preprocess(img)
    assert arr.shape == (448, 448, 3) and arr.dtype == np.float32
    assert arr.max() <= 255.0 and arr.max() > 1.0  # 0-255, not 0-1
    centre = arr[224, 224]
    assert centre[2] > 250 and centre[0] < 5  # BGR: red lands in the last channel
    assert (arr[5, 224] > 250).all()  # padding above the image is white, not stretched


def test_ccip_preprocess_is_chw_and_clip_normalised():
    emb = CcipEmbedder("ccip-caformer-24-randaug-pruned")
    data = emb._preprocess(Image.new("RGB", (100, 140), (255, 255, 255)))
    assert data.shape == (3, 384, 384)
    expected = (1.0 - np.asarray(CCIP_MEAN)) / np.asarray(CCIP_STD)
    assert np.allclose(data[:, 0, 0], expected, atol=1e-5)


class _FakeSession:
    def __init__(self, output):
        self.output = output

    def run(self, _names, _feeds):
        return [self.output]


def test_yolo_channels_first_output_is_decoded():
    det = OnnxYoloDetector("person_detect_v1.3_s")
    det._session, det._input, det._imgsz, det._threshold = object(), "images", 640, 0.3
    det.load = lambda: None  # type: ignore[method-assign]
    anchors = 8400
    out = np.zeros((1, 5, anchors), dtype=np.float32)  # Ultralytics: (1, 4 + classes, N)
    out[0, :, 10] = [320, 320, 100, 200, 0.9]  # one person in the middle of the canvas
    det._session = _FakeSession(out)
    boxes = det.detect(Image.new("RGB", (640, 640)))
    assert len(boxes) == 1
    b = boxes[0]
    assert (b.x0, b.y0, b.x1, b.y1) == (270, 220, 370, 420)
    assert abs(b.score - 0.9) < 1e-6


def test_yolo_letterbox_maps_back_to_original_pixels():
    det = OnnxYoloDetector("person_detect_v1.3_s")
    det._input, det._imgsz, det._threshold = "images", 640, 0.3
    det.load = lambda: None  # type: ignore[method-assign]
    out = np.zeros((1, 5, 100), dtype=np.float32)
    # 1280x640 image -> scale 0.5, padded 160 px top and bottom
    out[0, :, 0] = [320, 320, 100, 100, 0.8]
    det._session = _FakeSession(out)
    (b,) = det.detect(Image.new("RGB", (1280, 640)))
    assert (b.x0, b.y0, b.x1, b.y1) == (540, 220, 740, 420)


def test_merge_features_matches_imgutils_ccip_merge():
    feats = np.asarray([[3.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    merged = merge_features(feats)
    unit = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    expect = unit.mean(axis=0) / np.linalg.norm(unit.mean(axis=0)) * 2.0
    assert np.allclose(merged, expect)


def test_cohesion_needs_no_pairwise_matrix():
    """The O(n) formula gives what averaging the full N x N distance matrix gave."""
    rng = np.random.default_rng(3)
    centre = rng.normal(size=64)
    for n, spread in ((2, 0.1), (40, 0.5), (300, 2.0)):
        feats = centre + rng.normal(scale=spread, size=(n, 64))
        feats *= rng.uniform(0.5, 3.0, size=(n, 1))  # lengths do not matter, only directions
        dist = cosine_distance(feats)
        expected = max(0.0, 1.0 - float((dist.sum() - np.trace(dist)) / (n * (n - 1))))
        assert abs(cohesion_of(feats) - expected) < 1e-5
    assert cohesion_of(np.ones((1, 64))) == 1.0
    opposite = np.stack([centre, -centre])
    assert cohesion_of(opposite) == 0.0  # clamped like before


def test_near_duplicate_groups_use_hamming_distance():
    base = 0x0F0F_0F0F_0F0F_0F0F
    rows = [
        (1, base),
        (2, base ^ 0b111),  # 3 bits away: same artwork, re-encoded
        (3, base ^ (0xFFFF << 20)),  # 16 bits away: different
        (4, -1),  # signed storage of 0xFFFF...; must not crash
        (5, -1),
    ]
    groups = near_duplicate_groups(rows, max_distance=4)
    assert sorted(groups) == [[1, 2], [4, 5]]
    assert near_duplicate_groups(rows, max_distance=0) == [[4, 5]]
