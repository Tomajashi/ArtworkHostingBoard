"""Tests for Python preprocessing, hashing, and rule-caching quick wins."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.ml.wd14 import (
    CATEGORY_CHARACTER,
    CATEGORY_GENERAL,
    CATEGORY_RATING,
    TagVocabulary,
    Wd14Tagger,
)
from app.pipeline.artist_rules import _dig, validate_regex
from app.pipeline.hashing import probe, to_rgb


def test_to_rgb_flattens_rgba_and_palette_onto_white():
    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    rgba.putpixel((1, 1), (20, 40, 60, 255))
    out = to_rgb(rgba)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((1, 1)) == (20, 40, 60)

    pal = Image.new("P", (4, 4), 0)
    pal.putpalette([0, 0, 0, 20, 40, 60] + [0] * 762)
    pal.putpixel((1, 1), 1)
    pal.info["transparency"] = 0
    out_pal = to_rgb(pal)
    assert out_pal.mode == "RGB"
    assert out_pal.getpixel((0, 0)) == (255, 255, 255)
    assert out_pal.getpixel((1, 1)) == (20, 40, 60)


def test_probe_frees_blob_and_extracts_hash_and_thumb(tmp_path):
    p = tmp_path / "sample.png"
    img = Image.new("RGBA", (120, 80), (10, 120, 200, 128))
    img.save(p)
    result = probe(p, want_thumb=64)
    assert result.width == 120
    assert result.height == 80
    assert result.has_alpha is True
    assert result.thumb is not None
    assert max(result.thumb.size) == 64


def test_wd14_preprocess_resizes_aspect_preserving_onto_white_square():
    tagger = Wd14Tagger("wd-eva02-large-tagger-v3")
    tagger._size = 448

    # Tall comic strip (100x800): white bars on left/right, centered RGB subject (BGR in output)
    tall = Image.new("RGB", (100, 800), (10, 20, 30))
    arr = tagger.preprocess(tall)
    assert arr.shape == (448, 448, 3)
    assert arr.dtype == np.float32
    # Far-left padding pixel is white (255, 255, 255)
    assert np.allclose(arr[224, 0], [255.0, 255.0, 255.0])
    # Center pixel is BGR (30, 20, 10)
    assert np.allclose(arr[224, 224], [30.0, 20.0, 10.0])

    # Already target size short-circuits cleanly
    exact = Image.new("RGB", (448, 448), (1, 2, 3))
    arr_exact = tagger.preprocess(exact)
    assert np.allclose(arr_exact[0, 0], [3.0, 2.0, 1.0])


def test_wd14_run_vectorized_threshold_filtering(monkeypatch):
    vocab = TagVocabulary(
        names=["1girl", "solo", "hatsune_miku", "hakurei_reimu", "general", "sensitive"],
        categories=[
            CATEGORY_GENERAL,
            CATEGORY_GENERAL,
            CATEGORY_CHARACTER,
            CATEGORY_CHARACTER,
            CATEGORY_RATING,
            CATEGORY_RATING,
        ],
        general_idx=[0, 1],
        character_idx=[2, 3],
        rating_idx=[4, 5],
    )
    tagger = Wd14Tagger("wd-eva02-large-tagger-v3")
    tagger._session = object()
    tagger._input = "input"
    tagger._vocab = vocab
    tagger._size = 448

    fake_scores = np.array([[0.91, 0.04, 0.88, 0.01, 0.95, 0.05]], dtype=np.float32)
    monkeypatch.setattr("app.ml.wd14.run_session", lambda _s, _feed: [fake_scores])

    preds = tagger.run([np.zeros((448, 448, 3), dtype=np.float32)])
    assert len(preds) == 1
    assert set(preds[0].general) == {"1girl"}
    assert preds[0].general["1girl"] == pytest.approx(0.91, abs=1e-6)
    assert set(preds[0].characters) == {"hatsune_miku"}
    assert preds[0].characters["hatsune_miku"] == pytest.approx(0.88, abs=1e-6)
    assert set(preds[0].rating) == {"general", "sensitive"}


def test_validate_regex_caches_compiled_pattern_and_dig_fast_path():
    p1 = validate_regex(r"^artists/([^/]+)/")
    p2 = validate_regex(r"^artists/([^/]+)/")
    assert p1 is p2
    with pytest.raises(ValueError, match="nested repeating quantifiers"):
        validate_regex(r"(a+)+$")

    assert _dig({"user": {"name": "alice"}}, "user.name") == "alice"
    assert _dig({"User": {"Artist Name": "bob"}}, "user.artist_name") == "bob"
