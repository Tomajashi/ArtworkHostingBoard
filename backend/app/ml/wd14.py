"""WD14-style tagger (SmilingWolf ONNX models).

Preprocessing follows SmilingWolf's reference ONNX space: square-resize to the model's
input size, float32 NHWC in **BGR** channel order with values 0-255 (the models were
exported from Keras pipelines that consumed cv2's BGR arrays). The graph already ends in
sigmoid, so the raw output can be thresholded directly.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image

from app.enums import TagCategory
from app.ml.store import input_name, model_file, onnx_session, run_session
from app.settings import settings

log = logging.getLogger(__name__)

CATEGORY_GENERAL = 0
CATEGORY_CHARACTER = 4
CATEGORY_RATING = 9


@dataclass
class TagPrediction:
    general: dict[str, float] = field(default_factory=dict)
    characters: dict[str, float] = field(default_factory=dict)
    rating: dict[str, float] = field(default_factory=dict)
    model: str = ""

    def top(self, n: int = 20) -> list[tuple[str, float]]:
        merged = [(t, s) for t, s in self.general.items()]
        merged.sort(key=lambda x: x[1], reverse=True)
        return merged[:n]


@dataclass
class TagVocabulary:
    names: list[str]
    categories: list[int]
    # index -> name, split by category, in model output order
    general_idx: list[int]
    character_idx: list[int]
    rating_idx: list[int]
    general_arr: np.ndarray = field(init=False)
    character_arr: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.general_arr = np.asarray(self.general_idx, dtype=np.intp)
        self.character_arr = np.asarray(self.character_idx, dtype=np.intp)


@lru_cache(maxsize=4)
def load_vocabulary(key: str) -> TagVocabulary:
    path = model_file(key, "selected_tags.csv")
    names: list[str] = []
    cats: list[int] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            names.append(row["name"])
            cats.append(int(row["category"]))
    return TagVocabulary(
        names=names,
        categories=cats,
        general_idx=[i for i, c in enumerate(cats) if c == CATEGORY_GENERAL],
        character_idx=[i for i, c in enumerate(cats) if c == CATEGORY_CHARACTER],
        rating_idx=[i for i, c in enumerate(cats) if c == CATEGORY_RATING],
    )


class Wd14Tagger:
    """One ONNX session shared by all workers in the process."""

    def __init__(self, key: str | None = None) -> None:
        self.key = key or settings.tagger_model
        self._session = None
        self._vocab: TagVocabulary | None = None
        self._size: int | None = None
        self._input: str | None = None

    # -- setup ---------------------------------------------------------------
    def load(self) -> None:
        if self._session is not None:
            return
        onnx_path = model_file(self.key, "model.onnx")
        self._session = onnx_session(onnx_path)
        self._vocab = load_vocabulary(self.key)
        self._input = input_name(self._session)
        self._size = self._resolve_size()
        log.info(
            "Tagger %s ready: input=%s size=%d tags=%d (general=%d character=%d rating=%d)",
            self.key,
            self._input,
            self._size,
            len(self._vocab.names),
            len(self._vocab.general_idx),
            len(self._vocab.character_idx),
            len(self._vocab.rating_idx),
        )

    def _resolve_size(self) -> int:
        shape = self._session.get_inputs()[0].shape  # type: ignore[union-attr]
        for dim in shape[1:3]:
            if isinstance(dim, int) and dim > 0:
                return dim
        return 448

    # -- inference -----------------------------------------------------------
    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize to fit ``size`` then pad to a white square (SmilingWolf's reference space).

        Resizing before padding avoids allocating a full-resolution ``max(w, h)^2`` intermediate
        canvas for tall/wide comics and strips.
        """
        size = self._size or 448
        rgb = image.convert("RGB")
        w, h = rgb.size
        if w == size and h == size:
            return np.asarray(rgb, dtype=np.float32)[..., ::-1]  # RGB -> BGR, keeps 0-255
        scale = size / max(w, h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = rgb if (nw, nh) == (w, h) else rgb.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
        return np.asarray(canvas, dtype=np.float32)[..., ::-1]  # RGB -> BGR, keeps 0-255

    def run(self, images: list[Image.Image | np.ndarray]) -> list[TagPrediction]:
        """Tag pictures, or their ``preprocess()`` output when the caller let them go already."""
        if not images:
            return []
        self.load()
        chunks = []
        size = max(1, settings.tagger_batch_size)
        for start in range(0, len(images), size):
            batch = np.stack(
                [
                    img if isinstance(img, np.ndarray) else self.preprocess(img)
                    for img in images[start : start + size]
                ]
            )
            outputs: list[Any] = run_session(self._session, {self._input: batch.astype(np.float32)})
            chunks.append(np.asarray(outputs[0]).reshape(len(batch), -1))
        scores = np.concatenate(chunks, axis=0)

        vocab = self._vocab
        assert vocab is not None
        results: list[TagPrediction] = []
        # Keep everything above a low floor: thresholds are applied when image_tags are
        # materialised, so retuning a threshold never needs re-inference.
        floor = 0.05
        for row in scores:
            pred = TagPrediction(model=self.key)
            if vocab.general_arr.size:
                gen_scores = row[vocab.general_arr]
                for pos in np.flatnonzero(gen_scores >= floor).tolist():
                    idx = int(vocab.general_arr[pos])
                    pred.general[vocab.names[idx]] = float(gen_scores[pos])
            if vocab.character_arr.size:
                char_scores = row[vocab.character_arr]
                for pos in np.flatnonzero(char_scores >= floor).tolist():
                    idx = int(vocab.character_arr[pos])
                    pred.characters[vocab.names[idx]] = float(char_scores[pos])
            for i in vocab.rating_idx:
                pred.rating[vocab.names[i]] = float(row[i])
            results.append(pred)
        return results

    # -- helpers -------------------------------------------------------------
    def category_of(self, name: str) -> TagCategory:
        vocab = self._vocab or load_vocabulary(self.key)
        try:
            idx = vocab.names.index(name)
        except ValueError:
            return TagCategory.general
        if vocab.categories[idx] == CATEGORY_CHARACTER:
            return TagCategory.character
        if vocab.categories[idx] == CATEGORY_RATING:
            return TagCategory.meta
        return TagCategory.general


def merge_predictions(preds: list[TagPrediction]) -> TagPrediction:
    """One prediction for a video from its sampled frames.

    * characters and rating: the highest score of any frame. A character who appears in one
      scene still belongs to the video, and safe mode must see the most explicit frame.
    * general tags: the mean of the two best frames, so a tag needs to show up clearly in
      more than one frame (or overwhelmingly in one) instead of riding on a single
      misread frame.
    """
    if len(preds) == 1:
        return preds[0]
    out = TagPrediction(model=preds[0].model if preds else "")
    top = min(2, len(preds))
    general: dict[str, list[float]] = {}
    for pred in preds:
        for name, score in pred.general.items():
            general.setdefault(name, []).append(score)
        for name, score in pred.characters.items():
            out.characters[name] = max(score, out.characters.get(name, 0.0))
        for name, score in pred.rating.items():
            out.rating[name] = max(score, out.rating.get(name, 0.0))
    for name, scores in general.items():
        best = sorted(scores, reverse=True)[:top] + [0.0] * max(0, top - len(scores))
        out.general[name] = sum(best) / top
    return out


def rating_from_scores(scores: dict[str, float]) -> tuple[float, float, float, float]:
    """Map WD14 rating scores to (general, sensitive, questionable, explicit)."""
    return (
        float(scores.get("general", 0.0)),
        float(scores.get("sensitive", 0.0)),
        float(scores.get("questionable", 0.0)),
        float(scores.get("explicit", 0.0)),
    )
