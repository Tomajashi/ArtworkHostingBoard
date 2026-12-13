"""Person detection for multi-character images.

Three interchangeable backends, chosen by ``DETECTOR_BACKEND``:

``onnx``       Ultralytics YOLOv8 ONNX exports (deepghs/anime_person_detection and any
               other single-class YOLOv8 export). Self-contained: letterbox, decode, NMS.
``imgutils``   ``dghs-imgutils``'s ``detect_person`` (same models, their preprocessing).
``whole_image`` Degraded fallback: the whole image is one "person". Never guesses crops.

All backends return pixel-space boxes; the caller normalises them against image size.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from app import native
from app.ml.store import (
    input_name,
    model_file,
    onnx_session,
    optional_json,
    run_batched_oom_safe,
    run_session,
)
from app.settings import settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int
    score: float

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)

    @property
    def short_side(self) -> int:
        return min(self.x1 - self.x0, self.y1 - self.y0)

    def clamped(self, width: int, height: int) -> Box:
        x0 = max(0, min(self.x0, width - 1))
        y0 = max(0, min(self.y0, height - 1))
        x1 = max(x0 + 1, min(self.x1, width))
        y1 = max(y0 + 1, min(self.y1, height))
        return Box(x0, y0, x1, y1, self.score)

    def normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        return (
            self.x0 / width,
            self.y0 / height,
            (self.x1 - self.x0) / width,
            (self.y1 - self.y0) / height,
        )


class Detector(Protocol):
    name: str

    def detect(self, image: Image.Image) -> list[Box]: ...

    def detect_batch(self, images: list[Image.Image]) -> list[list[Box]]: ...


# --------------------------------------------------------------------------- helpers


def _iou(a: Box, b: Box) -> float:
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    return inter / (a.area + b.area - inter)


def nms(boxes: list[Box], iou_threshold: float) -> list[Box]:
    """Class-agnostic greedy NMS, highest score first."""
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: b.score, reverse=True):
        if all(_iou(box, k) <= iou_threshold for k in kept):
            kept.append(box)
    return kept


def select_crops(boxes: list[Box], width: int, height: int) -> list[Box]:
    """Drop tiny/low-confidence boxes, clamp to bounds, keep the largest N."""
    kept: list[Box] = []
    for box in boxes:
        if box.score < settings.detector_score_threshold:
            continue
        box = box.clamped(width, height)
        if box.short_side < settings.min_crop_pixels:
            continue
        kept.append(box)
    kept.sort(key=lambda b: b.area, reverse=True)
    return kept[: settings.detector_max_crops]


# --------------------------------------------------------------------------- onnx yolov8


class OnnxYoloDetector:
    """Ultralytics YOLOv8/v11 single-class ONNX export (input 1x3xSxS, RGB, 0-1)."""

    def __init__(self, key: str) -> None:
        self.key = key
        self.name = f"yolov8-onnx:{key}"
        self._session = None
        self._input: str | None = None
        self._imgsz = 640
        self._dynamic_batch = False
        self._threshold = 0.327  # deepghs threshold.json default; refined below

    def load(self) -> None:
        if self._session is not None:
            return
        self._session = onnx_session(model_file(self.key, "model.onnx"))
        self._input = input_name(self._session)
        shape = self._session.get_inputs()[0].shape  # type: ignore[union-attr]
        self._dynamic_batch = not (len(shape) >= 1 and isinstance(shape[0], int) and shape[0] == 1)
        if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0:
            self._imgsz = shape[2]
        else:
            # Dynamic-shape exports record their training size in the Ultralytics metadata.
            meta = self._session.get_modelmeta().custom_metadata_map  # type: ignore[union-attr]
            try:
                self._imgsz = int(json.loads(meta.get("imgsz", "[640]"))[0])
            except (TypeError, ValueError, IndexError):
                self._imgsz = 640
        sidecar = optional_json(self.key, "threshold.json")
        if sidecar and isinstance(sidecar.get("threshold"), int | float):
            self._threshold = float(sidecar["threshold"])
        log.info(
            "Detector %s ready (imgsz=%d, model_threshold=%.3f)",
            self.key,
            self._imgsz,
            self._threshold,
        )

    def _letterbox(self, image: Image.Image) -> tuple[np.ndarray, float, int, int]:
        rgb = image.convert("RGB")
        if native.enabled():
            return native.letterbox_nchw(np.asarray(rgb, dtype=np.uint8), self._imgsz)
        w, h = rgb.size
        scale = min(self._imgsz / w, self._imgsz / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = np.full((self._imgsz, self._imgsz, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (self._imgsz - nw) // 2, (self._imgsz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = np.asarray(resized)
        data = canvas.astype(np.float32) / 255.0
        data = np.transpose(data, (2, 0, 1))[None, ...]  # NCHW
        return data, scale, pad_x, pad_y

    def _decode_pred(self, pred: np.ndarray, scale: float, pad_x: int, pad_y: int) -> list[Box]:
        if pred.ndim != 2:
            log.warning("Unexpected detector output slice shape %s", pred.shape)
            return []
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # -> (anchors, 4 + n_classes)
        if pred.shape[1] < 5:
            log.warning("Detector output has only %d channels", pred.shape[1])
            return []

        boxes_cxcywh = pred[:, :4]
        scores = pred[:, 4:].max(axis=1)
        keep = np.flatnonzero(
            scores >= max(self._threshold, settings.detector_score_threshold) * 0.5
        )
        raw: list[Box] = []
        for i in keep:
            cx, cy, bw, bh = boxes_cxcywh[i]
            x0 = (cx - bw / 2 - pad_x) / scale
            y0 = (cy - bh / 2 - pad_y) / scale
            x1 = (cx + bw / 2 - pad_x) / scale
            y1 = (cy + bh / 2 - pad_y) / scale
            raw.append(
                Box(
                    int(round(x0)),
                    int(round(y0)),
                    int(round(x1)),
                    int(round(y1)),
                    float(scores[i]),
                )
            )
        return nms(raw, 0.5)

    def detect(self, image: Image.Image) -> list[Box]:
        self.load()
        data, scale, pad_x, pad_y = self._letterbox(image)
        out = run_session(self._session, {self._input: data})[0]
        pred = np.squeeze(out, axis=0) if out.ndim == 3 else out
        return self._decode_pred(pred, scale, pad_x, pad_y)

    def detect_batch(self, images: list[Image.Image]) -> list[list[Box]]:
        if not images:
            return []
        self.load()
        batch_size = settings.effective_detector_batch_size
        if len(images) == 1 or not self._dynamic_batch or batch_size <= 1:
            return [self.detect(img) for img in images]

        prepared = [self._letterbox(img) for img in images]

        def _run_chunk(chunk: list[tuple[np.ndarray, float, int, int]]) -> list[list[Box]]:
            batch = np.concatenate([item[0] for item in chunk], axis=0)
            out = run_session(self._session, {self._input: batch})[0]
            if out.ndim == 2:
                return [self._decode_pred(out, chunk[0][1], chunk[0][2], chunk[0][3])]
            return [
                self._decode_pred(out[idx], scale, pad_x, pad_y)
                for idx, (_arr, scale, pad_x, pad_y) in enumerate(chunk)
            ]

        return [
            boxes
            for chunk_boxes in run_batched_oom_safe(prepared, batch_size, _run_chunk)
            for boxes in chunk_boxes
        ]


# --------------------------------------------------------------------------- imgutils


class ImgutilsDetector:
    """``imgutils.detect.person.detect_person`` (or head detection) when installed."""

    def __init__(self, key: str) -> None:
        self.key = key
        self.name = f"imgutils:{key}"
        self._fn = None
        self._kwargs: dict[str, Any] = {}

    def load(self) -> None:
        if self._fn is not None:
            return
        from imgutils.detect.person import detect_person  # type: ignore[import-not-found]

        self._fn = detect_person
        from app.ml.store import REGISTRY

        spec = REGISTRY.get(self.key)
        hint = (spec.extra.get("imgutils") if spec else None) or {}
        self._kwargs = {"version": hint.get("version", "v1.1"), "level": hint.get("level", "s")}
        log.info("Detector imgutils %s ready (%s)", self.key, self._kwargs)

    def detect(self, image: Image.Image) -> list[Box]:
        self.load()
        results = self._fn(image, conf_threshold=settings.detector_score_threshold, **self._kwargs)
        boxes: list[Box] = []
        for (x0, y0, x1, y1), _label, score in results:
            boxes.append(Box(int(x0), int(y0), int(x1), int(y1), float(score)))
        return boxes

    def detect_batch(self, images: list[Image.Image]) -> list[list[Box]]:
        return [self.detect(img) for img in images]


# --------------------------------------------------------------------------- fallback


class WholeImageDetector:
    """No detector available: treat the whole image as one subject.

    Explicitly recorded on each detection (``detector='whole_image'``) so the UI can warn
    that multi-person images will be mixed together.
    """

    def __init__(self) -> None:
        self.name = "whole_image"

    def detect(self, image: Image.Image) -> list[Box]:
        w, h = image.size
        return [Box(0, 0, w, h, 1.0)]

    def detect_batch(self, images: list[Image.Image]) -> list[list[Box]]:
        return [self.detect(img) for img in images]


# --------------------------------------------------------------------------- factory


def build_detector() -> Detector:
    """Pick a detector backend, degrading loudly rather than failing the pipeline.

    ``auto`` prefers the self-contained ONNX path because it honours ``/models`` and
    ``ALLOW_MODEL_DOWNLOAD``; ``dghs-imgutils`` (if installed) keeps its own HF cache.
    """
    wanted = settings.detector_backend
    key = settings.detector_model

    if wanted in ("auto", "onnx"):
        try:
            det: Detector = OnnxYoloDetector(key)
            det.load()  # type: ignore[attr-defined]
            return det
        except Exception as exc:  # noqa: BLE001 - backend probing
            if wanted == "onnx":
                raise
            log.info("ONNX detector %s unavailable (%s); trying imgutils", key, exc)

    if wanted in ("auto", "imgutils"):
        try:
            det = ImgutilsDetector(key)
            det.load()  # type: ignore[attr-defined]
            return det
        except Exception as exc:  # noqa: BLE001
            if wanted == "imgutils":
                raise
            log.warning(
                "No person detector available (%s). Falling back to whole-image detection: "
                "multi-person images will be treated as one subject until a detector model is "
                "provided.",
                exc,
            )

    return WholeImageDetector()
