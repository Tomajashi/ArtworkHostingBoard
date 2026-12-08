"""Character embeddings (CCIP) plus a degraded fallback.

CCIP (https://huggingface.co/deepghs/ccip_onnx) ships two ONNX graphs per model:

* ``model_feat.onnx``    crop -> 768-d feature
* ``model_metrics.onnx`` (N,768) -> (N,N) *difference* matrix, i.e. the calibrated
  same-character metric the model was validated with (default threshold ~0.178 for
  ``ccip-caformer-24-randaug-pruned``).

Features are stored **un-normalised** in ``detections.embedding``: pgvector's cosine
distance ignores magnitude, and the metric head expects the raw feature space. Cosine is
used only to fetch candidates cheaply; the metric head is the authoritative judge when it
is available.
"""

from __future__ import annotations

import logging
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

EMBED_DIM = 768
# CLIP-style normalisation used by the CCIP exports.
CCIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CCIP_STD = (0.26862954, 0.26130258, 0.27577711)


class Embedder(Protocol):
    name: str
    has_metric: bool

    def embed(self, images: list[Image.Image]) -> np.ndarray: ...

    def differences(self, features: np.ndarray) -> np.ndarray: ...


class CcipEmbedder:
    def __init__(self, key: str) -> None:
        self.key = key
        self.name = key
        self.has_metric = False
        self._feat = None
        self._metric = None
        self._feat_input: str | None = None
        self._metric_input: str | None = None
        spec_extra: dict[str, Any] = {}
        from app.ml.store import REGISTRY

        spec = REGISTRY.get(key)
        if spec:
            spec_extra = spec.extra
        self.input_size = int(spec_extra.get("input_size", 384))
        self.same_threshold = float(spec_extra.get("same_threshold", 0.1785))
        self.optics_eps = float(spec_extra.get("optics_eps", 0.1836))
        self.optics_min_samples = int(spec_extra.get("optics_min_samples", 5))
        self.dbscan_eps = float(spec_extra.get("dbscan_eps", 0.1292))

    def load(self) -> None:
        if self._feat is not None:
            return
        self._feat = onnx_session(model_file(self.key, "model_feat.onnx"))
        self._feat_input = input_name(self._feat)
        try:
            self._metric = onnx_session(model_file(self.key, "model_metrics.onnx"))
            self._metric_input = input_name(self._metric)
            self.has_metric = True
        except Exception as exc:  # noqa: BLE001 - metric head is optional
            log.warning(
                "CCIP metric head unavailable for %s (%s); using cosine only", self.key, exc
            )

        # Prefer the calibrated numbers shipped with the model over the registry defaults.
        metrics = optional_json(self.key, "metrics.json")
        if metrics and isinstance(metrics.get("threshold"), int | float):
            self.same_threshold = float(metrics["threshold"])
        cluster = optional_json(self.key, "cluster.json")
        if cluster:
            optics = cluster.get("optics") or {}
            if isinstance(optics.get("eps"), int | float):
                self.optics_eps = float(optics["eps"])
            if isinstance(optics.get("min_samples"), int):
                self.optics_min_samples = optics["min_samples"]
            dbscan = cluster.get("dbscan_2") or {}
            if isinstance(dbscan.get("eps"), int | float):
                self.dbscan_eps = float(dbscan["eps"])
        log.info(
            "Embedder %s ready (size=%d, same_threshold=%.4f, "
            "optics eps=%.4f/min_samples=%d, metric=%s)",
            self.key,
            self.input_size,
            self.same_threshold,
            self.optics_eps,
            self.optics_min_samples,
            self.has_metric,
        )

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """Same as ``imgutils.metrics.ccip._preprocess_image``: CHW, CLIP mean/std."""
        rgb = image.convert("RGB")
        if native.enabled():
            return native.ccip_preprocess(
                np.asarray(rgb, dtype=np.uint8), self.input_size, CCIP_MEAN, CCIP_STD
            )
        img = rgb.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        data = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0  # HWC -> CHW
        mean = np.asarray(CCIP_MEAN, dtype=np.float32)[:, None, None]
        std = np.asarray(CCIP_STD, dtype=np.float32)[:, None, None]
        return (data - mean) / std

    def preprocess(self, image: Image.Image) -> np.ndarray:
        return self._preprocess(image)

    def embed(self, images: list[Image.Image | np.ndarray]) -> np.ndarray:
        if not images:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.load()

        def _run_chunk(chunk: list[Image.Image | np.ndarray]) -> np.ndarray:
            batch = np.stack(
                [item if isinstance(item, np.ndarray) else self._preprocess(item) for item in chunk]
            ).astype(np.float32)
            feats = run_session(self._feat, {self._feat_input: batch})[0]
            return np.asarray(feats, dtype=np.float32).reshape(len(chunk), -1)

        out = run_batched_oom_safe(images, settings.effective_embed_batch_size, _run_chunk)
        result = np.concatenate(out, axis=0)
        if result.shape[1] != EMBED_DIM:
            raise RuntimeError(
                f"Embedder {self.key} produced {result.shape[1]}-d features but the schema "
                f"expects {EMBED_DIM}. Point EMBED_MODEL at a {EMBED_DIM}-d model, or widen "
                "the vector column and re-run the migration."
            )
        return result

    def differences(self, features: np.ndarray) -> np.ndarray:
        """Calibrated pairwise difference matrix (lower = more similar)."""
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if not self.has_metric:
            return cosine_distance(features)
        self.load()
        out = run_session(self._metric, {self._metric_input: features})[0]
        return np.asarray(out, dtype=np.float32)


class ImgutilsEmbedder:
    """Same CCIP models, loaded through ``dghs-imgutils`` (its own model cache)."""

    def __init__(self, model: str = "ccip-caformer-24-randaug-pruned") -> None:
        self.key = model
        self.name = f"imgutils:{model}"
        self.has_metric = True
        self._mod = None

    def load(self) -> None:
        if self._mod is None:
            from imgutils.metrics import ccip as mod  # type: ignore[import-not-found]

            self._mod = mod

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.load()
        feats = self._mod.ccip_batch_extract_features(images, model=self.key)  # type: ignore[union-attr]
        return np.asarray(feats, dtype=np.float32).reshape(len(images), -1)

    def differences(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        self.load()
        out = self._mod.ccip_batch_differences([f for f in features], model=self.key)  # type: ignore[union-attr]
        return np.asarray(out, dtype=np.float32)


# --------------------------------------------------------------------------- fallback


class FallbackEmbedder:
    """Deterministic 768-d colour/layout descriptor.

    Used only when no CCIP model is available so the pipeline still runs end-to-end. It
    separates obvious colour/layout differences but will happily cluster different
    characters together, so every cluster it produces is flagged ``review_needed``.
    """

    name = "fallback-hist768"
    has_metric = False

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        return (
            np.stack([self._one(img) for img in images]).astype(np.float32)
            if images
            else np.zeros((0, EMBED_DIM), dtype=np.float32)
        )

    def _one(self, image: Image.Image) -> np.ndarray:
        img = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0

        parts: list[np.ndarray] = []
        # Global colour histograms (R/G/B, 32 bins each) = 96
        for c in range(3):
            hist, _ = np.histogram(arr[..., c], bins=32, range=(0.0, 1.0))
            parts.append(hist.astype(np.float32) / hist.sum())
        # Dominant-colour-ish spatial layout: 4x4 tiles x mean rgb = 48
        for ty in range(4):
            for tx in range(4):
                tile = arr[ty * 16 : (ty + 1) * 16, tx * 16 : (tx + 1) * 16]
                parts.append(tile.reshape(-1, 3).mean(axis=0))
        # Hue/saturation histogram = 48
        mx = arr.max(axis=2)
        mn = arr.min(axis=2)
        diff = np.maximum(mx - mn, 1e-6)
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        hue = (
            np.where(
                mx == r,
                (g - b) / diff % 6.0,
                np.where(mx == g, (b - r) / diff + 2.0, (r - g) / diff + 4.0),
            )
            / 6.0
            % 1.0
        )
        sat = diff / np.maximum(mx, 1e-6)
        for channel in (hue, sat, mx):
            hist, _ = np.histogram(channel, bins=16, range=(0.0, 1.0))
            parts.append(hist.astype(np.float32) / hist.sum())
        # Edge orientation histogram (sobel-ish) = 36
        gx = np.abs(np.diff(arr.mean(axis=2), axis=1)).mean(axis=0)
        gy = np.abs(np.diff(arr.mean(axis=2), axis=0)).mean(axis=1)
        mag = np.sqrt(gx[:, None] ** 2 + gy[None, :] ** 2)
        ang = (np.arctan2(gy[None, :], gx[:, None]) + np.pi) / (2 * np.pi)
        hist, _ = np.histogram(ang, bins=36, range=(0.0, 1.0), weights=mag)
        parts.append(hist.astype(np.float32) / max(hist.sum(), 1e-6))
        # 2x2 gradient energy layout = 4
        for ty in range(2):
            for tx in range(2):
                parts.append(
                    np.array(
                        [mag[ty * 32 : (ty + 1) * 32, tx * 32 : (tx + 1) * 32].mean()],
                        dtype=np.float32,
                    )
                )

        vec = np.concatenate(parts)
        if vec.size < EMBED_DIM:
            vec = np.pad(vec, (0, EMBED_DIM - vec.size))
        elif vec.size > EMBED_DIM:
            vec = vec[:EMBED_DIM]
        return vec / max(float(np.linalg.norm(vec)), 1e-6)

    def differences(self, features: np.ndarray) -> np.ndarray:
        return cosine_distance(features)


# --------------------------------------------------------------------------- math


def cosine_distance(features: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance matrix (0 = identical direction)."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-9)
    unit = features / norms
    sim = unit @ unit.T
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return (1.0 - sim).astype(np.float32)


def unit_normalize(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(features, axis=-1, keepdims=True)
    return features / np.maximum(norms, 1e-9)


# --------------------------------------------------------------------------- factory


def build_embedder() -> Embedder:
    wanted = settings.embed_backend
    key = settings.embed_model

    if wanted in ("auto", "onnx"):
        try:
            emb = CcipEmbedder(key)
            emb.load()
            return emb
        except Exception as exc:  # noqa: BLE001 - backend probing
            if wanted == "onnx":
                raise
            log.warning(
                "CCIP embedder %s unavailable (%s); trying imgutils",
                key,
                exc,
            )

    if wanted in ("auto", "imgutils"):
        try:
            emb = ImgutilsEmbedder()
            emb.load()
            return emb
        except Exception as exc:  # noqa: BLE001 - backend probing
            if wanted == "imgutils":
                raise
            log.warning(
                "imgutils CCIP unavailable (%s). Falling back to a colour/layout descriptor: "
                "character clustering will be unreliable until a CCIP model is provided.",
                exc,
            )

    return FallbackEmbedder()
