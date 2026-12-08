"""Tests for user-selectable GPU profiles, batched inference, and CUDA OOM recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image as PILImage
from sqlalchemy import select

from app.enums import JobType
from app.ml.detect import OnnxYoloDetector
from app.ml.embed import CcipEmbedder
from app.ml.store import is_oom_error, resolve_providers, run_batched_oom_safe
from app.ml.wd14 import TagPrediction
from app.models import Detection, Image
from app.pipeline import queue
from app.pipeline import scan as scan_mod
from app.settings import settings
from app.tasks import handlers


def test_resolve_providers_respects_profile_and_mem_limit(monkeypatch):
    monkeypatch.setattr(settings, "providers", "")
    monkeypatch.setattr(settings, "use_gpu", False)
    assert resolve_providers({"CUDAExecutionProvider", "CPUExecutionProvider"}) == [
        "CPUExecutionProvider"
    ]

    monkeypatch.setattr(settings, "use_gpu", True)
    monkeypatch.setattr(settings, "gpu_backend", "cuda")
    monkeypatch.setattr(settings, "gpu_profile", "balanced")
    monkeypatch.setattr(settings, "gpu_mem_limit_mb", 0)
    balanced = resolve_providers({"CUDAExecutionProvider", "CPUExecutionProvider"})
    assert balanced[0][0] == "CUDAExecutionProvider"
    assert balanced[0][1]["arena_extend_strategy"] == "kSameAsRequested"
    assert balanced[0][1]["cudnn_conv_algo_search"] == "HEURISTIC"
    assert "gpu_mem_limit" not in balanced[0][1]

    monkeypatch.setattr(settings, "gpu_profile", "max")
    monkeypatch.setattr(settings, "gpu_mem_limit_mb", 6144)
    maxed = resolve_providers({"CUDAExecutionProvider", "CPUExecutionProvider"})
    assert maxed[0][0] == "CUDAExecutionProvider"
    assert maxed[0][1]["arena_extend_strategy"] == "kNextPowerOfTwo"
    assert maxed[0][1]["cudnn_conv_algo_search"] == "EXHAUSTIVE"
    assert maxed[0][1]["cudnn_conv_use_max_workspace"] == "1"
    assert maxed[0][1]["gpu_mem_limit"] == str(6144 * 1024 * 1024)
    assert maxed[-1] == "CPUExecutionProvider"


def test_run_batched_oom_safe_halves_on_cuda_oom():
    assert is_oom_error(RuntimeError("CUDA_OUT_OF_MEMORY: failed to allocate memory"))
    assert not is_oom_error(ValueError("bad shape"))

    attempted_sizes: list[int] = []

    def fn(chunk):
        attempted_sizes.append(len(chunk))
        if len(chunk) > 2:
            raise RuntimeError("CUDA failure: BFCArena out of memory")
        return [x * 10 for x in chunk]

    result = run_batched_oom_safe([1, 2, 3, 4, 5, 6, 7], 8, fn)
    assert [x for sub in result for x in sub] == [10, 20, 30, 40, 50, 60, 70]
    assert attempted_sizes[0] == 7
    assert any(size <= 2 for size in attempted_sizes)

    with pytest.raises(RuntimeError, match="out of memory"):
        run_batched_oom_safe(
            [1], 4, lambda _c: (_ for _ in ()).throw(RuntimeError("out of memory"))
        )

    with pytest.raises(ValueError, match="not oom"):
        run_batched_oom_safe([1, 2], 4, lambda _c: (_ for _ in ()).throw(ValueError("not oom")))


@dataclass
class _FakeInput:
    name: str
    shape: list[int | str]


class _BatchYoloSession:
    def __init__(self, dynamic: bool) -> None:
        self.calls: list[int] = []
        self._dynamic = dynamic

    def get_inputs(self):
        return [_FakeInput("images", ["batch" if self._dynamic else 1, 3, 640, 640])]

    def run(self, _names, feeds):
        batch = feeds["images"]
        self.calls.append(int(batch.shape[0]))
        out = np.zeros((batch.shape[0], 5, 16), dtype=np.float32)
        for i in range(batch.shape[0]):
            out[i, :, i] = [320, 320, 100 + 20 * i, 120, 0.9]
        return [out]


def test_yolo_detect_batch_dynamic_and_static(monkeypatch):
    monkeypatch.setattr(settings, "detector_batch_size", 4)
    imgs = [PILImage.new("RGB", (640, 640)) for _ in range(3)]

    dyn = OnnxYoloDetector("person_detect_v1.3_s")
    dyn_sess = _BatchYoloSession(dynamic=True)
    dyn._session, dyn._input, dyn._imgsz, dyn._threshold = dyn_sess, "images", 640, 0.3
    dyn._dynamic_batch = True
    dyn.load = lambda: None  # type: ignore[method-assign]
    boxes_batch = dyn.detect_batch(imgs)
    assert dyn_sess.calls == [3]
    assert [boxes[0].x0 for boxes in boxes_batch] == [270, 260, 250]

    static = OnnxYoloDetector("person_detect_v1.3_s")
    static_sess = _BatchYoloSession(dynamic=False)
    static._session, static._input, static._imgsz, static._threshold = (
        static_sess,
        "images",
        640,
        0.3,
    )
    static._dynamic_batch = False
    static.load = lambda: None  # type: ignore[method-assign]
    boxes_static = static.detect_batch(imgs)
    assert static_sess.calls == [1, 1, 1]
    assert len(boxes_static) == 3


def test_ccip_embed_accepts_preprocessed_arrays_and_handles_oom(monkeypatch):
    monkeypatch.setattr(settings, "use_gpu", True)
    monkeypatch.setattr(settings, "gpu_profile", "max")
    monkeypatch.setattr(settings, "embed_batch_size", 32)
    assert settings.effective_embed_batch_size == 64

    emb = CcipEmbedder("ccip-caformer-24-randaug-pruned")
    emb._feat = object()
    emb._feat_input = "input"
    emb.has_metric = False
    emb.load = lambda: None  # type: ignore[method-assign]

    seen_batches: list[int] = []

    def fake_run(_sess, feeds):
        batch = feeds["input"]
        seen_batches.append(int(batch.shape[0]))
        if batch.shape[0] > 2:
            raise RuntimeError("CUDA out of memory")
        vecs = np.ones((batch.shape[0], 768), dtype=np.float32)
        return [vecs]

    monkeypatch.setattr("app.ml.embed.run_session", fake_run)
    crops = [emb.preprocess(PILImage.new("RGB", (64, 64))) for _ in range(4)]
    feats = emb.embed(crops)
    assert feats.shape == (4, 768)
    assert seen_batches[0] == 4
    assert seen_batches.count(2) == 2


def test_handle_tag_batches_detection_and_embedding_in_gpu_max_mode(session, library, monkeypatch):
    folder = library / "batch"
    folder.mkdir(parents=True)
    for n in range(4):
        PILImage.new("RGB", (160, 120), (220, 40 + 5 * n, 40)).save(folder / f"{n}.png")
    scan_mod.scan(session)
    session.commit()

    monkeypatch.setattr(settings, "use_gpu", True)
    monkeypatch.setattr(settings, "gpu_profile", "max")
    monkeypatch.setattr(settings, "detector_batch_size", 4)
    monkeypatch.setattr(settings, "min_crop_pixels", 10)

    calls = {"tag": 0, "detect_batch": [], "embed": []}

    class BatchTagger:
        key = "fake-tagger"

        def preprocess(self, img):
            return np.asarray(img.resize((32, 32)), dtype=np.float32)

        def run(self, pics):
            calls["tag"] += 1
            return [
                TagPrediction(
                    general={"1girl": 0.9},
                    characters={"hatsune_miku": 0.92},
                    rating={"general": 0.95},
                    model=self.key,
                )
                for _ in pics
            ]

    class BatchDetector:
        name = "fake-yolo"

        def detect_batch(self, pics):
            calls["detect_batch"].append(len(pics))
            from app.ml.detect import Box

            return [[Box(10, 10, 90, 90, 0.95)] for _ in pics]

    class BatchEmbedder:
        name = "fake-ccip"

        def preprocess(self, img):
            return np.zeros((3, 16, 16), dtype=np.float32)

        def embed(self, crops):
            calls["embed"].append(len(crops))
            return np.ones((len(crops), 768), dtype=np.float32)

    monkeypatch.setattr(handlers, "get_tagger", lambda: BatchTagger())
    monkeypatch.setattr(handlers, "get_detector", lambda: BatchDetector())
    monkeypatch.setattr(handlers, "get_embedder", lambda: BatchEmbedder())

    job = queue.claim(session, types=[JobType.tag])
    session.commit()
    handlers.handle_tag(session, job)
    session.commit()

    assert calls["tag"] == 1
    assert calls["detect_batch"] == [4]
    assert calls["embed"] == [4]
    assert session.execute(select(Image).where(Image.has_embedding.is_(False))).first() is None
    assert len(session.execute(select(Detection)).scalars().all()) == 4


def test_gpu_settings_api_and_system_info(client, monkeypatch):
    monkeypatch.setattr(settings, "use_gpu", False)
    monkeypatch.setattr(settings, "gpu_profile", "balanced")

    info = client.get("/api/system/info")
    assert info.status_code == 200
    body = info.json()
    assert "gpu_info" in body
    assert body["gpu_info"]["use_gpu"] is False
    assert body["gpu_info"]["gpu_profile"] == "balanced"

    res = client.put(
        "/api/settings",
        json={"values": {"use_gpu": True, "gpu_profile": "max", "gpu_mem_limit_mb": 4096}},
    )
    assert res.status_code == 200
    assert res.json()["applied"] == {
        "use_gpu": True,
        "gpu_profile": "max",
        "gpu_mem_limit_mb": 4096,
    }

    info2 = client.get("/api/system/info").json()
    assert info2["gpu_info"]["use_gpu"] is True
    assert info2["gpu_info"]["gpu_profile"] == "max"
    assert info2["gpu_info"]["gpu_max_active"] is True
    assert info2["gpu_info"]["effective_batches"]["tagger"] >= 16
    assert info2["gpu_info"]["effective_batches"]["embed"] >= 64
    assert info2["gpu_info"]["effective_batches"]["detector"] >= 8
