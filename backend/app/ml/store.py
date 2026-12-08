"""Offline-first model store.

Every model is identified by a registry key. Files are resolved from
``MODELS_PATH/<key>/`` first; downloads from Hugging Face only happen when
``ALLOW_MODEL_DOWNLOAD=true``. Model files can be redirected anywhere on disk with
``MODEL_OVERRIDES`` (JSON map of key -> path or directory), which is how users bring
their own ONNX exports.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.settings import settings

log = logging.getLogger(__name__)

HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{path}"


@dataclass(frozen=True)
class ModelSpec:
    kind: str  # tagger | detector | embedder
    repo: str
    subdir: str = ""  # path prefix inside the repo
    files: tuple[str, ...] = ()
    license: str = ""
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


REGISTRY: dict[str, ModelSpec] = {
    # --- taggers (SmilingWolf, Apache-2.0) ---
    "wd-eva02-large-tagger-v3": ModelSpec(
        kind="tagger",
        repo="SmilingWolf/wd-eva02-large-tagger-v3",
        files=("model.onnx", "selected_tags.csv"),
        license="Apache-2.0",
        notes="Highest quality WD tagger; ~1.26 GB.",
    ),
    "wd-swinv2-tagger-v3": ModelSpec(
        kind="tagger",
        repo="SmilingWolf/wd-swinv2-tagger-v3",
        files=("model.onnx", "selected_tags.csv"),
        license="Apache-2.0",
        notes="Good quality/speed balance.",
    ),
    "wd-v1-4-moat-tagger-v2": ModelSpec(
        kind="tagger",
        repo="SmilingWolf/wd-v1-4-moat-tagger-v2",
        files=("model.onnx", "selected_tags.csv"),
        license="Apache-2.0",
        notes="Fastest of the three; lowest quality.",
    ),
    # --- person detectors (deepghs YOLOv8 exports; see docs/LICENSES.md) ---
    "person_detect_v1.1_n": ModelSpec(
        kind="detector",
        repo="deepghs/anime_person_detection",
        subdir="person_detect_v1.1_n",
        files=("model.onnx", "labels.json", "threshold.json"),
        license="MIT (model card); trained with Ultralytics YOLOv8 (AGPL-3.0)",
        notes="Nano model: fastest, class-agnostic person detector.",
        extra={"imgutils": {"version": "v1.1", "level": "n"}},
    ),
    "person_detect_v1.1_s": ModelSpec(
        kind="detector",
        repo="deepghs/anime_person_detection",
        subdir="person_detect_v1.1_s",
        files=("model.onnx", "labels.json", "threshold.json"),
        license="MIT (model card); trained with Ultralytics YOLOv8 (AGPL-3.0)",
        notes="Small model: better recall than nano.",
        extra={"imgutils": {"version": "v1.1", "level": "s"}},
    ),
    "person_detect_v1.2_s": ModelSpec(
        kind="detector",
        repo="deepghs/anime_person_detection",
        subdir="person_detect_v1.2_s",
        files=("model.onnx", "labels.json", "threshold.json"),
        license="MIT (model card); trained with Ultralytics YOLOv8 (AGPL-3.0)",
        notes="Newer small model.",
        extra={"imgutils": {"version": "v1.2", "level": "s"}},
    ),
    "person_detect_v1.3_s": ModelSpec(
        kind="detector",
        repo="deepghs/anime_person_detection",
        subdir="person_detect_v1.3_s",
        files=("model.onnx", "labels.json", "threshold.json"),
        license="MIT (model card); trained with Ultralytics YOLOv8 (AGPL-3.0)",
        notes="Default. Newest small model (~45 MB, F1 0.86); good recall on group shots.",
        extra={"imgutils": {"version": "v1.3", "level": "s"}},
    ),
    # --- CCIP character embedders (7eu7d7 CCIP, OpenRAIL) ---
    "ccip-caformer-24-randaug-pruned": ModelSpec(
        kind="embedder",
        repo="deepghs/ccip_onnx",
        subdir="ccip-caformer-24-randaug-pruned",
        files=("model_feat.onnx", "model_metrics.onnx", "metrics.json", "cluster.json"),
        license="OpenRAIL",
        notes="Recommended CCIP; calibrated threshold 0.1785, OPTICS eps 0.1836/min_samples 5.",
        extra={
            "same_threshold": 0.17847511429108218,
            "optics_eps": 0.1836453739562513,
            "optics_min_samples": 5,
            "dbscan_eps": 0.12921094122454668,
            "input_size": 384,
        },
    ),
    "ccip-caformer-6-randaug-pruned_fp32": ModelSpec(
        kind="embedder",
        repo="deepghs/ccip_onnx",
        subdir="ccip-caformer-6-randaug-pruned_fp32",
        files=("model_feat.onnx", "model_metrics.onnx", "metrics.json", "cluster.json"),
        license="OpenRAIL",
        notes="Smaller/faster CCIP variant; calibrated threshold 0.1951.",
        extra={"same_threshold": 0.1951224011983088, "input_size": 384},
    ),
    "ccip-caformer-5_fp32": ModelSpec(
        kind="embedder",
        repo="deepghs/ccip_onnx",
        subdir="ccip-caformer-5_fp32",
        files=("model_feat.onnx", "model_metrics.onnx", "metrics.json", "cluster.json"),
        license="OpenRAIL",
        notes="Fastest CCIP variant; calibrated threshold 0.1840.",
        extra={"same_threshold": 0.18397327797685215, "input_size": 384},
    ),
}

# Keys that need no files: degraded fallbacks used when models are absent.
SYNTHETIC = {"whole_image", "fallback-hist768"}


class ModelNotAvailable(RuntimeError):
    """Raised when a required model file is missing and downloads are disabled."""


def model_dir(key: str) -> Path:
    clean = key.strip()
    if not clean or clean in {".", ".."} or "/" in clean or "\\" in clean:
        raise ValueError(f"invalid model key: {key!r}")
    root = settings.models_path.resolve()
    target = (root / clean).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"invalid model key: {key!r}")
    return settings.models_path / clean


def _override(key: str) -> Path | None:
    raw = settings.model_overrides.get(key)
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = settings.models_path / p
    return p


def _all_files(key: str) -> tuple[str, ...]:
    spec = REGISTRY.get(key)
    return spec.files if spec else ()


def model_file(key: str, filename: str, *, download: bool | None = None) -> Path:
    """Resolve a model file on disk, downloading it if allowed and needed."""
    if key in SYNTHETIC:
        raise ModelNotAvailable(f"'{key}' is a built-in fallback and has no files")

    override = _override(key)
    if override is not None:
        if override.is_dir():
            candidate = override / filename
        elif len(_all_files(key)) == 1:
            candidate = override  # single-file override (e.g. a bare .onnx)
        else:
            candidate = override.parent / filename
        if candidate.exists():
            return candidate
        raise ModelNotAvailable(
            f"MODEL_OVERRIDES['{key}'] points at '{override}' but '{candidate}' does not exist"
        )

    candidate = model_dir(key) / filename
    if candidate.exists() and candidate.stat().st_size > 0:
        return candidate

    want_download = settings.allow_model_download if download is None else download
    spec = REGISTRY.get(key)
    if spec is None:
        raise ModelNotAvailable(
            f"Unknown model '{key}'. Known: {', '.join(sorted(REGISTRY))}. "
            "Use MODEL_OVERRIDES to point at your own files."
        )
    if not want_download:
        raise ModelNotAvailable(
            f"{filename} for '{key}' is missing. Place it at {candidate} or set "
            f"ALLOW_MODEL_DOWNLOAD=true to fetch it from {spec.repo}."
        )
    return _download(spec, filename, candidate)


def optional_json(key: str, filename: str) -> dict[str, Any] | None:
    """Read an optional JSON sidecar (labels/threshold/metrics) if present."""
    try:
        path = model_file(key, filename, download=settings.allow_model_download)
    except ModelNotAvailable:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def model_available(key: str) -> bool:
    """True when the key is usable: built-in, overridden to real files, present, or downloadable."""
    if key in SYNTHETIC:
        return True
    if _override(key) is not None:
        try:
            files = _all_files(key) or ("",)
            return all(model_file(key, f).exists() for f in files)
        except ModelNotAvailable:
            return False
    files = _all_files(key)
    if not files:
        return False
    if all((model_dir(key) / f).exists() for f in files):
        return True
    return bool(settings.allow_model_download and key in REGISTRY)


def _download(spec: ModelSpec, filename: str, dest: Path) -> Path:
    inner = f"{spec.subdir}/{filename}" if spec.subdir else filename
    url = HF_RESOLVE.format(repo=spec.repo, path=inner)
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", url, dest)

    headers: dict[str, str] = {}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"

    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{filename}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with httpx.stream(
            "GET",
            url,
            timeout=httpx.Timeout(180.0, connect=15.0),
            headers=headers,
            follow_redirects=True,
        ) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            done = 0
            next_report = 50_000_000
            with open(fd, "wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    done += len(chunk)
                    if total and done >= next_report:
                        log.info(
                            "  %s: %.0f%% (%d/%d MB)",
                            filename,
                            100 * done / total,
                            done // 1_000_000,
                            total // 1_000_000,
                        )
                        next_report += 50_000_000
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


# --------------------------------------------------------------------- onnx session cache

_SESSIONS: dict[tuple[str, tuple[str, ...], int], Any] = {}
_SESSION_LOCK = threading.Lock()
_PRELOADED = False


def _preload_cuda(ort: Any) -> None:
    """Load the pip-installed CUDA/cuDNN wheels (``onnxruntime-gpu[cuda,cudnn]``) once."""
    global _PRELOADED
    if _PRELOADED:
        return
    _PRELOADED = True
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        return
    try:
        preload()
    except Exception as exc:  # noqa: BLE001 - a missing GPU must never break CPU inference
        log.warning("CUDA libraries could not be preloaded (%s); CPU will be used", exc)


def resolve_providers(available: set[str]) -> list[Any]:
    """Map settings to the ONNX Runtime provider list, always ending with CPU."""
    providers: list[Any] = []
    for name in settings.onnx_providers:
        if name not in available:
            continue
        if name == "CUDAExecutionProvider":
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": settings.gpu_device_id,
                        # grow the memory arena only as needed (the default doubles it)
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            )
        elif name == "OpenVINOExecutionProvider":
            providers.append(
                ("OpenVINOExecutionProvider", {"device_type": settings.openvino_device})
            )
        else:
            providers.append(name)
    if "CPUExecutionProvider" not in [p if isinstance(p, str) else p[0] for p in providers]:
        providers.append("CPUExecutionProvider")
    return providers


def onnx_session(path: Path, *, intra_op_threads: int | None = None):
    """Cached InferenceSession. ONNX Runtime sessions are thread-safe for Run()."""
    import onnxruntime as ort

    threads = intra_op_threads if intra_op_threads is not None else settings.onnx_threads
    wanted = tuple(settings.onnx_providers)
    key = (str(path.resolve()), wanted, int(threads or 0))
    with _SESSION_LOCK:
        cached = _SESSIONS.get(key)
        if cached is not None:
            return cached

        if "CUDAExecutionProvider" in wanted:
            _preload_cuda(ort)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # The CPU arena grows to the largest batch ever seen and never shrinks; plain
        # malloc/free (returned to the OS by app.memory) costs a few percent at most.
        so.enable_cpu_mem_arena = False
        if threads:
            # Caps CPU use per inference so a NAS stays responsive while indexing.
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1

        available = set(ort.get_available_providers())
        providers = resolve_providers(available)
        missing = [p for p in wanted if p not in available]
        if missing:
            log.warning(
                "Requested ONNX provider(s) %s not available in this image (have %s); "
                "falling back to CPU",
                missing,
                sorted(available),
            )
        log.info(
            "Loading ONNX %s (providers=%s, threads=%s)",
            path.name,
            [p if isinstance(p, str) else p[0] for p in providers],
            threads or "auto",
        )
        session = ort.InferenceSession(str(path), sess_options=so, providers=providers)
        _SESSIONS[key] = session
        return session


def clear_sessions() -> None:
    with _SESSION_LOCK:
        _SESSIONS.clear()


_RUN_LOCKS: dict[int, threading.Lock] = {}


def run_session(session: Any, feeds: dict[str, Any], outputs: list[str] | None = None) -> list:
    """``session.run`` with one inference at a time per model.

    ONNX Runtime allows concurrent ``Run`` calls, but on a GPU two big batches at once only
    double the activation memory: on Windows/WSL that silently spills into shared system
    RAM and inference becomes ~20x slower. Worker threads still overlap file reads and
    decoding; only the model call itself is serialised (on CPU it already uses every core).
    """
    with _SESSION_LOCK:
        lock = _RUN_LOCKS.setdefault(id(session), threading.Lock())
        if len(_RUN_LOCKS) > 64:
            live = {id(s) for s in _SESSIONS.values()}
            live.add(id(session))
            for sid in list(_RUN_LOCKS):
                if sid not in live and not _RUN_LOCKS[sid].locked():
                    _RUN_LOCKS.pop(sid, None)
    with lock:
        return session.run(outputs, feeds)


def input_name(session: Any) -> str:
    return session.get_inputs()[0].name


def output_names(session: Any) -> list[str]:
    return [o.name for o in session.get_outputs()]


def registry_summary() -> list[dict[str, Any]]:
    """Shown by the settings page: each model, its license, and whether it is present."""
    out: list[dict[str, Any]] = []
    for key, spec in sorted(REGISTRY.items()):
        directory = model_dir(key)
        files = directory.glob("*") if directory.exists() else []
        out.append(
            {
                "key": key,
                "kind": spec.kind,
                "repo": spec.repo,
                "files": list(spec.files),
                "license": spec.license,
                "notes": spec.notes,
                "present": _override(key) is not None
                or all((directory / f).exists() for f in spec.files),
                "path": str(directory),
                "size_bytes": sum(f.stat().st_size for f in files if f.is_file()),
            }
        )
    for key in sorted(SYNTHETIC):
        out.append(
            {
                "key": key,
                "kind": "fallback",
                "repo": "-",
                "files": [],
                "license": "-",
                "notes": "Built-in degraded fallback",
                "present": True,
                "path": "-",
                "size_bytes": 0,
            }
        )
    return out


def disk_usage() -> int:
    if not settings.models_path.exists():
        return 0
    return sum(f.stat().st_size for f in settings.models_path.rglob("*") if f.is_file())


def delete_model(key: str) -> bool:
    if key not in REGISTRY:
        return False
    try:
        directory = model_dir(key)
    except ValueError:
        return False
    if directory.exists():
        shutil.rmtree(directory, ignore_errors=True)
        return True
    return False
