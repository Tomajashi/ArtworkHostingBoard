"""Runtime-tunable settings.

Env/config-file values are the defaults; anything saved on the settings page lands in
``settings_kv`` and is re-applied to the in-process ``settings`` object. The API applies
overrides on each request that reads them, and the worker re-applies them before every job,
so retuning thresholds never needs a restart.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import SettingKV
from .settings import settings

log = logging.getLogger(__name__)

# key -> (kind, minimum, maximum). ``None`` bounds mean "unbounded".
NUMERIC_KEYS: dict[str, tuple[str, float | None, float | None]] = {
    "general_threshold": ("float", 0.0, 1.0),
    "character_threshold": ("float", 0.0, 1.0),
    "score_store_limit": ("int", 10, 5000),
    "detector_score_threshold": ("float", 0.0, 1.0),
    "detector_max_crops": ("int", 1, 100),
    "detector_batch_size": ("int", 1, 32),
    "min_crop_pixels": ("int", 8, 1024),
    "embed_batch_size": ("int", 1, 256),
    "tagger_batch_size": ("int", 1, 128),
    "gpu_mem_limit_mb": ("int", 0, 131072),
    "cluster_min_size": ("int", 1, 50),
    "cluster_min_samples": ("int", 1, 50),
    "inbox_min_size": ("int", 1, 50),
    "cluster_batch": ("int", 100, 20000),
    "cluster_cosine_eps": ("float", 0.01, 2.0),
    "cluster_name_majority": ("float", 0.0, 1.0),
    "assign_confirm_diff": ("float", 0.0, 2.0),
    "assign_suggest_diff": ("float", 0.0, 2.0),
    "assign_confirm_sim": ("float", 0.0, 1.0),
    "assign_suggest_sim": ("float", 0.0, 1.0),
    "knn_k": ("int", 1, 100),
    "master_weight": ("float", 1.0, 20.0),
    "weak_label_min_sim": ("float", 0.0, 1.0),
    "auto_accept_confidence": ("float", 0.0, 1.0),
    "worker_throttle_ms": ("int", 0, 60000),
    "scan_interval_minutes": ("int", 0, 7 * 24 * 60),
    "cluster_interval_minutes": ("int", 0, 7 * 24 * 60),
    "scan_threads": ("int", 1, 32),
    "scan_io_pause_ms": ("int", 0, 60000),
    "scan_missing_guard": ("float", 0.0, 1.0),
    "dedup_max_distance": ("int", 0, 16),
    "onnx_threads": ("int", 0, 256),
    "batch_images": ("int", 1, 128),
    "thumb_size": ("int", 64, 1024),
    "preview_size": ("int", 256, 4096),
    "gc_interval_minutes": ("int", 0, 7 * 24 * 60),
    "preview_cache_max_mb": ("int", 0, 100_000),
    "gc_prune_missing_days": ("int", -1, 3650),
    "page_size_default": ("int", 1, 500),
    "page_size_max": ("int", 1, 1000),
    "video_sample_frames": ("int", 1, 64),
    "saucenao_min_similarity": ("float", 0.0, 100.0),
}

# key -> allowed values (validated case-insensitively, stored as written).
CHOICE_KEYS: dict[str, tuple[str, ...]] = {
    "cluster_method": ("optics", "dbscan", "cosine"),
    "safe_rating_ceiling": ("general", "sensitive", "questionable", "explicit"),
    "safe_mode_style": ("hide", "blur"),
    "detector_backend": ("auto", "imgutils", "onnx", "whole_image"),
    "embed_backend": ("auto", "imgutils", "onnx", "fallback"),
    "gpu_profile": ("balanced", "max"),
    "tagger_model": ("wd-eva02-large-tagger-v3", "wd-swinv2-tagger-v3", "wd-v1-4-moat-tagger-v2"),
    "saucenao_max_rating": ("general", "sensitive", "questionable", "explicit"),
}

BOOL_KEYS: tuple[str, ...] = ("safe_mode_default", "use_gpu", "saucenao_enabled")

# Free text: key -> maximum length.
TEXT_KEYS: dict[str, int] = {
    "scan_folders": 8000,
    "library_client_path": 1024,
    "video_client_path": 1024,
}

# Free-text model keys: changing any of these means the loaded ONNX sessions are stale.
MODEL_KEYS: tuple[str, ...] = ("tagger_model", "detector_model", "embed_model")
# Everything that requires dropping cached models/sessions when it changes.
RELOAD_KEYS: tuple[str, ...] = MODEL_KEYS + (
    "use_gpu",
    "gpu_profile",
    "gpu_mem_limit_mb",
    "onnx_threads",
    "detector_backend",
    "embed_backend",
)
# Changing these re-materialises WD14 tags from stored scores (no inference).
RETHRESHOLD_KEYS: tuple[str, ...] = ("general_threshold", "character_threshold")

RUNTIME_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(
        tuple(NUMERIC_KEYS) + tuple(CHOICE_KEYS) + BOOL_KEYS + MODEL_KEYS + tuple(TEXT_KEYS)
    )
)

# Env/config defaults, captured before any DB override is applied, so the settings
# page can show "default vs current".
DEFAULTS: dict[str, Any] = {key: getattr(settings, key) for key in RUNTIME_KEYS}


def coerce(key: str, raw: Any) -> Any:
    """Convert a request/DB value into the type the settings field expects.

    Raises ValueError when the value is out of range or not an allowed choice.
    """
    if key in BOOL_KEYS:
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"{key} must be a boolean")
    if key in CHOICE_KEYS:
        text = str(raw).strip()
        allowed = CHOICE_KEYS[key]
        for option in allowed:
            if text.lower() == option.lower():
                return option
        raise ValueError(f"{key} must be one of {', '.join(allowed)}")
    if key in TEXT_KEYS:
        text = "" if raw is None else str(raw)
        if len(text) > TEXT_KEYS[key] or any(ord(c) < 32 and c not in "\n\r\t" for c in text):
            raise ValueError(f"{key} is too long or contains control characters")
        if key == "scan_folders":
            folders = [f.strip() for f in text.splitlines() if f.strip()]
            for folder in folders:
                parts = folder.replace("\\", "/").split("/")
                if ".." in parts or folder.startswith(("/", "\\")) or ":" in folder:
                    raise ValueError(f"scan_folders: {folder!r} is not a folder in the library")
            return "\n".join(folders)
        return text.strip()
    if key in MODEL_KEYS:
        from .ml.store import REGISTRY, SYNTHETIC

        text = str(raw).strip()
        if text not in REGISTRY and text not in SYNTHETIC:
            raise ValueError(f"{key} must be a registered model key")
        return text
    if key not in NUMERIC_KEYS:
        raise ValueError(f"{key} is not a runtime-tunable setting")
    kind, low, high = NUMERIC_KEYS[key]
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    if kind == "int":
        value = int(round(value))
    if low is not None and value < low:
        raise ValueError(f"{key} must be >= {low}")
    if high is not None and value > high:
        raise ValueError(f"{key} must be <= {high}")
    return value


def load_overrides(session: Session) -> dict[str, Any]:
    """Read settings_kv and return the valid, coerced subset of overrides."""
    out: dict[str, Any] = {}
    for key, value in session.execute(
        select(SettingKV.key, SettingKV.value).where(SettingKV.key.in_(RUNTIME_KEYS))
    ).all():
        try:
            out[key] = coerce(key, value)
        except ValueError as exc:
            log.warning("ignoring stored setting override: %s", exc)
    return out


_settings_lock = threading.Lock()
_last_refresh = 0.0
_applied_keys: set[str] = set()


def apply_overrides(session: Session) -> dict[str, Any]:
    """Push DB overrides onto the live settings object. Returns what was applied."""
    global _last_refresh
    applied = load_overrides(session)
    with _settings_lock:
        for stale_key in _applied_keys - set(applied):
            setattr(settings, stale_key, DEFAULTS[stale_key])
        _applied_keys.difference_update(_applied_keys - set(applied))
        for key, value in applied.items():
            setattr(settings, key, value)
            _applied_keys.add(key)
        _last_refresh = time.monotonic()
    return applied


def refresh_overrides_if_stale(session: Session, ttl: float = 5.0) -> None:
    """Re-read DB overrides at most once every ``ttl`` seconds so API picks up worker changes."""
    if time.monotonic() - _last_refresh < ttl:
        return
    apply_overrides(session)


def set_overrides(
    session: Session, values: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    """Persist validated overrides. Returns (applied, rejected)."""
    applied: dict[str, Any] = {}
    rejected: dict[str, str] = {}
    for key, raw in values.items():
        try:
            value = coerce(key, raw)
        except ValueError as exc:
            rejected[key] = str(exc)
            continue
        rendered = json.dumps(value) if isinstance(value, bool) else str(value)
        row = session.get(SettingKV, key)
        if row is None:
            session.add(SettingKV(key=key, value=rendered))
        else:
            row.value = rendered
        with _settings_lock:
            setattr(settings, key, value)
            _applied_keys.add(key)
        applied[key] = value
    session.commit()
    return applied, rejected


def clear_override(session: Session, key: str) -> bool:
    """Delete one override; the env default becomes live again after reload."""
    from .models import SettingKV

    row = session.get(SettingKV, key)
    if row is None:
        return False
    session.delete(row)
    session.commit()
    return True


def current_values() -> dict[str, Any]:
    """The live value of every runtime-tunable key (env default + applied overrides)."""
    return {key: getattr(settings, key) for key in RUNTIME_KEYS}


__all__ = [
    "BOOL_KEYS",
    "CHOICE_KEYS",
    "MODEL_KEYS",
    "RELOAD_KEYS",
    "RETHRESHOLD_KEYS",
    "NUMERIC_KEYS",
    "RUNTIME_KEYS",
    "TEXT_KEYS",
    "apply_overrides",
    "clear_override",
    "coerce",
    "current_values",
    "load_overrides",
    "set_overrides",
]
