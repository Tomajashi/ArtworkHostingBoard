"""Runtime configuration, all overridable by environment variables (see .env.example)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AuthMode = Literal["none", "password", "proxy-header"]
TaggerModel = Literal["wd-eva02-large-tagger-v3", "wd-swinv2-tagger-v3", "wd-v1-4-moat-tagger-v2"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # `model_overrides` is a real field, not a pydantic-model field.
        protected_namespaces=(),
    )

    # --- paths ---
    library_path: Path = Path("/library")
    data_path: Path = Path("/data")
    models_path: Path = Path("/models")
    export_path: Path | None = None

    # --- database ---
    database_url: str = "postgresql+psycopg://board:board@localhost:5432/board"
    db_pool_size: int = 10
    db_max_overflow: int = 10
    db_echo: bool = False

    # --- auth ---
    auth_mode: AuthMode = "none"
    proxy_user_header: str = "x-forwarded-user"
    session_secret: str = "change-me"
    # pbkdf2_sha256$<iterations>$<salt>$<hash>, as printed by `board passwd`
    password_hash: str = ""
    # comma-separated origins for the SPA when it is not served by this app
    cors_origins: str = ""

    # --- models ---
    tagger_model: TaggerModel = "wd-eva02-large-tagger-v3"
    detector_model: str = "person_detect_v1.1_n"
    embed_model: str = "ccip-caformer-24-randaug-pruned"
    use_gpu: bool = False
    providers: str = (
        ""  # comma separated override, e.g. "CUDAExecutionProvider,CPUExecutionProvider"
    )
    # Set false for a fully offline box: drop the model files into /models/<key>/ yourself.
    allow_model_download: bool = True
    hf_token: str = ""
    detector_backend: str = "auto"  # auto | imgutils | onnx | whole_image
    embed_backend: str = "auto"  # auto | imgutils | onnx | fallback
    # JSON map of extra download URLs, e.g. MODEL_OVERRIDES='{"yolov8n.onnx":"https://my.nas/yolo.onnx"}'
    model_overrides: dict[str, str] = {}

    # --- tag thresholds (applied at read time; raw scores are stored) ---
    general_threshold: float = 0.35
    character_threshold: float = 0.85
    # how many top raw scores we persist per image per category (keeps DB small, allows retuning)
    score_store_limit: int = 300

    # --- detection / embedding ---
    detector_score_threshold: float = 0.40
    detector_max_crops: int = 12
    min_crop_pixels: int = 48  # crops smaller than this are dropped as noise
    embed_batch_size: int = 32

    # --- clustering / assignment ---
    # CCIP's own metric is a *difference* (lower = same character); its published
    # same-threshold for ccip-caformer-24-randaug-pruned is 0.1785. Cosine similarity is
    # only used for candidate retrieval and for the degraded fallback embedder.
    cluster_min_size: int = 3
    inbox_min_size: int = 3
    cluster_method: str = "optics"  # optics | dbscan | cosine
    cluster_batch: int = 1500  # detections per clustering pass (NxN matrix size)
    cluster_cosine_eps: float = 0.30  # eps when clustering on cosine distance
    cluster_name_majority: float = 0.60  # WD14 character agreement needed to auto-name
    assign_confirm_diff: float = 0.14  # CCIP difference <= this -> auto-assign
    assign_suggest_diff: float = 0.22  # CCIP difference <= this -> suggestion
    assign_confirm_sim: float = 0.62  # cosine equivalents (fallback embedder)
    assign_suggest_sim: float = 0.45
    knn_k: int = 10
    weak_label_min_sim: float = 0.85  # WD character score that counts as a weak label
    auto_accept_confidence: float = 0.90  # bulk-accept floor when a job asks for auto-accept

    # --- pipeline ---
    worker_concurrency: int = 2
    worker_throttle_ms: int = 0
    scan_interval_minutes: int = 30
    batch_images: int = 16
    max_image_pixels: int = 64_000_000  # decompression-bomb guard
    max_image_bytes: int = 120_000_000

    # --- thumbnails ---
    thumb_size: int = 256
    preview_size: int = 1280

    # --- ratings / ui defaults ---
    # Safe mode hides anything above this WD14 rating level.
    safe_rating_ceiling: str = "sensitive"  # general | sensitive | questionable | explicit
    safe_mode_default: bool = False

    # --- api ---
    page_size_default: int = 60
    page_size_max: int = 200

    @field_validator("library_path", "data_path", "models_path")
    @classmethod
    def _expand(cls, v: Path) -> Path:
        return Path(str(v)).expanduser()

    @property
    def thumb_dir(self) -> Path:
        return self.data_path / "thumbs"

    @property
    def cache_dir(self) -> Path:
        return self.data_path / "cache"

    @property
    def onnx_providers(self) -> list[str]:
        if self.providers:
            return [p.strip() for p in self.providers.split(",") if p.strip()]
        if self.use_gpu:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
