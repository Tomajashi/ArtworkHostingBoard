"""Runtime configuration, all overridable by environment variables (see .env.example)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AuthMode = Literal["none", "password", "proxy-header"]
TaggerModel = Literal["wd-eva02-large-tagger-v3", "wd-swinv2-tagger-v3", "wd-v1-4-moat-tagger-v2"]
GpuBackend = Literal["cuda", "openvino"]
GpuProfile = Literal["balanced", "max"]

# Values shipped in .env.example / docker-compose.yml. A secret equal to one of these is
# public knowledge, so it is treated as "not set" and a per-install key is generated instead.
PLACEHOLDER_SECRETS = frozenset(
    {"", "change-me", "replace-this-with-a-long-random-value", "changeme"}
)

# Folders NAS appliances and desktop OSes sprinkle through shares. Synology's @eaDir in
# particular is full of JPEG thumbnails that would otherwise be indexed as artwork.
DEFAULT_SCAN_EXCLUDE = (
    "@eaDir,#recycle,#snapshot,@Recycle,@Recently-Snapshot,.@__thumb,.snapshot,.snapshots,"
    ".zfs,$RECYCLE.BIN,System Volume Information,.Trash-*,.Trashes,.thumbnails,"
    ".AppleDouble,.DS_Store,lost+found,.stfolder,.stversions"
)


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
    # Where /library comes from, as configured in .env / compose (shown on the settings page;
    # changing the share itself is done by scripts/set-library). Never holds the password.
    library_source: Literal["bind", "smb", "nfs"] = "bind"
    library_host_path: str = ""
    library_mode: str = "ro"
    nas_host: str = ""
    smb_share: str = ""
    smb_version: str = "3.0"
    smb_username: str = ""
    nfs_export: str = ""
    nfs_version: str = "4.1"
    # Library-relative folders to index, one per line; empty = the whole library.
    scan_folders: str = ""
    # How a PC reaches /library (X:\art, \\nas\share\art, /Volumes/art), shown next to
    # each file so it can be copied. Empty: derived from the SMB share when there is one.
    library_client_path: str = ""
    # URL prefix when served behind a reverse proxy that does not strip it, e.g. /artwork.
    base_path: str = ""
    # Second library root for videos (compose mounts VIDEO_HOST_PATH or a share here). It is
    # scanned when the folder exists; videos are tagged from frames sampled across them.
    video_path: Path = Path("/videos")
    video_host_path: str = ""
    smb_video_share: str = ""
    video_sample_frames: int = 8
    # like library_client_path, for the video library (default: \\NAS_HOST\SMB_VIDEO_SHARE)
    video_client_path: str = ""
    data_path: Path = Path("/data")
    models_path: Path = Path("/models")
    export_path: Path | None = None

    # --- database ---
    # Either a full SQLAlchemy URL, or leave it empty and set the POSTGRES_* parts (the
    # password is URL-quoted for you, so it may contain @ : / and friends).
    database_url: str = ""
    postgres_host: str = "db"
    postgres_port: int = 5432
    postgres_user: str = "board"
    postgres_password: str = "board"
    postgres_db: str = "board"
    db_pool_size: int = 10
    db_max_overflow: int = 10
    db_echo: bool = False

    # --- auth ---
    auth_mode: AuthMode = "none"
    proxy_user_header: str = "x-forwarded-user"
    # Comma-separated IPs/CIDRs allowed to set PROXY_USER_HEADER. Empty = trust any client,
    # which is only safe when the app port is not reachable except through the proxy.
    trusted_proxies: str = ""
    session_secret: str = ""
    # pbkdf2_sha256$<iterations>$<salt>$<hash>, as printed by `board passwd`
    password_hash: str = ""
    cookie_secure: bool = False  # set true when served over HTTPS
    # comma-separated origins for the SPA when it is not served by this app
    cors_origins: str = ""

    # --- models ---
    tagger_model: TaggerModel = "wd-eva02-large-tagger-v3"
    detector_model: str = "person_detect_v1.3_s"
    embed_model: str = "ccip-caformer-24-randaug-pruned"
    use_gpu: bool = False
    gpu_backend: GpuBackend = "cuda"  # cuda (NVIDIA) | openvino (Intel iGPU/Arc)
    gpu_profile: GpuProfile = "balanced"  # balanced | max (saturates VRAM & batches)
    gpu_device_id: int = 0
    gpu_mem_limit_mb: int = 0  # 0 = unlimited; >0 caps CUDA BFC arena
    openvino_device: str = "GPU"  # GPU | CPU | AUTO | NPU
    # comma separated override, e.g. "CUDAExecutionProvider,CPUExecutionProvider"
    providers: str = ""
    # Threads per ONNX inference; 0 lets ONNX Runtime use every core. On a NAS that also
    # serves files, half the cores keeps SMB/NFS responsive while indexing.
    onnx_threads: int = 0
    # Rust routines for duplicate grouping and clustering (app/native.py), when the image
    # was built with them. false = the pure-Python versions: same results, slower.
    native_accel: bool = True
    # Set false for a fully offline box: drop the model files into /models/<key>/ yourself.
    allow_model_download: bool = True
    hf_token: str = ""
    detector_backend: str = "auto"  # auto | onnx | imgutils | whole_image
    embed_backend: str = "auto"  # auto | onnx | imgutils | fallback
    # JSON map of key -> local path, e.g. MODEL_OVERRIDES='{"person_detect_v1.3_s":"/models/my"}'
    model_overrides: dict[str, str] = {}

    # --- tag thresholds (applied at read time; raw scores are stored) ---
    general_threshold: float = 0.35
    character_threshold: float = 0.85
    # how many top raw scores we persist per image per category (keeps DB small, allows retuning)
    score_store_limit: int = 300

    # --- detection / embedding ---
    detector_score_threshold: float = 0.40
    detector_max_crops: int = 12
    detector_batch_size: int = 4
    min_crop_pixels: int = 48  # crops smaller than this are dropped as noise
    embed_batch_size: int = 32
    # images per WD14 forward pass; EVA02-large at 448 px needs ~0.5 GB of GPU memory each
    tagger_batch_size: int = 8

    # --- clustering / assignment ---
    # CCIP's own metric is a *difference* (lower = same character); its published
    # same-threshold for ccip-caformer-24-randaug-pruned is 0.1785. Cosine similarity is
    # only used for candidate retrieval and for the degraded fallback embedder.
    cluster_min_size: int = 3
    cluster_min_samples: int = 2  # OPTICS neighbourhood size (CCIP's own default is 5)
    inbox_min_size: int = 3
    cluster_method: str = "optics"  # optics | dbscan | cosine
    cluster_batch: int = 1500  # detections per clustering pass (NxN matrix size)
    cluster_cosine_eps: float = 0.30  # eps when clustering on cosine distance
    cluster_name_majority: float = 0.60  # weak-label agreement needed to suggest/merge a name
    cluster_interval_minutes: int = 360  # periodic re-clustering of the unassigned pool
    assign_confirm_diff: float = 0.14  # CCIP difference <= this -> auto-assign
    assign_suggest_diff: float = 0.22  # CCIP difference <= this -> suggestion
    assign_confirm_sim: float = 0.62  # cosine equivalents (fallback embedder)
    assign_suggest_sim: float = 0.45
    knn_k: int = 10
    master_weight: float = 5.0  # weight multiplier for user-selected master reference crops
    weak_label_min_sim: float = 0.85  # WD character score that counts as a weak label
    auto_accept_confidence: float = 0.90  # bulk-accept floor when a job asks for auto-accept

    # --- scanner (network shares) ---
    scan_interval_minutes: int = 30
    scan_exclude: str = DEFAULT_SCAN_EXCLUDE
    scan_follow_symlinks: bool = False
    # A scan that would flag more than this fraction of known files as missing is assumed to
    # be looking at an unmounted/empty share and refuses to flag anything.
    scan_missing_guard: float = 0.5
    # Optional file that must exist in the library root (e.g. ".artwork-board") before a
    # scan is trusted. Protects against an NFS/SMB mount that silently failed.
    library_sentinel: str = ""
    # Socket and status file of the mount keeper (app/mountd.py), private to each container.
    mountd_run_dir: Path = Path("/run/board")
    # HTTPS listener for the phone app (`board serve`; 0 = off) and the port the phone uses
    # to reach it (the host side of the compose port mapping, when that differs).
    https_listen_port: int = 8443
    https_public_port: int = 0
    scan_io_pause_ms: int = 0  # sleep between scan batches to go easy on the NAS
    scan_threads: int = 4  # parallel file reads while hashing (hides NFS/SMB latency)

    # --- pipeline ---
    worker_concurrency: int = 2
    worker_throttle_ms: int = 0
    batch_images: int = 16
    max_image_pixels: int = 64_000_000  # decompression-bomb guard
    max_image_bytes: int = 120_000_000

    # --- dedup / export ---
    dedup_max_distance: int = 4  # pHash Hamming distance that still counts as "same art"
    # Duplicate cleanup may move files into <library>/<trash_dir>. Needs a read-write
    # library mount (LIBRARY_MODE=rw); off by default because the library is read-only.
    allow_delete: bool = False
    trash_dir: str = ".artwork-board-trash"
    # Host path that /library corresponds to, so exported symlinks resolve outside Docker.
    export_symlink_root: str = ""
    export_allow_copy: bool = False  # never silently duplicate a library onto the NAS

    # --- thumbnails ---
    thumb_size: int = 256
    preview_size: int = 1280

    # --- cache garbage collection ---
    gc_interval_minutes: int = 1440
    preview_cache_max_mb: int = 1024
    gc_prune_missing_days: int = 7

    # --- ratings / ui defaults ---
    # Safe mode hides anything above this WD14 rating level.
    safe_rating_ceiling: str = "sensitive"  # general | sensitive | questionable | explicit
    safe_mode_default: bool = False
    safe_mode_style: str = "hide"  # hide | blur

    # --- api ---
    page_size_default: int = 60
    page_size_max: int = 200

    # --- reverse image search (SauceNAO) ---
    # Opt-in: every search uploads the picture's small grid thumbnail to saucenao.com.
    saucenao_api_key: str = ""
    saucenao_enabled: bool = False
    # Pictures WD14 rated above this are never uploaded.
    saucenao_max_rating: str = "sensitive"  # general | sensitive | questionable | explicit
    # Matches below this similarity (percent) are shown as weak.
    saucenao_min_similarity: float = 80.0

    @field_validator("library_path", "data_path", "models_path", "video_path")
    @classmethod
    def _expand(cls, v: Path) -> Path:
        return Path(str(v)).expanduser()

    @field_validator("export_path", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        return None if v is None or str(v).strip() == "" else v

    @model_validator(mode="after")
    def _assemble_database_url(self) -> Settings:
        if not self.database_url:
            self.database_url = (
                f"postgresql+psycopg://{quote(self.postgres_user, safe='')}:"
                f"{quote(self.postgres_password, safe='')}@{self.postgres_host}:"
                f"{self.postgres_port}/{quote(self.postgres_db, safe='')}"
            )
        return self

    @property
    def thumb_dir(self) -> Path:
        return self.data_path / "thumbs"

    @property
    def cache_dir(self) -> Path:
        return self.data_path / "cache"

    @property
    def crop_dir(self) -> Path:
        return self.data_path / "crops"

    @field_validator("base_path", mode="before")
    @classmethod
    def _normalise_base_path(cls, v):
        text = str(v or "").strip().strip("/")
        return f"/{text}" if text else ""

    @property
    def scan_folder_list(self) -> list[str]:
        """Normalised library-relative folders from ``scan_folders`` ([] = everything)."""
        out: list[str] = []
        for raw in self.scan_folders.splitlines():
            parts = [p for p in raw.strip().replace("\\", "/").split("/") if p not in ("", ".")]
            if parts and ".." not in parts:
                folder = "/".join(parts)
                if folder not in out:
                    out.append(folder)
        return out

    @property
    def library_url(self) -> str:
        """Human-readable address of the library source."""
        if self.library_source == "smb" and self.nas_host:
            return f"smb://{self.nas_host}/{self.smb_share.strip('/')}"
        if self.library_source == "nfs" and self.nas_host:
            return f"nfs://{self.nas_host}{self.nfs_export}"
        return self.library_host_path or str(self.library_path)

    @property
    def client_root(self) -> str:
        """``library_client_path``, or the UNC path of the SMB share."""
        if self.library_client_path.strip():
            return self.library_client_path.strip()
        if self.library_source == "smb" and self.nas_host and self.smb_share:
            share = self.smb_share.strip("/").replace("/", "\\")
            return f"\\\\{self.nas_host}\\{share}"
        return ""

    @property
    def video_client_root(self) -> str:
        """``video_client_path``, or the UNC path of the SMB video share."""
        if self.video_client_path.strip():
            return self.video_client_path.strip()
        if self.nas_host and self.smb_video_share:
            share = self.smb_video_share.strip("/").replace("/", "\\")
            return f"\\\\{self.nas_host}\\{share}"
        return ""

    @property
    def scan_exclude_patterns(self) -> list[str]:
        patterns = [p.strip() for p in self.scan_exclude.split(",") if p.strip()]
        return patterns + [self.trash_dir]

    @property
    def session_secret_is_set(self) -> bool:
        return self.session_secret.strip() not in PLACEHOLDER_SECRETS

    @property
    def gpu_max_active(self) -> bool:
        return bool(self.use_gpu and self.gpu_profile == "max")

    @property
    def effective_batch_images(self) -> int:
        return max(self.batch_images, 32) if self.gpu_max_active else self.batch_images

    @property
    def effective_tagger_batch_size(self) -> int:
        return max(self.tagger_batch_size, 16) if self.gpu_max_active else self.tagger_batch_size

    @property
    def effective_embed_batch_size(self) -> int:
        return max(self.embed_batch_size, 64) if self.gpu_max_active else self.embed_batch_size

    @property
    def effective_detector_batch_size(self) -> int:
        return max(self.detector_batch_size, 8) if self.gpu_max_active else self.detector_batch_size

    @property
    def onnx_providers(self) -> list[str]:
        if self.providers:
            return [p.strip() for p in self.providers.split(",") if p.strip()]
        if self.use_gpu and self.gpu_backend == "openvino":
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        if self.use_gpu:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
