"""Application configuration (environment-based).

Settings are read from environment variables / a ``.env`` file. Variable names
match ``.env.example`` (e.g. ``APP_HOST``, ``STORAGE_ROOT``, ``DEFAULT_ROI_SIZE``).
Defaults are safe for CT inference on 2x RTX 3090 (24 GB) GPUs.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from typing_extensions import Annotated


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- HTTP server -----------------------------------------------------
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    cors_origins: Annotated[List[str], NoDecode] = ["*"]
    public_base_url: str = "http://localhost:8000"

    # ---- Storage ---------------------------------------------------------
    storage_root: Path = Path("/data/vista3d-api")
    max_upload_mb: int = 4096

    # ---- Database --------------------------------------------------------
    # Empty -> derived sqlite file under storage_root.
    database_url: str = ""

    # ---- Queue -----------------------------------------------------------
    # "sqlite" (default, robust, no extra services) | "redis"
    queue_backend: str = "sqlite"
    redis_url: str = "redis://localhost:6379/0"

    # ---- Model / bundle --------------------------------------------------
    # Root of the official MONAI VISTA-3D bundle (configs/, models/, scripts/).
    model_root: Path = Path("/models/vista3d")
    model_path: str = ""  # default <model_root>/models/model.pt
    default_resample_spacing: Annotated[List[float], NoDecode] = [1.5, 1.5, 1.5]

    # ---- Inference parameters (tuned for 3090, all configurable) ---------
    amp_enabled: bool = True
    tf32_enabled: bool = True
    # Official VISTA-3D training patch is 128^3; lower (e.g. 96) saves VRAM.
    default_roi_size: Annotated[List[int], NoDecode] = [128, 128, 128]
    default_sw_batch_size: int = 1
    default_overlap: float = 0.5
    use_point_window: bool = True
    use_trt: bool = False
    auto_retry_on_oom: bool = True
    device: str = "cuda"  # "cuda" | "cpu" (cpu only for debugging)

    # ---- Runtime mode ----------------------------------------------------
    # "direct_python"        : warm in-process model (default, lowest latency)
    # "monai_bundle"         : subprocess via `python -m monai.bundle run`
    #                          (matches official NVIDIA NV-Segment-CT invocation)
    # "monai_bundle_mgpu_batch": torchrun multi-GPU batch mode for accumulated jobs
    vista_runtime: str = "direct_python"
    # Override bundle root for the subprocess modes (e.g. NV-Segment-CT checkout).
    # Falls back to model_root when empty.
    vista_bundle_root: str = ""

    # Multi-GPU batch mode (only used when vista_runtime=monai_bundle_mgpu_batch)
    vista_enable_mgpu_batch: bool = True
    vista_mgpu_nproc: int = 2            # --nproc_per_node for torchrun
    vista_batch_max_size: int = 4        # accumulate up to N jobs before submitting
    vista_batch_wait_seconds: float = 10.0  # max wait before flushing batch early

    # ---- Advanced/experimental scheduler --------------------------------
    # Split a multi-label job into per-GPU sub-jobs and merge (EXPERIMENTAL).
    enable_label_split: bool = False
    label_split_min_labels: int = 6  # only split when >= this many labels requested

    # ---- Worker / recovery ----------------------------------------------
    poll_interval_seconds: float = 2.0
    heartbeat_interval_seconds: float = 10.0
    stale_running_seconds: float = 180.0
    max_retries: int = 1

    # ---- Webhook callbacks ----------------------------------------------
    enable_callbacks: bool = True
    callback_timeout_seconds: float = 30.0
    callback_max_retries: int = 3
    # When True, callbacks may target private/loopback hosts (needed for local
    # receivers on the same machine). Set False to harden against SSRF.
    callback_allow_private_hosts: bool = True

    # ---- Preview ---------------------------------------------------------
    generate_previews: bool = True
    preview_max_slices: int = 3
    preview_overlay: bool = True

    # ---- Misc ------------------------------------------------------------
    log_level: str = "INFO"

    @field_validator(
        "cors_origins", "default_resample_spacing", "default_roi_size", mode="before"
    )
    @classmethod
    def _parse_listish(cls, v):
        if v is None or isinstance(v, (list, tuple)):
            return v
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return []
            if s.startswith("["):
                return json.loads(s)
            return [item.strip() for item in s.split(",") if item.strip()]
        return v

    # ---- Derived ---------------------------------------------------------
    @property
    def uploads_dir(self) -> Path:
        return self.storage_root / "uploads"

    @property
    def working_dir(self) -> Path:
        return self.storage_root / "working"

    @property
    def outputs_dir(self) -> Path:
        return self.storage_root / "outputs"

    @property
    def previews_dir(self) -> Path:
        return self.storage_root / "previews"

    @property
    def logs_dir(self) -> Path:
        return self.storage_root / "logs"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.storage_root / 'vista3d.db'}"

    @property
    def bundle_root(self) -> Path:
        return self.model_root

    @property
    def resolved_bundle_root(self) -> Path:
        """Bundle root used for subprocess runtime modes.

        Uses ``vista_bundle_root`` when set, otherwise falls back to the normal
        ``model_root`` (already verified to contain configs/ + models/).
        """
        if self.vista_bundle_root:
            return Path(self.vista_bundle_root)
        return self.model_root

    @property
    def resolved_model_path(self) -> Path:
        if self.model_path:
            return Path(self.model_path)
        return self.model_root / "models" / "model.pt"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def url_for(self, path: str, secret: str | None = None) -> str:
        base = self.public_base_url.rstrip("/")
        prefix = f"/x/{secret}" if secret else ""
        return f"{base}{prefix}{path}"

    def ensure_directories(self) -> None:
        for d in (
            self.uploads_dir,
            self.working_dir,
            self.outputs_dir,
            self.previews_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
