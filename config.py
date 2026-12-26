"""Centralized, environment-driven configuration for EcoPulse Duplicate Detector."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


def _parse_extensions(raw: str) -> Tuple[str, ...]:
    return tuple(ext.strip().lower() for ext in raw.split(",") if ext.strip())


@dataclass(frozen=True)
class Settings:
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    max_image_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_IMAGE_SIZE_MB", "10"))
    )
    allowed_image_extensions: Tuple[str, ...] = field(
        default_factory=lambda: _parse_extensions(
            os.getenv("ALLOWED_IMAGE_EXTENSIONS", ".jpg,.jpeg,.png,.webp")
        )
    )

    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "sqlite:///./ecopulse_duplicate.db"
        )
    )
    image_storage_dir: Path = field(
        default_factory=lambda: Path(os.getenv("IMAGE_STORAGE_DIR", "./uploads"))
    )
    model_weights_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_WEIGHTS_DIR", "./models"))
    )

    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "efficientnet_b0")
    )
    embedding_model_version: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_VERSION", "imagenet1k_v2")
    )

    gps_search_radius_meters: float = field(
        default_factory=lambda: float(os.getenv("GPS_SEARCH_RADIUS_METERS", "100.0"))
    )
    time_window_hours: float = field(
        default_factory=lambda: float(os.getenv("TIME_WINDOW_HOURS", "48.0"))
    )
    phash_max_hamming_distance: int = field(
        default_factory=lambda: int(os.getenv("PHASH_MAX_HAMMING_DISTANCE", "8"))
    )

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024


settings = Settings()
