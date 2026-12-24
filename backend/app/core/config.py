"""Application configuration and artifact paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    app_title: str = "Clinical Disease Prediction API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    )


settings = Settings()
