"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for DisasterEye backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DisasterEye API"
    app_version: str = "0.8.0"
    environment: str = "development"

    # Storage & Artifacts
    storage_dir: Path = Path("backend/storage")
    reports_dir: Path = Path("reports")
    checkpoint_dir: Path = Path("model_checkpoints")

    # Optional geotransform lookup from xBD
    extracted_data_dir: Path = Path(r"D:\DisasterEye_Data\extracted")

    # Upload validation limits
    max_upload_bytes: int = 25 * 1024 * 1024  # 25 MB per image
    allowed_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

    # CORS origins (comma-separated in env or list)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # Database (wired in Phase 9)
    database_url: str | None = None

    @property
    def analyses_dir(self) -> Path:
        return self.storage_dir / "analyses"

    @property
    def geotransforms_json(self) -> Path:
        return self.extracted_data_dir / "geotransforms" / "xview_geotransforms.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
