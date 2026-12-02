"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized settings for XRay Intelligence."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "XRay Intelligence"
    app_env: str = "development"
    debug: bool = False

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_xray_upload_mb: int = 50
    max_report_upload_mb: int = 25

    model_cache_dir: Path = Field(default=PROJECT_ROOT / "ml" / "checkpoints")
    training_data_dir: Path = Field(default=PROJECT_ROOT / "ml" / "datasets" / "raw")

    xray_model_weights: str = "densenet121-res224-all"
    xray_device: str = "auto"

    ocr_engine: str = "rapidocr"
    ocr_min_mean_confidence: float = 0.55
    ocr_min_char_count: int = 40

    database_url: str = (
        "postgresql+psycopg://postgres:postgres@localhost:5432/xray_intelligence"
    )

    @property
    def cors_origin_list(self) -> List[str]:
        """Return parsed list of allowed CORS origins."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_xray_upload_bytes(self) -> int:
        return self.max_xray_upload_mb * 1024 * 1024

    @property
    def max_report_upload_bytes(self) -> int:
        return self.max_report_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
