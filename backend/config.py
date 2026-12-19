"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for Fitphile."""

    app_name: str = "Fitphile"
    environment: str = "development"
    debug: bool = False
    secret_key: str = "fitphile-dev-secret-change-in-production"
    session_cookie_name: str = "fitphile_session"
    session_expire_hours: int = 168  # 7 days
    database_url: str = f"sqlite:///{BASE_DIR / 'workout.db'}"
    allowed_origins: list[str] = ["*"]

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
