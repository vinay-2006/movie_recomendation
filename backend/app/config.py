"""
Application Configuration.
"""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
    DATA_DIR: Path = PROJECT_ROOT / "data"

    DATABASE_URL: str = f"sqlite:///{PROJECT_ROOT}/app.db"

    ADMIN_API_KEY: str = "admin_dev_secret_key_change_in_production"
    ALLOWED_ORIGINS: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"

    DEFAULT_RECOMMENDATION_COUNT: int = 10
    MAX_RECOMMENDATION_COUNT: int = 50
    HYBRID_ALPHA: float = 0.65

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]


settings = Settings()
