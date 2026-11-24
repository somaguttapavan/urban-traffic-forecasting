"""Central configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str
    model_dir: Path
    processed_data_dir: Path
    raw_data_dir: Path
    free_flow_min_mph: float
    moderate_min_mph: float
    heavy_min_mph: float

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            db_host=os.getenv("DB_HOST", "localhost"),
            db_port=int(os.getenv("DB_PORT", "5432")),
            db_name=os.getenv("DB_NAME", "urban_traffic_db"),
            db_user=os.getenv("DB_USER", "postgres"),
            db_password=os.getenv("DB_PASSWORD", ""),
            model_dir=PROJECT_ROOT / os.getenv("MODEL_DIR", "models/trained"),
            processed_data_dir=PROJECT_ROOT / os.getenv("PROCESSED_DATA_DIR", "data/processed"),
            raw_data_dir=PROJECT_ROOT / os.getenv("RAW_DATA_DIR", "data/raw"),
            free_flow_min_mph=float(os.getenv("FREE_FLOW_MIN_MPH", "50")),
            moderate_min_mph=float(os.getenv("MODERATE_MIN_MPH", "35")),
            heavy_min_mph=float(os.getenv("HEAVY_MIN_MPH", "20")),
        )

    @property
    def database_url(self) -> str:
        credentials = quote_plus(self.db_user)
        if self.db_password:
            credentials += ":" + quote_plus(self.db_password)
        return (
            f"postgresql+psycopg://{credentials}@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def admin_database_url(self) -> str:
        """URL for the maintenance database, used to CREATE the app database."""
        credentials = quote_plus(self.db_user)
        if self.db_password:
            credentials += ":" + quote_plus(self.db_password)
        return f"postgresql+psycopg://{credentials}@{self.db_host}:{self.db_port}/postgres"

    @property
    def congestion_thresholds(self) -> dict[str, float]:
        return {
            "free_flow_min_mph": self.free_flow_min_mph,
            "moderate_min_mph": self.moderate_min_mph,
            "heavy_min_mph": self.heavy_min_mph,
        }


SETTINGS = Settings.from_env()
