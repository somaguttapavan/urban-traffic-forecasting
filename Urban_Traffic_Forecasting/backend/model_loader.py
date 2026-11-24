"""Lazy, cached access to the production LSTM checkpoint, scaler and config.

The model is loaded only once per process. All other backend services and the
Streamlit pages obtain the same instances through :func:`get_model_bundle`.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.config import SETTINGS
from models.lstm_model import build_model_from_config


@dataclass(frozen=True)
class ProcessedArtifacts:
    """Memory-mapped arrays shared by the prediction and traffic services."""

    features: np.ndarray
    speeds_mph: np.ndarray
    outage_mask: np.ndarray
    timestamps: np.ndarray
    sensor_ids: np.ndarray


@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module
    scaler: Any
    config: dict[str, Any]
    checkpoint_path: Path
    parameter_count: int

    @property
    def history_steps(self) -> int:
        return int(self.config["history_steps"])

    @property
    def horizon_minutes(self) -> list[int]:
        return [int(value) for value in self.config["horizons_minutes"]]

    @property
    def feature_names(self) -> list[str]:
        return list(self.config["feature_names"])


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required production artifact missing: {path}")
    return path


@lru_cache(maxsize=1)
def get_model_bundle() -> ModelBundle:
    """Load the promoted production checkpoint exactly once per process."""
    model_dir = SETTINGS.model_dir
    checkpoint = _require(model_dir / "lstm_traffic_forecaster.pth")
    scaler_file = _require(model_dir / "scaler.pkl")
    config_file = _require(model_dir / "model_config.json")

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    with scaler_file.open("rb") as handle:
        scaler = pickle.load(handle)

    model = build_model_from_config(config)
    model.load_state_dict(payload["model_state_dict"])
    model.to("cpu")
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return ModelBundle(
        model=model,
        scaler=scaler,
        config=config,
        checkpoint_path=checkpoint,
        parameter_count=parameter_count,
    )


@lru_cache(maxsize=1)
def get_processed_artifacts() -> ProcessedArtifacts:
    """Open the processed .npy artifacts as read-only memory maps."""
    processed = SETTINGS.processed_data_dir
    return ProcessedArtifacts(
        features=np.load(processed / "features.npy", mmap_mode="r", allow_pickle=False),
        speeds_mph=np.load(processed / "speed_matrix_mph.npy", mmap_mode="r", allow_pickle=False),
        outage_mask=np.load(processed / "outage_mask.npy", mmap_mode="r", allow_pickle=False),
        timestamps=np.load(processed / "timestamps.npy", allow_pickle=False),
        sensor_ids=np.load(processed / "sensor_ids.npy", allow_pickle=False),
    )


def clear_caches() -> None:
    """Useful for tests or after retraining within the same process."""
    get_model_bundle.cache_clear()
    get_processed_artifacts.cache_clear()


def model_summary() -> dict[str, Any]:
    bundle = get_model_bundle()
    return {
        "model_name": bundle.config["model_name"],
        "parameter_count": bundle.parameter_count,
        "history_minutes": bundle.history_steps * 5,
        "horizons_minutes": bundle.horizon_minutes,
        "n_sensors": int(bundle.config["n_sensors"]),
        "feature_names": bundle.feature_names,
        "checkpoint": str(bundle.checkpoint_path.name),
        "normalization": bundle.config.get("normalization"),
        "trained_at_utc": bundle.config.get("trained_at_utc"),
    }
