"""Small MLP for the real India next-day area-speed forecast.

This is a deliberately separate model from the METR-LA LSTM. The India CSV is
DAILY (no time-of-day), so this network predicts the mean speed on an area's
next recorded day from that area's own recent history. It is never presented as
a +30/+60-minute forecast.

Both ``training/train_india_forecaster.py`` and
``backend/india_forecast_service.py`` import the feature names, construction
helper and feature preparation from here so training and inference cannot drift.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURE_NAMES = ("lag1", "lag3", "lag7", "roll7", "roll14", "std7", "dow")
TARGET_NAME = "next_day_mean_speed"
MODEL_NAME = "IndiaNextDayMLP"
MIN_HISTORY = 14
DOW_DIVISOR = 3.0
DOW_OFFSET = 1.0


class IndiaNextDayMLP(nn.Module):
    """7 daily-history features -> one standardised next-day mean speed."""

    def __init__(self, n_features: int = len(FEATURE_NAMES), hidden_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(f"Expected [batch, {self.n_features}], got {tuple(x.shape)}")
        return self.net(x)

    @property
    def config(self) -> dict[str, Any]:
        return {
            "model_name": MODEL_NAME,
            "n_features": self.n_features,
            "hidden_dim": self.hidden_dim,
            "feature_names": list(FEATURE_NAMES),
            "target_name": TARGET_NAME,
        }


def build_model_from_config(config: dict[str, Any]) -> IndiaNextDayMLP:
    """Rebuild the exact architecture recorded in the training config."""
    return IndiaNextDayMLP(
        n_features=int(config["n_features"]),
        hidden_dim=int(config["hidden_dim"]),
    )


def prepare_features(frame: pd.DataFrame, config: dict[str, Any]) -> np.ndarray:
    """Apply the training-time dow transform and feature standardisation.

    ``frame`` must contain every column in ``FEATURE_NAMES``. All statistics
    come from the saved config (fitted on the training period only), so no test
    or future information can leak into inference.
    """
    missing = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing India model features: {missing}")
    divisor = float(config.get("dow_divisor", DOW_DIVISOR))
    offset = float(config.get("dow_offset", DOW_OFFSET))
    matrix = frame.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float64).copy()
    matrix[:, FEATURE_NAMES.index("dow")] = matrix[:, FEATURE_NAMES.index("dow")] / divisor - offset
    means = np.asarray(config["feature_means"], dtype=np.float64)
    stds = np.asarray(config["feature_stds"], dtype=np.float64)
    stds = np.where(stds == 0, 1.0, stds)
    return (matrix - means) / stds


def parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))
