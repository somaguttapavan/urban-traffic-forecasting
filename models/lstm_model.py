"""Shared-weight multi-sensor LSTM forecaster implemented in PyTorch.

Tensor contract
---------------
forward(x) with x: [batch, history=12, sensors, features]
returns          : [batch, sensors, 2] where channel 0 = +30 min and
                   channel 1 = +60 min speed in the same units as training
                   targets (standardised speed; invert with the saved scaler).

The sensor axis is folded into the batch dimension so a single temporal model
is shared by all sensors. A small learned per-sensor output bias retains
sensor-specific calibration without a 207x-larger parameter count.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class LSTMTrafficForecaster(nn.Module):
    def __init__(
        self,
        n_sensors: int = 207,
        n_features: int = 7,
        history_steps: int = 12,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizon_channels: int = 2,
    ) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.n_features = int(n_features)
        self.history_steps = int(history_steps)
        self.horizon_channels = int(horizon_channels)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self._lstm_dropout = self.dropout_rate if self.num_layers > 1 else 0.0

        self.input_projection = nn.Sequential(
            nn.Linear(self.n_features, self.embedding_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self._lstm_dropout,
        )
        self.dropout = nn.Dropout(self.dropout_rate)
        self.output_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.horizon_channels),
        )
        self.sensor_bias = nn.Embedding(self.n_sensors, self.horizon_channels)
        nn.init.zeros_(self.sensor_bias.weight)

    @property
    def config(self) -> dict[str, Any]:
        return {
            "model_name": "LSTMTrafficForecaster",
            "n_sensors": self.n_sensors,
            "n_features": self.n_features,
            "history_steps": self.history_steps,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
            "horizon_channels": self.horizon_channels,
        }

    def forward(
        self, x: torch.Tensor, sensor_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [batch, history, sensors, features], got {tuple(x.shape)}")
        batch, history, sensors, features = x.shape
        if history != self.history_steps or features != self.n_features:
            raise ValueError(
                f"Input shape {tuple(x.shape)} incompatible with model config {self.config}"
            )

        if sensor_indices is None:
            bias_index = torch.arange(sensors, device=x.device).unsqueeze(0).expand(batch, -1)
        else:
            indices = sensor_indices.to(x.device)
            if indices.ndim != 1 or int(indices.max()) >= self.n_sensors:
                raise ValueError("sensor_indices must be 1-D and within the sensor count")
            x = x.index_select(2, indices)
            sensors = int(indices.numel())
            bias_index = indices.unsqueeze(0).expand(batch, -1)
        if sensors > self.n_sensors:
            raise ValueError(f"More sensors supplied ({sensors}) than configured ({self.n_sensors})")

        # Fold sensor dimension into the batch: one shared temporal model.
        folded = x.permute(0, 2, 1, 3).reshape(batch * sensors, history, features)
        embedded = self.input_projection(folded)
        sequence_output, _ = self.lstm(embedded)
        last_state = self.dropout(sequence_output[:, -1, :])
        prediction = self.output_head(last_state).reshape(batch, sensors, self.horizon_channels)
        return prediction + self.sensor_bias(bias_index)


def build_model_from_config(config: dict[str, Any]) -> LSTMTrafficForecaster:
    keys = (
        "n_sensors", "n_features", "history_steps", "embedding_dim", "hidden_dim",
        "num_layers", "dropout", "horizon_channels",
    )
    return LSTMTrafficForecaster(**{key: config[key] for key in keys})
