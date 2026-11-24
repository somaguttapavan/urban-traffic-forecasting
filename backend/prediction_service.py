"""Inference service: turn a real 60-minute history into +30/+60 mph forecasts.

This is the only module that runs the trained LSTM. It reuses the exact feature
cube and scaler produced in Phase 2, so a forecast is reproducible from the
saved checkpoint alone. Predictions can optionally be persisted to PostgreSQL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import torch

from backend import congestion_service
from backend.model_loader import get_model_bundle, get_processed_artifacts
from backend.traffic_service import index_to_timestamp, timestamp_to_index
from database.connection import session_scope
from database.services import insert_prediction, sensor_id_map


@dataclass
class ForecastResult:
    reference_index: int
    reference_timestamp: str
    horizon_timestamps: dict[int, str]
    sensor_ids: list[int]
    predictions_mph: dict[int, np.ndarray]
    congestion: dict[int, list[str]]
    actual_mph: dict[int, np.ndarray | None] = field(default_factory=dict)
    model_name: str = ""
    persisted_prediction_ids: dict[int, list[int]] = field(default_factory=dict)

    def for_sensor(self, physical_sensor_id: int) -> dict[str, Any]:
        """Convenient per-sensor view for a dashboard detail panel."""
        if physical_sensor_id not in self.sensor_ids:
            raise ValueError(f"Unknown sensor {physical_sensor_id}")
        position = self.sensor_ids.index(physical_sensor_id)
        output: dict[str, Any] = {
            "sensor_id": physical_sensor_id,
            "reference_timestamp": self.reference_timestamp,
        }
        for horizon in sorted(self.predictions_mph):
            speed = float(self.predictions_mph[horizon][position])
            output[f"predicted_speed_{horizon}min"] = round(speed, 2)
            output[f"congestion_{horizon}min"] = self.congestion[horizon][position]
            output[f"prediction_timestamp_{horizon}min"] = self.horizon_timestamps[horizon]
            actual = self.actual_mph.get(horizon)
            if actual is not None:
                output[f"actual_speed_{horizon}min"] = round(float(actual[position]), 2)
        return output

    def as_table(self) -> pd.DataFrame:
        """Flat, real-valued DataFrame suitable for st.dataframe / CSV export."""
        rows: list[dict[str, Any]] = []
        for position, sensor_id in enumerate(self.sensor_ids):
            row: dict[str, Any] = {
                "sensor_id": sensor_id,
                "reference_timestamp": self.reference_timestamp,
            }
            for horizon in sorted(self.predictions_mph):
                row[f"predicted_speed_{horizon}min_mph"] = round(
                    float(self.predictions_mph[horizon][position]), 3
                )
                row[f"congestion_{horizon}min"] = self.congestion[horizon][position]
                actual = self.actual_mph.get(horizon)
                row[f"actual_speed_{horizon}min_mph"] = (
                    round(float(actual[position]), 3) if actual is not None else None
                )
            rows.append(row)
        return pd.DataFrame(rows)


def default_reference_index() -> int:
    """Latest reference with a complete history and both real target horizons."""
    artifacts = get_processed_artifacts()
    return len(artifacts.timestamps) - 1 - 12  # last index with observed +60 min target


@torch.no_grad()
def forecast(
    reference_index: int | None = None,
    reference_timestamp: str | datetime | np.datetime64 | None = None,
    sensor_physical_ids: list[int] | None = None,
    persist: bool = False,
) -> ForecastResult:
    """Run the production model on a real 12-step (60-minute) input window.

    Provide exactly one of ``reference_index`` or ``reference_timestamp``.
    When neither is given, the latest reference with known +30/+60 targets is
    used. ``sensor_physical_ids`` only filters the returned view; inference
    always runs on all 207 sensors as required by the trained model.
    """
    if reference_index is not None and reference_timestamp is not None:
        raise ValueError("Provide either reference_index or reference_timestamp, not both")
    if reference_timestamp is not None:
        reference_index = timestamp_to_index(reference_timestamp)
    if reference_index is None:
        reference_index = default_reference_index()

    bundle = get_model_bundle()
    artifacts = get_processed_artifacts()
    history = bundle.history_steps
    n_steps = len(artifacts.timestamps)
    if reference_index < history - 1 or reference_index >= n_steps:
        raise ValueError(
            f"reference_index must be in [{history - 1}, {n_steps - 1}], got {reference_index}"
        )

    window = np.array(
        artifacts.features[reference_index - history + 1 : reference_index + 1],
        dtype=np.float32,
        order="C",
        copy=True,
    )
    tensor = torch.from_numpy(window).unsqueeze(0)
    scaled = bundle.model(tensor).squeeze(0).cpu().numpy().astype(np.float64)
    predictions = {
        horizon: bundle.scaler.inverse_transform(scaled[:, [position]].reshape(-1, 1)).ravel()
        for position, horizon in enumerate(bundle.horizon_minutes)
    }

    actual: dict[int, np.ndarray | None] = {}
    for position, horizon in enumerate(bundle.horizon_minutes):
        # The timeline is sampled every 5 minutes: +30 min = 6 steps, +60 min = 12.
        target_index = reference_index + int(horizon) // 5
        if target_index < n_steps:
            actual[horizon] = np.asarray(
                artifacts.speeds_mph[target_index], dtype=np.float64
            )
        else:
            actual[horizon] = None

    horizon_timestamps = {
        horizon: index_to_timestamp(reference_index + int(horizon) // 5)
        for horizon in bundle.horizon_minutes
        if reference_index + int(horizon) // 5 < n_steps
    }

    result = ForecastResult(
        reference_index=int(reference_index),
        reference_timestamp=index_to_timestamp(reference_index),
        horizon_timestamps=horizon_timestamps,
        sensor_ids=[int(value) for value in artifacts.sensor_ids],
        predictions_mph=predictions,
        congestion={
            horizon: congestion_service.classify_speeds(values)
            for horizon, values in predictions.items()
        },
        actual_mph=actual,
        model_name=bundle.config["model_name"],
    )

    if sensor_physical_ids is not None:
        result = _filter_result(result, [int(value) for value in sensor_physical_ids])

    if persist:
        result.persisted_prediction_ids = persist_forecast(result)

    return result


def _filter_result(result: ForecastResult, sensor_ids: list[int]) -> ForecastResult:
    keep = [result.sensor_ids.index(value) for value in sensor_ids]
    return ForecastResult(
        reference_index=result.reference_index,
        reference_timestamp=result.reference_timestamp,
        horizon_timestamps=result.horizon_timestamps,
        sensor_ids=[result.sensor_ids[i] for i in keep],
        predictions_mph={h: values[keep] for h, values in result.predictions_mph.items()},
        congestion={h: [result.congestion[h][i] for i in keep] for h in result.congestion},
        actual_mph={
            h: (values[keep] if values is not None else None)
            for h, values in result.actual_mph.items()
        },
        model_name=result.model_name,
    )


def persist_forecast(result: ForecastResult) -> dict[int, list[int]]:
    """Save one result's predictions to PostgreSQL in a single transaction."""
    with session_scope() as session:
        mapping = sensor_id_map(session)
        reference = datetime.fromisoformat(result.reference_timestamp)
        ids: dict[int, list[int]] = {}
        for horizon, speeds in result.predictions_mph.items():
            prediction_time = datetime.fromisoformat(result.horizon_timestamps[horizon])
            horizon_ids: list[int] = []
            for position, physical in enumerate(result.sensor_ids):
                if physical not in mapping:
                    raise ValueError(f"Sensor {physical} is not present in PostgreSQL")
                horizon_ids.append(
                    insert_prediction(
                        session,
                        sensor_primary_id=mapping[physical],
                        reference_timestamp=reference,
                        prediction_timestamp=prediction_time,
                        horizon_minutes=int(horizon),
                        predicted_speed=float(speeds[position]),
                        congestion_level=result.congestion[horizon][position],
                        model_name=result.model_name,
                    )
                )
            ids[horizon] = horizon_ids
        return ids


def forecast_summary(result: ForecastResult) -> dict[str, Any]:
    return {
        "reference_timestamp": result.reference_timestamp,
        "model_name": result.model_name,
        "sensors": len(result.sensor_ids),
        "congestion": congestion_service.summarize_forecast(result.predictions_mph),
        "persisted": bool(result.persisted_prediction_ids),
    }
