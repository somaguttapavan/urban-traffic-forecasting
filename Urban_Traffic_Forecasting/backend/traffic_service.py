"""Read-only access to real traffic observations, sensors and time-series data.

Historical charts use the processed METR-LA arrays (the authoritative source),
while the PostgreSQL helpers expose the imported 30-minute observation table
that backs the persistence layer. No value in this module is fabricated.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from backend.model_loader import get_processed_artifacts
from database.connection import session_scope
from database.models import TrafficObservation, TrafficSensor
from database.services import latest_observations


def dataset_bounds() -> dict[str, Any]:
    artifacts = get_processed_artifacts()
    timestamps = artifacts.timestamps
    return {
        "steps": int(len(timestamps)),
        "first_timestamp": str(pd.Timestamp(timestamps[0])),
        "last_timestamp": str(pd.Timestamp(timestamps[-1])),
        "sampling_interval_minutes": 5,
        "n_sensors": int(artifacts.speeds_mph.shape[1]),
    }


def timestamp_to_index(value: datetime | str | np.datetime64) -> int:
    """Convert a timestamp to the nearest exact 5-minute timeline index."""
    artifacts = get_processed_artifacts()
    target = pd.Timestamp(value).to_datetime64()
    matches = np.flatnonzero(artifacts.timestamps == target)
    if matches.size == 0:
        first = pd.Timestamp(artifacts.timestamps[0])
        last = pd.Timestamp(artifacts.timestamps[-1])
        raise ValueError(f"{target} is outside the dataset range {first} .. {last}")
    return int(matches[0])


def index_to_timestamp(index: int) -> str:
    artifacts = get_processed_artifacts()
    if index < 0 or index >= len(artifacts.timestamps):
        raise IndexError(f"index {index} outside timeline of {len(artifacts.timestamps)} steps")
    return str(pd.Timestamp(artifacts.timestamps[index]))


def sensor_ids() -> list[int]:
    return [int(value) for value in get_processed_artifacts().sensor_ids]


def sensor_index(physical_id: int) -> int:
    ids = get_processed_artifacts().sensor_ids
    matches = np.flatnonzero(ids == int(physical_id))
    if matches.size == 0:
        raise ValueError(f"Unknown physical sensor id {physical_id}")
    return int(matches[0])


def network_snapshot(reference_index: int) -> dict[str, Any]:
    """Actual (imputed where zero-speed outage) mph across all 207 sensors."""
    artifacts = get_processed_artifacts()
    if reference_index < 0 or reference_index >= artifacts.speeds_mph.shape[0]:
        raise IndexError("reference_index outside the speed matrix")
    speeds = np.asarray(artifacts.speeds_mph[reference_index], dtype=np.float64)
    outage = np.asarray(artifacts.outage_mask[reference_index], dtype=bool)
    return {
        "reference_index": int(reference_index),
        "timestamp": index_to_timestamp(reference_index),
        "mean_speed_mph": round(float(speeds.mean()), 2),
        "median_speed_mph": round(float(np.median(speeds)), 2),
        "min_speed_mph": round(float(speeds.min()), 2),
        "max_speed_mph": round(float(speeds.max()), 2),
        "outage_sensors": int(outage.sum()),
        "speeds_mph": speeds.round(2).tolist(),
        "sensor_ids": sensor_ids(),
    }


def sensor_timeseries(
    physical_sensor_id: int, start_index: int = 0, end_index: int | None = None, step: int = 1
) -> pd.DataFrame:
    """Return one sensor's real speed series from the processed matrix."""
    artifacts = get_processed_artifacts()
    end_index = len(artifacts.timestamps) if end_index is None else end_index
    position = sensor_index(physical_sensor_id)
    indexes = np.arange(start_index, min(end_index, len(artifacts.timestamps)), max(1, step))
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(artifacts.timestamps[indexes]),
            "speed_mph": np.asarray(artifacts.speeds_mph[indexes, position], dtype=np.float64),
            "is_imputed": np.asarray(artifacts.outage_mask[indexes, position], dtype=bool),
        }
    )


def network_timeseries(
    start_index: int = 0, end_index: int | None = None, step: int = 6
) -> pd.DataFrame:
    """Network-wide mean/median speed per timestamp (5-minute grid, sampled)."""
    artifacts = get_processed_artifacts()
    end_index = len(artifacts.timestamps) if end_index is None else end_index
    indexes = np.arange(start_index, min(end_index, len(artifacts.timestamps)), max(1, step))
    speeds = np.asarray(artifacts.speeds_mph[indexes], dtype=np.float64)
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(artifacts.timestamps[indexes]),
            "mean_speed_mph": speeds.mean(axis=1),
            "median_speed_mph": np.median(speeds, axis=1),
            "congested_sensor_count": int_axis_below(speeds, 35.0),
        }
    )


def int_axis_below(values: np.ndarray, threshold: float) -> np.ndarray:
    return np.count_nonzero(values < threshold, axis=1).astype(np.int64)


def congestion_counts_series(
    start_index: int = 0, end_index: int | None = None, step: int = 6
) -> pd.DataFrame:
    """Count sensors in each congestion category at sampled real timestamps."""
    from backend import congestion_service

    artifacts = get_processed_artifacts()
    end_index = len(artifacts.timestamps) if end_index is None else end_index
    indexes = np.arange(start_index, min(end_index, len(artifacts.timestamps)), max(1, step))
    sampled = np.asarray(artifacts.speeds_mph[indexes], dtype=np.float64)
    labels = congestion_service.classify_matrix(sampled)
    frame = pd.DataFrame(
        {"timestamp": pd.to_datetime(artifacts.timestamps[indexes])}
    )
    for category in congestion_service.CATEGORIES:
        frame[category] = np.count_nonzero(labels == category, axis=1)
    return frame


# ---- PostgreSQL-backed helpers -------------------------------------------------

def list_db_sensors() -> list[dict[str, Any]]:
    with session_scope() as session:
        rows = session.execute(
            select(
                TrafficSensor.sensor_id,
                TrafficSensor.latitude,
                TrafficSensor.longitude,
                TrafficSensor.region,
            ).order_by(TrafficSensor.sensor_id)
        )
        return [
            {
                "sensor_id": int(row[0]),
                "latitude": float(row[1]),
                "longitude": float(row[2]),
                "region": row[3],
            }
            for row in rows
        ]


def db_observation_range() -> dict[str, Any]:
    with session_scope() as session:
        first = session.scalar(
            select(TrafficObservation.timestamp).order_by(TrafficObservation.timestamp).limit(1)
        )
        last = session.scalar(
            select(TrafficObservation.timestamp)
            .order_by(TrafficObservation.timestamp.desc())
            .limit(1)
        )
        count = session.scalar(select(func.count(TrafficObservation.id)))
    return {
        "first_timestamp": str(first) if first else None,
        "last_timestamp": str(last) if last else None,
        "observation_count": int(count or 0),
        "resolution_minutes": 30,
    }


def recent_db_observations(limit: int = 100) -> list[dict[str, Any]]:
    rows = latest_observations(limit=limit)
    for row in rows:
        row["timestamp"] = str(row["timestamp"])
    return rows
