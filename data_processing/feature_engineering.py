"""Feature engineering for multi-sensor METR-LA traffic speed forecasting.

The Hugging Face release stores overlapping windows. This module reconstructs
the underlying dense speed matrix (time x sensor), masks real outage markers,
imputes them without using future information, scales speed using training
statistics only, and builds causal temporal features.

No random values are generated anywhere in this module.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "speed",
    "tod_sin",
    "tod_cos",
    "day_of_week",
    "is_weekend",
    "speed_trend",
    "rolling_mean_3",
]
HISTORY_STEPS = 12
HORIZON_STEPS = 12
BATCH_SIZE = 100_000
OUTAGE_SPEED_THRESHOLD = 0.0  # METR-LA speed == 0 is an outage marker, not free flow
IMPUTE_LIMIT = 3  # at most 3 previous five-minute steps (15 minutes)

SPEED_COLUMNS = (
    [f"x_t-{step}_d0" for step in range(11, 0, -1)]
    + ["x_t+0_d0"]
    + [f"y_t+{step}_d0" for step in range(1, HORIZON_STEPS + 1)]
)
SPEED_OFFSETS = np.arange(-HISTORY_STEPS + 1, HORIZON_STEPS + 1, dtype=np.int64)


def build_timeline(raw_dir: Path) -> np.ndarray:
    """Return every five-minute timestamp recoverable from the raw windows."""
    inspection_path = raw_dir.parent / "external" / "dataset_inspection.json"
    import json

    report = json.loads(inspection_path.read_text(encoding="utf-8"))
    first = datetime.fromisoformat(report["splits"]["train"]["first_timestamp"])
    last = datetime.fromisoformat(report["splits"]["test"]["last_timestamp"])
    start = first - pd.Timedelta(minutes=5 * (HISTORY_STEPS - 1))
    end = last + pd.Timedelta(minutes=5 * HORIZON_STEPS)
    # start=00:00 on 2012-03-01, end=23:55 on 2012-06-27 -> 34,272 steps
    return pd.date_range(start=start, end=end, freq="5min").to_numpy()


def reconstruct_speed_matrix(raw_dir: Path, timeline: np.ndarray) -> np.ndarray:
    """Fill a (time, sensor) speed matrix from every raw x/y speed column."""
    index_by_stamp = {pd.Timestamp(value).isoformat(): i for i, value in enumerate(timeline)}
    first_matrix = None
    n_sensors = None

    for split in ("train", "val", "test"):
        parquet = pq.ParquetFile(raw_dir / f"{split}.parquet", memory_map=True)
        if n_sensors is None:
            n_sensors = int(_count_nodes(parquet))
        if first_matrix is None:
            first_matrix = np.full((len(timeline), n_sensors), np.nan, dtype=np.float32)
        matrix = first_matrix

        columns = ["node_id", "t0_timestamp", *SPEED_COLUMNS]
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=columns):
            stamps = batch.column("t0_timestamp").to_pylist()
            base = np.fromiter(
                (index_by_stamp[value] for value in stamps), dtype=np.int64, count=len(stamps)
            )
            nodes = batch.column("node_id").to_numpy(zero_copy_only=False).astype(np.int64)
            for column, offset in zip(SPEED_COLUMNS, SPEED_OFFSETS):
                values = batch.column(column).to_numpy(zero_copy_only=False).astype(np.float32)
                matrix[base + offset, nodes] = values

    if first_matrix is None:
        raise RuntimeError("No raw parquet files were found")
    return first_matrix


def _count_nodes(parquet: pq.ParquetFile) -> int:
    ids: set[int] = set()
    for batch in parquet.iter_batches(batch_size=50_000, columns=["node_id"]):
        ids.update(int(value) for value in batch.column("node_id").to_pylist())
    return len(ids)


def mask_and_impute(
    matrix: np.ndarray,
    split_ranges: dict[str, tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mask zero-speed outages and impute using past-only values or train medians."""
    observed = np.where(matrix > OUTAGE_SPEED_THRESHOLD, matrix, np.nan).astype(np.float32)
    imputed_mask = np.isnan(observed)
    train_start, train_end = split_ranges["train"]
    train_medians = np.nanmedian(observed[train_start:train_end], axis=0)
    if not np.all(np.isfinite(train_medians)):
        raise ValueError("Training medians contain non-finite values; raw data is unusable")

    imputed = observed.copy()
    forward_filled_count = 0
    median_filled_count = 0

    for start, end in split_ranges.values():
        block = imputed[start:end]
        frame = pd.DataFrame(block)
        filled = frame.ffill(limit=IMPUTE_LIMIT)
        newly_filled = filled.isna().sum().sum() - frame.isna().sum().sum()
        forward_filled_count += int(-newly_filled)
        filled = filled.fillna(pd.Series(train_medians))
        median_filled_count += int(filled.isna().sum().sum())
        imputed[start:end] = filled.to_numpy(dtype=np.float32)

    if not np.all(np.isfinite(imputed)):
        raise ValueError("Imputation left non-finite speed values")

    report = {
        "outage_cells_masked": int(imputed_mask.sum()),
        "outage_percentage": round(100 * float(imputed_mask.mean()), 4),
        "filled_from_past": forward_filled_count,
        "filled_from_train_median": median_filled_count,
        "train_median_speed_mph": [round(float(value), 3) for value in train_medians],
        "imputation_policy": (
            f"Forward fill within each chronological split, max {IMPUTE_LIMIT} steps; "
            "remaining gaps filled with that sensor's training-period median. "
            "No future observation is ever used."
        ),
    }
    return imputed, imputed_mask, report


def fit_scaler(
    imputed: np.ndarray, split_ranges: dict[str, tuple[int, int]]
) -> tuple[StandardScaler, np.ndarray]:
    """Fit StandardScaler on the training portion only, then scale the full timeline."""
    train_start, train_end = split_ranges["train"]
    scaler = StandardScaler()
    scaler.fit(imputed[train_start:train_end].reshape(-1, 1))
    scaled = scaler.transform(imputed.reshape(-1, 1)).astype(np.float32).reshape(imputed.shape)
    return scaler, scaled


def build_feature_cube(scaled_speeds: np.ndarray, timeline: np.ndarray) -> np.ndarray:
    """Return (time, sensor, feature) cube with causal temporal features."""
    n_steps, n_sensors = scaled_speeds.shape

    minutes = np.array(
        [pd.Timestamp(value).hour * 60 + pd.Timestamp(value).minute for value in timeline],
        dtype=np.float32,
    )
    day_of_week = np.array([pd.Timestamp(value).dayofweek for value in timeline], dtype=np.float32)

    tod_sin = np.sin(2 * np.pi * minutes / 1440.0).astype(np.float32)
    tod_cos = np.cos(2 * np.pi * minutes / 1440.0).astype(np.float32)
    dow = ((day_of_week + 1) / 7.0).astype(np.float32)  # Monday=1/7 ... Sunday=1
    weekend = (day_of_week >= 5).astype(np.float32)

    trend = np.zeros_like(scaled_speeds)
    trend[1:] = scaled_speeds[1:] - scaled_speeds[:-1]
    rolling = (
        pd.DataFrame(scaled_speeds)
        .rolling(window=3, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float32)
    )

    def tile(vector: np.ndarray) -> np.ndarray:
        return np.broadcast_to(vector[:, None], (n_steps, n_sensors)).astype(np.float32)

    cube = np.stack(
        [scaled_speeds, tile(tod_sin), tile(tod_cos), tile(dow), tile(weekend), trend, rolling],
        axis=-1,
    ).astype(np.float32)
    if cube.shape != (n_steps, n_sensors, len(FEATURE_NAMES)):
        raise RuntimeError(f"Unexpected feature cube shape: {cube.shape}")
    if not np.all(np.isfinite(cube)):
        raise ValueError("Feature cube contains non-finite values")
    return cube


def denormalize_speed(scaled_values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Convert scaled speed values back to mph for reporting and congestion logic."""
    shape = scaled_values.shape
    flat = np.asarray(scaled_values, dtype=np.float64).reshape(-1, 1)
    return scaler.inverse_transform(flat).reshape(shape)


def physical_sensor_ids(raw_dir: Path) -> np.ndarray:
    """Load the real 6-digit sensor IDs in node_id order."""
    import json

    mapping = json.loads((raw_dir / "sensor_graph" / "adj_mx_mapping.json").read_text())
    return np.array([int(value) for value in mapping["sensor_ids"]], dtype=np.int64)
