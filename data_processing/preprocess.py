"""End-to-end METR-LA preprocessing pipeline.

    python -m data_processing.preprocess

Inputs:  data/raw/*.parquet + data/raw/sensor_graph/* + dataset_inspection.json
Outputs: data/processed/* (feature cube, targets, observations, scaler, report)

The pipeline is deterministic and never shuffles time steps.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_processing.create_sequences import (
    SPLIT_RATIOS,
    TARGET_STEPS,
    build_window_indices,
    save_sequences,
    split_ranges,
)
from data_processing.feature_engineering import (
    FEATURE_NAMES,
    HISTORY_STEPS,
    build_feature_cube,
    build_timeline,
    fit_scaler,
    mask_and_impute,
    physical_sensor_ids,
    reconstruct_speed_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _save_observations(
    path: Path,
    timeline: np.ndarray,
    sensor_ids: np.ndarray,
    raw_matrix: np.ndarray,
    imputed_matrix: np.ndarray,
    scaled_matrix: np.ndarray,
    outage_mask: np.ndarray,
    features: np.ndarray,
) -> dict[str, Any]:
    """Write one tidy row per (timestamp, sensor) for EDA, DB import and analytics."""
    n_steps, n_sensors = imputed_matrix.shape
    timestamps = np.repeat(timeline, n_sensors)
    nodes = np.tile(np.arange(n_sensors, dtype=np.int16), n_steps)
    physical = np.tile(sensor_ids, n_steps)

    times = pd.DatetimeIndex(timeline)
    minutes = (times.hour * 60 + times.minute).to_numpy(dtype=np.float32)
    day_of_week = times.dayofweek.to_numpy(dtype=np.int8)
    is_weekend = (day_of_week >= 5).astype(np.int8)

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "node_id": nodes,
            "sensor_id": physical,
            "observed_speed_mph": raw_matrix.reshape(-1).astype(np.float32),
            "speed_mph": imputed_matrix.reshape(-1).astype(np.float32),
            "speed_normalized": scaled_matrix.reshape(-1).astype(np.float32),
            "is_imputed": outage_mask.reshape(-1).astype(np.int8),
            "time_of_day": np.repeat(minutes / 1440.0, n_sensors).astype(np.float32),
            "day_of_week": np.repeat(day_of_week, n_sensors),
            "is_weekend": np.repeat(is_weekend, n_sensors),
            "speed_trend": features[:, :, 5].reshape(-1).astype(np.float32),
            "rolling_mean_3": features[:, :, 6].reshape(-1).astype(np.float32),
        }
    )

    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, path, compression="snappy")
    return {"rows": int(len(frame)), "columns": list(frame.columns), "file": path.name}


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("1/6 Reconstructing the 34,272 x 207 speed matrix from raw windows...")
    timeline = build_timeline(RAW_DIR)
    raw_matrix = reconstruct_speed_matrix(RAW_DIR, timeline)
    if not np.all(np.isfinite(raw_matrix)):
        missing = int(np.isnan(raw_matrix).sum())
        raise ValueError(f"Raw reconstruction left {missing} unpopulated speed cells")

    print("2/6 Creating chronological splits and masking real sensor outages...")
    ranges = split_ranges(len(timeline))
    imputed_matrix, outage_mask, imputation_report = mask_and_impute(raw_matrix, ranges)

    print("3/6 Fitting the speed scaler on training data only...")
    scaler, scaled_matrix = fit_scaler(imputed_matrix, ranges)

    print("4/6 Building causal time/sensor features...")
    features = build_feature_cube(scaled_matrix, timeline)
    sensor_ids = physical_sensor_ids(RAW_DIR)

    print("5/6 Building leakage-free input reference indices and +30/+60 min targets...")
    indices_by_split = build_window_indices(ranges)
    sequence_report = save_sequences(PROCESSED_DIR, scaled_matrix, indices_by_split)

    print("6/6 Writing processed artifacts and quality report...")
    np.save(PROCESSED_DIR / "features.npy", features)
    np.save(PROCESSED_DIR / "timestamps.npy", timeline)
    np.save(PROCESSED_DIR / "sensor_ids.npy", sensor_ids)
    np.save(PROCESSED_DIR / "speed_matrix_mph.npy", imputed_matrix)
    np.save(PROCESSED_DIR / "outage_mask.npy", outage_mask)
    with (PROCESSED_DIR / "speed_scaler.pkl").open("wb") as handle:
        pickle.dump(scaler, handle)

    observations = _save_observations(
        PROCESSED_DIR / "processed_observations.parquet",
        timeline,
        sensor_ids,
        raw_matrix,
        imputed_matrix,
        scaled_matrix,
        outage_mask,
        features,
    )

    report: dict[str, Any] = {
        "dataset_name": "METR-LA",
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "witgaw/METR-LA (parquet conversion; downloaded in Phase 1)",
        "timeline": {
            "steps": int(len(timeline)),
            "first_timestamp": str(pd.Timestamp(timeline[0])),
            "last_timestamp": str(pd.Timestamp(timeline[-1])),
            "sampling_interval_minutes": 5,
        },
        "sensors": int(len(sensor_ids)),
        "physical_sensor_id_range": [int(sensor_ids.min()), int(sensor_ids.max())],
        "feature_names": FEATURE_NAMES,
        "input_window_steps": HISTORY_STEPS,
        "target_steps_ahead": list(TARGET_STEPS),
        "horizons_minutes": [step * 5 for step in TARGET_STEPS],
        "split_ratios": SPLIT_RATIOS,
        "split_ranges": {key: list(value) for key, value in ranges.items()},
        "sequences": sequence_report,
        "imputation": imputation_report,
        "scaler": {
            "type": "sklearn.preprocessing.StandardScaler",
            "fitted_on": "training timestamps only (70% of the timeline)",
            "speed_mean_mph": round(float(scaler.mean_[0]), 6),
            "speed_scale_mph": round(float(scaler.scale_[0]), 6),
        },
        "tensor_layout": {
            "stored_features": "features.npy: [timestep, sensor, feature]",
            "stored_targets": "targets_<split>.npy: [window, sensor, 2]",
            "model_input": "[batch, 12, sensors, features], gathered on demand from features.npy",
            "model_output": "[batch, sensors, 2] where channels are +30 min and +60 min speed",
            "note": (
                "Overlapping windows are not duplicated on disk; the training Dataset gathers "
                "12 causal steps using window_indices_<split>.npy."
            ),
        },
        "observations": observations,
        "artifacts": sorted(path.name for path in PROCESSED_DIR.iterdir() if path.is_file()),
    }
    (PROCESSED_DIR / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nPREPROCESSING COMPLETE")
    print(f"  timeline steps   : {len(timeline):,}")
    print(f"  sensors          : {len(sensor_ids)}")
    print(f"  outage cells     : {imputation_report['outage_cells_masked']:,}")
    print(f"  feature cube     : {features.shape} -> {features.nbytes / 1e6:.1f} MB")
    for split, info in sequence_report.items():
        print(
            f"  {split:5s} windows   : {info['windows']:,} "
            f"indices {info['first_reference_index']}..{info['last_reference_index']}"
        )
    print(f"  observations     : {observations['rows']:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
