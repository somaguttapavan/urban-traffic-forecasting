"""Phase 2 tests: reconstruction, imputation, splits, features, targets, leakage."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from data_processing.create_sequences import TARGET_STEPS, split_ranges
from data_processing.feature_engineering import FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
RAW = PROJECT_ROOT / "data" / "raw"
EDA = PROJECT_ROOT / "results" / "eda"


@pytest.fixture(scope="module")
def artifacts():
    report = json.loads((PROCESSED / "preprocessing_report.json").read_text(encoding="utf-8"))
    timeline = np.load(PROCESSED / "timestamps.npy")
    speeds = np.load(PROCESSED / "speed_matrix_mph.npy", mmap_mode="r")
    features = np.load(PROCESSED / "features.npy", mmap_mode="r")
    outages = np.load(PROCESSED / "outage_mask.npy", mmap_mode="r")
    with (PROCESSED / "speed_scaler.pkl").open("rb") as handle:
        scaler = pickle.load(handle)
    indices = {
        split: np.load(PROCESSED / f"window_indices_{split}.npy") for split in ("train", "val", "test")
    }
    targets = {
        split: np.load(PROCESSED / f"targets_{split}.npy", mmap_mode="r")
        for split in ("train", "val", "test")
    }
    return {
        "report": report,
        "timeline": timeline,
        "speeds": speeds,
        "features": features,
        "outages": outages,
        "scaler": scaler,
        "indices": indices,
        "targets": targets,
    }


def test_timeline_is_complete_and_regular():
    timeline = pd.DatetimeIndex(np.load(PROCESSED / "timestamps.npy"))
    assert len(timeline) == 34_272
    assert str(timeline[0]) == "2012-03-01 00:00:00"
    assert str(timeline[-1]) == "2012-06-27 23:55:00"
    assert (np.diff(timeline.values).astype("timedelta64[m]").astype(int) == 5).all()


def test_splits_are_chronological_70_10_20():
    ranges = split_ranges(34_272)
    assert ranges["train"] == (0, 23_990)
    assert ranges["val"] == (23_990, 27_417)
    assert ranges["test"] == (27_417, 34_272)
    assert ranges["train"][1] == ranges["val"][0]
    assert ranges["val"][1] == ranges["test"][0]


def test_window_indices_never_cross_split_boundaries(artifacts):
    ranges = split_ranges(34_272)
    for split, indices in artifacts["indices"].items():
        start, end = ranges[split]
        assert indices.min() >= start + 11
        assert indices.max() + TARGET_STEPS[-1] <= end - 1
        assert np.all(np.diff(indices) == 1)


def test_reconstruction_matches_raw_parquet_values(artifacts):
    timeline = pd.DatetimeIndex(artifacts["timeline"])
    index_by_stamp = {value.isoformat(): i for i, value in enumerate(timeline)}
    parquet = pq.ParquetFile(RAW / "train.parquet")
    batch = next(parquet.iter_batches(batch_size=1, columns=[
        "node_id", "t0_timestamp", "x_t+0_d0", "y_t+6_d0", "y_t+12_d0"
    ]))
    node = int(batch.column("node_id")[0].as_py())
    stamp = batch.column("t0_timestamp")[0].as_py()
    base = index_by_stamp[pd.Timestamp(stamp).isoformat()]
    assert artifacts["speeds"][base, node] == pytest.approx(batch.column("x_t+0_d0")[0].as_py(), abs=1e-4)
    assert artifacts["speeds"][base + 6, node] == pytest.approx(batch.column("y_t+6_d0")[0].as_py(), abs=1e-4)
    assert artifacts["speeds"][base + 12, node] == pytest.approx(batch.column("y_t+12_d0")[0].as_py(), abs=1e-4)


def test_outages_are_masked_and_imputed_without_nonpositive_speeds(artifacts):
    speeds = np.asarray(artifacts["speeds"])
    assert np.isfinite(speeds).all()
    assert speeds.min() > 0
    assert int(artifacts["outages"].sum()) == artifacts["report"]["imputation"]["outage_cells_masked"]
    assert 0 < float(artifacts["outages"].mean()) < 0.2


def test_scaler_uses_training_statistics_only(artifacts):
    scores = artifacts["report"]["scaler"]
    asserts = {
        "mean": scores["speed_mean_mph"],
        "scale": scores["speed_scale_mph"],
    }
    train_block = np.asarray(artifacts["speeds"][:23_990]).reshape(-1)
    assert asserts["mean"] == pytest.approx(float(train_block.mean()), abs=1e-3)
    assert asserts["scale"] == pytest.approx(float(train_block.std()), abs=1e-3)
    assert artifacts["scaler"].mean_[0] == pytest.approx(asserts["mean"], abs=1e-6)


def test_feature_cube_shape_and_causality(artifacts):
    features = artifacts["features"]
    assert features.shape == (34_272, 207, len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    # trend at step t uses only t and t-1
    step = 5_000
    expected = float(features[step, 0, 0]) - float(features[step - 1, 0, 0])
    assert float(features[step, 0, 5]) == pytest.approx(expected, abs=1e-5)
    # rolling mean uses only current and past steps
    rolling = np.mean([float(features[i, 1, 0]) for i in range(step - 2, step + 1)])
    assert float(features[step, 1, 6]) == pytest.approx(rolling, abs=1e-5)


def test_targets_align_with_speed_at_30_and_60_minutes(artifacts):
    scaler = artifacts["scaler"]
    speeds = np.asarray(artifacts["speeds"])
    for split in ("val", "test"):
        indices = artifacts["indices"][split]
        targets = np.asarray(artifacts["targets"][split])
        assert targets.shape == (len(indices), 207, 2)
        for row in (0, len(indices) // 2, len(indices) - 1):
            reference = int(indices[row])
            predicted_mph = scaler.inverse_transform(
                targets[row].reshape(-1, 1)
            ).reshape(207, 2)
            assert np.allclose(predicted_mph[:, 0], speeds[reference + 6], atol=1e-3)
            assert np.allclose(predicted_mph[:, 1], speeds[reference + 12], atol=1e-3)


def test_processed_observations_cover_every_sensor_timestamp():
    parquet = pq.ParquetFile(PROCESSED / "processed_observations.parquet")
    assert parquet.metadata.num_rows == 34_272 * 207 == 7_094_304
    columns = set(parquet.schema_arrow.names)
    required = {
        "timestamp", "node_id", "sensor_id", "observed_speed_mph", "speed_mph",
        "speed_normalized", "is_imputed", "time_of_day", "day_of_week",
        "is_weekend", "speed_trend", "rolling_mean_3",
    }
    assert required <= columns


def test_eda_outputs_exist_and_use_real_aggregates():
    summary = json.loads((EDA / "eda_summary.json").read_text(encoding="utf-8"))
    assert len(summary["charts"]) == 8
    for filename in summary["charts"].values():
        assert (EDA / filename).exists() and (EDA / filename).stat().st_size > 1_000
    assert summary["sensors"] == 207
    assert 40 < summary["mean_speed_mph"] < 70
    assert summary["outage_cells"] > 0
