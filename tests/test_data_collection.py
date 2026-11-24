"""Phase 1 tests: real dataset files, provenance, schema and integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data_collection.download_dataset import ALTERNATIVE, PRIMARY, PROJECT_ROOT, RAW_DIR

MANIFEST = RAW_DIR / "dataset_manifest.json"
INSPECTION = PROJECT_ROOT / "data" / "external" / "dataset_inspection.json"


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_records_actual_primary_source():
    manifest = _manifest()
    assert manifest["dataset_name"] == "METR-LA"
    assert manifest["source"]["repo_id"] == PRIMARY.repo_id == "witgaw/METR-LA"
    assert len(manifest["dataset_version"]) == 40
    assert manifest["source"]["license"] == "MIT"
    assert manifest["source"]["doi"] == "10.57967/hf/6886"
    assert ALTERNATIVE.repo_id == "THULab/METR-LA"


def test_every_downloaded_file_matches_manifest_size_and_sha256():
    manifest = _manifest()
    assert len(manifest["files"]) == len(PRIMARY.files)
    for entry in manifest["files"]:
        path = RAW_DIR / entry["local_path"]
        assert path.exists(), f"missing raw file: {path}"
        assert path.stat().st_size == entry["size_bytes"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"SHA-256 mismatch: {path}"


def test_parquet_schema_contains_required_windows_and_splits():
    expected_rows = {"train": 4_962_618, "val": 708_975, "test": 1_417_950}
    for split, rows in expected_rows.items():
        parquet = pq.ParquetFile(RAW_DIR / f"{split}.parquet")
        columns = set(parquet.schema_arrow.names)
        assert parquet.metadata.num_rows == rows
        assert len(columns) == 50
        assert {"node_id", "t0_timestamp"} <= columns
        assert "x_t-11_d0" in columns and "x_t+0_d0" in columns
        assert "y_t+6_d0" in columns and "y_t+12_d0" in columns
        assert "x_t+0_d1" in columns and "y_t+12_d1" in columns


def test_inspection_report_shows_real_clean_chronological_data():
    report = json.loads(INSPECTION.read_text(encoding="utf-8"))
    splits = report["splits"]
    assert set(splits) == {"train", "val", "test"}
    for stats in splits.values():
        assert stats["sensor_count"] == 207
        assert stats["duplicate_node_timestamp_rows"] == 0
        assert stats["sampling_intervals_seconds"] == {"300": stats["reference_timestamps"] - 1}
        assert stats["speed_min_mph"] == 0.0
        assert stats["speed_max_mph"] == 70.0
    assert splits["train"]["first_timestamp"] < splits["val"]["first_timestamp"]
    assert splits["val"]["first_timestamp"] < splits["test"]["first_timestamp"]


def test_sensor_graph_is_real_and_matches_node_ids():
    report = json.loads(INSPECTION.read_text(encoding="utf-8"))["sensor_graph"]
    mapping = json.loads((RAW_DIR / "sensor_graph" / "adj_mx_mapping.json").read_text())
    locations = pd.read_csv(RAW_DIR / "sensor_graph" / "sensor_locations.csv")
    adjacency = np.load(RAW_DIR / "sensor_graph" / "adj_mx.npy")

    assert report["location_rows"] == 207
    assert report["unique_physical_sensor_ids"] == 207
    assert 34.0 < report["latitude_min"] < report["latitude_max"] < 35.0
    assert -119.0 < report["longitude_min"] < report["longitude_max"] < -117.0
    assert adjacency.shape == (207, 207)
    assert np.count_nonzero(adjacency) == 1_722
    assert len(mapping["sensor_ids"]) == 207
    assert list(map(int, mapping["sensor_ids"])) == list(locations["sensor_id"])
