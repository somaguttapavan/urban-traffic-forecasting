"""Stream-inspect the downloaded METR-LA parquet files.

Produces ``data/external/dataset_inspection.json`` with schema, coverage,
missing-value, duplicate and invalid-measurement statistics. Reading is done
in bounded batches so the 4.9 M-row training split never has to fit in RAM.

    python -m data_collection.inspect_dataset
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT = PROJECT_ROOT / "data" / "external" / "dataset_inspection.json"
SPLITS = ("train", "val", "test")
BATCH_SIZE = 100_000
SPEED_UPPER_BOUND_MPH = 100.0  # METR-LA speed sensors: mph; >100 is abnormal here


def _inspect_split(path: Path) -> dict[str, Any]:
    parquet = pq.ParquetFile(path, memory_map=True)
    columns = list(parquet.schema_arrow.names)
    speed_columns = [name for name in columns if name.endswith("_d0")]

    node_ids: set[int] = set()
    timestamps: set[str] = set()
    seen_keys: set[int] = set()
    timestamp_to_int: dict[str, int] = {}

    rows = 0
    finite_cells = 0
    missing_cells = 0
    speed_sum = 0.0
    speed_min = float("inf")
    speed_max = float("-inf")
    nonpositive = 0
    above_upper_bound = 0
    missing_by_column = Counter()

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["node_id", "t0_timestamp", *speed_columns],
    ):
        nodes = batch.column("node_id").to_numpy(zero_copy_only=False)
        stamps = batch.column("t0_timestamp").to_pylist()
        rows += len(nodes)
        node_ids.update(int(value) for value in nodes)
        timestamps.update(stamps)

        for stamp in stamps:
            if stamp not in timestamp_to_int:
                timestamp_to_int[stamp] = int(
                    datetime.fromisoformat(stamp).timestamp() // 60
                )

        for node, stamp in zip(nodes, stamps):
            key = int(node) * 1_000_000_000 + timestamp_to_int[stamp]
            seen_keys.add(key)

        for name in speed_columns:
            values = batch.column(name).to_numpy(zero_copy_only=False)
            finite = np.isfinite(values)
            n_missing = int((~finite).sum())
            missing_by_column[name] += n_missing
            missing_cells += n_missing
            if finite.any():
                valid = values[finite]
                finite_cells += int(finite.sum())
                speed_sum += float(valid.sum())
                speed_min = min(speed_min, float(valid.min()))
                speed_max = max(speed_max, float(valid.max()))
                nonpositive += int((valid <= 0).sum())
                above_upper_bound += int((valid > SPEED_UPPER_BOUND_MPH).sum())

    # Duplicates are counted during a second cheap pass over the key set size.
    unique_pairs = len(seen_keys)
    sorted_stamps = sorted(timestamps)
    parsed = [datetime.fromisoformat(value) for value in sorted_stamps]
    intervals = Counter(
        int((later - earlier).total_seconds())
        for earlier, later in zip(parsed, parsed[1:])
    )

    return {
        "rows": rows,
        "columns": len(columns),
        "column_names": columns,
        "speed_columns": speed_columns,
        "sensor_count": len(node_ids),
        "node_id_min": min(node_ids),
        "node_id_max": max(node_ids),
        "reference_timestamps": len(timestamps),
        "first_timestamp": sorted_stamps[0],
        "last_timestamp": sorted_stamps[-1],
        "sampling_intervals_seconds": dict(intervals),
        "unique_node_timestamp_pairs": unique_pairs,
        "duplicate_node_timestamp_rows": rows - unique_pairs,
        "speed_cells_total": rows * len(speed_columns),
        "speed_cells_finite": finite_cells,
        "speed_cells_missing": missing_cells,
        "missing_speed_percentage": round(100 * missing_cells / max(rows * len(speed_columns), 1), 4),
        "speed_mean_mph": round(speed_sum / max(finite_cells, 1), 4),
        "speed_min_mph": None if speed_min == float("inf") else speed_min,
        "speed_max_mph": None if speed_max == float("-inf") else speed_max,
        "nonpositive_speed_cells": nonpositive,
        "speed_cells_above_100_mph": above_upper_bound,
        "missing_by_column": dict(sorted(missing_by_column.items())),
    }


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "dataset_name": "METR-LA",
        "inspected_at_utc": datetime.now().isoformat(timespec="seconds"),
        "splits": {split: _inspect_split(RAW_DIR / f"{split}.parquet") for split in SPLITS},
    }

    locations_path = RAW_DIR / "sensor_graph" / "sensor_locations.csv"
    if locations_path.exists():
        import pandas as pd

        locations = pd.read_csv(locations_path)
        adjacency = np.load(RAW_DIR / "sensor_graph" / "adj_mx.npy")
        mapping = json.loads((RAW_DIR / "sensor_graph" / "adj_mx_mapping.json").read_text())
        report["sensor_graph"] = {
            "location_rows": int(len(locations)),
            "location_columns": list(locations.columns),
            "unique_physical_sensor_ids": int(locations["sensor_id"].nunique()),
            "latitude_min": float(locations["latitude"].min()),
            "latitude_max": float(locations["latitude"].max()),
            "longitude_min": float(locations["longitude"].min()),
            "longitude_max": float(locations["longitude"].max()),
            "adjacency_shape": list(adjacency.shape),
            "adjacency_nonzero_entries": int(np.count_nonzero(adjacency)),
            "mapping_sensor_ids": len(mapping.get("sensor_ids", [])),
            "mapping_sensor_ids_match_locations": (
                list(map(int, mapping.get("sensor_ids", [])))
                == [int(value) for value in locations["sensor_id"]]
            ),
        }

    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Inspection report written to {OUTPUT.relative_to(PROJECT_ROOT)}")
    for split, stats in report["splits"].items():
        print(
            f"  {split:5s}: {stats['rows']:,} rows, {stats['sensor_count']} sensors, "
            f"{stats['reference_timestamps']:,} timestamps, "
            f"missing speed {stats['missing_speed_percentage']}%, "
            f"duplicates {stats['duplicate_node_timestamp_rows']:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
