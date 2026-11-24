"""Bulk-import real METR-LA sensor metadata and observations into PostgreSQL.

    python -m database.import_traffic_data

The full raw dataset remains in data/raw/. Only genuine processed observations
are imported; outage cells are stored as NULL rather than a misleading 0 mph.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import pyarrow.parquet as pq

from backend.config import SETTINGS
from database.connection import session_scope
from database.services import bulk_insert_observations, observation_count, sensor_count, upsert_sensors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 200_000
REQUIRED_COLUMNS = {"timestamp", "sensor_id", "observed_speed_mph", "is_imputed"}


def load_sensor_metadata() -> list[dict[str, Any]]:
    raw_dir = SETTINGS.raw_data_dir
    locations = pd.read_csv(raw_dir / "sensor_graph" / "sensor_locations.csv")
    mapping = json.loads((raw_dir / "sensor_graph" / "adj_mx_mapping.json").read_text())
    sensor_ids = [int(value) for value in mapping["sensor_ids"]]
    if sensor_ids != [int(value) for value in locations["sensor_id"]]:
        raise ValueError("Sensor graph mapping and locations are not in the same order")

    return [
        {
            "sensor_id": sensor_id,
            "latitude": float(row.latitude),
            "longitude": float(row.longitude),
            "road_name": None,  # METR-LA metadata does not include road names
            "region": "Los Angeles County, CA, USA",
        }
        for sensor_id, row in zip(sensor_ids, locations.itertuples(index=False))
    ]


def _observation_rows(
    parquet_path: Path,
    physical_to_primary: dict[int, int],
    stride: int = 1,
    max_rows: int = 0,
) -> Iterator[tuple[int, datetime, float | None]]:
    parquet = pq.ParquetFile(parquet_path, memory_map=True)
    actual_columns = set(parquet.schema_arrow.names)
    if not REQUIRED_COLUMNS <= actual_columns:
        raise ValueError(f"Processed observations are missing columns: {REQUIRED_COLUMNS - actual_columns}")

    emitted = 0
    interval_minutes = 5 * max(1, stride)
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=sorted(REQUIRED_COLUMNS)):
        frame = batch.to_pandas()
        if frame["timestamp"].isna().any():
            raise ValueError("Invalid timestamp found in processed observations")
        if frame["sensor_id"].isna().any():
            raise ValueError("Invalid sensor identifier found in processed observations")

        for row in frame.itertuples(index=False):
            timestamp = pd.Timestamp(row.timestamp)
            if timestamp.minute % interval_minutes != 0:
                continue
            physical = int(row.sensor_id)
            if physical not in physical_to_primary:
                raise ValueError(f"Unknown sensor_id {physical} in processed observations")
            imputed = bool(row.is_imputed)
            speed = None if imputed else float(row.observed_speed_mph)
            yield physical_to_primary[physical], timestamp.to_pydatetime(), speed
            emitted += 1
            if max_rows and emitted >= max_rows:
                return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stride",
        type=int,
        default=6,
        help="Keep one observation every N five-minute steps (default 6 = 30-minute resolution)",
    )
    parser.add_argument("--max-rows", type=int, default=0, help="Limit rows (smoke-test option)")
    args = parser.parse_args()

    started = time.time()
    metadata = load_sensor_metadata()
    with session_scope() as session:
        sensors_added = upsert_sensors(metadata, session)
        from database.services import sensor_id_map

        mapping = sensor_id_map(session)

    processed_path = SETTINGS.processed_data_dir / "processed_observations.parquet"
    if not processed_path.exists():
        raise FileNotFoundError(f"Run preprocessing first: {processed_path}")

    inserted, skipped = bulk_insert_observations(
        _observation_rows(processed_path, mapping, args.stride, args.max_rows)
    )
    elapsed = time.time() - started
    summary = {
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": str(processed_path.relative_to(PROJECT_ROOT)),
        "sampling_stride": args.stride,
        "effective_resolution_minutes": 5 * args.stride,
        "sensor_metadata_rows": len(metadata),
        "sensors_inserted": sensors_added,
        "observations_inserted": inserted,
        "observations_skipped_duplicates": skipped,
        "database_sensor_count": sensor_count(),
        "database_observation_count": observation_count(),
        "elapsed_seconds": round(elapsed, 2),
        "note": "Outage cells are imported as NULL observed_speed, never as 0 mph.",
    }
    report_path = PROJECT_ROOT / "results" / "database_import_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("DATABASE IMPORT COMPLETE")
    for key, value in summary.items():
        print(f"  {key:38s}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
