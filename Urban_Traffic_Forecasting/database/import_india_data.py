"""Import the real India area-day aggregates into their own PostgreSQL table.

    python -m database.import_india_data

This never writes to the METR-LA observation/prediction tables. Re-running is
safe: duplicate (area, date) rows are skipped.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from backend import india_service
from backend.config import PROJECT_ROOT
from database.connection import (
    database_url_summary,
    ensure_database_exists,
    get_engine,
    test_connection,
)
from database.models import Base
from database.services import (
    bulk_insert_india_observations,
    india_observation_count,
    india_prediction_count,
)

REPORT_PATH = PROJECT_ROOT / "results" / "database" / "india_import_report.json"


def main() -> int:
    started = time.perf_counter()
    ensure_database_exists()
    engine = get_engine()
    Base.metadata.create_all(engine)

    aggregate = india_service.area_day_aggregates()
    rows = [
        (
            str(row.area),
            row.date.date() if hasattr(row.date, "date") else row.date,
            int(row.observations),
            float(row.mean_speed_mph),
            float(row.mean_congestion_index),
        )
        for row in aggregate.itertuples(index=False)
    ]
    inserted, skipped = bulk_insert_india_observations(rows)

    report = {
        "imported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "database": database_url_summary(),
        "connected_to": test_connection(),
        "source_file": "data/raw/india/Banglore_traffic_Dataset.csv",
        "source_sha256": hashlib.sha256(india_service.CSV_PATH.read_bytes()).hexdigest(),
        "raw_rows": int(len(india_service.load_daily_data())),
        "area_day_rows_read": len(rows),
        "india_rows_inserted": inserted,
        "india_rows_skipped_duplicates": skipped,
        "india_observation_count": india_observation_count(),
        "india_prediction_count": india_prediction_count(),
        "first_date": aggregate["date"].min().date().isoformat(),
        "last_date": aggregate["date"].max().date().isoformat(),
        "n_areas": int(aggregate["area"].nunique()),
        "resolution": "daily (one row per area per reported day)",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "note": (
            "Stored in india_daily_observations only. The METR-LA tables are "
            "unchanged; these rows are not part of any +30/+60-minute model."
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"India import: inserted {inserted}, skipped {skipped}")
    print(f"India observations in database: {report['india_observation_count']}")
    print(f"Report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
