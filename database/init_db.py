"""Create urban_traffic_db and all application tables.

    python -m database.init_db
"""

from __future__ import annotations

from sqlalchemy import inspect

from database.connection import database_url_summary, ensure_database_exists, get_engine, test_connection
from database.models import Base


def main() -> int:
    created = ensure_database_exists()
    print(f"Database {database_url_summary()}: {'CREATED' if created else 'already exists'}")

    engine = get_engine()
    Base.metadata.create_all(engine)
    inspector = inspect(engine)
    tables = sorted(inspector.get_table_names())
    expected = {
        "traffic_sensors", "traffic_observations", "traffic_predictions",
        "model_training_runs", "model_metrics",
        "india_daily_observations", "india_next_day_predictions",
    }
    if not expected <= set(tables):
        raise RuntimeError(f"Missing tables: {expected - set(tables)}")

    print(f"Connected to: {test_connection()}")
    print(f"Tables verified ({len(tables)}): {', '.join(tables)}")
    for table in expected:
        columns = [column["name"] for column in inspector.get_columns(table)]
        indexes = [index["name"] for index in inspector.get_indexes(table)]
        print(f"  {table}: {len(columns)} columns, indexes={indexes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
