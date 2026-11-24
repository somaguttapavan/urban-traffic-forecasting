"""Phase 5 tests: real PostgreSQL schema, bulk import and query services."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import inspect, text

from database.connection import get_engine, test_connection as db_test_connection
from database.services import (
    bulk_insert_observations,
    insert_prediction,
    latest_observations,
    observation_count,
    prediction_count,
    sensor_count,
    sensor_id_map,
    training_history,
)
from database.models import Base

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_database_connection_targets_urban_traffic_db():
    assert db_test_connection() == "urban_traffic_db"


def test_all_five_tables_exist_with_indexes_and_constraints():
    inspector = inspect(get_engine())
    tables = set(inspector.get_table_names())
    expected = {
        "traffic_sensors",
        "traffic_observations",
        "traffic_predictions",
        "model_training_runs",
        "model_metrics",
    }
    assert expected <= tables

    observation_indexes = {i["name"] for i in inspector.get_indexes("traffic_observations")}
    assert "uq_observation_sensor_timestamp" in observation_indexes
    assert "ix_observation_timestamp" in observation_indexes
    assert "ix_observation_sensor_timestamp" in observation_indexes

    unique_constraints = inspector.get_unique_constraints("model_metrics")
    assert any(c["name"] == "uq_metric_run_horizon" for c in unique_constraints)


def test_real_data_was_imported_from_metr_la():
    assert sensor_count() == 207
    assert observation_count() == 1_182_384
    report_path = PROJECT_ROOT / "results" / "database_import_report.json"
    assert report_path.exists()
    assert report_path.stat().st_size > 100


def test_bulk_insert_and_duplicate_prevention():
    engine = get_engine()
    with engine.connect() as connection:
        primary_id = int(connection.execute(text("SELECT id FROM traffic_sensors ORDER BY id LIMIT 1")).scalar())
    test_timestamp = datetime(2099, 1, 1, 0, 0, 0)
    before = observation_count()

    try:
        inserted_first, skipped_first = bulk_insert_observations(
            [(primary_id, test_timestamp, 42.5)]
        )
        assert (inserted_first, skipped_first) == (1, 0)
        assert observation_count() == before + 1

        inserted_second, skipped_second = bulk_insert_observations(
            [(primary_id, test_timestamp, 99.9)]
        )
        assert (inserted_second, skipped_second) == (0, 1)
        assert observation_count() == before + 1

        with engine.connect() as connection:
            stored = connection.execute(
                text(
                    "SELECT observed_speed FROM traffic_observations "
                    "WHERE sensor_id = :sid AND timestamp = :ts"
                ),
                {"sid": primary_id, "ts": test_timestamp},
            ).scalar()
            assert stored == pytest.approx(42.5)
    finally:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "DELETE FROM traffic_observations "
                    "WHERE sensor_id = :sid AND timestamp = :ts"
                ),
                {"sid": primary_id, "ts": test_timestamp},
            )
    assert observation_count() == before


def test_prediction_insert_and_training_history_retrieval():
    from database.connection import session_scope

    reference = datetime(2099, 1, 1, 0, 0, 0)
    target = datetime(2099, 1, 1, 0, 30, 0)
    before = prediction_count()

    with session_scope() as session:
        mapping = sensor_id_map(session)
        primary_id = min(mapping.values())
        prediction_id = insert_prediction(
            session,
            sensor_primary_id=primary_id,
            reference_timestamp=reference,
            prediction_timestamp=target,
            horizon_minutes=30,
            predicted_speed=31.25,
            congestion_level="moderate",
            model_name="pytest_lstm",
        )
    assert prediction_count() == before + 1

    history = training_history()
    assert history, "Expected real evaluation run to be stored"
    assert history[0]["model_name"] != "pytest_lstm"
    assert history[0]["test_mae"] is not None
    assert history[0]["test_mae"] > 0

    with get_engine().begin() as connection:
        connection.execute(text("DELETE FROM traffic_predictions WHERE id = :pid"), {"pid": prediction_id})
    assert prediction_count() == before


def test_typical_query_is_fast_on_indexed_tables():
    start = time.perf_counter()
    rows = latest_observations(limit=1_000)
    elapsed = time.perf_counter() - start
    assert len(rows) == 1_000
    assert elapsed < 2.0, f"Query took {elapsed:.2f}s; indexes may be missing"
