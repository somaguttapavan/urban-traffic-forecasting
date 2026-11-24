"""Phase 7 tests: dashboard entry point, pages and cached data-access layer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backend import prediction_service
from frontend import data_access

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_all_pages_and_entry_point_exist():
    entry = PROJECT_ROOT / "streamlit_app.py"
    assert entry.exists()
    text = entry.read_text(encoding="utf-8")
    assert "st.navigation" in text
    assert text.count("st.Page(") == 15

    pages = sorted((PROJECT_ROOT / "app_pages").glob("*.py"))
    assert len(pages) == 15
    for page in pages:
        content = page.read_text(encoding="utf-8")
        assert "import streamlit as st" in content
        assert "data_access" in content


def test_los_angeles_forecast_is_explicitly_labelled():
    """The LA forecast must be discoverable, not hidden behind India-first."""
    app = (PROJECT_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert "Los Angeles traffic forecasting" in app
    assert "LA speed forecast" in app
    forecast = (PROJECT_ROOT / "app_pages" / "4_forecast.py").read_text(encoding="utf-8")
    assert 'st.title("Los Angeles speed forecast' in forecast
    # The India landing page links directly to the LA forecast.
    india = (PROJECT_ROOT / "app_pages" / "9_india_daily.py").read_text(encoding="utf-8")
    assert "/forecast" in india and "Los Angeles speed forecast" in india


def test_cached_data_access_returns_measured_values():
    headline = data_access.headline_metrics()
    assert headline["test_windows"] == 6_832
    assert 0 < headline["lstm_60min_r2"] < 1

    comparison = data_access.comparison_table()
    assert isinstance(comparison, pd.DataFrame)
    assert len(comparison) == 9

    bounds = data_access.dataset_bounds()
    assert bounds["steps"] == 34_272
    assert bounds["n_sensors"] == 207

    status = data_access.system_status()
    assert status["database_tables"]["observations"] == 1_182_384

    locations = data_access.sensor_locations()
    assert len(locations) == 207
    assert {"latitude", "longitude", "sensor_id"} <= set(locations.columns)


def test_forecast_data_access_helpers_match_backend():
    reference = prediction_service.default_reference_index()
    table = data_access.forecast_table(reference)
    summary = data_access.forecast_summary(reference)
    assert len(table) == 207
    assert summary["sensors"] == 207
    assert set(summary["congestion"]) == {"30", "60"}
    detail = data_access.forecast_sensor_detail(reference, int(table["sensor_id"].iloc[0]))
    assert detail["sensor_id"] == int(table["sensor_id"].iloc[0])
    assert "predicted_speed_30min" in detail


def test_snapshot_and_series_helpers_return_real_data():
    reference = data_access.dataset_bounds()["steps"] - 7
    snap = data_access.snapshot(reference)
    assert len(snap["speeds_mph"]) == 207

    series = data_access.sensor_series(716_328, reference - 10, reference)
    assert len(series) == 10
    assert series["speed_mph"].notna().all()

    counts = data_access.congestion_counts(reference - 20, reference, step=2)
    assert len(counts) == 10
    assert sum(counts[column].sum() for column in ("free_flow", "moderate", "heavy", "severe")) == 10 * 207
