"""Cached wrappers around the backend services for Streamlit pages.

All heavy work (model inference, array slicing, PostgreSQL queries) lives in
the backend. These functions only add Streamlit caching so reruns are cheap;
they return plain serialisable values (DataFrames, dicts, lists).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from backend import (
    analytics_service,
    congestion_service,
    india_forecast_service,
    india_service,
    prediction_service,
    traffic_service,
)


@st.cache_data(ttl="1h", show_spinner=False)
def headline_metrics() -> dict[str, Any]:
    return analytics_service.headline_metrics()


@st.cache_data(ttl="1h", show_spinner=False)
def comparison_table() -> pd.DataFrame:
    return analytics_service.comparison_table()


@st.cache_data(ttl="1h", show_spinner=False)
def model_performance_view() -> dict[str, Any]:
    return analytics_service.model_performance_view()


@st.cache_data(ttl="1h", show_spinner=False)
def data_quality_view() -> dict[str, Any]:
    return analytics_service.data_quality_view()


@st.cache_data(ttl="1h", show_spinner=False)
def system_status() -> dict[str, Any]:
    return analytics_service.system_status()


@st.cache_data(ttl="5m", show_spinner=False)
def dataset_bounds() -> dict[str, Any]:
    return traffic_service.dataset_bounds()


@st.cache_data(ttl="5m", show_spinner=False)
def sensor_locations() -> pd.DataFrame:
    rows = traffic_service.list_db_sensors()
    return pd.DataFrame(rows)


@st.cache_data(ttl="5m", show_spinner=False)
def snapshot(index: int) -> dict[str, Any]:
    return traffic_service.network_snapshot(index)


@st.cache_data(ttl="5m", show_spinner=False)
def network_series(start: int, end: int, step: int) -> pd.DataFrame:
    return traffic_service.network_timeseries(start, end, step)


@st.cache_data(ttl="5m", show_spinner=False)
def sensor_series(sensor_id: int, start: int, end: int) -> pd.DataFrame:
    return traffic_service.sensor_timeseries(sensor_id, start, end)


@st.cache_data(ttl="5m", show_spinner=False)
def congestion_counts(start: int, end: int, step: int) -> pd.DataFrame:
    return traffic_service.congestion_counts_series(start, end, step)


@st.cache_data(ttl="5m", show_spinner=False)
def forecast_table(reference_index: int) -> pd.DataFrame:
    return prediction_service.forecast(reference_index=reference_index).as_table()


@st.cache_data(ttl="5m", show_spinner=False)
def forecast_summary(reference_index: int) -> dict[str, Any]:
    result = prediction_service.forecast(reference_index=reference_index)
    return {
        "reference_timestamp": result.reference_timestamp,
        "model_name": result.model_name,
        "sensors": len(result.sensor_ids),
        "congestion": congestion_service.summarize_forecast(result.predictions_mph),
        "horizon_timestamps": result.horizon_timestamps,
    }


@st.cache_data(ttl="5m", show_spinner=False)
def forecast_sensor_detail(reference_index: int, sensor_id: int) -> dict[str, Any]:
    return prediction_service.forecast(
        reference_index=reference_index, sensor_physical_ids=[sensor_id]
    ).for_sensor(sensor_id)


@st.cache_data(ttl="5m", show_spinner=False)
def db_observation_range() -> dict[str, Any]:
    return traffic_service.db_observation_range()


@st.cache_data(ttl="5m", show_spinner=False)
def recent_observations(limit: int) -> pd.DataFrame:
    return pd.DataFrame(traffic_service.recent_db_observations(limit=limit))


@st.cache_data(ttl="5m", show_spinner=False)
def congestion_thresholds() -> dict[str, Any]:
    return congestion_service.threshold_breakdown()


@st.cache_data(ttl="1h", show_spinner=False)
def dataset_report() -> dict[str, Any]:
    return analytics_service.dataset_report()


@st.cache_data(ttl="1h", show_spinner=False)
def database_import_report() -> dict[str, Any]:
    return analytics_service.database_import_report()


# --- Supplementary India (Bangalore) daily data — NOT part of the forecast ---

@st.cache_data(ttl="1h", show_spinner=False)
def india_source_manifest() -> dict[str, Any]:
    return india_service.source_manifest()


@st.cache_data(ttl="1h", show_spinner=False)
def india_daily_summary() -> dict[str, Any]:
    return india_service.daily_summary()


@st.cache_data(ttl="1h", show_spinner=False)
def india_area_summary() -> pd.DataFrame:
    return india_service.area_summary()


@st.cache_data(ttl="1h", show_spinner=False)
def india_road_summary(top_n: int = 15) -> pd.DataFrame:
    return india_service.road_summary(top_n=top_n)


@st.cache_data(ttl="1h", show_spinner=False)
def india_daily_trend(area: str | None = None) -> pd.DataFrame:
    return india_service.daily_trend(area=area)


@st.cache_data(ttl="1h", show_spinner=False)
def india_area_names() -> list[str]:
    return india_service.area_names()


@st.cache_data(ttl="1h", show_spinner=False)
def india_mapped_areas() -> pd.DataFrame:
    """Real CSV aggregates + real OSM coordinates, ready for a map."""
    return india_service.mapped_areas()


@st.cache_data(ttl="1h", show_spinner=False)
def india_coordinate_source() -> dict[str, Any]:
    return india_service.coordinate_source()


def india_daily_data_quality() -> dict[str, Any]:
    return india_service.daily_data_quality()


# --- Separate India NEXT-DAY forecast (never METR-LA +30/+60) -----------------

@st.cache_data(ttl="1h", show_spinner=False)
def india_model_summary() -> dict[str, Any]:
    return india_forecast_service.model_summary()


@st.cache_data(ttl="1h", show_spinner=False)
def india_forecast_table() -> pd.DataFrame:
    return india_forecast_service.next_day_forecast().as_table()


@st.cache_data(ttl="1h", show_spinner=False)
def india_forecast_summary() -> dict[str, Any]:
    return india_forecast_service.next_day_forecast().summary()


@st.cache_data(ttl="1h", show_spinner=False)
def india_forecast_area_detail(area: str) -> dict[str, Any]:
    return india_forecast_service.area_forecast_detail(area)


@st.cache_data(ttl="1h", show_spinner=False)
def india_performance_view() -> dict[str, Any]:
    return india_forecast_service.performance_view()


@st.cache_data(ttl="1h", show_spinner=False)
def india_area_day_aggregates() -> pd.DataFrame:
    return india_service.area_day_aggregates()


@st.cache_data(ttl="5m", show_spinner=False)
def india_db_counts() -> dict[str, int]:
    from database.services import india_observation_count, india_prediction_count

    return {
        "observations": india_observation_count(),
        "predictions": india_prediction_count(),
    }


@st.cache_data(ttl="5m", show_spinner=False)
def india_recent_observations(limit: int = 100) -> pd.DataFrame:
    from database.services import recent_india_observations

    return pd.DataFrame(recent_india_observations(limit=limit))


@st.cache_data(ttl="5m", show_spinner=False)
def india_stored_predictions(limit: int = 100) -> pd.DataFrame:
    from database.services import list_india_predictions

    return pd.DataFrame(list_india_predictions(limit=limit))


@st.cache_data(ttl="1h", show_spinner=False)
def india_import_report() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "results" / "database" / "india_import_report.json"
    return json.loads(path.read_text(encoding="utf-8"))
