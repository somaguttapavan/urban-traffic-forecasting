"""Phase 6 tests: backend services used by the Streamlit dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend import analytics_service, congestion_service, prediction_service, traffic_service
from backend.model_loader import get_model_bundle, get_processed_artifacts, model_summary


def test_model_loader_returns_promoted_checkpoint():
    bundle = get_model_bundle()
    assert bundle.config["n_sensors"] == 207
    assert bundle.config["horizons_minutes"] == [30, 60]
    assert bundle.history_steps == 12
    assert bundle.parameter_count == 4_624
    assert bundle.model.training is False
    summary = model_summary()
    assert summary["history_minutes"] == 60
    assert summary["horizons_minutes"] == [30, 60]
    assert get_model_bundle() is bundle  # cached singleton


def test_processed_artifacts_have_expected_shapes():
    artifacts = get_processed_artifacts()
    assert artifacts.features.shape == (34_272, 207, 7)
    assert artifacts.speeds_mph.shape == (34_272, 207)
    assert artifacts.outage_mask.shape == (34_272, 207)
    assert len(artifacts.timestamps) == 34_272
    assert len(artifacts.sensor_ids) == 207


def test_congestion_classification_covers_all_categories():
    assert congestion_service.classify_speed(60.0) == congestion_service.FREE_FLOW
    assert congestion_service.classify_speed(40.0) == congestion_service.MODERATE
    assert congestion_service.classify_speed(25.0) == congestion_service.HEAVY
    assert congestion_service.classify_speed(10.0) == congestion_service.SEVERE
    matrix = np.array([[60.0, 40.0], [25.0, 10.0]])
    labels = congestion_service.classify_matrix(matrix)
    assert labels[0, 0] == congestion_service.FREE_FLOW
    assert labels[1, 1] == congestion_service.SEVERE
    counts = congestion_service.distribution([60, 40, 25, 10, 55])
    assert counts == {
        congestion_service.FREE_FLOW: 2,
        congestion_service.MODERATE: 1,
        congestion_service.HEAVY: 1,
        congestion_service.SEVERE: 1,
    }
    assert set(congestion_service.distribution_percent([60, 40, 25, 10])) == set(
        congestion_service.CATEGORIES
    )


def test_forecast_returns_real_finite_predictions_with_actuals():
    result = prediction_service.forecast()
    assert result.reference_index == prediction_service.default_reference_index()
    assert len(result.sensor_ids) == 207
    assert set(result.predictions_mph) == {30, 60}
    for horizon in (30, 60):
        values = result.predictions_mph[horizon]
        assert values.shape == (207,)
        assert np.isfinite(values).all()
        assert values.min() > 0 and values.max() < 80
        assert len(result.congestion[horizon]) == 207
        assert result.actual_mph[horizon] is not None
        assert result.actual_mph[horizon].shape == (207,)
    frame = result.as_table()
    assert len(frame) == 207
    assert "predicted_speed_30min_mph" in frame.columns
    assert "actual_speed_60min_mph" in frame.columns
    detail = result.for_sensor(result.sensor_ids[0])
    assert detail["sensor_id"] == result.sensor_ids[0]
    assert "predicted_speed_30min" in detail


def test_forecast_works_by_timestamp_and_sensor_filter():
    result_by_index = prediction_service.forecast(reference_index=34_000)
    result_by_time = prediction_service.forecast(
        reference_timestamp=result_by_index.reference_timestamp
    )
    assert result_by_time.reference_index == 34_000
    np.testing.assert_allclose(
        result_by_index.predictions_mph[30], result_by_time.predictions_mph[30]
    )
    subset = prediction_service.forecast(
        reference_index=34_000,
        sensor_physical_ids=result_by_index.sensor_ids[:3],
    )
    assert subset.sensor_ids == result_by_index.sensor_ids[:3]
    assert subset.predictions_mph[30].shape == (3,)


def test_forecast_persists_to_database_and_cleans_up():
    from sqlalchemy import text

    from database.connection import get_engine

    engine = get_engine()
    before = analytics_service.system_status()["database_tables"]["predictions"]
    result = prediction_service.forecast(reference_index=34_100, persist=True)
    ids = result.persisted_prediction_ids
    assert set(ids) == {30, 60}
    assert len(ids[30]) == 207 and len(ids[60]) == 207
    after = analytics_service.system_status()["database_tables"]["predictions"]
    assert after == before + 414
    try:
        with engine.begin() as connection:
            connection.execute(
                text("DELETE FROM traffic_predictions WHERE reference_timestamp = :ts"),
                {"ts": result.reference_timestamp},
            )
    finally:
        pass
    final = analytics_service.system_status()["database_tables"]["predictions"]
    assert final == before


def test_traffic_service_reads_real_sensors_and_timeseries():
    bounds = traffic_service.dataset_bounds()
    assert bounds["steps"] == 34_272
    assert bounds["n_sensors"] == 207
    assert bounds["sampling_interval_minutes"] == 5
    index = traffic_service.timestamp_to_index("2012-06-27 23:00:00")
    assert traffic_service.index_to_timestamp(index) == "2012-06-27 23:00:00"
    snapshot = traffic_service.network_snapshot(index)
    assert len(snapshot["speeds_mph"]) == 207
    assert snapshot["mean_speed_mph"] > 0
    series = traffic_service.sensor_timeseries(716_328, start_index=34_000, end_index=34_050)
    assert len(series) == 50
    assert set(series.columns) == {"timestamp", "speed_mph", "is_imputed"}
    assert np.isfinite(series["speed_mph"]).all()
    network = traffic_service.network_timeseries(start_index=34_000, end_index=34_060, step=6)
    assert len(network) == 10
    assert set(network.columns) == {
        "timestamp", "mean_speed_mph", "median_speed_mph", "congested_sensor_count"
    }
    assert len(traffic_service.list_db_sensors()) == 207
    assert traffic_service.db_observation_range()["observation_count"] == 1_182_384


def test_analytics_service_reads_measured_artifacts():
    headline = analytics_service.headline_metrics()
    assert headline["dataset"].startswith("METR-LA")
    assert headline["test_windows"] == 6_832
    assert 0 < headline["lstm_60min_r2"] < 1
    assert headline["lstm_beats_persistence_on_30min_mae"] is False
    assert headline["lstm_beats_persistence_on_60min_mae"] is True
    table = analytics_service.comparison_table()
    assert isinstance(table, pd.DataFrame)
    assert len(table) == 9
    quality = analytics_service.data_quality_view()
    assert quality["dataset"] == "METR-LA"
    assert quality["imputation"]["outage_percentage"] == 8.1094
    status = analytics_service.system_status()
    assert status["database_tables"]["sensors"] == 207
    assert status["database_tables"]["observations"] == 1_182_384
    view = analytics_service.model_performance_view()
    assert "comparison" in view and "db_training_history" in view
    assert view["db_training_history"][0]["test_mae"] > 0


def test_invalid_reference_is_rejected():
    with pytest.raises(ValueError):
        prediction_service.forecast(reference_index=2)
    with pytest.raises(ValueError):
        prediction_service.forecast(reference_index=-1)
