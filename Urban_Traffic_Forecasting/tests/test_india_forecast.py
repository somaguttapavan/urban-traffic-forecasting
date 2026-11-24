"""India feature parity: real next-day model, honest metrics, isolated storage."""

from __future__ import annotations

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import torch
from sqlalchemy import text

from backend import india_forecast_service, india_service
from backend.config import PROJECT_ROOT
from database.connection import get_engine
from database.services import (
    india_observation_count,
    india_prediction_count,
    list_india_predictions,
    observation_count,
    sensor_count,
)
from models import india_model

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
EVALUATION_DIR = PROJECT_ROOT / "results" / "india_evaluation"


def _metrics() -> dict:
    return json.loads((EVALUATION_DIR / "metrics.json").read_text(encoding="utf-8"))


def _config() -> dict:
    return json.loads((MODEL_DIR / "india_model_config.json").read_text(encoding="utf-8"))


def test_india_model_artifacts_exist_and_load():
    assert (MODEL_DIR / "india_forecaster.pth").is_file()
    assert (MODEL_DIR / "india_model_config.json").is_file()
    bundle = india_forecast_service.get_model_bundle()
    assert isinstance(bundle.model, india_model.IndiaNextDayMLP)
    assert bundle.parameter_count == 817
    assert bundle.config["model_name"] == india_model.MODEL_NAME


def test_checkpoint_state_dict_matches_config_architecture():
    config = _config()
    payload = torch.load(
        MODEL_DIR / "india_forecaster.pth", map_location="cpu", weights_only=False
    )
    model = india_model.build_model_from_config(payload["config"])
    model.load_state_dict(payload["model_state_dict"])
    assert payload["config"] == config
    assert india_model.parameter_count(model) == 817


def test_config_tracks_the_real_csv_bytes():
    config = _config()
    csv = india_service.CSV_PATH
    assert config["source_csv_sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()
    assert config["min_history"] == india_model.MIN_HISTORY
    assert config["feature_names"] == list(india_model.FEATURE_NAMES)
    assert config["target_standardized"] is True


def test_metrics_are_measured_on_a_held_out_test_set():
    metrics = _metrics()
    assert metrics["n_samples"] == 5939
    assert metrics["n_train"] == 4148
    assert metrics["n_test"] > 0
    assert metrics["n_test"] + metrics["n_validation"] + metrics["n_train"] == metrics["n_samples"]
    assert metrics["splits"]["train"][0] < metrics["splits"]["test"][0]
    assert metrics["n_areas"] == 8


def test_metrics_include_real_baselines_and_consistent_flag():
    metrics = _metrics()
    summary = metrics["comparison"]["summary"]
    assert set(summary) == {"IndiaNextDayMLP", "persistence", "seasonal_lag7", "historical_mean"}
    for values in summary.values():
        assert values["mae"] > 0
        assert values["rmse"] > 0
        assert np.isfinite(values["r2"])
    best = metrics["comparison"]["best_baseline_by_mae"]
    assert best in {"persistence", "seasonal_lag7", "historical_mean"}
    assert metrics["comparison"]["model_beats_best_baseline_on_mae"] == (
        summary["IndiaNextDayMLP"]["mae"] < summary[best]["mae"]
    )


def test_evaluation_csv_and_predictions_are_real():
    comparison = pd.read_csv(EVALUATION_DIR / "model_comparison.csv")
    assert len(comparison) == 4
    assert set(comparison["model"]) == {
        "IndiaNextDayMLP", "persistence", "seasonal_lag7", "historical_mean"
    }
    predictions = pd.read_csv(EVALUATION_DIR / "test_predictions.csv")
    assert len(predictions) == _metrics()["n_test"]
    assert predictions["actual_speed"].notna().all()
    assert predictions["prediction_IndiaNextDayMLP"].notna().all()
    assert predictions["actual_speed"].between(0, 120).all()


def test_near_zero_autocorrelation_is_disclosed():
    metrics = _metrics()
    assert abs(metrics["autocorrelation"]["global_lag1"]) < 0.2
    assert abs(metrics["autocorrelation"]["global_lag7"]) < 0.2
    assert "real dataset" in metrics["autocorrelation"]["note"].lower()


def test_next_day_forecast_returns_eight_real_areas():
    result = india_forecast_service.next_day_forecast()
    table = result.as_table()
    assert len(table) == 8
    assert set(table["area"]) == set(india_service.area_names())
    assert table["predicted_speed"].between(0, 120).all()
    assert np.isfinite(table["predicted_speed"]).all()
    assert result.model_name == india_model.MODEL_NAME
    assert result.horizon.startswith("next recorded day")
    assert "NOT +30/+60" in result.horizon


def test_forecast_target_is_the_day_after_the_real_csv():
    result = india_forecast_service.next_day_forecast()
    last = pd.Timestamp(india_service.area_day_aggregates()["date"].max())
    assert result.target_date == (last + pd.Timedelta(days=1)).date().isoformat()
    assert "NOT a +30/+60-minute forecast" in _metrics()["horizon"]


def test_model_summary_is_honest_about_horizon_and_artifacts():
    summary = india_forecast_service.model_summary()
    assert summary["model_name"] == india_model.MODEL_NAME
    assert summary["horizon"] == "next recorded day (daily data; NOT +30/+60 minutes)"
    assert summary["checkpoint"] == "india_forecaster.pth"
    assert summary["source_csv_sha256"] == _config()["source_csv_sha256"]


def test_india_forecast_is_isolated_from_metr_la_pipeline():
    for name in ("prediction_service.py", "traffic_service.py", "congestion_service.py"):
        source = (PROJECT_ROOT / "backend" / name).read_text(encoding="utf-8")
        assert "india_forecast_service" not in source
        assert "india_model" not in source
    la_training_files = (
        PROJECT_ROOT / "training" / "train_lstm.py",
        PROJECT_ROOT / "evaluation" / "evaluate_model.py",
    )
    for path in la_training_files:
        source = path.read_text(encoding="utf-8")
        assert "india_forecast_service" not in source
        assert "india_service" not in source
    service = (PROJECT_ROOT / "backend" / "india_forecast_service.py").read_text(encoding="utf-8")
    assert "from backend import prediction_service" not in service


def test_india_storage_is_separate_and_metr_la_untouched():
    assert india_observation_count() == 6051
    assert sensor_count() == 207
    assert observation_count() == 1_182_384
    inspector = get_engine()
    with inspector.connect() as connection:
        tables = set(connection.execute(text("SELECT tablename FROM pg_tables WHERE schemaname='public'")).scalars())
    assert {"india_daily_observations", "india_next_day_predictions"} <= tables


def test_india_prediction_insert_is_idempotent_and_cleaned():
    from database.services import insert_india_prediction

    target = date(2099, 1, 2)
    before = india_prediction_count()
    first = insert_india_prediction("pytest_area", target, 40.0, 70.0, "Heavy (70-84)", "pytest_model")
    second = insert_india_prediction("pytest_area", target, 41.0, 71.0, "Heavy (70-84)", "pytest_model")
    assert first is not None and second is None
    assert india_prediction_count() == before + 1
    try:
        rows = list_india_predictions(limit=500)
        assert any(row["area"] == "pytest_area" for row in rows)
    finally:
        with get_engine().begin() as connection:
            connection.execute(
                text("DELETE FROM india_next_day_predictions WHERE area = 'pytest_area'")
            )
    assert india_prediction_count() == before


def test_import_report_matches_the_real_csv():
    report = json.loads(
        (PROJECT_ROOT / "results" / "database" / "india_import_report.json").read_text("utf-8")
    )
    assert report["raw_rows"] == 8936
    assert report["area_day_rows_read"] == 6051
    assert report["india_observation_count"] == 6051
    assert report["source_sha256"] == _config()["source_csv_sha256"]
    assert "METR-LA tables" in report["note"]


def test_all_india_feature_pages_are_registered_after_overview():
    app = (PROJECT_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    india_pages = [
        "9_india_daily.py", "10_india_forecast.py", "11_india_observations.py",
        "12_india_congestion.py", "13_india_model_performance.py",
        "14_india_data_quality.py", "15_india_database.py",
    ]
    for name in india_pages:
        assert name in app
        assert (PROJECT_ROOT / "app_pages" / name).is_file()
    positions = [app.index(name) for name in india_pages]
    assert positions == sorted(positions)
    assert positions[0] < app.index("1_overview.py")


def test_data_access_exposes_every_india_feature():
    source = (PROJECT_ROOT / "frontend" / "data_access.py").read_text(encoding="utf-8")
    for name in (
        "india_forecast_table", "india_forecast_summary", "india_forecast_area_detail",
        "india_performance_view", "india_daily_data_quality", "india_db_counts",
        "india_recent_observations", "india_stored_predictions", "india_import_report",
    ):
        assert f"def {name}(" in source
