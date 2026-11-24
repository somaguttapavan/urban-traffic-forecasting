"""Aggregate measured metrics, data-quality facts and system status.

Every number returned here is read from an artifact produced in earlier phases
(evaluation JSON/CSV, preprocessing report, PostgreSQL). Nothing is estimated
or generated for display.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import PROJECT_ROOT, SETTINGS
from backend.model_loader import model_summary
from database.services import observation_count, prediction_count, sensor_count, training_history


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Expected artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def evaluation_metrics() -> dict[str, Any]:
    return _read_json(PROJECT_ROOT / "results" / "evaluation" / "metrics.json")


def comparison_table() -> pd.DataFrame:
    path = PROJECT_ROOT / "results" / "evaluation" / "model_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Expected artifact missing: {path}")
    return pd.read_csv(path)


def data_quality_report() -> dict[str, Any]:
    return _read_json(SETTINGS.processed_data_dir / "preprocessing_report.json")


def dataset_report() -> dict[str, Any]:
    return _read_json(PROJECT_ROOT / "data" / "external" / "dataset_inspection.json")


def database_import_report() -> dict[str, Any]:
    return _read_json(PROJECT_ROOT / "results" / "database_import_report.json")


def headline_metrics() -> dict[str, Any]:
    """Concise, honest headline numbers for the dashboard home page."""
    metrics = evaluation_metrics()
    summary = metrics["comparison"]["summary"]
    return {
        "dataset": metrics["dataset"],
        "test_windows": metrics["test_windows"],
        "sensors": metrics["sensors"],
        "best_epoch": metrics["training"]["best_epoch"],
        "best_val_mse": metrics["training"]["best_val_mse"],
        "lstm_30min_mae": summary["lstm"]["30_min"]["mae"],
        "lstm_30min_rmse": summary["lstm"]["30_min"]["rmse"],
        "lstm_30min_r2": summary["lstm"]["30_min"]["r2"],
        "lstm_60min_mae": summary["lstm"]["60_min"]["mae"],
        "lstm_60min_rmse": summary["lstm"]["60_min"]["rmse"],
        "lstm_60min_r2": summary["lstm"]["60_min"]["r2"],
        "persistence_30min_mae": summary["persistence"]["30_min"]["mae"],
        "persistence_60min_mae": summary["persistence"]["60_min"]["mae"],
        "lstm_beats_persistence_on_30min_mae": (
            summary["lstm"]["30_min"]["mae"] < summary["persistence"]["30_min"]["mae"]
        ),
        "lstm_beats_persistence_on_60min_mae": (
            summary["lstm"]["60_min"]["mae"] < summary["persistence"]["60_min"]["mae"]
        ),
    }


def model_performance_view() -> dict[str, Any]:
    """Everything the model-performance page needs in one call."""
    metrics = evaluation_metrics()
    return {
        "headline": headline_metrics(),
        "comparison": metrics["comparison"]["summary"],
        "improvement": metrics["comparison"]["lstm_vs_persistence_improvement_pct"],
        "model": model_summary(),
        "training": metrics["training"],
        "charts": metrics["charts"],
        "db_training_history": training_history(),
    }


def data_quality_view() -> dict[str, Any]:
    quality = data_quality_report()
    inspection = dataset_report()
    return {
        "dataset": quality["dataset_name"],
        "source": quality["source"],
        "timeline": quality["timeline"],
        "sensors": quality["sensors"],
        "split_ranges": quality["split_ranges"],
        "splits": inspection["splits"],
        "imputation": {
            key: value
            for key, value in quality["imputation"].items()
            if key != "train_median_speed_mph"
        },
        "scaler": quality["scaler"],
        "sensor_graph": inspection["sensor_graph"],
    }


def system_status() -> dict[str, Any]:
    from database.connection import database_url_summary

    return {
        "database": database_url_summary(),
        "database_tables": {
            "sensors": sensor_count(),
            "observations": observation_count(),
            "predictions": prediction_count(),
        },
        "model": model_summary(),
        "data_bounds": data_quality_report()["timeline"],
        "congestion_thresholds": SETTINGS.congestion_thresholds,
    }
