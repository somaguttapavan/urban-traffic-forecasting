"""Serve the separate, real India NEXT-DAY forecast and its measured metrics.

This module is intentionally isolated from ``prediction_service`` (METR-LA).
It loads the India MLP artifacts trained by ``training.train_india_forecaster``
and produces a mean-speed prediction for each area's next recorded day from the
real daily CSV. No +30/+60-minute claim is made anywhere here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from backend import india_service
from backend.config import PROJECT_ROOT
from models import india_model

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
EVALUATION_DIR = PROJECT_ROOT / "results" / "india_evaluation"
CHECKPOINT_PATH = MODEL_DIR / "india_forecaster.pth"
CONFIG_PATH = MODEL_DIR / "india_model_config.json"
METRICS_PATH = EVALUATION_DIR / "metrics.json"
COMPARISON_PATH = EVALUATION_DIR / "model_comparison.csv"
TEST_PREDICTIONS_PATH = EVALUATION_DIR / "test_predictions.csv"
TRAINING_HISTORY_PATH = EVALUATION_DIR / "training_history.json"


@dataclass(frozen=True)
class IndiaModelBundle:
    model: torch.nn.Module
    config: dict[str, Any]
    checkpoint_path: Path
    parameter_count: int


@lru_cache(maxsize=1)
def get_model_bundle() -> IndiaModelBundle:
    """Load the trained India MLP, config and scaler-free feature statistics."""
    for path in (CHECKPOINT_PATH, CONFIG_PATH):
        if not path.exists():
            raise FileNotFoundError(f"India forecast artifact missing: {path}")
    payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model = india_model.build_model_from_config(config)
    model.load_state_dict(payload["model_state_dict"])
    model.to("cpu").eval()
    return IndiaModelBundle(
        model=model,
        config=config,
        checkpoint_path=CHECKPOINT_PATH,
        parameter_count=india_model.parameter_count(model),
    )


def clear_caches() -> None:
    get_model_bundle.cache_clear()


def model_summary() -> dict[str, Any]:
    bundle = get_model_bundle()
    config = bundle.config
    return {
        "model_name": config["model_name"],
        "parameter_count": bundle.parameter_count,
        "architecture": f"MLP {config['n_features']}->{config['hidden_dim']}->{config['hidden_dim']}->1",
        "horizon": config["horizon"],
        "target": config["target_name"],
        "feature_names": list(india_model.FEATURE_NAMES),
        "minimum_history_days": config["min_history"],
        "target_standardized": config["target_standardized"],
        "seed": config["seed"],
        "epochs": config["epochs"],
        "best_epoch": int(payload_epoch(bundle)),
        "checkpoint": CHECKPOINT_PATH.name,
        "trained_at_utc": config["trained_at_utc"],
        "source_csv_sha256": config["source_csv_sha256"],
    }


def payload_epoch(bundle: IndiaModelBundle) -> int:
    payload = torch.load(bundle.checkpoint_path, map_location="cpu", weights_only=False)
    return int(payload["epoch"])


@dataclass(frozen=True)
class IndiaForecastResult:
    target_date: str
    model_name: str
    horizon: str
    rows: list[dict[str, Any]]

    def as_table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> dict[str, Any]:
        table = self.as_table()
        bands = table["congestion_band"].value_counts()
        return {
            "target_date": self.target_date,
            "model_name": self.model_name,
            "horizon": self.horizon,
            "areas": int(len(table)),
            "mean_predicted_speed": round(float(table["predicted_speed"].mean()), 3),
            "min_predicted_speed": round(float(table["predicted_speed"].min()), 3),
            "max_predicted_speed": round(float(table["predicted_speed"].max()), 3),
            "mean_predicted_congestion": round(float(table["predicted_congestion_index"].mean()), 2),
            "dominant_band": str(bands.idxmax()) if not bands.empty else "n/a",
            "history_through": (
                str(table["last_observed_date"].max()) if not table.empty else "n/a"
            ),
        }


def _predict_speeds(history: pd.DataFrame, bundle: IndiaModelBundle) -> np.ndarray:
    if history.empty:
        raise ValueError("No real India history is available for a forecast")
    features = india_model.prepare_features(history, bundle.config)
    with torch.no_grad():
        scaled = bundle.model(torch.tensor(features, dtype=torch.float32)).numpy().ravel()
    mean = float(bundle.config["target_mean"])
    std = float(bundle.config["target_std"])
    return scaled * std + mean


def next_day_forecast(target_date: str | pd.Timestamp | None = None) -> IndiaForecastResult:
    """Predict next-recorded-day mean speed for every area with real history.

    ``target_date`` defaults to the day after the last real CSV date. The model
    consumes each area's last 14 real daily speeds and the target day-of-week.
    """
    bundle = get_model_bundle()
    requested = pd.Timestamp(target_date) if target_date is not None else None
    history = india_service.latest_area_history(requested)
    predictions = _predict_speeds(history, bundle)
    fit = bundle.config["congestion_fit"]
    rows: list[dict[str, Any]] = []
    for (_, record), prediction in zip(history.iterrows(), predictions):
        speed = float(prediction)
        congestion = float(np.clip(fit["slope"] * speed + fit["intercept"], 0.0, 100.0))
        _, band = india_service.congestion_band(congestion)
        rows.append(
            {
                "area": str(record["area"]),
                "target_date": pd.Timestamp(record["target_date"]).date().isoformat(),
                "last_observed_date": pd.Timestamp(record["last_observed_date"]).date().isoformat(),
                "history_days": int(record["history_days"]),
                "lag1": round(float(record["lag1"]), 3),
                "predicted_speed": round(speed, 3),
                "predicted_congestion_index": round(congestion, 2),
                "congestion_band": band,
                "recent_mean_congestion": round(float(record["mean_congestion_index"]), 2),
            }
        )
    target = history["target_date"].iloc[0] if not history.empty else requested
    return IndiaForecastResult(
        target_date=pd.Timestamp(target).date().isoformat(),
        model_name=bundle.config["model_name"],
        horizon=bundle.config["horizon"],
        rows=rows,
    )


def area_forecast_detail(area: str, target_date: str | pd.Timestamp | None = None) -> dict[str, Any]:
    """One area's real recent history plus its next-day prediction."""
    result = next_day_forecast(target_date)
    row = next((item for item in result.rows if item["area"] == area), None)
    if row is None:
        raise ValueError(f"No India forecast is available for area: {area}")
    aggregate = india_service.area_day_aggregates()
    history = (
        aggregate[aggregate["area"] == area]
        .tail(14)
        .assign(date=lambda frame: frame["date"].dt.strftime("%Y-%m-%d"))
        .loc[:, ["date", "mean_speed_mph", "mean_congestion_index"]]
        .rename(columns={"mean_speed_mph": "mean_speed", "mean_congestion_index": "congestion_index"})
        .round({"mean_speed": 3, "congestion_index": 2})
        .reset_index(drop=True)
    )
    return {
        "area": area,
        "target_date": row["target_date"],
        "last_observed_date": row["last_observed_date"],
        "prediction": row,
        "history": history,
    }


def performance_view() -> dict[str, Any]:
    """Everything the India model-performance page needs, read from artifacts."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"India metrics artifact missing: {METRICS_PATH}")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    history = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
    return {
        "metrics": metrics,
        "model": model_summary(),
        "comparison": pd.read_csv(COMPARISON_PATH),
        "training_history": history,
        "test_predictions": pd.read_csv(TEST_PREDICTIONS_PATH),
        "per_area": metrics["per_area"],
    }


def data_quality_facts() -> dict[str, Any]:
    """Real measured CSV facts, augmented with honest autocorrelation findings."""
    return india_service.daily_data_quality()


def persist_forecast(result: IndiaForecastResult) -> dict[str, int]:
    """Save this forecast to the separate India table; never to METR-LA tables."""
    from datetime import date as date_type

    from database.services import insert_india_prediction

    target = date_type.fromisoformat(result.target_date)
    ids: list[int] = []
    skipped = 0
    for row in result.rows:
        prediction_id = insert_india_prediction(
            area=row["area"],
            target_date=target,
            predicted_speed_mph=row["predicted_speed"],
            predicted_congestion_index=row["predicted_congestion_index"],
            congestion_band=row["congestion_band"],
            model_name=result.model_name,
        )
        if prediction_id is None:
            skipped += 1
        else:
            ids.append(int(prediction_id))
    return {"inserted": len(ids), "skipped": skipped}
