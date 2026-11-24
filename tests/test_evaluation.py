"""Phase 4 tests: test-set evaluation artifacts and checkpoint promotion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.lstm_model import build_model_from_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL = PROJECT_ROOT / "results" / "evaluation"
PRODUCTION = PROJECT_ROOT / "models" / "trained"


def test_evaluation_metrics_exist_and_are_real():
    path = EVAL / "metrics.json"
    assert path.exists(), "Run `python -m evaluation.evaluate_model` after training"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    assert metrics["dataset"].startswith("METR-LA")
    assert metrics["split"].startswith("test")
    assert metrics["test_windows"] == 6_832
    assert metrics["sensors"] == 207
    comparison = metrics["comparison"]["summary"]
    assert {"persistence", "historical_average", "lstm"} <= set(comparison)
    for model in ("persistence", "lstm"):
        for horizon in ("30_min", "60_min"):
            values = comparison[model][horizon]
            assert np.isfinite(values["mae"]) and values["mae"] > 0
            assert np.isfinite(values["rmse"]) and values["rmse"] > 0
            assert np.isfinite(values["r2"])


def test_model_comparison_csv_has_all_models_and_horizons():
    path = EVAL / "model_comparison.csv"
    assert path.exists()
    frame = pd.read_csv(path)
    assert set(frame.columns) >= {"model", "horizon", "mae", "rmse", "mape", "r2"}
    assert len(frame) == 9  # 3 models x (30 min, 60 min, overall)
    assert set(frame["model"]) == {"persistence", "historical_average", "lstm"}
    assert set(frame["horizon"]) == {"30_min", "60_min", "overall"}


def test_all_evaluation_charts_were_generated():
    metrics = json.loads((EVAL / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["charts"]) == 8
    for filename in metrics["charts"].values():
        path = EVAL / filename
        assert path.exists() and path.stat().st_size > 1_000


def test_production_checkpoint_was_promoted_and_loads():
    for name in ("lstm_traffic_forecaster.pth", "scaler.pkl", "model_config.json"):
        assert (PRODUCTION / name).exists(), f"missing production artifact: {name}"
    config = json.loads((PRODUCTION / "model_config.json").read_text(encoding="utf-8"))
    assert config["n_sensors"] == 207
    assert config["horizons_minutes"] == [30, 60]
    metrics = json.loads((EVAL / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["promotion"]["production_checkpoint_written"] is True

    payload = torch.load(
        PRODUCTION / "lstm_traffic_forecaster.pth", map_location="cpu", weights_only=False
    )
    model = build_model_from_config(config)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 12, 207, 7))
    assert tuple(output.shape) == (2, 207, 2)
    assert torch.isfinite(output).all()


def test_training_report_contains_measured_results():
    path = PROJECT_ROOT / "MODEL_TRAINING_REPORT.md"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    for token in ("Best validation MSE", "Test metrics", "persistence", "+30 min", "+60 min"):
        assert token in text
