"""Compare LSTM against simple baselines on the identical chronological test set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.baseline import horizon_metrics, summarise_model_comparison


def improvement_vs_persistence(summary: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """Per-horizon LSTM improvement over persistence, in percent (positive = better).

    Each horizon is compared with the persistence baseline at the *same* horizon.
    """

    def improvement(horizon: str, metric: str) -> float | None:
        if "lstm" not in summary or "persistence" not in summary:
            return None
        candidate = summary["lstm"][horizon][metric]
        reference = summary["persistence"][horizon][metric]
        if reference == 0:
            return None
        return round((reference - candidate) / reference * 100, 4)

    return {
        horizon: {
            "mae": improvement(horizon, "mae"),
            "rmse": improvement(horizon, "rmse"),
            "mape": improvement(horizon, "mape"),
        }
        for horizon in ("30_min", "60_min")
    }


def compare_predictions(
    y_true_mph: np.ndarray, predictions_by_model: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Compute per-model, per-horizon regression metrics in mph."""
    results = {
        model: horizon_metrics(y_true_mph, predictions) for model, predictions in predictions_by_model.items()
    }
    summary = summarise_model_comparison(results)

    return {
        "metrics": results,
        "summary": summary,
        "lstm_vs_persistence_improvement_pct": improvement_vs_persistence(summary),
        "outperforms_persistence": {
            horizon: summary["lstm"][horizon]["mae"] < summary["persistence"][horizon]["mae"]
            for horizon in ("30_min", "60_min")
        }
        if "lstm" in summary and "persistence" in summary
        else {},
    }


def save_comparison_csv(comparison: dict[str, Any], path: Path) -> pd.DataFrame:
    rows = []
    for model, horizons in comparison["summary"].items():
        for horizon, metrics in horizons.items():
            rows.append({"model": model, "horizon": horizon, **metrics})
    frame = pd.DataFrame(rows).sort_values(["horizon", "model"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
