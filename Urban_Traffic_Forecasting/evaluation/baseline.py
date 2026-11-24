"""Simple, honest forecasting baselines and shared regression metrics.

Baselines operate on the same chronological reference windows as the LSTM.
Persistence simply repeats the last observed speed for both horizons; it is a
genuine competitor, not a dummy that yields fabricated accuracy.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def persistence_predictions(
    features: np.ndarray, reference_indices: np.ndarray, horizon_channels: int = 2
) -> np.ndarray:
    """Repeat the last observed normalised speed at t for every future horizon."""
    latest = np.asarray(features[reference_indices, :, 0], dtype=np.float32)
    return np.repeat(latest[:, :, None], horizon_channels, axis=2)


def historical_average_predictions(
    training_speeds: np.ndarray, reference_indices: np.ndarray, horizon_channels: int = 2
) -> np.ndarray:
    """Per-sensor mean speed estimated from the training period only."""
    means = np.nanmean(training_speeds, axis=0).astype(np.float32)
    shape = (len(reference_indices), training_speeds.shape[1], horizon_channels)
    return np.broadcast_to(means[None, :, None], shape).copy()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, MAPE (with zero handling) and R². Inputs in mph."""
    truth = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != prediction.shape:
        raise ValueError(f"Shape mismatch: {truth.shape} vs {prediction.shape}")

    error = prediction - truth
    nonzero = np.abs(truth) > 1e-6
    mape = float(np.mean(np.abs(error[nonzero] / truth[nonzero])) * 100) if nonzero.any() else float("nan")
    total_variance = float(np.sum((truth - truth.mean()) ** 2))
    r2 = 1.0 - float(np.sum(error**2)) / total_variance if total_variance > 0 else float("nan")

    return {
        "mae": round(float(np.mean(np.abs(error))), 6),
        "rmse": round(float(np.sqrt(np.mean(error**2))), 6),
        "mape": round(mape, 6),
        "r2": round(r2, 6),
        "n": int(truth.size),
        "n_mape": int(nonzero.sum()),
    }


def horizon_metrics(y_true_mph: np.ndarray, y_pred_mph: np.ndarray) -> dict[str, dict[str, float]]:
    """Metrics for +30 min (channel 0) and +60 min (channel 1) separately."""
    return {
        "30_min": regression_metrics(y_true_mph[:, :, 0], y_pred_mph[:, :, 0]),
        "60_min": regression_metrics(y_true_mph[:, :, 1], y_pred_mph[:, :, 1]),
        "overall": regression_metrics(y_true_mph, y_pred_mph),
    }


def summarise_model_comparison(
    results: dict[str, dict[str, dict[str, float]]]
) -> dict[str, Any]:
    """Compact table-friendly view of model x horizon x metric."""
    return {
        model: {
            horizon: {key: values[key] for key in ("mae", "rmse", "mape", "r2")}
            for horizon, values in horizons.items()
        }
        for model, horizons in results.items()
    }
