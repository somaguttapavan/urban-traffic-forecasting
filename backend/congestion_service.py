"""Speed-to-congestion classification derived from real METR-LA speeds.

METR-LA reports speed only (no volume/occupancy), so congestion categories are
illustrative thresholds on predicted/observed mph. They are loaded from .env and
are explicitly documented as configurable, never as an official classification.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import numpy as np

from backend.config import SETTINGS

FREE_FLOW = "free_flow"
MODERATE = "moderate"
HEAVY = "heavy"
SEVERE = "severe"
CATEGORIES = (FREE_FLOW, MODERATE, HEAVY, SEVERE)

CATEGORY_COLORS = {
    FREE_FLOW: "#2ca02c",
    MODERATE: "#ffbf00",
    HEAVY: "#ff7f0e",
    SEVERE: "#d62728",
}

CATEGORY_LABELS = {
    FREE_FLOW: "Free flow",
    MODERATE: "Moderate",
    HEAVY: "Heavy",
    SEVERE: "Severe",
}


def threshold_breakdown() -> dict[str, Any]:
    thresholds = SETTINGS.congestion_thresholds
    return {
        "source": "configurable .env thresholds; METR-LA has no official congestion labels",
        "free_flow": f">= {thresholds['free_flow_min_mph']:.0f} mph",
        "moderate": f"{thresholds['moderate_min_mph']:.0f}–{thresholds['free_flow_min_mph']:.0f} mph",
        "heavy": f"{thresholds['heavy_min_mph']:.0f}–{thresholds['moderate_min_mph']:.0f} mph",
        "severe": f"< {thresholds['heavy_min_mph']:.0f} mph",
        "colors": CATEGORY_COLORS,
    }


def classify_speed(speed_mph: float) -> str:
    """Return a congestion category for one real or predicted speed value."""
    if speed_mph is None or not np.isfinite(speed_mph):
        raise ValueError("Speed must be a finite mph value")
    if speed_mph >= SETTINGS.free_flow_min_mph:
        return FREE_FLOW
    if speed_mph >= SETTINGS.moderate_min_mph:
        return MODERATE
    if speed_mph >= SETTINGS.heavy_min_mph:
        return HEAVY
    return SEVERE


def classify_speeds(speeds_mph: Iterable[float]) -> list[str]:
    return [classify_speed(float(value)) for value in speeds_mph]


def classify_matrix(speeds_mph: np.ndarray) -> np.ndarray:
    """Vectorised classification for a 1-D, 2-D or 3-D array of mph values."""
    values = np.asarray(speeds_mph, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Speed matrix contains non-finite values")
    result = np.full(values.shape, SEVERE, dtype=object)
    result[values >= SETTINGS.heavy_min_mph] = HEAVY
    result[values >= SETTINGS.moderate_min_mph] = MODERATE
    result[values >= SETTINGS.free_flow_min_mph] = FREE_FLOW
    return result


def distribution(speeds_mph: Iterable[float]) -> dict[str, int]:
    """Count sensors/values in each congestion category."""
    counts = Counter(classify_speeds(speeds_mph))
    return {category: int(counts.get(category, 0)) for category in CATEGORIES}


def distribution_percent(speeds_mph: Iterable[float]) -> dict[str, float]:
    counts = distribution(speeds_mph)
    total = sum(counts.values())
    if total == 0:
        return {category: 0.0 for category in CATEGORIES}
    return {category: round(100 * value / total, 2) for category, value in counts.items()}


def summarize_forecast(predictions_by_horizon: dict[int, np.ndarray]) -> dict[str, Any]:
    """Summarise congestion for a per-horizon prediction mapping.

    Each value is a (n_sensors,) mph array. The output is plain data suitable
    for a dashboard metric card or JSON response.
    """
    summary: dict[str, Any] = {}
    for horizon, speeds in predictions_by_horizon.items():
        values = np.asarray(speeds, dtype=np.float64).ravel()
        counts = distribution(values)
        summary[str(horizon)] = {
            "mean_speed_mph": round(float(values.mean()), 2),
            "min_speed_mph": round(float(values.min()), 2),
            "max_speed_mph": round(float(values.max()), 2),
            "counts": counts,
            "percentages": distribution_percent(values),
            "dominant_category": max(counts, key=counts.get),
        }
    return summary
