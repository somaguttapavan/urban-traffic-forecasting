"""India (Bangalore) daily traffic data — real Kaggle data only.

This module reads the verified, user-supplied Bangalore dataset from
``data/raw/india/``. It is deliberately isolated from the METR-LA pipeline:
nothing here feeds the LSTM, the METR-LA PostgreSQL observations, or any
METR-LA model metric. A separate, clearly labelled next-day India model is
trained in ``training/train_india_forecaster.py`` and served by
``backend/india_forecast_service.py``.

The source is DAILY (one row per road per day), so this service supports
daily-level exploration only. It must never be presented as a 30/60-minute
forecast. Full provenance and limitations are in INDIA_DATASETS_EVALUATION.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.config import PROJECT_ROOT

INDIA_DIR = PROJECT_ROOT / "data" / "raw" / "india"
CSV_PATH = INDIA_DIR / "Banglore_traffic_Dataset.csv"
MANIFEST_PATH = INDIA_DIR / "india_dataset_manifest.json"
COORDINATES_PATH = INDIA_DIR / "india_area_coordinates.json"

# Display bands for the real 0-100 Congestion Level supplied by the CSV.
# These are explicitly presentation bands, not an official classification.
CONGESTION_BANDS = (
    (85.0, "#d62728", "Severe (>=85)"),
    (70.0, "#ff7f0e", "Heavy (70-84)"),
    (55.0, "#ffbf00", "Moderate (55-69)"),
    (0.0, "#2ca02c", "Free flow (<55)"),
)


def congestion_band(value: float) -> tuple[str, str]:
    """Presentation band for the CSV's real 0-100 Congestion Level."""
    for cutoff, color, label in CONGESTION_BANDS:
        if value >= cutoff:
            return color, label
    return CONGESTION_BANDS[-1][1], CONGESTION_BANDS[-1][2]


def _congestion_color(value: float) -> tuple[str, str]:
    """Backwards-compatible alias used by ``mapped_areas``."""
    return congestion_band(value)


def source_manifest() -> dict[str, Any]:
    """Return the provenance record for the real India dataset."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"India dataset manifest missing: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def load_daily_data() -> pd.DataFrame:
    """Load all real rows, with a parsed Date column. No values are generated."""
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"India dataset CSV missing: {CSV_PATH}")
    frame = pd.read_csv(CSV_PATH, parse_dates=["Date"])
    expected_columns = {
        "Date", "Area Name", "Road/Intersection Name", "Average Speed", "Congestion Level"
    }
    missing = expected_columns - set(frame.columns)
    if missing:
        raise ValueError(f"India dataset is missing expected columns: {sorted(missing)}")
    return frame


def daily_summary() -> dict[str, Any]:
    """Honest descriptive facts measured directly from the real CSV."""
    frame = load_daily_data()
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "first_date": frame["Date"].min().date().isoformat(),
        "last_date": frame["Date"].max().date().isoformat(),
        "n_days": int(frame["Date"].nunique()),
        "n_areas": int(frame["Area Name"].nunique()),
        "n_roads": int(frame["Road/Intersection Name"].nunique()),
        "mean_speed": float(frame["Average Speed"].mean()),
        "median_speed": float(frame["Average Speed"].median()),
        "min_speed": float(frame["Average Speed"].min()),
        "max_speed": float(frame["Average Speed"].max()),
        "mean_congestion": float(frame["Congestion Level"].mean()),
        "resolution": "daily (one row per road per day; no time-of-day field)",
        "forecast_eligible": False,
    }


def area_summary() -> pd.DataFrame:
    """Mean speed and congestion by area, measured from the real rows."""
    frame = load_daily_data()
    return (
        frame.groupby("Area Name", as_index=False)
        .agg(
            observations=("Average Speed", "size"),
            mean_speed_mph=("Average Speed", "mean"),
            mean_congestion_index=("Congestion Level", "mean"),
        )
        .sort_values("mean_speed_mph", ascending=False)
        .reset_index(drop=True)
    )


def road_summary(top_n: int = 15) -> pd.DataFrame:
    """Mean speed and congestion by road/intersection."""
    frame = load_daily_data()
    return (
        frame.groupby("Road/Intersection Name", as_index=False)
        .agg(
            observations=("Average Speed", "size"),
            mean_speed_mph=("Average Speed", "mean"),
            mean_congestion_index=("Congestion Level", "mean"),
        )
        .sort_values("mean_speed_mph", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def daily_trend(area: str | None = None) -> pd.DataFrame:
    """Daily mean speed and congestion. Pass an area to filter to one area."""
    frame = load_daily_data()
    if area is not None and area != "All areas":
        frame = frame[frame["Area Name"] == area]
    return (
        frame.groupby("Date", as_index=False)
        .agg(
            mean_speed_mph=("Average Speed", "mean"),
            mean_congestion_index=("Congestion Level", "mean"),
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )


def area_names() -> list[str]:
    return sorted(load_daily_data()["Area Name"].dropna().unique().tolist())


def coordinate_source() -> dict[str, Any]:
    """Provenance for the real OSM coordinates of the 8 CSV areas."""
    if not COORDINATES_PATH.exists():
        raise FileNotFoundError(f"India area coordinates missing: {COORDINATES_PATH}")
    return json.loads(COORDINATES_PATH.read_text(encoding="utf-8"))


def mapped_areas() -> pd.DataFrame:
    """Real CSV area aggregates joined to real OSM coordinates for a map.

    Coordinates come from ``india_area_coordinates.json`` (fetched from the
    OpenStreetMap Nominatim geocoder). Congestion colours come from the real
    mean ``Congestion Level`` in the Kaggle CSV. No point or value is invented.
    """
    coords = pd.DataFrame(coordinate_source()["areas"])
    if coords.empty:
        raise ValueError("No area coordinates available")
    required = {"area", "latitude", "longitude"}
    if not required.issubset(coords.columns):
        raise ValueError(f"Coordinate file is missing columns: {sorted(required - set(coords.columns))}")

    stats = area_summary().rename(columns={"Area Name": "area"})
    stats = stats[["area", "observations", "mean_speed_mph", "mean_congestion_index"]]

    # The original CSV contains exactly these 8 areas; fail loudly on mismatch
    # rather than silently plotting a partial/fabricated map.
    csv_areas = set(area_names())
    mapped_areas_set = set(coords["area"])
    if csv_areas != mapped_areas_set:
        raise ValueError(
            "Coordinate areas do not match the CSV areas: "
            f"missing={sorted(csv_areas - mapped_areas_set)}, "
            f"extra={sorted(mapped_areas_set - csv_areas)}"
        )

    frame = coords.merge(stats, on="area", how="inner")
    colors = [_congestion_color(float(v)) for v in frame["mean_congestion_index"]]
    frame["color"] = [c for c, _ in colors]
    frame["band"] = [label for _, label in colors]
    frame["display_name"] = frame.get("display_name", "")
    return frame.sort_values("mean_congestion_index", ascending=False).reset_index(drop=True)


# --- Real daily series used ONLY by the separate India next-day model --------
# These helpers aggregate the same verified CSV rows. They never touch the
# METR-LA arrays, checkpoint, metrics or PostgreSQL observation tables.

def area_day_aggregates() -> pd.DataFrame:
    """One row per real (area, date): mean speed and congestion over its roads.

    The CSV has 8,936 road-day rows; several roads report the same area/day,
    so aggregation yields 6,051 real area-day rows. No values are filled or
    invented for missing area/days.
    """
    frame = load_daily_data()
    return (
        frame.groupby(["Area Name", "Date"], as_index=False)
        .agg(
            mean_speed_mph=("Average Speed", "mean"),
            mean_congestion_index=("Congestion Level", "mean"),
            observations=("Average Speed", "size"),
        )
        .rename(columns={"Area Name": "area", "Date": "date"})
        .sort_values(["area", "date"])
        .reset_index(drop=True)
    )


def next_day_training_frame() -> pd.DataFrame:
    """Real area-day sequences with next-recorded-day targets and lag features.

    Each area's rows are ordered by its own reported dates. ``target`` is the
    mean speed on that area's next *reported* day (the CSV has gaps), never a
    sub-hourly or invented value. Lags 1/3/7 and rolling windows come only from
    earlier rows of the same area, so the features are strictly causal.
    """
    aggregate = area_day_aggregates()
    rows: list[dict[str, Any]] = []
    minimum = 14
    for area, sub in aggregate.groupby("area", sort=True):
        speeds = sub["mean_speed_mph"].to_numpy(dtype=np.float64)
        dates = sub["date"].to_numpy()
        for index in range(minimum, len(speeds)):
            history = speeds[index - minimum:index]
            rows.append(
                {
                    "date": pd.Timestamp(dates[index]),
                    "area": area,
                    "target": float(speeds[index]),
                    "lag1": float(speeds[index - 1]),
                    "lag3": float(speeds[index - 3]),
                    "lag7": float(speeds[index - 7]),
                    "roll7": float(np.mean(history[-7:])),
                    "roll14": float(np.mean(history)),
                    "std7": float(np.std(history[-7:], ddof=0)),
                    "dow": int(pd.Timestamp(dates[index]).dayofweek),
                    "persistence": float(speeds[index - 1]),
                    "seasonal_lag7": float(speeds[index - 7]),
                }
            )
    return pd.DataFrame(rows)


def latest_area_history(target_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Last 14 real daily speeds per area plus the target date to predict.

    Used for the next-day forecast. ``target_date`` defaults to the day after
    the last date present in the real CSV (2024-08-10). The day-of-week feature
    belongs to the target day, matching training.
    """
    aggregate = area_day_aggregates()
    if target_date is None:
        target_date = pd.Timestamp(aggregate["date"].max()) + pd.Timedelta(days=1)
    target_date = pd.Timestamp(target_date)
    rows: list[dict[str, Any]] = []
    for area, sub in aggregate.groupby("area", sort=True):
        tail = sub.tail(14)
        speeds = tail["mean_speed_mph"].to_numpy(dtype=np.float64)
        if len(speeds) < 14:
            continue
        rows.append(
            {
                "area": area,
                "target_date": target_date,
                "last_observed_date": pd.Timestamp(tail["date"].iloc[-1]),
                "history_days": int(len(speeds)),
                "mean_congestion_index": float(tail["mean_congestion_index"].mean()),
                "lag1": float(speeds[-1]),
                "lag3": float(speeds[-3]),
                "lag7": float(speeds[-7]),
                "roll7": float(np.mean(speeds[-7:])),
                "roll14": float(np.mean(speeds)),
                "std7": float(np.std(speeds[-7:], ddof=0)),
                "dow": int(target_date.dayofweek),
            }
        )
    return pd.DataFrame(rows)


def daily_data_quality() -> dict[str, Any]:
    """Honest, measured facts about the real CSV for the India data-quality page."""
    frame = load_daily_data()
    aggregate = area_day_aggregates()
    global_daily = aggregate.groupby("date")["mean_speed_mph"].mean().sort_index()
    values = global_daily.to_numpy(dtype=np.float64)
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_area_days": int(frame.duplicated(["Area Name", "Date"]).sum()),
        "null_cells": int(frame.isna().sum().sum()),
        "area_day_rows": int(len(aggregate)),
        "n_days": int(aggregate["date"].nunique()),
        "possible_area_days": int(aggregate["area"].nunique() * aggregate["date"].nunique()),
        "first_date": aggregate["date"].min().date().isoformat(),
        "last_date": aggregate["date"].max().date().isoformat(),
        "resolution": "daily (one row per road per day; no time-of-day field)",
        "speed_min": float(aggregate["mean_speed_mph"].min()),
        "speed_max": float(aggregate["mean_speed_mph"].max()),
        "speed_mean": float(aggregate["mean_speed_mph"].mean()),
        "global_lag1_correlation": float(np.corrcoef(values[:-1], values[1:])[0, 1]),
        "global_lag7_correlation": float(np.corrcoef(values[:-7], values[7:])[0, 1]),
        "speed_congestion_correlation": float(
            aggregate["mean_speed_mph"].corr(aggregate["mean_congestion_index"])
        ),
    }
