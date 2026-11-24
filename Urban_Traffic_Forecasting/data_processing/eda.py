"""Exploratory data analysis on the reconstructed, imputed METR-LA observations.

    python -m data_processing.eda

Generates 8 interactive Plotly charts plus a machine-readable summary under
results/eda/. Every value is computed from the real processed dataset.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "results" / "eda"

# Illustrative only; METR-LA has no official congestion-class thresholds.
CONGESTION_EXAMPLES = {"free_flow": 50.0, "moderate": 35.0, "heavy": 20.0}


def _save(fig: go.Figure, name: str, title: str, x_title: str, y_title: str) -> str:
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis_title=x_title,
        yaxis_title=y_title,
        hovermode="x unified",
        margin=dict(l=70, r=40, t=70, b=60),
    )
    path = OUTPUT_DIR / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path.name


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    speeds = np.load(PROCESSED_DIR / "speed_matrix_mph.npy", mmap_mode="r")
    outages = np.load(PROCESSED_DIR / "outage_mask.npy", mmap_mode="r")
    timestamps = pd.DatetimeIndex(np.load(PROCESSED_DIR / "timestamps.npy"))
    sensor_ids = np.load(PROCESSED_DIR / "sensor_ids.npy")
    n_steps, n_sensors = speeds.shape

    network_mean = np.asarray(speeds).mean(axis=1)
    valid = ~np.asarray(outages)
    all_valid_speeds = np.asarray(speeds)[valid]

    files: dict[str, str] = {}

    # 1. Network speed time series (30-minute aggregation for readability)
    step = 6
    sampled_times = timestamps[::step]
    sampled_speed = network_mean[::step]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sampled_times, y=sampled_speed, mode="lines", name="Mean speed (all sensors)"))
    fig.add_hline(y=float(np.mean(network_mean)), line_dash="dash", name="Overall mean")
    files["traffic_speed_timeseries"] = _save(
        fig, "01_traffic_speed_timeseries", "METR-LA Network Speed Over Time",
        "Timestamp (30-minute samples)", "Speed (mph)",
    )

    # 2. Sensor-level comparison
    sensor_means = np.asarray(speeds).mean(axis=0)
    order = np.argsort(sensor_means)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[str(sensor_ids[i]) for i in order],
            y=sensor_means[order],
            marker_color=sensor_means[order],
            marker_colorscale="Viridis",
            name="Mean speed",
        )
    )
    files["sensor_comparison"] = _save(
        fig, "02_sensor_level_comparison", "Average Speed by Physical Sensor ID",
        "Sensor ID", "Mean speed (mph)",
    )

    # 3. Hourly average speed
    hourly = pd.Series(network_mean, index=timestamps).groupby(timestamps.hour).mean()
    fig = go.Figure(go.Bar(x=[f"{h:02d}:00" for h in hourly.index], y=hourly.to_numpy()))
    files["hourly_pattern"] = _save(
        fig, "03_hourly_average_speed", "Average Speed by Hour of Day",
        "Hour of day", "Mean speed (mph)",
    )

    # 4. Daily average speed
    daily = pd.Series(network_mean, index=timestamps).resample("D").mean()
    fig = go.Figure(go.Scatter(x=daily.index, y=daily.to_numpy(), mode="lines"))
    files["daily_pattern"] = _save(
        fig, "04_daily_average_speed", "Daily Average Network Speed",
        "Date", "Mean speed (mph)",
    )

    # 5. Outage / missing-value heatmap: sensor x day of week
    outage_array = np.asarray(outages)
    day_codes = timestamps.dayofweek.to_numpy()
    heat = np.zeros((n_sensors, 7), dtype=np.float32)
    for day in range(7):
        heat[:, day] = outage_array[day_codes == day].mean(axis=0) * 100
    fig = go.Figure(
        go.Heatmap(
            z=heat,
            x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            y=[str(value) for value in sensor_ids],
            colorscale="Reds",
            colorbar_title="% outage",
        )
    )
    files["missing_heatmap"] = _save(
        fig, "05_missing_value_heatmap", "Imputed/Outage Cells by Sensor and Day of Week",
        "Day of week", "Sensor ID",
    )

    # 6. Speed distribution of genuine observations
    counts, edges = np.histogram(all_valid_speeds, bins=100, range=(0.0, 75.0))
    fig = go.Figure(go.Bar(x=edges[:-1], y=counts, width=0.75))
    files["speed_distribution"] = _save(
        fig, "06_speed_distribution", "Distribution of Observed Speeds (outage cells excluded)",
        "Speed (mph)", "Count",
    )

    # 7. Sensor correlation heatmap
    correlation = np.corrcoef(np.asarray(speeds), rowvar=False)
    fig = go.Figure(
        go.Heatmap(
            z=correlation,
            x=[str(value) for value in sensor_ids],
            y=[str(value) for value in sensor_ids],
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar_title="Pearson r",
        )
    )
    files["sensor_correlation"] = _save(
        fig, "07_sensor_correlation", "Pearson Correlation Between Sensor Speeds",
        "Sensor ID", "Sensor ID",
    )

    # 8. Congestion trend: share of sensors below illustrative thresholds
    heavy_share = (speeds < CONGESTION_EXAMPLES["moderate"]).mean(axis=1) * 100
    severe_share = (speeds < CONGESTION_EXAMPLES["heavy"]).mean(axis=1) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=timestamps[::step], y=heavy_share[::step], mode="lines", name="< 35 mph"))
    fig.add_trace(go.Scatter(x=timestamps[::step], y=severe_share[::step], mode="lines", name="< 20 mph"))
    files["congestion_trend"] = _save(
        fig, "08_congestion_trend", "Share of Sensors in Congested Speed Bands (illustrative)",
        "Timestamp (30-minute samples)", "Sensors (%)",
    )

    weekday_mean = float(network_mean[timestamps.dayofweek < 5].mean())
    weekend_mean = float(network_mean[timestamps.dayofweek >= 5].mean())
    peak_hour = int(hourly.idxmax())
    lowest_sensors = [str(value) for value in sensor_ids[order[:10]]]

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "METR-LA (Los Angeles County, CA, USA)",
        "sensors": int(n_sensors),
        "observations": int(n_steps * n_sensors),
        "date_range": [str(timestamps[0]), str(timestamps[-1])],
        "sampling_interval_minutes": 5,
        "mean_speed_mph": round(float(all_valid_speeds.mean()), 3),
        "min_speed_mph": float(all_valid_speeds.min()),
        "max_speed_mph": float(all_valid_speeds.max()),
        "outage_cells": int(valid.size - valid.sum()),
        "outage_percentage": round(100 * float((~valid).mean()), 4),
        "weekday_mean_speed_mph": round(weekday_mean, 3),
        "weekend_mean_speed_mph": round(weekend_mean, 3),
        "peak_speed_hour": peak_hour,
        "lowest_speed_hour": int(hourly.idxmin()),
        "slowest_sensors": lowest_sensors,
        "mean_pairwise_sensor_correlation": round(
            float(correlation[np.triu_indices(n_sensors, k=1)].mean()), 4
        ),
        "congestion_thresholds_are_illustrative": True,
        "charts": files,
    }
    (OUTPUT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("EDA COMPLETE")
    for name, filename in files.items():
        print(f"  {name:28s} -> results/eda/{filename}")
    print(
        f"  mean speed {summary['mean_speed_mph']} mph | "
        f"weekday {summary['weekday_mean_speed_mph']} vs weekend {summary['weekend_mean_speed_mph']} mph | "
        f"peak speed hour {peak_hour:02d}:00"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
