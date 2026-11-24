"""Train and evaluate the real India next-day mean-speed forecaster.

    python -m training.train_india_forecaster

The source is the verified daily Bangalore CSV. Each area's rows are ordered by
the dates on which it was actually reported; the target is the mean speed on
that area's next recorded day. This is deliberately NOT a +30/+60-minute
forecast — the CSV has no time-of-day field. The METR-LA LSTM, its metrics and
its PostgreSQL observations are untouched.

The data has almost no day-to-day autocorrelation. The honest result is that a
historical-mean baseline currently beats the neural model; that is reported in
the metrics rather than hidden.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from backend import india_service
from backend.config import PROJECT_ROOT
from evaluation.baseline import regression_metrics
from models import india_model

SPLIT_RATIOS = (0.70, 0.10, 0.20)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu"), default="cpu")
    return parser.parse_args(argv)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def chronological_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by unique target date, chronologically, 70/10/20."""
    dates = np.sort(frame["date"].unique())
    n = len(dates)
    train_end = int(n * SPLIT_RATIOS[0])
    val_end = int(n * (SPLIT_RATIOS[0] + SPLIT_RATIOS[1]))
    train = frame[frame["date"] < dates[train_end]]
    validation = frame[(frame["date"] >= dates[train_end]) & (frame["date"] < dates[val_end])]
    test = frame[frame["date"] >= dates[val_end]]
    if min(len(train), len(validation), len(test)) == 0:
        raise RuntimeError("Chronological India split produced an empty partition")
    return train, validation, test


def fit_feature_stats(train: pd.DataFrame, config: dict[str, Any]) -> None:
    """Fit feature standardisation on TRAINING rows only and store in config."""
    dow = config["dow_divisor"]
    offset = config["dow_offset"]
    matrix = train.loc[:, list(india_model.FEATURE_NAMES)].to_numpy(dtype=np.float64).copy()
    matrix[:, india_model.FEATURE_NAMES.index("dow")] = matrix[:, india_model.FEATURE_NAMES.index("dow")] / dow - offset
    config["feature_means"] = [float(v) for v in matrix.mean(axis=0)]
    stds = matrix.std(axis=0)
    config["feature_stds"] = [float(v if v != 0 else 1.0) for v in stds]


def fit_congestion_map(train_dates: set[pd.Timestamp]) -> dict[str, float]:
    """Fit Congestion Level ~ mean speed on real TRAINING area-day rows only."""
    aggregate = india_service.area_day_aggregates()
    subset = aggregate[aggregate["date"].isin(train_dates)]
    speed = subset["mean_speed_mph"].to_numpy(dtype=np.float64)
    congestion = subset["mean_congestion_index"].to_numpy(dtype=np.float64)
    slope, intercept = np.polyfit(speed, congestion, 1)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r": float(np.corrcoef(speed, congestion)[0, 1]),
        "n": int(len(subset)),
        "note": (
            "Estimated from the real CSV's own speed/congestion relationship on "
            "training dates only. Used to label forecast speeds with a congestion "
            "band; it is not an official classification."
        ),
    }


def _as_tensor(frame: pd.DataFrame, config: dict[str, Any]) -> torch.Tensor:
    return torch.tensor(india_model.prepare_features(frame, config), dtype=torch.float32)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu" if args.device == "auto" else args.device)

    frame = india_service.next_day_training_frame()
    if frame.empty:
        raise RuntimeError("No real India training sequences were produced")
    train, validation, test = chronological_split(frame)

    config: dict[str, Any] = {
        "model_name": india_model.MODEL_NAME,
        "n_features": len(india_model.FEATURE_NAMES),
        "hidden_dim": int(args.hidden_dim),
        "feature_names": list(india_model.FEATURE_NAMES),
        "target_name": india_model.TARGET_NAME,
        "horizon": "next recorded day (daily data; NOT +30/+60 minutes)",
        "dow_divisor": india_model.DOW_DIVISOR,
        "dow_offset": india_model.DOW_OFFSET,
        "min_history": india_model.MIN_HISTORY,
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "device": str(device),
        "trained_at_utc": _utc_now(),
        "training_samples": int(len(train)),
        "source_csv_sha256": hashlib.sha256(
            india_service.CSV_PATH.read_bytes()
        ).hexdigest(),
        "split_dates": {
            "train": [str(train["date"].min().date()), str(train["date"].max().date())],
            "validation": [str(validation["date"].min().date()), str(validation["date"].max().date())],
            "test": [str(test["date"].min().date()), str(test["date"].max().date())],
        },
    }
    fit_feature_stats(train, config)
    config["congestion_fit"] = fit_congestion_map(set(train["date"]))

    train_mean = float(train["target"].mean())
    train_std = float(train["target"].std(ddof=0))
    config["target_mean"] = train_mean
    config["target_std"] = train_std
    config["target_standardized"] = True

    model = india_model.build_model_from_config(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_function = nn.MSELoss()

    x_train = _as_tensor(train, config)
    y_train = torch.tensor(
        ((train["target"].to_numpy(dtype=np.float64) - train_mean) / train_std).astype(np.float32),
        dtype=torch.float32,
    ).reshape(-1, 1)
    x_val = _as_tensor(validation, config)
    y_val = validation["target"].to_numpy(dtype=np.float64)

    history: dict[str, list[float]] = {"train_loss": [], "val_mae": []}
    best_val_mae = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(x_train))
        epoch_loss = 0.0
        for start in range(0, len(permutation), args.batch_size):
            batch = permutation[start:start + args.batch_size]
            optimizer.zero_grad()
            prediction = model(x_train[batch])
            loss = loss_function(prediction, y_train[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch)
        history["train_loss"].append(round(epoch_loss / len(x_train), 8))

        model.eval()
        with torch.no_grad():
            scaled = model(x_val).numpy().ravel()
        val_prediction = scaled * train_std + train_mean
        val_mae = float(np.mean(np.abs(y_val - val_prediction)))
        history["val_mae"].append(round(val_mae, 6))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_scaled = model(_as_tensor(test, config)).numpy().ravel()
    test_prediction = test_scaled * train_std + train_mean
    y_test = test["target"].to_numpy(dtype=np.float64)

    historical_mean = float(train["target"].mean())
    predictions: dict[str, np.ndarray] = {
        "IndiaNextDayMLP": test_prediction,
        "persistence": test["persistence"].to_numpy(dtype=np.float64),
        "seasonal_lag7": test["seasonal_lag7"].to_numpy(dtype=np.float64),
        "historical_mean": np.full(len(test), historical_mean, dtype=np.float64),
    }
    metric_by_model = {
        name: regression_metrics(y_test, values) for name, values in predictions.items()
    }
    summary = {
        name: {key: values[key] for key in ("mae", "rmse", "mape", "r2")}
        for name, values in metric_by_model.items()
    }
    best_baseline = min(
        ("persistence", "seasonal_lag7", "historical_mean"),
        key=lambda name: summary[name]["mae"],
    )

    per_area: dict[str, dict[str, float | int]] = {}
    for area, sub in test.assign(
        actual=y_test, model_prediction=test_prediction, baseline=predictions[best_baseline]
    ).groupby("area"):
        per_area[str(area)] = {
            "n": int(len(sub)),
            "model_mae": round(float(np.mean(np.abs(sub["actual"] - sub["model_prediction"]))), 6),
            "baseline_mae": round(float(np.mean(np.abs(sub["actual"] - sub["baseline"]))), 6),
        }

    quality = india_service.daily_data_quality()
    metrics: dict[str, Any] = {
        "dataset": "India (Bangalore) — Kaggle daily road-traffic dataset",
        "evaluated_at_utc": _utc_now(),
        "target": "mean speed on each area's next recorded day (daily CSV, no time-of-day)",
        "horizon": "next day — NOT a +30/+60-minute forecast",
        "split": "chronological 70/10/20 by target date",
        "splits": config["split_dates"],
        "n_samples": int(len(frame)),
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
        "n_areas": int(frame["area"].nunique()),
        "model": india_model.MODEL_NAME,
        "parameter_count": india_model.parameter_count(model),
        "training": {
            "epochs": int(args.epochs),
            "best_epoch": int(best_epoch),
            "best_val_mae": round(best_val_mae, 6),
            "learning_rate": float(args.lr),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
            "device": str(device),
            "target_standardized": True,
        },
        "autocorrelation": {
            "global_lag1": quality["global_lag1_correlation"],
            "global_lag7": quality["global_lag7_correlation"],
            "note": (
                "Near-zero day-to-day autocorrelation is a property of this real "
                "dataset, not an implementation defect. It is why a simple "
                "historical mean is a strong competitor."
            ),
        },
        "congestion_fit": config["congestion_fit"],
        "comparison": {
            "metrics": metric_by_model,
            "summary": summary,
            "best_baseline_by_mae": best_baseline,
            "model_beats_best_baseline_on_mae": (
                summary[india_model.MODEL_NAME]["mae"] < summary[best_baseline]["mae"]
            ),
            "honest_note": (
                "The neural model is included as a real trained competitor. If it "
                "does not beat the historical mean on MAE, that result is reported "
                "verbatim rather than hidden or replaced with fabricated accuracy."
            ),
        },
        "per_area": per_area,
        "artifacts": [
            "models/trained/india_forecaster.pth",
            "models/trained/india_model_config.json",
            "results/india_evaluation/metrics.json",
            "results/india_evaluation/model_comparison.csv",
            "results/india_evaluation/test_predictions.csv",
            "results/india_evaluation/training_history.json",
        ],
    }

    model_dir = PROJECT_ROOT / "models" / "trained"
    evaluation_dir = PROJECT_ROOT / "results" / "india_evaluation"
    model_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": int(best_epoch),
            "val_mae": best_val_mae,
            "model_state_dict": model.state_dict(),
            "config": config,
        },
        model_dir / "india_forecaster.pth",
    )
    _write_json(model_dir / "india_model_config.json", config)
    _write_json(evaluation_dir / "metrics.json", metrics)
    _write_json(evaluation_dir / "training_history.json", history)

    comparison = pd.DataFrame(
        [
            {"model": name, **{key: values[key] for key in ("mae", "rmse", "mape", "r2")}}
            for name, values in summary.items()
        ]
    ).sort_values("mae").reset_index(drop=True)
    comparison.to_csv(evaluation_dir / "model_comparison.csv", index=False)

    test_predictions = pd.DataFrame(
        {
            "date": test["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "area": test["area"].to_numpy(),
            "actual_speed": y_test,
            **{f"prediction_{name}": values for name, values in predictions.items()},
        }
    ).sort_values(["date", "area"]).reset_index(drop=True)
    test_predictions.to_csv(evaluation_dir / "test_predictions.csv", index=False)

    print(f"India next-day samples: {len(frame)} (train {len(train)}, val {len(validation)}, test {len(test)})")
    print(f"Best validation epoch: {best_epoch} (MAE {best_val_mae:.4f})")
    for name in summary:
        print(f"  {name:18s} MAE {summary[name]['mae']:.4f}  RMSE {summary[name]['rmse']:.4f}  R2 {summary[name]['r2']:.4f}")
    print(f"Best baseline by MAE: {best_baseline}")
    print("Artifacts written to models/trained/ and results/india_evaluation/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
