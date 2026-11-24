"""Train the multi-sensor LSTM traffic forecaster.

    python -m training.train_lstm --epochs 15

Training is never triggered automatically by the dashboard; this module must
be run explicitly. The best-validation checkpoint is written to
results/training/checkpoints/. Phase 4 evaluation promotes it to
models/trained/ only if it passes the test/baseline checks.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_processing.feature_engineering import FEATURE_NAMES
from models.lstm_model import LSTMTrafficForecaster
from training.dataset import TrafficWindowDataset
from training.trainer import EarlyStopping, Trainer, get_device, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "training"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=8)
    parser.add_argument(
        "--sensor-subsample",
        type=int,
        default=48,
        help="Sensors sampled per training batch (0 = all 207). Temporal weights are shared.",
    )
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--max-train-windows",
        type=int,
        default=0,
        help="Smoke-test option: use only the first N training windows (0 = all)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(use_gpu=args.device != "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise SystemExit("CUDA was requested but is not available")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = FEATURE_NAMES
    n_features = len(feature_names)
    train_ds = TrafficWindowDataset(
        PROCESSED_DIR / "features.npy",
        PROCESSED_DIR / "window_indices_train.npy",
        PROCESSED_DIR / "targets_train.npy",
        history_steps=12,
        limit=args.max_train_windows or None,
    )
    val_ds = TrafficWindowDataset(
        PROCESSED_DIR / "features.npy",
        PROCESSED_DIR / "window_indices_val.npy",
        PROCESSED_DIR / "targets_val.npy",
        history_steps=12,
    )
    n_sensors = int(train_ds.features.shape[1])

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = LSTMTrafficForecaster(
        n_sensors=n_sensors,
        n_features=n_features,
        history_steps=12,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        horizon_channels=2,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    criterion = nn.MSELoss()
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        checkpoint_dir=CHECKPOINT_DIR,
        scheduler=scheduler,
        early_stopping=EarlyStopping(patience=args.patience, min_delta=1e-5),
        max_epochs=args.epochs,
        grad_clip=5.0,
        sensor_subsample=args.sensor_subsample,
    )

    print("=== LSTM TRAFFIC FORECASTER TRAINING ===")
    print(f"device={device} | train_windows={len(train_ds):,} | val_windows={len(val_ds):,}")
    print(
        f"sensors={n_sensors} features={n_features} hidden={args.hidden_dim} "
        f"layers={args.num_layers} params={parameter_count:,}"
    )
    print(
        f"batch={args.batch_size} lr={args.lr} epochs={args.epochs} patience={args.patience} "
        f"sensor_subsample={args.sensor_subsample}"
    )

    started = time.time()
    fit_summary = trainer.fit()
    duration = time.time() - started

    config = dict(model.config)
    config.update(
        {
            "feature_names": feature_names,
            "target_names": ["speed_30min", "speed_60min"],
            "horizons_minutes": [30, 60],
            "normalization": "StandardScaler fitted on training-period speed cells",
            "scaler_file": "data/processed/speed_scaler.pkl",
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "optimizer": "AdamW",
            "loss": "MSELoss",
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=2)",
            "grad_clip": 5.0,
            "sensor_subsample_per_training_batch": args.sensor_subsample,
            "training_note": (
                "Per-batch sensor subsampling is valid because the LSTM temporal weights are "
                "shared across sensors; validation and inference always use all 207 sensors."
            ),
            "training_dataset": "METR-LA reconstructed timeline, chronological 70% split",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(duration, 2),
        }
    )
    (CHECKPOINT_DIR / "candidate_model_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    shutil.copy2(PROCESSED_DIR / "speed_scaler.pkl", CHECKPOINT_DIR / "candidate_scaler.pkl")

    summary = {
        "model_name": config["model_name"],
        "config": config,
        "device": str(device),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "parameter_count": parameter_count,
        "duration_seconds": round(duration, 2),
        **fit_summary,
    }
    (RESULTS_DIR / "lstm_training_history.json").write_text(
        json.dumps(fit_summary["history"], indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "lstm_training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nTRAINING COMPLETE")
    print(f"  best epoch      : {fit_summary['best_epoch']}")
    print(f"  best val MSE    : {fit_summary['best_val_loss']:.6f}")
    print(f"  epochs completed: {fit_summary['epochs_completed']}")
    print(f"  duration        : {duration:.1f}s")
    print(f"  candidate      : {CHECKPOINT_DIR / 'candidate_lstm.pth'}")
    print("  production checkpoint was NOT touched; promotion happens after Phase 4 evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
