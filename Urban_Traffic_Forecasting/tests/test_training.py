"""Phase 3 training tests: dataset windows, loops, early stopping, baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation.baseline import (
    historical_average_predictions,
    persistence_predictions,
    regression_metrics,
)
from models.lstm_model import build_model_from_config
from training.dataset import TrafficWindowDataset
from training.trainer import EarlyStopping, Trainer, set_seed


def test_dataset_produces_correct_window_and_target_shapes(tmp_path: Path):
    features = np.arange(30 * 3 * 7, dtype=np.float32).reshape(30, 3, 7)
    indices = np.array([11, 12, 13, 14], dtype=np.int32)
    targets = np.zeros((4, 3, 2), dtype=np.float32)
    np.save(tmp_path / "f.npy", features)
    np.save(tmp_path / "i.npy", indices)
    np.save(tmp_path / "t.npy", targets)

    dataset = TrafficWindowDataset(tmp_path / "f.npy", tmp_path / "i.npy", tmp_path / "t.npy")
    x, y = dataset[0]
    assert tuple(x.shape) == (12, 3, 7)
    assert tuple(y.shape) == (3, 2)
    assert float(x[-1, 0, 0]) == float(features[11, 0, 0])
    assert len(dataset) == 4


def test_dataset_rejects_out_of_range_windows(tmp_path: Path):
    features = np.zeros((10, 3, 7), dtype=np.float32)
    np.save(tmp_path / "f.npy", features)
    np.save(tmp_path / "i.npy", np.array([20], dtype=np.int32))
    np.save(tmp_path / "t.npy", np.zeros((1, 3, 2), dtype=np.float32))
    try:
        TrafficWindowDataset(tmp_path / "f.npy", tmp_path / "i.npy", tmp_path / "t.npy")
    except ValueError:
        return
    raise AssertionError("Expected out-of-range windows to be rejected")


def test_early_stopping_triggers_after_patience():
    stopper = EarlyStopping(patience=2, min_delta=0.01)
    assert stopper(1.0) is True
    assert stopper(0.995) is False
    assert stopper.should_stop is False
    assert stopper(0.994) is False
    assert stopper.should_stop is True


def test_full_training_loop_writes_checkpoint_and_history(tmp_path: Path):
    set_seed(7)
    features = np.random.rand(30, 3, 7).astype(np.float32)
    indices = np.arange(11, 21, dtype=np.int32)
    targets = np.random.rand(len(indices), 3, 2).astype(np.float32) * 0.1
    np.save(tmp_path / "f.npy", features)
    np.save(tmp_path / "i.npy", indices)
    np.save(tmp_path / "t.npy", targets)

    dataset = TrafficWindowDataset(tmp_path / "f.npy", tmp_path / "i.npy", tmp_path / "t.npy")
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    config = {
        "n_sensors": 3,
        "n_features": 7,
        "history_steps": 12,
        "embedding_dim": 8,
        "hidden_dim": 16,
        "num_layers": 2,
        "dropout": 0.1,
        "horizon_channels": 2,
    }
    model = build_model_from_config(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=nn.MSELoss(),
        optimizer=optimizer,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path / "checkpoints",
        max_epochs=3,
        early_stopping=EarlyStopping(patience=2),
    )
    summary = trainer.fit()
    assert summary["epochs_completed"] >= 1
    assert len(trainer.history["train_loss"]) == summary["epochs_completed"]
    assert len(trainer.history["val_loss"]) == summary["epochs_completed"]
    assert (tmp_path / "checkpoints" / "candidate_lstm.pth").exists()
    payload = torch.load(
        tmp_path / "checkpoints" / "candidate_lstm.pth", map_location="cpu", weights_only=False
    )
    assert payload["model_state_dict"]
    assert payload["config"]["n_sensors"] == 3


def test_persistence_baseline_repeats_latest_observation():
    features = np.zeros((4, 3, 7), dtype=np.float32)
    features[:, :, 0] = np.array([[10, 20, 30]] * 4, dtype=np.float32)
    prediction = persistence_predictions(features, np.array([1, 2]))
    assert prediction.shape == (2, 3, 2)
    assert np.allclose(prediction[0, :, 0], [10, 20, 30])
    assert np.allclose(prediction[0, :, 1], [10, 20, 30])


def test_historical_average_baseline_uses_training_only():
    training = np.ones((5, 3), dtype=np.float32) * 10
    training[:, 1] = 20
    prediction = historical_average_predictions(training, np.array([0, 1]))
    assert np.allclose(prediction[0, :, 0], [10, 20, 10])


def test_regression_metrics_are_correct_and_handle_zero_truth():
    truth = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    prediction = np.array([[[2.0, 1.0], [3.0, 6.0]]])
    metrics = regression_metrics(truth, prediction)
    assert metrics["mae"] == 1.0
    assert metrics["rmse"] > 1.0
    assert metrics["r2"] < 1.0
    assert metrics["mape"] > 0
    perfect = regression_metrics(truth, truth)
    assert perfect["mae"] == 0 and perfect["rmse"] == 0 and perfect["r2"] == 1.0
    zero = regression_metrics(np.zeros((1, 2, 2)), np.zeros((1, 2, 2)))
    assert np.isnan(zero["mape"])


def test_saved_training_config_is_valid_json_if_training_completed():
    path = Path(__file__).resolve().parents[1] / "results" / "training" / "checkpoints" / "candidate_model_config.json"
    if not path.exists():
        return  # smoke runs may not produce a final config
    config = json.loads(path.read_text(encoding="utf-8"))
    assert config["feature_names"]
    assert config["horizons_minutes"] == [30, 60]
