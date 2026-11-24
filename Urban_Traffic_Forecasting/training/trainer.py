"""Reproducible training/validation loops with early stopping and checkpointing."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))


def get_device(use_gpu: bool = True) -> torch.device:
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class EarlyStopping:
    """Stop when validation loss has not improved by `min_delta` for `patience` epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-5) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss = float("inf")
        self.num_bad_epochs = 0
        self.improved = False

    def __call__(self, validation_loss: float) -> bool:
        self.improved = validation_loss < self.best_loss - self.min_delta
        if self.improved:
            self.best_loss = float(validation_loss)
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        return self.improved

    @property
    def should_stop(self) -> bool:
        return self.num_bad_epochs >= self.patience


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        checkpoint_dir: Path,
        scheduler: Any | None = None,
        early_stopping: EarlyStopping | None = None,
        max_epochs: int = 20,
        grad_clip: float = 5.0,
        sensor_subsample: int = 0,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.early_stopping = early_stopping or EarlyStopping()
        self.max_epochs = int(max_epochs)
        self.grad_clip = float(grad_clip)
        self.sensor_subsample = int(sensor_subsample)
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "learning_rate": []}
        self.best_state: dict[str, Any] | None = None
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for inputs, targets in self.train_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            sensor_indices = None
            if 0 < self.sensor_subsample < inputs.shape[2]:
                sensor_indices = torch.randperm(inputs.shape[2], device=self.device)[
                    : self.sensor_subsample
                ]
                targets = targets.index_select(1, sensor_indices)
            self.optimizer.zero_grad(set_to_none=True)
            # The model selects the same sensors from the unsliced input tensor.
            predictions = self.model(inputs, sensor_indices=sensor_indices)
            loss = self.criterion(predictions, targets)
            loss.backward()
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            total_loss += float(loss.detach()) * inputs.size(0)
        if len(self.train_loader) == 0:
            raise RuntimeError("Training loader is empty")
        return total_loss / len(self.train_loader.dataset)

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        for inputs, targets in self.val_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            loss = self.criterion(self.model(inputs), targets)
            total_loss += float(loss.detach()) * inputs.size(0)
        if len(self.val_loader) == 0:
            raise RuntimeError("Validation loader is empty")
        return total_loss / len(self.val_loader.dataset)

    def fit(self) -> dict[str, Any]:
        for epoch in range(1, self.max_epochs + 1):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["learning_rate"].append(current_lr)

            improved = self.early_stopping(val_loss)
            if improved:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                self._write_candidate(epoch, val_loss)

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            print(
                f"  epoch {epoch:02d}/{self.max_epochs} "
                f"train_mse={train_loss:.6f} val_mse={val_loss:.6f} lr={current_lr:.2e}"
                + ("  * best" if improved else "")
            )
            if self.early_stopping.should_stop:
                print(f"  early stopping at epoch {epoch} (patience={self.early_stopping.patience})")
                break

        if self.best_state is None:
            raise RuntimeError("Training produced no improving checkpoint")
        self.model.load_state_dict(self.best_state)
        return {
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "epochs_completed": len(self.history["train_loss"]),
            "stopped_early": len(self.history["train_loss"]) < self.max_epochs,
            "history": self.history,
        }

    def _write_candidate(self, epoch: int, val_loss: float) -> None:
        payload = {
            "epoch": epoch,
            "val_loss": val_loss,
            "model_state_dict": self.best_state,
            "config": getattr(self.model, "config", {}),
        }
        path = self.checkpoint_dir / "candidate_lstm.pth"
        torch.save(payload, path)
        (self.checkpoint_dir / "candidate_history.json").write_text(
            json.dumps(self.history, indent=2), encoding="utf-8"
        )
