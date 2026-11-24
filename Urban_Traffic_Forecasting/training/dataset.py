"""Memory-mapped PyTorch dataset for 12-step multi-sensor windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TrafficWindowDataset(Dataset):
    """Gather [12, sensors, features] inputs and [sensors, 2] targets on demand.

    Arrays are memory-mapped, so the full training set never needs to be copied
    into RAM and overlapping windows are not duplicated on disk.
    """

    def __init__(
        self,
        features_path: Path | str,
        indices_path: Path | str,
        targets_path: Path | str,
        history_steps: int = 12,
        limit: int | None = None,
    ) -> None:
        self.features = np.load(features_path, mmap_mode="r")
        self.indices = np.load(indices_path)
        self.targets = np.load(targets_path, mmap_mode="r")
        self.history_steps = int(history_steps)

        if limit is not None and limit > 0:
            self.indices = self.indices[:limit]
            self.targets = self.targets[:limit]
        self._validate()

    def _validate(self) -> None:
        if len(self.indices) == 0:
            raise ValueError("Window index array is empty")
        if len(self.indices) != len(self.targets):
            raise ValueError("Reference indices and targets have different lengths")
        start = int(self.indices.min()) - self.history_steps + 1
        end = int(self.indices.max()) + 1
        if start < 0 or end > len(self.features):
            raise ValueError("Some windows reference timestamps outside the feature cube")
        if self.targets.shape[1:] != (self.features.shape[1], 2):
            raise ValueError(f"Unexpected target shape: {self.targets.shape}")

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        reference = int(self.indices[index])
        # copy=True gives writable contiguous arrays (memmap slices are read-only).
        window = np.array(
            self.features[reference - self.history_steps + 1 : reference + 1],
            dtype=np.float32,
            order="C",
            copy=True,
        )
        target = np.array(self.targets[index], dtype=np.float32, order="C", copy=True)
        return torch.from_numpy(window), torch.from_numpy(target)
