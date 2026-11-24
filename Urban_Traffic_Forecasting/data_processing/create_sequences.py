"""Chronological splits and leakage-safe multi-sensor sequence construction.

Conceptual tensors produced here:

    input  [window, 12, number_of_sensors, features]   (gathered at train time)
    target [window, number_of_sensors, 2]              (+30 min, +60 min)

The 12-step input and both targets are required to live entirely inside their
split, so windows that would straddle a split boundary are intentionally
dropped. This is stricter than the upstream HF split and prevents leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from data_processing.feature_engineering import HISTORY_STEPS, HORIZON_STEPS

SPLIT_RATIOS = {"train": 0.70, "val": 0.10, "test": 0.20}
TARGET_STEPS = (HORIZON_STEPS // 2, HORIZON_STEPS)  # 6 steps = 30 min, 12 steps = 60 min
MIN_TARGET_STEP = max(TARGET_STEPS)


def split_ranges(n_timesteps: int) -> dict[str, tuple[int, int]]:
    """Return strictly increasing, non-overlapping chronological index ranges."""
    train_end = int(n_timesteps * SPLIT_RATIOS["train"])
    val_end = train_end + int(n_timesteps * SPLIT_RATIOS["val"])
    return {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, n_timesteps),
    }


def build_window_indices(
    ranges: dict[str, tuple[int, int]],
    history_steps: int = HISTORY_STEPS,
    max_target_step: int = MIN_TARGET_STEP,
) -> dict[str, np.ndarray]:
    """Only keep reference times whose whole input+target window fits in a split."""
    result: dict[str, np.ndarray] = {}
    for split, (start, end) in ranges.items():
        first = start + history_steps - 1
        last = end - max_target_step - 1
        if last < first:
            raise ValueError(f"Split {split} is too short to create any windows")
        result[split] = np.arange(first, last + 1, dtype=np.int32)
    return result


def build_targets(scaled_speeds: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Return (windows, sensors, 2) targets at +6 and +12 five-minute steps."""
    return np.stack(
        [scaled_speeds[indices + step] for step in TARGET_STEPS], axis=-1
    ).astype(np.float32)


def save_sequences(
    output_dir: Path,
    scaled_speeds: np.ndarray,
    indices_by_split: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Persist target arrays and reference indices; features are stored once by preprocess."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict[str, Any]] = {}
    for split, indices in indices_by_split.items():
        targets = build_targets(scaled_speeds, indices)
        target_path = output_dir / f"targets_{split}.npy"
        index_path = output_dir / f"window_indices_{split}.npy"
        np.save(target_path, targets)
        np.save(index_path, indices)
        report[split] = {
            "windows": int(len(indices)),
            "first_reference_index": int(indices[0]),
            "last_reference_index": int(indices[-1]),
            "target_shape": list(targets.shape),
            "targets_file": target_path.name,
            "indices_file": index_path.name,
        }
    return report
