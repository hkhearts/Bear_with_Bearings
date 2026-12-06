"""Chronological validation helpers for Autoencoder and GRU models."""

from __future__ import annotations

from typing import Any

import numpy as np


def split_healthy_baseline_chronological(
    baseline_features: np.ndarray,
    val_ratio: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split healthy baseline chronologically into train/val segments with zero shuffling."""
    arr = np.asarray(baseline_features, dtype=np.float32)
    n = arr.shape[0]
    if n < 10:
        raise ValueError(f"Healthy baseline too small ({n} samples) for chronological split.")
    split_idx = max(5, int(np.floor(n * (1.0 - val_ratio))))
    split_idx = min(split_idx, n - 2)
    return arr[:split_idx], arr[split_idx:], split_idx


def validate_no_temporal_leakage(
    train_end_indices: np.ndarray,
    val_end_indices: np.ndarray,
    sequence_length: int,
) -> dict[str, Any]:
    """Verify that validation windows start strictly after the last training snapshot."""
    max_train_idx = int(np.max(train_end_indices))
    min_val_start_idx = int(np.min(val_end_indices)) - sequence_length + 1
    leakage_free = min_val_start_idx > max_train_idx
    return {
        "leakage_free": leakage_free,
        "max_train_snapshot_idx": max_train_idx,
        "min_val_snapshot_idx": min_val_start_idx,
        "gap_snapshots": min_val_start_idx - max_train_idx,
    }
