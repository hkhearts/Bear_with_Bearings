"""Chronological sequence generation with leakage-free train/validation splitting."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def build_chronological_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    sequence_length: int,
    timestamps: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build sliding sequences (N_seq, seq_len, D) where target corresponds to window end t."""
    feat = np.asarray(features, dtype=np.float32)
    tgt = np.asarray(targets, dtype=np.float32).ravel()

    if feat.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix (T, D), got {feat.shape}")
    if feat.shape[0] != tgt.shape[0]:
        raise ValueError(f"Length mismatch: features={feat.shape[0]}, targets={tgt.shape[0]}")
    if sequence_length <= 0:
        raise ValueError(f"sequence_length must be positive, got {sequence_length}")
    if feat.shape[0] < sequence_length:
        raise ValueError(
            f"Trajectory length {feat.shape[0]} is shorter than sequence_length {sequence_length}"
        )

    num_seq = feat.shape[0] - sequence_length + 1
    x_seq = np.empty((num_seq, sequence_length, feat.shape[1]), dtype=np.float32)
    y_seq = np.empty(num_seq, dtype=np.float32)
    end_indices = np.empty(num_seq, dtype=np.int64)
    end_timestamps: list[str] = []

    for i in range(num_seq):
        end_idx = i + sequence_length - 1
        x_seq[i] = feat[i : end_idx + 1]
        y_seq[i] = tgt[end_idx]
        end_indices[i] = end_idx
        if timestamps is not None:
            end_timestamps.append(str(timestamps[end_idx]))

    return x_seq, y_seq, end_indices, end_timestamps


def split_chronological_no_overlap(
    features: np.ndarray,
    targets: np.ndarray,
    sequence_length: int,
    train_fraction: float = 0.75,
    timestamps: Sequence[str] | None = None,
) -> dict[str, object]:
    """Split timeline chronologically BEFORE building windows so train & val share zero snapshots."""
    n = features.shape[0]
    split_idx = int(np.floor(n * train_fraction))
    if split_idx < sequence_length or (n - split_idx) < sequence_length:
        raise ValueError(
            f"Insufficient length n={n} for split_idx={split_idx} and sequence_length={sequence_length}"
        )

    train_ts = timestamps[:split_idx] if timestamps is not None else None
    val_ts = timestamps[split_idx:] if timestamps is not None else None

    x_train, y_train, idx_train, ts_train = build_chronological_sequences(
        features[:split_idx],
        targets[:split_idx],
        sequence_length=sequence_length,
        timestamps=train_ts,
    )
    x_val, y_val, idx_val_rel, ts_val = build_chronological_sequences(
        features[split_idx:],
        targets[split_idx:],
        sequence_length=sequence_length,
        timestamps=val_ts,
    )
    idx_val = idx_val_rel + split_idx
    return {
        "split_idx": split_idx,
        "x_train": x_train,
        "y_train": y_train,
        "train_end_indices": idx_train,
        "train_timestamps": ts_train,
        "x_val": x_val,
        "y_val": y_val,
        "val_end_indices": idx_val,
        "val_timestamps": ts_val,
    }
