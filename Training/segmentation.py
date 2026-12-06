"""Fixed-length and overlapping window segmentation for vibration snapshots."""

from __future__ import annotations

import numpy as np


def segment_signal(
    signal_1d: np.ndarray,
    window_length: int = 20480,
    hop_length: int | None = None,
    pad_short: bool = False,
) -> np.ndarray:
    """Segment a 1D vibration snapshot into windows of shape (num_windows, window_length)."""
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot segment an empty signal.")
    if window_length <= 0:
        raise ValueError(f"window_length must be positive, got {window_length}")

    hop = window_length if hop_length is None else hop_length
    if hop <= 0:
        raise ValueError(f"hop_length must be positive, got {hop}")

    if arr.size < window_length:
        if not pad_short:
            raise ValueError(
                f"Signal length {arr.size} is shorter than required window_length {window_length}"
            )
        padded = np.zeros(window_length, dtype=np.float64)
        padded[: arr.size] = arr
        return padded[np.newaxis, :]

    if arr.size == window_length:
        return arr[np.newaxis, :]

    starts = range(0, arr.size - window_length + 1, hop)
    windows = np.stack([arr[s : s + window_length] for s in starts], axis=0)
    return windows
