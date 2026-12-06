"""Python interface to Mojo custom operations via MAX CustomOpLibrary with CPU/GPU support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from Training.config import PROJECT_ROOT
from Training.feature_extraction import extract_time_domain_features


MOJO_OPS_SOURCE_DIR = PROJECT_ROOT / "Mojo" / "operations"
MOJO_PRECOMPILED_PATH = PROJECT_ROOT / "Models" / "mojo_artifacts" / "bearing_ops.mojoc"

TIME_STAT_NAMES = (
    "rms",
    "mean",
    "std",
    "variance",
    "min",
    "max",
    "abs_peak",
    "peak_to_peak",
    "skewness",
    "kurtosis",
    "crest_factor",
)

_CACHED_LIB: Any = None
_LOAD_ERROR: str | None = None


def get_mojo_op_library() -> tuple[Any | None, str | None]:
    """Load and cache the Mojo CustomOpLibrary from precompiled .mojoc or source directory."""
    global _CACHED_LIB, _LOAD_ERROR
    if _CACHED_LIB is not None:
        return _CACHED_LIB, None
    if _LOAD_ERROR is not None:
        return None, _LOAD_ERROR

    try:
        from max.experimental.torch import CustomOpLibrary

        target_path = MOJO_PRECOMPILED_PATH if MOJO_PRECOMPILED_PATH.exists() else MOJO_OPS_SOURCE_DIR
        _CACHED_LIB = CustomOpLibrary(target_path)
        return _CACHED_LIB, None
    except Exception as exc:
        _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        return None, _LOAD_ERROR


def mojo_time_stats_batch(
    signals: np.ndarray | torch.Tensor,
    device: str = "cpu",
    allow_fallback: bool = True,
) -> tuple[np.ndarray, str]:
    """Compute 11 time-domain features for batch (B, N) using Mojo CustomOpLibrary or Python fallback.

    Returns (features_array shape (B, 11), backend_used_label).
    """
    if isinstance(signals, torch.Tensor):
        arr_t = signals.detach().to(dtype=torch.float32)
        if arr_t.ndim == 1:
            arr_t = arr_t.unsqueeze(0)
        if arr_t.ndim != 2 or arr_t.shape[1] == 0:
            raise ValueError(f"Expected 2D non-empty tensor (B, N), got {tuple(arr_t.shape)}")
        if not torch.all(torch.isfinite(arr_t)):
            raise ValueError("Input tensor contains NaN or Inf values.")
    else:
        arr_np = np.asarray(signals, dtype=np.float32)
        if arr_np.ndim == 1:
            arr_np = arr_np[np.newaxis, :]
        if arr_np.ndim != 2 or arr_np.shape[1] == 0:
            raise ValueError(f"Expected 2D non-empty array (B, N), got {arr_np.shape}")
        if not np.all(np.isfinite(arr_np)):
            raise ValueError("Input array contains NaN or Inf values.")
        arr_t = torch.from_numpy(np.ascontiguousarray(arr_np))

    target_dev = "cuda" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    lib, err = get_mojo_op_library()

    if lib is not None:
        x_dev = arr_t.to(device=target_dev, dtype=torch.float32).contiguous()
        out_dev = torch.empty((x_dev.shape[0], len(TIME_STAT_NAMES)), dtype=torch.float32, device=target_dev)
        lib.bearing_time_stats(out_dev, x_dev)
        if target_dev == "cuda":
            torch.cuda.synchronize()
        return out_dev.detach().cpu().numpy().astype(np.float64), f"mojo_{target_dev}"

    if not allow_fallback:
        raise RuntimeError(f"Mojo CustomOpLibrary unavailable: {err}")

    arr_np_fallback = arr_t.detach().cpu().numpy().astype(np.float64)
    out = np.empty((arr_np_fallback.shape[0], len(TIME_STAT_NAMES)), dtype=np.float64)
    for i in range(arr_np_fallback.shape[0]):
        d = extract_time_domain_features(arr_np_fallback[i])
        out[i] = [d[name] for name in TIME_STAT_NAMES]
    return out, "python_reference_fallback"


def mojo_window_rms_batch(
    signals: np.ndarray | torch.Tensor,
    num_windows: int = 16,
    device: str = "cpu",
) -> tuple[np.ndarray, str]:
    """Compute non-overlapping window RMS matrix of shape (B, num_windows)."""
    arr_np = np.asarray(signals, dtype=np.float32) if not isinstance(signals, torch.Tensor) else signals.detach().cpu().numpy().astype(np.float32)
    if arr_np.ndim == 1:
        arr_np = arr_np[np.newaxis, :]
    if arr_np.shape[1] < num_windows or num_windows <= 0:
        raise ValueError(f"Invalid num_windows={num_windows} for signal length {arr_np.shape[1]}")

    target_dev = "cuda" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    lib, _ = get_mojo_op_library()
    if lib is not None:
        x_dev = torch.from_numpy(np.ascontiguousarray(arr_np)).to(device=target_dev)
        out_dev = torch.empty((x_dev.shape[0], num_windows), dtype=torch.float32, device=target_dev)
        lib.bearing_window_rms(out_dev, x_dev)
        if target_dev == "cuda":
            torch.cuda.synchronize()
        return out_dev.detach().cpu().numpy().astype(np.float64), f"mojo_{target_dev}"

    win_len = arr_np.shape[1] // num_windows
    trimmed = arr_np[:, : win_len * num_windows].reshape(arr_np.shape[0], num_windows, win_len)
    return np.sqrt(np.mean(np.square(trimmed.astype(np.float64)), axis=2)), "python_reference_fallback"
