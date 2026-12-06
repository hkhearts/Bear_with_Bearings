"""GPU, CUDA verification, reproducibility, and memory monitoring utilities."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def set_reproducible_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(prefer_gpu: bool = True) -> torch.device:
    """Select CUDA device when requested and available, otherwise explicit CPU fallback."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def verify_cuda_environment(run_smoke_test: bool = True) -> dict[str, Any]:
    """Inspect PyTorch CUDA availability and optionally execute a real GPU forward/backward pass."""
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version_compiled": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": None,
        "compute_capability": None,
        "total_vram_mb": None,
        "smoke_test_passed": False,
        "smoke_test_device": "cpu",
        "fallback_reason": None,
    }

    if not torch.cuda.is_available():
        info["fallback_reason"] = "torch.cuda.is_available() returned False; using documented CPU fallback."
        return info

    props = torch.cuda.get_device_properties(0)
    info["device_name"] = props.name
    info["compute_capability"] = f"{props.major}.{props.minor}"
    info["total_vram_mb"] = round(props.total_memory / (1024 * 1024), 2)

    if run_smoke_test:
        device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(device)
        layer = torch.nn.Linear(64, 16, device=device)
        x = torch.randn(8, 64, device=device, requires_grad=True)
        out = layer(x).pow(2).mean()
        out.backward()
        torch.cuda.synchronize(device)
        info["smoke_test_passed"] = bool(
            out.device.type == "cuda"
            and layer.weight.grad is not None
            and torch.isfinite(out).item()
        )
        info["smoke_test_device"] = str(out.device)
        info["smoke_test_peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 3)

    return info


def get_gpu_memory_stats(device: torch.device | None = None) -> dict[str, float]:
    """Return current and peak PyTorch CUDA memory usage in megabytes."""
    if not torch.cuda.is_available() or (device is not None and device.type != "cuda"):
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "max_allocated_mb": 0.0,
            "max_reserved_mb": 0.0,
        }
    idx = 0 if device is None or device.index is None else device.index
    scale = 1024.0 * 1024.0
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(idx) / scale, 3),
        "reserved_mb": round(torch.cuda.memory_reserved(idx) / scale, 3),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / scale, 3),
        "max_reserved_mb": round(torch.cuda.max_memory_reserved(idx) / scale, 3),
    }


def reset_peak_memory(device: torch.device | None = None) -> None:
    """Reset CUDA peak memory statistics when running on a GPU."""
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.init()
        idx = torch.cuda.current_device() if (device is None or device.index is None) else device.index
        torch.cuda.reset_peak_memory_stats(idx)
