"""Benchmark Python/NumPy vs PyTorch vs Mojo CustomOpLibrary (CPU & CUDA GPU)."""

from __future__ import annotations

import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
import torch

from Mojo.python_bindings.mojo_ops import (
    TIME_STAT_NAMES,
    get_mojo_op_library,
    mojo_time_stats_batch,
    mojo_window_rms_batch,
)
from Training.config import PathConfig
from Training.feature_extraction import extract_time_domain_features


def _python_ref_batch(arr_np: np.ndarray) -> np.ndarray:
    out = np.empty((arr_np.shape[0], len(TIME_STAT_NAMES)), dtype=np.float64)
    for i in range(arr_np.shape[0]):
        d = extract_time_domain_features(arr_np[i])
        out[i] = [d[name] for name in TIME_STAT_NAMES]
    return out


def _pytorch_time_stats_batch(x_t: torch.Tensor) -> torch.Tensor:
    mean = x_t.mean(dim=1, keepdim=True)
    rms = torch.sqrt(torch.mean(x_t * x_t, dim=1, keepdim=True))
    diff = x_t - mean
    var = torch.mean(diff * diff, dim=1, keepdim=True)
    std = torch.sqrt(var)
    min_v = x_t.min(dim=1, keepdim=True).values
    max_v = x_t.max(dim=1, keepdim=True).values
    abs_peak = torch.maximum(min_v.abs(), max_v.abs())
    p2p = max_v - min_v
    skew = torch.mean(diff ** 3, dim=1, keepdim=True) / torch.clamp(std ** 3, min=1e-12)
    kurt = torch.mean(diff ** 4, dim=1, keepdim=True) / torch.clamp(var ** 2, min=1e-24) - 3.0
    cf = abs_peak / torch.clamp(rms, min=1e-12)
    return torch.cat([rms, mean, std, var, min_v, max_v, abs_peak, p2p, skew, kurt, cf], dim=1)


def run_mojo_benchmarks(
    batch_sizes: tuple[int, ...] = (1, 64, 256),
    signal_length: int = 20480,
    repeats: int = 10,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run controlled numerical agreement and timing benchmarks across backends."""
    rng = np.random.default_rng(42)
    lib, err = get_mojo_op_library()
    cuda_ok = torch.cuda.is_available()

    results: dict[str, Any] = {}
    summary_ops: dict[str, Any] = {}

    for b in batch_sizes:
        x_np = rng.normal(0.0, 0.12, size=(b, signal_length)).astype(np.float32)
        x_np_f64 = x_np.astype(np.float64)

        # Reference Python/SciPy timing + memory
        tracemalloc.start()
        t0 = time.perf_counter()
        ref = _python_ref_batch(x_np_f64)
        for _ in range(repeats - 1):
            _ = _python_ref_batch(x_np_f64)
        py_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
        _, py_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # PyTorch CPU timing
        x_cpu_t = torch.from_numpy(x_np)
        _ = _pytorch_time_stats_batch(x_cpu_t)
        t0 = time.perf_counter()
        for _ in range(repeats):
            pt_cpu_out = _pytorch_time_stats_batch(x_cpu_t)
        pt_cpu_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
        pt_cpu_diff = float(np.max(np.abs(pt_cpu_out.numpy() - ref)))

        entry: dict[str, Any] = {
            "batch_size": b,
            "signal_length": signal_length,
            "python_scipy_ms": round(py_ms, 4),
            "python_peak_tracemalloc_kb": round(py_peak_bytes / 1024.0, 2),
            "pytorch_cpu_ms": round(pt_cpu_ms, 4),
            "pytorch_cpu_max_abs_diff": pt_cpu_diff,
        }

        if cuda_ok:
            x_gpu_t = x_cpu_t.cuda()
            _ = _pytorch_time_stats_batch(x_gpu_t)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                pt_gpu_out = _pytorch_time_stats_batch(x_gpu_t)
            torch.cuda.synchronize()
            pt_gpu_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
            entry["pytorch_cuda_ms"] = round(pt_gpu_ms, 4)
            entry["pytorch_cuda_max_abs_diff"] = float(np.max(np.abs(pt_gpu_out.cpu().numpy() - ref)))

        if lib is not None:
            # Warmup compilation + JIT before timing
            mojo_cpu_out, mojo_cpu_backend = mojo_time_stats_batch(x_np, device="cpu", allow_fallback=False)
            t0 = time.perf_counter()
            for _ in range(repeats):
                mojo_cpu_out, _ = mojo_time_stats_batch(x_np, device="cpu", allow_fallback=False)
            mojo_cpu_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
            entry["mojo_cpu_backend"] = mojo_cpu_backend
            entry["mojo_cpu_ms"] = round(mojo_cpu_ms, 4)
            entry["mojo_cpu_max_abs_diff"] = float(np.max(np.abs(mojo_cpu_out - ref)))
            entry["mojo_cpu_speedup_vs_python"] = round(py_ms / max(mojo_cpu_ms, 1e-6), 2)

            if cuda_ok:
                mojo_gpu_out, mojo_gpu_backend = mojo_time_stats_batch(x_np, device="cuda", allow_fallback=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(repeats):
                    mojo_gpu_out, _ = mojo_time_stats_batch(x_np, device="cuda", allow_fallback=False)
                mojo_gpu_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
                entry["mojo_gpu_backend"] = mojo_gpu_backend
                entry["mojo_gpu_ms"] = round(mojo_gpu_ms, 4)
                entry["mojo_gpu_max_abs_diff"] = float(np.max(np.abs(mojo_gpu_out - ref)))
                entry["mojo_gpu_speedup_vs_python"] = round(py_ms / max(mojo_gpu_ms, 1e-6), 2)

        results[f"batch_{b}"] = entry

    # Also benchmark window RMS on batch 64
    b_win = 64
    x_win = rng.normal(0.0, 0.12, size=(b_win, signal_length)).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(repeats):
        trimmed = x_win[:, : (signal_length // 16) * 16].reshape(b_win, 16, -1)
        win_ref = np.sqrt(np.mean(np.square(trimmed.astype(np.float64)), axis=2))
    win_py_ms = ((time.perf_counter() - t0) / repeats) * 1000.0

    win_mojo_cpu, _ = mojo_window_rms_batch(x_win, num_windows=16, device="cpu")
    t0 = time.perf_counter()
    for _ in range(repeats):
        win_mojo_cpu, _ = mojo_window_rms_batch(x_win, num_windows=16, device="cpu")
    win_mojo_cpu_ms = ((time.perf_counter() - t0) / repeats) * 1000.0

    summary_ops["time_stats_b64"] = {
        "python_ms": results["batch_64"]["python_scipy_ms"],
        "mojo_ms": results["batch_64"].get("mojo_cpu_ms"),
    }
    summary_ops["window_rms_b64"] = {
        "python_ms": round(win_py_ms, 4),
        "mojo_ms": round(win_mojo_cpu_ms, 4),
        "max_abs_diff": float(np.max(np.abs(win_mojo_cpu - win_ref))),
    }
    if cuda_ok and "mojo_gpu_ms" in results["batch_64"]:
        summary_ops["time_stats_b64_gpu"] = {
            "python_ms": results["batch_64"]["pytorch_cuda_ms"],
            "mojo_ms": results["batch_64"]["mojo_gpu_ms"],
        }

    payload = {
        "mojo_available": lib is not None,
        "mojo_load_error": err,
        "cuda_available": cuda_ok,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "batches": results,
        "results": summary_ops,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
