"""Benchmark PyTorch CPU, PyTorch CUDA, MAX CPU, and MAX GPU inference latency."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from MAX.execution.max_runner import MAXBearingRunner
from Training.health_index import BearingAutoencoder
from Training.train_gru import BearingRULGRU


def benchmark_max_vs_pytorch_inference(
    ae_model: BearingAutoencoder,
    gru_model: BearingRULGRU,
    seq_length: int,
    batch_size: int = 32,
    repeats: int = 20,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Compare end-to-end AE + GRU inference latency across PyTorch and MAX backends."""
    rng = np.random.default_rng(123)
    x_ae = rng.normal(0.0, 1.0, size=(batch_size, ae_model.input_dim)).astype(np.float32)
    x_gru = rng.normal(0.0, 1.0, size=(batch_size, seq_length, gru_model.input_dim)).astype(np.float32)

    ae_cpu = ae_model.eval().cpu()
    gru_cpu = gru_model.eval().cpu()
    x_ae_t = torch.from_numpy(x_ae)
    x_gru_t = torch.from_numpy(x_gru)

    # Warmup PyTorch CPU
    with torch.no_grad():
        _ = ae_cpu(x_ae_t)
        pt_cpu_ref = gru_cpu(x_gru_t).numpy()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            _ = ae_cpu(x_ae_t)
            _ = gru_cpu(x_gru_t)
    pytorch_cpu_ms = ((time.perf_counter() - t0) / repeats) * 1000.0

    results: dict[str, Any] = {
        "batch_size": batch_size,
        "seq_length": seq_length,
        "repeats": repeats,
        "pytorch_cpu_ms": round(pytorch_cpu_ms, 4),
        "pytorch_gpu_ms": None,
        "max_cpu_ms": None,
        "max_gpu_ms": None,
        "max_ms": None,
    }

    if torch.cuda.is_available():
        ae_gpu = BearingAutoencoder(**ae_cpu.get_arch_config()).cuda()
        ae_gpu.load_state_dict(ae_cpu.state_dict())
        ae_gpu.eval()
        gru_gpu = BearingRULGRU(**gru_cpu.get_arch_config()).cuda()
        gru_gpu.load_state_dict(gru_cpu.state_dict())
        gru_gpu.eval()
        xg_ae = x_ae_t.cuda()
        xg_gru = x_gru_t.cuda()
        with torch.no_grad():
            _ = ae_gpu(xg_ae)
            _ = gru_gpu(xg_gru)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(repeats):
                _ = ae_gpu(xg_ae)
                _ = gru_gpu(xg_gru)
        torch.cuda.synchronize()
        results["pytorch_gpu_ms"] = round(((time.perf_counter() - t0) / repeats) * 1000.0, 4)

    for prefer_gpu, key in ((False, "max_cpu_ms"), (True, "max_gpu_ms")):
        if prefer_gpu and not torch.cuda.is_available():
            continue
        try:
            runner = MAXBearingRunner(ae_cpu, gru_cpu, seq_length=seq_length, prefer_gpu=prefer_gpu)
            _ = runner.run_autoencoder_mse(x_ae)
            pred_max = runner.run_gru_rul(x_gru)
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = runner.run_autoencoder_mse(x_ae)
                _ = runner.run_gru_rul(x_gru)
            elapsed_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
            results[key] = round(elapsed_ms, 4)
            results[f"{key}_max_abs_diff"] = float(np.max(np.abs(pred_max - pt_cpu_ref)))
        except Exception as exc:
            results[f"{key}_error"] = f"{type(exc).__name__}: {exc}"

    results["max_ms"] = results["max_gpu_ms"] if results["max_gpu_ms"] is not None else results["max_cpu_ms"]

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
