"""Publication-quality plotting suite generating all 18 required bearing prognostic figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .envelope_analysis import compute_envelope_and_spectrum
from .frequency_analysis import compute_fft_spectrum
from .spectral_kurtosis import compute_spectral_kurtosis


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
    }
)


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_raw_vibration_snapshots(
    early_sig: np.ndarray,
    mid_sig: np.ndarray,
    late_sig: np.ndarray,
    labels: tuple[str, str, str],
    sampling_rate: int,
    out_path: Path,
) -> str:
    """Plot 1: Raw vibration signals at early, middle, and late bearing life."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    t = np.arange(early_sig.size) / float(sampling_rate)
    for ax, sig, lbl, color in zip(
        axes, (early_sig, mid_sig, late_sig), labels, ("#1f77b4", "#ff7f0e", "#d62728")
    ):
        ax.plot(t, sig, linewidth=0.55, color=color, label=lbl)
        ax.set_ylabel("Accel (g)")
        ax.set_title(lbl)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Snapshot Time (s)")
    fig.suptitle("Set 2 Bearing 1 (Channel 1): Raw Vibration Snapshots Across Bearing Life", y=1.01)
    return _save_fig(fig, out_path)


def plot_rms_degradation(
    timestamps: Sequence[str],
    rms: np.ndarray,
    bearing_label: str,
    out_path: Path,
) -> str:
    """Plot 2: RMS degradation curve over chronological timestamps."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    dt = pd.to_datetime(list(timestamps))
    ax.plot(dt, rms, color="#1f77b4", linewidth=1.2, label=f"{bearing_label} RMS")
    ax.set_xlabel("Chronological Timestamp")
    ax.set_ylabel("RMS Vibration (g)")
    ax.set_title(f"{bearing_label}: RMS Degradation Over Chronological Timestamps")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    return _save_fig(fig, out_path)


def plot_kurtosis_degradation(
    timestamps: Sequence[str],
    kurtosis: np.ndarray,
    bearing_label: str,
    out_path: Path,
) -> str:
    """Plot 3: Excess kurtosis degradation curve over chronological timestamps."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    dt = pd.to_datetime(list(timestamps))
    ax.plot(dt, kurtosis, color="#9467bd", linewidth=1.1, label=f"{bearing_label} Excess Kurtosis")
    ax.set_xlabel("Chronological Timestamp")
    ax.set_ylabel("Excess Kurtosis (dimensionless)")
    ax.set_title(f"{bearing_label}: Excess Kurtosis Over Chronological Timestamps")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    return _save_fig(fig, out_path)


def plot_thresholds_overview(
    timestamps: Sequence[str],
    rms: np.ndarray,
    kurtosis: np.ndarray,
    threshold_cfg: dict[str, Any],
    bearing_label: str,
    out_path: Path,
) -> str:
    """Plot 4: RMS and kurtosis automatic thresholds with warning and critical regions."""
    dt = pd.to_datetime(list(timestamps))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.0), sharex=True)

    w_rms = threshold_cfg["warning_rms"]
    c_rms = threshold_cfg["critical_rms"]
    ax1.plot(dt, rms, color="#1f77b4", linewidth=1.1, label="RMS (g)")
    ax1.axhline(w_rms, color="#ff7f0e", linestyle="--", label=f"Warning RMS = {w_rms:.4f} g")
    ax1.axhline(c_rms, color="#d62728", linestyle="-.", label=f"Critical RMS = {c_rms:.4f} g")
    ax1.axhspan(w_rms, c_rms, color="#ff7f0e", alpha=0.10, label="Warning Zone")
    ymax1 = max(float(np.max(rms)) * 1.05, c_rms * 1.15)
    ax1.axhspan(c_rms, ymax1, color="#d62728", alpha=0.10, label="Critical Zone")
    ax1.set_ylim(bottom=0.0, top=ymax1)
    ax1.set_ylabel("RMS (g)")
    ax1.set_title(f"{bearing_label}: Automatic RMS Thresholds (Baseline idx 0..{threshold_cfg['baseline_end_idx']})")
    ax1.legend(loc="upper left", ncol=2)

    w_k = threshold_cfg["warning_kurtosis"]
    c_k = threshold_cfg["critical_kurtosis"]
    ax2.plot(dt, kurtosis, color="#9467bd", linewidth=1.1, label="Excess Kurtosis")
    ax2.axhline(w_k, color="#ff7f0e", linestyle="--", label=f"Warning Kurtosis = {w_k:.2f}")
    ax2.axhline(c_k, color="#d62728", linestyle="-.", label=f"Critical Kurtosis = {c_k:.2f}")
    ax2.axhspan(w_k, c_k, color="#ff7f0e", alpha=0.10)
    ymax2 = max(float(np.max(kurtosis)) * 1.05, c_k * 1.15)
    ax2.axhspan(c_k, ymax2, color="#d62728", alpha=0.10)
    ax2.set_ylim(top=ymax2)
    ax2.set_ylabel("Excess Kurtosis")
    ax2.set_xlabel("Chronological Timestamp")
    ax2.set_title(f"{bearing_label}: Automatic Excess Kurtosis Thresholds")
    ax2.legend(loc="upper left", ncol=2)
    fig.autofmt_xdate()
    return _save_fig(fig, out_path)


def plot_peak_and_crest_factor(
    timestamps: Sequence[str],
    abs_peak: np.ndarray,
    crest_factor: np.ndarray,
    bearing_label: str,
    out_path: Path,
) -> str:
    """Plot 5: Absolute peak and crest factor chronological trends."""
    dt = pd.to_datetime(list(timestamps))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    ax1.plot(dt, abs_peak, color="#2ca02c", linewidth=1.1, label="Absolute Peak (g)")
    ax1.set_ylabel("Absolute Peak (g)")
    ax1.set_title(f"{bearing_label}: Peak Amplitude & Crest Factor Trends")
    ax1.legend(loc="upper left")

    ax2.plot(dt, crest_factor, color="#8c564b", linewidth=1.1, label="Crest Factor (Peak / RMS)")
    ax2.set_ylabel("Crest Factor")
    ax2.set_xlabel("Chronological Timestamp")
    ax2.legend(loc="upper left")
    fig.autofmt_xdate()
    return _save_fig(fig, out_path)


def plot_fft_comparison(
    healthy_sig: np.ndarray,
    degraded_sig: np.ndarray,
    healthy_label: str,
    degraded_label: str,
    sampling_rate: int,
    out_path: Path,
) -> str:
    """Plot 6: Frequency spectrum comparison between healthy and degraded snapshots."""
    fh, mh = compute_fft_spectrum(healthy_sig - np.mean(healthy_sig), sampling_rate=sampling_rate)
    fd, md = compute_fft_spectrum(degraded_sig - np.mean(degraded_sig), sampling_rate=sampling_rate)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(fh, mh, linewidth=0.9, alpha=0.85, color="#1f77b4", label=f"Healthy ({healthy_label})")
    ax.plot(fd, md, linewidth=0.9, alpha=0.80, color="#d62728", label=f"Degraded ({degraded_label})")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (g)")
    ax.set_title("Set 2 Bearing 1: FFT Frequency Spectrum (Healthy vs Degraded)")
    ax.legend(loc="upper right")
    return _save_fig(fig, out_path)


def plot_envelope_spectrum_comparison(
    healthy_sig: np.ndarray,
    degraded_sig: np.ndarray,
    healthy_label: str,
    degraded_label: str,
    sampling_rate: int,
    out_path: Path,
) -> str:
    """Plot 7: Hilbert envelope spectrum comparing healthy and degraded snapshots."""
    eh = compute_envelope_and_spectrum(healthy_sig, sampling_rate=sampling_rate)
    ed = compute_envelope_and_spectrum(degraded_sig, sampling_rate=sampling_rate)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    mask_h = eh["env_freqs_hz"] <= 1000.0
    mask_d = ed["env_freqs_hz"] <= 1000.0
    ax.plot(
        eh["env_freqs_hz"][mask_h],
        eh["env_magnitudes"][mask_h],
        linewidth=1.0,
        color="#1f77b4",
        label=f"Healthy ({healthy_label})",
    )
    ax.plot(
        ed["env_freqs_hz"][mask_d],
        ed["env_magnitudes"][mask_d],
        linewidth=1.0,
        alpha=0.85,
        color="#d62728",
        label=f"Degraded ({degraded_label})",
    )
    ax.set_xlabel("Envelope Modulation Frequency (Hz)")
    ax.set_ylabel("Envelope Amplitude (g)")
    ax.set_title("Set 2 Bearing 1: Hilbert Envelope Spectrum (0 - 1,000 Hz)")
    ax.legend(loc="upper right")
    return _save_fig(fig, out_path)


def plot_spectral_kurtosis_analysis(
    healthy_sig: np.ndarray,
    degraded_sig: np.ndarray,
    healthy_label: str,
    degraded_label: str,
    sampling_rate: int,
    out_path: Path,
) -> str:
    """Plot 8: Spectral Kurtosis frequency distribution for healthy vs degraded snapshots."""
    sk_h = compute_spectral_kurtosis(healthy_sig, sampling_rate=sampling_rate)
    sk_d = compute_spectral_kurtosis(degraded_sig, sampling_rate=sampling_rate)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(sk_h["freqs_hz"], sk_h["sk_values"], linewidth=1.2, color="#1f77b4", label=f"Healthy ({healthy_label})")
    ax.plot(sk_d["freqs_hz"], sk_d["sk_values"], linewidth=1.2, color="#d62728", label=f"Degraded ({degraded_label})")
    low, high = sk_d["optimal_band_hz"]
    ax.axvspan(low, high, color="#d62728", alpha=0.12, label=f"Degraded Peak SK Band ({low:.0f}-{high:.0f} Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Spectral Kurtosis SK(f)")
    ax.set_title("Set 2 Bearing 1: STFT Spectral Kurtosis Frequency Analysis")
    ax.legend(loc="upper right")
    return _save_fig(fig, out_path)


def plot_autoencoder_loss(history: list[dict[str, float]], out_path: Path) -> str:
    """Plot 9: Autoencoder training and validation MSE reconstruction loss."""
    df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(df["epoch"], df["train_loss"], label="Train MSE Loss", color="#1f77b4")
    ax.plot(df["epoch"], df["val_loss"], label="Validation MSE Loss", color="#ff7f0e")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction Loss (MSE)")
    ax.set_title("Autoencoder Training & Validation Reconstruction Loss (Set 2 Bearing 1 Healthy Baseline)")
    ax.legend(loc="upper right")
    return _save_fig(fig, out_path)


def plot_autoencoder_reconstruction_timeline(
    timestamps: Sequence[str],
    recon_errors: np.ndarray,
    baseline_end_idx: int,
    out_path: Path,
) -> str:
    """Plot 10: Autoencoder reconstruction error across the complete Set 2 Bearing 1 timeline."""
    dt = pd.to_datetime(list(timestamps))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(dt, recon_errors, color="#d62728", linewidth=1.1, label="AE Reconstruction MSE")
    ax.axvline(dt[baseline_end_idx - 1], color="#2ca02c", linestyle="--", label="Healthy Baseline End")
    ax.set_yscale("log")
    ax.set_xlabel("Chronological Timestamp")
    ax.set_ylabel("Reconstruction Error (MSE, log scale)")
    ax.set_title("Set 2 Bearing 1: Autoencoder Reconstruction Error Over Complete Timeline")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    return _save_fig(fig, out_path)


def plot_health_index_curve(
    timestamps: Sequence[str],
    health_index: np.ndarray,
    bearing_label: str,
    out_path: Path,
) -> str:
    """Plot 11: Calibrated Health Index curve (100=Healthy, 0=EOL)."""
    dt = pd.to_datetime(list(timestamps))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(dt, health_index, color="#2ca02c", linewidth=1.4, label=f"{bearing_label} Health Index")
    ax.axhline(60.0, color="#ff7f0e", linestyle="--", label="Warning Health Index (60)")
    ax.axhline(20.0, color="#d62728", linestyle="-.", label="Critical Health Index (20)")
    ax.set_ylim(-2.0, 105.0)
    ax.set_xlabel("Chronological Timestamp")
    ax.set_ylabel("Health Index (0 - 100)")
    ax.set_title(f"{bearing_label}: Calibrated Autoencoder Health Index Over Time")
    ax.legend(loc="lower left")
    fig.autofmt_xdate()
    return _save_fig(fig, out_path)


def plot_gru_training_history(history: list[dict[str, float]], out_path: Path) -> str:
    """Plot 12: GRU training loss and chronological validation MAE/RMSE curves."""
    df = pd.DataFrame(history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(df["epoch"], df["train_loss"], label="Train SmoothL1 Loss", color="#1f77b4")
    ax1.plot(df["epoch"], df["val_loss"], label="Val SmoothL1 Loss", color="#ff7f0e")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("SmoothL1 Loss")
    ax1.set_title("GRU Training vs Validation Loss")
    ax1.legend()

    ax2.plot(df["epoch"], df["val_mae"], label="Val MAE (hours)", color="#2ca02c")
    ax2.plot(df["epoch"], df["val_rmse"], label="Val RMSE (hours)", color="#d62728")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Error (hours)")
    ax2.set_title("GRU Chronological Validation MAE & RMSE")
    ax2.legend()
    fig.suptitle("Set 2 Bearing 1: GRU Training & Chronological Validation History", y=1.02)
    return _save_fig(fig, out_path)


def plot_actual_vs_predicted_rul(
    timestamps: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bearing_label: str,
    out_path: Path,
    y_std: np.ndarray | None = None,
) -> str:
    """Plot 13 / 15: Actual vs predicted RUL over chronological timestamps."""
    dt = pd.to_datetime(list(timestamps))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dt, y_true, color="#1f77b4", linewidth=1.6, label="Actual RUL (hours)")
    ax.plot(dt, y_pred, color="#d62728", linewidth=1.4, linestyle="--", label="Predicted RUL (hours)")
    if y_std is not None:
        ax.fill_between(
            dt,
            np.maximum(0.0, y_pred - y_std),
            y_pred + y_std,
            color="#d62728",
            alpha=0.15,
            label="±1σ Uncertainty Band",
        )
    ax.set_xlabel("Chronological Timestamp")
    ax.set_ylabel("Remaining Useful Life (hours)")
    ax.set_title(f"{bearing_label}: Actual vs Predicted Remaining Useful Life")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    return _save_fig(fig, out_path)


def plot_rul_error_distribution(
    errors_hours: np.ndarray,
    bearing_label: str,
    out_path: Path,
) -> str:
    """Plot 14: RUL prediction error histogram (y_pred - y_true)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(errors_hours, bins=30, color="#1f77b4", alpha=0.78, edgecolor="black")
    ax.axvline(0.0, color="#2ca02c", linestyle="--", linewidth=1.4, label="Zero Error")
    ax.axvline(float(np.mean(errors_hours)), color="#d62728", linestyle="-.", linewidth=1.4, label=f"Mean Bias = {np.mean(errors_hours):.2f} h")
    ax.set_xlabel("Prediction Error (Predicted - Actual) [hours]")
    ax.set_ylabel("Snapshot Window Count")
    ax.set_title(f"{bearing_label}: RUL Prediction Error Distribution")
    ax.legend()
    return _save_fig(fig, out_path)


def plot_cross_bearing_comparison(
    eval_summary: dict[str, dict[str, Any]],
    out_path: Path,
) -> str:
    """Plot 16: Cross-bearing comparison across Set 2 Val, Set 1 Bearing 3, Set 1 Bearing 4."""
    labels = list(eval_summary.keys())
    maes = [eval_summary[k]["mae_hours"] for k in labels]
    rmses = [eval_summary[k]["rmse_hours"] for k in labels]
    r2s = [eval_summary[k]["r2"] for k in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    ax1.bar(x - width / 2, maes, width, label="MAE (hours)", color="#1f77b4")
    ax1.bar(x + width / 2, rmses, width, label="RMSE (hours)", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=12, ha="right")
    ax1.set_ylabel("Error (hours)")
    ax1.set_title("Cross-Bearing MAE & RMSE Comparison")
    ax1.legend()

    colors = ["#2ca02c" if r >= 0 else "#d62728" for r in r2s]
    ax2.bar(x, r2s, width=0.5, color=colors)
    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=12, ha="right")
    ax2.set_ylabel("R² Score")
    ax2.set_title("Cross-Bearing R² Comparison (Honest Generalization)")

    fig.suptitle("Cross-Bearing Evaluation: Set 2 Val vs Independent Set 1 Bearings 3 & 4", y=1.02)
    return _save_fig(fig, out_path)


def plot_benchmark_comparison(
    mojo_bench: dict[str, Any],
    max_bench: dict[str, Any],
    out_path: Path,
) -> str:
    """Plot 17: Execution latency comparison across Python/NumPy, Mojo, PyTorch, and MAX."""
    labels: list[str] = []
    times_ms: list[float] = []

    if mojo_bench.get("results"):
        for op_name, item in mojo_bench["results"].items():
            if "python_ms" in item:
                labels.append(f"{op_name} (Python)")
                times_ms.append(float(item["python_ms"]))
            if "mojo_ms" in item and item["mojo_ms"] is not None:
                labels.append(f"{op_name} (Mojo)")
                times_ms.append(float(item["mojo_ms"]))

    if max_bench.get("pytorch_cpu_ms") is not None:
        labels.append("Inference (PyTorch CPU)")
        times_ms.append(float(max_bench["pytorch_cpu_ms"]))
    if max_bench.get("pytorch_gpu_ms") is not None:
        labels.append("Inference (PyTorch CUDA)")
        times_ms.append(float(max_bench["pytorch_gpu_ms"]))
    if max_bench.get("max_ms") is not None:
        labels.append("Inference (Modular MAX)")
        times_ms.append(float(max_bench["max_ms"]))

    if not labels:
        labels = ["No benchmark data"]
        times_ms = [0.0]

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, times_ms, color="#1f77b4")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Execution Time per Call / Batch (ms)")
    ax.set_title("Python / PyTorch vs Mojo & MAX Execution Benchmark")
    return _save_fig(fig, out_path)


def plot_gpu_and_timing_report(
    timing_stats: dict[str, float],
    gpu_stats: dict[str, float],
    out_path: Path,
) -> str:
    """Plot 18: Stage execution durations and GPU peak VRAM usage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

    stages = list(timing_stats.keys())
    secs = [timing_stats[k] for k in stages]
    ax1.barh(np.arange(len(stages)), secs, color="#1f77b4")
    ax1.set_yticks(np.arange(len(stages)))
    ax1.set_yticklabels(stages)
    ax1.invert_yaxis()
    ax1.set_xlabel("Duration (seconds)")
    ax1.set_title("Pipeline Stage Execution Time")

    mem_labels = list(gpu_stats.keys())
    mem_vals = [gpu_stats[k] for k in mem_labels]
    ax2.bar(np.arange(len(mem_labels)), mem_vals, color="#2ca02c")
    ax2.set_xticks(np.arange(len(mem_labels)))
    ax2.set_xticklabels(mem_labels, rotation=15, ha="right")
    ax2.set_ylabel("GPU Memory (MB)")
    ax2.set_title("CUDA Peak & Allocated VRAM Usage (RTX 3050 8GB)")

    fig.suptitle("Compute Profiling: Training Time & GPU Memory Usage", y=1.02)
    return _save_fig(fig, out_path)
