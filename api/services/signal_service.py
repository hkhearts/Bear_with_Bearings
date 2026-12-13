"""Signal visualization and spectral analysis adapter reusing Training & Mojo modules."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from Mojo.python_bindings.mojo_ops import TIME_STAT_NAMES, mojo_time_stats_batch
from Training.envelope_analysis import compute_envelope_and_spectrum
from Training.frequency_analysis import compute_fft_spectrum
from Training.spectral_kurtosis import compute_spectral_kurtosis


def downsample_minmax_for_display(signal_1d: np.ndarray, sampling_rate: int, max_points: int = 2000) -> dict[str, Any]:
    """Preserve min/max peaks when downsampling 20,480 samples for oscilloscope display.

    Never used for inference; inference always receives the full 20,480-sample array.
    """
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    n = arr.size
    if n <= max_points:
        t_ms = (np.arange(n, dtype=np.float64) / float(sampling_rate)) * 1000.0
        return {
            "time_ms": [round(float(v), 4) for v in t_ms],
            "amplitude": [round(float(v), 6) for v in arr],
            "original_samples": int(n),
            "displayed_points": int(n),
        }

    # Bucket min/max decimation preserves high-frequency impulse spikes cleanly
    num_buckets = max(1, max_points // 2)
    stride = n / float(num_buckets)
    t_out: list[float] = []
    y_out: list[float] = []
    for b in range(num_buckets):
        start = int(np.floor(b * stride))
        end = int(np.floor((b + 1) * stride))
        if end <= start:
            end = min(n, start + 1)
        seg = arr[start:end]
        i_min = start + int(np.argmin(seg))
        i_max = start + int(np.argmax(seg))
        if i_min <= i_max:
            t_out.extend([(i_min / sampling_rate) * 1000.0, (i_max / sampling_rate) * 1000.0])
            y_out.extend([float(arr[i_min]), float(arr[i_max])])
        else:
            t_out.extend([(i_max / sampling_rate) * 1000.0, (i_min / sampling_rate) * 1000.0])
            y_out.extend([float(arr[i_max]), float(arr[i_min])])

    return {
        "time_ms": [round(v, 4) for v in t_out],
        "amplitude": [round(v, 6) for v in y_out],
        "original_samples": int(n),
        "displayed_points": len(y_out),
    }


def _decimate_spectrum(freqs: np.ndarray, mags: np.ndarray, max_bins: int = 512) -> tuple[list[float], list[float]]:
    if freqs.size <= max_bins:
        return [round(float(f), 2) for f in freqs], [round(float(m), 6) for m in mags]
    # Max-pool magnitudes per bin group so spectral peaks are never smoothed away
    group = int(np.ceil(freqs.size / max_bins))
    f_out: list[float] = []
    m_out: list[float] = []
    for start in range(0, freqs.size, group):
        end = min(freqs.size, start + group)
        idx = start + int(np.argmax(mags[start:end]))
        f_out.append(round(float(freqs[idx]), 2))
        m_out.append(round(float(mags[idx]), 6))
    return f_out, m_out


def compute_snapshot_visual_signals(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
    max_waveform_points: int = 1600,
) -> dict[str, Any]:
    """Compute display waveform, FFT spectrum, Hilbert envelope spectrum, SK, and Mojo stats."""
    t0 = time.perf_counter()
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()

    waveform = downsample_minmax_for_display(arr, sampling_rate=sampling_rate, max_points=max_waveform_points)

    # Mojo time-domain stats (honestly records whether mojo_cpu/mojo_cuda or fallback ran)
    mojo_stats_mat, mojo_backend = mojo_time_stats_batch(arr, device="cpu", allow_fallback=True)
    mojo_time_stats = {
        name: round(float(mojo_stats_mat[0, idx]), 6)
        for idx, name in enumerate(TIME_STAT_NAMES)
    }

    # FFT Spectrum (Python/NumPy)
    fft_freqs, fft_mags = compute_fft_spectrum(arr, sampling_rate=sampling_rate)
    fft_f, fft_m = _decimate_spectrum(fft_freqs, fft_mags, max_bins=512)

    # Spectral Kurtosis (Python/SciPy STFT)
    sk_res = compute_spectral_kurtosis(arr, sampling_rate=sampling_rate)
    sk_f = [round(float(v), 2) for v in sk_res["freqs_hz"]]
    sk_v = [round(float(v), 4) for v in sk_res["sk_values"]]

    # Hilbert Envelope Spectrum conditioned on signal-derived SK band when valid
    band_low, band_high = sk_res["optimal_band_hz"]
    nyq = 0.5 * sampling_rate
    env_band = (band_low, band_high) if (0.0 < band_low < band_high < nyq and (band_high - band_low) >= 200.0) else None
    env_res = compute_envelope_and_spectrum(arr, sampling_rate=sampling_rate, bandpass_hz=env_band)
    env_mask = env_res["env_freqs_hz"] <= min(1200.0, 0.45 * sampling_rate)
    env_f, env_m = _decimate_spectrum(
        env_res["env_freqs_hz"][env_mask], env_res["env_magnitudes"][env_mask], max_bins=400
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "waveform": waveform,
        "fft_spectrum": {
            "freqs_hz": fft_f,
            "magnitudes": fft_m,
            "backend": "python_numpy_rfft",
        },
        "envelope_spectrum": {
            "freqs_hz": env_f,
            "magnitudes": env_m,
            "bandpass_hz": [round(float(env_res["bandpass_hz"][0]), 1), round(float(env_res["bandpass_hz"][1]), 1)],
            "backend": "python_scipy_hilbert",
        },
        "spectral_kurtosis": {
            "freqs_hz": sk_f,
            "sk_values": sk_v,
            "peak_freq_hz": round(float(sk_res["peak_freq_hz"]), 2),
            "peak_sk": round(float(sk_res["peak_sk"]), 4),
            "optimal_band_hz": [round(float(band_low), 1), round(float(band_high), 1)],
            "backend": "python_scipy_stft_sk",
        },
        "mojo_time_stats": {
            "values": mojo_time_stats,
            "backend": mojo_backend,
        },
        "signal_processing_ms": elapsed_ms,
    }
