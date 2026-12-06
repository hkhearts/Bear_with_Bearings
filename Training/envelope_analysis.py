"""Hilbert-transform envelope analysis and envelope spectrum features."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis as sp_kurtosis

from .frequency_analysis import compute_fft_spectrum


def compute_envelope_and_spectrum(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
    bandpass_hz: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Condition signal, compute Hilbert analytic envelope, and compute envelope FFT spectrum."""
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    if arr.size < 32:
        raise ValueError(f"Signal too short for envelope analysis: {arr.size} samples")
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")

    centered = arr - np.mean(arr)
    nyquist = 0.5 * sampling_rate

    if bandpass_hz is None:
        # High-frequency structural resonance conditioning band (defaults safely relative to Nyquist)
        low_hz = min(1000.0, 0.15 * nyquist)
        high_hz = min(9000.0, 0.90 * nyquist)
    else:
        low_hz, high_hz = bandpass_hz

    if 0.0 < low_hz < high_hz < nyquist and centered.size > 32:
        sos = sp_signal.butter(4, [low_hz / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
        filtered = sp_signal.sosfiltfilt(sos, centered)
    else:
        filtered = centered

    analytic = sp_signal.hilbert(filtered)
    envelope = np.abs(analytic)
    env_ac = envelope - np.mean(envelope)
    env_freqs, env_mags = compute_fft_spectrum(env_ac, sampling_rate=sampling_rate)

    return {
        "filtered_signal": filtered,
        "envelope": envelope,
        "env_freqs_hz": env_freqs,
        "env_magnitudes": env_mags,
        "bandpass_hz": (low_hz, high_hz),
    }


def extract_envelope_features(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
    bandpass_hz: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Extract time- and frequency-domain features from the Hilbert envelope."""
    res = compute_envelope_and_spectrum(
        signal_1d,
        sampling_rate=sampling_rate,
        bandpass_hz=bandpass_hz,
    )
    env = res["envelope"]
    env_freqs = res["env_freqs_hz"]
    env_mags = res["env_magnitudes"]

    env_rms = float(np.sqrt(np.mean(np.square(env))))
    env_peak = float(np.max(env))
    env_mean = float(np.mean(env))
    env_std = float(np.std(env))
    env_kurt = float(sp_kurtosis(env, fisher=True, bias=False)) if env_std > 1e-12 else 0.0

    # Restrict envelope spectrum inspection to fault-modulation band (5 Hz .. 1000 Hz)
    mod_mask = (env_freqs >= 5.0) & (env_freqs <= min(1000.0, 0.45 * sampling_rate))
    if np.any(mod_mask):
        sub_freqs = env_freqs[mod_mask]
        sub_mags = env_mags[mod_mask]
        dom_idx = int(np.argmax(sub_mags))
        dom_freq = float(sub_freqs[dom_idx])
        dom_amp = float(sub_mags[dom_idx])
        mod_energy = float(np.sum(np.square(sub_mags)))
        mod_mean = float(np.mean(sub_mags))
        peak_to_mean = float(dom_amp / max(mod_mean, 1e-12))
    else:
        dom_freq = 0.0
        dom_amp = 0.0
        mod_energy = 0.0
        peak_to_mean = 0.0

    return {
        "env_rms": env_rms,
        "env_peak": env_peak,
        "env_mean": env_mean,
        "env_kurtosis_excess": env_kurt,
        "env_dom_freq_hz": dom_freq,
        "env_dom_amp": dom_amp,
        "env_modulation_energy": mod_energy,
        "env_peak_to_mean_ratio": peak_to_mean,
    }
