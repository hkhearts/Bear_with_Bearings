"""FFT-based frequency-domain analysis for vibration snapshots."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_fft_spectrum(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-sided Hann-windowed amplitude spectrum (freqs_hz, magnitudes)."""
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    if arr.size < 8:
        raise ValueError(f"Signal too short for FFT analysis: {arr.size} samples")
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")

    centered = arr - np.mean(arr)
    window = np.hanning(centered.size)
    coherent_gain = float(np.sum(window)) / centered.size
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / sampling_rate)
    magnitudes = (2.0 / (centered.size * max(coherent_gain, 1e-12))) * np.abs(spectrum)
    magnitudes[0] *= 0.5
    if centered.size % 2 == 0:
        magnitudes[-1] *= 0.5
    return freqs, magnitudes


def extract_frequency_features(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
) -> dict[str, float]:
    """Extract interpretable frequency-domain descriptors from a vibration snapshot."""
    freqs, mags = compute_fft_spectrum(signal_1d, sampling_rate=sampling_rate)
    power = np.square(mags)
    total_energy = float(np.sum(power))
    eps = 1e-18

    if total_energy <= eps:
        return {
            "fft_dominant_freq_hz": 0.0,
            "fft_dominant_amp": 0.0,
            "fft_spectral_centroid_hz": 0.0,
            "fft_spectral_bandwidth_hz": 0.0,
            "fft_spectral_entropy": 0.0,
            "fft_total_energy": 0.0,
            "fft_low_band_energy_ratio": 0.0,
            "fft_mid_band_energy_ratio": 0.0,
            "fft_high_band_energy_ratio": 0.0,
        }

    # Exclude DC bin when identifying dominant oscillation frequency
    ac_mags = mags.copy()
    ac_mags[0] = 0.0
    dom_idx = int(np.argmax(ac_mags))
    dom_freq = float(freqs[dom_idx])
    dom_amp = float(ac_mags[dom_idx])

    norm_power = power / total_energy
    centroid = float(np.sum(freqs * norm_power))
    bandwidth = float(np.sqrt(np.sum(np.square(freqs - centroid) * norm_power)))

    nonzero = norm_power[norm_power > eps]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)) / max(np.log2(norm_power.size), 1.0))

    nyquist = 0.5 * sampling_rate
    low_mask = (freqs > 0.0) & (freqs <= 0.1 * nyquist)
    mid_mask = (freqs > 0.1 * nyquist) & (freqs <= 0.4 * nyquist)
    high_mask = freqs > 0.4 * nyquist

    return {
        "fft_dominant_freq_hz": dom_freq,
        "fft_dominant_amp": dom_amp,
        "fft_spectral_centroid_hz": centroid,
        "fft_spectral_bandwidth_hz": bandwidth,
        "fft_spectral_entropy": entropy,
        "fft_total_energy": total_energy,
        "fft_low_band_energy_ratio": float(np.sum(power[low_mask]) / total_energy),
        "fft_mid_band_energy_ratio": float(np.sum(power[mid_mask]) / total_energy),
        "fft_high_band_energy_ratio": float(np.sum(power[high_mask]) / total_energy),
    }


def spectrum_summary_payload(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
) -> dict[str, Any]:
    """Return full FFT arrays and summary metrics for plotting and reporting."""
    freqs, mags = compute_fft_spectrum(signal_1d, sampling_rate=sampling_rate)
    feats = extract_frequency_features(signal_1d, sampling_rate=sampling_rate)
    return {"freqs_hz": freqs, "magnitudes": mags, "features": feats}
