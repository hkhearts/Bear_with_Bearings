"""STFT-based Spectral Kurtosis (Antoni 2006) for impulsive frequency band discovery."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sp_signal


def compute_spectral_kurtosis(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
    nperseg: int = 256,
    noverlap: int = 192,
) -> dict[str, Any]:
    """Compute frequency-dependent Spectral Kurtosis SK(f) = <|S|^4> / <|S|^2>^2 - 2.

    For stationary Gaussian noise, complex STFT magnitudes satisfy <|S|^4>/<|S|^2>^2 = 2,
    so SK(f) ~ 0. Transient bearing impacts produce positive SK(f) in excited resonance bands.
    """
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    if arr.size < 64:
        raise ValueError(f"Signal too short for spectral kurtosis: {arr.size} samples")
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")

    seg_len = min(nperseg, max(32, arr.size // 8))
    overlap = min(noverlap, seg_len - 1)
    centered = arr - np.mean(arr)

    freqs, times, stft_mat = sp_signal.stft(
        centered,
        fs=sampling_rate,
        window="hann",
        nperseg=seg_len,
        noverlap=overlap,
        boundary=None,
        padded=False,
    )
    mag_sq = np.square(np.abs(stft_mat))
    second_moment = np.mean(mag_sq, axis=1)
    fourth_moment = np.mean(np.square(mag_sq), axis=1)

    denom = np.square(second_moment)
    sk = np.zeros_like(second_moment)
    valid = denom > 1e-24
    sk[valid] = (fourth_moment[valid] / denom[valid]) - 2.0

    # Ignore DC (index 0) and near-Nyquist bin edge effects when selecting impulsive band
    search_mask = (freqs > 20.0) & (freqs < 0.95 * (0.5 * sampling_rate))
    if np.any(search_mask):
        candidate_indices = np.where(search_mask)[0]
        best_local = int(np.argmax(sk[candidate_indices]))
        peak_idx = int(candidate_indices[best_local])
    else:
        peak_idx = int(np.argmax(sk))

    peak_freq = float(freqs[peak_idx])
    peak_sk = float(sk[peak_idx])

    # Adaptive bandwidth selection around the peak SK bin where SK >= 50% of peak
    half_peak = max(0.5 * peak_sk, 0.1)
    above = np.where(sk >= half_peak)[0]
    if above.size > 0:
        # Select contiguous cluster containing peak_idx
        left = peak_idx
        while left > 0 and sk[left - 1] >= half_peak:
            left -= 1
        right = peak_idx
        while right < sk.size - 1 and sk[right + 1] >= half_peak:
            right += 1
        band_low = float(max(freqs[left], 20.0))
        band_high = float(min(freqs[right], 0.48 * sampling_rate))
        if band_high <= band_low:
            band_low = float(max(20.0, peak_freq - 500.0))
            band_high = float(min(0.48 * sampling_rate, peak_freq + 500.0))
    else:
        band_low = float(max(20.0, peak_freq - 500.0))
        band_high = float(min(0.48 * sampling_rate, peak_freq + 500.0))

    return {
        "freqs_hz": freqs,
        "times_s": times,
        "sk_values": sk,
        "peak_freq_hz": peak_freq,
        "peak_sk": peak_sk,
        "optimal_band_hz": (band_low, band_high),
    }


def extract_spectral_kurtosis_features(
    signal_1d: np.ndarray,
    sampling_rate: int = 20000,
) -> dict[str, float]:
    """Extract scalar spectral-kurtosis descriptors for a vibration snapshot."""
    res = compute_spectral_kurtosis(signal_1d, sampling_rate=sampling_rate)
    sk = res["sk_values"]
    freqs = res["freqs_hz"]
    band_low, band_high = res["optimal_band_hz"]

    pos_sk = np.maximum(sk, 0.0)
    mean_sk = float(np.mean(sk))
    pos_mean_sk = float(np.mean(pos_sk))
    std_sk = float(np.std(sk))
    sk_energy = float(np.sum(np.square(pos_sk)))

    # Weighted spectral kurtosis centroid across positive SK bins
    pos_sum = float(np.sum(pos_sk))
    sk_centroid = float(np.sum(freqs * pos_sk) / pos_sum) if pos_sum > 1e-12 else 0.0

    return {
        "sk_max": float(res["peak_sk"]),
        "sk_mean": mean_sk,
        "sk_pos_mean": pos_mean_sk,
        "sk_std": std_sk,
        "sk_peak_freq_hz": float(res["peak_freq_hz"]),
        "sk_centroid_freq_hz": sk_centroid,
        "sk_band_low_hz": band_low,
        "sk_band_high_hz": band_high,
        "sk_positive_energy": sk_energy,
    }
