"""Unit tests for FFT, Hilbert envelope, spectral kurtosis, and preprocessing."""

import numpy as np
import pytest

from Training.envelope_analysis import compute_envelope_and_spectrum, extract_envelope_features
from Training.frequency_analysis import compute_fft_spectrum, extract_frequency_features
from Training.preprocessing import inspect_signal_quality, preprocess_signal
from Training.segmentation import segment_signal
from Training.spectral_kurtosis import compute_spectral_kurtosis


def test_fft_identifies_planted_frequency() -> None:
    fs = 20000
    t = np.arange(20480) / fs
    # Bin 410 = 410 * 20000 / 20480 = 400.390625 Hz (exact FFT bin, no scalloping loss)
    f0 = 410.0 * fs / 20480.0
    sig = 0.8 * np.sin(2.0 * np.pi * f0 * t) + 0.2 * np.sin(2.0 * np.pi * 1500.0 * t)
    freqs, mags = compute_fft_spectrum(sig, sampling_rate=fs)
    feats = extract_frequency_features(sig, sampling_rate=fs)
    assert freqs.size == mags.size
    assert abs(feats["fft_dominant_freq_hz"] - f0) < 2.0
    assert abs(feats["fft_dominant_amp"] - 0.8) < 0.05


def test_envelope_detects_amplitude_modulation() -> None:
    fs = 20000
    t = np.arange(20480) / fs
    # 4 kHz carrier modulated at 120 Hz
    sig = (1.0 + 0.7 * np.sin(2.0 * np.pi * 120.0 * t)) * np.sin(2.0 * np.pi * 4000.0 * t)
    env_res = compute_envelope_and_spectrum(sig, sampling_rate=fs, bandpass_hz=(2500.0, 5500.0))
    feats = extract_envelope_features(sig, sampling_rate=fs, bandpass_hz=(2500.0, 5500.0))
    assert env_res["envelope"].shape == sig.shape
    assert abs(feats["env_dom_freq_hz"] - 120.0) < 3.0


def test_spectral_kurtosis_detects_impulsive_band() -> None:
    fs = 20000
    rng = np.random.default_rng(123)
    t = np.arange(20480) / fs
    sig = rng.normal(0.0, 0.05, size=20480)
    # Add sparse high-frequency impulsive bursts around 5 kHz
    for center in (0.15, 0.45, 0.75):
        burst = np.exp(-((t - center) / 0.004) ** 2) * np.sin(2.0 * np.pi * 5000.0 * t)
        sig += 1.5 * burst
    sk = compute_spectral_kurtosis(sig, sampling_rate=fs)
    assert sk["peak_sk"] > 1.0
    assert 3500.0 <= sk["peak_freq_hz"] <= 6500.0


def test_raw_preservation_and_segmentation() -> None:
    orig = np.array([1.0, 2.0, 3.0, 4.0] * 256, dtype=np.float64)
    orig_snapshot = orig.copy()
    raw_copy, proc, quality = preprocess_signal(orig, sampling_rate=20000, remove_dc=True)
    np.testing.assert_array_equal(orig, orig_snapshot)
    np.testing.assert_array_equal(raw_copy, orig_snapshot)
    assert abs(np.mean(proc)) < 1e-12
    assert quality.is_usable

    wins = segment_signal(orig, window_length=512, hop_length=256)
    assert wins.shape == (3, 512)

    with pytest.raises(ValueError):
        inspect_signal_quality(np.array([np.nan]))
        preprocess_signal(np.array([np.nan, 1.0]))
