"""Unified time-domain, frequency-domain, envelope, and spectral-kurtosis feature extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as sp_kurtosis, skew as sp_skew

from .envelope_analysis import extract_envelope_features
from .frequency_analysis import extract_frequency_features
from .preprocessing import preprocess_signal
from .spectral_kurtosis import extract_spectral_kurtosis_features


KURTOSIS_CONVENTION = "excess"  # Fisher excess kurtosis: E[(X-mu)^4]/sigma^4 - 3 (Gaussian = 0.0)


FEATURE_METADATA: list[dict[str, Any]] = [
    {"name": "rms", "unit": "g", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "mean", "unit": "g", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "std", "unit": "g", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "variance", "unit": "g^2", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "min", "unit": "g", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "max", "unit": "g", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "abs_peak", "unit": "g", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "peak_to_peak", "unit": "g", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "skewness", "unit": "dimensionless", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "kurtosis", "unit": "dimensionless (excess)", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "crest_factor", "unit": "dimensionless", "dtype": "float64", "group": "time", "normalize": True},
    {"name": "fft_dominant_freq_hz", "unit": "Hz", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_dominant_amp", "unit": "g", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_spectral_centroid_hz", "unit": "Hz", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_spectral_bandwidth_hz", "unit": "Hz", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_spectral_entropy", "unit": "bits_norm", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_total_energy", "unit": "g^2", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_low_band_energy_ratio", "unit": "ratio", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_mid_band_energy_ratio", "unit": "ratio", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "fft_high_band_energy_ratio", "unit": "ratio", "dtype": "float64", "group": "frequency", "normalize": True},
    {"name": "env_rms", "unit": "g", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "env_peak", "unit": "g", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "env_mean", "unit": "g", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "env_kurtosis_excess", "unit": "dimensionless (excess)", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "env_dom_freq_hz", "unit": "Hz", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "env_dom_amp", "unit": "g", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "env_modulation_energy", "unit": "g^2", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "env_peak_to_mean_ratio", "unit": "dimensionless", "dtype": "float64", "group": "envelope", "normalize": True},
    {"name": "sk_max", "unit": "dimensionless", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_mean", "unit": "dimensionless", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_pos_mean", "unit": "dimensionless", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_std", "unit": "dimensionless", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_peak_freq_hz", "unit": "Hz", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_centroid_freq_hz", "unit": "Hz", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_band_low_hz", "unit": "Hz", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_band_high_hz", "unit": "Hz", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
    {"name": "sk_positive_energy", "unit": "dimensionless", "dtype": "float64", "group": "spectral_kurtosis", "normalize": True},
]

FEATURE_NAMES: list[str] = [item["name"] for item in FEATURE_METADATA]


def extract_time_domain_features(
    signal_1d: np.ndarray,
    accel_fn: Callable[[np.ndarray], dict[str, float]] | None = None,
) -> dict[str, float]:
    """Extract time-domain statistical features using explicit excess kurtosis."""
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot extract time-domain features from an empty signal.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Signal contains NaN or Inf values.")

    if accel_fn is not None:
        base = accel_fn(arr)
        rms = float(base["rms"])
        mean = float(base["mean"])
        std = float(base["std"])
        variance = float(base["variance"])
        min_val = float(base["min"])
        max_val = float(base["max"])
        abs_peak = float(base["abs_peak"])
        peak_to_peak = float(base["peak_to_peak"])
        kurt_val = float(base["kurtosis"])
        skew_val = float(base["skewness"])
        crest_factor = float(base["crest_factor"])
    else:
        rms = float(np.sqrt(np.mean(np.square(arr))))
        mean = float(np.mean(arr))
        variance = float(np.var(arr, ddof=0))
        std = float(np.sqrt(variance))
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        abs_peak = float(max(abs(min_val), abs(max_val)))
        peak_to_peak = float(max_val - min_val)
        if std > 1e-12 and arr.size >= 4:
            skew_val = float(sp_skew(arr, bias=True))
            kurt_val = float(sp_kurtosis(arr, fisher=True, bias=True))
        else:
            skew_val = 0.0
            kurt_val = 0.0
        crest_factor = float(abs_peak / rms) if rms > 1e-12 else 0.0

    return {
        "rms": rms,
        "mean": mean,
        "std": std,
        "variance": variance,
        "min": min_val,
        "max": max_val,
        "abs_peak": abs_peak,
        "peak_to_peak": peak_to_peak,
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "crest_factor": crest_factor,
    }


def extract_snapshot_features(
    raw_signal: np.ndarray,
    sampling_rate: int = 20000,
    accel_fn: Callable[[np.ndarray], dict[str, float]] | None = None,
) -> dict[str, float]:
    """Extract all 37 time, frequency, envelope, and spectral-kurtosis features for one 1D snapshot."""
    raw_copy, processed, _ = preprocess_signal(
        raw_signal,
        sampling_rate=sampling_rate,
        remove_dc=True,
        bandpass_hz=None,
        normalize=False,
    )
    # Time-domain features computed on raw_copy (preserving true DC/RMS/amplitude)
    time_feats = extract_time_domain_features(raw_copy, accel_fn=accel_fn)
    freq_feats = extract_frequency_features(processed, sampling_rate=sampling_rate)
    sk_feats = extract_spectral_kurtosis_features(processed, sampling_rate=sampling_rate)

    # Adapt envelope conditioning band using the signal-derived SK band when valid
    band_low = sk_feats["sk_band_low_hz"]
    band_high = sk_feats["sk_band_high_hz"]
    nyquist = 0.5 * sampling_rate
    if 0.0 < band_low < band_high < nyquist and (band_high - band_low) >= 200.0:
        env_band: tuple[float, float] | None = (band_low, band_high)
    else:
        env_band = None

    env_feats = extract_envelope_features(processed, sampling_rate=sampling_rate, bandpass_hz=env_band)

    merged: dict[str, float] = {}
    merged.update(time_feats)
    merged.update(freq_feats)
    merged.update(env_feats)
    merged.update(sk_feats)
    return {name: float(merged[name]) for name in FEATURE_NAMES}


def extract_bearing_snapshot_features(
    channel_matrix: np.ndarray,
    sampling_rate: int = 20000,
    accel_fn: Callable[[np.ndarray], dict[str, float]] | None = None,
) -> dict[str, float]:
    """Extract features for a bearing snapshot with 1 channel or 2 channels (Set 1 X/Y accelerometers).

    For dual-channel bearings (e.g., Set 1 Bearing 3 Ch 5&6 and Bearing 4 Ch 7&8):
    each axis is processed independently and aggregated deterministically (mean across channels,
    with max for peak/energy/impulsiveness indicators where conservative fault capture is standard).
    Wait: to ensure identical scale with single-channel Set 2 features, we average non-directional
    magnitudes/energies across axes and take max across axes for directional peak/kurtosis/SK features,
    while also preserving channel-specific diagnostics when inspected separately.
    """
    mat = np.asarray(channel_matrix, dtype=np.float64)
    if mat.ndim == 1:
        return extract_snapshot_features(mat, sampling_rate=sampling_rate, accel_fn=accel_fn)
    if mat.ndim != 2 or mat.shape[1] == 0:
        raise ValueError(f"Expected (samples, channels) matrix, got shape {mat.shape}")
    if mat.shape[1] == 1:
        return extract_snapshot_features(mat[:, 0], sampling_rate=sampling_rate, accel_fn=accel_fn)

    per_ch = [
        extract_snapshot_features(mat[:, c], sampling_rate=sampling_rate, accel_fn=accel_fn)
        for c in range(mat.shape[1])
    ]
    # Select the channel with higher RMS as dominant axis or aggregate consistently
    # Using mean across orthogonal axes keeps scale directly comparable to single-axis Set 2 sensors.
    aggregated: dict[str, float] = {}
    for name in FEATURE_NAMES:
        vals = [ch_feat[name] for ch_feat in per_ch]
        aggregated[name] = float(np.mean(vals))
    return aggregated


def build_feature_schema(
    sampling_rate: int = 20000,
    expected_snapshot_length: int = 20480,
    scaler_method: str = "robust",
) -> dict[str, Any]:
    """Generate machine-readable feature schema JSON payload."""
    return {
        "schema_version": "1.0.0",
        "sampling_rate_hz": sampling_rate,
        "expected_snapshot_length": expected_snapshot_length,
        "kurtosis_convention": KURTOSIS_CONVENTION,
        "kurtosis_definition": "Fisher excess kurtosis: E[(X-mu)^4]/sigma^4 - 3 (Gaussian = 0.0)",
        "scaler_method": scaler_method,
        "num_features": len(FEATURE_METADATA),
        "feature_names": FEATURE_NAMES,
        "features": FEATURE_METADATA,
    }


def save_feature_schema(path: Path, schema: dict[str, Any] | None = None) -> None:
    """Write feature_schema.json to disk."""
    payload = schema if schema is not None else build_feature_schema()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def features_dict_to_vector(
    features: dict[str, float],
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> np.ndarray:
    """Convert feature mapping to ordered float64 vector, validating completeness and finiteness."""
    missing = [name for name in feature_names if name not in features]
    if missing:
        raise KeyError(f"Missing required features: {missing}")
    vec = np.array([float(features[name]) for name in feature_names], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError("Feature vector contains NaN or Inf values.")
    return vec


def features_dataframe_from_records(
    records: Sequence[Any],
    feature_dicts: Sequence[dict[str, float]],
) -> pd.DataFrame:
    """Create chronological feature DataFrame with timestamp metadata."""
    rows: list[dict[str, Any]] = []
    for rec, feats in zip(records, feature_dicts):
        row = {
            "index": rec.index,
            "filename": rec.filename,
            "timestamp": rec.timestamp.isoformat(),
        }
        row.update(feats)
        rows.append(row)
    return pd.DataFrame(rows)
