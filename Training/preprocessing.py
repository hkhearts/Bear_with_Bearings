"""Signal quality checks, raw-preserving preprocessing, and training-only feature scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import signal as sp_signal
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass
class SignalQualityReport:
    """Quality diagnostics for a single 1D vibration snapshot."""

    num_samples: int
    has_nan: bool
    has_inf: bool
    non_finite_count: int
    is_all_zero: bool
    is_flatline: bool
    outlier_count_mad: int
    outlier_fraction_mad: float
    mean: float
    std: float
    abs_max: float
    is_usable: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "has_nan": self.has_nan,
            "has_inf": self.has_inf,
            "non_finite_count": self.non_finite_count,
            "is_all_zero": self.is_all_zero,
            "is_flatline": self.is_flatline,
            "outlier_count_mad": self.outlier_count_mad,
            "outlier_fraction_mad": self.outlier_fraction_mad,
            "mean": self.mean,
            "std": self.std,
            "abs_max": self.abs_max,
            "is_usable": self.is_usable,
            "notes": self.notes,
        }


def inspect_signal_quality(
    signal_1d: np.ndarray,
    flatline_std_eps: float = 1e-12,
    mad_z_threshold: float = 6.0,
) -> SignalQualityReport:
    """Inspect a 1D vibration snapshot without modifying the original array."""
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    if arr.size == 0:
        return SignalQualityReport(
            num_samples=0,
            has_nan=False,
            has_inf=False,
            non_finite_count=0,
            is_all_zero=True,
            is_flatline=True,
            outlier_count_mad=0,
            outlier_fraction_mad=0.0,
            mean=0.0,
            std=0.0,
            abs_max=0.0,
            is_usable=False,
            notes=["Empty vibration array"],
        )

    has_nan = bool(np.isnan(arr).any())
    has_inf = bool(np.isinf(arr).any())
    finite_mask = np.isfinite(arr)
    non_finite_count = int(arr.size - int(np.sum(finite_mask)))
    notes: list[str] = []

    if non_finite_count > 0:
        notes.append(f"Detected {non_finite_count} non-finite sample(s)")

    finite_vals = arr[finite_mask]
    if finite_vals.size == 0:
        return SignalQualityReport(
            num_samples=int(arr.size),
            has_nan=has_nan,
            has_inf=has_inf,
            non_finite_count=non_finite_count,
            is_all_zero=False,
            is_flatline=True,
            outlier_count_mad=0,
            outlier_fraction_mad=0.0,
            mean=float("nan"),
            std=float("nan"),
            abs_max=float("nan"),
            is_usable=False,
            notes=notes + ["No finite values in signal"],
        )

    is_all_zero = bool(np.all(finite_vals == 0.0))
    std_val = float(np.std(finite_vals))
    mean_val = float(np.mean(finite_vals))
    abs_max = float(np.max(np.abs(finite_vals)))
    is_flatline = bool(std_val <= flatline_std_eps)

    if is_all_zero:
        notes.append("All-zero snapshot")
    elif is_flatline:
        notes.append(f"Near-flatline snapshot (std={std_val:.3e})")

    median = float(np.median(finite_vals))
    mad = float(np.median(np.abs(finite_vals - median)))
    if mad > 1e-12:
        robust_z = 0.67448975 * np.abs(finite_vals - median) / mad
        outlier_count = int(np.sum(robust_z > mad_z_threshold))
    else:
        outlier_count = 0
    outlier_fraction = float(outlier_count / max(1, finite_vals.size))

    is_usable = bool((non_finite_count == 0) and not is_all_zero)
    return SignalQualityReport(
        num_samples=int(arr.size),
        has_nan=has_nan,
        has_inf=has_inf,
        non_finite_count=non_finite_count,
        is_all_zero=is_all_zero,
        is_flatline=is_flatline,
        outlier_count_mad=outlier_count,
        outlier_fraction_mad=outlier_fraction,
        mean=mean_val,
        std=std_val,
        abs_max=abs_max,
        is_usable=is_usable,
        notes=notes,
    )


def preprocess_signal(
    raw_signal: np.ndarray,
    sampling_rate: int = 20000,
    remove_dc: bool = True,
    bandpass_hz: tuple[float, float] | None = None,
    normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray, SignalQualityReport]:
    """Return (raw_copy, processed_signal, quality_report) without altering input array."""
    raw_copy = np.asarray(raw_signal, dtype=np.float64).ravel().copy()
    quality = inspect_signal_quality(raw_copy)

    if raw_copy.size == 0:
        raise ValueError("Cannot preprocess an empty vibration signal.")
    if not np.all(np.isfinite(raw_copy)):
        raise ValueError(f"Signal contains {quality.non_finite_count} NaN/Inf values.")
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")

    processed = raw_copy.copy()
    if remove_dc:
        processed = processed - np.mean(processed)

    if bandpass_hz is not None:
        low_hz, high_hz = bandpass_hz
        nyquist = 0.5 * sampling_rate
        if not (0.0 < low_hz < high_hz < nyquist):
            raise ValueError(
                f"Invalid bandpass {bandpass_hz} for sampling_rate={sampling_rate} (nyquist={nyquist})"
            )
        sos = sp_signal.butter(4, [low_hz / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
        if processed.size > 27:
            processed = sp_signal.sosfiltfilt(sos, processed)

    if normalize:
        std = float(np.std(processed))
        if std > 1e-12:
            processed = (processed - float(np.mean(processed))) / std

    return raw_copy, processed, quality


def fit_feature_scaler(
    train_features: np.ndarray,
    method: str = "standard",
    feature_names: list[str] | tuple[str, ...] | None = None,
) -> RobustScaler | StandardScaler:
    """Fit a feature scaler strictly on training data with variance-floor stabilization."""
    arr = np.asarray(train_features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >=2 samples to fit scaler, got {arr.shape}")
    if method == "robust":
        scaler: RobustScaler | StandardScaler = RobustScaler()
        scaler.fit(arr)
        scaler.scale_ = np.maximum(scaler.scale_, 1e-3)
    elif method == "standard":
        scaler = StandardScaler()
        scaler.fit(arr)
        min_scales = np.full(arr.shape[1], 1e-3, dtype=np.float64)
        if feature_names is not None and len(feature_names) == arr.shape[1]:
            for idx, name in enumerate(feature_names):
                if name.endswith("_hz"):
                    min_scales[idx] = 500.0
                elif name == "mean":
                    min_scales[idx] = 0.05
        scaler.scale_ = np.maximum(scaler.scale_, min_scales)
    else:
        raise ValueError(f"Unsupported scaler method: {method!r}")
    return scaler


def save_scaler(scaler: Any, path: Path) -> None:
    """Persist fitted feature scaler."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: Path) -> Any:
    """Load persisted feature scaler."""
    return joblib.load(path)
