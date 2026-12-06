"""Reusable inference engine supporting RAW, FEATURE, and HYBRID bearing RUL prediction."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from .feature_extraction import (
    FEATURE_NAMES,
    extract_bearing_snapshot_features,
    features_dict_to_vector,
)
from .health_index import compute_reconstruction_errors
from .model_loader import LoadedBearingRULBundle, load_trained_bundle
from .rul_label_generator import minutes_to_estimated_cycles
from .threshold_engine import (
    evaluate_sequence_statuses,
    evaluate_snapshot_status,
    resolve_effective_thresholds,
)
from .train_gru import predict_gru_with_uncertainty


def _parse_raw_input_to_feature_rows(
    raw_signal: Any,
    sampling_rate: int,
    expected_length: int | None = None,
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Convert raw vibration input (1D single, 2D (T, N) or (N, C), or 3D (T, N, C)) to feature rows."""
    arr = np.asarray(raw_signal, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("raw_signal must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw_signal contains NaN or Inf values.")

    snapshots: list[np.ndarray] = []
    if arr.ndim == 1:
        snapshots.append(arr[:, np.newaxis])
    elif arr.ndim == 2:
        # Distinguish (samples, channels<=2) single snapshot vs (T, samples) sequence of 1ch snapshots
        if arr.shape[1] <= 2 and arr.shape[0] >= 32:
            snapshots.append(arr)
        else:
            for t in range(arr.shape[0]):
                snapshots.append(arr[t][:, np.newaxis])
    elif arr.ndim == 3:
        for t in range(arr.shape[0]):
            snapshots.append(arr[t])
    else:
        raise ValueError(f"Unsupported raw_signal ndim={arr.ndim}; expected 1D, 2D, or 3D.")

    if expected_length is not None:
        for idx, snap in enumerate(snapshots):
            if snap.shape[0] < 64:
                raise ValueError(
                    f"Snapshot {idx} has {snap.shape[0]} samples; minimum 64 required for signal analysis."
                )

    feat_dicts = [
        extract_bearing_snapshot_features(snap, sampling_rate=sampling_rate)
        for snap in snapshots
    ]
    feat_matrix = np.stack([features_dict_to_vector(d, FEATURE_NAMES) for d in feat_dicts], axis=0)
    return feat_dicts, feat_matrix


def _parse_extracted_features(
    extracted_features: Any,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Validate and convert extracted_features (dict, list[dict], 1D or 2D array) to matrix."""
    if isinstance(extracted_features, dict):
        vec = features_dict_to_vector(extracted_features, feature_names)
        return [{k: float(extracted_features[k]) for k in feature_names}], vec[np.newaxis, :]

    if isinstance(extracted_features, (list, tuple)) and extracted_features and isinstance(
        extracted_features[0], dict
    ):
        dicts = []
        vecs = []
        for item in extracted_features:
            vec = features_dict_to_vector(item, feature_names)
            dicts.append({k: float(item[k]) for k in feature_names})
            vecs.append(vec)
        return dicts, np.stack(vecs, axis=0)

    arr = np.asarray(extracted_features, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("extracted_features must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("extracted_features contains NaN or Inf values.")
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"extracted_features must be 1D or 2D, got shape {arr.shape}")

    if arr.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature dimension mismatch: expected {len(feature_names)} features, got {arr.shape[1]}"
        )

    dicts = [
        {name: float(row[idx]) for idx, name in enumerate(feature_names)}
        for row in arr
    ]
    return dicts, arr


def _validate_hybrid_consistency(
    raw_dicts: Sequence[dict[str, float]],
    feat_dicts: Sequence[dict[str, float]],
) -> None:
    """Verify raw_signal-derived indicators agree with supplied extracted_features."""
    if len(raw_dicts) != len(feat_dicts):
        raise ValueError(
            f"HYBRID input length mismatch: raw_signal has {len(raw_dicts)} snapshots "
            f"while extracted_features has {len(feat_dicts)} rows."
        )
    check_keys = ("rms", "kurtosis", "abs_peak", "peak_to_peak")
    for idx, (r_d, f_d) in enumerate(zip(raw_dicts, feat_dicts)):
        for k in check_keys:
            if not np.isclose(r_d[k], f_d[k], rtol=1e-2, atol=1e-3):
                raise ValueError(
                    f"HYBRID consistency failure at index {idx} for {k!r}: "
                    f"raw_signal={r_d[k]:.6f} vs extracted_features={f_d[k]:.6f}"
                )


def predict_bearing_rul(
    raw_signal: Any = None,
    extracted_features: Any = None,
    sampling_rate: int = 20000,
    bearing_metadata: dict[str, Any] | None = None,
    threshold_mode: str = "automatic",
    manual_thresholds: dict[str, float] | None = None,
    models_dir: Path | str | None = None,
    bundle: LoadedBearingRULBundle | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Predict Bearing Remaining Useful Life, Health Index, and status in RAW, FEATURE, or HYBRID mode."""
    t_start = time.perf_counter()
    if raw_signal is None and extracted_features is None:
        raise ValueError("Provide raw_signal, extracted_features, or both.")
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")

    loaded = bundle if bundle is not None else load_trained_bundle(models_dir=models_dir, device=device)
    expected_features = loaded.feature_schema["feature_names"]
    expected_len = loaded.feature_schema.get("expected_snapshot_length", 20480)

    if raw_signal is not None and extracted_features is not None:
        input_mode = "HYBRID"
        raw_dicts, _ = _parse_raw_input_to_feature_rows(
            raw_signal, sampling_rate=sampling_rate, expected_length=expected_len
        )
        feat_dicts, feat_matrix = _parse_extracted_features(extracted_features, expected_features)
        _validate_hybrid_consistency(raw_dicts, feat_dicts)
    elif raw_signal is not None:
        input_mode = "RAW"
        feat_dicts, feat_matrix = _parse_raw_input_to_feature_rows(
            raw_signal, sampling_rate=sampling_rate, expected_length=expected_len
        )
    else:
        input_mode = "FEATURE"
        feat_dicts, feat_matrix = _parse_extracted_features(extracted_features, expected_features)

    # Optional pre-existing historical feature rows supplied via bearing_metadata
    if bearing_metadata and bearing_metadata.get("historical_features") is not None:
        _, hist_matrix = _parse_extracted_features(
            bearing_metadata["historical_features"], expected_features
        )
        feat_matrix = np.vstack([hist_matrix, feat_matrix])
        feat_dicts = [
            {name: float(row[idx]) for idx, name in enumerate(expected_features)}
            for row in feat_matrix
        ]

    # Autoencoder reconstruction error & calibrated Health Index
    scaled_ae = loaded.ae_scaler.transform(feat_matrix)
    ae_errors = compute_reconstruction_errors(loaded.autoencoder, scaled_ae, loaded.device)

    rms_series = np.array([d["rms"] for d in feat_dicts], dtype=np.float64)
    kurt_series = np.array([d["kurtosis"] for d in feat_dicts], dtype=np.float64)

    hi_out = loaded.health_index_calibrator.transform_sequence(
        ae_recon_error=ae_errors,
        rms=rms_series,
        kurtosis=kurt_series,
        apply_smoothing=(len(feat_dicts) > 1),
    )
    hi_series = hi_out["health_index"]

    eff_thresholds = resolve_effective_thresholds(
        loaded.threshold_config,
        threshold_mode=threshold_mode,
        manual_thresholds=manual_thresholds,
    )
    if len(feat_dicts) == 1:
        current_status = evaluate_snapshot_status(
            float(rms_series[-1]),
            float(kurt_series[-1]),
            eff_thresholds,
            health_index=float(hi_series[-1]),
        )
    else:
        statuses = evaluate_sequence_statuses(
            rms_series, kurt_series, eff_thresholds, health_index_series=hi_series
        )
        current_status = statuses[-1]

    seq_len = int(loaded.model_config["sequence_length"])
    nominal_rpm = float(
        (bearing_metadata or {}).get("nominal_rpm", loaded.model_config.get("nominal_rpm", 2000.0))
    )
    if nominal_rpm <= 0:
        raise ValueError(f"nominal_rpm must be positive, got {nominal_rpm}")

    rul_hours: float | None
    rul_minutes: float | None
    rul_cycles: float | None
    uncertainty_hours: float | None
    rul_available: bool
    rul_unavailable_reason: str | None

    if feat_matrix.shape[0] < seq_len:
        rul_available = False
        rul_hours = None
        rul_minutes = None
        rul_cycles = None
        uncertainty_hours = None
        rul_unavailable_reason = (
            f"GRU sequence model requires at least {seq_len} chronological snapshots; "
            f"received {feat_matrix.shape[0]}. Health Index, RMS, kurtosis, and threshold status "
            "are computed from the available snapshot(s)."
        )
    else:
        # Build GRU feature matrix: base 37 features + log1p(ae_recon_error) + health_index
        gru_raw = np.column_stack([feat_matrix, np.log1p(np.maximum(ae_errors, 0.0)), hi_series])
        gru_scaled = np.clip(loaded.gru_scaler.transform(gru_raw), -10.0, 10.0)
        latest_window = gru_scaled[-seq_len:][np.newaxis, :, :].astype(np.float32)

        val_rmse = float(loaded.model_config.get("val_rmse_hours", 0.0))
        preds, stds = predict_gru_with_uncertainty(
            loaded.gru,
            latest_window,
            loaded.device,
            baseline_val_rmse=val_rmse,
            mc_samples=15,
        )
        rul_available = True
        rul_unavailable_reason = None
        rul_hours = float(max(0.0, preds[0]))
        rul_minutes = float(rul_hours * 60.0)
        rul_cycles = float(minutes_to_estimated_cycles(rul_minutes, nominal_rpm=nominal_rpm))
        uncertainty_hours = float(stds[0])

    latency_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "input_mode": input_mode,
        "num_snapshots_processed": int(feat_matrix.shape[0]),
        "rul_available": rul_available,
        "rul_unavailable_reason": rul_unavailable_reason,
        "predicted_rul_hours": rul_hours,
        "predicted_rul_minutes": rul_minutes,
        "predicted_rul_cycles": rul_cycles,
        "cycles_assumption": f"Estimated shaft revolutions assuming constant {nominal_rpm:.0f} RPM (unknown machine downtime not excluded)",
        "health_index": float(hi_series[-1]),
        "ae_reconstruction_error": float(ae_errors[-1]),
        "rms": float(rms_series[-1]),
        "kurtosis": float(kurt_series[-1]),
        "kurtosis_convention": loaded.feature_schema.get("kurtosis_convention", "excess"),
        "current_status": current_status,
        "threshold_mode": eff_thresholds["mode"],
        "warning_thresholds": {
            "rms": eff_thresholds["warning_rms"],
            "kurtosis": eff_thresholds["warning_kurtosis"],
            "health_index": 60.0,
        },
        "critical_thresholds": {
            "rms": eff_thresholds["critical_rms"],
            "kurtosis": eff_thresholds["critical_kurtosis"],
            "health_index": 20.0,
        },
        "prediction_uncertainty": {
            "std_hours": uncertainty_hours,
            "std_minutes": None if uncertainty_hours is None else uncertainty_hours * 60.0,
            "method": "MC-dropout epistemic std combined in quadrature with Set 2 validation RMSE"
            if rul_available
            else "unavailable",
        },
        "bearing_metadata": bearing_metadata or {},
        "model_version": loaded.model_config.get("model_version", "unknown"),
        "inference_device": str(loaded.device),
        "inference_latency_ms": round(latency_ms, 3),
    }
