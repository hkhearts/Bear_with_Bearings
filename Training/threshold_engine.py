"""Configurable RMS and kurtosis health threshold engine with baseline discovery and hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


STATUS_HEALTHY = "HEALTHY"
STATUS_WARNING = "WARNING"
STATUS_CRITICAL = "CRITICAL"


@dataclass
class ThresholdConfig:
    """Automatic and manual threshold configuration for bearing health status."""

    method: str
    baseline_start_idx: int
    baseline_end_idx: int
    baseline_count: int
    rms_stats: dict[str, float]
    kurtosis_stats: dict[str, float]
    warning_rms: float
    critical_rms: float
    warning_kurtosis: float
    critical_kurtosis: float
    hysteresis_count: int = 3
    std_warning_k: float = 3.0
    std_critical_k: float = 6.0
    quantile_warning: float = 0.99
    quantile_critical: float = 0.999

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "baseline_start_idx": self.baseline_start_idx,
            "baseline_end_idx": self.baseline_end_idx,
            "baseline_count": self.baseline_count,
            "rms_stats": self.rms_stats,
            "kurtosis_stats": self.kurtosis_stats,
            "warning_rms": self.warning_rms,
            "critical_rms": self.critical_rms,
            "warning_kurtosis": self.warning_kurtosis,
            "critical_kurtosis": self.critical_kurtosis,
            "hysteresis_count": self.hysteresis_count,
            "std_warning_k": self.std_warning_k,
            "std_critical_k": self.std_critical_k,
            "quantile_warning": self.quantile_warning,
            "quantile_critical": self.quantile_critical,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ThresholdConfig":
        return cls(**payload)


def detect_healthy_baseline_interval(
    rms_series: np.ndarray,
    kurtosis_series: np.ndarray,
    min_fraction: float = 0.20,
    max_fraction: float = 0.55,
    window: int = 25,
) -> tuple[int, int, dict[str, Any]]:
    """Identify a verified stable early-life healthy baseline segment from chronological trends.

    Instead of blindly picking an arbitrary fixed percentage, inspects rolling RMS and kurtosis
    stability from the start of the run and ends the baseline before sustained drift begins.
    """
    rms = np.asarray(rms_series, dtype=np.float64)
    kurt = np.asarray(kurtosis_series, dtype=np.float64)
    n = rms.size
    if n < 30:
        end_idx = max(1, int(n * 0.5))
        return 0, end_idx, {"reason": "short_series_fallback", "end_idx": end_idx}

    # Initial reference core (first min_fraction of chronological samples)
    core_end = max(window, int(np.floor(n * min_fraction)))
    core_end = min(core_end, n - 1)
    max_end = max(core_end + 1, int(np.floor(n * max_fraction)))

    core_rms_med = float(np.median(rms[:core_end]))
    core_rms_mad = float(np.median(np.abs(rms[:core_end] - core_rms_med))) * 1.4826
    core_rms_std = max(float(np.std(rms[:core_end])), core_rms_mad, 1e-6)

    core_kurt_med = float(np.median(kurt[:core_end]))
    core_kurt_mad = float(np.median(np.abs(kurt[:core_end] - core_kurt_med))) * 1.4826
    core_kurt_std = max(float(np.std(kurt[:core_end])), core_kurt_mad, 1e-4)

    # Extend baseline while rolling mean stays within 2.5 robust stds of core reference
    rms_limit = core_rms_med + 2.5 * core_rms_std
    kurt_limit = core_kurt_med + 3.0 * core_kurt_std

    selected_end = core_end
    consecutive_drift = 0
    for idx in range(core_end, max_end):
        w_start = max(0, idx - window + 1)
        roll_rms = float(np.median(rms[w_start : idx + 1]))
        roll_kurt = float(np.median(kurt[w_start : idx + 1]))
        if roll_rms > rms_limit or roll_kurt > kurt_limit:
            consecutive_drift += 1
            if consecutive_drift >= 5:
                selected_end = max(core_end, idx - 4)
                break
        else:
            consecutive_drift = 0
            selected_end = idx + 1

    diagnostics = {
        "core_end": core_end,
        "max_end": max_end,
        "selected_end": selected_end,
        "selected_fraction": round(selected_end / n, 4),
        "core_rms_median": core_rms_med,
        "core_rms_robust_std": core_rms_std,
        "core_kurtosis_median": core_kurt_med,
        "core_kurtosis_robust_std": core_kurt_std,
    }
    return 0, selected_end, diagnostics


def _compute_series_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": med,
        "mad_std": mad,
        "q95": float(np.quantile(arr, 0.95)),
        "q99": float(np.quantile(arr, 0.99)),
        "q999": float(np.quantile(arr, 0.999)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def calibrate_thresholds(
    rms_series: np.ndarray,
    kurtosis_series: np.ndarray,
    baseline_start_idx: int | None = None,
    baseline_end_idx: int | None = None,
    method: str = "auto_validated",
    std_warning_k: float = 3.0,
    std_critical_k: float = 6.0,
    quantile_warning: float = 0.99,
    quantile_critical: float = 0.999,
    hysteresis_count: int = 3,
) -> tuple[ThresholdConfig, dict[str, Any]]:
    """Compute and validate statistical/robust thresholds on the Set 2 Bearing 1 healthy baseline."""
    rms = np.asarray(rms_series, dtype=np.float64)
    kurt = np.asarray(kurtosis_series, dtype=np.float64)

    if baseline_start_idx is None or baseline_end_idx is None:
        b_start, b_end, diag = detect_healthy_baseline_interval(rms, kurt)
    else:
        b_start, b_end = baseline_start_idx, baseline_end_idx
        diag = {"reason": "explicit_interval", "selected_end": b_end}

    base_rms = rms[b_start:b_end]
    base_kurt = kurt[b_start:b_end]
    rms_stats = _compute_series_stats(base_rms)
    kurt_stats = _compute_series_stats(base_kurt)

    # Candidate A: parametric mean + k * std
    param_warn_rms = rms_stats["mean"] + std_warning_k * rms_stats["std"]
    param_crit_rms = rms_stats["mean"] + std_critical_k * rms_stats["std"]
    param_warn_kurt = kurt_stats["mean"] + std_warning_k * kurt_stats["std"]
    param_crit_kurt = kurt_stats["mean"] + std_critical_k * kurt_stats["std"]

    # Candidate B: robust median + k * MAD_std / quantile hybrid
    robust_scale_rms = max(rms_stats["mad_std"], 1e-6)
    robust_scale_kurt = max(kurt_stats["mad_std"], 1e-4)
    robust_warn_rms = max(
        float(np.quantile(base_rms, quantile_warning)),
        rms_stats["median"] + std_warning_k * robust_scale_rms,
    )
    robust_crit_rms = max(
        float(np.quantile(base_rms, quantile_critical)) * 1.15,
        rms_stats["median"] + std_critical_k * robust_scale_rms,
    )
    robust_warn_kurt = max(
        float(np.quantile(base_kurt, quantile_warning)),
        kurt_stats["median"] + (std_warning_k + 1.0) * robust_scale_kurt,
    )
    robust_crit_kurt = max(
        float(np.quantile(base_kurt, quantile_critical)) * 1.15,
        kurt_stats["median"] + (std_critical_k + 2.0) * robust_scale_kurt,
    )

    # Validate false-alarm rate on healthy baseline for both candidates
    def _false_alarm_rate(w_r: float, w_k: float) -> float:
        alarms = (base_rms >= w_r) | (base_kurt >= w_k)
        return float(np.mean(alarms))

    param_fa = _false_alarm_rate(param_warn_rms, param_warn_kurt)
    robust_fa = _false_alarm_rate(robust_warn_rms, robust_warn_kurt)

    if method == "parametric":
        chosen_method = "parametric"
        w_rms, c_rms = param_warn_rms, param_crit_rms
        w_kurt, c_kurt = param_warn_kurt, param_crit_kurt
    elif method == "robust":
        chosen_method = "robust"
        w_rms, c_rms = robust_warn_rms, robust_crit_rms
        w_kurt, c_kurt = robust_warn_kurt, robust_crit_kurt
    else:
        # Select candidate with lower false-alarm rate on healthy baseline (prefer robust on tie)
        if robust_fa <= param_fa:
            chosen_method = "robust_quantile_mad"
            w_rms, c_rms = robust_warn_rms, robust_crit_rms
            w_kurt, c_kurt = robust_warn_kurt, robust_crit_kurt
        else:
            chosen_method = "mean_plus_k_std"
            w_rms, c_rms = param_warn_rms, param_crit_rms
            w_kurt, c_kurt = param_warn_kurt, param_crit_kurt

    cfg = ThresholdConfig(
        method=chosen_method,
        baseline_start_idx=int(b_start),
        baseline_end_idx=int(b_end),
        baseline_count=int(b_end - b_start),
        rms_stats=rms_stats,
        kurtosis_stats=kurt_stats,
        warning_rms=float(w_rms),
        critical_rms=float(c_rms),
        warning_kurtosis=float(w_kurt),
        critical_kurtosis=float(c_kurt),
        hysteresis_count=int(hysteresis_count),
        std_warning_k=float(std_warning_k),
        std_critical_k=float(std_critical_k),
        quantile_warning=float(quantile_warning),
        quantile_critical=float(quantile_critical),
    )

    validation_summary = {
        "baseline_diagnostics": diag,
        "parametric_false_alarm_rate": param_fa,
        "robust_false_alarm_rate": robust_fa,
        "selected_method": chosen_method,
    }
    return cfg, validation_summary


def resolve_effective_thresholds(
    base_config: ThresholdConfig,
    threshold_mode: str = "automatic",
    manual_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Resolve effective warning/critical thresholds under automatic, manual, or hybrid mode."""
    mode = threshold_mode.lower().strip()
    if mode not in {"automatic", "manual", "hybrid"}:
        raise ValueError(f"Unsupported threshold_mode {threshold_mode!r}. Expected automatic|manual|hybrid.")

    eff = {
        "mode": mode,
        "warning_rms": base_config.warning_rms,
        "critical_rms": base_config.critical_rms,
        "warning_kurtosis": base_config.warning_kurtosis,
        "critical_kurtosis": base_config.critical_kurtosis,
        "hysteresis_count": base_config.hysteresis_count,
    }

    if mode == "manual":
        if not manual_thresholds:
            raise ValueError("manual_thresholds dictionary is required when threshold_mode='manual'.")
        required = ("warning_rms", "critical_rms", "warning_kurtosis", "critical_kurtosis")
        missing = [k for k in required if k not in manual_thresholds]
        if missing:
            raise KeyError(f"Manual thresholds missing required keys: {missing}")
        for k in required:
            eff[k] = float(manual_thresholds[k])
    elif mode == "hybrid" and manual_thresholds:
        for k in ("warning_rms", "critical_rms", "warning_kurtosis", "critical_kurtosis", "hysteresis_count"):
            if k in manual_thresholds and manual_thresholds[k] is not None:
                eff[k] = float(manual_thresholds[k]) if k != "hysteresis_count" else int(manual_thresholds[k])

    if eff["critical_rms"] < eff["warning_rms"]:
        raise ValueError("critical_rms must be >= warning_rms.")
    if eff["critical_kurtosis"] < eff["warning_kurtosis"]:
        raise ValueError("critical_kurtosis must be >= warning_kurtosis.")
    return eff


def evaluate_snapshot_status(
    rms: float,
    kurtosis: float,
    thresholds: dict[str, float],
    health_index: float | None = None,
) -> str:
    """Evaluate single-snapshot bearing status from RMS, kurtosis, and optional Health Index."""
    is_crit = (rms >= thresholds["critical_rms"]) or (kurtosis >= thresholds["critical_kurtosis"])
    if health_index is not None and health_index <= 20.0:
        is_crit = True
    if is_crit:
        return STATUS_CRITICAL

    is_warn = (rms >= thresholds["warning_rms"]) or (kurtosis >= thresholds["warning_kurtosis"])
    if health_index is not None and health_index <= 60.0:
        is_warn = True
    if is_warn:
        return STATUS_WARNING
    return STATUS_HEALTHY


def evaluate_sequence_statuses(
    rms_series: Sequence[float],
    kurtosis_series: Sequence[float],
    thresholds: dict[str, float],
    health_index_series: Sequence[float] | None = None,
) -> list[str]:
    """Evaluate status across a chronological trajectory using persistence/hysteresis."""
    hyst = max(1, int(thresholds.get("hysteresis_count", 3)))
    statuses: list[str] = []
    current_state = STATUS_HEALTHY
    warn_streak = 0
    crit_streak = 0
    healthy_streak = 0

    for i, (r, k) in enumerate(zip(rms_series, kurtosis_series)):
        hi = None if health_index_series is None else float(health_index_series[i])
        raw_status = evaluate_snapshot_status(float(r), float(k), thresholds, health_index=hi)

        if raw_status == STATUS_CRITICAL:
            crit_streak += 1
            warn_streak += 1
            healthy_streak = 0
        elif raw_status == STATUS_WARNING:
            warn_streak += 1
            crit_streak = 0
            healthy_streak = 0
        else:
            healthy_streak += 1
            warn_streak = 0
            crit_streak = 0

        if crit_streak >= hyst:
            current_state = STATUS_CRITICAL
        elif warn_streak >= hyst and current_state != STATUS_CRITICAL:
            current_state = STATUS_WARNING
        elif healthy_streak >= hyst and current_state == STATUS_WARNING:
            current_state = STATUS_HEALTHY

        statuses.append(current_state)
    return statuses


def save_threshold_config(cfg: ThresholdConfig, path: Path) -> None:
    """Save threshold_config.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")


def load_threshold_config(path: Path) -> ThresholdConfig:
    """Load threshold_config.json."""
    return ThresholdConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
