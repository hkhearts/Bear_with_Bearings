"""Unit tests for RMS/kurtosis thresholds, manual overrides, and hysteresis."""

import numpy as np
import pytest

from Training.threshold_engine import (
    STATUS_CRITICAL,
    STATUS_HEALTHY,
    STATUS_WARNING,
    calibrate_thresholds,
    evaluate_sequence_statuses,
    resolve_effective_thresholds,
)


def test_automatic_and_manual_threshold_modes() -> None:
    rng = np.random.default_rng(5)
    rms = np.concatenate([rng.normal(0.08, 0.005, 100), np.linspace(0.09, 0.45, 50)])
    kurt = np.concatenate([rng.normal(0.1, 0.15, 100), np.linspace(0.5, 12.0, 50)])

    cfg, _ = calibrate_thresholds(rms, kurt)
    assert cfg.warning_rms < cfg.critical_rms
    assert cfg.warning_kurtosis < cfg.critical_kurtosis

    auto_eff = resolve_effective_thresholds(cfg, threshold_mode="automatic")
    assert auto_eff["warning_rms"] == cfg.warning_rms

    manual = {
        "warning_rms": 0.15,
        "critical_rms": 0.30,
        "warning_kurtosis": 3.0,
        "critical_kurtosis": 8.0,
    }
    man_eff = resolve_effective_thresholds(cfg, threshold_mode="manual", manual_thresholds=manual)
    assert man_eff["warning_rms"] == 0.15
    assert man_eff["critical_kurtosis"] == 8.0

    hyb_eff = resolve_effective_thresholds(
        cfg, threshold_mode="hybrid", manual_thresholds={"warning_rms": 0.095}
    )
    assert hyb_eff["warning_rms"] == 0.095
    assert hyb_eff["critical_rms"] == cfg.critical_rms

    with pytest.raises(ValueError):
        resolve_effective_thresholds(
            cfg,
            threshold_mode="hybrid",
            manual_thresholds={"warning_rms": 0.50, "critical_rms": 0.20},
        )


def test_hysteresis_suppresses_single_spike() -> None:
    eff = {
        "warning_rms": 0.15,
        "critical_rms": 0.30,
        "warning_kurtosis": 3.0,
        "critical_kurtosis": 8.0,
        "hysteresis_count": 3,
    }
    rms = [0.08, 0.08, 0.40, 0.08, 0.18, 0.19, 0.20, 0.35, 0.36, 0.37]
    kurt = [0.1] * len(rms)
    statuses = evaluate_sequence_statuses(rms, kurt, eff)
    assert statuses[2] == STATUS_HEALTHY  # Single spike ignored by hysteresis=3
    assert statuses[6] == STATUS_WARNING
    assert statuses[9] == STATUS_CRITICAL
