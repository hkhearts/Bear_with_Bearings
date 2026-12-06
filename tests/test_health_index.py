"""Unit tests for Autoencoder Health Index calibration and bounded monotonicity."""

import numpy as np

from Training.health_index import HealthIndexCalibrator, fit_health_index_calibrator


def test_health_index_bounded_and_directional() -> None:
    n = 120
    ae_err = np.concatenate([np.full(60, 0.02), np.linspace(0.02, 2.5, 60)])
    rms = np.concatenate([np.full(60, 0.08), np.linspace(0.08, 0.60, 60)])
    kurt = np.concatenate([np.full(60, 0.10), np.linspace(0.10, 10.0, 60)])

    calibrator = fit_health_index_calibrator(ae_err, rms, kurt, baseline_end_idx=60)
    out = calibrator.transform_sequence(ae_err, rms, kurt)
    hi = out["health_index"]

    assert hi.shape == (n,)
    assert np.all((hi >= 0.0) & (hi <= 100.0))
    assert hi[10] > 90.0
    assert hi[-1] < 15.0
    assert hi[10] > hi[-1]

    # Single-snapshot consistency
    hi_single = calibrator.transform_single(float(ae_err[10]), float(rms[10]), float(kurt[10]))
    assert 0.0 <= hi_single <= 100.0
    assert isinstance(HealthIndexCalibrator.from_dict(calibrator.to_dict()), HealthIndexCalibrator)
