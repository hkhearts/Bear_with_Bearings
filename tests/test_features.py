"""Unit tests for RMS, excess kurtosis, crest factor, and unified feature extraction."""

import numpy as np
import pytest

from Training.feature_extraction import (
    FEATURE_NAMES,
    KURTOSIS_CONVENTION,
    extract_bearing_snapshot_features,
    extract_snapshot_features,
    extract_time_domain_features,
    features_dict_to_vector,
)


def test_rms_kurtosis_and_crest_factor_analytical() -> None:
    # Pure sine wave of amplitude A: RMS = A/sqrt(2), excess kurtosis = -1.5, crest factor = sqrt(2)
    t = np.linspace(0, 1.0, 20480, endpoint=False)
    amp = 2.5
    sig = amp * np.sin(2.0 * np.pi * 100.0 * t)
    feats = extract_time_domain_features(sig)

    assert KURTOSIS_CONVENTION == "excess"
    assert np.isclose(feats["rms"], amp / np.sqrt(2.0), rtol=1e-3)
    assert np.isclose(feats["abs_peak"], amp, rtol=1e-3)
    assert np.isclose(feats["crest_factor"], np.sqrt(2.0), rtol=1e-3)
    assert np.isclose(feats["kurtosis"], -1.5, atol=1e-2)


def test_snapshot_feature_vector_completeness() -> None:
    rng = np.random.default_rng(7)
    sig = rng.normal(0.0, 0.1, size=20480)
    feats = extract_snapshot_features(sig, sampling_rate=20000)
    assert list(feats.keys()) == FEATURE_NAMES
    vec = features_dict_to_vector(feats)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))


def test_dual_channel_bearing_aggregation() -> None:
    rng = np.random.default_rng(11)
    dual = rng.normal(0.0, 0.15, size=(20480, 2))
    feats = extract_bearing_snapshot_features(dual, sampling_rate=20000)
    assert len(feats) == len(FEATURE_NAMES)
    assert all(np.isfinite(v) for v in feats.values())


def test_invalid_feature_inputs_raise() -> None:
    with pytest.raises(ValueError):
        extract_time_domain_features(np.array([]))
    with pytest.raises(ValueError):
        extract_time_domain_features(np.array([0.1, np.nan, 0.2]))
