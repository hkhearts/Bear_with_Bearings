"""Unit tests for Mojo CustomOpLibrary operations, MAX Graph parity, and raw dataset integrity."""

from pathlib import Path

import numpy as np
import pytest
import torch

from Mojo.python_bindings.mojo_ops import (
    TIME_STAT_NAMES,
    get_mojo_op_library,
    mojo_time_stats_batch,
    mojo_window_rms_batch,
)
from Training.config import PathConfig
from Training.feature_extraction import extract_time_domain_features


def test_mojo_time_stats_matches_python_reference() -> None:
    lib, _ = get_mojo_op_library()
    if lib is None:
        pytest.skip("Mojo CustomOpLibrary unavailable in current environment")

    rng = np.random.default_rng(101)
    signals = rng.normal(0.05, 0.15, size=(4, 20480)).astype(np.float32)

    ref = np.array(
        [[extract_time_domain_features(signals[i].astype(np.float64))[k] for k in TIME_STAT_NAMES] for i in range(4)]
    )

    cpu_out, cpu_backend = mojo_time_stats_batch(signals, device="cpu", allow_fallback=False)
    assert cpu_backend == "mojo_cpu"
    np.testing.assert_allclose(cpu_out, ref, rtol=1e-4, atol=1e-5)

    if torch.cuda.is_available():
        gpu_out, gpu_backend = mojo_time_stats_batch(signals, device="cuda", allow_fallback=False)
        assert gpu_backend == "mojo_cuda"
        np.testing.assert_allclose(gpu_out, ref, rtol=1e-4, atol=1e-5)


def test_mojo_window_rms_matches_numpy() -> None:
    lib, _ = get_mojo_op_library()
    if lib is None:
        pytest.skip("Mojo CustomOpLibrary unavailable in current environment")

    rng = np.random.default_rng(202)
    signals = rng.normal(0.0, 0.2, size=(3, 20480)).astype(np.float32)
    win_len = 20480 // 16
    ref = np.sqrt(np.mean(np.square(signals.reshape(3, 16, win_len).astype(np.float64)), axis=2))

    out, backend = mojo_window_rms_batch(signals, num_windows=16, device="cpu")
    assert backend == "mojo_cpu"
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6)


def test_raw_dataset_untouched_and_excluded_from_models() -> None:
    paths = PathConfig()
    if not (paths.raw_dir / "2nd_test").exists():
        pytest.skip("Raw dataset not present")
    assert len(list((paths.raw_dir / "2nd_test").iterdir())) == 984
    assert len(list((paths.raw_dir / "1st_test").iterdir())) == 2156
    assert len(list((paths.raw_dir / "4th_test" / "txt").iterdir())) == 6324
    # Raw dataset must never be placed inside Models/
    if paths.models_dir.exists():
        for entry in paths.models_dir.rglob("*"):
            assert "1st_test" not in entry.parts
            assert "2nd_test" not in entry.parts
            assert "4th_test" not in entry.parts
