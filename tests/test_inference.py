"""Unit tests for RAW, FEATURE, HYBRID inference, input validation, and CPU portability."""

from pathlib import Path

import numpy as np
import pytest

from Training.checkpoint_manager import save_model_artifacts
from Training.feature_extraction import FEATURE_NAMES, extract_snapshot_features, save_feature_schema
from Training.health_index import BearingAutoencoder, HealthIndexCalibrator
from Training.inference_engine import predict_bearing_rul
from Training.model_loader import load_trained_bundle
from Training.preprocessing import fit_feature_scaler, save_scaler
from Training.rul_label_generator import minutes_to_estimated_cycles
from Training.threshold_engine import calibrate_thresholds, save_threshold_config
from Training.train_gru import BearingRULGRU


def _build_dummy_models_dir(tmp_path: Path, seq_len: int = 4) -> Path:
    models_dir = tmp_path / "Models"
    rng = np.random.default_rng(99)
    x_dummy = rng.normal(0.0, 1.0, size=(30, len(FEATURE_NAMES)))
    ae_scaler = fit_feature_scaler(x_dummy, method="robust")
    save_scaler(ae_scaler, models_dir / "scaler.pkl")

    gru_dummy = np.column_stack([x_dummy, rng.uniform(0.0, 0.2, 30), rng.uniform(40.0, 100.0, 30)])
    gru_scaler = fit_feature_scaler(gru_dummy, method="robust")
    save_scaler(gru_scaler, models_dir / "gru_scaler.pkl")

    save_feature_schema(models_dir / "feature_schema.json")
    t_cfg, _ = calibrate_thresholds(rng.normal(0.08, 0.01, 30), rng.normal(0.1, 0.1, 30))
    save_threshold_config(t_cfg, models_dir / "threshold_config.json")

    cal = HealthIndexCalibrator(
        healthy_ae_median=0.02,
        healthy_ae_scale=0.02,
        healthy_rms_median=0.08,
        healthy_rms_scale=0.02,
        healthy_kurt_median=0.1,
        healthy_kurt_scale=0.2,
        eol_score_reference=5.0,
        healthy_score_reference=0.5,
    )
    cal.save(models_dir / "health_index_config.json")

    ae = BearingAutoencoder(input_dim=len(FEATURE_NAMES), hidden_dims=(16, 8), latent_dim=4, dropout=0.0)
    gru = BearingRULGRU(input_dim=len(FEATURE_NAMES) + 2, hidden_dim=16, num_layers=1, dropout=0.0, fc_dim=8)
    save_model_artifacts(
        models_dir=models_dir,
        ae_state_dict=ae.state_dict(),
        ae_arch_config=ae.get_arch_config(),
        gru_state_dict=gru.state_dict(),
        gru_arch_config=gru.get_arch_config(),
        gru_feature_names=FEATURE_NAMES + ["ae_reconstruction_error", "health_index"],
        sequence_length=seq_len,
        rul_cap_hours=None,
        val_rmse_hours=4.0,
        nominal_rpm=2000.0,
        model_version="1.0.0-test",
        training_metadata={"seed": 99},
    )
    return models_dir


def test_raw_feature_and_hybrid_inference(tmp_path: Path) -> None:
    models_dir = _build_dummy_models_dir(tmp_path, seq_len=4)
    bundle = load_trained_bundle(models_dir=models_dir, device="cpu")

    rng = np.random.default_rng(12)
    seq_signals = rng.normal(0.0, 0.08, size=(4, 2048))
    feat_rows = [extract_snapshot_features(seq_signals[i], sampling_rate=20000) for i in range(4)]

    # RAW mode (sequence >= seq_len)
    out_raw = predict_bearing_rul(raw_signal=seq_signals, sampling_rate=20000, bundle=bundle)
    assert out_raw["input_mode"] == "RAW"
    assert out_raw["rul_available"] is True
    assert np.isfinite(out_raw["predicted_rul_hours"])
    assert np.isfinite(out_raw["health_index"])
    assert out_raw["inference_device"] == "cpu"
    assert np.isclose(
        out_raw["predicted_rul_cycles"],
        minutes_to_estimated_cycles(out_raw["predicted_rul_minutes"], 2000.0),
    )

    # FEATURE mode
    out_feat = predict_bearing_rul(extracted_features=feat_rows, bundle=bundle)
    assert out_feat["input_mode"] == "FEATURE"
    assert np.isclose(out_feat["predicted_rul_hours"], out_raw["predicted_rul_hours"], rtol=1e-5)

    # HYBRID mode
    out_hyb = predict_bearing_rul(
        raw_signal=seq_signals, extracted_features=feat_rows, sampling_rate=20000, bundle=bundle
    )
    assert out_hyb["input_mode"] == "HYBRID"
    assert np.isclose(out_hyb["predicted_rul_hours"], out_raw["predicted_rul_hours"], rtol=1e-5)

    # Single snapshot -> explicit unavailable RUL + reason, valid HI/status
    out_single = predict_bearing_rul(raw_signal=seq_signals[0], sampling_rate=20000, bundle=bundle)
    assert out_single["rul_available"] is False
    assert out_single["predicted_rul_hours"] is None
    assert "requires at least 4" in out_single["rul_unavailable_reason"]
    assert 0.0 <= out_single["health_index"] <= 100.0


def test_inference_rejects_invalid_inputs(tmp_path: Path) -> None:
    models_dir = _build_dummy_models_dir(tmp_path, seq_len=4)
    bundle = load_trained_bundle(models_dir=models_dir, device="cpu")

    with pytest.raises(ValueError):
        predict_bearing_rul(bundle=bundle)
    with pytest.raises(ValueError):
        predict_bearing_rul(raw_signal=np.array([]), bundle=bundle)
    with pytest.raises(ValueError):
        predict_bearing_rul(raw_signal=np.array([0.1, np.nan, 0.2] * 100), bundle=bundle)
    with pytest.raises(ValueError):
        predict_bearing_rul(raw_signal=np.ones(2048), sampling_rate=0, bundle=bundle)
    with pytest.raises(ValueError):
        predict_bearing_rul(extracted_features=np.ones((4, 10)), bundle=bundle)
    with pytest.raises(ValueError):
        # Mismatched HYBRID inputs
        predict_bearing_rul(
            raw_signal=np.ones((4, 2048)) * 0.1,
            extracted_features=np.zeros((4, len(FEATURE_NAMES))),
            bundle=bundle,
        )
