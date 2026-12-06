"""Unit tests for checkpoint saving/restoration and leakage-free training/evaluation separation."""

from pathlib import Path

import numpy as np
import torch

from Training.checkpoint_manager import save_model_artifacts
from Training.feature_extraction import FEATURE_NAMES, save_feature_schema
from Training.health_index import BearingAutoencoder, HealthIndexCalibrator
from Training.model_loader import load_trained_bundle
from Training.preprocessing import fit_feature_scaler, save_scaler
from Training.threshold_engine import calibrate_thresholds, save_threshold_config
from Training.train_gru import BearingRULGRU, predict_gru_with_uncertainty
from Training.validation import validate_no_temporal_leakage


def test_checkpoint_restoration_matches_in_memory_predictions(tmp_path: Path) -> None:
    models_dir = tmp_path / "Models"
    rng = np.random.default_rng(42)

    base_feats = rng.normal(0.0, 1.0, size=(60, len(FEATURE_NAMES)))
    ae_scaler = fit_feature_scaler(base_feats, method="robust")
    save_scaler(ae_scaler, models_dir / "scaler.pkl")

    gru_raw = np.column_stack([base_feats, rng.uniform(0.0, 0.1, 60), rng.uniform(50.0, 100.0, 60)])
    gru_scaler = fit_feature_scaler(gru_raw, method="robust")
    save_scaler(gru_scaler, models_dir / "gru_scaler.pkl")

    save_feature_schema(models_dir / "feature_schema.json")
    t_cfg, _ = calibrate_thresholds(rng.normal(0.08, 0.01, 60), rng.normal(0.1, 0.1, 60))
    save_threshold_config(t_cfg, models_dir / "threshold_config.json")

    cal = HealthIndexCalibrator(
        healthy_ae_median=0.02,
        healthy_ae_scale=0.01,
        healthy_rms_median=0.08,
        healthy_rms_scale=0.01,
        healthy_kurt_median=0.1,
        healthy_kurt_scale=0.1,
        eol_score_reference=5.0,
        healthy_score_reference=0.5,
    )
    cal.save(models_dir / "health_index_config.json")

    ae = BearingAutoencoder(input_dim=len(FEATURE_NAMES), hidden_dims=(16, 8), latent_dim=4, dropout=0.0)
    ae.eval()
    gru = BearingRULGRU(input_dim=len(FEATURE_NAMES) + 2, hidden_dim=16, num_layers=1, dropout=0.0, fc_dim=8)
    gru.eval()

    save_model_artifacts(
        models_dir=models_dir,
        ae_state_dict=ae.state_dict(),
        ae_arch_config=ae.get_arch_config(),
        gru_state_dict=gru.state_dict(),
        gru_arch_config=gru.get_arch_config(),
        gru_feature_names=FEATURE_NAMES + ["ae_reconstruction_error", "health_index"],
        sequence_length=8,
        rul_cap_hours=None,
        val_rmse_hours=3.5,
        nominal_rpm=2000.0,
        model_version="1.0.0-test",
        training_metadata={"seed": 42},
    )

    bundle = load_trained_bundle(models_dir=models_dir, device="cpu")
    x_seq = rng.normal(0.0, 1.0, size=(2, 8, len(FEATURE_NAMES) + 2)).astype(np.float32)

    with torch.no_grad():
        orig_pred = gru(torch.from_numpy(x_seq)).numpy()
    restored_pred, _ = predict_gru_with_uncertainty(
        bundle.gru, x_seq, bundle.device, baseline_val_rmse=3.5, mc_samples=1
    )
    np.testing.assert_allclose(orig_pred, restored_pred, rtol=1e-6, atol=1e-6)


def test_chronological_leakage_guard() -> None:
    res = validate_no_temporal_leakage(
        train_end_indices=np.array([15, 16, 17, 18]),
        val_end_indices=np.array([34, 35, 36]),
        sequence_length=16,
    )
    assert res["leakage_free"] is True
    bad = validate_no_temporal_leakage(
        train_end_indices=np.array([15, 16, 20]),
        val_end_indices=np.array([30, 31]),
        sequence_length=16,
    )
    assert bad["leakage_free"] is False
