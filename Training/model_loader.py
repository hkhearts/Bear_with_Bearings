"""Standalone model artefact loader for independent Python and FastAPI inference."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import torch

from .config import PathConfig
from .health_index import BearingAutoencoder, HealthIndexCalibrator
from .threshold_engine import ThresholdConfig, load_threshold_config
from .train_gru import BearingRULGRU


@dataclass
class LoadedBearingRULBundle:
    """In-memory bundle of all trained models, scalers, calibrators, and metadata."""

    autoencoder: BearingAutoencoder
    gru: BearingRULGRU
    ae_scaler: Any
    gru_scaler: Any
    threshold_config: ThresholdConfig
    health_index_calibrator: HealthIndexCalibrator
    feature_schema: dict[str, Any]
    model_config: dict[str, Any]
    metadata: dict[str, Any]
    device: torch.device


def resolve_inference_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve inference device ('auto', 'cpu', 'cuda', or torch.device)."""
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return device
    dev_str = str(device).lower().strip()
    if dev_str == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(dev_str)


def load_trained_bundle(
    models_dir: Path | str | None = None,
    device: str | torch.device = "auto",
) -> LoadedBearingRULBundle:
    """Restore trained Autoencoder, GRU, scalers, thresholds, and HI calibrator from disk.

    Does not require any training script or access to raw training data.
    """
    m_dir = Path(models_dir) if models_dir is not None else PathConfig().models_dir
    if not m_dir.exists():
        raise FileNotFoundError(f"Models directory not found: {m_dir}")

    dev = resolve_inference_device(device)

    model_config = json.loads((m_dir / "model_config.json").read_text(encoding="utf-8"))
    feature_schema = json.loads((m_dir / "feature_schema.json").read_text(encoding="utf-8"))
    metadata = json.loads((m_dir / "metadata.json").read_text(encoding="utf-8"))
    threshold_config = load_threshold_config(m_dir / "threshold_config.json")
    hi_calibrator = HealthIndexCalibrator.load(m_dir / "health_index_config.json")

    ae_scaler = joblib.load(m_dir / "scaler.pkl")
    gru_scaler = joblib.load(m_dir / "gru_scaler.pkl")

    ae_ckpt = torch.load(m_dir / "autoencoder_best.pt", map_location="cpu", weights_only=True)
    ae_arch = ae_ckpt["arch_config"]
    autoencoder = BearingAutoencoder(
        input_dim=ae_arch["input_dim"],
        hidden_dims=tuple(ae_arch["hidden_dims"]),
        latent_dim=ae_arch["latent_dim"],
        dropout=ae_arch["dropout"],
    )
    autoencoder.load_state_dict(ae_ckpt["state_dict"])
    autoencoder.to(dev)
    autoencoder.eval()

    gru_ckpt = torch.load(m_dir / "gru_rul_best.pt", map_location="cpu", weights_only=True)
    gru_arch = gru_ckpt["arch_config"]
    gru = BearingRULGRU(
        input_dim=gru_arch["input_dim"],
        hidden_dim=gru_arch["hidden_dim"],
        num_layers=gru_arch["num_layers"],
        dropout=gru_arch["dropout"],
        fc_dim=gru_arch["fc_dim"],
    )
    gru.load_state_dict(gru_ckpt["state_dict"])
    gru.to(dev)
    gru.eval()

    return LoadedBearingRULBundle(
        autoencoder=autoencoder,
        gru=gru,
        ae_scaler=ae_scaler,
        gru_scaler=gru_scaler,
        threshold_config=threshold_config,
        health_index_calibrator=hi_calibrator,
        feature_schema=feature_schema,
        model_config=model_config,
        metadata=metadata,
        device=dev,
    )
