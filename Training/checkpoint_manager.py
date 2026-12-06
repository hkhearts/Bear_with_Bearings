"""Checkpoint serialization, SHA256 integrity hashing, and reusable model bundle export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def compute_file_sha256(path: Path) -> str:
    """Compute SHA256 digest of a saved artefact file."""
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model_artifacts(
    models_dir: Path,
    ae_state_dict: dict[str, torch.Tensor],
    ae_arch_config: dict[str, Any],
    gru_state_dict: dict[str, torch.Tensor],
    gru_arch_config: dict[str, Any],
    gru_feature_names: list[str],
    sequence_length: int,
    rul_cap_hours: float | None,
    val_rmse_hours: float,
    nominal_rpm: float,
    model_version: str,
    training_metadata: dict[str, Any],
) -> dict[str, str]:
    """Save canonical PyTorch state_dicts, unified bundle, configs, and checksums."""
    models_dir.mkdir(parents=True, exist_ok=True)

    # Move tensors to CPU so artefacts load cleanly on CPU-only or any GPU machine
    ae_cpu_state = {k: v.detach().cpu() for k, v in ae_state_dict.items()}
    gru_cpu_state = {k: v.detach().cpu() for k, v in gru_state_dict.items()}

    ae_path = models_dir / "autoencoder_best.pt"
    torch.save(
        {
            "model_type": "BearingAutoencoder",
            "model_version": model_version,
            "arch_config": ae_arch_config,
            "state_dict": ae_cpu_state,
        },
        ae_path,
    )

    gru_path = models_dir / "gru_rul_best.pt"
    torch.save(
        {
            "model_type": "BearingRULGRU",
            "model_version": model_version,
            "arch_config": gru_arch_config,
            "sequence_length": int(sequence_length),
            "gru_feature_names": list(gru_feature_names),
            "rul_cap_hours": rul_cap_hours,
            "val_rmse_hours": float(val_rmse_hours),
            "state_dict": gru_cpu_state,
        },
        gru_path,
    )

    bundle_path = models_dir / "model_bundle.pt"
    torch.save(
        {
            "model_version": model_version,
            "autoencoder": {"arch_config": ae_arch_config, "state_dict": ae_cpu_state},
            "gru": {
                "arch_config": gru_arch_config,
                "state_dict": gru_cpu_state,
                "sequence_length": int(sequence_length),
                "gru_feature_names": list(gru_feature_names),
                "rul_cap_hours": rul_cap_hours,
                "val_rmse_hours": float(val_rmse_hours),
            },
            "nominal_rpm": float(nominal_rpm),
        },
        bundle_path,
    )

    model_config = {
        "model_version": model_version,
        "autoencoder_arch": ae_arch_config,
        "gru_arch": gru_arch_config,
        "sequence_length": int(sequence_length),
        "gru_feature_names": list(gru_feature_names),
        "rul_cap_hours": rul_cap_hours,
        "val_rmse_hours": float(val_rmse_hours),
        "nominal_rpm": float(nominal_rpm),
        "rul_unit": "hours",
    }
    model_config_path = models_dir / "model_config.json"
    model_config_path.write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    # Compute SHA256 checksums for all key artefacts currently present
    checksums: dict[str, str] = {}
    for fname in (
        "autoencoder_best.pt",
        "gru_rul_best.pt",
        "model_bundle.pt",
        "scaler.pkl",
        "gru_scaler.pkl",
        "threshold_config.json",
        "health_index_config.json",
        "feature_schema.json",
        "model_config.json",
    ):
        fpath = models_dir / fname
        if fpath.exists():
            checksums[fname] = compute_file_sha256(fpath)

    metadata_payload = {
        "model_version": model_version,
        "training_metadata": training_metadata,
        "artifact_checksums_sha256": checksums,
    }
    metadata_path = models_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    return checksums
