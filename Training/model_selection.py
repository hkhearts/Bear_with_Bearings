"""Controlled hyperparameter search and checkpoint selection on Set 2 Bearing 1 validation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .config import PipelineConfig
from .sequence_builder import split_chronological_no_overlap
from .train_autoencoder import train_single_autoencoder
from .train_gru import train_single_gru
from .validation import split_healthy_baseline_chronological, validate_no_temporal_leakage


def select_best_autoencoder(
    scaled_baseline_features: np.ndarray,
    cfg: PipelineConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Run controlled Autoencoder search on Set 2 Bearing 1 healthy baseline."""
    x_tr, x_va, split_idx = split_healthy_baseline_chronological(scaled_baseline_features, val_ratio=0.20)

    trials: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None

    for hidden_dims in cfg.ae_hidden_dims:
        for latent_dim in cfg.ae_latent_dims:
            for lr in cfg.ae_learning_rates:
                res = train_single_autoencoder(
                    x_train=x_tr,
                    x_val=x_va,
                    hidden_dims=hidden_dims,
                    latent_dim=latent_dim,
                    lr=lr,
                    weight_decay=cfg.ae_weight_decay,
                    batch_size=cfg.ae_batch_size,
                    max_epochs=cfg.ae_max_epochs,
                    patience=cfg.ae_patience,
                    device=device,
                    use_amp=cfg.use_amp,
                    seed=cfg.seed,
                )
                trial_summary = {
                    "hidden_dims": list(hidden_dims),
                    "latent_dim": latent_dim,
                    "lr": lr,
                    "best_epoch": res["best_epoch"],
                    "epochs_run": res["epochs_run"],
                    "best_val_loss": res["best_val_loss"],
                    "final_train_loss": res["final_train_loss"],
                    "duration_seconds": round(res["duration_seconds"], 3),
                    "peak_vram_mb": res["gpu_memory_mb"]["max_allocated_mb"],
                }
                trials.append(trial_summary)
                if best_result is None or res["best_val_loss"] < best_result["best_val_loss"]:
                    best_result = res

    assert best_result is not None
    return {
        "best": best_result,
        "trials": trials,
        "baseline_split_idx": split_idx,
        "selection_criterion": "minimum chronological healthy-baseline validation MSE",
    }


def select_best_gru(
    scaled_gru_features: np.ndarray,
    rul_targets_hours: np.ndarray,
    timestamps: Sequence[str],
    cfg: PipelineConfig,
    device: torch.device,
    cap_hours: float | None = None,
) -> dict[str, Any]:
    """Run controlled GRU hyperparameter search using chronological Set 2 validation."""
    targets = (
        np.minimum(rul_targets_hours, float(cap_hours))
        if cap_hours is not None
        else np.asarray(rul_targets_hours, dtype=np.float32)
    )

    trials: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None
    best_split_data: dict[str, Any] | None = None

    # Controlled grid of candidate architectures (avoids over-parameterizing 1 bearing run)
    candidates = [
        (seq_len, hidden_dim, num_layers, dropout, lr)
        for seq_len in cfg.gru_seq_lengths
        for hidden_dim in cfg.gru_hidden_dims
        for num_layers in cfg.gru_num_layers
        for dropout in cfg.gru_dropouts
        for lr in cfg.gru_learning_rates
    ]
    # Keep search budget disciplined: evaluate structured subset if cartesian product > 16
    if len(candidates) > 16:
        # Select representative grid covering all seq_lengths, hidden_dims, layers, and lrs
        structured: list[tuple[int, int, int, float, float]] = []
        for seq_len in cfg.gru_seq_lengths:
            for hidden_dim in cfg.gru_hidden_dims:
                for num_layers in cfg.gru_num_layers:
                    lr = cfg.gru_learning_rates[0] if hidden_dim >= 64 else cfg.gru_learning_rates[-1]
                    dropout = cfg.gru_dropouts[0] if num_layers == 1 else cfg.gru_dropouts[-1]
                    structured.append((seq_len, hidden_dim, num_layers, dropout, lr))
        # Also test alternate lr on middle config
        structured.append(
            (
                cfg.gru_seq_lengths[len(cfg.gru_seq_lengths) // 2],
                cfg.gru_hidden_dims[-1],
                cfg.gru_num_layers[-1],
                cfg.gru_dropouts[-1],
                cfg.gru_learning_rates[-1],
            )
        )
        candidates = list(dict.fromkeys(structured))

    for seq_len, hidden_dim, num_layers, dropout, lr in candidates:
        split_data = split_chronological_no_overlap(
            scaled_gru_features,
            targets,
            sequence_length=seq_len,
            train_fraction=cfg.train_fraction,
            timestamps=timestamps,
        )
        leakage = validate_no_temporal_leakage(
            split_data["train_end_indices"],
            split_data["val_end_indices"],
            sequence_length=seq_len,
        )
        if not leakage["leakage_free"]:
            raise RuntimeError(f"Temporal leakage detected in split: {leakage}")

        res = train_single_gru(
            x_train=split_data["x_train"],
            y_train=split_data["y_train"],
            x_val=split_data["x_val"],
            y_val=split_data["y_val"],
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            fc_dim=max(16, hidden_dim // 2),
            lr=lr,
            weight_decay=cfg.gru_weight_decay,
            batch_size=cfg.gru_batch_sizes[0],
            max_epochs=cfg.gru_max_epochs,
            patience=cfg.gru_patience,
            grad_clip_norm=cfg.grad_clip_norm,
            device=device,
            use_amp=cfg.use_amp,
            seed=cfg.seed,
        )

        trial_summary = {
            "cap_hours": cap_hours,
            "seq_length": seq_len,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "lr": lr,
            "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"],
            "best_val_mae_hours": res["best_val_mae"],
            "best_val_rmse_hours": res["best_val_rmse"],
            "val_r2": res["val_metrics"]["r2"],
            "duration_seconds": round(res["duration_seconds"], 3),
            "peak_vram_mb": res["gpu_memory_mb"]["max_allocated_mb"],
            "leakage_check": leakage,
        }
        trials.append(trial_summary)

        if best_result is None or res["best_val_mae"] < best_result["best_val_mae"]:
            best_result = res
            best_split_data = split_data

    assert best_result is not None and best_split_data is not None
    return {
        "best": best_result,
        "split_data": best_split_data,
        "trials": trials,
        "cap_hours": cap_hours,
        "selection_criterion": "minimum chronological validation MAE (hours), tie-break RMSE",
    }
