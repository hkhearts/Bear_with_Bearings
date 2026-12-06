"""Autoencoder training on Set 2 Bearing 1 healthy baseline with GPU/AMP and early stopping."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .gpu_manager import get_gpu_memory_stats, reset_peak_memory, set_reproducible_seed
from .health_index import BearingAutoencoder


def train_single_autoencoder(
    x_train: np.ndarray,
    x_val: np.ndarray,
    hidden_dims: tuple[int, ...] = (32, 16),
    latent_dim: int = 6,
    dropout: float = 0.05,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    max_epochs: int = 120,
    patience: int = 15,
    device: torch.device | None = None,
    use_amp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a BearingAutoencoder on healthy baseline vectors and return best model + history."""
    set_reproducible_seed(seed)
    dev = device if device is not None else torch.device("cpu")
    reset_peak_memory(dev)

    x_tr_t = torch.from_numpy(np.asarray(x_train, dtype=np.float32))
    x_va_t = torch.from_numpy(np.asarray(x_val, dtype=np.float32))

    pin = dev.type == "cuda"
    train_loader = DataLoader(
        TensorDataset(x_tr_t),
        batch_size=min(batch_size, max(1, len(x_tr_t))),
        shuffle=True,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        TensorDataset(x_va_t),
        batch_size=min(batch_size, max(1, len(x_va_t))),
        shuffle=False,
        pin_memory=pin,
    )

    model = BearingAutoencoder(
        input_dim=x_tr_t.shape[1],
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        dropout=dropout,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(3, patience // 3)
    )
    criterion = nn.MSELoss()
    amp_enabled = bool(use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for (bx,) in train_loader:
            bx = bx.to(dev, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                recon = model(bx)
                loss = criterion(recon, bx)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.detach().item()) * bx.size(0)
            train_count += bx.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for (vx,) in val_loader:
                vx = vx.to(dev, non_blocking=pin)
                with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                    vrecon = model(vx)
                    vloss = criterion(vrecon, vx)
                val_loss_sum += float(vloss.detach().item()) * vx.size(0)
                val_count += vx.size(0)

        train_loss = train_loss_sum / max(1, train_count)
        val_loss = val_loss_sum / max(1, val_count)
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    duration_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    mem_stats = get_gpu_memory_stats(dev)

    return {
        "model": model,
        "best_state_dict": best_state,
        "arch_config": model.get_arch_config(),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_loss": best_val_loss,
        "final_train_loss": history[-1]["train_loss"] if history else float("nan"),
        "history": history,
        "duration_seconds": duration_s,
        "gpu_memory_mb": mem_stats,
        "hyperparams": {
            "hidden_dims": list(hidden_dims),
            "latent_dim": latent_dim,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "amp_enabled": amp_enabled,
        },
    }
