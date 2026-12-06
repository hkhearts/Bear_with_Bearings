"""GRU sequential Remaining Useful Life (RUL) model and training loop."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .gpu_manager import get_gpu_memory_stats, reset_peak_memory, set_reproducible_seed
from .metrics import compute_regression_metrics


class BearingRULGRU(nn.Module):
    """Configurable multi-layer GRU + regression head for Bearing RUL prediction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        fc_dim: int = 32,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.fc_dim = int(fc_dim)

        gru_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.fc_dim),
            nn.SiLU(),
            nn.Linear(self.fc_dim, 1),
            nn.ReLU(),  # Preserves linear extrapolation scale while enforcing RUL >= 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]
        pred = self.head(last_hidden).squeeze(-1)
        return pred

    def get_arch_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "fc_dim": self.fc_dim,
        }


@torch.no_grad()
def predict_gru_with_uncertainty(
    model: BearingRULGRU,
    x_seq: np.ndarray,
    device: torch.device,
    baseline_val_rmse: float = 0.0,
    mc_samples: int = 15,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict deterministic RUL and calibrated uncertainty (combines MC-dropout & val RMSE)."""
    arr = np.asarray(x_seq, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    model.eval()
    preds = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        bx = torch.from_numpy(arr[start : start + batch_size]).to(device)
        preds[start : start + batch_size] = model(bx).detach().cpu().numpy().astype(np.float64)

    # Estimate epistemic spread via MC-dropout when dropout > 0
    if model.dropout > 0.0 and mc_samples > 1:
        model.train()
        # Keep LayerNorm deterministic while sampling Dropout
        for mod in model.modules():
            if isinstance(mod, nn.LayerNorm):
                mod.eval()
        mc_all = np.empty((mc_samples, n), dtype=np.float64)
        for s in range(mc_samples):
            for start in range(0, n, batch_size):
                bx = torch.from_numpy(arr[start : start + batch_size]).to(device)
                mc_all[s, start : start + batch_size] = (
                    model(bx).detach().cpu().numpy().astype(np.float64)
                )
        model.eval()
        epistemic_std = np.std(mc_all, axis=0)
    else:
        epistemic_std = np.zeros(n, dtype=np.float64)

    total_std = np.sqrt(np.square(epistemic_std) + float(baseline_val_rmse) ** 2)
    return preds, total_std


def train_single_gru(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.15,
    fc_dim: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    max_epochs: int = 120,
    patience: int = 18,
    grad_clip_norm: float = 1.0,
    device: torch.device | None = None,
    use_amp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a BearingRULGRU model with chronological validation and best-checkpoint restoration."""
    set_reproducible_seed(seed)
    dev = device if device is not None else torch.device("cpu")
    reset_peak_memory(dev)

    x_tr_t = torch.from_numpy(np.asarray(x_train, dtype=np.float32))
    y_tr_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    x_va_t = torch.from_numpy(np.asarray(x_val, dtype=np.float32))
    y_va_t = torch.from_numpy(np.asarray(y_val, dtype=np.float32))

    pin = dev.type == "cuda"
    train_loader = DataLoader(
        TensorDataset(x_tr_t, y_tr_t),
        batch_size=min(batch_size, max(1, len(x_tr_t))),
        shuffle=True,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        TensorDataset(x_va_t, y_va_t),
        batch_size=min(batch_size, max(1, len(x_va_t))),
        shuffle=False,
        pin_memory=pin,
    )

    model = BearingRULGRU(
        input_dim=x_tr_t.shape[2],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        fc_dim=fc_dim,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(4, patience // 3)
    )
    criterion = nn.SmoothL1Loss(beta=2.0)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_mae = float("inf")
    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_count = 0
        for bx, by in train_loader:
            bx = bx.to(dev, non_blocking=pin)
            by = by.to(dev, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                pred = model(bx)
                loss = criterion(pred, by)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            tr_loss_sum += float(loss.detach().item()) * bx.size(0)
            tr_count += bx.size(0)

        model.eval()
        val_preds: list[np.ndarray] = []
        val_trues: list[np.ndarray] = []
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(dev, non_blocking=pin)
                vy = vy.to(dev, non_blocking=pin)
                with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                    vp = model(vx)
                    vloss = criterion(vp, vy)
                val_loss_sum += float(vloss.detach().item()) * vx.size(0)
                val_count += vx.size(0)
                val_preds.append(vp.detach().cpu().numpy())
                val_trues.append(vy.detach().cpu().numpy())

        vp_all = np.concatenate(val_preds)
        vt_all = np.concatenate(val_trues)
        val_mae = float(np.mean(np.abs(vp_all - vt_all)))
        val_rmse = float(np.sqrt(np.mean(np.square(vp_all - vt_all))))
        train_loss = tr_loss_sum / max(1, tr_count)
        val_loss = val_loss_sum / max(1, val_count)
        scheduler.step(val_mae)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        # Checkpoint selection criterion: minimum chronological validation MAE (tie-break RMSE)
        if (val_mae < best_val_mae - 1e-4) or (
            abs(val_mae - best_val_mae) <= 1e-4 and val_rmse < best_val_rmse
        ):
            best_val_mae = val_mae
            best_val_rmse = val_rmse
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

    final_val_preds, _ = predict_gru_with_uncertainty(
        model, x_val, dev, baseline_val_rmse=best_val_rmse, mc_samples=1
    )
    val_metrics = compute_regression_metrics(y_val, final_val_preds)

    return {
        "model": model,
        "best_state_dict": best_state,
        "arch_config": model.get_arch_config(),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_mae": best_val_mae,
        "best_val_rmse": best_val_rmse,
        "val_metrics": val_metrics,
        "val_predictions": final_val_preds,
        "history": history,
        "duration_seconds": duration_s,
        "gpu_memory_mb": mem_stats,
        "hyperparams": {
            "seq_length": int(x_train.shape[1]),
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "fc_dim": fc_dim,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "grad_clip_norm": grad_clip_norm,
            "amp_enabled": amp_enabled,
        },
    }
