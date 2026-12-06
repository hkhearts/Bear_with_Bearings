"""Autoencoder architecture and calibrated Health Index (100=healthy, 0=EOL)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class BearingAutoencoder(nn.Module):
    """Configurable MLP Autoencoder for bearing normal-behavior reconstruction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (32, 16),
        latent_dim: int = 6,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.latent_dim = int(latent_dim)
        self.dropout = float(dropout)

        enc_layers: list[nn.Module] = []
        prev = self.input_dim
        for h in self.hidden_dims:
            enc_layers.append(nn.Linear(prev, h))
            enc_layers.append(nn.LayerNorm(h))
            enc_layers.append(nn.SiLU())
            if self.dropout > 0.0:
                enc_layers.append(nn.Dropout(self.dropout))
            prev = h
        enc_layers.append(nn.Linear(prev, self.latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        prev = self.latent_dim
        for h in reversed(self.hidden_dims):
            dec_layers.append(nn.Linear(prev, h))
            dec_layers.append(nn.LayerNorm(h))
            dec_layers.append(nn.SiLU())
            prev = h
        dec_layers.append(nn.Linear(prev, self.input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def get_arch_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
        }


@dataclass
class HealthIndexCalibrator:
    """Calibrates Autoencoder reconstruction error + vibration indicators to Health Index [0, 100]."""

    healthy_ae_median: float
    healthy_ae_scale: float
    healthy_rms_median: float
    healthy_rms_scale: float
    healthy_kurt_median: float
    healthy_kurt_scale: float
    eol_score_reference: float
    healthy_score_reference: float
    weight_ae: float = 0.55
    weight_rms: float = 0.30
    weight_kurt: float = 0.15
    ema_alpha: float = 0.18
    steepness: float = 0.90

    def compute_raw_degradation_score(
        self,
        ae_recon_error: np.ndarray | float,
        rms: np.ndarray | float,
        kurtosis: np.ndarray | float,
    ) -> np.ndarray:
        """Compute non-negative normalized composite degradation score D >= 0."""
        ae_arr = np.asarray(ae_recon_error, dtype=np.float64)
        rms_arr = np.asarray(rms, dtype=np.float64)
        kurt_arr = np.asarray(kurtosis, dtype=np.float64)

        # Log compression stabilizes heavy-tailed reconstruction MSE near failure
        ae_term = np.maximum(0.0, np.log1p(np.maximum(ae_arr, 0.0)) - np.log1p(max(self.healthy_ae_median, 0.0)))
        ae_norm = ae_term / max(self.healthy_ae_scale, 1e-6)

        rms_norm = np.maximum(0.0, rms_arr - self.healthy_rms_median) / max(self.healthy_rms_scale, 1e-6)
        kurt_norm = np.maximum(0.0, kurt_arr - self.healthy_kurt_median) / max(self.healthy_kurt_scale, 1e-4)

        return (
            self.weight_ae * ae_norm
            + self.weight_rms * rms_norm
            + self.weight_kurt * kurt_norm
        )

    def smooth_scores(self, scores: np.ndarray) -> np.ndarray:
        """Apply causal exponential moving average smoothing to suppress single-snapshot noise."""
        arr = np.asarray(scores, dtype=np.float64).ravel()
        if arr.size <= 1:
            return arr.copy()
        smoothed = np.empty_like(arr)
        smoothed[0] = arr[0]
        a = float(self.ema_alpha)
        for i in range(1, arr.size):
            smoothed[i] = a * arr[i] + (1.0 - a) * smoothed[i - 1]
        return smoothed

    def score_to_health_index(self, score: np.ndarray | float) -> np.ndarray:
        """Map smoothed degradation score to bounded Health Index in [0, 100] (100=healthy, 0=EOL)."""
        s = np.asarray(score, dtype=np.float64)
        span = max(self.eol_score_reference - self.healthy_score_reference, 1e-3)
        excess = np.maximum(0.0, s - self.healthy_score_reference)
        # Smooth rational-exponential decay anchored at healthy=100 and EOL reference ~ 0
        ratio = excess / span
        hi = 100.0 * np.exp(-2.5 * np.power(ratio, self.steepness))
        hi = np.where(ratio >= 1.6, 0.0, hi)
        return np.clip(hi, 0.0, 100.0)

    def transform_sequence(
        self,
        ae_recon_error: np.ndarray,
        rms: np.ndarray,
        kurtosis: np.ndarray,
        apply_smoothing: bool = True,
    ) -> dict[str, np.ndarray]:
        """Compute raw degradation score, smoothed score, and Health Index sequence."""
        raw_score = self.compute_raw_degradation_score(ae_recon_error, rms, kurtosis)
        eff_score = self.smooth_scores(raw_score) if apply_smoothing else raw_score
        hi = self.score_to_health_index(eff_score)
        return {
            "raw_degradation_score": raw_score,
            "smoothed_degradation_score": eff_score,
            "health_index": hi,
        }

    def transform_single(
        self,
        ae_recon_error: float,
        rms: float,
        kurtosis: float,
    ) -> float:
        """Compute single-snapshot Health Index in [0, 100]."""
        raw = float(self.compute_raw_degradation_score(ae_recon_error, rms, kurtosis))
        return float(self.score_to_health_index(raw))

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy_ae_median": self.healthy_ae_median,
            "healthy_ae_scale": self.healthy_ae_scale,
            "healthy_rms_median": self.healthy_rms_median,
            "healthy_rms_scale": self.healthy_rms_scale,
            "healthy_kurt_median": self.healthy_kurt_median,
            "healthy_kurt_scale": self.healthy_kurt_scale,
            "eol_score_reference": self.eol_score_reference,
            "healthy_score_reference": self.healthy_score_reference,
            "weight_ae": self.weight_ae,
            "weight_rms": self.weight_rms,
            "weight_kurt": self.weight_kurt,
            "ema_alpha": self.ema_alpha,
            "steepness": self.steepness,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HealthIndexCalibrator":
        return cls(**payload)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HealthIndexCalibrator":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def fit_health_index_calibrator(
    train_ae_errors: np.ndarray,
    train_rms: np.ndarray,
    train_kurtosis: np.ndarray,
    baseline_end_idx: int,
    ema_alpha: float = 0.25,
) -> HealthIndexCalibrator:
    """Fit HealthIndexCalibrator strictly on Set 2 Bearing 1 training trajectory."""
    b_ae = np.log1p(np.maximum(train_ae_errors[:baseline_end_idx], 0.0))
    b_rms = train_rms[:baseline_end_idx]
    b_kurt = train_kurtosis[:baseline_end_idx]

    ae_med_raw = float(np.median(train_ae_errors[:baseline_end_idx]))
    ae_med_log = float(np.median(b_ae))
    ae_scale = max(float(np.median(np.abs(b_ae - ae_med_log))) * 1.4826, float(np.std(b_ae)), 1e-4)

    rms_med = float(np.median(b_rms))
    rms_scale = max(float(np.median(np.abs(b_rms - rms_med))) * 1.4826, float(np.std(b_rms)), 1e-5)

    kurt_med = float(np.median(b_kurt))
    kurt_scale = max(float(np.median(np.abs(b_kurt - kurt_med))) * 1.4826, float(np.std(b_kurt)), 1e-3)

    temp = HealthIndexCalibrator(
        healthy_ae_median=ae_med_raw,
        healthy_ae_scale=ae_scale,
        healthy_rms_median=rms_med,
        healthy_rms_scale=rms_scale,
        healthy_kurt_median=kurt_med,
        healthy_kurt_scale=kurt_scale,
        eol_score_reference=10.0,
        healthy_score_reference=0.0,
        ema_alpha=ema_alpha,
    )
    scores = temp.smooth_scores(
        temp.compute_raw_degradation_score(train_ae_errors, train_rms, train_kurtosis)
    )
    healthy_ref = float(np.quantile(scores[:baseline_end_idx], 0.75))
    eol_ref = max(float(np.quantile(scores, 0.992)), healthy_ref + 2.0)

    temp.healthy_score_reference = healthy_ref
    temp.eol_score_reference = eol_ref
    return temp


@torch.no_grad()
def compute_reconstruction_errors(
    model: BearingAutoencoder,
    scaled_features: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute per-sample MSE reconstruction error on a trained Autoencoder."""
    model.eval()
    arr = np.asarray(scaled_features, dtype=np.float32)
    errors = np.empty(arr.shape[0], dtype=np.float64)
    for start in range(0, arr.shape[0], batch_size):
        batch = torch.from_numpy(arr[start : start + batch_size]).to(device)
        recon = model(batch)
        mse = torch.mean((recon - batch) ** 2, dim=1)
        errors[start : start + batch_size] = mse.detach().cpu().numpy().astype(np.float64)
    return errors
