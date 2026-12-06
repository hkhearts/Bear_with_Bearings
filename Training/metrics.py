"""Regression, NASA PHM-style prognostic, and Health Index evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr


def compute_nasa_phm_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    early_tau: float = 13.0,
    late_tau: float = 10.0,
    max_exp_arg: float = 50.0,
) -> dict[str, Any]:
    """Compute asymmetric NASA PHM08-style prognostic penalty score.

    Formula:
      d_i = y_pred_i - y_true_i
      s_i = exp(-d_i / early_tau) - 1  if d_i < 0  (early prediction)
      s_i = exp( d_i / late_tau)  - 1  if d_i >= 0 (late prediction; higher penalty)

    Returns both sum and mean, with exponent argument safely bounded at `max_exp_arg`
    to prevent float64 overflow on long multi-hundred-hour trajectories.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    d = yp - yt

    args = np.where(d < 0.0, -d / early_tau, d / late_tau)
    clipped_args = np.minimum(args, max_exp_arg)
    penalties = np.expm1(clipped_args)

    return {
        "formula": f"sum(exp(-d/{early_tau})-1 if d<0 else exp(d/{late_tau})-1), d=y_pred-y_true",
        "early_tau": early_tau,
        "late_tau": late_tau,
        "max_exp_arg_clip": max_exp_arg,
        "num_clipped_samples": int(np.sum(args > max_exp_arg)),
        "score_sum": float(np.sum(penalties)),
        "score_mean": float(np.mean(penalties)) if penalties.size else 0.0,
        "early_prediction_fraction": float(np.mean(d < 0.0)) if d.size else 0.0,
        "late_prediction_fraction": float(np.mean(d >= 0.0)) if d.size else 0.0,
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mape_min_true_hours: float = 5.0,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R^2, masked MAPE, error quantiles, and NASA PHM prognostic score."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError(f"Invalid shapes for metrics: y_true={yt.shape}, y_pred={yp.shape}")

    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(np.square(err))))

    ss_res = float(np.sum(np.square(err)))
    ss_tot = float(np.sum(np.square(yt - np.mean(yt))))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else float("nan")

    # Compute MAPE only where actual RUL >= threshold to avoid near-zero EOL blowup
    valid_mape = yt >= mape_min_true_hours
    if np.any(valid_mape):
        mape_pct = float(np.mean(abs_err[valid_mape] / yt[valid_mape]) * 100.0)
        mape_count = int(np.sum(valid_mape))
    else:
        mape_pct = None
        mape_count = 0

    phm = compute_nasa_phm_score(yt, yp)

    return {
        "count": int(yt.size),
        "mae_hours": mae,
        "rmse_hours": rmse,
        "mae_minutes": mae * 60.0,
        "rmse_minutes": rmse * 60.0,
        "r2": r2,
        "mape_percent_above_5h": mape_pct,
        "mape_valid_count": mape_count,
        "mean_bias_hours": float(np.mean(err)),
        "median_abs_error_hours": float(np.median(abs_err)),
        "p90_abs_error_hours": float(np.quantile(abs_err, 0.90)),
        "max_abs_error_hours": float(np.max(abs_err)),
        "nasa_phm_score": phm,
    }


def compute_health_index_metrics(health_index: np.ndarray) -> dict[str, float]:
    """Compute monotonicity, Spearman chronological trend, and stability of Health Index."""
    hi = np.asarray(health_index, dtype=np.float64).ravel()
    if hi.size < 3:
        return {
            "monotonicity": 0.0,
            "spearman_rho_vs_time": 0.0,
            "diff_std": 0.0,
            "trend_stability": 1.0,
            "start_hi": float(hi[0]) if hi.size else 0.0,
            "end_hi": float(hi[-1]) if hi.size else 0.0,
        }

    diffs = np.diff(hi)
    n_neg = int(np.sum(diffs < -1e-6))
    n_pos = int(np.sum(diffs > 1e-6))
    monotonicity = float(abs(n_neg - n_pos) / max(1, diffs.size))

    t = np.arange(hi.size, dtype=np.float64)
    rho, _ = spearmanr(t, hi)
    rho_val = 0.0 if np.isnan(rho) else float(rho)

    diff_std = float(np.std(diffs))
    hi_range = max(float(np.max(hi) - np.min(hi)), 1e-6)
    trend_stability = float(max(0.0, 1.0 - (diff_std / hi_range)))

    return {
        "monotonicity": monotonicity,
        "spearman_rho_vs_time": rho_val,
        "diff_std": diff_std,
        "trend_stability": trend_stability,
        "start_hi": float(hi[0]),
        "end_hi": float(hi[-1]),
        "min_hi": float(np.min(hi)),
        "max_hi": float(np.max(hi)),
    }
