"""End-to-end execution entry point for NASA IMS Bearing RUL Prediction System."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from MAX.compatibility_checks.check_max_env import check_max_and_mojo_compatibility
from MAX.model_compilation.compile_models import compile_and_export_max_models
from Mojo.benchmarks.benchmark_mojo_vs_python import run_mojo_benchmarks
from Training.checkpoint_manager import save_model_artifacts
from Training.config import EXPERIMENTS, PathConfig, PipelineConfig
from Training.data_loader import (
    extract_bearing_channels,
    list_snapshot_records,
    load_snapshot_matrix,
    verify_required_dataset,
)
from Training.dataset_inspector import run_full_dataset_inspection
from Training.feature_extraction import (
    FEATURE_NAMES,
    build_feature_schema,
    extract_bearing_snapshot_features,
    features_dataframe_from_records,
    save_feature_schema,
)
from Training.gpu_manager import (
    get_gpu_memory_stats,
    select_device,
    set_reproducible_seed,
    verify_cuda_environment,
)
from Training.health_index import (
    compute_reconstruction_errors,
    fit_health_index_calibrator,
)
from Training.inference_engine import predict_bearing_rul
from Training.metrics import compute_health_index_metrics, compute_regression_metrics
from Training.model_loader import load_trained_bundle
from Training.model_selection import select_best_autoencoder, select_best_gru
from Training.plotting import (
    plot_actual_vs_predicted_rul,
    plot_autoencoder_loss,
    plot_autoencoder_reconstruction_timeline,
    plot_benchmark_comparison,
    plot_cross_bearing_comparison,
    plot_envelope_spectrum_comparison,
    plot_fft_comparison,
    plot_gpu_and_timing_report,
    plot_gru_training_history,
    plot_health_index_curve,
    plot_kurtosis_degradation,
    plot_peak_and_crest_factor,
    plot_raw_vibration_snapshots,
    plot_rms_degradation,
    plot_rul_error_distribution,
    plot_spectral_kurtosis_analysis,
    plot_thresholds_overview,
)
from Training.preprocessing import fit_feature_scaler, save_scaler
from Training.rul_label_generator import generate_rul_labels
from Training.sequence_builder import build_chronological_sequences
from Training.threshold_engine import (
    calibrate_thresholds,
    evaluate_sequence_statuses,
    resolve_effective_thresholds,
    save_threshold_config,
)
from Training.train_gru import predict_gru_with_uncertainty


def _extract_or_load_bearing_features(
    experiment_name: str,
    bearing_name: str,
    cache_csv: Path,
    paths: PathConfig,
    force_recompute: bool = False,
) -> tuple[list[Any], pd.DataFrame]:
    """Extract chronological signal features for one bearing (or load cached CSV)."""
    records, _ = list_snapshot_records(experiment_name, raw_dir=paths.raw_dir)
    if cache_csv.exists() and not force_recompute:
        df = pd.read_csv(cache_csv)
        if len(df) == len(records) and all(col in df.columns for col in FEATURE_NAMES):
            return records, df

    spec = EXPERIMENTS[experiment_name]
    ch_indices = spec.bearing_channels[bearing_name]
    feature_dicts: list[dict[str, float]] = []

    print(f"[Features] Extracting {len(records)} snapshots for {experiment_name} {bearing_name} (channels {[c+1 for c in ch_indices]})...")
    t0 = time.perf_counter()
    for idx, rec in enumerate(records):
        mat = load_snapshot_matrix(rec.filepath, expected_channels=spec.expected_channels)
        bearing_sig = extract_bearing_channels(mat, ch_indices)
        feature_dicts.append(
            extract_bearing_snapshot_features(bearing_sig, sampling_rate=spec.sampling_rate_hz)
        )
        if (idx + 1) % 500 == 0 or (idx + 1) == len(records):
            elapsed = time.perf_counter() - t0
            print(f"  -> {idx + 1}/{len(records)} snapshots ({elapsed:.1f}s)")

    df = features_dataframe_from_records(records, feature_dicts)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return records, df


def _export_optional_onnx(
    ae_model: torch.nn.Module,
    gru_model: torch.nn.Module,
    seq_length: int,
    exports_dir: Path,
) -> dict[str, Any]:
    """Export optional ONNX models on CPU without making ONNX a hard runtime dependency."""
    exports_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {}
    ae_cpu = ae_model.eval().cpu()
    gru_cpu = gru_model.eval().cpu()

    try:
        ae_onnx_path = exports_dir / "autoencoder.onnx"
        dummy_ae = torch.randn(1, ae_cpu.input_dim, dtype=torch.float32)
        torch.onnx.export(
            ae_cpu,
            dummy_ae,
            str(ae_onnx_path),
            input_names=["scaled_features"],
            output_names=["reconstructed_features"],
            dynamic_axes={"scaled_features": {0: "batch"}, "reconstructed_features": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        status["autoencoder_onnx"] = str(ae_onnx_path)
    except Exception as exc:
        status["autoencoder_onnx_error"] = f"{type(exc).__name__}: {exc}"

    try:
        gru_onnx_path = exports_dir / "gru_rul.onnx"
        dummy_gru = torch.randn(1, seq_length, gru_cpu.input_dim, dtype=torch.float32)
        torch.onnx.export(
            gru_cpu,
            dummy_gru,
            str(gru_onnx_path),
            input_names=["feature_sequence"],
            output_names=["predicted_rul_hours"],
            dynamic_axes={"feature_sequence": {0: "batch"}, "predicted_rul_hours": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        status["gru_rul_onnx"] = str(gru_onnx_path)
    except Exception as exc:
        status["gru_rul_onnx_error"] = f"{type(exc).__name__}: {exc}"

    return status


def evaluate_unseen_bearing(
    experiment_name: str,
    bearing_name: str,
    cache_csv: Path,
    bundle: Any,
    paths: PathConfig,
    cfg: PipelineConfig,
    out_dir: Path,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Evaluate trained bundle on an unseen Set 1 bearing without touching training scalers/thresholds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records, feat_df = _extract_or_load_bearing_features(
        experiment_name, bearing_name, cache_csv, paths, force_recompute=force_recompute
    )
    timestamps_dt = [datetime.fromisoformat(ts) for ts in feat_df["timestamp"].tolist()]
    timestamps_iso = feat_df["timestamp"].tolist()

    feat_matrix = feat_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    scaled_ae = bundle.ae_scaler.transform(feat_matrix)
    ae_errors = compute_reconstruction_errors(bundle.autoencoder, scaled_ae, bundle.device)

    rms_series = feat_df["rms"].to_numpy(dtype=np.float64)
    kurt_series = feat_df["kurtosis"].to_numpy(dtype=np.float64)

    hi_out = bundle.health_index_calibrator.transform_sequence(
        ae_recon_error=ae_errors, rms=rms_series, kurtosis=kurt_series, apply_smoothing=True
    )
    hi_series = hi_out["health_index"]
    hi_metrics = compute_health_index_metrics(hi_series)

    eff_thresholds = resolve_effective_thresholds(bundle.threshold_config, threshold_mode="automatic")
    statuses = evaluate_sequence_statuses(
        rms_series, kurt_series, eff_thresholds, health_index_series=hi_series
    )

    rul_info = generate_rul_labels(
        timestamps_dt,
        failure_timestamp=timestamps_dt[-1],
        cap_hours=None,  # Evaluate honestly against true actual remaining time
        nominal_rpm=cfg.nominal_rpm,
    )
    true_rul_hours = rul_info["uncapped_rul_hours"]

    seq_len = int(bundle.model_config["sequence_length"])
    gru_raw = np.column_stack([feat_matrix, np.log1p(np.maximum(ae_errors, 0.0)), hi_series])
    gru_scaled = np.clip(bundle.gru_scaler.transform(gru_raw), -10.0, 10.0)
    x_seq, y_seq, end_indices, end_ts = build_chronological_sequences(
        gru_scaled, true_rul_hours, sequence_length=seq_len, timestamps=timestamps_iso
    )
    val_rmse = float(bundle.model_config.get("val_rmse_hours", 0.0))
    preds, pred_stds = predict_gru_with_uncertainty(
        bundle.gru, x_seq, bundle.device, baseline_val_rmse=val_rmse, mc_samples=15
    )

    reg_metrics = compute_regression_metrics(y_seq, preds)

    eval_df = pd.DataFrame(
        {
            "snapshot_index": end_indices,
            "timestamp": end_ts,
            "actual_rul_hours": y_seq,
            "predicted_rul_hours": preds,
            "error_hours": preds - y_seq,
            "uncertainty_std_hours": pred_stds,
            "health_index": hi_series[end_indices],
            "ae_recon_error": ae_errors[end_indices],
            "rms": rms_series[end_indices],
            "kurtosis": kurt_series[end_indices],
            "status": [statuses[i] for i in end_indices],
        }
    )
    eval_df.to_csv(out_dir / f"{bearing_name.lower()}_predictions.csv", index=False)

    summary = {
        "experiment": experiment_name,
        "bearing": bearing_name,
        "channels_1based": [c + 1 for c in EXPERIMENTS[experiment_name].bearing_channels[bearing_name]],
        "documented_defect": EXPERIMENTS[experiment_name].documented_failures.get(bearing_name),
        "total_snapshots": len(records),
        "evaluated_sequences": int(len(y_seq)),
        "total_wall_clock_hours": rul_info["total_wall_clock_hours"],
        "large_gap_count_gt_1h": rul_info["large_gap_count"],
        "large_gap_total_hours": rul_info["large_gap_total_hours"],
        "regression_metrics": reg_metrics,
        "health_index_metrics": hi_metrics,
        "final_snapshot_status": statuses[-1],
        "warning_trigger_count": int(sum(1 for s in statuses if s == "WARNING")),
        "critical_trigger_count": int(sum(1 for s in statuses if s == "CRITICAL")),
    }
    (out_dir / f"{bearing_name.lower()}_evaluation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {
        "summary": summary,
        "df": eval_df,
        "timestamps_iso": timestamps_iso,
        "rms": rms_series,
        "kurtosis": kurt_series,
        "health_index": hi_series,
        "end_ts": end_ts,
        "y_true": y_seq,
        "y_pred": preds,
        "y_std": pred_stds,
    }


def run_complete_pipeline(args: argparse.Namespace) -> int:
    """Execute the requested Bearing RUL workflow mode cleanly."""
    paths = PathConfig()
    paths.ensure_all()
    cfg = PipelineConfig()
    set_reproducible_seed(cfg.seed)

    stage_timings: dict[str, float] = {}
    t_pipeline_start = time.perf_counter()

    # 1. Hardware, CUDA, and MAX/Mojo checks
    cuda_info = verify_cuda_environment(run_smoke_test=True)
    device = select_device(prefer_gpu=(args.device != "cpu"))
    if args.device == "cpu":
        device = torch.device("cpu")

    compat_info = check_max_and_mojo_compatibility(
        out_path=paths.root / "MAX" / "compatibility_checks" / "max_compatibility_report.json"
    )

    # 2. Verify dataset presence
    ds_status = verify_required_dataset(raw_dir=paths.raw_dir)
    if not ds_status["ok"]:
        print("ERROR: Required NASA IMS dataset files are missing or incomplete.")
        print(json.dumps(ds_status, indent=2))
        return 1

    # 3. Dataset Inspection
    t0 = time.perf_counter()
    inspection_json_path = paths.inspected_dir / "dataset_inspection_report.json"
    if args.mode == "inspect" or args.force_inspect or not inspection_json_path.exists():
        print("[Stage] Running complete dataset inspection...")
        inspection_report = run_full_dataset_inspection(paths=paths)
    else:
        inspection_report = json.loads(inspection_json_path.read_text(encoding="utf-8"))
    stage_timings["dataset_inspection_s"] = round(time.perf_counter() - t0, 3)

    if args.mode == "inspect":
        print(json.dumps(inspection_report["role_assignment"], indent=2))
        print("Inspection complete. Reports saved to:", paths.inspected_dir)
        return 0

    if args.mode == "infer":
        bundle = load_trained_bundle(models_dir=paths.models_dir, device=args.device)
        seq_len = int(bundle.model_config["sequence_length"])
        records, _ = list_snapshot_records("2nd_test", raw_dir=paths.raw_dir)
        sample_signals = np.stack(
            [
                extract_bearing_channels(
                    load_snapshot_matrix(r.filepath, expected_channels=4), [0]
                )[:, 0]
                for r in records[-seq_len:]
            ],
            axis=0,
        )
        res = predict_bearing_rul(
            raw_signal=sample_signals,
            sampling_rate=20000,
            bearing_metadata={"experiment": "2nd_test", "bearing": "Bearing_1", "nominal_rpm": 2000.0},
            bundle=bundle,
        )
        print(json.dumps(res, indent=2))
        return 0

    # Training + Evaluation (or Evaluation-only)
    if args.mode in ("all", "train"):
        # 4. Feature extraction strictly on Set 2 Bearing 1
        t0 = time.perf_counter()
        s2_records, s2_df = _extract_or_load_bearing_features(
            "2nd_test",
            "Bearing_1",
            paths.features_dir / "2nd_test_bearing1_features.csv",
            paths,
            force_recompute=args.force_features,
        )
        stage_timings["feature_extraction_set2_s"] = round(time.perf_counter() - t0, 3)

        s2_ts_iso = s2_df["timestamp"].tolist()
        s2_ts_dt = [datetime.fromisoformat(t) for t in s2_ts_iso]
        s2_feat_mat = s2_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
        s2_rms = s2_df["rms"].to_numpy(dtype=np.float64)
        s2_kurt = s2_df["kurtosis"].to_numpy(dtype=np.float64)
        s2_peak = s2_df["abs_peak"].to_numpy(dtype=np.float64)
        s2_cf = s2_df["crest_factor"].to_numpy(dtype=np.float64)

        # 5. Healthy baseline discovery & threshold calibration (Set 2 Bearing 1 ONLY)
        threshold_cfg, threshold_val_summary = calibrate_thresholds(
            s2_rms,
            s2_kurt,
            std_warning_k=cfg.threshold_std_warning,
            std_critical_k=cfg.threshold_std_critical,
            quantile_warning=cfg.threshold_quantile_warning,
            quantile_critical=cfg.threshold_quantile_critical,
            hysteresis_count=cfg.threshold_hysteresis_count,
        )
        save_threshold_config(threshold_cfg, paths.models_dir / "threshold_config.json")
        baseline_end = threshold_cfg.baseline_end_idx

        # 6. Autoencoder scaler (fitted strictly on Set 2 Bearing 1 healthy baseline)
        ae_scaler = fit_feature_scaler(
            s2_feat_mat[:baseline_end], method="standard", feature_names=FEATURE_NAMES
        )
        save_scaler(ae_scaler, paths.models_dir / "scaler.pkl")
        s2_ae_scaled_baseline = ae_scaler.transform(s2_feat_mat[:baseline_end])
        s2_ae_scaled_all = ae_scaler.transform(s2_feat_mat)

        # 7. Train & select Autoencoder
        print(f"[Autoencoder] Training on Set 2 Bearing 1 healthy baseline (0..{baseline_end}) using {device}...")
        t0 = time.perf_counter()
        ae_search = select_best_autoencoder(s2_ae_scaled_baseline, cfg=cfg, device=device)
        best_ae_res = ae_search["best"]
        best_ae = best_ae_res["model"]
        stage_timings["train_autoencoder_s"] = round(time.perf_counter() - t0, 3)

        pd.DataFrame(best_ae_res["history"]).to_csv(
            paths.training_history_dir / "autoencoder_history.csv", index=False
        )
        (paths.training_history_dir / "autoencoder_search.json").write_text(
            json.dumps(ae_search["trials"], indent=2), encoding="utf-8"
        )

        # 8. Compute AE reconstruction error & fit Health Index calibrator on Set 2 Bearing 1
        s2_ae_errors = compute_reconstruction_errors(best_ae, s2_ae_scaled_all, device=device)
        hi_calibrator = fit_health_index_calibrator(
            train_ae_errors=s2_ae_errors,
            train_rms=s2_rms,
            train_kurtosis=s2_kurt,
            baseline_end_idx=baseline_end,
            ema_alpha=0.25,
        )
        hi_calibrator.save(paths.models_dir / "health_index_config.json")
        s2_hi_out = hi_calibrator.transform_sequence(
            ae_recon_error=s2_ae_errors, rms=s2_rms, kurtosis=s2_kurt, apply_smoothing=True
        )
        s2_hi = s2_hi_out["health_index"]
        s2_hi_metrics = compute_health_index_metrics(s2_hi)

        # 9. RUL label generation & leakage-free GRU scaling/training on Set 2 Bearing 1
        s2_rul_info = generate_rul_labels(
            s2_ts_dt, failure_timestamp=s2_ts_dt[-1], cap_hours=None, nominal_rpm=cfg.nominal_rpm
        )
        s2_uncapped_rul = s2_rul_info["uncapped_rul_hours"]

        # Fit GRU scaler strictly on chronological training segment (0..split_idx)
        split_idx = int(np.floor(len(s2_df) * cfg.train_fraction))
        gru_feature_names = FEATURE_NAMES + ["log1p_ae_reconstruction_error", "health_index"]
        s2_gru_raw = np.column_stack([s2_feat_mat, np.log1p(np.maximum(s2_ae_errors, 0.0)), s2_hi])
        gru_scaler = fit_feature_scaler(
            s2_gru_raw[:split_idx], method="standard", feature_names=gru_feature_names
        )
        save_scaler(gru_scaler, paths.models_dir / "gru_scaler.pkl")
        s2_gru_scaled = np.clip(gru_scaler.transform(s2_gru_raw), -10.0, 10.0)

        print(f"[GRU] Running chronological hyperparameter search on Set 2 Bearing 1 (train 0..{split_idx}, val {split_idx}..{len(s2_df)}) using {device}...")
        t0 = time.perf_counter()
        gru_candidates = []
        for cap_opt in cfg.evaluate_capped_rul_hours:
            res_cap = select_best_gru(
                scaled_gru_features=s2_gru_scaled,
                rul_targets_hours=s2_uncapped_rul,
                timestamps=s2_ts_iso,
                cfg=cfg,
                device=device,
                cap_hours=cap_opt,
            )
            gru_candidates.append(res_cap)

        # Pick overall winner by lowest chronological validation MAE on Set 2 Bearing 1
        best_gru_search = min(gru_candidates, key=lambda c: c["best"]["best_val_mae"])
        best_gru_res = best_gru_search["best"]
        best_gru = best_gru_res["model"]
        best_split_data = best_gru_search["split_data"]
        stage_timings["train_gru_s"] = round(time.perf_counter() - t0, 3)

        pd.DataFrame(best_gru_res["history"]).to_csv(
            paths.training_history_dir / "gru_history.csv", index=False
        )
        all_gru_trials = [t for cand in gru_candidates for t in cand["trials"]]
        (paths.training_history_dir / "gru_search.json").write_text(
            json.dumps(all_gru_trials, indent=2), encoding="utf-8"
        )

        # Compute full Set 2 Bearing 1 predictions for error & plot reporting
        seq_len = int(best_gru_res["hyperparams"]["seq_length"])
        x_s2_all, y_s2_all, end_s2_all, ts_s2_all = build_chronological_sequences(
            s2_gru_scaled, s2_uncapped_rul, sequence_length=seq_len, timestamps=s2_ts_iso
        )
        s2_val_preds, s2_val_stds = predict_gru_with_uncertainty(
            best_gru,
            best_split_data["x_val"],
            device=device,
            baseline_val_rmse=best_gru_res["best_val_rmse"],
            mc_samples=15,
        )
        s2_val_metrics = compute_regression_metrics(best_split_data["y_val"], s2_val_preds)

        # 10. Save canonical PyTorch artefacts, schemas, and optional ONNX / MAX exports
        feature_schema = build_feature_schema(
            sampling_rate=cfg.sampling_rate_hz,
            expected_snapshot_length=cfg.expected_snapshot_length,
            scaler_method="standard_with_domain_variance_floor",
        )
        save_feature_schema(paths.models_dir / "feature_schema.json", feature_schema)

        onnx_status = _export_optional_onnx(best_ae, best_gru, seq_len, paths.exports_dir)

        max_comp_summary: dict[str, Any] = {"skipped": bool(args.skip_max)}
        if not args.skip_max:
            t0 = time.perf_counter()
            max_comp_summary = compile_and_export_max_models(
                best_ae,
                best_gru,
                seq_length=seq_len,
                max_artifacts_dir=paths.max_artifacts_dir,
                device_preference="auto" if device.type == "cuda" else "cpu",
            )
            stage_timings["max_compilation_s"] = round(time.perf_counter() - t0, 3)

        gru_feature_names = FEATURE_NAMES + ["log1p_ae_reconstruction_error", "health_index"]
        model_version = "1.0.0"
        training_metadata = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "training_experiment": "2nd_test",
            "training_bearing": "Bearing_1 (Channel 1, outer_race_failure)",
            "evaluation_bearings_unseen_during_training": [
                "1st_test Bearing_3 (Channels 5 & 6)",
                "1st_test Bearing_4 (Channels 7 & 8)",
            ],
            "pipeline_config": cfg.to_dict(),
            "threshold_validation": threshold_val_summary,
            "autoencoder_best": {
                "arch_config": best_ae_res["arch_config"],
                "hyperparams": best_ae_res["hyperparams"],
                "best_epoch": best_ae_res["best_epoch"],
                "best_val_loss": best_ae_res["best_val_loss"],
            },
            "gru_best": {
                "arch_config": best_gru_res["arch_config"],
                "hyperparams": best_gru_res["hyperparams"],
                "best_epoch": best_gru_res["best_epoch"],
                "cap_hours": best_gru_search["cap_hours"],
                "val_metrics": s2_val_metrics,
            },
            "set2_health_index_metrics": s2_hi_metrics,
            "environment": {
                "os": platform.platform(),
                "python_version": sys.version.split()[0],
                "cuda_info": cuda_info,
                "max_mojo_compat": compat_info,
                "onnx_exports": onnx_status,
                "max_compilation": max_comp_summary,
            },
        }
        checksums = save_model_artifacts(
            models_dir=paths.models_dir,
            ae_state_dict=best_ae.state_dict(),
            ae_arch_config=best_ae_res["arch_config"],
            gru_state_dict=best_gru.state_dict(),
            gru_arch_config=best_gru_res["arch_config"],
            gru_feature_names=gru_feature_names,
            sequence_length=seq_len,
            rul_cap_hours=best_gru_search["cap_hours"],
            val_rmse_hours=best_gru_res["best_val_rmse"],
            nominal_rpm=cfg.nominal_rpm,
            model_version=model_version,
            training_metadata=training_metadata,
        )

    if args.mode in ("all", "evaluate"):
        # 11. Independent Evaluation via standalone model_loader (verifies independent loading!)
        t0 = time.perf_counter()
        loaded_bundle = load_trained_bundle(models_dir=paths.models_dir, device=args.device)
        b3_eval = evaluate_unseen_bearing(
            "1st_test",
            "Bearing_3",
            paths.features_dir / "1st_test_bearing3_features.csv",
            loaded_bundle,
            paths,
            cfg,
            paths.evaluation_dir / "bearing3",
            force_recompute=args.force_features,
        )
        b4_eval = evaluate_unseen_bearing(
            "1st_test",
            "Bearing_4",
            paths.features_dir / "1st_test_bearing4_features.csv",
            loaded_bundle,
            paths,
            cfg,
            paths.evaluation_dir / "bearing4",
            force_recompute=args.force_features,
        )
        stage_timings["evaluation_set1_s"] = round(time.perf_counter() - t0, 3)

        if args.mode == "evaluate":
            print("Bearing 3 Evaluation:", json.dumps(b3_eval["summary"], indent=2))
            print("Bearing 4 Evaluation:", json.dumps(b4_eval["summary"], indent=2))
            return 0

        # 12. Benchmarks (Mojo vs Python/PyTorch, MAX vs PyTorch)
        mojo_bench = {"mojo_available": False, "results": {}}
        if not args.skip_mojo:
            t0 = time.perf_counter()
            mojo_bench = run_mojo_benchmarks(
                batch_sizes=(1, 64),
                signal_length=20480,
                repeats=8,
                out_json=paths.metrics_dir / "mojo_benchmarks.json",
            )
            stage_timings["mojo_benchmark_s"] = round(time.perf_counter() - t0, 3)

        max_bench = {"pytorch_cpu_ms": None, "pytorch_gpu_ms": None, "max_ms": None}
        if not args.skip_max:
            import time as _time

            t0 = time.perf_counter()
            x_ae_b32 = torch.randn(32, loaded_bundle.autoencoder.input_dim, dtype=torch.float32)
            x_gru_b32 = torch.randn(32, seq_len, loaded_bundle.gru.input_dim, dtype=torch.float32)
            ae_cpu_m = loaded_bundle.autoencoder.eval().cpu()
            gru_cpu_m = loaded_bundle.gru.eval().cpu()
            with torch.no_grad():
                _ = ae_cpu_m(x_ae_b32)
                _ = gru_cpu_m(x_gru_b32)
                _t0 = _time.perf_counter()
                for _ in range(15):
                    _ = ae_cpu_m(x_ae_b32)
                    _ = gru_cpu_m(x_gru_b32)
                pt_cpu_ms = round(((_time.perf_counter() - _t0) / 15) * 1000.0, 4)

            pt_gpu_ms = None
            if torch.cuda.is_available():
                ae_gpu_m = loaded_bundle.autoencoder.to("cuda")
                gru_gpu_m = loaded_bundle.gru.to("cuda")
                xg_ae = x_ae_b32.cuda()
                xg_gru = x_gru_b32.cuda()
                with torch.no_grad():
                    _ = ae_gpu_m(xg_ae)
                    _ = gru_gpu_m(xg_gru)
                    torch.cuda.synchronize()
                    _t0 = _time.perf_counter()
                    for _ in range(15):
                        _ = ae_gpu_m(xg_ae)
                        _ = gru_gpu_m(xg_gru)
                    torch.cuda.synchronize()
                    pt_gpu_ms = round(((_time.perf_counter() - _t0) / 15) * 1000.0, 4)
                loaded_bundle.autoencoder.to(loaded_bundle.device)
                loaded_bundle.gru.to(loaded_bundle.device)

            max_targets = max_comp_summary.get("targets", {})
            max_cpu_ms = max_targets.get("cpu", {}).get("batch32_latency_ms")
            max_gpu_ms = max_targets.get("gpu", {}).get("batch32_latency_ms")
            max_bench = {
                "batch_size": 32,
                "seq_length": seq_len,
                "pytorch_cpu_ms": pt_cpu_ms,
                "pytorch_gpu_ms": pt_gpu_ms,
                "max_cpu_ms": max_cpu_ms,
                "max_gpu_ms": max_gpu_ms,
                "max_ms": max_gpu_ms if max_gpu_ms is not None else max_cpu_ms,
                "max_compilation_targets": max_targets,
            }
            (paths.metrics_dir / "max_benchmarks.json").write_text(
                json.dumps(max_bench, indent=2), encoding="utf-8"
            )
            stage_timings["max_benchmark_s"] = round(time.perf_counter() - t0, 3)

        # Single-sequence inference latency check via public predict_bearing_rul API
        lat_samples = np.stack(
            [
                extract_bearing_channels(
                    load_snapshot_matrix(r.filepath, expected_channels=4), [0]
                )[:, 0]
                for r in s2_records[-seq_len:]
            ],
            axis=0,
        )
        inf_sample = predict_bearing_rul(raw_signal=lat_samples, bundle=loaded_bundle)

        # 13. Generate all 18 publication-quality plots
        t0 = time.perf_counter()
        early_idx = 10
        mid_idx = len(s2_records) // 2
        late_idx = len(s2_records) - 1
        early_sig = extract_bearing_channels(load_snapshot_matrix(s2_records[early_idx].filepath, 4), [0])[:, 0]
        mid_sig = extract_bearing_channels(load_snapshot_matrix(s2_records[mid_idx].filepath, 4), [0])[:, 0]
        late_sig = extract_bearing_channels(load_snapshot_matrix(s2_records[late_idx].filepath, 4), [0])[:, 0]

        plot_files = [
            plot_raw_vibration_snapshots(
                early_sig,
                mid_sig,
                late_sig,
                (
                    f"Early ({s2_ts_iso[early_idx]})",
                    f"Middle ({s2_ts_iso[mid_idx]})",
                    f"Late ({s2_ts_iso[late_idx]})",
                ),
                cfg.sampling_rate_hz,
                paths.plots_dir / "01_raw_vibration_snapshots.png",
            ),
            plot_rms_degradation(
                s2_ts_iso, s2_rms, "Set 2 Bearing 1", paths.plots_dir / "02_rms_degradation.png"
            ),
            plot_kurtosis_degradation(
                s2_ts_iso, s2_kurt, "Set 2 Bearing 1", paths.plots_dir / "03_kurtosis_degradation.png"
            ),
            plot_thresholds_overview(
                s2_ts_iso,
                s2_rms,
                s2_kurt,
                threshold_cfg.to_dict(),
                "Set 2 Bearing 1",
                paths.plots_dir / "04_rms_kurtosis_thresholds.png",
            ),
            plot_peak_and_crest_factor(
                s2_ts_iso,
                s2_peak,
                s2_cf,
                "Set 2 Bearing 1",
                paths.plots_dir / "05_peak_and_crest_factor.png",
            ),
            plot_fft_comparison(
                early_sig,
                late_sig,
                s2_ts_iso[early_idx],
                s2_ts_iso[late_idx],
                cfg.sampling_rate_hz,
                paths.plots_dir / "06_fft_spectrum_comparison.png",
            ),
            plot_envelope_spectrum_comparison(
                early_sig,
                late_sig,
                s2_ts_iso[early_idx],
                s2_ts_iso[late_idx],
                cfg.sampling_rate_hz,
                paths.plots_dir / "07_envelope_spectrum_comparison.png",
            ),
            plot_spectral_kurtosis_analysis(
                early_sig,
                late_sig,
                s2_ts_iso[early_idx],
                s2_ts_iso[late_idx],
                cfg.sampling_rate_hz,
                paths.plots_dir / "08_spectral_kurtosis_analysis.png",
            ),
            plot_autoencoder_loss(
                best_ae_res["history"], paths.plots_dir / "09_autoencoder_loss.png"
            ),
            plot_autoencoder_reconstruction_timeline(
                s2_ts_iso,
                s2_ae_errors,
                baseline_end,
                paths.plots_dir / "10_autoencoder_reconstruction_timeline.png",
            ),
            plot_health_index_curve(
                s2_ts_iso, s2_hi, "Set 2 Bearing 1", paths.plots_dir / "11_health_index_curve.png"
            ),
            plot_gru_training_history(
                best_gru_res["history"], paths.plots_dir / "12_gru_training_history.png"
            ),
            plot_actual_vs_predicted_rul(
                best_split_data["val_timestamps"],
                best_split_data["y_val"],
                s2_val_preds,
                "Set 2 Bearing 1 (Chronological Validation)",
                paths.plots_dir / "13_set2_val_actual_vs_predicted_rul.png",
                y_std=s2_val_stds,
            ),
            plot_rul_error_distribution(
                s2_val_preds - best_split_data["y_val"],
                "Set 2 Bearing 1 Validation",
                paths.plots_dir / "14_set2_val_error_distribution.png",
            ),
            plot_actual_vs_predicted_rul(
                b3_eval["end_ts"],
                b3_eval["y_true"],
                b3_eval["y_pred"],
                "Set 1 Bearing 3 (Unseen Inner-Race Defect)",
                paths.plots_dir / "15a_bearing3_actual_vs_predicted_rul.png",
                y_std=b3_eval["y_std"],
            ),
            plot_actual_vs_predicted_rul(
                b4_eval["end_ts"],
                b4_eval["y_true"],
                b4_eval["y_pred"],
                "Set 1 Bearing 4 (Unseen Roller-Element Defect)",
                paths.plots_dir / "15b_bearing4_actual_vs_predicted_rul.png",
                y_std=b4_eval["y_std"],
            ),
            plot_health_index_curve(
                b3_eval["timestamps_iso"],
                b3_eval["health_index"],
                "Set 1 Bearing 3",
                paths.plots_dir / "15c_bearing3_health_index.png",
            ),
            plot_health_index_curve(
                b4_eval["timestamps_iso"],
                b4_eval["health_index"],
                "Set 1 Bearing 4",
                paths.plots_dir / "15d_bearing4_health_index.png",
            ),
            plot_cross_bearing_comparison(
                {
                    "Set 2 B1 Val": s2_val_metrics,
                    "Set 1 B3 (Inner)": b3_eval["summary"]["regression_metrics"],
                    "Set 1 B4 (Roller)": b4_eval["summary"]["regression_metrics"],
                },
                paths.plots_dir / "16_cross_bearing_comparison.png",
            ),
            plot_benchmark_comparison(
                mojo_bench,
                max_bench,
                paths.plots_dir / "17_mojo_max_benchmark_comparison.png",
            ),
        ]

        gpu_mem_summary = {
            "AE Peak VRAM": best_ae_res["gpu_memory_mb"]["max_allocated_mb"],
            "GRU Peak VRAM": best_gru_res["gpu_memory_mb"]["max_allocated_mb"],
            "Current Allocated": get_gpu_memory_stats(device)["allocated_mb"],
            "Current Reserved": get_gpu_memory_stats(device)["reserved_mb"],
        }
        stage_timings["plotting_s"] = round(time.perf_counter() - t0, 3)
        stage_timings["total_pipeline_s"] = round(time.perf_counter() - t_pipeline_start, 3)

        plot_files.append(
            plot_gpu_and_timing_report(
                stage_timings,
                gpu_mem_summary,
                paths.plots_dir / "18_gpu_memory_and_timing_report.png",
            )
        )

        # Save comprehensive final evaluation & comparison report
        final_report = {
            "dataset_inspection_status": "verified",
            "training_bearing": "2nd_test Bearing_1 (Channel 1, outer_race_failure)",
            "evaluation_bearings": [
                "1st_test Bearing_3 (Channels 5 & 6, inner_race_defect)",
                "1st_test Bearing_4 (Channels 7 & 8, roller_element_defect)",
            ],
            "unused_inventoried_experiment": "4th_test (Set No. 3 in Readme)",
            "execution_device": str(device),
            "cuda_info": cuda_info,
            "max_mojo_compat": compat_info,
            "autoencoder_summary": {
                "best_epoch": best_ae_res["best_epoch"],
                "best_val_loss": best_ae_res["best_val_loss"],
                "arch": best_ae_res["arch_config"],
            },
            "gru_summary": {
                "best_epoch": best_gru_res["best_epoch"],
                "seq_length": seq_len,
                "cap_hours": best_gru_search["cap_hours"],
                "arch": best_gru_res["arch_config"],
                "chronological_val_metrics": s2_val_metrics,
            },
            "set2_health_index_metrics": s2_hi_metrics,
            "bearing3_evaluation": b3_eval["summary"],
            "bearing4_evaluation": b4_eval["summary"],
            "mojo_benchmarks": mojo_bench,
            "max_benchmarks": max_bench,
            "single_sequence_inference_latency_ms": inf_sample["inference_latency_ms"],
            "stage_timings_seconds": stage_timings,
            "gpu_memory_mb": gpu_mem_summary,
            "saved_models_dir": str(paths.models_dir),
            "artifact_checksums_sha256": checksums,
            "generated_plots": plot_files,
            "scientific_limitations": [
                "Only 1 independent bearing trajectory (Set 2 Bearing 1, 163.83 h) is used for training.",
                "Set 1 runs over 827.56 wall-clock hours with 21 acquisition gaps >1 h (totaling >22 days of unknown downtime/stoppages), creating severe domain and scale shift relative to Set 2.",
                "Because true machine operating vs stopped time during Set 1 gaps cannot be verified from filenames alone, cycle counts use the documented nominal 2,000 RPM assumption.",
                "Thousands of snapshots from one bearing do not equal thousands of independent bearing lifetimes; universal industrial generalization is not claimed.",
            ],
        }
        (paths.evaluation_dir / "comparison" / "cross_bearing_comparison.json").write_text(
            json.dumps(final_report, indent=2), encoding="utf-8"
        )
        (paths.metrics_dir / "final_pipeline_report.json").write_text(
            json.dumps(final_report, indent=2), encoding="utf-8"
        )

        # Print clean executive console report
        print("\n" + "=" * 78)
        print("NASA IMS BEARING RUL PREDICTION SYSTEM - EXECUTION REPORT")
        print("=" * 78)
        print(f"Dataset Inspection       : VERIFIED (2nd_test=984, 1st_test=2156, 4th_test=6324 inventoried)")
        print(f"Training Bearing         : Set 2 Bearing 1 (Channel 1, outer_race_failure)")
        print(f"Evaluation Bearings      : Set 1 Bearing 3 (Ch 5&6, inner_race), Bearing 4 (Ch 7&8, roller)")
        print(f"Execution Device         : {device} | PyTorch CUDA: {cuda_info['cuda_available']} ({cuda_info.get('device_name')})")
        print(f"MAX / Mojo Compatibility : MAX={compat_info.get('max_version')} (CPU={compat_info.get('max_graph_cpu_ok')}, GPU={compat_info.get('max_graph_gpu_ok')}) | Mojo={compat_info.get('mojo_version')} (CustomOp={compat_info.get('mojo_custom_op_library_ok')})")
        print(f"Autoencoder Best         : Epoch {best_ae_res['best_epoch']} | Val MSE={best_ae_res['best_val_loss']:.6f} | HI Monotonicity={s2_hi_metrics['monotonicity']:.4f}, Spearman={s2_hi_metrics['spearman_rho_vs_time']:.4f}")
        print(f"GRU Best Checkpoint      : Epoch {best_gru_res['best_epoch']} | SeqLen={seq_len} | CapHours={best_gru_search['cap_hours']}")
        print(f"Set 2 Val Metrics        : MAE={s2_val_metrics['mae_hours']:.3f}h | RMSE={s2_val_metrics['rmse_hours']:.3f}h | R2={s2_val_metrics['r2']:.4f} | PHM_Mean={s2_val_metrics['nasa_phm_score']['score_mean']:.3f}")
        b3m = b3_eval["summary"]["regression_metrics"]
        b4m = b4_eval["summary"]["regression_metrics"]
        print(f"Set 1 Bearing 3 (Unseen) : MAE={b3m['mae_hours']:.3f}h | RMSE={b3m['rmse_hours']:.3f}h | R2={b3m['r2']:.4f} | PHM_Mean={b3m['nasa_phm_score']['score_mean']:.3f} | HI_Rho={b3_eval['summary']['health_index_metrics']['spearman_rho_vs_time']:.4f}")
        print(f"Set 1 Bearing 4 (Unseen) : MAE={b4m['mae_hours']:.3f}h | RMSE={b4m['rmse_hours']:.3f}h | R2={b4m['r2']:.4f} | PHM_Mean={b4m['nasa_phm_score']['score_mean']:.3f} | HI_Rho={b4_eval['summary']['health_index_metrics']['spearman_rho_vs_time']:.4f}")
        print(f"Pipeline Duration        : {stage_timings['total_pipeline_s']:.2f}s | Inference Latency: {inf_sample['inference_latency_ms']:.2f} ms")
        print(f"GPU Peak VRAM (AE / GRU) : {gpu_mem_summary['AE Peak VRAM']:.2f} MB / {gpu_mem_summary['GRU Peak VRAM']:.2f} MB")
        print(f"Saved Models Directory   : {paths.models_dir}")
        print(f"Plots Generated          : {len(plot_files)} figures in {paths.plots_dir}")
        print("=" * 78)

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NASA IMS Bearing RUL Prediction System")
    parser.add_argument(
        "--mode",
        choices=("all", "inspect", "train", "evaluate", "infer"),
        default="all",
        help="Execution mode (default: all)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Preferred PyTorch execution device",
    )
    parser.add_argument("--force-inspect", action="store_true", help="Force re-running dataset inspection")
    parser.add_argument("--force-features", action="store_true", help="Force recomputing extracted features")
    parser.add_argument("--skip-mojo", action="store_true", help="Skip Mojo benchmarks")
    parser.add_argument("--skip-max", action="store_true", help="Skip MAX graph compilation & benchmarks")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_complete_pipeline(parse_args()))
