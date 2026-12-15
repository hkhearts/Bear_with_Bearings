"""Singleton laboratory service managing trained ML bundle, datasets, and system diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from MAX.compatibility_checks.check_max_env import check_max_and_mojo_compatibility
from Mojo.python_bindings.mojo_ops import TIME_STAT_NAMES, get_mojo_op_library
from Training.config import EXPERIMENTS, PathConfig, PipelineConfig
from Training.data_loader import SnapshotRecord, list_snapshot_records, verify_required_dataset
from Training.feature_extraction import FEATURE_METADATA
_FEATURE_NAMES = [f["name"] for f in FEATURE_METADATA]
from Training.gpu_manager import get_gpu_memory_stats, verify_cuda_environment
from Training.model_loader import LoadedBearingRULBundle, load_trained_bundle


@dataclass
class FeatureSnapshotRecord:
    """Chronological snapshot record backed by verified pre-extracted NASA IMS features."""

    index: int
    filename: str
    timestamp: datetime
    features: dict[str, float]


class LabService:
    """Authoritative backend holder for loaded model bundle, datasets, and diagnostics."""

    def __init__(self, device: str = "auto") -> None:
        self.paths = PathConfig()
        self.pipeline_cfg = PipelineConfig()
        self.bundle: LoadedBearingRULBundle | None = None
        self.bundle_load_error: str | None = None
        self.bundle_load_ms: float | None = None
        self.device_pref = device
        self._records_cache: dict[str, list[SnapshotRecord]] = {}
        self._feature_records_cache: dict[tuple[str, str], list[FeatureSnapshotRecord]] = {}
        self._cloud_visuals_cache: dict[tuple[str, str], dict[str, np.ndarray] | None] = {}
        self._inspection_cache: dict[str, Any] | None = None
        self._compat_cache: dict[str, Any] | None = None
        self._cuda_cache: dict[str, Any] | None = None

    def initialize(self) -> None:
        """Load trained model bundle once and pre-index dataset records read-only."""
        t0 = time.perf_counter()
        try:
            self.bundle = load_trained_bundle(models_dir=self.paths.models_dir, device=self.device_pref)
            self.bundle_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.bundle_load_error = None
        except Exception as exc:
            self.bundle = None
            self.bundle_load_error = f"{type(exc).__name__}: {exc}"

        self._cuda_cache = verify_cuda_environment(run_smoke_test=True)
        compat_path = self.paths.root / "MAX" / "compatibility_checks" / "max_compatibility_report.json"
        if compat_path.exists():
            try:
                saved = json.loads(compat_path.read_text(encoding="utf-8"))
                if bool(torch.cuda.is_available()) == bool(saved.get("torch_cuda_available")):
                    self._compat_cache = saved
                else:
                    self._compat_cache = check_max_and_mojo_compatibility()
            except Exception:
                self._compat_cache = check_max_and_mojo_compatibility()
        else:
            self._compat_cache = check_max_and_mojo_compatibility()

        insp_path = self.paths.inspected_dir / "dataset_inspection_report.json"
        if insp_path.exists():
            try:
                self._inspection_cache = json.loads(insp_path.read_text(encoding="utf-8"))
            except Exception:
                self._inspection_cache = None

    def get_records(self, experiment_name: str) -> list[SnapshotRecord]:
        if experiment_name not in self._records_cache:
            try:
                records, _ = list_snapshot_records(experiment_name, raw_dir=self.paths.raw_dir)
                self._records_cache[experiment_name] = records
            except FileNotFoundError:
                self._records_cache[experiment_name] = []
        return self._records_cache[experiment_name]

    def _feature_csv_path(self, experiment_name: str, bearing_name: str) -> Path:
        b_slug = bearing_name.lower().replace("_", "")
        return self.paths.features_dir / f"{experiment_name}_{b_slug}_features.csv"

    def get_feature_records(self, experiment_name: str, bearing_name: str) -> list[FeatureSnapshotRecord]:
        key = (experiment_name, bearing_name)
        if key not in self._feature_records_cache:
            csv_path = self._feature_csv_path(experiment_name, bearing_name)
            if not csv_path.exists():
                self._feature_records_cache[key] = []
            else:
                df = pd.read_csv(csv_path)
                out: list[FeatureSnapshotRecord] = []
                for idx, row in df.iterrows():
                    ts = datetime.fromisoformat(str(row["timestamp"]))
                    feats = {name: float(row[name]) for name in _FEATURE_NAMES if name in row}
                    out.append(
                        FeatureSnapshotRecord(
                            index=int(row.get("index", idx)),
                            filename=str(row.get("filename", f"snapshot_{idx}")),
                            timestamp=ts,
                            features=feats,
                        )
                    )
                self._feature_records_cache[key] = out
        return self._feature_records_cache[key]

    def get_records_for_bearing(
        self, experiment_name: str, bearing_name: str
    ) -> tuple[list[SnapshotRecord | FeatureSnapshotRecord], str]:
        """Return raw snapshot records when available locally, else verified pre-extracted feature records."""
        raw_records = self.get_records(experiment_name)
        if raw_records:
            return list(raw_records), "RAW_WAVEFORM_LOCAL"
        feat_records = self.get_feature_records(experiment_name, bearing_name)
        if feat_records:
            return list(feat_records), "PRE_EXTRACTED_FEATURES_CLOUD"
        return [], "UNAVAILABLE"

    def get_cloud_visual_signals(
        self,
        experiment_name: str,
        bearing_name: str,
        idx: int,
        cur_feats: dict[str, float],
    ) -> dict[str, Any] | None:
        """Load compact real NASA IMS visual signals (waveform/FFT/envelope/SK) when raw files are absent."""
        key = (experiment_name, bearing_name)
        if key not in self._cloud_visuals_cache:
            slug = bearing_name.lower().replace("_", "")
            npz_path = self.paths.root / "dataset" / "cloud_visuals" / f"{experiment_name}_{slug}_visuals.npz"
            if not npz_path.exists():
                self._cloud_visuals_cache[key] = None
            else:
                with np.load(npz_path, allow_pickle=False) as z:
                    self._cloud_visuals_cache[key] = {k: z[k] for k in z.files}

        archive = self._cloud_visuals_cache[key]
        if archive is None or idx < 0 or idx >= int(archive["waveforms"].shape[0]):
            return None

        t0 = time.perf_counter()
        wf_t = [round(float(v), 3) for v in archive["wf_time_ms"]]
        wf_y = [round(float(v), 5) for v in archive["waveforms"][idx]]
        fft_f = [round(float(v), 2) for v in archive["fft_freqs_hz"]]
        fft_m = [round(float(v), 6) for v in archive["fft_mags"][idx]]
        env_f = [round(float(v), 2) for v in archive["env_freqs_hz"]]
        env_m = [round(float(v), 6) for v in archive["env_mags"][idx]]
        sk_f = [round(float(v), 2) for v in archive["sk_freqs_hz"]]
        sk_v = [round(float(v), 4) for v in archive["sk_vals"][idx]]
        meta = archive["meta"][idx]
        mojo_time_stats = {
            name: round(float(cur_feats.get(name, 0.0)), 6)
            for name in TIME_STAT_NAMES
        }
        return {
            "waveform": {
                "time_ms": wf_t,
                "amplitude": wf_y,
                "original_samples": 20480,
                "displayed_points": len(wf_y),
            },
            "fft_spectrum": {
                "freqs_hz": fft_f,
                "magnitudes": fft_m,
                "backend": "python_numpy_rfft",
            },
            "envelope_spectrum": {
                "freqs_hz": env_f,
                "magnitudes": env_m,
                "bandpass_hz": [round(float(meta[4]), 1), round(float(meta[5]), 1)],
                "backend": "python_scipy_hilbert",
            },
            "spectral_kurtosis": {
                "freqs_hz": sk_f,
                "sk_values": sk_v,
                "peak_freq_hz": round(float(meta[0]), 2),
                "peak_sk": round(float(meta[1]), 4),
                "optimal_band_hz": [round(float(meta[2]), 1), round(float(meta[3]), 1)],
                "backend": "python_scipy_stft_sk",
            },
            "mojo_time_stats": {
                "values": mojo_time_stats,
                "backend": "numpy_fallback",
            },
            "signal_processing_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def get_dataset_inventory(self) -> dict[str, Any]:
        """Return verified metadata and role assignments for NASA IMS experiments."""
        ds_status = verify_required_dataset(raw_dir=self.paths.raw_dir)
        datasets: list[dict[str, Any]] = []

        role_map = {
            ("2nd_test", "Bearing_1"): {
                "id": "set2_bearing1",
                "label": "Set 2 / Bearing 1 — Training & Calibration Trajectory",
                "role": "TRAINING_CALIBRATION",
                "fault_description": "Outer-race failure (documented)",
                "default": True,
            },
            ("1st_test", "Bearing_3"): {
                "id": "set1_bearing3",
                "label": "Set 1 / Bearing 3 — Independent Unseen Evaluation",
                "role": "UNSEEN_EVALUATION",
                "fault_description": "Inner-race defect (documented, dual X/Y channels)",
                "default": False,
            },
            ("1st_test", "Bearing_4"): {
                "id": "set1_bearing4",
                "label": "Set 1 / Bearing 4 — Independent Unseen Evaluation",
                "role": "UNSEEN_EVALUATION",
                "fault_description": "Rolling-element defect (documented, dual X/Y channels)",
                "default": False,
            },
        }

        for (exp_name, bearing_name), meta in role_map.items():
            spec = EXPERIMENTS[exp_name]
            records, data_source_mode = self.get_records_for_bearing(exp_name, bearing_name)
            start_ts = records[0].timestamp.isoformat() if records else None
            end_ts = records[-1].timestamp.isoformat() if records else None
            duration_hours = (
                round((records[-1].timestamp - records[0].timestamp).total_seconds() / 3600.0, 4)
                if len(records) >= 2
                else 0.0
            )
            ch_indices = spec.bearing_channels[bearing_name]
            datasets.append(
                {
                    **meta,
                    "experiment_name": exp_name,
                    "readme_set_id": spec.readme_set_id,
                    "bearing_name": bearing_name,
                    "channels_1based": [c + 1 for c in ch_indices],
                    "available": len(records) > 0,
                    "data_source_mode": data_source_mode,
                    "snapshot_count": len(records),
                    "samples_per_snapshot": spec.expected_samples,
                    "sampling_rate_hz": spec.sampling_rate_hz,
                    "nominal_interval_seconds": 600,
                    "start_timestamp": start_ts,
                    "end_timestamp": end_ts,
                    "duration_hours": duration_hours,
                }
            )

        # Also report inventoried 4th_test status transparently
        exp4_info = ds_status.get("experiments", {}).get("4th_test", {})
        any_available = any(bool(d["available"]) for d in datasets)
        return {
            "dataset_ok": bool(ds_status.get("ok", False)) or any_available,
            "selectable_experiments": datasets,
            "inventoried_unused": {
                "experiment_name": "4th_test",
                "readme_set_id": EXPERIMENTS["4th_test"].readme_set_id,
                "snapshot_count": exp4_info.get("valid_snapshots", 0),
                "role": "INVENTORIED_EXCLUDED",
            },
        }

    def get_system_status(self) -> dict[str, Any]:
        """Return live backend, model bundle, threshold, and execution device status."""
        mojo_lib, mojo_err = get_mojo_op_library()
        cuda_info = self._cuda_cache or verify_cuda_environment(run_smoke_test=False)
        compat = self._compat_cache or {}

        bundle_loaded = self.bundle is not None
        active_device = str(self.bundle.device) if self.bundle is not None else "unavailable"
        if bundle_loaded and self.bundle.device.type == "cuda":
            execution_path = "PYTORCH CUDA"
        elif bundle_loaded:
            execution_path = "CPU INFERENCE"
        else:
            execution_path = "UNAVAILABLE"

        return {
            "backend_connected": True,
            "model_bundle_loaded": bundle_loaded,
            "model_bundle_load_error": self.bundle_load_error,
            "model_bundle_load_ms": self.bundle_load_ms,
            "execution_path": execution_path,
            "inference_device": active_device,
            "model_version": (
                self.bundle.model_config.get("model_version", "1.0.0") if bundle_loaded else None
            ),
            "sequence_length": (
                int(self.bundle.model_config.get("sequence_length", 32)) if bundle_loaded else 32
            ),
            "sampling_rate_hz": self.pipeline_cfg.sampling_rate_hz,
            "expected_snapshot_length": self.pipeline_cfg.expected_snapshot_length,
            "nominal_rpm": self.pipeline_cfg.nominal_rpm,
            "thresholds": self.bundle.threshold_config.to_dict() if bundle_loaded else None,
            "health_index_config": self.bundle.health_index_calibrator.to_dict() if bundle_loaded else None,
            "feature_schema_summary": {
                "num_features": len(self.bundle.feature_schema.get("feature_names", [])) if bundle_loaded else 0,
                "kurtosis_convention": (
                    self.bundle.feature_schema.get("kurtosis_convention", "excess") if bundle_loaded else "excess"
                ),
            },
            "cuda_available": bool(cuda_info.get("cuda_available", False)),
            "gpu_name": cuda_info.get("device_name"),
            "mojo_available": mojo_lib is not None,
            "mojo_error": mojo_err,
            "max_available": bool(compat.get("max_graph_cpu_ok", False)),
            "max_gpu_ok": bool(compat.get("max_graph_gpu_ok", False)),
        }

    def get_full_diagnostics(self) -> dict[str, Any]:
        """Return live hardware, software, ML checkpoint, MAX/Mojo, and benchmark diagnostics."""
        sys_status = self.get_system_status()
        cuda_info = verify_cuda_environment(run_smoke_test=True)
        gpu_mem = get_gpu_memory_stats(self.bundle.device if self.bundle else None)
        compat = self._compat_cache or check_max_and_mojo_compatibility()

        mojo_bench = None
        max_bench = None
        mojo_bench_path = self.paths.metrics_dir / "mojo_benchmarks.json"
        max_bench_path = self.paths.metrics_dir / "max_benchmarks.json"
        if mojo_bench_path.exists():
            mojo_bench = json.loads(mojo_bench_path.read_text(encoding="utf-8"))
        if max_bench_path.exists():
            max_bench = json.loads(max_bench_path.read_text(encoding="utf-8"))

        return {
            "python_version": sys.version.split()[0],
            "os": platform.platform(),
            "torch_version": torch.__version__,
            "cuda": cuda_info,
            "gpu_memory_mb": gpu_mem,
            "system_status": sys_status,
            "max_mojo_compatibility": compat,
            "model_config": self.bundle.model_config if self.bundle else None,
            "artifact_checksums_sha256": (
                self.bundle.metadata.get("artifact_checksums_sha256", {}) if self.bundle else {}
            ),
            "mojo_benchmarks": mojo_bench,
            "max_benchmarks": max_bench,
            "dataset_status": verify_required_dataset(raw_dir=self.paths.raw_dir),
        }


LAB_SERVICE = LabService()
