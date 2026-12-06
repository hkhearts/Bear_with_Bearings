"""Complete dataset inspection and manifest generation for NASA IMS Bearing Data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import EXPERIMENTS, PathConfig
from .data_loader import list_snapshot_records, load_snapshot_matrix
from .timestamp_parser import compute_interval_statistics


def inspect_experiment(
    experiment_name: str,
    raw_dir: Path | None = None,
    zero_std_eps: float = 1e-12,
) -> dict[str, Any]:
    """Inspect every snapshot file in an experiment without altering raw measurements."""
    spec = EXPERIMENTS[experiment_name]
    records, ignored = list_snapshot_records(experiment_name, raw_dir=raw_dir)

    malformed_files: list[dict[str, str]] = []
    row_counts: list[int] = []
    col_counts: list[int] = []
    nan_files: list[str] = []
    inf_files: list[str] = []
    all_zero_files: list[str] = []
    zero_channel_files: list[dict[str, Any]] = []
    flatline_channel_files: list[dict[str, Any]] = []

    channel_mins = np.full(spec.expected_channels, np.inf, dtype=np.float64)
    channel_maxs = np.full(spec.expected_channels, -np.inf, dtype=np.float64)
    channel_abs_maxs = np.zeros(spec.expected_channels, dtype=np.float64)
    channel_sum = np.zeros(spec.expected_channels, dtype=np.float64)
    channel_sum_sq = np.zeros(spec.expected_channels, dtype=np.float64)
    channel_count = np.zeros(spec.expected_channels, dtype=np.int64)

    manifest_rows: list[dict[str, Any]] = []

    for rec in records:
        try:
            mat = load_snapshot_matrix(rec.filepath, expected_channels=None, dtype=np.float64)
        except Exception as exc:
            malformed_files.append({"filename": rec.filename, "error": str(exc)})
            continue

        rows, cols = mat.shape
        row_counts.append(rows)
        col_counts.append(cols)

        has_nan = bool(np.isnan(mat).any())
        has_inf = bool(np.isinf(mat).any())
        if has_nan:
            nan_files.append(rec.filename)
        if has_inf:
            inf_files.append(rec.filename)

        if np.all(mat == 0.0):
            all_zero_files.append(rec.filename)

        zero_chs = [int(c) for c in range(cols) if np.all(mat[:, c] == 0.0)]
        if zero_chs:
            zero_channel_files.append({"filename": rec.filename, "channels": zero_chs})

        flat_chs = [int(c) for c in range(cols) if float(np.std(mat[:, c])) <= zero_std_eps]
        if flat_chs:
            flatline_channel_files.append({"filename": rec.filename, "channels": flat_chs})

        if cols == spec.expected_channels and not has_nan and not has_inf:
            channel_mins = np.minimum(channel_mins, mat.min(axis=0))
            channel_maxs = np.maximum(channel_maxs, mat.max(axis=0))
            channel_abs_maxs = np.maximum(channel_abs_maxs, np.abs(mat).max(axis=0))
            channel_sum += mat.sum(axis=0)
            channel_sum_sq += np.square(mat).sum(axis=0)
            channel_count += rows

        rms_per_ch = np.sqrt(np.mean(np.square(mat), axis=0))
        row_entry: dict[str, Any] = {
            "index": rec.index,
            "filename": rec.filename,
            "timestamp": rec.timestamp.isoformat(),
            "rows": rows,
            "cols": cols,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "all_zero": bool(np.all(mat == 0.0)),
        }
        for c in range(cols):
            row_entry[f"ch{c + 1}_rms"] = float(rms_per_ch[c])
            row_entry[f"ch{c + 1}_abs_max"] = float(np.abs(mat[:, c]).max())
        manifest_rows.append(row_entry)

    interval_stats = compute_interval_statistics([r.timestamp for r in records], nominal_seconds=600.0)

    channel_stats: dict[str, Any] = {}
    for c in range(spec.expected_channels):
        n = int(channel_count[c])
        if n > 0:
            mean_val = float(channel_sum[c] / n)
            var_val = float(max(0.0, (channel_sum_sq[c] / n) - mean_val * mean_val))
            std_val = float(np.sqrt(var_val))
            channel_stats[f"ch{c + 1}"] = {
                "sample_count": n,
                "min": float(channel_mins[c]),
                "max": float(channel_maxs[c]),
                "abs_max": float(channel_abs_maxs[c]),
                "mean": mean_val,
                "std": std_val,
            }

    unique_rows = sorted(set(row_counts))
    unique_cols = sorted(set(col_counts))

    report = {
        "experiment": experiment_name,
        "readme_set_id": spec.readme_set_id,
        "bearing_channels_1based": {
            b: [idx + 1 for idx in chs] for b, chs in spec.bearing_channels.items()
        },
        "documented_failures": spec.documented_failures,
        "documented_file_count": spec.documented_file_count,
        "actual_valid_snapshot_count": len(records),
        "file_count_matches_readme": len(records) == spec.documented_file_count,
        "ignored_non_snapshot_files": [p.name for p in ignored],
        "expected_samples_per_snapshot": spec.expected_samples,
        "observed_row_counts": unique_rows,
        "expected_channels": spec.expected_channels,
        "observed_col_counts": unique_cols,
        "sampling_rate_hz": spec.sampling_rate_hz,
        "malformed_files_count": len(malformed_files),
        "malformed_files": malformed_files[:20],
        "nan_files_count": len(nan_files),
        "nan_files": nan_files[:20],
        "inf_files_count": len(inf_files),
        "inf_files": inf_files[:20],
        "all_zero_snapshots_count": len(all_zero_files),
        "all_zero_snapshots": all_zero_files[:20],
        "zero_channel_snapshots_count": len(zero_channel_files),
        "zero_channel_snapshots": zero_channel_files[:20],
        "flatline_channel_snapshots_count": len(flatline_channel_files),
        "flatline_channel_snapshots": flatline_channel_files[:20],
        "timestamp_and_interval_summary": interval_stats,
        "amplitude_distributions": channel_stats,
    }
    return {"report": report, "manifest": pd.DataFrame(manifest_rows)}


def run_full_dataset_inspection(paths: PathConfig | None = None) -> dict[str, Any]:
    """Inspect all three NASA IMS experiments and write JSON/CSV/Markdown reports."""
    cfg = paths if paths is not None else PathConfig()
    cfg.ensure_all()

    summary: dict[str, Any] = {
        "raw_dir": str(cfg.raw_dir),
        "role_assignment": {
            "training_experiment": "2nd_test",
            "training_bearing": "Bearing_1 (Channel 1, outer-race failure)",
            "evaluation_experiment": "1st_test",
            "evaluation_bearings": [
                "Bearing_3 (Channels 5 & 6, inner-race defect)",
                "Bearing_4 (Channels 7 & 8, roller-element defect)",
            ],
            "inventoried_unused_experiment": "4th_test (Set No. 3 in Readme; extracted from 3rd_test.rar into 4th_test/txt)",
        },
        "experiments": {},
    }

    md_lines = [
        "# NASA IMS Bearing Dataset Inspection Report",
        "",
        "## Experiment Role Assignment",
        "- **Primary Training Experiment**: `2nd_test` (Set No. 2) — **Bearing 1 (Channel 1, outer-race failure)**",
        "- **Independent Evaluation Experiment**: `1st_test` (Set No. 1) — **Bearing 3 (Channels 5 & 6, inner-race defect)** and **Bearing 4 (Channels 7 & 8, roller-element defect)**",
        "- **Discovered & Inventoried (Excluded from Training/Eval)**: `4th_test` (`4th_test/txt`, documented as Set No. 3 in Readme PDF)",
        "",
    ]

    for exp_name in ("2nd_test", "1st_test", "4th_test"):
        spec = EXPERIMENTS[exp_name]
        exp_dir = cfg.raw_dir / spec.raw_subdir
        if not exp_dir.exists():
            summary["experiments"][exp_name] = {"present": False, "path": str(exp_dir)}
            continue

        result = inspect_experiment(exp_name, raw_dir=cfg.raw_dir)
        rep = result["report"]
        manifest_df = result["manifest"]

        manifest_path = cfg.manifests_dir / f"{exp_name}_manifest.csv"
        manifest_df.to_csv(manifest_path, index=False)

        exp_report_path = cfg.inspected_dir / f"{exp_name}_inspection.json"
        exp_report_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

        summary["experiments"][exp_name] = rep

        ts_info = rep["timestamp_and_interval_summary"]
        md_lines.extend(
            [
                f"## {exp_name} ({rep['readme_set_id']})",
                f"- **Files**: {rep['actual_valid_snapshot_count']} valid snapshots (Readme states {rep['documented_file_count']}; matches={rep['file_count_matches_readme']})",
                f"- **Shape per Snapshot**: rows={rep['observed_row_counts']}, channels={rep['observed_col_counts']} @ {rep['sampling_rate_hz']} Hz",
                f"- **Bearing-to-Channel Mapping (1-based)**: `{rep['bearing_channels_1based']}`",
                f"- **Documented Failures**: `{rep['documented_failures']}`",
                f"- **Timestamp Coverage**: `{ts_info.get('start_timestamp')}` to `{ts_info.get('end_timestamp')}` ({ts_info.get('duration_hours')} hours)",
                f"- **Intervals**: min={ts_info.get('min_delta_seconds')}s, median={ts_info.get('median_delta_seconds')}s, max={ts_info.get('max_delta_seconds')}s, non-10min={ts_info.get('non_nominal_interval_count')}, gaps>1h={ts_info.get('large_gap_count_gt_1h')}",
                f"- **Data Quality**: malformed={rep['malformed_files_count']}, NaN={rep['nan_files_count']}, Inf={rep['inf_files_count']}, all_zero={rep['all_zero_snapshots_count']}, zero_channel={rep['zero_channel_snapshots_count']}, flatline={rep['flatline_channel_snapshots_count']}",
                "",
            ]
        )

    summary_path = cfg.inspected_dir / "dataset_inspection_report.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_path = cfg.inspected_dir / "dataset_inspection_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return summary
