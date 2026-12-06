"""NASA IMS ASCII vibration dataset ingestion and chronological loading."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import EXPERIMENTS, ExperimentSpec, PathConfig
from .timestamp_parser import is_valid_ims_filename, parse_ims_timestamp


@dataclass(frozen=True)
class SnapshotRecord:
    """Metadata for a single vibration snapshot file."""

    experiment: str
    filepath: Path
    filename: str
    timestamp: datetime
    index: int


def list_snapshot_records(
    experiment_name: str,
    raw_dir: Path | None = None,
) -> tuple[list[SnapshotRecord], list[Path]]:
    """Return chronologically sorted snapshot records and any non-snapshot files found."""
    if experiment_name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment {experiment_name!r}. Valid: {list(EXPERIMENTS)}")

    spec: ExperimentSpec = EXPERIMENTS[experiment_name]
    base_raw = raw_dir if raw_dir is not None else PathConfig().raw_dir
    exp_dir = base_raw / spec.raw_subdir
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment raw directory not found: {exp_dir}")

    valid_pairs: list[tuple[datetime, Path]] = []
    ignored_files: list[Path] = []

    for entry in sorted(exp_dir.iterdir()):
        if not entry.is_file():
            continue
        if is_valid_ims_filename(entry.name):
            valid_pairs.append((parse_ims_timestamp(entry.name), entry))
        else:
            ignored_files.append(entry)

    valid_pairs.sort(key=lambda pair: pair[0])
    records = [
        SnapshotRecord(
            experiment=experiment_name,
            filepath=path,
            filename=path.name,
            timestamp=ts,
            index=idx,
        )
        for idx, (ts, path) in enumerate(valid_pairs)
    ]
    return records, ignored_files


def load_snapshot_matrix(
    filepath: Path,
    expected_channels: int | None = None,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Load a single ASCII vibration snapshot file as a 2D array (samples, channels)."""
    data = np.loadtxt(filepath, dtype=dtype)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    if expected_channels is not None and data.shape[1] != expected_channels:
        raise ValueError(
            f"Channel mismatch in {filepath}: expected {expected_channels}, got {data.shape[1]}"
        )
    return data


def extract_bearing_channels(
    matrix: np.ndarray,
    channel_indices: Sequence[int],
) -> np.ndarray:
    """Extract the 1 or 2 column signals belonging to a physical bearing."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix (samples, channels), got shape {matrix.shape}")
    if not channel_indices:
        raise ValueError("channel_indices must not be empty")
    max_idx = max(channel_indices)
    if min(channel_indices) < 0 or max_idx >= matrix.shape[1]:
        raise IndexError(
            f"Requested channel indices {list(channel_indices)} out of bounds for {matrix.shape[1]} channels"
        )
    return matrix[:, list(channel_indices)].copy()


def load_experiment_bearing_snapshots(
    experiment_name: str,
    bearing_name: str,
    raw_dir: Path | None = None,
    limit: int | None = None,
) -> tuple[list[SnapshotRecord], list[np.ndarray]]:
    """Load chronological snapshots for a single bearing without concatenating across timestamps."""
    spec = EXPERIMENTS[experiment_name]
    if bearing_name not in spec.bearing_channels:
        raise KeyError(
            f"Bearing {bearing_name!r} not in {experiment_name}; available: {list(spec.bearing_channels)}"
        )
    ch_indices = spec.bearing_channels[bearing_name]
    records, _ = list_snapshot_records(experiment_name, raw_dir=raw_dir)
    if limit is not None:
        records = records[:limit]

    signals: list[np.ndarray] = []
    for rec in records:
        mat = load_snapshot_matrix(rec.filepath, expected_channels=spec.expected_channels)
        signals.append(extract_bearing_channels(mat, ch_indices))
    return records, signals


def verify_required_dataset(raw_dir: Path | None = None) -> dict[str, object]:
    """Validate that required Set 2 (training) and Set 1 (evaluation) directories and files exist."""
    base_raw = raw_dir if raw_dir is not None else PathConfig().raw_dir
    status: dict[str, object] = {"raw_dir": str(base_raw), "ok": True, "experiments": {}}
    for exp_name in ("2nd_test", "1st_test", "4th_test"):
        spec = EXPERIMENTS[exp_name]
        exp_path = base_raw / spec.raw_subdir
        if not exp_path.exists():
            status["experiments"][exp_name] = {"exists": False, "path": str(exp_path)}
            if exp_name in ("2nd_test", "1st_test"):
                status["ok"] = False
            continue
        records, ignored = list_snapshot_records(exp_name, raw_dir=base_raw)
        ok_count = len(records) > 0
        if exp_name in ("2nd_test", "1st_test") and not ok_count:
            status["ok"] = False
        status["experiments"][exp_name] = {
            "exists": True,
            "path": str(exp_path),
            "valid_snapshots": len(records),
            "ignored_non_snapshot_files": [p.name for p in ignored],
            "documented_file_count": spec.documented_file_count,
            "readme_set_id": spec.readme_set_id,
        }
    return status
