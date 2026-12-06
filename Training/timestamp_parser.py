"""Filename timestamp parsing and chronological interval diagnostics."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Iterable


TIMESTAMP_PATTERN = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})\.(\d{2})\.(\d{2})\.(\d{2})$")


def parse_ims_timestamp(filename_or_path: str | Path) -> datetime:
    """Parse an IMS snapshot filename like '2004.02.12.10.32.39' into a datetime."""
    name = Path(filename_or_path).name
    match = TIMESTAMP_PATTERN.match(name)
    if not match:
        raise ValueError(f"Filename does not match IMS timestamp format YYYY.MM.DD.HH.MM.SS: {name!r}")
    year, month, day, hour, minute, second = (int(part) for part in match.groups())
    return datetime(year, month, day, hour, minute, second)


def is_valid_ims_filename(filename_or_path: str | Path) -> bool:
    """Return True if the basename matches the IMS timestamp pattern and parses cleanly."""
    try:
        parse_ims_timestamp(filename_or_path)
        return True
    except ValueError:
        return False


def compute_interval_statistics(timestamps: Iterable[datetime], nominal_seconds: float = 600.0) -> dict[str, object]:
    """Compute interval statistics and acquisition gaps between consecutive sorted timestamps."""
    ts_list = list(timestamps)
    if len(ts_list) < 2:
        return {
            "count": len(ts_list),
            "duration_seconds": 0.0,
            "duration_hours": 0.0,
            "min_delta_seconds": 0.0,
            "max_delta_seconds": 0.0,
            "median_delta_seconds": 0.0,
            "non_nominal_interval_count": 0,
            "large_gap_count_gt_1h": 0,
            "large_gaps_gt_1h": [],
        }

    deltas = [(ts_list[i + 1] - ts_list[i]).total_seconds() for i in range(len(ts_list) - 1)]
    sorted_deltas = sorted(deltas)
    mid = len(sorted_deltas) // 2
    median_delta = (
        sorted_deltas[mid]
        if len(sorted_deltas) % 2 == 1
        else 0.5 * (sorted_deltas[mid - 1] + sorted_deltas[mid])
    )
    non_nominal = [d for d in deltas if abs(d - nominal_seconds) > 5.0]
    large_gaps = [
        {
            "from": ts_list[i].isoformat(),
            "to": ts_list[i + 1].isoformat(),
            "delta_seconds": deltas[i],
            "delta_hours": round(deltas[i] / 3600.0, 4),
        }
        for i, d in enumerate(deltas)
        if d > 3600.0
    ]
    total_sec = (ts_list[-1] - ts_list[0]).total_seconds()
    return {
        "count": len(ts_list),
        "start_timestamp": ts_list[0].isoformat(),
        "end_timestamp": ts_list[-1].isoformat(),
        "duration_seconds": total_sec,
        "duration_hours": round(total_sec / 3600.0, 4),
        "min_delta_seconds": min(deltas),
        "max_delta_seconds": max(deltas),
        "median_delta_seconds": median_delta,
        "non_nominal_interval_count": len(non_nominal),
        "large_gap_count_gt_1h": len(large_gaps),
        "large_gaps_gt_1h": large_gaps,
    }
