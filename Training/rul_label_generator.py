"""Timestamp-aware Remaining Useful Life (RUL) label construction and operating-cycle conversion."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

import numpy as np


def generate_rul_labels(
    timestamps: Sequence[datetime],
    failure_timestamp: datetime | None = None,
    cap_hours: float | None = None,
    nominal_rpm: float = 2000.0,
    gap_threshold_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Construct RUL targets in hours, minutes, and assumed shaft revolutions from timestamps.

    Preserves actual acquisition timestamp gaps rather than assuming uniform 10-minute spacing.
    Distinguishes wall-clock acquisition span from active acquisition intervals by flagging
    gaps larger than `gap_threshold_seconds` (unknown machine downtime vs DAQ stoppage).
    """
    if not timestamps:
        raise ValueError("timestamps must not be empty")

    ts_list = list(timestamps)
    end_ts = failure_timestamp if failure_timestamp is not None else ts_list[-1]

    raw_seconds = np.array([(end_ts - ts).total_seconds() for ts in ts_list], dtype=np.float64)
    raw_seconds = np.maximum(raw_seconds, 0.0)
    raw_minutes = raw_seconds / 60.0
    raw_hours = raw_seconds / 3600.0

    if cap_hours is not None:
        eff_hours = np.minimum(raw_hours, float(cap_hours))
        eff_minutes = eff_hours * 60.0
    else:
        eff_hours = raw_hours.copy()
        eff_minutes = raw_minutes.copy()

    # Track large acquisition gaps so downstream reports explicitly document downtime ambiguity
    gaps_gt_threshold = []
    total_gap_seconds = 0.0
    for i in range(len(ts_list) - 1):
        delta = (ts_list[i + 1] - ts_list[i]).total_seconds()
        if delta > gap_threshold_seconds:
            total_gap_seconds += delta
            gaps_gt_threshold.append(
                {
                    "from": ts_list[i].isoformat(),
                    "to": ts_list[i + 1].isoformat(),
                    "gap_hours": round(delta / 3600.0, 4),
                }
            )

    estimated_cycles = minutes_to_estimated_cycles(eff_minutes, nominal_rpm=nominal_rpm)
    return {
        "rul_hours": eff_hours,
        "rul_minutes": eff_minutes,
        "uncapped_rul_hours": raw_hours,
        "uncapped_rul_minutes": raw_minutes,
        "estimated_cycles_assumed_rpm": estimated_cycles,
        "nominal_rpm_assumption": float(nominal_rpm),
        "cap_hours": cap_hours,
        "start_timestamp": ts_list[0].isoformat(),
        "end_timestamp": end_ts.isoformat(),
        "total_wall_clock_hours": float((end_ts - ts_list[0]).total_seconds() / 3600.0),
        "large_gap_count": len(gaps_gt_threshold),
        "large_gap_total_hours": round(total_gap_seconds / 3600.0, 4),
        "large_gaps": gaps_gt_threshold,
    }


def minutes_to_estimated_cycles(
    rul_minutes: np.ndarray | float,
    nominal_rpm: float = 2000.0,
) -> np.ndarray | float:
    """Convert remaining minutes to estimated shaft revolutions under nominal RPM assumption."""
    if np.ndim(rul_minutes) == 0:
        return float(max(0.0, float(rul_minutes)) * nominal_rpm)
    arr = np.maximum(np.asarray(rul_minutes, dtype=np.float64), 0.0)
    return arr * float(nominal_rpm)
