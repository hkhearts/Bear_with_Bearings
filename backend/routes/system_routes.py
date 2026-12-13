"""System status, diagnostics, and dataset inventory routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from Training.config import EXPERIMENTS
from backend.services.lab_service import LAB_SERVICE


router = APIRouter(prefix="/api", tags=["system"])


@router.get("/status")
async def get_status() -> dict[str, Any]:
    return LAB_SERVICE.get_system_status()


@router.get("/diagnostics")
async def get_diagnostics() -> dict[str, Any]:
    return LAB_SERVICE.get_full_diagnostics()


@router.get("/datasets")
async def get_datasets() -> dict[str, Any]:
    return LAB_SERVICE.get_dataset_inventory()


@router.get("/datasets/{experiment_name}/preview")
async def get_dataset_preview(experiment_name: str) -> dict[str, Any]:
    if experiment_name not in ("2nd_test", "1st_test"):
        raise HTTPException(
            status_code=404,
            detail=f"Experiment {experiment_name!r} is not available for simulator replay.",
        )
    spec = EXPERIMENTS[experiment_name]
    default_bearing = "Bearing_1" if experiment_name == "2nd_test" else "Bearing_3"
    records, data_source_mode = LAB_SERVICE.get_records_for_bearing(experiment_name, default_bearing)
    return {
        "experiment_name": experiment_name,
        "readme_set_id": spec.readme_set_id,
        "data_source_mode": data_source_mode,
        "snapshot_count": len(records),
        "samples_per_snapshot": spec.expected_samples,
        "sampling_rate_hz": spec.sampling_rate_hz,
        "start_timestamp": records[0].timestamp.isoformat() if records else None,
        "end_timestamp": records[-1].timestamp.isoformat() if records else None,
        "first_5_timestamps": [r.timestamp.isoformat() for r in records[:5]],
        "last_5_timestamps": [r.timestamp.isoformat() for r in records[-5:]],
        "bearing_channels_1based": {
            b: [c + 1 for c in chs] for b, chs in spec.bearing_channels.items()
        },
        "documented_failures": spec.documented_failures,
    }
