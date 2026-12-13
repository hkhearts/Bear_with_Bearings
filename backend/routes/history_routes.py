"""Experiment history persistence and export routes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from backend.repositories.experiment_repo import ExperimentRepository
from backend.routes.experiment_routes import REPLAY_MANAGER
from backend.schemas.lab_schemas import SaveExperimentRequest
from backend.services.lab_service import LAB_SERVICE


router = APIRouter(prefix="/api/history", tags=["history"])

EXPERIMENT_REPO = ExperimentRepository(LAB_SERVICE.paths.results_dir / "experiments")


@router.get("")
async def list_saved_experiments() -> dict[str, Any]:
    return {"experiments": EXPERIMENT_REPO.list_experiments()}


@router.post("/save")
async def save_experiment(req: SaveExperimentRequest) -> dict[str, Any]:
    try:
        session = REPLAY_MANAGER.get_session(req.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not session.history:
        raise HTTPException(status_code=400, detail="No processed snapshots in session to save.")

    latest = session.history[-1]
    record = {
        "experiment_id": session.experiment_id,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": session.req.experiment_name,
        "readme_set_id": session.spec.readme_set_id,
        "bearing_identifier": session.req.bearing_name,
        "channels_1based": [c + 1 for c in session.channel_indices],
        "start_timestamp": session.history[0]["timestamp"],
        "end_timestamp": latest["timestamp"],
        "initial_snapshot": session.history[0]["snapshot_index"],
        "final_snapshot": latest["snapshot_index"],
        "processed_snapshots": len(session.history),
        "latest_health_index": latest["health_index"],
        "latest_rms": latest["rms"],
        "latest_kurtosis": latest["kurtosis"],
        "latest_valid_rul_hours": session.last_valid_rul_hours,
        "latest_status": latest["status"],
        "warning_count": sum(1 for a in session.alerts if a["classification"] == "WARNING"),
        "critical_count": sum(1 for a in session.alerts if a["classification"] == "CRITICAL"),
        "backend_device": str(LAB_SERVICE.bundle.device) if LAB_SERVICE.bundle else "unknown",
        "model_version": (
            LAB_SERVICE.bundle.model_config.get("model_version", "1.0.0")
            if LAB_SERVICE.bundle
            else "unknown"
        ),
        "notes": req.notes,
        "history": session.history,
        "alerts": session.alerts,
    }
    return EXPERIMENT_REPO.save_experiment(record)


@router.get("/{experiment_id}")
async def get_saved_experiment(experiment_id: str) -> dict[str, Any]:
    try:
        return EXPERIMENT_REPO.get_experiment(experiment_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{experiment_id}/export/csv", response_class=PlainTextResponse)
async def export_saved_experiment_csv(experiment_id: str) -> PlainTextResponse:
    try:
        csv_text = EXPERIMENT_REPO.export_csv(experiment_id)
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{experiment_id}.csv"'},
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
