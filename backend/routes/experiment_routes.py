"""Experiment initialization, deterministic replay control, snapshot retrieval, and alerts."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException

from Training.data_loader import extract_bearing_channels, load_snapshot_matrix
from backend.schemas.lab_schemas import ExperimentInitRequest, ReplayControlRequest
from backend.services.lab_service import LAB_SERVICE
from backend.services.signal_service import compute_snapshot_visual_signals
from backend.simulator.replay_engine import ReplayManager


router = APIRouter(prefix="/api/experiments", tags=["experiments"])

# Singleton replay manager initialized with LAB_SERVICE
REPLAY_MANAGER = ReplayManager(LAB_SERVICE)


@router.post("/init")
async def init_experiment(req: ExperimentInitRequest) -> dict[str, Any]:
    try:
        session = await REPLAY_MANAGER.create_session(req)
        return session.get_state_summary()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Initialization failed: {exc}") from exc


@router.get("/active")
async def get_active_experiment() -> dict[str, Any]:
    if not REPLAY_MANAGER.active_session_id:
        return {"active": False, "session": None}
    try:
        session = REPLAY_MANAGER.get_session(REPLAY_MANAGER.active_session_id)
        return {"active": True, "session": session.get_state_summary()}
    except KeyError:
        return {"active": False, "session": None}


@router.get("/{session_id}/state")
async def get_experiment_state(session_id: str) -> dict[str, Any]:
    try:
        return REPLAY_MANAGER.get_session(session_id).get_state_summary()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{session_id}/control")
async def control_experiment(session_id: str, req: ReplayControlRequest) -> dict[str, Any]:
    try:
        session = REPLAY_MANAGER.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        if req.action in ("start", "resume"):
            return await session.start_or_resume()
        if req.action == "pause":
            return await session.pause()
        if req.action == "stop":
            return await session.stop(emergency=False)
        if req.action == "emergency_stop":
            return await session.stop(emergency=True)
        if req.action == "reset":
            return await session.reset()
        if req.action == "next":
            return await session.step_next()
        if req.action == "prev":
            return await session.step_prev()
        if req.action == "seek":
            if req.seek_index is None:
                raise HTTPException(status_code=400, detail="seek_index is required for action='seek'.")
            return await session.seek(req.seek_index)
        if req.action == "set_speed":
            if req.playback_speed is None:
                raise HTTPException(status_code=400, detail="playback_speed is required for action='set_speed'.")
            return await session.update_params(playback_speed=req.playback_speed)
        if req.action == "set_params":
            return await session.update_params(
                playback_speed=req.playback_speed,
                nominal_rpm=req.nominal_rpm,
                threshold_mode=req.threshold_mode,
                manual_thresholds=req.manual_thresholds,
                auto_replay=req.auto_replay,
            )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raise HTTPException(status_code=400, detail=f"Unknown action: {req.action}")


@router.get("/{session_id}/snapshot/{snapshot_index}")
async def inspect_snapshot_detail(session_id: str, snapshot_index: int) -> dict[str, Any]:
    """Read-only inspection of any single snapshot's raw waveform & spectra without altering replay state."""
    try:
        session = REPLAY_MANAGER.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if snapshot_index < 0 or snapshot_index >= len(session.records):
        raise HTTPException(status_code=400, detail=f"snapshot_index {snapshot_index} out of range.")

    rec = session.records[snapshot_index]

    def _load_and_analyze() -> dict[str, Any]:
        mat = load_snapshot_matrix(rec.filepath, expected_channels=session.spec.expected_channels)
        bearing_sig = extract_bearing_channels(mat, session.channel_indices)
        visuals = compute_snapshot_visual_signals(
            bearing_sig[:, 0], sampling_rate=session.spec.sampling_rate_hz, max_waveform_points=2048
        )
        return {
            "snapshot_index": snapshot_index,
            "timestamp": rec.timestamp.isoformat(),
            "filename": rec.filename,
            "channels_1based": [c + 1 for c in session.channel_indices],
            "signals": visuals,
        }

    return await asyncio.to_thread(_load_and_analyze)


@router.get("/{session_id}/alerts")
async def get_experiment_alerts(session_id: str) -> dict[str, Any]:
    try:
        session = REPLAY_MANAGER.get_session(session_id)
        return {"session_id": session_id, "alerts": session.alerts[::-1]}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/{session_id}")
async def terminate_experiment(session_id: str) -> dict[str, Any]:
    try:
        session = REPLAY_MANAGER.get_session(session_id)
        await session.stop(emergency=False)
        REPLAY_MANAGER.sessions.pop(session_id, None)
        if REPLAY_MANAGER.active_session_id == session_id:
            REPLAY_MANAGER.active_session_id = None
        return {"terminated": True, "session_id": session_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
