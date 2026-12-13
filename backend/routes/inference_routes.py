"""Direct bearing inference, CSV upload validation/inference, and synthetic stress-test routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
import numpy as np

from Training.config import EXPERIMENTS
from Training.data_loader import extract_bearing_channels, load_snapshot_matrix
from Training.inference_engine import predict_bearing_rul
from backend.schemas.lab_schemas import DirectInferenceRequest, SyntheticStressRequest
from backend.services.csv_service import parse_and_validate_vibration_csv, run_csv_inference
from backend.services.lab_service import FeatureSnapshotRecord, LAB_SERVICE
from backend.services.signal_service import compute_snapshot_visual_signals


router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.post("/predict")
async def predict_direct(req: DirectInferenceRequest) -> dict[str, Any]:
    """Direct RAW / FEATURE / HYBRID inference endpoint matching predict_bearing_rul."""
    if LAB_SERVICE.bundle is None:
        raise HTTPException(status_code=503, detail="Trained model bundle is not loaded.")
    if req.raw_signal is None and req.extracted_features is None:
        raise HTTPException(status_code=400, detail="Provide raw_signal, extracted_features, or both.")

    try:
        result = await asyncio.to_thread(
            predict_bearing_rul,
            raw_signal=req.raw_signal,
            extracted_features=req.extracted_features,
            sampling_rate=req.sampling_rate,
            bearing_metadata=req.bearing_metadata,
            threshold_mode=req.threshold_mode,
            manual_thresholds=req.manual_thresholds,
            bundle=LAB_SERVICE.bundle,
        )
        return result
    except (ValueError, KeyError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@router.post("/csv/preview")
async def preview_csv(
    file: UploadFile = File(...),
    sampling_rate: int = Form(20000),
    channel_index: int | None = Form(None),
) -> dict[str, Any]:
    """Validate uploaded CSV vibration file and return structure + preview before inference."""
    try:
        raw_bytes = await file.read()
        parsed = await asyncio.to_thread(
            parse_and_validate_vibration_csv,
            raw_bytes,
            file.filename or "upload.csv",
            LAB_SERVICE.pipeline_cfg.expected_snapshot_length,
            channel_index,
            sampling_rate,
        )
        return {k: v for k, v in parsed.items() if k != "snapshots_array"}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CSV validation failed: {exc}") from exc


@router.post("/csv/run")
async def infer_csv(
    file: UploadFile = File(...),
    sampling_rate: int = Form(20000),
    channel_index: int | None = Form(None),
    bearing_id: str = Form("CSV_Uploaded_Bearing"),
    nominal_rpm: float = Form(2000.0),
    threshold_mode: str = Form("automatic"),
) -> dict[str, Any]:
    """Validate uploaded CSV vibration measurements and execute predict_bearing_rul."""
    if LAB_SERVICE.bundle is None:
        raise HTTPException(status_code=503, detail="Trained model bundle is not loaded.")
    if nominal_rpm <= 0:
        raise HTTPException(status_code=422, detail="nominal_rpm must be positive.")

    try:
        raw_bytes = await file.read()

        def _process() -> dict[str, Any]:
            parsed = parse_and_validate_vibration_csv(
                raw_bytes,
                file.filename or "upload.csv",
                expected_snapshot_length=LAB_SERVICE.pipeline_cfg.expected_snapshot_length,
                channel_index=channel_index,
                sampling_rate=sampling_rate,
            )
            out = run_csv_inference(
                parsed,
                bundle=LAB_SERVICE.bundle,
                bearing_id=bearing_id,
                nominal_rpm=nominal_rpm,
                threshold_mode=threshold_mode,
            )
            last_snap = parsed["snapshots_array"][-1]
            out["signals"] = compute_snapshot_visual_signals(last_snap, sampling_rate=sampling_rate)
            return out

        return await asyncio.to_thread(_process)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CSV inference failed: {exc}") from exc


@router.post("/whatif/synthetic-stress")
async def run_synthetic_stress_test(req: SyntheticStressRequest) -> dict[str, Any]:
    """Explicitly labeled synthetic perturbation stress test (never mixed with NASA replay data)."""
    if LAB_SERVICE.bundle is None:
        raise HTTPException(status_code=503, detail="Trained model bundle is not loaded.")

    spec = EXPERIMENTS[req.experiment_name]
    records, data_source_mode = LAB_SERVICE.get_records_for_bearing(req.experiment_name, req.bearing_name)
    if not records or req.snapshot_index >= len(records):
        raise HTTPException(status_code=400, detail="snapshot_index out of range.")
    if req.bearing_name not in spec.bearing_channels:
        raise HTTPException(status_code=400, detail="Invalid bearing_name.")

    def _run() -> dict[str, Any]:
        rec = records[req.snapshot_index]
        chs = spec.bearing_channels[req.bearing_name]
        if isinstance(rec, FeatureSnapshotRecord):
            t = np.arange(spec.expected_samples, dtype=np.float64) / float(spec.sampling_rate_hz)
            rms_ref = float(rec.features.get("rms", 0.08))
            base_sig = np.column_stack([
                rms_ref * np.sqrt(2.0) * np.sin(2.0 * np.pi * 180.0 * t) for _ in chs
            ])
        else:
            mat = load_snapshot_matrix(rec.filepath, expected_channels=spec.expected_channels)
            base_sig = extract_bearing_channels(mat, chs)

        # Apply user-requested synthetic perturbation on an in-memory copy ONLY
        rng = np.random.default_rng(42)
        perturbed = base_sig.copy() * float(req.amplitude_multiplier)
        if req.noise_std > 0.0:
            perturbed = perturbed + rng.normal(0.0, float(req.noise_std), size=perturbed.shape)
        if req.impulse_amplitude > 0.0:
            # Deterministic periodic impulse train spaced ~40 ms apart
            step = max(1, int(0.04 * spec.sampling_rate_hz))
            for pos in range(200, perturbed.shape[0], step):
                perturbed[pos : min(pos + 6, perturbed.shape[0]), :] += float(req.impulse_amplitude)

        res = predict_bearing_rul(
            raw_signal=perturbed,
            sampling_rate=spec.sampling_rate_hz,
            bearing_metadata={
                "bearing_id": req.bearing_name,
                "nominal_rpm": req.nominal_rpm,
                "is_synthetic": True,
            },
            threshold_mode=req.threshold_mode,
            manual_thresholds=req.manual_thresholds,
            bundle=LAB_SERVICE.bundle,
        )
        visuals = compute_snapshot_visual_signals(perturbed[:, 0], sampling_rate=spec.sampling_rate_hz)
        return {
            "is_synthetic": True,
            "warning_banner": "SYNTHETIC STRESS TEST — ARTIFICIALLY PERTURBED SIGNAL (NOT NASA EXPERIMENTAL DATA)",
            "base_experiment": req.experiment_name,
            "base_bearing": req.bearing_name,
            "base_snapshot_index": req.snapshot_index,
            "base_timestamp": rec.timestamp.isoformat(),
            "perturbation": {
                "amplitude_multiplier": req.amplitude_multiplier,
                "impulse_amplitude": req.impulse_amplitude,
                "noise_std": req.noise_std,
            },
            "inference": res,
            "signals": visuals,
        }

    return await asyncio.to_thread(_run)
