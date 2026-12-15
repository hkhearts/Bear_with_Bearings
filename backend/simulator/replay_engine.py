"""Authoritative deterministic NASA IMS chronological replay engine and state machine."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time
import uuid
from typing import Any, Callable, Coroutine

import numpy as np

from Training.config import EXPERIMENTS
from Training.data_loader import extract_bearing_channels, load_snapshot_matrix
from Training.feature_extraction import extract_bearing_snapshot_features
from Training.inference_engine import predict_bearing_rul
from Training.threshold_engine import STATUS_CRITICAL, STATUS_HEALTHY, STATUS_WARNING, resolve_effective_thresholds
from backend.schemas.lab_schemas import ExperimentInitRequest, SimulationState
from backend.services.lab_service import FeatureSnapshotRecord, LabService
from backend.services.signal_service import compute_snapshot_visual_signals


def _derive_machine_condition(threshold_status: str, health_index: float, rul_hours: float | None) -> str:
    """Derive laboratory condition label from threshold status and calibrated Health Index / RUL."""
    if health_index <= 5.0 or (rul_hours is not None and rul_hours <= 0.5 and threshold_status == STATUS_CRITICAL):
        return "END OF LIFE"
    if threshold_status == STATUS_CRITICAL:
        return "CRITICAL"
    if threshold_status == STATUS_WARNING:
        return "WARNING"
    return "HEALTHY"


class SimulationSession:
    """Single deterministic replay session with chronological buffering and locking."""

    def __init__(self, session_id: str, req: ExperimentInitRequest, lab: LabService) -> None:
        self.session_id = session_id
        self.lab = lab
        self.req = req
        self.experiment_id = f"EXP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{session_id[:6].upper()}"

        if lab.bundle is None:
            raise RuntimeError("Trained model bundle is not loaded.")
        if req.experiment_name not in EXPERIMENTS:
            raise KeyError(f"Unsupported experiment: {req.experiment_name}")

        self.spec = EXPERIMENTS[req.experiment_name]
        if req.bearing_name not in self.spec.bearing_channels:
            raise KeyError(
                f"Bearing {req.bearing_name!r} not in {req.experiment_name}; valid: {list(self.spec.bearing_channels)}"
            )

        self.records, self.data_source_mode = lab.get_records_for_bearing(req.experiment_name, req.bearing_name)
        if not self.records:
            raise RuntimeError(f"No snapshots found for {req.experiment_name} {req.bearing_name}")

        bearing_chs = self.spec.bearing_channels[req.bearing_name]
        if req.channel_selection == "ch0":
            self.channel_indices = [bearing_chs[0]]
        elif req.channel_selection == "ch1":
            if len(bearing_chs) < 2:
                raise ValueError(f"{req.experiment_name} {req.bearing_name} has only 1 channel.")
            self.channel_indices = [bearing_chs[1]]
        else:
            self.channel_indices = list(bearing_chs)

        total_n = len(self.records)
        self.start_index = min(req.start_index, total_n - 1)
        self.end_index = (
            min(req.end_index, total_n - 1) if req.end_index is not None else total_n - 1
        )
        if self.end_index < self.start_index:
            raise ValueError(f"end_index ({self.end_index}) must be >= start_index ({self.start_index})")

        self.seq_len = int(lab.bundle.model_config.get("sequence_length", 32))
        self.playback_speed = float(req.playback_speed)
        self.nominal_rpm = float(req.nominal_rpm)
        self.threshold_mode = req.threshold_mode
        self.manual_thresholds = req.manual_thresholds
        self.auto_replay = req.auto_replay

        self.state: SimulationState = SimulationState.IDLE
        self.current_index: int = self.start_index
        self.has_processed_any: bool = False
        self.simulation_elapsed_seconds: float = 0.0
        self._last_tick_wall_ts: float | None = None

        self.chronological_features: list[dict[str, float]] = []
        self.history: list[dict[str, Any]] = []
        self.alerts: list[dict[str, Any]] = []
        self.previous_status: str = STATUS_HEALTHY
        self.latest_snapshot_payload: dict[str, Any] | None = None
        self.last_rul_prediction_time: str | None = None
        self.last_valid_rul_hours: float | None = None
        self.previous_valid_rul_hours: float | None = None
        self.error_message: str | None = None

        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._subscribers: set[Callable[[dict[str, Any]], Coroutine[Any, Any, None]]] = set()
        self._state_token: int = 0

    def subscribe(self, callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._subscribers.add(callback)

    def unsubscribe(self, callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._subscribers.discard(callback)

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[Any] = []
        for cb in list(self._subscribers):
            try:
                await cb(payload)
            except Exception:
                dead.append(cb)
        for cb in dead:
            self._subscribers.discard(cb)

    def _compute_snapshot(self, idx: int, include_visuals: bool = True) -> dict[str, Any]:
        """Load chronological snapshot `idx`, run predict_bearing_rul, and compute visual signals."""
        assert self.lab.bundle is not None
        rec = self.records[idx]

        # Pass prior chronological feature vectors via bearing_metadata['historical_features']
        # so predict_bearing_rul executes cleanly without re-extracting past snapshots.
        history_slice = self.chronological_features[-(self.seq_len + 64) :] if self.chronological_features else None
        meta: dict[str, Any] = {
            "experiment": self.req.experiment_name,
            "bearing_id": self.req.bearing_name,
            "channels_1based": [c + 1 for c in self.channel_indices],
            "nominal_rpm": self.nominal_rpm,
            "snapshot_index": idx,
            "dataset_timestamp": rec.timestamp.isoformat(),
            "data_source_mode": self.data_source_mode,
        }
        if history_slice:
            meta["historical_features"] = history_slice

        if isinstance(rec, FeatureSnapshotRecord):
            cur_feats = dict(rec.features)
            pred = predict_bearing_rul(
                extracted_features=cur_feats,
                sampling_rate=self.spec.sampling_rate_hz,
                bearing_metadata=meta,
                threshold_mode=self.threshold_mode,
                manual_thresholds=self.manual_thresholds,
                bundle=self.lab.bundle,
            )
            samples_per_snap = self.spec.expected_samples
            if include_visuals:
                visuals = self.lab.get_cloud_visual_signals(
                    self.req.experiment_name, self.req.bearing_name, idx, cur_feats
                )
                if visuals is None:
                    visuals = {
                        "waveform": {"time_ms": [], "amplitude": [], "original_samples": samples_per_snap, "displayed_points": 0},
                        "fft_spectrum": {"freqs_hz": [], "magnitudes": [], "backend": "python_numpy_rfft"},
                        "envelope_spectrum": {"freqs_hz": [], "magnitudes": [], "bandpass_hz": [0.0, 0.0], "backend": "python_scipy_hilbert"},
                        "spectral_kurtosis": {
                            "freqs_hz": [],
                            "sk_values": [],
                            "peak_freq_hz": float(cur_feats.get("sk_peak_freq_hz", 0.0)),
                            "peak_sk": float(cur_feats.get("sk_max", 0.0)),
                            "optimal_band_hz": [float(cur_feats.get("sk_band_low_hz", 0.0)), float(cur_feats.get("sk_band_high_hz", 0.0))],
                            "backend": "python_scipy_stft_sk",
                        },
                        "mojo_time_stats": {"values": {}, "backend": "numpy_fallback"},
                        "signal_processing_ms": 0.0,
                    }
            else:
                visuals = None
        else:
            mat = load_snapshot_matrix(rec.filepath, expected_channels=self.spec.expected_channels)
            bearing_sig = extract_bearing_channels(mat, self.channel_indices)
            pred = predict_bearing_rul(
                raw_signal=bearing_sig,
                sampling_rate=self.spec.sampling_rate_hz,
                bearing_metadata=meta,
                threshold_mode=self.threshold_mode,
                manual_thresholds=self.manual_thresholds,
                bundle=self.lab.bundle,
            )
            cur_feats = extract_bearing_snapshot_features(bearing_sig, sampling_rate=self.spec.sampling_rate_hz)
            samples_per_snap = int(bearing_sig.shape[0])
            visuals = (
                compute_snapshot_visual_signals(bearing_sig[:, 0], sampling_rate=self.spec.sampling_rate_hz)
                if include_visuals
                else None
            )

        self.chronological_features.append(cur_feats)

        # Update prediction stability & RUL tracking
        rul_hours = pred["predicted_rul_hours"]
        rul_delta_hours: float | None = None
        if pred["rul_available"] and rul_hours is not None:
            if self.last_valid_rul_hours is not None:
                rul_delta_hours = round(float(rul_hours - self.last_valid_rul_hours), 4)
            self.previous_valid_rul_hours = self.last_valid_rul_hours
            self.last_valid_rul_hours = float(rul_hours)
            self.last_rul_prediction_time = datetime.now(timezone.utc).isoformat()

        # Check threshold alert transitions
        cur_status = str(pred["current_status"])
        eff_thresh = resolve_effective_thresholds(
            self.lab.bundle.threshold_config,
            threshold_mode=self.threshold_mode,
            manual_thresholds=self.manual_thresholds,
        )
        if cur_status != self.previous_status:
            if cur_status == STATUS_HEALTHY and self.previous_status in (STATUS_WARNING, STATUS_CRITICAL):
                classification = "RECOVERY"
            else:
                classification = cur_status
            triggers: list[str] = []
            if pred["rms"] >= eff_thresh["critical_rms"]:
                triggers.append(f"RMS {pred['rms']:.4f}g >= critical {eff_thresh['critical_rms']:.4f}g")
            elif pred["rms"] >= eff_thresh["warning_rms"]:
                triggers.append(f"RMS {pred['rms']:.4f}g >= warning {eff_thresh['warning_rms']:.4f}g")
            if pred["kurtosis"] >= eff_thresh["critical_kurtosis"]:
                triggers.append(f"Kurtosis {pred['kurtosis']:.3f} >= critical {eff_thresh['critical_kurtosis']:.3f}")
            elif pred["kurtosis"] >= eff_thresh["warning_kurtosis"]:
                triggers.append(f"Kurtosis {pred['kurtosis']:.3f} >= warning {eff_thresh['warning_kurtosis']:.3f}")
            if not triggers:
                triggers.append(f"Health Index = {pred['health_index']:.1f}")

            self.alerts.append(
                {
                    "event_timestamp": rec.timestamp.isoformat(),
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "snapshot_index": idx,
                    "rms": round(float(pred["rms"]), 6),
                    "kurtosis": round(float(pred["kurtosis"]), 4),
                    "health_index": round(float(pred["health_index"]), 2),
                    "applicable_thresholds": {
                        "warning_rms": eff_thresh["warning_rms"],
                        "critical_rms": eff_thresh["critical_rms"],
                        "warning_kurtosis": eff_thresh["warning_kurtosis"],
                        "critical_kurtosis": eff_thresh["critical_kurtosis"],
                    },
                    "classification": classification,
                    "trigger_reason": "; ".join(triggers),
                }
            )
            self.previous_status = cur_status

        machine_condition = _derive_machine_condition(cur_status, float(pred["health_index"]), rul_hours)

        # Dataset elapsed time from start_index
        dataset_elapsed_s = (rec.timestamp - self.records[self.start_index].timestamp).total_seconds()
        processed_count = len(self.chronological_features)
        warmup_remaining = max(0, self.seq_len - processed_count)

        history_point = {
            "snapshot_index": idx,
            "timestamp": rec.timestamp.isoformat(),
            "dataset_elapsed_hours": round(dataset_elapsed_s / 3600.0, 4),
            "rms": round(float(pred["rms"]), 6),
            "kurtosis": round(float(pred["kurtosis"]), 4),
            "abs_peak": round(float(cur_feats["abs_peak"]), 5),
            "crest_factor": round(float(cur_feats["crest_factor"]), 4),
            "ae_reconstruction_error": round(float(pred["ae_reconstruction_error"]), 5),
            "health_index": round(float(pred["health_index"]), 2),
            "predicted_rul_hours": None if rul_hours is None else round(float(rul_hours), 4),
            "predicted_rul_minutes": (
                None if pred["predicted_rul_minutes"] is None else round(float(pred["predicted_rul_minutes"]), 2)
            ),
            "predicted_rul_cycles": (
                None if pred["predicted_rul_cycles"] is None else round(float(pred["predicted_rul_cycles"]), 1)
            ),
            "uncertainty_std_hours": (
                None
                if pred["prediction_uncertainty"]["std_hours"] is None
                else round(float(pred["prediction_uncertainty"]["std_hours"]), 4)
            ),
            "rul_delta_hours": rul_delta_hours,
            "rul_available": bool(pred["rul_available"]),
            "status": cur_status,
            "machine_condition": machine_condition,
        }
        self.history.append(history_point)

        payload = {
            "type": "snapshot_update",
            "session_id": self.session_id,
            "experiment_id": self.experiment_id,
            "state": self.state.value,
            "experiment_name": self.req.experiment_name,
            "readme_set_id": self.spec.readme_set_id,
            "bearing_name": self.req.bearing_name,
            "channels_1based": [c + 1 for c in self.channel_indices],
            "start_index": self.start_index,
            "end_index": self.end_index,
            "current_index": idx,
            "total_available_snapshots": len(self.records),
            "processed_count": processed_count,
            "warmup_required": self.seq_len,
            "warmup_remaining": warmup_remaining,
            "dataset_timestamp": rec.timestamp.isoformat(),
            "dataset_elapsed_seconds": round(dataset_elapsed_s, 1),
            "simulation_elapsed_seconds": round(self.simulation_elapsed_seconds, 2),
            "playback_speed": self.playback_speed,
            "nominal_rpm": self.nominal_rpm,
            "sampling_rate_hz": self.spec.sampling_rate_hz,
            "samples_per_snapshot": samples_per_snap,
            "data_source_mode": self.data_source_mode,
            "machine_condition": machine_condition,
            "last_rul_prediction_time": self.last_rul_prediction_time,
            "rul_delta_hours": rul_delta_hours,
            "inference": pred,
            "extracted_features": cur_feats,
            "signals": visuals,
            "latest_point": history_point,
            "alerts_count": len(self.alerts),
            "recent_alerts": self.alerts[-15:][::-1],
        }
        self.latest_snapshot_payload = payload
        self.has_processed_any = True
        return payload

    def get_state_summary(self) -> dict[str, Any]:
        """Return compact authoritative session status + latest snapshot."""
        return {
            "session_id": self.session_id,
            "experiment_id": self.experiment_id,
            "state": self.state.value,
            "experiment_name": self.req.experiment_name,
            "bearing_name": self.req.bearing_name,
            "channels_1based": [c + 1 for c in self.channel_indices],
            "start_index": self.start_index,
            "end_index": self.end_index,
            "current_index": self.current_index,
            "total_available_snapshots": len(self.records),
            "playback_speed": self.playback_speed,
            "nominal_rpm": self.nominal_rpm,
            "threshold_mode": self.threshold_mode,
            "auto_replay": self.auto_replay,
            "simulation_elapsed_seconds": round(self.simulation_elapsed_seconds, 2),
            "processed_count": len(self.chronological_features),
            "warmup_required": self.seq_len,
            "warmup_remaining": max(0, self.seq_len - len(self.chronological_features)),
            "error_message": self.error_message,
            "latest_snapshot": self.latest_snapshot_payload,
            "history": self.history,
            "alerts": self.alerts[::-1],
        }

    def _cancel_loop(self) -> None:
        self._state_token += 1
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    async def initialize_first_snapshot(self) -> dict[str, Any]:
        """Compute snapshot at start_index cleanly on initialization without starting playback."""
        async with self._lock:
            self.state = SimulationState.INITIALIZING
            payload = await asyncio.to_thread(self._compute_snapshot, self.start_index, True)
            self.state = SimulationState.PAUSED if self.has_processed_any else SimulationState.IDLE
            # Immediately mark state IDLE before user presses START
            self.state = SimulationState.IDLE
            payload["state"] = self.state.value
            return payload

    async def start_or_resume(self) -> dict[str, Any]:
        async with self._lock:
            if self.state == SimulationState.EMERGENCY_STOP:
                raise RuntimeError("Emergency Stop active. Reset the simulator before restarting.")
            if self.state in (SimulationState.RUNNING, SimulationState.WARMING_UP):
                return self.get_state_summary()
            if self.state == SimulationState.COMPLETED:
                self._reset_unlocked()

            self._cancel_loop()
            self._last_tick_wall_ts = time.perf_counter()
            self.state = (
                SimulationState.WARMING_UP
                if len(self.chronological_features) < self.seq_len
                else SimulationState.RUNNING
            )
            token = self._state_token
            self._task = asyncio.create_task(self._playback_loop(token))
            if self.latest_snapshot_payload is not None:
                self.latest_snapshot_payload["state"] = self.state.value
                await self._broadcast(self.latest_snapshot_payload)
            return self.get_state_summary()

    async def pause(self) -> dict[str, Any]:
        async with self._lock:
            self._cancel_loop()
            if self.state in (SimulationState.RUNNING, SimulationState.WARMING_UP):
                self.state = SimulationState.PAUSED
                if self.latest_snapshot_payload is not None:
                    self.latest_snapshot_payload["state"] = self.state.value
                    await self._broadcast(self.latest_snapshot_payload)
            return self.get_state_summary()

    async def stop(self, emergency: bool = False) -> dict[str, Any]:
        async with self._lock:
            self._cancel_loop()
            self.state = SimulationState.EMERGENCY_STOP if emergency else SimulationState.STOPPED
            if self.latest_snapshot_payload is not None:
                self.latest_snapshot_payload["state"] = self.state.value
                await self._broadcast(self.latest_snapshot_payload)
            return self.get_state_summary()

    def _reset_unlocked(self) -> None:
        self._cancel_loop()
        self.current_index = self.start_index
        self.has_processed_any = False
        self.simulation_elapsed_seconds = 0.0
        self._last_tick_wall_ts = None
        self.chronological_features.clear()
        self.history.clear()
        self.alerts.clear()
        self.previous_status = STATUS_HEALTHY
        self.latest_snapshot_payload = None
        self.last_rul_prediction_time = None
        self.last_valid_rul_hours = None
        self.previous_valid_rul_hours = None
        self.error_message = None
        self.state = SimulationState.IDLE

    async def reset(self) -> dict[str, Any]:
        async with self._lock:
            self._reset_unlocked()
            payload = await asyncio.to_thread(self._compute_snapshot, self.start_index, True)
            self.state = SimulationState.IDLE
            payload["state"] = self.state.value
            await self._broadcast(payload)
            return self.get_state_summary()

    async def step_next(self) -> dict[str, Any]:
        async with self._lock:
            if self.state == SimulationState.EMERGENCY_STOP:
                raise RuntimeError("Emergency Stop active. Reset before stepping.")
            self._cancel_loop()
            if not self.has_processed_any:
                next_idx = self.start_index
            elif self.current_index >= self.end_index:
                self.state = SimulationState.COMPLETED
                return self.get_state_summary()
            else:
                next_idx = self.current_index + 1

            self.current_index = next_idx
            self.simulation_elapsed_seconds += 1.0 / max(self.playback_speed, 0.25)
            self.state = (
                SimulationState.WARMING_UP
                if (len(self.chronological_features) + 1) < self.seq_len
                else SimulationState.PAUSED
            )
            payload = await asyncio.to_thread(self._compute_snapshot, next_idx, True)
            if next_idx >= self.end_index:
                self.state = SimulationState.COMPLETED
                payload["state"] = self.state.value
            await self._broadcast(payload)
            return self.get_state_summary()

    async def step_prev(self) -> dict[str, Any]:
        target = max(self.start_index, self.current_index - 1)
        return await self.seek(target)

    async def seek(self, target_index: int) -> dict[str, Any]:
        """Seek deterministically to `target_index` and rebuild valid chronological GRU sequence."""
        async with self._lock:
            was_running = self.state in (SimulationState.RUNNING, SimulationState.WARMING_UP)
            self._cancel_loop()
            if self.state == SimulationState.EMERGENCY_STOP:
                raise RuntimeError("Emergency Stop active. Reset before seeking.")

            clamped = max(self.start_index, min(self.end_index, int(target_index)))

            # Rebuild chronological buffer from warm-up window ending at `clamped`
            warmup_start = max(self.start_index, clamped - (self.seq_len + 16))
            self.chronological_features.clear()
            self.history.clear()
            self.alerts.clear()
            self.previous_status = STATUS_HEALTHY
            self.last_valid_rul_hours = None
            self.previous_valid_rul_hours = None

            def _rebuild() -> dict[str, Any]:
                last_payload: dict[str, Any] | None = None
                for k in range(warmup_start, clamped + 1):
                    last_payload = self._compute_snapshot(k, include_visuals=(k == clamped))
                assert last_payload is not None
                return last_payload

            self.current_index = clamped
            self.state = (
                SimulationState.WARMING_UP
                if (clamped - self.start_index + 1) < self.seq_len
                else SimulationState.PAUSED
            )
            payload = await asyncio.to_thread(_rebuild)
            if clamped >= self.end_index:
                self.state = SimulationState.COMPLETED
            elif was_running:
                self.state = (
                    SimulationState.WARMING_UP
                    if len(self.chronological_features) < self.seq_len
                    else SimulationState.RUNNING
                )
                self._last_tick_wall_ts = time.perf_counter()
                token = self._state_token
                self._task = asyncio.create_task(self._playback_loop(token))

            payload["state"] = self.state.value
            await self._broadcast(payload)
            return self.get_state_summary()

    async def update_params(
        self,
        playback_speed: float | None = None,
        nominal_rpm: float | None = None,
        threshold_mode: str | None = None,
        manual_thresholds: dict[str, float] | None = None,
        auto_replay: bool | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            if playback_speed is not None:
                self.playback_speed = float(playback_speed)
            if nominal_rpm is not None:
                self.nominal_rpm = float(nominal_rpm)
            if threshold_mode is not None:
                self.threshold_mode = threshold_mode
            if manual_thresholds is not None:
                self.manual_thresholds = manual_thresholds
            if auto_replay is not None:
                self.auto_replay = auto_replay
            return self.get_state_summary()

    async def _playback_loop(self, token: int) -> None:
        try:
            while True:
                # 1x speed = 1.0s per snapshot; 60x = ~0.03s per snapshot
                interval_s = max(0.03, 1.0 / max(self.playback_speed, 0.25))
                await asyncio.sleep(interval_s)

                async with self._lock:
                    if token != self._state_token or self.state not in (
                        SimulationState.RUNNING,
                        SimulationState.WARMING_UP,
                    ):
                        return

                    now = time.perf_counter()
                    if self._last_tick_wall_ts is not None:
                        self.simulation_elapsed_seconds += now - self._last_tick_wall_ts
                    self._last_tick_wall_ts = now

                    if not self.has_processed_any:
                        next_idx = self.start_index
                    elif self.current_index >= self.end_index:
                        if self.auto_replay:
                            self._reset_unlocked()
                            self.state = SimulationState.WARMING_UP
                            next_idx = self.start_index
                        else:
                            self.state = SimulationState.COMPLETED
                            if self.latest_snapshot_payload is not None:
                                self.latest_snapshot_payload["state"] = self.state.value
                                await self._broadcast(self.latest_snapshot_payload)
                            return
                    else:
                        next_idx = self.current_index + 1

                    self.current_index = next_idx
                    self.state = (
                        SimulationState.WARMING_UP
                        if (len(self.chronological_features) + 1) < self.seq_len
                        else SimulationState.RUNNING
                    )
                    payload = await asyncio.to_thread(self._compute_snapshot, next_idx, True)
                    if next_idx >= self.end_index and not self.auto_replay:
                        self.state = SimulationState.COMPLETED
                        payload["state"] = self.state.value

                await self._broadcast(payload)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            async with self._lock:
                self.state = SimulationState.ERROR
                self.error_message = f"{type(exc).__name__}: {exc}"
            await self._broadcast(
                {
                    "type": "error",
                    "session_id": self.session_id,
                    "state": self.state.value,
                    "error": self.error_message,
                }
            )


class ReplayManager:
    """Manages active simulation sessions cleanly with single active loop per session."""

    def __init__(self, lab: LabService) -> None:
        self.lab = lab
        self.sessions: dict[str, SimulationSession] = {}
        self.active_session_id: str | None = None

    async def create_session(self, req: ExperimentInitRequest) -> SimulationSession:
        # Stop any existing active playback to prevent background timers accumulating
        if self.active_session_id and self.active_session_id in self.sessions:
            await self.sessions[self.active_session_id].stop(emergency=False)

        sid = uuid.uuid4().hex[:12]
        session = SimulationSession(sid, req, self.lab)
        await session.initialize_first_snapshot()
        self.sessions[sid] = session
        self.active_session_id = sid
        return session

    def get_session(self, session_id: str) -> SimulationSession:
        if session_id not in self.sessions:
            raise KeyError(f"Simulation session {session_id!r} not found.")
        return self.sessions[session_id]

    async def shutdown_all(self) -> None:
        for sess in list(self.sessions.values()):
            await sess.stop(emergency=False)
