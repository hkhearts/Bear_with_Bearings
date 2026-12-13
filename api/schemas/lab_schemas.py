"""API request and response schemas matching Training/inference_engine.py contracts."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SimulationState(str, Enum):
    IDLE = "IDLE"
    INITIALIZING = "INITIALIZING"
    WARMING_UP = "WARMING_UP"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class ExperimentInitRequest(BaseModel):
    experiment_name: Literal["2nd_test", "1st_test"] = "2nd_test"
    bearing_name: str = "Bearing_1"
    channel_selection: Literal["auto", "ch0", "ch1"] = "auto"
    start_index: int = Field(default=0, ge=0)
    end_index: int | None = Field(default=None, ge=0)
    playback_speed: float = Field(default=2.0, ge=0.25, le=60.0)
    nominal_rpm: float = Field(default=2000.0, gt=0.0, le=20000.0)
    threshold_mode: Literal["automatic", "manual", "hybrid"] = "automatic"
    manual_thresholds: dict[str, float] | None = None
    auto_replay: bool = False


class ReplayControlRequest(BaseModel):
    action: Literal[
        "start",
        "pause",
        "resume",
        "stop",
        "reset",
        "next",
        "prev",
        "seek",
        "set_speed",
        "set_params",
        "emergency_stop",
    ]
    seek_index: int | None = Field(default=None, ge=0)
    playback_speed: float | None = Field(default=None, ge=0.25, le=60.0)
    nominal_rpm: float | None = Field(default=None, gt=0.0, le=20000.0)
    threshold_mode: Literal["automatic", "manual", "hybrid"] | None = None
    manual_thresholds: dict[str, float] | None = None
    auto_replay: bool | None = None


class DirectInferenceRequest(BaseModel):
    raw_signal: list[float] | list[list[float]] | list[list[list[float]]] | None = None
    extracted_features: dict[str, float] | list[dict[str, float]] | list[float] | list[list[float]] | None = None
    sampling_rate: int = Field(default=20000, gt=0, le=500000)
    bearing_metadata: dict[str, Any] | None = None
    threshold_mode: Literal["automatic", "manual", "hybrid"] = "automatic"
    manual_thresholds: dict[str, float] | None = None

    @field_validator("raw_signal")
    @classmethod
    def check_raw_non_empty(cls, v: Any) -> Any:
        if v is not None and len(v) == 0:
            raise ValueError("raw_signal must not be empty")
        return v


class SyntheticStressRequest(BaseModel):
    experiment_name: Literal["2nd_test", "1st_test"] = "2nd_test"
    bearing_name: str = "Bearing_1"
    snapshot_index: int = Field(default=0, ge=0)
    amplitude_multiplier: float = Field(default=1.0, ge=0.1, le=20.0)
    impulse_amplitude: float = Field(default=0.0, ge=0.0, le=5.0)
    noise_std: float = Field(default=0.0, ge=0.0, le=2.0)
    nominal_rpm: float = Field(default=2000.0, gt=0.0, le=20000.0)
    threshold_mode: Literal["automatic", "manual", "hybrid"] = "automatic"
    manual_thresholds: dict[str, float] | None = None


class SaveExperimentRequest(BaseModel):
    session_id: str
    notes: str = ""
