# BEARING LAB — Phase 1 Technical Audit & Architecture Plan

## 1. Existing Repository Audit
- **Core ML & Inference Modules (Reused Read-Only / Unmodified)**:
  - `Training/model_loader.py`: `load_trained_bundle(models_dir, device)` restores `BearingAutoencoder`, `BearingRULGRU`, `ae_scaler` (`scaler.pkl`), `gru_scaler` (`gru_scaler.pkl`), `ThresholdConfig`, `HealthIndexCalibrator`, `feature_schema.json`, `model_config.json`, `metadata.json`.
  - `Training/inference_engine.py`: `predict_bearing_rul(raw_signal, extracted_features, sampling_rate, bearing_metadata, threshold_mode, manual_thresholds, bundle, device)` supports `RAW`, `FEATURE`, and `HYBRID` modes, enforces `sequence_length=32` warm-up before GRU RUL prediction, supports `historical_features` via `bearing_metadata` for efficient chronological streaming without redundant recomputation.
  - `Training/data_loader.py` & `Training/config.py`: Chronological snapshot enumeration and channel extraction (`2nd_test` Bearing 1 [Ch 1], `1st_test` Bearing 3 [Ch 5&6], `1st_test` Bearing 4 [Ch 7&8]).
  - `Training/frequency_analysis.py`, `Training/envelope_analysis.py`, `Training/spectral_kurtosis.py`, `Training/feature_extraction.py`: Signal-processing computations for FFT spectrum, Hilbert envelope spectrum, STFT spectral kurtosis, and all 37 standardized features (Fisher excess kurtosis).
  - `Mojo/python_bindings/mojo_ops.py` & `Models/mojo_artifacts/bearing_ops.mojoc`: Compiled Mojo `CustomOpLibrary` (`bearing_time_stats`, `bearing_window_rms`, `bearing_zscore_norm`) with CPU/CUDA dispatch and Python fallback.
  - `MAX/compatibility_checks/check_max_env.py` & `Models/max_artifacts/`: Runtime verification and compiled MAX `.mef` models (`26.7.0`).
- **Saved Model Artifacts (`Models/`, Never Modified or Retrained)**:
  - `autoencoder_best.pt`, `gru_rul_best.pt`, `model_bundle.pt`, `scaler.pkl`, `gru_scaler.pkl`, `threshold_config.json`, `health_index_config.json`, `feature_schema.json`, `model_config.json`, `metadata.json`.
- **Existing API / Frontend**: None present in repository. FastAPI `0.141.1`, Uvicorn `0.55.0`, Pydantic `2.14.4`, `websockets 17.4`, `python-multipart 0.0.34`, and Node `v22.14.0` + `npm 11.16.0` are installed and ready.

## 2. Integration Adapters Required (`api/`)
- `api/services/lab_service.py`: Singleton lifecycle manager holding loaded model bundle, CUDA/CPU/MAX/Mojo diagnostics, and dataset manifest metadata (read-only access to `dataset/raw/`).
- `api/simulator/replay_engine.py`: Deterministic chronological replay state machine (`IDLE`, `INITIALIZING`, `WARMING_UP`, `RUNNING`, `PAUSED`, `STOPPED`, `COMPLETED`, `ERROR`, `EMERGENCY_STOP`) with a single authoritative async playback loop, sequence buffer (`32`-snapshot GRU warm-up), timeline seeking (rebuilds chronological history buffer), and `predict_bearing_rul` invocation.
- `api/services/signal_service.py`: Computes display-ready downsampled waveform (preserving full 20,480 samples for inference while downsampling cleanly for browser canvas/chart rendering), FFT spectrum, Hilbert envelope spectrum, and STFT spectral kurtosis, plus optional synthetic stress-test signal perturbation clearly marked `is_synthetic=True` (strictly separated from NASA measurements).
- `api/services/csv_service.py`: Validates uploaded CSV files (single or multi-snapshot `20,480`-sample columns, numeric/NaN/Inf/empty checks, explicit sampling rate) and passes validated vibration arrays through the exact `predict_bearing_rul` interface.
- `api/repositories/experiment_repo.py`: Persists completed/saved experiment runs to `results/experiments/` (JSON) with CSV/printable report export.
- `api/routes/` & `api/websocket/`: REST endpoints (`/api/status`, `/api/datasets`, `/api/experiments/...`, `/api/inference/predict`, `/api/inference/csv`, `/api/diagnostics`, `/api/history`) and `/ws/simulation/{session_id}` WebSocket streaming.

## 3. Frontend Architecture (`frontend/`)
- React 19 + TypeScript + Vite + Tailwind CSS + Lucide icons + Apache ECharts (`echarts`) for high-density retro-industrial scientific waveform/spectrum/trend visualization + custom layered SVG/CSS 2.5D Bearing Test Rig apparatus + tactile physical control console (rotary dials, switches, sliders, push buttons, seven-segment RUL countdown, analog Health Index dial).
- Complete 8-section navigation + What-If Experimental Console + Keyboard shortcuts (`Space`, `ArrowRight`, `ArrowLeft`, `R`, `Escape`).
