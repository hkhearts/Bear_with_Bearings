# NASA IMS Bearing Remaining Useful Life (RUL) Prediction System

A modular, hardware-accelerated predictive maintenance pipeline combining **Python 3.12**, **PyTorch (CUDA 12.8)**, **Modular MAX (26.7.0)**, and **Mojo (1.2.0)** for bearing vibration feature extraction, Autoencoder-based Health Index calibration, RMS/kurtosis threshold alerting, and GRU sequential Remaining Useful Life (RUL) prediction.

---

## 1. Experimental Dataset Configuration (Strict Isolation)

All experiments use only the supplied NASA IMS Bearing Run-to-Failure dataset (`dataset/raw/` linked cleanly to `Dataset/raw/` without modifying original measurements):

- **Training Bearing (Sole Training & Calibration Source)**:
  - `2nd_test` (Set No. 2) — **Bearing 1 (Channel 1, outer-race failure)**
  - `984` valid snapshots (`20,480` samples × `4` channels @ `20 kHz`), `2004-02-12T10:32:39` to `2004-02-19T06:22:39` (`163.8333 h`, uniform `600 s` intervals, `0` malformed/NaN/Inf/zero snapshots).
  - Chronological split: `0..787` (`80%`) training, `787..984` (`20%`) unseen chronological validation segment (zero overlapping windows).
- **Independent Unseen Evaluation Bearings**:
  - `1st_test` (Set No. 1) — **Bearing 3 (Channels 5 & 6, inner-race defect)** and **Bearing 4 (Channels 7 & 8, roller-element defect)**.
  - `2,156` valid snapshots (`20,480` samples × `8` channels @ `20 kHz`), `2003-10-22T12:06:24` to `2003-11-25T23:39:56` (`827.5589 h` wall-clock span with `21` acquisition gaps `> 1 h` totaling `483.94 h`).
  - Never used for training, feature scaler fitting, threshold selection, checkpoint selection, or hyperparameter tuning.
- **Discovered & Inventoried (Excluded from Training & Evaluation)**:
  - `4th_test` (`dataset/raw/4th_test/txt`, documented as **Set No. 3** in the IMS Readme PDF, extracted from `3rd_test.rar`) — `6,324` valid snapshots (`2004-03-04T09:27:46` to `2004-04-18T02:42:55`, `1073.2525 h`; Readme states `4,448`).

---

## 2. Verified Hardware & Software Environment

- **OS / Platform**: Ubuntu 26.04.1 LTS on WSL2 (`Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.43`)
- **GPU**: NVIDIA GeForce RTX 3050 (`8,191.5 MB` VRAM, Compute Capability `8.6`), Driver `610.57.01`
- **CPU**: AMD Ryzen 5 5500 (`6` cores / `12` threads)
- **Python**: `3.12.16` (`.venv`)
- **PyTorch**: `2.11.0+cu128` (`cuDNN 91900`, CUDA `12.8`)
- **Modular Stack**: `modular==26.7.0`, `max==26.7.0`, `mojo==1.2.0` (`Mojo 1.2.0 (2016d0cd)`)

### Reproducible Setup

```bash
# 1. Create Python 3.12 virtual environment with uv
uv python install 3.12
uv venv --python 3.12 .venv

# 2. Install CUDA 12.8 PyTorch + scientific dependencies
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 scikit-learn==1.9.1 matplotlib==3.11.2 seaborn==0.13.2 pytest==9.2.0 joblib==1.6.0 pyyaml==6.0.4 onnx==1.23.2 onnxscript==0.7.2 tqdm==4.70.1

# 3. Install Modular MAX & Mojo (requires unsafe-best-match when mixing PyTorch index)
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match modular==26.7.0 --extra-index-url https://download.pytorch.org/whl/cu128
```

---

## 3. Architecture & Hybrid Execution Roles

- **PyTorch + CUDA (`Training/`)**: Trains `BearingAutoencoder` (`37 -> [32, 16] -> 8 -> [16, 32] -> 37`, healthy-baseline MSE) and `BearingRULGRU` (`39 -> GRU(32, 2 layers, dropout=0.2) -> [16] -> 1`, `seq_length=32`) with AMP, gradient clipping, LR scheduling, and early stopping. Canonical checkpoints are stored in `Models/` as CPU-portable `state_dict` + JSON configs.
- **Mojo (`Mojo/`)**: Implements custom signal-processing operators (`bearing_time_stats`, `bearing_window_rms`, `bearing_zscore_norm`) in `Mojo/operations/bearing_stats.mojo`, precompiled to `Models/mojo_artifacts/bearing_ops.mojoc` and invoked via `max.experimental.torch.CustomOpLibrary` (`Mojo/python_bindings/mojo_ops.py`) on CPU and GPU with automatic NumPy fallback.
- **Modular MAX (`MAX/`)**: Compiles `BearingAutoencoder` and single-step `BearingGRUStep` into native MAX Graph executables (`Models/max_artifacts/{cpu,gpu}/*.mef`) verified to match PyTorch outputs within `~1e-7` to `3.8e-6` on both CPU and RTX 3050 GPU.

---

## 4. Pipeline Execution & CLI Modes

```bash
# Full end-to-end workflow (inspection, training, evaluation, MAX/Mojo, plots, model saving)
.venv/bin/python main.py

# Inspection only
.venv/bin/python main.py --mode inspect

# Training & saving only
.venv/bin/python main.py --mode train

# Independent evaluation on Set 1 Bearings 3 & 4 using saved Models/
.venv/bin/python main.py --mode evaluate

# Standalone inference verification
.venv/bin/python main.py --mode infer

# Run all unit tests
.venv/bin/python -m pytest -v tests/
```

---

## 5. Saved Model Artefacts (`Models/`)

- `autoencoder_best.pt`: Best validated `BearingAutoencoder` state dict + architecture config
- `gru_rul_best.pt`: Best validated `BearingRULGRU` state dict + architecture config + sequence length
- `model_bundle.pt`: Combined PyTorch weights + config bundle
- `scaler.pkl`, `gru_scaler.pkl`: Training-only `StandardScaler` objects (with variance floors for frequency-bin stability)
- `threshold_config.json`: Automatic baseline-calibrated RMS and excess kurtosis warning/critical thresholds (`baseline_end_idx=541`, `hysteresis_count=3`)
- `health_index_config.json`: Calibrated Health Index parameters (`100 = healthy`, `0 = EOL`)
- `feature_schema.json`: Machine-readable specification of all `37` extracted features, units, dtypes, and Fisher excess kurtosis convention
- `model_config.json`, `metadata.json`: Full configuration, training metadata, and SHA-256 artefact checksums
- `mojo_artifacts/bearing_ops.mojoc`: Precompiled Mojo custom operations package
- `max_artifacts/{cpu,gpu}/*.mef`: Compiled Modular MAX Graph executables
- `exports/{autoencoder,gru_rul}.onnx`: Optional ONNX exports

---

## 6. Reusable Inference Interface (`Training/inference_engine.py`)

```python
from Training.model_loader import load_trained_bundle
from Training.inference_engine import predict_bearing_rul

bundle = load_trained_bundle("Models", device="auto")  # works on CPU or CUDA without training data

# RAW mode: pass (seq_len, 20480) vibration sequence or single (20480,) snapshot
result = predict_bearing_rul(
    raw_signal=vibration_array,
    sampling_rate=20000,
    bearing_metadata={"bearing_id": "Bearing_1", "nominal_rpm": 2000.0},
    threshold_mode="automatic",  # or "manual" / "hybrid"
    bundle=bundle,
)
```

Supports `RAW`, `FEATURE`, and `HYBRID` modes (validating consistency when both raw signal and extracted features are provided). When fewer than `sequence_length=32` chronological snapshots are provided, Health Index, RMS, kurtosis, and threshold status are computed while `predicted_rul_hours` explicitly reports `None` with `rul_available=False` and a clear reason.

---

## 7. Scientific Limitations

1. **Single Training Trajectory**: Only `2nd_test` Bearing 1 (`163.83 h`, outer-race failure) is used for training; thousands of snapshots from one bearing do not represent thousands of independent bearing lifetimes.
2. **Cross-Bearing & Acquisition-Gap Shift**: Set 1 spans `827.56 h` wall-clock time (`21` gaps `> 1 h` totaling `483.94 h` of unknown machine stoppages/downtime) and features a `-0.113 V` DAQ DC offset plus different defect modes (inner-race and roller-element), causing negative `R²` on raw wall-clock RUL predictions while the Autoencoder Health Index maintains strong monotonic degradation correlation (`Spearman ρ = -0.8947` on Bearing 3, `-0.6609` on Bearing 4).
3. **Shaft Revolution Conversion**: `predicted_rul_cycles` assumes constant `2,000 RPM` (`predicted_rul_minutes * 2000`) and is explicitly labeled as an estimate rather than verified operating cycles when downtime is unknown.

---

## 8. BEARING LAB Interactive Simulator (`backend/` + `frontend/`)

The interactive retro-industrial laboratory wraps the frozen `Models/` bundle and `Training/inference_engine.py` without retraining or modifying checkpoints.

### Startup Commands

- **Backend (FastAPI + Uvicorn)**:
  ```bash
  cd /home/hari/Ecrio_Projects/Bearing_RUL_Predictor
  .venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000
  ```
- **Frontend Development Server (Vite + React, proxies `/api` and `/ws` to `:8000`)**:
  ```bash
  cd /home/hari/Ecrio_Projects/Bearing_RUL_Predictor/frontend
  PATH="$HOME/.local/bin:$PATH" npm run dev
  ```
- **Production Frontend Build** (served directly at `http://localhost:8000/` by FastAPI when `frontend/dist/` exists):
  ```bash
  cd /home/hari/Ecrio_Projects/Bearing_RUL_Predictor/frontend
  PATH="$HOME/.local/bin:$PATH" npm run build
  ```

### API Endpoints

- **System & Datasets**: `GET /api/status`, `GET /api/diagnostics`, `GET /api/datasets`, `GET /api/datasets/{experiment_name}/preview`
- **Simulation Replay**: `POST /api/experiments/init`, `GET /api/experiments/active`, `GET /api/experiments/{session_id}/state`, `POST /api/experiments/{session_id}/control`, `GET /api/experiments/{session_id}/snapshot/{snapshot_index}`, `GET /api/experiments/{session_id}/alerts`, `DELETE /api/experiments/{session_id}`
- **Live & What-If Inference**: `POST /api/inference/predict`, `POST /api/inference/csv/preview`, `POST /api/inference/csv/run`, `POST /api/inference/whatif/synthetic-stress`
- **Experiment History**: `GET /api/history`, `POST /api/history/save`, `GET /api/history/{experiment_id}`, `GET /api/history/{experiment_id}/export/csv`
- **Real-Time Telemetry**: `WS /ws/simulation/{session_id}`
