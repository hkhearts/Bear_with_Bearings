<div align="center">

<img src="https://img.shields.io/badge/BEARING%20LAB-NASA%20IMS%20RUL%20SYSTEM-202B24?style=for-the-badge&labelColor=111713&color=B89B62" alt="BEARING LAB" />
<br />

# BEARING LAB — NASA IMS Bearing RUL Prediction & Digital Simulator

**Hardware-Accelerated Predictive Maintenance Pipeline (`PyTorch + CUDA + Modular MAX + Mojo`) & Retro-Industrial Telemetry Simulator (`FastAPI + WebSockets + React + ECharts`)**

<p>
  <a href="https://bear-with-bearings.vercel.app"><img src="https://img.shields.io/badge/Live%20Deploy-Vercel%20Container-111713?style=for-the-badge&logo=vercel&logoColor=F0B94B" alt="Vercel Deployment" /></a>
  <a href="https://github.com/hkhearts/Bear_with_Bearings"><img src="https://img.shields.io/badge/GitHub-Bear__with__Bearings-18211C?style=for-the-badge&logo=github&logoColor=D8D2BE" alt="GitHub Repo" /></a>
  <img src="https://img.shields.io/badge/Python-3.12.16-18211C?style=for-the-badge&logo=python&logoColor=A4D69B" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Tests-27%20Passed-18211C?style=for-the-badge&logo=pytest&logoColor=A4D69B" alt="Pytest 27 Passed" />
</p>

<p>
  <img src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/CUDA-12.8%20RTX%203050-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA CUDA" />
  <img src="https://img.shields.io/badge/Modular%20MAX-26.7.0-FF4F00?style=flat-square&logo=lightning&logoColor=white" alt="Modular MAX" />
  <img src="https://img.shields.io/badge/Mojo-1.2.0-FF6F00?style=flat-square&logo=firefoxbrowser&logoColor=white" alt="Mojo" />
  <img src="https://img.shields.io/badge/ONNX-1.23.2-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX" />
  <img src="https://img.shields.io/badge/FastAPI-0.141.1-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=111713" alt="React" />
  <img src="https://img.shields.io/badge/TypeScript-5.7-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Vite-6.2-646CFF?style=flat-square&logo=vite&logoColor=white" alt="Vite" />
  <img src="https://img.shields.io/badge/Tailwind%20CSS-4.0-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white" alt="Tailwind CSS" />
  <img src="https://img.shields.io/badge/Apache%20ECharts-5.6-AA344D?style=flat-square&logo=apacheecharts&logoColor=white" alt="ECharts" />
  <img src="https://img.shields.io/badge/Docker-Container-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
</p>

</div>

---

## Tech Arsenal

<div align="center">
  <img src="https://skillicons.dev/icons?i=python,pytorch,fastapi,react,ts,vite,tailwind,docker,git,github,vercel,linux&theme=dark" alt="Tech Arsenal Icons" />
</div>

| Layer | Technology & Version | Role in System |
| :--- | :--- | :--- |
| **Deep Learning & GPU** | ![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square&logo=nvidia&logoColor=white) | `BearingAutoencoder` (`37 -> [32,16] -> 8`) & `BearingRULGRU` (`39 -> GRU(32, 2L) -> [16] -> 1`) trained on RTX 3050 (`cuDNN 91900`, AMP + gradient clipping). |
| **Custom Kernels** | ![Mojo](https://img.shields.io/badge/Mojo-1.2.0-FF6F00?style=flat-square) ![MAX](https://img.shields.io/badge/Modular%20MAX-26.7.0-FF4F00?style=flat-square) | `Mojo/operations/bearing_stats.mojo` compiled via `CustomOpLibrary` (`Models/mojo_artifacts/bearing_ops.mojoc`) + compiled MAX Graph CPU/GPU `.mef` engines. |
| **DSP & Feature Math** | ![NumPy](https://img.shields.io/badge/NumPy-2.5.5-013243?style=flat-square&logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-1.18.1-8CAAE6?style=flat-square&logo=scipy&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-3.1.2-150458?style=flat-square&logo=pandas&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) | `37` verified time, FFT, Hilbert envelope-spectrum, and STFT spectral-kurtosis features (Fisher excess kurtosis convention) + `StandardScaler`. |
| **Backend & Realtime** | ![FastAPI](https://img.shields.io/badge/FastAPI-0.141.1-009688?style=flat-square&logo=fastapi&logoColor=white) ![Uvicorn](https://img.shields.io/badge/Uvicorn-0.55.0-499848?style=flat-square) ![WebSockets](https://img.shields.io/badge/WebSockets-17.4-18211C?style=flat-square) | Deterministic chronological replay engine (`9`-state FSM, `32`-snapshot GRU warm-up buffer), hysteresis alerts, CSV validation, and What-If stress API. |
| **Frontend & Charts** | ![React](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=111713) ![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?style=flat-square&logo=typescript&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6.2-646CFF?style=flat-square&logo=vite&logoColor=white) ![Tailwind](https://img.shields.io/badge/Tailwind-4.0-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white) ![ECharts](https://img.shields.io/badge/ECharts-5.6-AA344D?style=flat-square&logo=apacheecharts&logoColor=white) | Retro-industrial oscilloscope workstation (`#111713` olive-charcoal, aged brass `#B89B62`, phosphor `#A4D69B`), rotary dials, 2.5D animated rig, 7-segment RUL, analog gauge. |
| **Cloud & Portability** | ![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?style=flat-square&logo=docker&logoColor=white) ![Vercel](https://img.shields.io/badge/Vercel-Container-000000?style=flat-square&logo=vercel&logoColor=white) ![ONNX](https://img.shields.io/badge/ONNX-1.23.2-005CED?style=flat-square&logo=onnx&logoColor=white) | Unified `Dockerfile.vercel` (Node 22 UI build + CPU PyTorch FastAPI) & `Dockerfile` (HF Spaces / Railway) with automatic pre-extracted NASA feature trajectory fallback. |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources ["1. Data Inputs (Strict Isolation)"]
        IMS["NASA IMS 2nd_test / 1st_test<br/>20 kHz • 20,480 samples"]
        CSV["CSV Vibration Upload<br/>(Validated Snapshot / Sequence)"]
        WHATIF["What-If Synthetic Stress<br/>(Isolated Perturbation Mode)"]
    end

    subgraph DSP ["2. Signal Processing & Mojo Kernels"]
        TIME["11 Time Stats (Mojo CustomOp / PyTorch / NumPy)<br/>RMS, Excess Kurtosis, Crest Factor, Peak"]
        SPEC["26 Spectral Features (SciPy / NumPy)<br/>FFT + Hilbert Envelope + Spectral Kurtosis"]
    end

    subgraph ML ["3. Frozen ML Core (Models/)"]
        AE["BearingAutoencoder (PyTorch / MAX .mef)<br/>Calibrated Health Index: 100 Healthy → 0 EOL"]
        THRESH["Threshold Engine (MAD/Quantile)<br/>Hysteresis = 3 Alert State Machine"]
        BUF["Chronological 32-Snapshot Buffer<br/>(Unavailable if < 32 snapshots)"]
        GRU["BearingRULGRU (2-Layer GRU)<br/>RUL Hours, Minutes & Est. Revolutions @ 2000 RPM"]
    end

    subgraph App ["4. BEARING LAB Runtime (backend/ + frontend/)"]
        API["FastAPI + WebSocket Replay Engine<br/>WS /ws/simulation/{session_id} + REST"]
        UI["Retro-Industrial Laboratory Workstation<br/>2.5D Rig • Oscilloscope • 7-Seg RUL • Controls"]
    end

    IMS --> TIME & SPEC
    CSV --> TIME & SPEC
    WHATIF --> TIME & SPEC
    TIME & SPEC --> AE & THRESH & BUF
    AE --> BUF
    BUF --> GRU
    AE & THRESH & GRU --> API <--> UI
```

---

## Experimental Dataset Configuration (Strict Isolation)

All ML development strictly enforces zero data leakage between training and evaluation bearings (`dataset/raw/` linked to original `Dataset/raw/` measurements):

| Role | Dataset & Set | Bearing & Channels | Snapshots & Rate | Time Span & Characteristics |
| :--- | :--- | :--- | :---: | :--- |
| **Training & Calibration** | `2nd_test` (Set No. 2) | **Bearing 1** (`Ch 1`)<br/>Outer-race failure | `984`<br/>`20,480 × 4 @ 20 kHz` | `2004-02-12 10:32:39` → `2004-02-19 06:22:39` (`163.83 h`, uniform `600 s` spacing, `0` NaN/zero files). Split: `0..787` (`80%`) train / `787..984` (`20%`) unseen chronological val. |
| **Unseen Evaluation #1** | `1st_test` (Set No. 1) | **Bearing 3** (`Ch 5 & 6`)<br/>Inner-race defect | `2,156`<br/>`20,480 × 8 @ 20 kHz` | `2003-10-22 12:06:24` → `2003-11-25 23:39:56` (`827.56 h` wall-clock with `21` gaps `> 1 h` totaling `483.94 h` downtime; `-0.113 V` DC shift). Never used for scaling/thresholds/tuning. |
| **Unseen Evaluation #2** | `1st_test` (Set No. 1) | **Bearing 4** (`Ch 7 & 8`)<br/>Roller-element defect | `2,156`<br/>`20,480 × 8 @ 20 kHz` | Same `1st_test` timeline (`827.56 h` wall-clock, dual X/Y channels). Never used for scaling/thresholds/tuning. |
| **Excluded Inventory** | `4th_test` (IMS Set No. 3) | Inventoried only | `6,324`<br/>(`4th_test/txt`) | `2004-03-04` → `2004-04-18` (`1073.25 h`). Discovered & documented; excluded from training and evaluation. |

---

## Model Performance & MAX / Mojo Benchmarks

### Bearing Health Index & GRU RUL Metrics (Measured, Honest Reporting)

- **Threshold Calibration** (`robust_quantile_mad`, baseline snapshots `0..541`, `hysteresis = 3`):
  - **RMS**: Warning `0.0829 g` | Critical `0.0979 g`
  - **Excess Kurtosis**: Warning `0.7625` | Critical `1.1153`

| Evaluation Split | Health Index Range | HI Monotonicity (`Spearman ρ`) | HI Stability | GRU RUL `MAE` | GRU RUL `RMSE` | GRU `R²` | Final Threshold State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Set 2 Bearing 1** (Chronological Val `787..984`) | `98.53 → 12.45` (`min 3.80`) | `-0.8341` | `0.9926` | `6.921 h` | `7.994 h` | `-0.0018` | `CRITICAL` |
| **Set 1 Bearing 3** (Unseen Inner-Race) | `49.46 → 6.02` | `-0.8947` | `0.9843` | `298.717 h` | `377.063 h` | `-1.7212` | `CRITICAL` |
| **Set 1 Bearing 4** (Unseen Roller-Element) | `55.59 → 26.57` (`min 8.32`) | `-0.6609` | `0.9877` | `305.467 h` | `383.675 h` | `-1.8175` | `CRITICAL` |

### Mojo CustomOp & Modular MAX Graph Benchmarks (`RTX 3050 8GB` + `Ryzen 5 5500`)

| Operation / Benchmark | Python / SciPy | PyTorch CPU | PyTorch CUDA | Mojo CPU (`CustomOp`) | Mojo CUDA (`CustomOp`) | Speedup vs Python | Max Abs Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **11 Time Stats (`batch=1`, 20,480 pts)** | `2.9772 ms` | `0.2354 ms` | `0.4419 ms` | `0.3141 ms` | `13.4210 ms` | `9.48×` (CPU) | `1.76e-7` |
| **11 Time Stats (`batch=64`, 20,480 pts)** | `184.7885 ms` | `3.3472 ms` | `5.1349 ms` | `3.1075 ms` | `40.0933 ms` | `59.46×` (CPU) | `2.35e-7` |
| **16-Window RMS (`batch=64`)** | `2.7380 ms` (NumPy) | — | — | `1.5690 ms` | — | `1.75×` (CPU) | `7.41e-9` |

| Model Inference (`batch=32`, `seq_len=32`) | Compilation | AE MSE Diff | GRU RUL Diff | Latency (`ms`) |
| :--- | :---: | :---: | :---: | ---: |
| **PyTorch CUDA (`RTX 3050`)** | Reference | — | — | **`0.8444`** |
| **PyTorch CPU (`Ryzen 5 5500`)** | Reference | `0.0` | `0.0` | `2.3253` |
| **MAX Graph CPU (`Device(cpu:0)`)** | `.mef` OK | `1.79e-7` | `9.54e-7` | `14.1340` |
| **MAX Graph GPU (`Device(gpu:0)`)** | `.mef` OK | `2.38e-7` | `3.81e-6` | `29.1049` |

---

## BEARING LAB Interactive Simulator (`backend/` + `frontend/`)

The web simulator turns the frozen pipeline into an interactive retro-industrial diagnostic workstation:

- **Laboratory Overview**: Experimental telemetry header, circular analog **Health Index dial** (`100 → 0`), **7-segment GRU RUL countdown** (distinct model prediction vs simulation interpolation), RMS & Kurtosis severity gauges, and live condition indicator.
- **Experiment Control Room**: Chronological replay of NASA IMS `2nd_test` Bearing 1 and unseen `1st_test` Bearings 3 & 4 (`0.25x` to `60x` speed, play/pause/step/seek/reset, emergency stop, `32`-snapshot GRU warm-up buffer) + **Raw Vibration CSV Upload** (`20,480`-sample validation & inference).
- **2.5D Bearing Test Rig & Physical Control Panel**: Interactive SVG motor/shaft/housing/accelerometer rig reflecting real vibration severity, draggable rotary dials, toggle switches, parameter inputs (`RPM`, thresholds), sound alert toggle, and keyboard shortcuts (`Space`, `ArrowLeft`, `ArrowRight`, `R`, `Escape`).
- **Scientific Oscilloscopes (ECharts)**: Time-domain waveform, RMS & Fisher excess kurtosis threshold trends, FFT spectrum, Hilbert envelope spectrum, STFT spectral kurtosis, Autoencoder HI curve, RUL trajectory, What-If synthetic stress test console, Experiment History + CSV export, and System Diagnostics.

---

## Project Structure

```text
Bearing_RUL_Predictor/
├── Training/                     # ML pipeline, DSP, Autoencoder, GRU, inference_engine.py, model_loader.py
├── Mojo/                         # Mojo custom ops (.mojo) & MAX CustomOpLibrary Python bindings
├── MAX/                          # Modular MAX compatibility checks, compilation & benchmarks
├── Models/                       # Frozen checkpoints (.pt), scalers (.pkl), JSON schemas, .mef, .mojoc, .onnx
├── backend/                      # FastAPI + WebSocket server, deterministic replay FSM, CSV & What-If routes
├── frontend/                     # React 19 + TypeScript + Vite + Tailwind + Apache ECharts simulator UI
├── dataset/features/             # Verified pre-extracted 37-feature NASA IMS CSVs (cloud replay fallback)
├── evaluation/reports/           # Evaluation & simulator architecture audit reports
├── results/                      # Saved plots, JSON/CSV benchmark & pipeline metrics
├── tests/                        # 27 unit & integration tests (ML pipeline + FastAPI simulator API)
├── main.py                       # One-command CLI orchestrator (inspect / train / evaluate / infer)
├── Dockerfile.vercel             # Unified multi-stage container (Node 22 build + FastAPI CPU PyTorch)
├── Dockerfile                    # Cloud Docker image for Hugging Face Spaces (7860) / Railway
├── requirements.txt              # Complete local environment (PyTorch CUDA 12.8 + Modular MAX + Mojo)
└── requirements-backend.txt      # Lean CPU inference dependencies for cloud containers
```

---

## Setup & Execution Commands

### 1. Reproducible ML Environment (`uv` + Python 3.12)

```bash
uv python install 3.12
uv venv --python 3.12 .venv

# PyTorch CUDA 12.8 + scientific packages
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements-backend.txt
uv pip install --python .venv/bin/python matplotlib==3.11.2 seaborn==0.13.2 pytest==9.2.0 onnx==1.23.2 onnxscript==0.7.2

# Modular MAX & Mojo toolchain
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match modular==26.7.0 --extra-index-url https://download.pytorch.org/whl/cu128
```

### 2. ML Pipeline & Tests (`main.py`)

```bash
.venv/bin/python main.py                  # Full end-to-end inspection, training, evaluation & model export
.venv/bin/python main.py --mode inspect   # Dataset inspection only
.venv/bin/python main.py --mode train     # Autoencoder + GRU training only
.venv/bin/python main.py --mode evaluate  # Independent Set 1 Bearings 3 & 4 evaluation
.venv/bin/python main.py --mode infer     # Standalone inference verification
.venv/bin/python -m pytest -v tests/      # Run all 27 unit & simulator integration tests
```

### 3. Run BEARING LAB Simulator Locally

```bash
# Start FastAPI backend (serves API, WebSocket, and built frontend/dist on port 8000)
.venv/bin/uvicorn backend.app:app --host 0.0.0.0 --port 8000

# Optional: run Vite dev server with HMR on port 5173 (proxies /api & /ws to :8000)
cd frontend && PATH="$HOME/.local/bin:$PATH" npm run dev

# Rebuild production frontend bundle
cd frontend && PATH="$HOME/.local/bin:$PATH" npm run build
```

### 4. Reusable Python Inference Interface

```python
from Training.model_loader import load_trained_bundle
from Training.inference_engine import predict_bearing_rul

bundle = load_trained_bundle("Models", device="auto")  # CPU or CUDA without training data

result = predict_bearing_rul(
    raw_signal=vibration_array,  # shape (seq_len, 20480) or (20480,)
    sampling_rate=20000,
    bearing_metadata={"bearing_id": "Bearing_1", "nominal_rpm": 2000.0},
    threshold_mode="automatic",  # "automatic", "manual", or "hybrid"
    bundle=bundle,
)
```

---

## REST & WebSocket API Endpoints (`backend/`)

- **System & Datasets**: `GET /api/status`, `GET /api/diagnostics`, `GET /api/datasets`, `GET /api/datasets/{experiment_name}/preview`
- **Simulation Replay**: `POST /api/experiments/init`, `GET /api/experiments/active`, `GET /api/experiments/{session_id}/state`, `POST /api/experiments/{session_id}/control`, `GET /api/experiments/{session_id}/snapshot/{snapshot_index}`, `GET /api/experiments/{session_id}/alerts`, `DELETE /api/experiments/{session_id}`
- **Inference & What-If**: `POST /api/inference/predict`, `POST /api/inference/csv/preview`, `POST /api/inference/csv/run`, `POST /api/inference/whatif/synthetic-stress`
- **History & Export**: `GET /api/history`, `POST /api/history/save`, `GET /api/history/{experiment_id}`, `GET /api/history/{experiment_id}/export/csv`
- **Realtime Stream**: `WS /ws/simulation/{session_id}`

---

## Scientific Limitations

1. **Single Training Trajectory**: Only `2nd_test` Bearing 1 (`163.83 h`, outer-race failure) trains the models; thousands of snapshots from one bearing do not represent thousands of independent bearing lifetimes.
2. **Cross-Bearing & Acquisition-Gap Shift**: Set 1 spans `827.56 h` wall-clock time (`21` gaps `> 1 h` totaling `483.94 h` unknown downtime) with a `-0.113 V` DC shift and different fault modes, causing negative raw wall-clock RUL `R²` while Autoencoder Health Index correlation stays strong (`Spearman ρ = -0.8947` on Bearing 3, `-0.6609` on Bearing 4).
3. **Nominal Speed Assumption**: `predicted_rul_cycles` uses a fixed `2,000 RPM` assumption (`predicted_rul_minutes × 2000`) and is explicitly labeled as an estimate rather than verified operating cycles.
4. **Cloud Feature Replay Mode**: Because the `7.1 GB` raw NASA recordings are excluded from git/Docker builds, cloud deployments replay the `3.5 MB` verified pre-extracted feature trajectories (`PRE_EXTRACTED_FEATURES_CLOUD`) without fabricating raw waveforms; full `20,480`-sample NASA waveforms run locally or via CSV upload.
