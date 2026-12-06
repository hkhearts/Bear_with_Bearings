# NASA IMS Bearing RUL Independent Evaluation Report

## 1. Training & Calibration Summary (Set 2 Bearing 1 Only)
- **Training Bearing**: `2nd_test` Bearing 1 (Channel 1, outer-race failure), 984 snapshots (163.8333 h, uniform 600 s spacing).
- **Verified Healthy Baseline**: Snapshots `0..541` (`baseline_end_idx=541`), selected automatically via rolling RMS/kurtosis stability inspection.
- **Thresholds (`robust_quantile_mad`, hysteresis=3)**:
  - Warning RMS = `0.0829 g`, Critical RMS = `0.0979 g`
  - Warning Excess Kurtosis = `0.7625`, Critical Excess Kurtosis = `1.1153`
- **Autoencoder**: Architecture `37 -> [32, 16] -> 8 -> [16, 32] -> 37`, best epoch `119`, healthy-baseline val MSE = `0.245669`.
- **Health Index**: Bounded `[0, 100]` (`start=98.53`, `end=12.45`, `min=3.80`, `Spearman rho = -0.8341`, `trend_stability = 0.9926`).
- **GRU (`BearingRULGRU`)**: `39 -> GRU(hidden=32, layers=2, dropout=0.2) -> [16] -> 1`, `seq_length=32`, best epoch `9`.
  - **Set 2 Chronological Validation (`787..984`, 166 sequences)**:
    - `MAE = 6.921 h`, `RMSE = 7.994 h`, `R² = -0.0018`, `NASA PHM Mean = 0.958` (`sum = 159.00`).

## 2. Independent Unseen Evaluation (Set 1 Bearing 3 & Bearing 4)
- **Set 1 Context**: 2,156 snapshots spanning `827.56 h` wall-clock time (`21` acquisition gaps `> 1 h` totaling `483.94 h` of unknown downtime), plus a `-0.113 V` accelerometer DC offset and distinct failure mechanisms.
- **Bearing 3 (Channels 5 & 6, Inner-Race Defect)**:
  - `MAE = 298.717 h`, `RMSE = 377.063 h`, `R² = -1.7212`, `NASA PHM Mean = 4.061e20` (137 clipped samples)
  - `Health Index`: `start = 49.46 -> end = 6.02`, `Spearman rho = -0.8947`, `trend_stability = 0.9843`, final status = `CRITICAL`.
- **Bearing 4 (Channels 7 & 8, Roller-Element Defect)**:
  - `MAE = 305.467 h`, `RMSE = 383.675 h`, `R² = -1.8175`, `NASA PHM Mean = 5.028e20` (168 clipped samples)
  - `Health Index`: `start = 55.59 -> min = 8.32 (end = 26.57)`, `Spearman rho = -0.6609`, `trend_stability = 0.9877`, final status = `CRITICAL`.

## 3. Interpretation & Scientific Honesty
- The Autoencoder Health Index generalizes strongly in monotonic degradation direction across both unseen Set 1 bearings (`Spearman rho = -0.8947` and `-0.6609`), despite cross-DAQ DC shift and different fault modes.
- Raw wall-clock RUL regression generalizes poorly across bearings (`R² < 0`) because only a single 163.8 h bearing trajectory was available for training, whereas Set 1 spans 827.56 wall-clock hours with >20 days of interspersed machine stoppages/acquisition gaps.

## 4. Modular MAX & Mojo Evaluation and Benchmarks

### 4.1 Environment & Compatibility Verification
- **Modular / MAX / Mojo Versions**: `modular==26.7.0`, `max==26.7.0`, `mojo==1.2.0` (`Mojo 1.2.0 (2016d0cd)`)
- **Hardware**: `AMD Ryzen 5 5500` (CPU), `NVIDIA GeForce RTX 3050` (`8,191.5 MB` VRAM, Compute Capability `8.6`), `torch==2.11.0+cu128`
- **Runtime Checks** (`MAX/compatibility_checks/max_compatibility_report.json`):
  - `max_driver_cpu`: `true`
  - `max_driver_accelerator_count`: `1`
  - `max_graph_cpu_ok`: `true`
  - `max_graph_gpu_ok`: `true`
  - `mojo_custom_op_library_ok`: `true`
  - `errors`: `[]`

### 4.2 Mojo CustomOpLibrary Signal Processing Benchmarks (`20,480`-sample snapshots)
Compiled from `Mojo/operations/bearing_stats.mojo` into `Models/mojo_artifacts/bearing_ops.mojoc` and invoked via `max.experimental.torch.CustomOpLibrary`:

| Operation / Batch | Python / SciPy (ms) | PyTorch CPU (ms) | PyTorch CUDA (ms) | Mojo CPU (ms) | Mojo CUDA (ms) | Mojo Speedup vs Python | Max Abs Diff vs Ref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **11 Time Stats (`batch=1`)** | `2.9772` | `0.2354` | `0.4419` | `0.3141` | `13.4210` | `9.48×` (CPU) / `0.22×` (GPU) | `1.76e-7` |
| **11 Time Stats (`batch=64`)** | `184.7885` | `3.3472` | `5.1349` | `3.1075` | `40.0933` | `59.46×` (CPU) / `4.61×` (GPU) | `2.35e-7` |
| **16-Window RMS (`batch=64`)** | `2.7380` (NumPy) | — | — | `1.5690` | — | `1.75×` (CPU) | `7.41e-9` |

- **Python Peak Memory (`tracemalloc`)**: `336.93 KB` (`batch=1`), `393.69 KB` (`batch=64`).
- **Engineering Note**: Mojo CPU achieves `59.46×` speedup over Python/SciPy (and outperforms PyTorch CPU `3.1075 ms` vs `3.3472 ms` at `batch=64`). The custom Mojo GPU kernel uses 1 thread per snapshot row, so PyTorch CUDA (`5.1349 ms`) outperforms it (`40.0933 ms`) at `batch=64` due to lack of intra-row warp reduction and host-device transfer overhead.

### 4.3 Modular MAX Graph Compilation & Inference Benchmark (`batch=32`, `seq_length=32`)
Both `BearingAutoencoder` (`37 -> [32, 16] -> 8 -> [16, 32] -> 37`) and single-step `BearingGRUStep` (`39 -> GRU(32, 2 layers) -> [16] -> 1`) were compiled to native MAX Graph `.mef` executables (`Models/max_artifacts/{cpu,gpu}/`):

| Backend | Compilation Status | AE MSE Max Abs Diff vs PyTorch | GRU RUL Max Abs Diff vs PyTorch | Combined AE + GRU Latency (`batch=32`, ms) |
| :--- | :---: | ---: | ---: | ---: |
| **PyTorch CPU** (`eager`) | Reference | `0.0` | `0.0` | `2.3253` |
| **PyTorch CUDA** (`RTX 3050`) | Reference | — | — | `0.8444` |
| **MAX Graph CPU** (`Device(cpu:0)`) | `compiled=True` | `1.79e-7` | `9.54e-7` | `14.1340` |
| **MAX Graph GPU** (`Device(gpu:0)`) | `compiled=True` | `2.38e-7` | `3.81e-6` | `29.1049` |

- **Engineering Note**: PyTorch CUDA (`0.8444 ms`) and PyTorch CPU (`2.3253 ms`) remain faster than MAX Graph (`14.134 ms` CPU, `29.1049 ms` GPU) for this small sequence workload (`hidden_dim=32`, `seq_length=32`) because MAX executes `seq_length=32` Python-driven GRU step calls with host-side `md.Buffer` synchronization per step, whereas PyTorch executes a fused single-call `cuDNN` RNN kernel. Both MAX CPU and MAX GPU match PyTorch numerically within `1e-7` to `3.8e-6` and export portable `.mef` artefacts.

