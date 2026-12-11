# MoS₂ RRAM-Based CNN for MNIST Classification

## Project Objective

This repository hosts a scientific research reproduction and extension project on **MoS₂-based analog resistive random-access memory (RRAM)** for memory-based (in-memory / neuromorphic) computing, evaluated through convolutional neural network (CNN) training on the MNIST handwritten digit classification benchmark.

> **Status:** **Modules 1–8 + Phase B Pre-Flight complete** (base utilities, MNIST IDX pipeline with optional 3-bit input quantization, configurable CNN, ideal FP32 baseline, MoS₂ RRAM experimental data/model, RRAM-constrained CNN training with optional 4-bit kernel resolution, modular read-time RRAM nonidealities with deterministic seed offsets, MoS₂ flake-size comparative analysis, and canonical `50k/10k/10k` experiment configurations). Full 100-epoch training runs and sweeps are configured for execution on the laboratory workstation; see [docs/PHASE_B_PREFLIGHT.md](docs/PHASE_B_PREFLIGHT.md).

## Project Stages

1. **Conventional CNN Training on MNIST** — Establish an ideal floating-point baseline CNN on MNIST.
2. **Digitisation of Experimental Curves** — Digitise experimentally measured potentiation and depression conductance characteristics of MoS₂ RRAM devices.
3. **Numerical Modelling of RRAM Conductance Updates** — Formulate and fit numerical models describing device-constrained conductance updates.
4. **Device-Constrained CNN Training** — Integrate RRAM conductance update rules and weight-to-conductance mappings into CNN training.
5. **Investigation of Nonidealities** — Evaluate the impact of device and array nonidealities on classification performance.
6. **Flake-Size Investigation** — Study the effect of MoS₂ flake size on device behaviour and CNN learning accuracy.

## Environment Requirements

- **Operating System:** Windows
- **Python:** `3.12.10`
- **Virtual Environment:** `.venv` (pre-configured at project root)
- **PyTorch:** `2.14.1+cu132`
- **TorchVision:** `0.29.1+cu132`
- **CUDA:** `13.2`
- **GPU:** NVIDIA RTX 4000 Ada Generation Laptop GPU
- **Pinned Dependencies:** See [requirements.txt](file:///c:/Users/DELL%207780/Desktop/Workspace/Research/IISc/MoS2-RRAM-CNN-Reproduction/requirements.txt)

## Activating `.venv`

From the project root (`MoS2-RRAM-CNN-Reproduction/`):

**PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Command Prompt (`cmd.exe`):**
```cmd
.\.venv\Scripts\activate.bat
```

**Verify the active interpreter and CUDA availability:**
```powershell
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

*(If PowerShell script execution is restricted, you can invoke the interpreter directly via `.\.venv\Scripts\python.exe` without changing system execution policies.)*

## Module 1 Usage & Verification

### MNIST Raw Download, Extraction, and IDX Inspection
```powershell
# Download raw .gz archives into data/mnist/raw/ (skips existing files)
.\.venv\Scripts\python.exe -m src.data.download_mnist

# Extract .gz archives into IDX format under data/mnist/idx/ (skips existing files)
.\.venv\Scripts\python.exe -m src.data.extract_mnist

# Inspect extracted IDX headers and a sample digit (--no-show skips GUI display)
.\.venv\Scripts\python.exe -m src.data.inspect_idx --no-show
```

### Shared Utilities (`src/utils/`)
- [`src/utils/config.py`](src/utils/config.py) — YAML config loading (`load_config`) and project-relative path resolution (`resolve_path`) backed by [`configs/base.yaml`](configs/base.yaml).
- [`src/utils/seed.py`](src/utils/seed.py) — Deterministic seeding (`set_seed`, `seed_worker`) across `random`, `numpy`, and `torch`.
- [`src/utils/device.py`](src/utils/device.py) — Compute device selection and diagnostics (`get_device`, `get_device_info`).
- [`src/utils/logging.py`](src/utils/logging.py) — Console and optional file logger (`setup_logger`).

## Module 2 Usage & Verification

See [`src/data/README.md`](src/data/README.md) and [`configs/mnist.yaml`](configs/mnist.yaml) for the PyTorch IDX dataset, preprocessing options, and train/validation/test split policy.

```powershell
# Verify PyTorch MNIST IDX DataLoaders from configs/mnist.yaml
.\.venv\Scripts\python.exe -c "from src.data import create_mnist_dataloaders_from_config; loaders = create_mnist_dataloaders_from_config(); x, y = next(iter(loaders.train)); print('train:', len(loaders.train.dataset), 'val:', len(loaders.val.dataset), 'test:', len(loaders.test.dataset), 'batch:', tuple(x.shape), x.dtype)"
```

## Module 3 Usage & Verification

See [`src/models/README.md`](src/models/README.md) and [`configs/model_cnn.yaml`](configs/model_cnn.yaml) for the configurable `1-Conv + 2-FC` CNN topology, tensor shapes, and parameter counts.

```powershell
# Inspect model summary and parameter counts from configs/model_cnn.yaml
.\.venv\Scripts\python.exe -c "from src.models import build_cnn_from_config; m = build_cnn_from_config(); print(m.summary(batch_size=64).format_table())"
```

## Module 4 Usage & Verification

See [`experiments/baseline/README.md`](experiments/baseline/README.md) and [`configs/baseline_train.yaml`](configs/baseline_train.yaml) for the baseline training, checkpointing, and isolated test evaluation pipeline.

```powershell
# Battery-safe 2-epoch subset smoke run (outputs under smoke_test/)
.\.venv\Scripts\python.exe -m experiments.baseline.run_baseline --smoke

# Full 100-epoch baseline experiment (run on lab workstation)
.\.venv\Scripts\python.exe -m experiments.baseline.run_baseline --run-name baseline_full
```

## Module 5 Usage & Verification

See [`src/device/README.md`](src/device/README.md), [`data/device_characteristics/README.md`](data/device_characteristics/README.md), and [`configs/device_mos2.yaml`](configs/device_mos2.yaml) for the digitised Figure 4e dataset, numerical conductance model, and fitting diagnostics.

```powershell
# Run curve fitting & comparison plotting on digitised Fig. 4e (0.48 um) data
.\.venv\Scripts\python.exe -m src.device.analyze
```

## Module 6 Usage & Verification

See [`experiments/rram/README.md`](experiments/rram/README.md) and [`configs/rram_train.yaml`](configs/rram_train.yaml) for the Supplementary Information audit, differential weight-to-conductance mapping, and pulse-based RRAM CNN training pipeline.

```powershell
# Battery-safe 2-epoch subset smoke run (outputs under rram_smoke_test/)
.\.venv\Scripts\python.exe -m experiments.rram.run_rram --smoke

# Full 100-epoch RRAM-constrained run (run on lab workstation)
.\.venv\Scripts\python.exe -m experiments.rram.run_rram --run-name rram_0.48um_full
```

## Module 7 Usage & Verification

See [`experiments/nonidealities/README.md`](experiments/nonidealities/README.md) and [`configs/rram_nonidealities.yaml`](configs/rram_nonidealities.yaml) for the modular nonidealities study (quantization, D2D/C2C variability, read noise, drift, stuck-at faults).

```powershell
# Battery-safe smoke comparison across key scenarios
.\.venv\Scripts\python.exe -m experiments.nonidealities.run_nonidealities --smoke --scenarios ideal_rram_reference finite_states_16 d2d_variability_si_0_35 combined_nonidealities_exploratory
```

## Module 8 Usage & Verification

See [`experiments/flake_size/README.md`](experiments/flake_size/README.md) and [`data/device_characteristics/flake_size_comparison.csv`](data/device_characteristics/flake_size_comparison.csv) for the comparative `0.48`, `1.20`, and `2.40 µm` flake-size analysis.

```powershell
# Generate comparative flake-size tables, summary JSON, and plots
.\.venv\Scripts\python.exe -m experiments.flake_size.run_flake_size_analysis
```

### Run Unit Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Final Research Synthesis Reports (Phases C–F)

- [`reports/FINAL_RESEARCH_REPORT.md`](reports/FINAL_RESEARCH_REPORT.md) — Complete 20-section scientific synthesis of Phase C (`N=3` FP32 baselines), Phase D (RRAM-constrained training), Phase E (11 nonideality scenarios), and Module 8 (`0.48 / 1.20 / 2.40 µm` flake-size analysis).
- [`reports/FINAL_EXECUTIVE_SUMMARY.md`](reports/FINAL_EXECUTIVE_SUMMARY.md) — Concise research summary, headline accuracies, and next priorities.
- [`reports/FINAL_RESULTS_COMPARISON.md`](reports/FINAL_RESULTS_COMPARISON.md) — Consolidated tables across all 21 canonical runs, post-training rail saturation metrics, and synthesis figure index.
- [`reports/FINAL_REPRODUCIBILITY_AUDIT.md`](reports/FINAL_REPRODUCIBILITY_AUDIT.md) — Line-level source provenance matrix, implementation verification, and reproduction gaps.

## Repository Structure

- [configs/](file:///c:/Users/DELL%207780/Desktop/Workspace/Research/IISc/MoS2-RRAM-CNN-Reproduction/configs/README.md) — Experiment and base configuration files (`base.yaml`).
- `data/` — Dataset storage (`mnist/{raw,idx}/`) and digitised device data (`device_characteristics/`).
- [notebooks/](file:///c:/Users/DELL%207780/Desktop/Workspace/Research/IISc/MoS2-RRAM-CNN-Reproduction/notebooks/README.md) — Exploratory analysis, curve digitisation, and visualisation notebooks.
- `src/` — Source packages (`data`, `models`, `training`, `device`, `evaluation`, `utils`).
- `experiments/` — Experiment runners and per-study directories (`baseline`, `rram`, `nonidealities`, `flake_size`).
- `results/` — Generated figures (`plots/`) and summary tables (`tables/`).
- `checkpoints/` — Saved model checkpoints.
- `docs/` — Additional project documentation and notes (`PHASE_B_PREFLIGHT.md`).
- `reports/` — Phase C–E milestone reports and Final Phase F deliverables (`FINAL_RESEARCH_REPORT.md`, `FINAL_EXECUTIVE_SUMMARY.md`, `FINAL_RESULTS_COMPARISON.md`, `FINAL_REPRODUCIBILITY_AUDIT.md`).
- `tests/` — Unit and smoke tests (`78` tests).
- [REPRODUCTION_SPEC.md](file:///c:/Users/DELL%207780/Desktop/Workspace/Research/IISc/MoS2-RRAM-CNN-Reproduction/REPRODUCTION_SPEC.md) — Structured specification tracking paper details and reproduction parameters.
