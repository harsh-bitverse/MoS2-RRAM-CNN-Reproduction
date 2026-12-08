# MoS₂ RRAM-Based CNN for MNIST Classification

## Project Objective

This repository hosts a scientific research reproduction and extension project on **MoS₂-based analog resistive random-access memory (RRAM)** for memory-based (in-memory / neuromorphic) computing, evaluated through convolutional neural network (CNN) training on the MNIST handwritten digit classification benchmark.

> **Status:** Initial repository scaffolding only. Models, training pipelines, device models, and datasets have not been implemented or downloaded yet.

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

## Repository Structure

- [configs/](file:///c:/Users/DELL%207780/Desktop/Workspace/Research/IISc/MoS2-RRAM-CNN-Reproduction/configs/README.md) — Experiment and model configuration files.
- `data/` — Dataset storage (`mnist/`) and digitised device data (`device_characteristics/`).
- [notebooks/](file:///c:/Users/DELL%207780/Desktop/Workspace/Research/IISc/MoS2-RRAM-CNN-Reproduction/notebooks/README.md) — Exploratory analysis, curve digitisation, and visualisation notebooks.
- `src/` — Source packages (`data`, `models`, `training`, `device`, `evaluation`).
- `experiments/` — Experiment runners and per-study directories (`baseline`, `rram`, `nonidealities`, `flake_size`).
- `results/` — Generated figures (`plots/`) and summary tables (`tables/`).
- `checkpoints/` — Saved model checkpoints.
- `docs/` — Additional project documentation and notes.
- `tests/` — Unit and integration tests.
- [REPRODUCTION_SPEC.md](file:///c:/Users/DELL%207780/Desktop/Workspace/Research/IISc/MoS2-RRAM-CNN-Reproduction/REPRODUCTION_SPEC.md) — Structured specification tracking paper details and reproduction parameters.
