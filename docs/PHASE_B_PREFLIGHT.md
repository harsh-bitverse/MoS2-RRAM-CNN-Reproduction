# Phase B Pre-Flight Corrections & Canonical Experiment Configurations

This document records the engineering corrections and canonical experimental configurations implemented in Phase B following the Phase A read-only reproduction audit (`HEAD = 949b060`).

## 1. Read-Time 16-State Conductance Quantization Fix

- **Root Cause Identified in Phase A:** In [`src/training/rram_updater.py`](../src/training/rram_updater.py), `state_quantization.enabled = True` (`num_states = 16`, grid spacing `20.764 µS`, half-bin `10.382 µS`) quantized and overwrote stored conductances `self.g_pos` and `self.g_neg` immediately after every step. Because a single Fig. 4e pulse moves conductance by `~6.17–6.54 µS` near `w = 0` (`< 10.382 µS`), single-pulse updates snapped back to zero net change.
- **Read-Time Finite-State Model Implemented:**
  - **Stored Conductance (`g_pos`, `g_neg`):** Preserves accumulated pulse-level updates (subject only to C2C variation and physical stuck-at faults).
  - **Read/Forward Conductance (`RRAMNonidealityEngine.compute_read_conductances`):** Quantizes a temporary conductance tensor onto `num_states` discrete levels within `[g_min, g_max]` before applying D2D variability, drift, faults, and read noise for forward weight reconstruction (`prepare_forward_weights`), leaving stored `g_pos`/`g_neg` unmutated.
  - **Diagnostics:** `quantization_rmse_uS` and `effective_weight_rmse` report the discrepancy between continuous stored conductances and their read-time quantized representation.

## 2. Deterministic Mechanism Seed Derivation & Precedence

- Hardcoded `seed: 101/202/303/404` values inside `scenarios.*` in [`configs/rram_nonidealities.yaml`](../configs/rram_nonidealities.yaml) were removed (`seed: null` by default).
- [`NonidealitiesConfig.from_dict(..., experiment_seed=seed)`](../src/device/nonidealities.py) derives independent mechanism seeds deterministically from `runtime.seed`:
  - `d2d_variability`: `seed + 1000`
  - `c2c_variability`: `seed + 2000`
  - `read_noise`: `seed + 3000`
  - `stuck_at_faults`: `seed + 4000`
- **Precedence:** Explicit non-`None` integer seeds in user config overrides still take precedence over automatic derivation. Scenario merges in [`experiments/nonidealities/run_nonidealities.py`](../experiments/nonidealities/run_nonidealities.py) no longer overwrite `runtime.seed`-derived mechanism seeds.
- `--seed` CLI flag is exposed on `run_baseline.py`, `run_rram.py`, and `run_nonidealities.py` (overriding `runtime.seed` and `data.shuffle_seed`, while holding `data.split_seed=42` fixed so all random seeds evaluate on the identical train/val/test partition).

## 3. Canonical Data Split & Architecture Reconciliation

- **Canonical Split (`val_fraction = 0.16666666666666666`):** `50,000` training / `10,000` validation / `10,000` isolated test images (verified disjoint at runtime via `verify_and_summarize_splits`). Existing `configs/mnist.yaml` (`val_fraction = 0.1`, `54,000 / 6,000`) and smoke configs remain untouched.
- **SI Table I & Fig. 4g Discrepancy:**
  - **SI Table I Row 1 (`1 FC + 1 SM`):** `FC: 30×196`, `SM: 10×30` (`95.36% / 95.69%`) belongs to a separate `14×14` 2-layer MLP (`14×14 = 196`), **not** the CNN.
  - **SI Table I Row 2 (`1 CN + 1 FC + 1 SM`):** `CN: (7×7, 5, 1)`, `FC: 30×605`, `SM: 10×30` (`98.02% / 98.24%`), with footnote `CN: Convolution Layer+ Max-pool Layer`, `#Epochs=100`. Under standard `Conv(7×7, s=1, p=0) -> MaxPool(2×2, s=2)`, `605 = 5 × 11 × 11` requires **`28×28`** input.
  - **Fig. 4g & Main Text:** Explicitly illustrate `28×28` compressed to `14×14` (`~8×8` conv maps → `~4×4` pooled maps → `80` flattened features).
  - Because published evidence does not resolve which topology produced `98.02% / 98.24%`, both **`Canonical 14`** (`flatten_dim=80`, `2,990` params) and **`Canonical 28`** (`flatten_dim=605`, `18,740` params) are maintained as separate named configurations:
    - [`configs/canonical_baseline_14.yaml`](../configs/canonical_baseline_14.yaml)
    - [`configs/canonical_baseline_28.yaml`](../configs/canonical_baseline_28.yaml)
    - [`configs/canonical_baseline_28_sgd.yaml`](../configs/canonical_baseline_28_sgd.yaml)
    - [`configs/canonical_rram_14_continuous.yaml`](../configs/canonical_rram_14_continuous.yaml)
    - [`configs/canonical_rram_14_discrete.yaml`](../configs/canonical_rram_14_discrete.yaml)
    - [`configs/canonical_rram_28_continuous.yaml`](../configs/canonical_rram_28_continuous.yaml)
    - [`configs/canonical_rram_28_discrete.yaml`](../configs/canonical_rram_28_discrete.yaml)
    - [`configs/canonical_nonidealities_28.yaml`](../configs/canonical_nonidealities_28.yaml)

## 4. Configurable 3-Bit Input & 4-Bit Kernel Quantization (Disabled by Default)

- **3-bit input quantization (`data.input_quantization_bits`):** Added to `MNISTPreprocessor` (`src/data/preprocessing.py`), defaulting to `null`. When `3`, uniformly quantizes pixels into `8` discrete levels over `[0, 1]` and supports RMSE reporting via `compute_input_quantization_error`.
- **4-bit kernel resolution (`rram_mapping.kernel_quantization_bits`):** Added to `WeightMappingConfig` and `DifferentialWeightMapper` (`src/device/weight_mapping.py`), defaulting to `null`. Quantizes signed weights symmetrically over `[-w_max, w_max]` onto `{-7..+7} * w_max / 7` (`15` zero-preserving levels) cleanly distinct from physical **16 discrete cell conductance states** (`[G_min, G_max]` partitioned into `16` cell levels).
- **Hardware Limitation:** Exact pulse-width modulation (PWM) VMM integration and floating-point variability compensation schemes in external Refs. 6–7 remain unprinted in the SI; therefore amplitude quantization models bit precision only and does not claim hardware PWM reproduction.

## 5. Initial Calibrated RRAM Settings & Pulse Calibration Diagnostic

- Canonical RRAM configs use `w_max = 0.5, learning_rate = 0.5` as an **initial calibrated diagnostic setting** (informed by Module 6 pulse-resolution diagnostics rather than parameter-tuned targets).
- [`experiments/rram/calibrate_pulse_resolution.py`](../experiments/rram/calibrate_pulse_resolution.py) audits desired `dW`, continuous pulse demand, stochastic firing fraction, conductance range utilization, and reconstruction error in one batch.

## 6. Checkpoint Reproducibility & Remaining CUDA Caveats

- Checkpoints (`src/training/checkpoint.py`, `trainer.py`, `rram_trainer.py`) now save and restore Python `random`, NumPy, PyTorch CPU/CUDA RNG states, and DataLoader `generator` state alongside model/optimizer weights, RRAM `(g_pos, g_neg)`, RRAM internal generators, nonideality masks/scales, and simulated drift time.
- **Remaining CUDA Caveat:** Even with `cudnn.deterministic = True` and restored CUDA RNG states, minor non-determinism can persist across hardware/driver versions for CUDA atomic scatter operations (`MaxPool2d` backward / `Conv2d` backward) unless `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG` are additionally enforced.

## 7. Machine-Readable Provenance Metadata

- Every summary JSON (`evaluation_summary.json`, `scenario_summary.json`) records a `provenance` block (`src/utils/provenance.py`) containing `git` (`commit`, `dirty`), `seed`, `run_classification`, verified `dataset_splits`, `architecture_dimensions`, `device_model`, and `parameter_provenance`.
