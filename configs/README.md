# Configurations

This directory stores structured configuration files (YAML) for the project:

- [`base.yaml`](base.yaml) — Base repository paths (`data/mnist/raw`, `data/mnist/idx`, `data/device_characteristics`, `results`, `checkpoints`) and provisional runtime defaults (`seed`, `deterministic`, `device`, `log_level`) for Module 1 infrastructure.
- [`mnist.yaml`](mnist.yaml) — Provisional MNIST IDX dataset, resizing (`28×28` / `14×14`), pixel normalization, train/validation split, and DataLoader configuration for Module 2.
- [`model_cnn.yaml`](model_cnn.yaml) — Configurable 1-conv (`5 × 7×7`) + 2-FC (`30 → 10`) CNN architecture configuration for Module 3, separating paper-reported dimensions from provisional defaults.
- [`baseline_train.yaml`](baseline_train.yaml) — Provisional baseline FP32 training, checkpointing, and evaluation configuration for Module 4 (merged over `base.yaml`, `mnist.yaml`, and `model_cnn.yaml`).
- [`device_mos2.yaml`](device_mos2.yaml) — MoS₂ RRAM experimental data provenance (`0.48 µm` Fig. 4e), flake-size availability registry (`0.48`, `1.20`, `2.40 µm`), and fitted conductance model parameters for Module 5.
- [`rram_train.yaml`](rram_train.yaml) — RRAM-constrained CNN training, differential weight-mapping, and pulse-quantised update configuration for Module 6.
- [`rram_nonidealities.yaml`](rram_nonidealities.yaml) — Modular nonideality configuration and scenario definitions for Module 7 (all mechanisms default to disabled/neutral to preserve Module 6; mechanism seeds derive from `runtime.seed` when `null`).

Canonical workstation experiment configurations (Phase B pre-flight, using exact `50,000 / 10,000 / 10,000` splits and explicit `MaxPool(2, 2)`):

- [`canonical_baseline_14.yaml`](canonical_baseline_14.yaml) — Canonical 14 (`14×14 → 80 → 30 → 10`) FP32 Adam baseline.
- [`canonical_baseline_28.yaml`](canonical_baseline_28.yaml) — Canonical 28 (`28×28 → 605 → 30 → 10`, SI Table I Row 2 `30×605`) FP32 Adam baseline.
- [`canonical_baseline_28_sgd.yaml`](canonical_baseline_28_sgd.yaml) — Canonical 28 FP32 SGD comparator (no momentum).
- [`canonical_rram_14_continuous.yaml`](canonical_rram_14_continuous.yaml) — Canonical 14 continuous RRAM updates (`w_max=0.5, lr=0.5`).
- [`canonical_rram_14_discrete.yaml`](canonical_rram_14_discrete.yaml) — Canonical 14 discrete stochastic RRAM pulse updates (`w_max=0.5, lr=0.5`).
- [`canonical_rram_28_continuous.yaml`](canonical_rram_28_continuous.yaml) — Canonical 28 continuous RRAM updates (`w_max=0.5, lr=0.5`).
- [`canonical_rram_28_discrete.yaml`](canonical_rram_28_discrete.yaml) — Canonical 28 discrete stochastic RRAM pulse updates (`w_max=0.5, lr=0.5`).
- [`canonical_nonidealities_28.yaml`](canonical_nonidealities_28.yaml) — Canonical 28 RRAM nonidealities study (`state_quantization` read-time 16-state model, seed-offset mechanisms).
