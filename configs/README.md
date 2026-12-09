# Configurations

This directory stores structured configuration files (YAML) for the project:

- [`base.yaml`](base.yaml) — Base repository paths (`data/mnist/raw`, `data/mnist/idx`, `data/device_characteristics`, `results`, `checkpoints`) and provisional runtime defaults (`seed`, `deterministic`, `device`, `log_level`) for Module 1 infrastructure.
- [`mnist.yaml`](mnist.yaml) — Provisional MNIST IDX dataset, resizing (`28×28` / `14×14`), pixel normalization, train/validation split, and DataLoader configuration for Module 2.
- [`model_cnn.yaml`](model_cnn.yaml) — Configurable 1-conv (`5 × 7×7`) + 2-FC (`30 → 10`) CNN architecture configuration for Module 3, separating paper-reported dimensions from provisional defaults.
- [`baseline_train.yaml`](baseline_train.yaml) — Provisional baseline FP32 training, checkpointing, and evaluation configuration for Module 4 (merged over `base.yaml`, `mnist.yaml`, and `model_cnn.yaml`).
- [`device_mos2.yaml`](device_mos2.yaml) — MoS₂ RRAM experimental data provenance (`0.48 µm` Fig. 4e), flake-size availability registry (`0.48`, `1.20`, `2.40 µm`), and fitted conductance model parameters for Module 5.
- [`rram_train.yaml`](rram_train.yaml) — RRAM-constrained CNN training, differential weight-mapping, and pulse-quantised update configuration for Module 6.
- [`rram_nonidealities.yaml`](rram_nonidealities.yaml) — Modular nonideality configuration and scenario definitions for Module 7 (all mechanisms default to disabled/neutral to preserve Module 6).

Experiment-specific configurations (baseline ideal CNN, digitised MoS₂ RRAM device parameters, nonideality sweeps, and flake-size studies) will be added in subsequent modules once parameters are verified against the primary paper and Supplementary Note II in [`REPRODUCTION_SPEC.md`](../REPRODUCTION_SPEC.md).
