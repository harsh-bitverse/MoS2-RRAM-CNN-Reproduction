# Configurations

This directory stores structured configuration files (YAML) for the project:

- [`base.yaml`](base.yaml) — Base repository paths (`data/mnist/raw`, `data/mnist/idx`, `data/device_characteristics`, `results`, `checkpoints`) and provisional runtime defaults (`seed`, `deterministic`, `device`, `log_level`) for Module 1 infrastructure.
- [`mnist.yaml`](mnist.yaml) — Provisional MNIST IDX dataset, resizing (`28×28` / `14×14`), pixel normalization, train/validation split, and DataLoader configuration for Module 2.

Experiment-specific configurations (baseline ideal CNN, digitised MoS₂ RRAM device parameters, nonideality sweeps, and flake-size studies) will be added in subsequent modules once parameters are verified against the primary paper and Supplementary Note II in [`REPRODUCTION_SPEC.md`](../REPRODUCTION_SPEC.md).
