# Baseline FP32 CNN Experiment (`experiments/baseline`)

This directory orchestrates conventional floating-point (FP32) CNN training, validation-based checkpointing, and isolated test evaluation for the MNIST benchmark.

## Scientific Integrity & Verification Status

- **Paper-reported GPU-trained CNN benchmark:** `98.24%` over `100` epochs (*Nature Communications* 2022, DOI: `10.1038/s41467-022-30519-w`).
- **Provisional choices in this baseline:** `conv_stride=1`, `conv_padding=0`, `ReLU` activations, bias enabled, `bilinear` `14×14` downsampling, `zero_one` scaling, `val_fraction=0.1`, `batch_size=64`, `CrossEntropyLoss`, and `Adam(lr=1e-3)` are **provisional implementation defaults** not yet verified against **Supplementary Note II** and **Supplementary Figs. S22–S24**.
- Measured outputs from this baseline must be reported as our **provisional baseline**, not claimed as an exact reproduction of the paper's `98.24%`.
- Smoke tests (`--smoke`) are strictly separated under `smoke_test/` directories and labelled `experiment_mode: smoke_test`.

## Output Separation (`<run_name>`)

Each run writes isolated artifacts under `<run_name>` (`smoke_test` for `--smoke`, `baseline_full` for full training):

- `experiments/baseline/runs/<run_name>/` — `config_snapshot.yaml`, `train.log`, `evaluation_summary.json`
- `checkpoints/<run_name>/` — `best.pt` (selected strictly by validation metric), `last.pt`
- `results/plots/<run_name>/` — `loss_curve.png`, `accuracy_curve.png`, `confusion_matrix.png`
- `results/tables/<run_name>/` — `evaluation_summary.json`, `per_class_metrics.csv`, `training_history.csv`

The `10,000`-sample test set is **never** used during training, validation, checkpoint selection, or hyperparameter tuning.

## Execution Commands

### Lightweight Smoke Test (Laptop / Battery-Safe)
```powershell
.\.venv\Scripts\python.exe -m experiments.baseline.run_baseline --smoke
```

### Full 100-Epoch Baseline Experiment (Laboratory Workstation)
```powershell
.\.venv\Scripts\python.exe -m experiments.baseline.run_baseline --run-name baseline_full
```

### Resume Training from Checkpoint
```powershell
.\.venv\Scripts\python.exe -m experiments.baseline.run_baseline --run-name baseline_full --resume checkpoints/baseline_full/last.pt
```
