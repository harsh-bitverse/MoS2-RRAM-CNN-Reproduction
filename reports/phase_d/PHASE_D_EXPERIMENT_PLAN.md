# Phase D Experiment Plan: RRAM-Constrained CNN Training (`0.48 µm` MoS₂ Device)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Base Approved Commit:** `9d515503a5442f25e23feca73038303faa74c72b` (`main`, clean working tree at audit)  
**Environment:** Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  
**Status:** Pre-training audit & plan complete — **awaiting explicit approval before execution**.

---

## 1. Scientific Question

> **How does replacing ideal unconstrained floating-point weight updates (Phase C) with conductance-bounded, nonlinear, asymmetric `0.48 µm` MoS₂ RRAM differential-pair updates — first with continuous pulse counts and then with stochastic integer pulse quantization — affect CNN convergence, generalization, weight/conductance utilization, and test accuracy across both candidate topologies (`14×14` vs. `28×28`)?**

Specifically, Phase D isolates **programming nonlinearity, asymmetry, conductance window bounds, and pulse discretization** (with Module 7 read/device nonidealities disabled) before Phase E introduces `16`-state read-time quantization, `σ/μ = 0.35` device-to-device variation, and exploratory hardware nonidealities.

---

## 2. Ideal (Phase C) vs. Continuous RRAM vs. Discrete RRAM Training

| Dimension | Phase C: Ideal Baseline (`run_baseline.py`) | Phase D1/D3: Continuous RRAM (`run_rram.py`) | Phase D2/D4: Discrete Stochastic RRAM (`run_rram.py`) |
|---|---|---|---|
| **Synaptic weights** | Unconstrained FP32 `nn.Parameter` | Reconstructed `W_eff = (G⁺ - G⁻) / γ`, `G± ∈ [13.8783, 325.3347] µS` (`W_eff ∈ [-0.5, +0.5]`) | Reconstructed `W_eff = (G⁺ - G⁻) / γ`, `G± ∈ [13.8783, 325.3347] µS` (`W_eff ∈ [-0.5, +0.5]`) |
| **Update optimizer** | Adaptive first/second-moment `Adam` (`lr = 0.001`) | First-order differential gradient (`lr = 0.5`) converted to pulse demand `n_cont = 0.5·γ·|ΔW| / avg_ΔG` | Same gradient scaling (`lr = 0.5`), mapped to `n_cont` |
| **Pulse discretization** | None (exact FP32 arithmetic) | `continuous`: `clamp(n_cont, 0, 20)` fractional pulses | `stochastic`: `clamp(floor(n) + Bernoulli(n - floor(n)), 0, 20)` integer pulses |
| **Update curve** | Linear addition `w + Δw` | Asymmetric nonlinear MoS₂ model (`α_p = -0.7216`, `α_d = +0.4280`, `N_p = 50`, `N_d = 51`) via `RRAMConductanceModel.step()` | Same nonlinear asymmetric `RRAMConductanceModel.step()` per integer pulse count |
| **Conductance snapping** | N/A | Disabled (`quantize_conductance_states = false`) | Disabled (`quantize_conductance_states = false`; no post-step snapping or Phase E read-time 16-state quantization) |
| **Biases (`45` params)** | `Adam (lr = 0.001)` | Digital FP32 `SGD (lr = 0.5)` (`map_biases = false`) | Digital FP32 `SGD (lr = 0.5)` (`map_biases = false`) |

### Mathematical Equations (`src/device/` & `src/training/rram_updater.py`)

1. **Differential Weight Mapping (`w_max = 0.5`, `G_min = 13.8783 µS`, `G_max = 325.3347 µS`):**
   - Mid-conductance: `G_0 = 0.5 * (G_min + G_max) = 169.6065 µS`
   - Conductance-to-weight gain: `γ = (G_max - G_min) / w_max = 622.9128 µS`
   - Forward mapping at initialization (`quantize = false`): `G± = clip(G_0 ± 0.5 * γ * clip(w, -w_max, w_max), G_min, G_max)`
   - Effective weight reconstruction: `w_eff = (G⁺ - G⁻) / γ ∈ [-0.5, +0.5]`
2. **Gradient-to-Pulse Conversion (`lr = 0.5`):**
   - Desired update: `ΔW_desired = -0.5 * ∇_{W_eff} L`
   - Per-branch conductance shift: `ΔG_branch = 0.5 * γ * |ΔW_desired|`
   - Linear-average pulse sensitivity: `avg_ΔG = 0.5 * ((G_max - G_min)/50 + (G_max - G_min)/51) = 6.1674 µS/pulse`
   - Continuous demand: `n_cont = clamp(ΔG_branch / avg_ΔG, 0, 20)` (`1` pulse changes `w_eff` by `~0.0204` near `w = 0`).
3. **Push-Pull Programming & Nonlinear Update:**
   - When `ΔW_desired > 0` and `n > 0`: potentiate `G⁺` by `n` pulses, depress `G⁻` by `n` pulses.
   - When `ΔW_desired < 0` and `n > 0`: depress `G⁺` by `n` pulses, potentiate `G⁻` by `n` pulses.
   - Normalized branch model (`f_α(u) = (1 - exp(-α u)) / (1 - exp(-α))`) fitted to digitised `0.48 µm` Fig. 4e data (`α_p = -0.7216`, `α_d = +0.4280`, `V_read = 0.1 V` provisional).

---

## 3. Canonical Phase D Configurations & Settings

All four YAML files inherit `configs/base.yaml`, `configs/mnist.yaml`, `configs/model_cnn.yaml`, and `configs/device_mos2.yaml`, differing only in input/CNN scale (`14×14` vs. `28×28`) and `pulse_quantization` (`continuous` vs. `stochastic`):

| Setting | `canonical_rram_14_continuous.yaml` | `canonical_rram_14_discrete.yaml` | `canonical_rram_28_continuous.yaml` | `canonical_rram_28_discrete.yaml` | Provenance |
|---|---|---|---|---|---|
| `run_name` | `canon14_rram_continuous` | `canon14_rram_discrete` | `canon28_rram_continuous` | `canon28_rram_discrete` | Canonical Phase B name (appended `_s42` recommended or kept canonical — see Section 7) |
| `experiment.classification` | `extension` | `reproduction_attempt` | `extension` | `reproduction_attempt` | Phase B tagging |
| Input & CNN (`flatten_dim`) | `14×14` (`bilinear`) → `80` (`2,990` params) | `14×14` (`bilinear`) → `80` (`2,990` params) | `28×28` (native) → `605` (`18,740` params) | `28×28` (native) → `605` (`18,740` params) | Main text/Fig. 4g vs. SI Table I `30×605` |
| Mapped vs. bias params | `2,945` mapped / `45` bias | `2,945` mapped / `45` bias | `18,695` mapped / `45` bias | `18,695` mapped / `45` bias | `map_biases: false` (provisional) |
| Dataset splits (`split_seed=42`) | `50,000 / 10,000 / 10,000` | `50,000 / 10,000 / 10,000` | `50,000 / 10,000 / 10,000` | `50,000 / 10,000 / 10,000` | `val_fraction = 1/6`; test isolated |
| `device.flake_size_um` | `0.48` | `0.48` | `0.48` | `0.48` | Digitised Fig. 4e (`fig4e_mos2_0.48um_pd.csv`) |
| `g_min / g_max (µS)` | `13.8783 / 325.3347` | `13.8783 / 325.3347` | `13.8783 / 325.3347` | `13.8783 / 325.3347` | Fitted (`V_read = 0.1 V` provisional) |
| `alpha_p / alpha_d` | `-0.7216 / 0.4280` | `-0.7216 / 0.4280` | `-0.7216 / 0.4280` | `-0.7216 / 0.4280` | Fitted (`N_p = 50`, `N_d = 51`) |
| `rram_mapping.w_max` | `0.5` | `0.5` | `0.5` | `0.5` | Calibrated diagnostic (Module 6 audit) |
| `rram_mapping.num_states` | `16` *(inactive here)* | `16` *(inactive here)* | `16` *(inactive here)* | `16` *(inactive here)* | Stored in metadata; `quantize_conductance_states=false` & Phase E read-time engine disabled |
| `kernel_quantization_bits` | `null` | `null` | `null` | `null` | Disabled (deferred) |
| `data.input_quantization_bits` | `null` | `null` | `null` | `null` | Disabled (deferred) |
| `rram_update.learning_rate` | `0.5` | `0.5` | `0.5` | `0.5` | Calibrated diagnostic (not paper-verified) |
| `pulse_quantization` | `continuous` | `stochastic` | `continuous` | `stochastic` | Experimental variable under test |
| `max_pulses_per_step` | `20` | `20` | `20` | `20` | Provisional safety cap |
| `epochs / batch_size / loss` | `100 / 64 / cross_entropy` | `100 / 64 / cross_entropy` | `100 / 64 / cross_entropy` | `100 / 64 / cross_entropy` | `100` epochs paper-reported; BS/loss provisional |
| `runtime.seed` / `shuffle_seed` | `42` | `42` | `42` | `42` | Seed `42` initial execution |

### Single-Batch Pre-Flight Calibration Reference (`seed = 42`, CPU batch 1)
Executed via `experiments/rram/calibrate_pulse_resolution.py`:
- **`canon14_rram_continuous`:** `mean |ΔW_desired| = 6.01e-4`, `mean n_cont = 0.0303`, `pulses_applied = 0.0303`, `nz = 74.94%`, `mean |ΔW_actual| = 6.18e-4`, `G ∈ [112.69, 226.60] µS` (`36.6%` window utilization).
- **`canon14_rram_discrete`:** Identical `ΔW_desired`, `pulses_applied = 0.0211`, `nz = 2.11%` synapses pulsed, `mean |ΔW_actual| = 4.30e-4`, `G ∈ [112.87, 226.34] µS`.
- **`canon28_rram_continuous`:** `mean |ΔW_desired| = 5.54e-4`, `mean n_cont = 0.0280`, `pulses_applied = 0.0280`, `nz = 83.91%`, `mean |ΔW_actual| = 5.70e-4`, `G ∈ [112.09, 227.56] µS` (`37.1%` window utilization).
- **`canon28_rram_discrete`:** Identical `ΔW_desired`, `pulses_applied = 0.0249`, `nz = 2.49%` synapses pulsed, `mean |ΔW_actual| = 5.09e-4`, `G ∈ [112.77, 226.45] µS`.

---

## 4. Relationship to Phase C Baselines

Phase C established the ideal FP32 reference baselines (both `s42` single-seed and `N = 3` seeds `42, 43, 44`):
- **`28×28` Ideal Baseline (`Adam`, `lr = 0.001`):** Seed `42` test accuracy `98.35%` (`best_val = 98.61%` at Ep `68`, `test_loss = 0.115504`); 3-seed mean **`98.39% ± 0.05%`**.
- **`14×14` Ideal Baseline (`Adam`, `lr = 0.001`):** Seed `42` test accuracy `97.53%` (`best_val = 97.60%` at Ep `75`, `test_loss = 0.089842`); 3-seed mean **`97.79% ± 0.28%`**.

Phase D comparisons isolate two physical transitions cleanly for each architecture:
1. **Ideal Adam (Phase C) → Continuous RRAM (Phase D):** Measures the combined effect of first-order SGD-style updates (`lr = 0.5`), differential `|w| ≤ 0.5` conductance bounds, and nonlinear asymmetric MoS₂ update curves. *(Note: Phase C used `Adam (lr = 0.001)`, whereas Phase D uses first-order pulse gradients (`lr = 0.5`); therefore Phase C → Continuous RRAM mixes optimizer change with RRAM nonlinearity/bounds unless an FP32 SGD comparator is also referenced.)*
2. **Continuous RRAM → Discrete Stochastic RRAM (Phase D):** Strictly isolates **stochastic integer pulse quantization** (`n ∈ ℤ≥0`) with identical model initialization, dataset splits, batch order (`seed = 42`), `lr = 0.5`, `w_max = 0.5`, and MoS₂ device curve.

---

## 5. Expected Measurements & Diagnostics

### Per-Epoch Artifacts (`training_history.csv` & `train.log`)
- `epoch`, `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`
- `mean_abs_desired_dw`, `mean_abs_actual_dw`, `mean_pulses_applied`, `nonzero_pulse_fraction`

### Evaluation & Checkpoint Artifacts (`evaluation_summary.json`, `per_class_metrics.csv`, `plots/*.png`, `checkpoints/*/{best,last}.pt`)
- Test accuracy, test loss, macro/weighted precision, recall, F1, per-class accuracy/precision/recall/F1, `10×10` confusion matrix, `16` sample predictions, `config_snapshot.yaml`, and full provenance metadata.
- `best.pt` and `last.pt` preserve `model_state_dict`, `rram_state_dict` (`g_pos`, `g_neg`, pulse `_generator`, `bias_optimizer`), `history`, and `rng_state`.

### Known Runner Telemetry Gaps vs. Required Diagnostics (To Inspect / Address)
Auditing `experiments/rram/run_rram.py` and `src/training/rram_trainer.py` revealed three telemetry items that `run_rram.py` does **not** currently write to JSON/CSV automatically:
1. **Per-epoch `min_conductance` / `max_conductance`:** Computed inside `UpdateStepDiagnostics` (`rram_updater.py`), but omitted by `train_one_epoch_rram()` when aggregating epoch averages into `training_history.csv`.
2. **Final conductance distributions, saturation/clipping counts, & reconstruction residual:** `updater.collect_nonideality_diagnostics()` exists on `RRAMWeightUpdater`, and `best.pt`/`last.pt` store full `g_pos`/`g_neg` tensors, **but `run_rram.py` does not automatically export conductance histograms/quantiles, boundary saturation (`G = G_min` / `G = G_max`), pulse distribution percentiles, or `eval` reconstruction metrics to `evaluation_summary.json`**. *(Can be computed directly post-hoc from `best.pt` and `last.pt` without altering training logic, OR optionally wired into `run_rram.py` before running if desired.)*
3. **Process runtime & peak GPU memory:** Not logged inside `evaluation_summary.json`. Process wall-clock runtime will be recorded externally via `Get-Date` alongside `train.log` spans; peak CUDA memory remains unavailable unless logged explicitly.

---

## 6. Known Limitations, Phase C Runtime Finding & Assumptions

1. **Phase C Runtime Investigation (`s42` vs. `s43`/`s44`):**
   - Inspecting epoch-by-epoch `train.log` timestamps confirmed identical Python (`3.12.10`), PyTorch (`2.14.1+cu132`), GPU (`NVIDIA RTX 4000 Ada`), `eval` duration (`0–2 s`), and DataLoader settings (`num_workers=0`, `pin_memory=false`, `bilinear`) across all six Phase C runs.
   - However, both `s42` runs exhibited **bimodal mid-run regime switching**: `canon28_adam_s42` ran at `15–21 s/epoch` for `83` epochs and `4–6 s/epoch` for `15` epochs (Epochs `26–32` and `91–98`), returning to `16–17 s/epoch` on Epochs `99–100`; `canon14_adam_s42` ran at `17–25 s/epoch` for `94` epochs and `5 s/epoch` on `4` late epochs. By contrast, all `s43`/`s44` runs remained consistently in the `4.7–5.7 s/epoch` fast regime.
   - Because CPU clock frequency, OS power plan, thermal throttling, and background host load were not logged, the root host cause cannot be proved retroactively; CUDA warmup is ruled out (`ep 2–90` were slow), and within every regime `14×14` took longer per epoch than `28×28` due to CPU `F.interpolate`.
2. **Device-Data Scope:** Only the `0.48 µm` MoS₂ flake size has digitised P/D curves (`fig4e_mos2_0.48um_pd.csv`, provisional `V_read = 0.1 V`). No experimental P/D curves exist in the primary source for `1.20 µm` or `2.40 µm`.
3. **Unverified Paper Mapping & Training Equations:** SI Note II defers exact weight-to-conductance mapping and update rules to Refs. `6–7`. Thus `differential_symmetric` mapping, `w_max = 0.5`, `lr = 0.5`, `avg_ΔG` pulse normalization, `stochastic` rounding, digital FP32 biases (`map_biases = false`), `Adam` vs `SGD`, and `max_pulses_per_step = 20` are explicit engineering/provisional choices — **not** claimed as exact paper reproduction.
4. **Pulse Scaling Nonlinearity Mismatch:** `n_cont` divides desired `ΔG_branch` by the global linear-average sensitivity `avg_ΔG = 6.1674 µS/pulse`, whereas `RRAMConductanceModel.step()` evolves along local exponential slopes (`α_p = -0.7216`, `α_d = +0.4280`). Near zero weight (`G ≈ G_0`), actual `|ΔW|` slightly exceeds `|ΔW_desired|` (`6.18e-4` vs `6.01e-4` on batch 1), whereas near conductance rails update increments shrink/saturate asymmetrically.
5. **16-State & Bit-Precision Separation:** `num_states = 16` read-time quantization, D2D `σ/μ = 0.35`, `3`-bit input quantization, and `4`-bit kernel quantization remain **disabled** in Phase D and are deferred cleanly to Phase E / ablation studies. Hardware PWM circuits are not modelled.

---

## 7. Proposed Execution Order (Seed 42) & Reproducibility Strategy

Execute **sequentially** on CUDA with fixed `split_seed = 42` (`50,000 / 10,000 / 10,000`) and `--seed 42`, validating each completed run's logs, checkpoints, and outputs before launching the next:

1. **Run D1 — `14×14` Continuous RRAM (`canon14_rram_continuous_s42`):** Lightweight (`2,990` params), establishes continuous nonlinear RRAM trajectory.
2. **Run D2 — `14×14` Discrete Stochastic RRAM (`canon14_rram_discrete_s42`):** Directly isolates integer pulse quantization on `14×14`.
3. **Run D3 — `28×28` Continuous RRAM (`canon28_rram_continuous_s42`):** Larger candidate (`18,740` params), establishes continuous nonlinear RRAM trajectory.
4. **Run D4 — `28×28` Discrete Stochastic RRAM (`canon28_rram_discrete_s42`):** Directly isolates integer pulse quantization on `28×28`.

*(Note: Using explicit `--run-name ..._s42` matches the Phase C naming convention `canon{14,28}_adam_s42`, prevents collision with future multi-seed runs `s43`/`s44`, and ensures all four output directories remain strictly separate.)*

### Reproducibility Safeguards
- Full `78`-test regression suite verified green prior to planning (`16.642 s`).
- None of the four `canon*_rram_*_s42` directories currently exist under `experiments/rram/runs/`, `checkpoints/`, `results/tables/`, or `results/plots/`.
- Recommending committing `PHASE_D_EXPERIMENT_PLAN.md` (if approved) prior to execution so `evaluation_summary.json` records `git.dirty = false` on all four Phase D runs.
- Every run saves `config_snapshot.yaml`, `train.log`, `best.pt`, `last.pt`, `training_history.csv`, `per_class_metrics.csv`, `evaluation_summary.json`, and 3 plots, keeping all large artifacts gitignored per `.gitignore`.
