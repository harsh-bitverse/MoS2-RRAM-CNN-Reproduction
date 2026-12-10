# Phase D Experiment Report: RRAM-Constrained CNN Training (`0.48 µm` MoS₂ Device)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Execution Git Commit:** `15b3deea004920c180563ca6457240b6addcdc46` (`main`, `dirty = false` on all four runs)  
**Hardware & Software:** Windows workstation, Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  

---

## 1. Executive Summary

Phase D executed and validated all four canonical RRAM-constrained CNN experiments (`100` epochs each, `seed = 42`, fixed disjoint `50,000 / 10,000 / 10,000` MNIST splits with `split_seed = 42`) using the differential-pair weight mapping and nonlinear asymmetric conductance model fitted to digitised `0.48 µm` MoS₂ Figure 4e potentiation/depression curves:

- **D1 (`canon14_rram_continuous_s42`, `14×14`, continuous pulses, `2,990` params):** Completed `100` epochs in `2,532.24 s`. Best validation accuracy **`96.70%`** (Epoch `10`); isolated test accuracy **`96.78%`** (`test_loss = 0.104405`, Macro F1 `0.9675`), **`-0.75 pp`** vs. Phase C `canon14_adam_s42` (`97.53%`).
- **D2 (`canon14_rram_discrete_s42`, `14×14`, stochastic integer pulses, `2,990` params):** Completed `100` epochs in `3,112.51 s`. Best validation accuracy **`96.98%`** (Epoch `63`); isolated test accuracy **`96.83%`** (`test_loss = 0.100954`, Macro F1 `0.9680`), **`-0.70 pp`** vs. `canon14_adam_s42` (`+0.05 pp` vs. D1 continuous).
- **D3 (`canon28_rram_continuous_s42`, `28×28`, continuous pulses, `18,740` params):** Completed `100` epochs in `1,676.46 s`. Best validation accuracy **`98.12%`** (Epoch `93`); isolated test accuracy **`98.03%`** (`test_loss = 0.071766`, Macro F1 `0.9802`), **`-0.32 pp`** vs. Phase C `canon28_adam_s42` (`98.35%`).
- **D4 (`canon28_rram_discrete_s42`, `28×28`, stochastic integer pulses, `18,740` params):** Completed `100` epochs in `1,742.22 s`. Best validation accuracy **`97.70%`** (Epoch `91`); isolated test accuracy **`97.67%`** (`test_loss = 0.080077`, Macro F1 `0.9765`), **`-0.68 pp`** vs. `canon28_adam_s42` (`-0.36 pp` vs. D3 continuous).

> **Explicit Scientific Scope & Provenance Distinctions:**
> - **Digitised & fitted device basis:** Conductance data are digitised from **Fig. 4e (`0.48 µm` flake)** using provisional `V_read = 0.1 V`, and the asymmetric exponential update equations (`α_p = -0.7216`, `α_d = +0.4280`, `G_min = 13.8783 µS`, `G_max = 325.3347 µS`) are **fitted** parameters (`parameter_origin = "fitted"`).
> - **Numerical simulation only:** Both continuous and discrete runs are numerical software simulations; no physical crossbar or fabricated MoS₂ hardware CNN demonstration was performed here.
> - **Phase E separation:** Phase D intentionally keeps all Module 7 nonidealities disabled (`quantize_conductance_states = false`, no read-time `16`-state quantization, no D2D `σ/μ = 0.35`, no C2C/read noise/drift/stuck-at faults).
> - **Not an exact paper reproduction:** Differential mapping, `w_max = 0.5`, `lr = 0.5`, `avg_ΔG` normalization, stochastic pulse rounding, digital FP32 biases, `bilinear` resizing, and `zero_one` scaling are calibrated/provisional modelling choices; exact PWM circuits and Refs. `6–7` mapping rules are not claimed.

---

## 2. Pre-Flight Verification

Prior to execution, Stage 1 & Part 2/3 checks verified cleanly:
- **Unit tests:** Full `78`-test suite passed (`Ran 78 tests in 16.642s`, `OK`, `0` failures/skipped).
- **Phase C preservation:** All six Phase C runs (`canon{28,14}_adam_s{42,43,44}`) and both Phase C reports intact.
- **Data & hardware:** CUDA active on `NVIDIA RTX 4000 Ada Generation Laptop GPU`; all four MNIST IDX files verified; disjoint `50,000 / 10,000 / 10,000` splits verified (`split_seed = 42`).
- **Config invariants:** `seed = 42`, `split_seed = 42`, `epochs = 100`, `batch_size = 64`, `w_max = 0.5`, `lr = 0.5`, `max_pulses_per_step = 20`, `quantize_conductance_states = false`, `kernel_quantization_bits = null`, `input_quantization_bits = null`, no active nonidealities, and no pre-existing Phase D output directories.

---

## 3. Git Provenance

- **Plan commit (`Part 1`):** [`PHASE_D_EXPERIMENT_PLAN.md`](PHASE_D_EXPERIMENT_PLAN.md) committed on `main` at **`15b3deea004920c180563ca6457240b6addcdc46`** (`15b3dee`) and pushed to `origin/main` before training.
- **Clean execution invariant:** Every Phase D `evaluation_summary.json` records `provenance.git.commit = "15b3deea004920c180563ca6457240b6addcdc46"` and `provenance.git.dirty = false`.
- **`.gitignore` compliance:** Checkpoints (`*.pt`), logs (`*.log`), `experiments/rram/runs/**`, and `results/**` remain excluded from Git tracking.

---

## 4. One-Batch Pre-Training Diagnostic Results (`seed = 42`, CPU Batch 1)

Executed via `experiments/rram/calibrate_pulse_resolution.py` and step-before/after conductance audit:

| Run Config | `|ΔW_des|` Mean | `n_cont` Mean | Pulses Applied Mean | Cells Changed / Synapses NZ | `|ΔW_act|` Mean | Before `G` Range (µS) | After `G` Range (µS) | Param vs `W_rec` Max Err | Loss Before → After |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| `canonical_rram_14_continuous` | `6.01e-4` | `0.0303` | `0.030336` | `4,414 / 5,890` (`74.94%`) | `6.18e-4` | `[112.8704, 226.3426]` | `[112.6881, 226.5989]` | `0.00e+00` | `2.311586 → 2.295144` (`-0.016441`) |
| `canonical_rram_14_discrete` | `6.01e-4` | `0.0303` | `0.021053` | `124 / 5,890` (`2.11%`) | `4.30e-4` | `[112.8704, 226.3426]` | `[112.8704, 226.3426]` | `0.00e+00` | `2.311586 → 2.297957` (`-0.013629`) |
| `canonical_rram_28_continuous` | `5.54e-4` | `0.0280` | `0.027976` | `31,372 / 37,390` (`83.91%`) | `5.70e-4` | `[112.7658, 226.4472]` | `[112.0924, 227.5623]` | `0.00e+00` | `2.301925 → 2.260468` (`-0.041456`) |
| `canonical_rram_28_discrete` | `5.54e-4` | `0.0280` | `0.024926` | `932 / 37,390` (`2.49%`) | `5.09e-4` | `[112.7658, 226.4472]` | `[112.7658, 226.4472]` | `0.00e+00` | `2.301925 → 2.263389` (`-0.038536`) |

- **Polarity audit note:** Direction polarity was `100%` exact on `14×14` continuous, `14×14` discrete, and `28×28` discrete. On `canon28` continuous batch 1, `3 / 18,695` (`0.016%`) weights in `fc1.weight` with tiny updates `|ΔW_des| ∈ [1.08e-9, 4.96e-8]` (`n_cont ≤ 2.5e-6`) exhibited `1–2 ULP` IEEE-754 `float32` roundoff (`±1.53e-5 µS` at `~170 µS`) inside `exp/log`; this is numerical precision floor rather than a polarity defect, and never affects integer pulses (`~6.17 µS`).

---

## 5. Exact Experiment Configurations

All four runs inherit `base.yaml`, `mnist.yaml`, `model_cnn.yaml`, and `device_mos2.yaml`:
- **Architectures:** `14×14` (`bilinear`, `flatten_dim = 80`, `2,990` total = `2,945` mapped weights + `45` digital biases) vs. `28×28` (native, `flatten_dim = 605`, `18,740` total = `18,695` mapped weights + `45` digital biases).
- **Device & mapping:** `0.48 µm` fitted model (`g_min = 13.8783 µS`, `g_max = 325.3347 µS`, `α_p = -0.7216`, `α_d = +0.4280`, `N_p = 50`, `N_d = 51`), `differential_symmetric` with `w_max = 0.5` (`G_0 = 169.6065 µS`, `γ = 622.9128 µS`).
- **Update & schedule:** `learning_rate = 0.5`, `max_pulses_per_step = 20`, `map_biases = false` (FP32 `SGD(lr=0.5)` on biases), `quantize_conductance_states = false`, `CrossEntropyLoss`, `batch_size = 64`, `100` epochs, `selection_metric = val_accuracy`, `seed = 42`, `split_seed = 42`. *(Note: `rram_mapping.num_states = 16` is echoed in metadata, but state quantization is inactive throughout Phase D.)*

---

## 6. Consolidated Phase D Results (`seed = 42`, `10,000` Isolated Test Samples)

| Run Name | Arch | Pulse Mode | Params (`Mapped/Bias`) | Best Ep | Best Val Acc | Min Val Loss (Ep) | Ep 100 Train / Val Acc | Ep 100 Val Loss | Test Acc (`best.pt`) | Test Errors (`/10k`) | Test Loss | Macro F1 | Wtd F1 | Proc Runtime (s) | Log Span (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `canon14_rram_continuous_s42` | `14×14` | `continuous` | `2,945 / 45` | `10` | `96.70%` | `0.1140` (`10`) | `95.17% / 93.86%` | `0.1971` | **`96.78%`** | `322` | `0.104405` | `0.9675` | `0.9678` | `2,532.24` | `2,524` |
| `canon14_rram_discrete_s42` | `14×14` | `stochastic` | `2,945 / 45` | `63` | `96.98%` | `0.1006` (`67`) | `91.73% / 92.17%` | `0.2536` | **`96.83%`** | `317` | `0.100954` | `0.9680` | `0.9683` | `3,112.51` | `3,101` |
| `canon28_rram_continuous_s42` | `28×28` | `continuous` | `18,695 / 45` | `93` | `98.12%` | `0.0717` (`45`) | `99.06% / 97.68%` | `0.0884` | **`98.03%`** | `197` | `0.071766` | `0.9802` | `0.9803` | `1,676.46` | `1,667` |
| `canon28_rram_discrete_s42` | `28×28` | `stochastic` | `18,695 / 45` | `91` | `97.70%` | `0.0804` (`85`) | `98.12% / 96.74%` | `0.1170` | **`97.67%`** | `233` | `0.080077` | `0.9765` | `0.9767` | `1,742.22` | `1,725` |

---

## 7. Continuous vs. Discrete RRAM Comparison

- **Divergent discretization response by capacity (`14×14` vs. `28×28`):**
  - On **`28×28` (`18,740` params)**, switching from `continuous` (`D3`) to `stochastic` integer pulses (`D4`) reduces test accuracy by **`-0.36 pp`** (`98.03% → 97.67%`, `+36` errors) and increases test cross-entropy by `+0.008311` (`0.071766 → 0.080077`), while reducing per-step updated synapse fraction from `44.47%` (mean across 100 epochs) to **`2.11%`** (`mean_pulses` rises slightly from `0.0181` to `0.0224` because noisy updates require persistent corrective steps).
  - On **`14×14` (`2,990` params)**, `discrete` (`D2`) matches/marginally exceeds `continuous` (`D1`) at its peak checkpoint (**`96.83%`** at Epoch `63` vs. **`96.78%`** at Epoch `10`, **`+0.05 pp`**, `test_loss = 0.100954` vs. `0.104405`). Observation of `training_history.csv` and `best.pt` shows why: `D1` updates `92.5%–99.7%` of weights every batch at `lr = 0.5`, driving median conductances into the `[265, 325.3] µS` upper regime by Epoch `10` and triggering an abrupt drop in `nz` from `99.7% → 82.0%` at Epoch `23`; `D2`'s stochastic `~13.9%` update sparsity slows saturation until after Epoch `63`, though both eventually suffer severe late-epoch instability.

---

## 8. Comparison Against Phase C Ideal Baselines

| Comparison | Ideal Baseline (`Phase C s42`) | Phase C 3-Seed Mean ± SD (`ddof=1`) | Continuous RRAM (`D1 / D3`) | Discrete RRAM (`D2 / D4`) | Delta (`Cont − Ideal s42`) | Delta (`Disc − Ideal s42`) |
|---|---|---|---|---|---|---|
| **`14×14` Test Acc** | `97.53%` | `97.79% ± 0.28%` | `96.78%` | `96.83%` | `-0.75 pp` | `-0.70 pp` |
| **`14×14` Test Loss** | `0.089842` | `0.078057 ± 0.011500` | `0.104405` | `0.100954` | `+0.014563` | `+0.011112` |
| **`28×28` Test Acc** | `98.35%` | `98.39% ± 0.05%` | **`98.03%`** | **`97.67%`** | **`-0.32 pp`** | **`-0.68 pp`** |
| **`28×28` Test Loss** | `0.115504` | `0.087515 ± 0.032268` | `0.071766` | `0.080077` | **`-0.043738`** | **`-0.035427`** |

- **Key takeaways:**
  1. Moving from ideal FP32 Adam (`lr = 0.001`) to bounded nonlinear continuous RRAM (`w_max = 0.5, lr = 0.5`) preserves high MNIST performance on `28×28` (`98.03%`, only `-0.32 pp` below `canon28_adam_s42`), and **`w_max = 0.5` bounds actually reduce `28×28` test cross-entropy (`0.0718 / 0.0801` vs. `0.1155` in C1_s42)** by preventing unconstrained late-epoch logit growth.
  2. Notice `Phase C` used `Adam (lr = 0.001)` while `Phase D` uses first-order SGD-style pulse scaling (`lr = 0.5`); thus `Phase C → Continuous RRAM` reflects both optimizer change (`Adam → SGD(lr=0.5)`) and RRAM bounds/nonlinearity, whereas `Continuous → Discrete RRAM` strictly isolates pulse quantization.
  3. Consistent with Phase C, **`28×28` outperforms `14×14` in both RRAM modes** (`+1.25 pp` in continuous mode `D3 − D1`; `+0.84 pp` in discrete mode `D4 − D2`), showing substantially higher resilience to `|w| ≤ 0.5` bounds and pulse noise.

---

## 9. Training Convergence & Stability Analysis

- **Observed validation volatility (`training_history.csv`):**
  - All four Phase D runs exhibit periodic single-epoch validation loss/accuracy spikes consistent with `lr = 0.5` first-order stepping without momentum or learning-rate decay (`Ep 51–100 val_acc` span: **`67.56%–96.08%`** in `D1`, **`34.47%–96.98%`** in `D2`, **`87.46%–98.12%`** in `D3`, **`74.52%–97.70%`** in `D4`).
- **Two capacity-dependent regimes in `14×14`:**
  - **`D1` (`14×14` continuous):** Climbs smoothly to `best_ep = 10` (`96.70%` val), peaks on train accuracy at Epoch `22` (`96.12%`, `nz = 99.7%`), and suffers an abrupt regime drop at **Epoch `23`** (`train_acc: 96.12% → 93.57%`, `nz: 99.7% → 83.2%`, stabilizing at `nz = 82.0%` through Epoch `100`). Look closely: `1 − 0.820 = 0.180`, and in `14×14` (`2,945` mapped params), `conv1.weight` (`245` params, `8.3%`) or dead hidden ReLU rows (`~18%` of `fc1/fc2` weights) receive zero gradients when a filter/neuron stops activating on training samples or saturates.
  - **`D2` (`14×14` discrete):** Remains stable through Epoch `67` (`min val_loss = 0.1006`; `best_ep = 63` `val_acc = 96.98%`), then breaks downward after Epoch `68` into a noisy plateau (`train_acc ~ 91.6–92.1%`, `val_acc = 34.47%` at Ep `89`, `92.17%` at Ep `100`).
- **Stability on `28×28` (`D3`, `D4`):** Neither `D3` nor `D4` suffers permanent training collapse (`D3` Epoch `100`: `train_acc = 99.06%`, `val_acc = 97.68%`; `D4` Epoch `100`: `train_acc = 98.12%`, `val_acc = 96.74%`), reaching their best validation checkpoints late (`Ep 93` and `Ep 91`).

---

## 10. Pulse & Conductance Diagnostics

### A. Epoch-Averaged Update & Pulse Telemetry (`training_history.csv`)

| Run | Ep 1 / Best / Ep 100 `|ΔW_des|` | Ep 1 / Best / Ep 100 `|ΔW_act|` | 100-Ep Mean `Pulses/Step` `[min, max]` | Ep 1 / Best / Ep 100 `NZ Frac (%)` | 100-Ep Mean `NZ Frac (%)` |
|---|---|---|---|---|---|
| `D1` (`14c`) | `3.99e-3 / 2.97e-3 / 3.15e-3` | `4.13e-3 / 3.16e-3 / 3.33e-3` | `0.1607` `[0.1478, 0.2016]` | `92.49 / 96.72 / 82.02` | `85.42%` |
| `D2` (`14d`) | `4.02e-3 / 2.85e-3 / 3.19e-3` | `4.10e-3 / 2.92e-3 / 3.20e-3` | `0.1521` `[0.1363, 0.2032]` | `18.08 / 13.54 / 13.87` | `13.88%` |
| `D3` (`28c`) | `8.80e-4 / 2.90e-4 / 2.80e-4` | `9.20e-4 / 3.10e-4 / 3.00e-4` | `0.0181` `[0.0138, 0.0445]` | `43.39 / 50.13 / 50.06` | `44.47%` |
| `D4` (`28d`) | `8.90e-4 / 4.10e-4 / 4.20e-4` | `9.20e-4 / 4.30e-4 / 4.40e-4` | `0.0224` `[0.0198, 0.0447]` | `3.98 / 1.97 / 2.00` | `2.11%` |

*(Provenance limitation: `training_history.csv` saves epoch-averaged batch means of `mean_pulses_applied` and `nonzero_pulse_fraction`; per-synapse integer pulse percentiles across minibatches and intermediate-epoch `min/max_conductance` were not saved by `run_rram.py` and therefore are not fabricated.)*

### B. Post-Hoc Conductance Distributions (`best.pt` vs. `last.pt`, Unmodified Checkpoints)

| Run (`ckpt` @ Epoch) | `G⁺` Min / Max / Mean / SD (µS) | `G⁻` Min / Max / Mean / SD (µS) | `G⁺` Quantiles `q5/q25/q50/q75/q95` | 5-Bin `G` Histogram `[13.9–75, 75–135, 135–200, 200–265, 265–325.3]` | `W_eff` Mean / SD | Recon RMSE / Max Err |
|---|---|---|---|---|---|---|
| `D1 best` (`ep=10`) | `13.88 / 325.33 / 230.76 / 121.14` | `13.88 / 325.33 / 236.94 / 118.66` | `[14.8, 134.4, 312.2, 321.4, 325.2]` | `[1171, 235, 445, 308, 3731]` (`5,890`) | `-0.0099 / 0.3253` | `1.66e-8 / 2.98e-8` |
| `D1 last` (`ep=100`) | `13.88 / 325.33 / 231.38 / 131.26` | `13.88 / 325.33 / 242.78 / 127.45` | `[14.1, 28.9, 312.9, 321.1, 325.3]` | `[1487, 52, 62, 80, 4209]` (`5,890`) | `-0.0183 / 0.3445` | `1.63e-8 / 2.98e-8` |
| `D2 best` (`ep=63`) | `13.88 / 325.33 / 204.42 / 121.19` | `13.88 / 325.33 / 218.60 / 116.65` | `[16.4, 51.1, 270.0, 307.4, 325.3]` | `[1544, 241, 251, 646, 3208]` (`5,890`) | `-0.0228 / 0.3364` | `1.69e-8 / 2.98e-8` |
| `D2 last` (`ep=100`) | `13.88 / 325.33 / 192.85 / 123.21` | `13.88 / 325.33 / 221.67 / 118.16` | `[13.9, 39.0, 247.0, 304.7, 325.3]` | `[1619, 246, 342, 629, 3054]` (`5,890`) | `-0.0463 / 0.3443` | `1.67e-8 / 2.98e-8` |
| `D3 best` (`ep=93`) | `13.88 / 325.33 / 207.56 / 92.97` | `13.88 / 325.33 / 216.51 / 89.83` | `[16.7, 161.9, 176.9, 316.4, 324.7]` | `[3161, 861, 18272, 1443, 13653]` (`37,390`) | `-0.0144 / 0.2137` | `1.11e-8 / 2.98e-8` |
| `D3 last` (`ep=100`) | `13.88 / 325.33 / 207.87 / 93.67` | `13.88 / 325.33 / 217.01 / 90.53` | `[16.2, 161.9, 176.9, 316.8, 324.6]` | `[3213, 841, 18143, 1370, 13823]` (`37,390`) | `-0.0147 / 0.2153` | `1.13e-8 / 2.98e-8` |
| `D4 best` (`ep=91`) | `13.88 / 325.33 / 186.37 / 85.89` | `13.88 / 325.33 / 197.13 / 83.06` | `[22.3, 156.6, 172.9, 264.4, 319.0]` | `[4374, 1457, 18558, 3192, 9809]` (`37,390`) | `-0.0173 / 0.2332` | `1.21e-8 / 2.98e-8` |
| `D4 last` (`ep=100`) | `13.88 / 325.33 / 186.40 / 85.55` | `13.88 / 325.33 / 196.77 / 83.20` | `[22.5, 156.6, 172.9, 264.0, 322.5]` | `[4428, 1444, 18437, 3324, 9757]` (`37,390`) | `-0.0167 / 0.2328` | `1.20e-8 / 2.98e-8` |

- **Physical conductance phenomenon observed (common-mode upward drift):** Across all four runs, **both** `mean(G⁺)` and `mean(G⁻)` climb well above `G_0 = 169.61 µS` (reaching `231.4 / 242.8 µS` in `D1 last.pt`), while `48.5%–71.5%` of `14×14` cells and `26.1%–37.0%` of `28×28` cells accumulate in `[265, 325.33] µS`. This directly reflects the asymmetric fitted MoS₂ nonlinearity (`α_p = -0.7216 < 0`, where potentiation steps accelerate exponentially as `G → G_max`, whereas depression `α_d = +0.4280` has its steepest drop near `G_max`): equal push-pull pulse counts produce a net upward common-mode drift of `(G⁺, G⁻)` toward the high-conductance LRS rail even when `W_eff` stays centered near `0`.

---

## 11. Saturation, Clipping & Layer-Wise Analysis (`best.pt` vs. `last.pt`)

| Run (`ckpt`) | Cells at `G_min` (`≤13.8784`) | Cells at `G_max` (`≥325.3346`) | Both Rails (`both_Gmax` / `both_Gmin`) | Weights Saturated (`\|W_eff\| ≥ 0.5`) | `conv1` `\|W\|≥0.5` | `fc1` `\|W\|≥0.5` | `fc2` `\|W\|≥0.5` | Digital Biases Range (`n=45`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `D1 best` (`ep=10`) | `1.41%` | `3.75%` | `0.00% / 0.00%` | `3.33%` | `6.53%` | `2.71%` | `5.67%` | `[-0.8854, +2.0404]` |
| `D1 last` (`ep=100`) | `3.67%` | `10.39%` | `0.00% / 0.00%` | `7.64%` | `13.88%` | `6.71%` | `10.00%` | `[-2.0005, +2.7045]` |
| `D2 best` (`ep=63`) | `3.87%` | `8.64%` | `0.00% / 0.00%` | `7.78%` | `8.16%` | `7.17%` | `12.33%` | `[-1.5933, +2.1923]` |
| `D2 last` (`ep=100`) | `6.55%` | **`14.45%`** | `0.00% / 0.00%` | **`13.11%`** | **`22.45%`** | `12.25%` | `12.33%` | `[-2.6000, +2.3747]` |
| `D3 best` (`ep=93`) | `0.37%` | `1.35%` | `0.00% / 0.00%` | `1.10%` | `4.08%` | `0.95%` | `7.67%` | `[-2.3721, +2.3773]` |
| `D3 last` (`ep=100`) | `0.38%` | `1.39%` | `0.00% / 0.00%` | `1.25%` | `3.67%` | `1.11%` | `8.00%` | `[-2.4016, +2.5064]` |
| `D4 best` (`ep=91`) | `1.67%` | `4.13%` | `0.00% / 0.00%` | `3.34%` | `5.31%` | `3.20%` | `10.33%` | `[-3.9131, +3.3531]` |
| `D4 last` (`ep=100`) | `1.60%` | `3.98%` | `0.00% / 0.00%` | `3.22%` | `6.53%` | `3.05%` | `11.00%` | `[-3.9290, +3.3945]` |

- **Findings:**
  1. Conductance bounds `[13.8783, 325.3347] µS` and weight limits `[-0.5, +0.5]` held strictly in every checkpoint (`recon rmse ≤ 1.69e-8`, `max ≤ 2.98e-8`).
  2. `28×28` exhibits **`~3–6×` lower weight saturation** than `14×14` (`1.10%–3.34%` vs. `3.33%–13.11%`) because `fc1.weight` (`18,150` parameters) distributes feature representation with `W_eff std = 0.21–0.23` vs. `0.33–0.34` in `14×14`.
  3. In `D2 last.pt`, `22.45%` of `conv1.weight` hits `|W_eff| = 0.5` (`25.10%` of cells pinned at `G_max`), explaining `D2`'s late-epoch degradation (`train_acc = 91.73%`), while unmapped FP32 biases also drift significantly (`[-3.93, +3.39]` in `D4`).

---

## 12. Per-Class Performance & Confusion Matrix Analysis

### Per-Class Test Accuracy (%) (`10,000` Test Samples)

| Digit | `C2` (`14×14` Adam) | `D1` (`14×14` Cont) | `D2` (`14×14` Disc) | `C1` (`28×28` Adam) | `D3` (`28×28` Cont) | `D4` (`28×28` Disc) |
|---|---:|---:|---:|---:|---:|---:|
| `0` | `98.57` | `99.18` | `98.67` | `98.88` | `98.98` | `98.67` |
| `1` | `97.27` | `98.24` | `98.94` | `99.30` | `98.85` | `99.21` |
| `2` | `98.16` | `96.61` | `97.58` | `97.87` | `97.67` | `98.06` |
| `3` | `97.33` | `96.14` | `97.82` | `98.42` | `97.82` | `97.92` |
| `4` | `98.07` | `96.84` | `97.66` | `98.47` | `98.47` | `97.25` |
| `5` | `97.76` | `96.08` | `95.96` | `98.21` | `98.54` | `96.41` |
| `6` | `98.02` | `96.66` | `96.14` | `98.43` | `98.23` | `98.02` |
| `7` | `97.57` | `96.69` | `96.21` | `98.54` | `97.08` | `97.37` |
| `8` | `96.00` | `95.48` | `96.10` | `97.74` | `96.82` | `96.82` |
| `9` | `96.63` | `95.64` | **`92.86`** | `97.52` | `97.82` | `96.63` |

- **Top confusion matrix error pairs:**
  - `D1` (`322` errors): `3→5` (`19`), `4→9` (`18`), `9→5` (`15`), `7→2` (`15`), `5→3` (`13`), `8→9` (`12`).
  - `D2` (`317` errors): `5→3` (`21`), `9→4` (`20`), `8→3` (`19`), `9→8` (`16`), `7→2` (`16`), `9→7` (`13`) — note digit `9` drops sharply to `92.86%` recall (`F1 = 0.9522`) across multiple confusions (`9→4`, `9→8`, `9→7`).
  - `D3` (`197` errors): `7→2` (`11`), `3→5` (`9`), `8→9` (`8`), `8→0` (`6`), `3→8` (`6`), `2→8` (`6`) — every class stays `≥ 96.82%`.
  - `D4` (`233` errors): `5→3` (`14`), `4→9` (`9`), `9→7` (`8`), `3→5` (`8`), `8→7` (`7`), `7→2` (`7`) — `5` drops from `98.54%` (`D3`) to `96.41%`.

---

## 13. Runtime & Hardware Observations

- **Measured runtimes:**
  - `D1` (`14×14` cont): `2,532.24 s` (`log_train = 2,523 s`, `ep2..100` median `21.0 s`, mean `24.63 s`, max `45.0 s`).
  - `D2` (`14×14` disc): `3,112.51 s` (`log_train = 3,100 s`, `ep2..100` median `33.0 s`, mean `30.92 s`, max `37.0 s`).
  - `D3` (`28×28` cont): `1,676.46 s` (`log_train = 1,667 s`, `ep2..100` median `17.0 s`, mean `16.64 s`, max `18.0 s`).
  - `D4` (`28×28` disc): `1,742.22 s` (`log_train = 1,724 s`, `ep2..100` median `17.0 s`, mean `17.21 s`, max `57.0 s`).
- **Peak GPU memory:** Unavailable (not logged by `run_rram.py`).
- **Interpretation:** Consistent with Phase C, `14×14` runs took `~51–79%` longer than `28×28` runs despite `6.27×` fewer parameters because `MNISTPreprocessor` runs CPU `F.interpolate(..., mode="bilinear")` per sample (`num_workers = 0`). Compared to Phase C `s43/s44` `28×28` runs (`~485 s`), RRAM runs (`~1,676–1,742 s`) are `~3.5×` slower due to per-batch differential pulse math (`log`/`exp`/indexing in `RRAMConductanceModel.step()` and `RRAMWeightUpdater.step()`).

---

## 14. Reproducibility & Artifact Audit

Verified across all four runs via read-only inspection:
- Every `results/tables/<run>/evaluation_summary.json` is byte-identical to `experiments/rram/runs/<run>/evaluation_summary.json` and records `git = 15b3dee`, `dirty = false`, `seed = 42`, `split_seed = 42`, and `50,000 / 10,000 / 10,000` disjoint splits.
- All `8` checkpoints (`best.pt` and `last.pt` across `D1–D4`) load cleanly, preserve `model_state_dict`, `rram_state_dict` (`g_pos`, `g_neg`, pulse `_generator`, `bias_optimizer`), `history` (`100` epochs), and `rng_state`, and verify exact agreement (`epoch == best_epoch`, reconstruction RMSE `≤ 1.69e-8`).
- All `12` PNG plots (`loss_curve.png`, `accuracy_curve.png`, `confusion_matrix.png`) and `4` `per_class_metrics.csv` files were generated and representative plots visually inspected.

---

## 15. Scientific Limitations

1. Only the **`0.48 µm`** MoS₂ flake size has digitised P/D curves (`fig4e_mos2_0.48um_pd.csv`); no experimental P/D curves exist in the source paper/SI for `1.20 µm` or `2.40 µm`.
2. Conductance curves use a provisional `V_read = 0.1 V`; model parameters (`G_min`, `G_max`, `α_p`, `α_d`) are **fitted**, not raw device measurements.
3. Exact paper mapping rules, PWM circuitry, and pulse training hyperparameters are deferred to external Refs. `6–7`; therefore neither `D2` (`96.83%`) nor `D4` (`97.67%`) is claimed as an exact reproduction of the paper's `98.02%` RRAM CNN accuracy.
4. No physical hardware crossbar demonstration was executed; all Phase D runs are numerical simulations without Phase E nonidealities.
5. Single-seed (`seed = 42`) execution in Phase D establishes deterministic point comparisons rather than multi-seed dispersion.

---

## 16. Deviations, Telemetry Gaps & Unresolved Questions

1. **No deviations from approved canonical configs:** Zero code or YAML edits were made during Stage 2.
2. **Runner telemetry omissions (non-blocking, documented without modifying `run_rram.py`):** Per-synapse integer pulse percentiles and intermediate-epoch conductance `min/max` trends are not logged in `training_history.csv`; exact best-epoch and final-epoch conductance statistics were recovered from `best.pt`/`last.pt` instead. Peak CUDA memory remains unlogged.
3. **`14×14` vs. `28×28` discrepancy:** Remains empirically interesting — `28×28` reaches `98.03%` (continuous) / `97.67%` (discrete) without late collapse, whereas `14×14` saturates faster under `w_max = 0.5, lr = 0.5`. External Refs. `6–7` remain uninspected for settling the source topology discrepancy.
4. **Metadata `num_states = 16` note:** `evaluation_summary.json` records `num_states: 16` from `rram_mapping.num_states`, even though `quantize_conductance_states = false` and Module 7 read-time quantization was disabled throughout Phase D.

---

## 17. Recommendation for Phase E

Both architectures (`28×28` as the stable higher-capacity candidate `canon28_rram_discrete_s42` at `97.67%` and `14×14` at `96.83%`) completed clean, well-diagnosed Phase D baselines and are ready for **Phase E (Nonidealities Ablations)** upon your explicit approval:

1. Prioritize **`canonical_nonidealities_28.yaml`** (`28×28` discrete stochastic RRAM, which showed stable convergence and low `3.22–3.34%` baseline weight saturation) to cleanly separate the effects of **read-time `16`-state quantization** (`SI Note II`), **`σ/μ = 0.35` D2D variability** (`SI Note II` worst-case setting), and exploratory C2C/read-noise/drift/stuck-at mechanisms from the late-epoch `conv1` saturation already present in `14×14` (`D2`).
2. *(Optional pre-Phase-E check)* Keep `Phase D` hyperparameters (`lr = 0.5, w_max = 0.5`) fixed in Phase E so nonideality degradations remain strictly comparable to `D4` (`97.67%`).

**Stopped after Phase D completion and documentation — awaiting approval before Phase E.**
