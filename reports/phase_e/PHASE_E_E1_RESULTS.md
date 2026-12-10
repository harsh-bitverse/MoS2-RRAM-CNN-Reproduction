# Phase E — Batch E1 Results: Paper/SI Nonideality Settings (`28×28`, `0.48 µm` MoS₂ RRAM)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Execution Git Commit:** `30e57659b7b052001c92fc0187d7e9e8da46e79e` (`main`, `dirty = false` on all four scenarios)  
**Configuration:** [`configs/phase_e_nonidealities_28.yaml`](../../configs/phase_e_nonidealities_28.yaml) (`--seed 42 --run-name canon28_nonid_e1_s42`)  
**Hardware & Software:** Windows workstation, Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  

---

## 1. Executive Summary (Batch E1)

Batch E1 executed all four sequential `100`-epoch **nonideality-aware training** scenarios for the Paper/SI-reported simulation settings (`28×28 → 605 → 30 → 10`, `18,740` params, `50,000 / 10,000 / 10,000` disjoint splits, `seed = 42`, `split_seed = 42`, stochastic integer pulses, `w_max = 0.5`, `lr = 0.5`):

1. **`ideal_rram_reference` (control):** Best val `97.70%` (Ep `91`), Ep `100` val `96.74%`, isolated test **`97.67%`** (`test_loss = 0.080077`, Macro F1 `0.9765`). **Bit-for-bit identical** stored `g_pos` to Phase D4 (`canon28_rram_discrete_s42`).
2. **`finite_states_16` (SI Note II `16` read-time states):** Best val `97.62%` (Ep `99`), Ep `100` val `97.20%`, isolated test **`97.69%`** (`+0.02 pp` vs. ideal RRAM, `test_loss = 0.085893`, `quant_rmse = 5.8082 µS`, `w_rmse = 0.015159`).
3. **`d2d_variability_si_0_35` (SI Note II worst-case `σ/μ = 0.35`, static fixed mask):** Best val `97.99%` (Ep `50`), Ep `100` val `96.96%`, isolated test **`98.05%`** (`+0.38 pp` vs. ideal RRAM, `test_loss = 0.067654`).
4. **`si_16states_plus_d2d` (`16` states + `σ/μ = 0.35` combined):** Best val `98.09%` (Ep `48`), Ep `100` val `96.31%`, isolated test **`98.12%`** (`+0.45 pp` vs. ideal RRAM, `test_loss = 0.068013`, `quant_rmse = 5.7822 µS`, `w_rmse = 0.014246`).

> **Critical Scientific Scope & Interpretation Notice:**
> - **Nonideality-aware training, NOT inference-only degradation:** `run_nonidealities.py` trains from Epoch `1` to `100` with `16`-state read quantization and static D2D scaling active during every forward pass. The slight accuracy gains under static D2D on single seed `42` reflect faster Epoch-`1` symmetry breaking and closed-loop adaptation around a fixed cell-gain mask — **they do not mean unadapted inference arrays gain accuracy under D2D variation**.
> - **Single seed (`N = 1`, `seed = 42`):** No statistical significance is claimed from single-seed comparisons.
> - **Exploratory & Phase E-E2/E3 separation:** C2C variability, read noise, conductance drift, and stuck-at faults remain disabled in Batch E1. No physical hardware CNN or PWM emulation is claimed, and only the `0.48 µm` MoS₂ device has digitised/fitted Fig. 4e P/D curves (`V_read = 0.1 V` provisional).

---

## 2. Batch E1 Configuration & Safeguards Verified

- **Shared settings (`configs/phase_e_nonidealities_28.yaml`):** `image_size = 28`, `normalization = zero_one`, `split_seed = 42` (`50,000 / 10,000 / 10,000`), `w_max = 0.5`, `lr = 0.5`, `pulse_quantization = stochastic`, `max_pulses_per_step = 20`, `quantize_conductance_states = false`, `map_biases = false`, `epochs = 100`, `batch_size = 64`.
- **Derived mechanism seeds (`seed = 42`):** `d2d_variability = 1042`, `c2c_variability = 2042`, `read_noise = 3042`, `stuck_at_faults = 4042` (`dirty = false`, commit `30e5765`).
- **Pre-training safeguards verified:** Fresh model/conductance initialization per scenario, stored `g_pos`/`g_neg` never mutated by `prepare_forward_weights()`, static D2D masks constant across all `100` epochs (`d2d_scale` `mean = 1.0004`, `std = 0.3514`, `max = 2.3636`, `0.23%` clipped at `0.0`).

---

## 3. Consolidated Batch E1 Results (`10,000` Isolated Test Samples)

| Scenario | Enabled Mechanisms (Params / Seed) | Best Ep | Best Val Acc | Ep `100` Train / Val Acc | Min Val Loss (Ep) | Test Acc (`best.pt`) | Test Loss | Macro F1 | Wtd F1 | Runtime (s) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `ideal_rram_reference` | None (`D4` control) | `91` | `97.70%` | `98.12% / 96.74%` | `0.0804` (`85`) | **`97.67%`** | `0.080077` | `0.9765` | `0.9767` | `1,709.59` |
| `finite_states_16` | `state_quantization` (`16` read-time states) | `99` | `97.62%` | `98.30% / 97.20%` | `0.0911` (`64`) | **`97.69%`** | `0.085893` | `0.9768` | `0.9769` | `2,628.74` |
| `d2d_variability_si_0_35` | `d2d_variability` (`σ/μ=0.35`, `seed=1042`) | `50` | `97.99%` | `98.99% / 96.96%` | `0.0741` (`71`) | **`98.05%`** | `0.067654` | `0.9804` | `0.9805` | `2,356.14` |
| `si_16states_plus_d2d` | `state_quantization` (`16`) + `d2d` (`0.35`, `1042`) | `48` | `98.09%` | `99.03% / 96.31%` | `0.0694` (`78`) | **`98.12%`** | `0.068013` | `0.9810` | `0.9812` | `3,325.31` |

*(Total external suite wall-clock runtime measured via PowerShell `Get-Date`: `10,027.44 s` vs. `10,019.78 s` sum of per-scenario timers. Peak GPU memory is unavailable as it is not logged by `run_nonidealities.py`.)*

---

## 4. Scientific Comparisons vs. Phase D4 & Phase C (`28×28`, `seed = 42`)

| Reference | Test Acc | Test Loss | Δ Acc vs. E1 (`ideal / 16s / d2d / 16s+d2d`) | Interpretation Notes |
|---|---:|---:|---|---|
| **E1 `ideal_rram_reference`** | `97.67%` | `0.080077` | `0.00 / +0.02 / +0.38 / +0.45 pp` | In-suite clean RRAM discrete control |
| **Phase D4 (`canon28_rram_discrete_s42`)** | `97.67%` | `0.080077` | `0.00 / +0.02 / +0.38 / +0.45 pp` | Exact bit-for-bit `g_pos` parity verified |
| **Phase D3 (`canon28_rram_continuous_s42`)** | `98.03%` | `0.071766` | `-0.36 / -0.34 / +0.02 / +0.09 pp` | Continuous RRAM reference (no pulse quantization) |
| **Phase C1 (`canon28_adam_s42`)** | `98.35%` | `0.115504` | `-0.68 / -0.66 / -0.30 / -0.23 pp` | Ideal FP32 `Adam (lr=0.001)` baseline (3-seed `98.39% ± 0.05%`) |

### Trajectory & Physical Mechanism Observations
1. **Why `finite_states_16` preserves accuracy (`97.69%` vs. `97.67%`):** Because stored `g_pos / g_neg` accumulate sub-bin stochastic pulses continuously while only forward readout snaps to the `16`-level uniform grid (`step = 20.7638 µS`, `quant_rmse = 5.8082 µS`, `effective_weight_rmse = 0.015159`), single-pulse learning signals are never erased, and test accuracy differs from ideal RRAM by only `+0.02 pp` (`231` vs. `233` errors).
2. **Why `d2d_variability_si_0_35` (`98.05%`) & `si_16states_plus_d2d` (`98.12%`) accelerate early convergence and surpass `ideal_rram_reference` (`97.67%`):**
   - Look at **Epoch `1`**: `ideal_rram_reference` starts at `85.93% train / 88.75% val`, whereas `d2d_variability_si_0_35` reaches `89.84% / 93.57%` and `si_16states_plus_d2d` reaches `90.68% / 93.41%` on Epoch `1`!
   - *Physical mechanism observed in checkpoints:* At initialization (`G_0 = 169.61 µS`), multiplying `G⁺` and `G⁻` independently by static `N(1, 0.35²)` breaks zero-weight symmetry across differential pairs and widens effective weight dispersion (`W_eff(fwd) std = 0.2648–0.2701` at `best.pt` vs. `0.2332` in ideal RRAM), while high-gain cells (`s_i > 1`, up to `2.36×`) produce larger effective weight increments per pulse (`mean_nz = 2.26%` vs. `2.11%`). Across `48–50` epochs of closed-loop training, the optimizer adapts around the fixed D2D mask and achieves lower test cross-entropy (`0.0677–0.0680` vs. `0.0801`) than the unperturbed discrete run.
   - *Caveat:* This reflects single-seed (`42`) **D2D-aware retraining**, not immunity to uncompensated D2D variation applied post-hoc at inference.

---

## 5. Conductance, Quantization & Saturation Diagnostics (`best.pt` vs. `last.pt`)

| Scenario (`ckpt` @ Ep) | `G⁺` Mean ± SD (µS) | `G⁻` Mean ± SD (µS) | `at_Gmin` / `at_Gmax` | `\|W_nom\| ≥ 0.5` | `W_eff(fwd)` SD | `quant_rmse` (µS) | `w_rmse` (`max_w_err`) | Mean `Pulses/Step` (`NZ %`) |
|---|---|---|---|---|---|---|---|---|
| `ideal` `best` (`91`) | `186.37 ± 85.89` | `197.13 ± 83.06` | `1.67% / 4.13%` | `3.34%` | `0.2332` | `0.0000` | `0.000000` (`0.000000`) | `0.0224` (`2.11%`) |
| `ideal` `last` (`100`) | `186.40 ± 85.55` | `196.77 ± 83.20` | `1.60% / 3.98%` | `3.22%` | `0.2328` | — | — | — |
| `16-state` `best` (`99`) | `186.93 ± 88.76` | `199.02 ± 85.68` | `1.72% / 4.27%` | `3.46%` | `0.2428` | `5.8082` | `0.015159` (`0.033263`) | `0.0221` (`2.10%`) |
| `16-state` `last` (`100`) | `186.73 ± 88.69` | `199.23 ± 85.84` | `1.86% / 4.54%` | `3.73%` | `0.2429` | — | — | — |
| `D2D 0.35` `best` (`50`) | `191.65 ± 95.51` | `199.45 ± 94.03` | `1.86% / 4.94%` | `3.72%` | `0.2648` | `0.0000` | `0.000000` (`0.000000`) | `0.0236` (`2.26%`) |
| `D2D 0.35` `last` (`100`) | `193.45 ± 100.51` | `200.94 ± 98.67` | `2.37% / 5.57%` | `4.74%` | `0.2739` | — | — | — |
| `16s + D2D` `best` (`48`) | `193.58 ± 97.28` | `201.36 ± 95.79` | `2.08% / 5.13%` | `4.16%` | `0.2701` | `5.7822` | `0.014246` (`0.033322`) | `0.0226` (`2.17%`) |
| `16s + D2D` `last` (`100`) | `195.03 ± 102.34` | `202.54 ± 99.94` | `2.44% / 5.74%` | `4.88%` | `0.2782` | — | — | — |

*(Note: Stuck-at fault counts are `0 / 0` across all Batch E1 scenarios. Read-noise repeated evaluation applies to Batch E2/E3 where read noise is enabled.)*

---

## 6. Per-Class Accuracy & Confusion Highlights (`10,000` Test Samples)

| Digit | `ideal_rram_reference` | `finite_states_16` | `d2d_variability_si_0_35` | `si_16states_plus_d2d` |
|---|---:|---:|---:|---:|
| `0` | `98.67%` | `99.29%` | `99.29%` | `99.39%` |
| `1` | `99.21%` | `99.03%` | `99.30%` | `99.38%` |
| `2` | `98.06%` | `96.61%` | `98.06%` | `98.55%` |
| `3` | `97.92%` | `97.82%` | `97.82%` | `99.01%` |
| `4` | `97.25%` | `97.76%` | `98.88%` | `98.68%` |
| `5` | `96.41%` | `97.53%` | `97.87%` | `97.76%` |
| `6` | `98.02%` | `97.60%` | `98.02%` | `97.81%` |
| `7` | `97.37%` | `98.15%` | `97.28%` | `97.96%` |
| `8` | `96.82%` | `97.54%` | `97.74%` | **`95.07%`** |
| `9` | `96.63%` | **`95.44%`** | `96.13%` | `97.32%` |
| **Total Errors** | `233` | `231` | `195` | `188` |

Top confusion pairs:
- `ideal`: `5→3` (`14`), `4→9` (`9`), `9→7` (`8`), `3→5` (`8`), `8→7` (`7`).
- `finite_states_16`: `9→7` (`16`), `2→7` (`12`), `8→3` (`9`), `6→0` (`9`), `4→9` (`9`).
- `d2d_variability_si_0_35`: `9→4` (`11`), `7→2` (`10`), `6→0` (`10`), `5→3` (`9`), `8→0` (`7`).
- `si_16states_plus_d2d`: `8→3` (`13`), `5→3` (`11`), `8→5` (`10`), `6→5` (`8`), `7→9` (`7`) — digit `8` drops to `95.07%` (`F1 = 0.9676`) even while overall accuracy improves to `98.12%`.

---

## 7. Artifact Verification & Next Step

All `train.log`, `config_snapshot.yaml`, `scenario_summary.json`, `evaluation_summary.json`, `training_history.csv` (`100` rows, zero NaNs), `per_class_metrics.csv`, `{best,last}.pt` checkpoints, and suite summaries (`nonideality_comparison.{json,csv,png}`) are verified intact under `canon28_nonid_e1_s42`.

**Stopped after Batch E1 — awaiting explicit review and approval before starting Batch E2 (`c2c_variability_exploratory`, `read_noise_exploratory`, `conductance_drift_exploratory`, `stuck_at_hrs_only_2pct`, `stuck_at_lrs_only_2pct`, `stuck_at_faults_exploratory`).**
