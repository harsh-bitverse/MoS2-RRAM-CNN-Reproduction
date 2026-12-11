# Final Cross-Phase Results Comparison (`Phase F`)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification  
**Baseline Git Commit Verified:** `0448fafb0f0f5d50b95136dd9b41533e3ee6bac6` (`main`, clean working tree)  
**Cross-Check Source:** Directly verified against raw `evaluation_summary.json`, `scenario_summary.json`, `training_history.csv`, `per_class_metrics.csv`, `config_snapshot.yaml`, `best.pt` / `last.pt` checkpoints, `fig4e_fit_summary.json`, and `flake_size_analysis_summary.json`.

---

## 1. Consolidated Experiment Matrix (All 21 Canonical Runs)

All 21 experiments share an identical **disjoint partition** of MNIST (`50,000` train / `10,000` validation / `10,000` isolated test images, `split_seed = 42`, `batch_size = 64`, `100` epochs), with model selection exclusively by best validation accuracy (`best.pt`) and isolated single-pass test evaluation after training.

> **Important Scope Notice:** Phase C (`28×28` and `14×14`) spans `N = 3` random seeds (`42, 43, 44`). Phase D (`4` runs) and Phase E (`11` scenarios) were executed at `seed = 42` (`N = 1`) only. Paper values (`98.24%` GPU, `98.02%` MoS₂ RRAM in Fig. 4f / SI Table I) are quoted for context only and are **not** claimed as exact reproductions due to unresolved specification details (Sections 3–4 of [FINAL_REPRODUCIBILITY_AUDIT.md](./FINAL_REPRODUCIBILITY_AUDIT.md)).

### Table 1A: Phase C — Software FP32 Ideal CNN Baselines (`Adam lr = 0.001`, `N = 6`)

| Run Name | Arch | Params | Seed | Best Ep | Best Val Acc | Ep 100 Train Acc | Ep 100 Val Acc | Test Acc | Test Errors | Test Loss | Macro F1 | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `canon28_adam_s42` | `28×28` (`605`) | 18,740 | 42 | 68 | 98.61% | 100.00% | 98.56% | **98.35%** | 165 | 0.115504 | 0.9834 | 1,478.53* |
| `canon28_adam_s43` | `28×28` (`605`) | 18,740 | 43 | 15 | 98.55% | 100.00% | 98.47% | **98.39%** | 161 | 0.052220 | 0.9839 | 483.53 |
| `canon28_adam_s44` | `28×28` (`605`) | 18,740 | 44 | 76 | 98.58% | 99.95% | 98.25% | **98.44%** | 156 | 0.094822 | 0.9843 | 488.02 |
| **`28×28` Aggregate (`N = 3`)** | **`28×28`** | **18,740** | **42–44** | — | **98.58 ± 0.03%** | **99.98 ± 0.03%** | **98.43 ± 0.16%** | **98.39 ± 0.05%** | **160.7 ± 4.5** | **0.087515 ± 0.032268** | **0.9839 ± 0.0004** | — |
| `canon14_adam_s42` | `14×14` (`80`) | 2,990 | 42 | 75 | 97.60% | 98.84% | 97.39% | **97.53%** | 247 | 0.089842 | 0.9751 | 2,208.32* |
| `canon14_adam_s43` | `14×14` (`80`) | 2,990 | 43 | 76 | 97.96% | 99.08% | 97.71% | **98.08%** | 192 | 0.066866 | 0.9807 | 579.99 |
| `canon14_adam_s44` | `14×14` (`80`) | 2,990 | 44 | 72 | 97.82% | 98.78% | 97.50% | **97.75%** | 225 | 0.077463 | 0.9772 | 571.90 |
| **`14×14` Aggregate (`N = 3`)** | **`14×14`** | **2,990** | **42–44** | — | **97.79 ± 0.18%** | **98.90 ± 0.16%** | **97.53 ± 0.16%** | **97.79 ± 0.28%** | **221.3 ± 27.7** | **0.078057 ± 0.011500** | **0.9777 ± 0.0028** | — |

*\*Seed 42 runs were interrupted/resumed or executed under different laptop thermal/power state (`1478.5s` / `2208.3s` vs. `~485s` / `~576s` for uninterrupted workstation seeds `43–44`). All SDs are sample standard deviations (`ddof = 1`).*

### Table 1B: Phase D — Ideal RRAM-Constrained CNN Training (`0.48 µm` Fig. 4e Model, `seed = 42`, `lr = 0.5`, `w_max = 0.5`, `N = 4`)

| Run ID & Name | Arch | Pulse Mode | Best Ep | Best Val Acc | Ep 100 Train Acc | Ep 100 Val Acc | Test Acc | $\Delta$ vs Phase C Mean | Test Errors | Test Loss | Macro F1 | Mean Pulses / Weight | Nonzero Update Frac | Runtime (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 `canon14_rram_continuous_s42` | `14×14` | Continuous | 10 | 96.70% | 95.17% | 93.86% | **96.78%** | −1.01 pp | 322 | 0.104405 | 0.9675 | 0.1607 | 85.42% | 2,532.24 |
| D2 `canon14_rram_discrete_s42` | `14×14` | Stochastic | 63 | 96.98% | 91.73% | 92.17% | **96.83%** | −0.96 pp | 317 | 0.100954 | 0.9680 | 0.1521 | 13.88% | 3,112.51 |
| D3 `canon28_rram_continuous_s42` | `28×28` | Continuous | 93 | 98.12% | 99.06% | 97.68% | **98.03%** | −0.36 pp | 197 | 0.071766 | 0.9802 | 0.0181 | 44.47% | 1,676.46 |
| D4 `canon28_rram_discrete_s42` | `28×28` | Stochastic | 91 | 97.70% | 98.12% | 96.74% | **97.67%** | −0.72 pp | 233 | 0.080077 | 0.9765 | 0.0224 | 2.11% | 1,742.22 |

### Table 1C: Phase E — Nonideality-Aware Retraining Scenarios (`28×28`, Discrete Stochastic RRAM, `seed = 42`, `N = 11`)

All Phase E experiments use `configs/phase_e_nonidealities_28.yaml` with `seed = 42`, inheriting deterministic mechanism seeds (`D2D: 1042`, `C2C: 2042`, `Read: 3042`, `Faults: 4042`).

| Batch | Scenario | Provenance Tag | Best Ep | Best Val Acc | Ep 100 Val Acc | Test Acc | $\Delta$ vs E1 Ideal (`97.67%`) | Test Errors | Test Loss | Macro F1 | Key Mechanism Diagnostics | Runtime (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| E1 | `ideal_rram_reference` | Matched D4 Ref. | 91 | 97.70% | 96.74% | **97.67%** | 0.00 pp | 233 | 0.080077 | 0.9765 | Exact bit-level `g_pos` parity with D4 (`pulses = 0.0224`) | 1,709.59 |
| E1 | `finite_states_16` | Paper / SI Read-Time | 99 | 97.62% | 97.20% | **97.69%** | +0.02 pp | 231 | 0.085893 | 0.9768 | `quant_rmse = 5.8082 µS`, `w_rmse = 0.015159` | 2,628.74 |
| E1 | `d2d_variability_si_0_35` | Paper / SI Worst-Case | 50 | 97.99% | 96.96% | **98.05%** | +0.38 pp | 195 | 0.067654 | 0.9804 | Gaussian D2D `σ/μ = 0.35`, fixed cell scale (`37,390` cells) | 2,356.14 |
| E1 | `si_16states_plus_d2d` | Paper / SI Combined | 48 | 98.09% | 96.31% | **98.12%** | +0.45 pp | 188 | 0.068013 | 0.9810 | `quant_rmse = 5.7822 µS`, `w_rmse = 0.014246` | 3,325.31 |
| E2 | `c2c_variability_exploratory` | Exploratory (`5%` rel.) | 78 | 97.07% | 95.49% | **97.21%** | −0.46 pp | 279 | 0.093555 | 0.9719 | `mean_pulses = 0.0266` (`+18.8%`), `nz = 2.51%` | 41,992.42* |
| E2 | `read_noise_exploratory` | Exploratory (`2%` rel.) | 98 | 98.25% | 97.47% | **98.26%** | +0.59 pp | 174 | 0.066859 | 0.9825 | 5-seed (`6001–6005`): `98.306 ± 0.040%`, `loss 0.066406 ± 0.000706` | 1,990.68 |
| E2 | `conductance_drift_exploratory` | Exploratory Global Clock | 84 | 98.42% | 97.83% | **98.56%** | +0.89 pp | 144 | 0.052637 | 0.9855 | Global `t = 656,881 s` (`best`) / `782,001 s` (`Ep 100`, factor `0.7623`) | 1,888.97 |
| E2 | `stuck_at_hrs_only_2pct` | Exploratory (`p=0.02`) | 55 | 98.27% | 97.46% | **97.99%** | +0.32 pp | 201 | 0.075982 | 0.9798 | `786 / 37,390` cells stuck at `G_min` (`2.102%`) | 2,582.48 |
| E2 | `stuck_at_lrs_only_2pct` | Exploratory (`p=0.02`) | 69 | 97.92% | 94.35% | **98.08%** | +0.41 pp | 192 | 0.066679 | 0.9806 | `786 / 37,390` cells stuck at `G_max` (`2.102%`) | 3,016.57 |
| E2 | `stuck_at_faults_exploratory` | Exploratory (`0.02 + 0.02`) | 87 | 98.11% | 97.70% | **98.14%** | +0.47 pp | 186 | 0.062503 | 0.9812 | `786` HRS (`2.102%`) + `782` LRS (`2.091%`) = `4.194%` total | 2,157.39 |
| E3 | `combined_nonidealities_exploratory` | Exploratory All 6 Active | 54 | 98.37% | 97.95% | **98.32%** | +0.65 pp | 168 | 0.052935 | 0.9831 | `quant_rmse = 5.6742 µS`, `t = 422,281 s` (`0.7718`), 5-seed: `98.296 ± 0.027%` | 2,810.36 |

*\*Wall-clock timestamp span for `c2c_variability_exploratory` includes `~38,277 s` (`~10.6 h`) of OS overnight suspend between Epoch 39 and Epoch 40; active GPU compute time was `~3,715 s` (`~61.9 min`).*

---

## 2. Phase D Post-Training Conductance Saturation & Cell Diagnostics (Verified Directly from Checkpoints)

Every `14×14` RRAM model maps `2,945` weights into `5,890` physical cells (`45` biases kept FP32 digital; total `2,990` parameters). Every `28×28` RRAM model maps `18,695` weights into `37,390` physical cells (`45` biases digital; total `18,740` parameters).

| Run | Cells `≥ G_max - 1e-4` (`best.pt`) | Cells `≥ G_max - 1e-4` (`last.pt`) | Cells `≤ G_min + 1e-4` (`best.pt` / `last.pt`) | Clipped Weights `|W_eff| ≥ 0.5` (`best.pt` / `last.pt`) | Mean Conductance (`best.pt` / `last.pt`) [µS] |
|---|---:|---:|---:|---:|---:|
| D1 `canon14_rram_continuous_s42` | 3.75% | 10.39% | 1.41% / 3.67% | 3.33% / 7.64% | 233.85 / 237.08 |
| D2 `canon14_rram_discrete_s42` | 8.64% | 14.45% | 3.87% / 6.55% | 7.78% / 13.11% | 211.51 / 207.26 |
| D3 `canon28_rram_continuous_s42` | 1.35% | 1.39% | 0.37% / 0.38% | 1.10% / 1.25% | 212.03 / 212.44 |
| D4 `canon28_rram_discrete_s42` | 4.13% | 3.98% | 1.67% / 1.60% | 3.34% / 3.22% | 191.75 / 191.59 |

**Observation:** Compact `14×14` networks experience `~8–10×` larger per-weight gradient updates (`|dW_des|` `~0.0030–0.0032` vs. `~0.00036–0.00044`), driving up to `14.45%` of `D2` cells to `G_max` (`13.11%` of weights clipped) and triggering severe late-epoch validation collapse (`92.17%` at Ep 100) compared to `28×28` (`<= 4.13%` rail saturation).

---

## 3. Digitised `0.48 µm` MoS₂ Device & Three-Flake Comparative Metrics

### Table 3A: Fig. 4e `0.48 µm` Digitisation & Fit Metrics ([`results/tables/device/fig4e_fit_summary.json`](../results/tables/device/fig4e_fit_summary.json))

| Quantity | Value | Units | Origin / Method |
|---|---:|---|---|
| Digitised Pulse Count | `50` Potentiation / `51` Depression | pulses | Digitised (`Fig. 4e`, hollow-ring matched filter) |
| Digitisation Uncertainty | `±1.8` (`±0.18 µA` @ provisional `V_read = 0.1 V`) | µS | Pixel calibration uncertainty |
| Observed Conductance Range | `3.6879` – `321.4184` (`87.15×`) | µS | Digitised from Fig. 4e (`@ V_read = 0.1 V` inferred) |
| Linear Fit RMSE / $R^2$ | Pot: `12.0456` / `0.9804`; Dep: `9.4576` / `0.9899` | µS / — | OLS linear fit (`src/device/fitting.py`) |
| **Nonlinear Fitted Bounds** | $G_{\min} = 13.8783$, $G_{\max} = 325.3347$ (`23.44×`) | µS | Joint SciPy `curve_fit` |
| **Nonlinear Factors** | $\alpha_p = -0.7216$, $\alpha_d = +0.4280$ (`Δ = −1.1496`) | — | Joint nonlinear exponential fit |
| Nonlinear RMSE / $R^2$ | Overall `9.3482 µS` / `0.9893` (Pot `9.1354`, Dep `9.5523`) | µS / — | Joint fit goodness-of-fit |
| Model-Free Asymmetry Gap | Mean `0.0989`, Max `0.2024` | norm. `[0,1]` | `|g_p_norm + g_d_norm - 1|` |

### Table 3B: Cross-Flake Comparison (`0.48 µm`, `1.20 µm`, `2.40 µm`) ([`results/tables/flake_size/flake_size_analysis_summary.json`](../results/tables/flake_size/flake_size_analysis_summary.json))

| Property | 0.48 µm (Susp. A) | 1.20 µm (Susp. B) | 2.40 µm (Susp. C) | Provenance |
|---|---|---|---|---|
| AFM Step Height | `10.7 nm` | `11.4 nm` | `10.5 nm` | Directly reported (SI Fig. S4b–d) |
| $V_{\text{set}}$ ($N=50$) | `1.08 ± 0.21 V` (`CV=19.44%`, 95% CI `[1.020, 1.140]`) | `1.29 ± 0.25 V` (`CV=19.38%`, 95% CI `[1.219, 1.361]`) | `1.52 ± 0.44 V` (`CV=28.95%`, 95% CI `[1.395, 1.645]`) | Reported (`mean, σ, N=50`, SI Fig. S12) + Derived |
| $V_{\text{reset}}$ ($N=50$) | `−1.05 ± 0.19 V` (`CV=18.10%`, 95% CI `[−1.104, −0.996]`) | `−1.18 ± 0.22 V` (`CV=18.64%`, 95% CI `[−1.243, −1.117]`) | `−1.31 ± 0.26 V` (`CV=19.85%`, 95% CI `[−1.384, −1.236]`) | Reported (`mean, σ, N=50`, SI Fig. S12) + Derived |
| LRS / HRS @ `0.6 V` | `~450 / ~25 µA` (`~18.0×`) | `~375 / ~12 µA` (`~31.25×`) | `~485 / ~9.5 µA` (`~51.05×`) | Visual estimate from SI Fig. S24 ($N$ unreported) |
| P/D Pulse Curve | Digitised (`Fig. 4e`) | **Unavailable** | **Unavailable** | Paper / SI gap |
| Reported CNN Accuracy | `98.02%` (`Fig. 4f`) | **Unavailable** | **Unavailable** | Paper / SI gap |

---

## 4. Visual Synthesis Index (Generated Under `results/plots/final_synthesis/`)

1. `results/plots/final_synthesis/fig_cross_phase_accuracy_loss.png` — Isolated test accuracy and loss across all 21 canonical runs (`Phase C N=3 mean ± SD`, `Phase D`, `Phase E`).
2. `results/plots/final_synthesis/fig_phase_e_ablation_deltas.png` — Nonideality-aware retraining deltas ($\Delta$ pp) relative to `ideal_rram_reference` (`97.67%`).
3. `results/plots/final_synthesis/fig_training_trajectories_synthesis.png` — Epoch 1–100 validation accuracy and validation loss trajectories for representative `28×28` models (`C1`, `D3`, `D4`, `E1 Si+D2D`, `E2 C2C`, `E3 Combined`).
4. `results/plots/final_synthesis/fig_device_and_conductance_synthesis.png` — Digitised Fig. 4e P/D data vs. nonlinear fit overlaid with the 16-state read grid (`20.76 µS/bin`), alongside `best.pt`/`last.pt` rail saturation across `D1–D4`.
