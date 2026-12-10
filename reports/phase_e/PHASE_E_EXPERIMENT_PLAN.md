# Phase E Experiment Plan: Device Nonidealities Study (`0.48 µm` MoS₂ RRAM)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Base Approved Commit:** `7befc5579056c14560e561d1876fdae7e37c03b6` (`main`, clean working tree at audit)  
**Environment:** Windows workstation, Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  
**Status:** Stage 1 read-only audit & plan complete — **awaiting explicit approval before Stage 2 execution**.

---

## 1. Scientific Objective

> **How do individual and combined RRAM device nonidealities — starting with the paper/SI-reported simulation settings (`16` read-time conductance states and `σ/μ = 0.35` device-to-device Gaussian variability) and extending to exploratory cycle-to-cycle programming variability, read noise, conductance drift, and stuck-at faults — degrade or alter convergence, weight/conductance error, and test accuracy when training a `28×28` MoS₂ RRAM-constrained CNN relative to the clean Phase D discrete RRAM baseline?**

Phase E builds strictly on top of Phase D's `0.48 µm` MoS₂ differential-pair conductance model (`α_p = -0.7216`, `α_d = +0.4280`, `G ∈ [13.8783, 325.3347] µS`, `w_max = 0.5`, `lr = 0.5`, stochastic integer pulses), keeping all Phase C and Phase D artifacts untouched.

---

## 2. Phase D Reference Results (`seed = 42`, `50k / 10k / 10k`)

Phase D established clean RRAM-constrained benchmarks with all Module 7 nonidealities disabled:

| Phase D Run | Arch | Pulse Mode | Best Ep | Best Val Acc | Test Acc (`best.pt`) | Test Loss | Macro F1 | Saturation (`best.pt` `\|W_eff\|≥0.5`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `canon14_rram_continuous_s42` (`D1`) | `14×14` | `continuous` | `10` | `96.70%` | `96.78%` | `0.104405` | `0.9675` | `3.33%` (`7.64%` ep `100`) |
| `canon14_rram_discrete_s42` (`D2`) | `14×14` | `stochastic` | `63` | `96.98%` | `96.83%` | `0.100954` | `0.9680` | `7.78%` (`13.11%` ep `100`) |
| `canon28_rram_continuous_s42` (`D3`) | `28×28` | `continuous` | `93` | `98.12%` | `98.03%` | `0.071766` | `0.9802` | `1.10%` (`1.25%` ep `100`) |
| **`canon28_rram_discrete_s42` (`D4`)** | **`28×28`** | **`stochastic`** | **`91`** | **`97.70%`** | **`97.67%`** | **`0.080077`** | **`0.9765`** | **`3.34%` (`3.22%` ep `100`)** |

Because [`configs/canonical_nonidealities_28.yaml`](../../configs/canonical_nonidealities_28.yaml) shares the exact architecture (`28×28 → 605 → 30 → 10`, `18,740` params), dataset splits (`split_seed = 42`), and pulse settings (`w_max = 0.5`, `lr = 0.5`, `stochastic`) of **`D4` (`canon28_rram_discrete_s42`)**, **`D4` (`97.67%` test accuracy) is the direct clean RRAM reference control for Phase E**.

---

## 3. Implemented Nonideality Mechanisms & Mathematical Formulations

Inspected across [`src/device/nonidealities.py`](../../src/device/nonidealities.py), [`src/device/conductance_model.py`](../../src/device/conductance_model.py), [`src/training/rram_updater.py`](../../src/training/rram_updater.py), and [`src/training/rram_trainer.py`](../../src/training/rram_trainer.py):

| # | Mechanism (`Code Location`) | Mathematical Formulation | Pipeline Locus & Storage Effect | Seed / Determinism | Parameter Provenance & Default | Limitations & Verified Tests |
|---|---|---|---|---|---|---|
| 1 | **Finite States (`state_quantization`)** (`nonidealities.py:390-398, 550-551`) | $\Delta G_q = \frac{G_{\max}-G_{\min}}{N_{\text{states}}-1}$, $Q(G)=\text{clip}(G_{\min}+\text{round}((G-G_{\min})/\Delta G_q)\Delta G_q, G_{\min}, G_{\max})$ | Forward/readout view via `compute_read_conductances()` only; **does NOT mutate stored `g_pos`/`g_neg`** (preserves sub-bin pulse accumulation) | Deterministic (no RNG) | **Paper/SI simulation setting:** `num_states = 16` (SI Note II, p. 22; distinct from Fig. S22 9-state variability analysis). Default: `enabled: false` | Uniform level spacing across `[G_min, G_max]`; readout noise/D2D stack after `Q(G)`. Tested in `test_finite_state_quantization_and_error_metrics`. |
| 2 | **D2D Variability (`d2d_variability`)** (`nonidealities.py:360-371, 490-509`) | Static per-cell factor $s_i \sim \max(0, \mathcal{N}(1, (\sigma/\mu)^2))$; $G^{\text{read}}_i = \text{clip}(G_i \cdot s_i, G_{\min}, G_{\max})$ | Sampled once at `__init__` (`resample_each_step=false`); applied transiently on readout after `Q(G)` (`stored g_pos/g_neg` untouched) | Deterministic via `_d2d_gen` seeded by `seed + 1000` (saved in `nonidealities_state`) | **Paper/SI worst-case simulation setting:** `sigma/mu = 0.35` (SI Note II, p. 23 for `0.48 µm`; Fig. S24 `0.6 V` HRS/LRS spread `<10%`). Default: `enabled: false` | Independent multiplicative scaling of `G+` and `G-` breaks exact zero-weight balance at init and clips upward outliers asymmetrically at `G_max`. Tested in `test_d2d_variability_fixed_after_init_and_reproducible`. |
| 3 | **C2C Variability (`c2c_variability`)** (`nonidealities.py:421-464`) | On pulsed cells (`pulses > 0`): if `relative=true`, $G_{\text{c2c}} = \text{clip}(G_{\text{prev}} + (G_{\text{det}}-G_{\text{prev}})(1 + \text{scale}\cdot\xi), G_{\min}, G_{\max})$, $\xi \sim \mathcal{N}(0,1)$ (or $\mathcal{U}[-1,1]$) | Applied inside `RRAMWeightUpdater.step()` right after `conductance_model.step()`; **permanently modifies stored `g_pos`/`g_neg`** | Deterministic via `_c2c_gen` seeded by `seed + 2000` (saved in checkpoint) | **Exploratory:** Paper Fig. S11 discusses edge switching qualitatively, no CNN C2C constant given. Default: `enabled: false`, `scale = 0.05` | Only perturbs pulsed cells (`0` pulses stays exact). Tested in `test_c2c_variability_applies_only_to_pulsed_cells`. |
| 4 | **Read Noise (`read_noise`)** (`nonidealities.py:511-528`) | Relative: $\text{clip}(G(1 + \sigma\xi), G_{\min}, G_{\max})$; Absolute: $\text{clip}(G + \sigma\xi, G_{\min}, G_{\max})$, $\xi \sim \mathcal{N}(0,1)$ | Transiently inside `prepare_forward_weights(apply_read_noise=True)` on train, val, and test batches; **never mutates stored `g_pos`/`g_neg`** | Deterministic via `_read_gen` seeded by `seed + 3000` (saved in checkpoint) | **Exploratory:** Fig. S8 shows RTN at `1 V` HRS, no CNN noise `sigma` specified. Default: `enabled: false`, `mode = relative`, `sigma = 0.02` | Applied fresh per minibatch including val/test; resets model weights back to `apply_read_noise=False` after val/test loops. Tested in `test_read_noise_does_not_mutate_stored_conductance_and_zero_noise_matches`. |
| 5 | **Conductance Drift (`drift`)** (`nonidealities.py:466-488, 530-533`) | $G(t) = \text{clip}(G_{\text{store}} \cdot (t / t_0)^{-\nu}, G_{\min}, G_{\max})$ | Advances global `elapsed_time_s += time_per_step_s` at end of every minibatch `step()`; applied transiently on readout | Deterministic (no RNG; `elapsed_time_s` saved in checkpoint) | **Exploratory:** Retention shown to `10^3 s` (Fig. 4d) / `10 yr` (Fig. S15), no $\nu$ reported. Default: `enabled: false`, `drift_exponent = 0.0` | **Critical nuance:** Uses one global scalar clock `elapsed_time_s` rather than per-cell time-since-last-write; see Section 4. Tested in `test_conductance_drift_zero_equivalence_and_monotonicity`. |
| 6–7 | **Stuck-at-HRS / Stuck-at-LRS (`stuck_at_faults`)** (`nonidealities.py:373-388, 400-419`) | Mutually exclusive per-cell mask: `STUCK_HRS → G_min`, `STUCK_LRS → G_max`, independent on `G+` and `G-` | Sampled once at `__init__`; **permanently pins stored `g_pos`/`g_neg`** at init and after every `step()`, and re-enforced on readout after read noise | Deterministic via `_fault_gen` seeded by `seed + 4000` (saved in checkpoint) | **Exploratory:** Not reported as CNN simulation inputs in paper/SI. Default: `enabled: false`, `0.0 / 0.0` (scenario uses `0.02 / 0.02`) | Existing `rram_nonidealities.yaml` only defines a combined `2% HRS + 2% LRS` scenario, not isolated HRS vs. LRS scenarios. Tested in `test_stuck_at_faults_fixed_and_validated`. |
| 8–9 | **Nonlinearity & P/D Asymmetry (`conductance_model.py`)** | Exponential normalized model $f_\alpha(u) = (1 - e^{-\alpha u})/(1 - e^{-\alpha})$ for potentiation (`alpha_p`) and depression (`alpha_d`) | Inherent inside `RRAMConductanceModel.step()` during every pulse update | Deterministic math | **Fitted to digitised `0.48 µm` Fig. 4e** (`alpha_p = -0.7216`, `alpha_d = +0.4280`, `V_read = 0.1 V` provisional) | Active across all Phase D and Phase E runs; `1.20 / 2.40 µm` curves do not exist. Tested in `test_nonlinear_asymmetry_and_tensor_vectorization`. |

---

## 4. Implementation Audit Findings (Read-Only Code Inspection)

1. **Actual file path discrepancy:** The prompt refers to `experiments/rram/run_nonidealities.py`, whereas the implemented runner in the repository is **[`experiments/nonidealities/run_nonidealities.py`](../../experiments/nonidealities/run_nonidealities.py)** (verified by direct directory listing and unit tests).
2. **CRITICAL CLI `--config` trap:** `DEFAULT_NONIDEALITIES_CONFIG_CHAIN` merges `base.yaml`, `mnist.yaml`, `model_cnn.yaml`, `device_mos2.yaml`, `rram_train.yaml`, and `rram_nonidealities.yaml`. Without `--config configs/canonical_nonidealities_28.yaml`, it silently falls back to `image_size=14`, **`pooling_type=none` (`flatten_dim=320`)**, `val_fraction=0.1` (`54k/6k/10k`), `w_max=1.0`, `lr=0.02`. **Every Phase E run MUST explicitly pass `--config configs/canonical_nonidealities_28.yaml`**, which verified cleanly to produce `28×28`, `pooling=max`, `flatten=605`, `18,740` params, `50k/10k/10k`, `w_max=0.5`, `lr=0.5`, `stochastic`, `100` epochs.
3. **Global scalar drift clock accumulation (`time_per_step_s = 10.0`):** In `RRAMWeightUpdater.step()` (`rram_updater.py:353`), `advance_time(1)` increments a single scalar `elapsed_time_s` after **every minibatch** (`782` batches/epoch at `50,000 / 64`). Over `100` epochs (`78,200` steps), `elapsed_time_s` reaches **`782,001 s` (`~9.05` days)**, producing `(782001)^(-0.02) = 0.7626` (`23.7%` conductance decay applied globally on readout, even to freshly updated synapses from that same batch!). This behavior must be documented cleanly when interpreting `conductance_drift_exploratory` and `combined_nonidealities_exploratory`.
4. **Missing isolated HRS-only vs. LRS-only scenarios in YAML:** `configs/rram_nonidealities.yaml` defines `stuck_at_faults_exploratory` with **both** `stuck_hrs_fraction: 0.02` and `stuck_lrs_fraction: 0.02` enabled simultaneously (`4%` total faulty cells), lacking isolated `stuck_hrs` and `stuck_lrs` scenarios. (In Stage 2, these can either be evaluated via explicit config/overrides or by running `stuck_at_faults_exploratory` alongside separate isolated runs if approved.)
5. **Summary telemetry gaps in `run_nonidealities.py`:** `record` and `nonideality_comparison.csv` export `final_val_accuracy` (Epoch 100), `test_accuracy` (from `best.pt`), and `collect_nonideality_diagnostics()`, **but omit `best_epoch` and `best_val_accuracy`** as well as per-scenario training plots (`loss_curve.png`, `accuracy_curve.png`, `confusion_matrix.png`). However, `best.pt`, `last.pt`, `training_history.csv`, `per_class_metrics.csv`, and `train.log` ARE saved per scenario, so `best_epoch`, `best_val_accuracy`, conductance histograms, and saturation fractions can all be recovered cleanly post-hoc without modifying runner code.
6. **Minor `w_before` diagnostic quirk (`rram_updater.py:273-275, 327-337`):** Step diagnostics compute `mean_abs_actual_dw = |w_after - w_before|`, where `w_after` includes read-time quantization/D2D/drift while `w_before` does not. This affects only the diagnostic column `mean_abs_actual_dw`, not gradient or conductance updates.

---

## 5. Critical Distinction: Evaluation vs. Retraining

Tracing `experiments/nonidealities/run_nonidealities.py` lines `170–276`:
- **`run_nonidealities.py` performs Option B: FULL FROM-SCRATCH NONIDEALITY-AWARE RETRAINING (`100` epochs per scenario), followed by isolated test evaluation (`evaluate_rram_model`) of that scenario's own best-validation checkpoint.**
- It does **NOT** load a previously trained Phase D checkpoint (`canon28_rram_discrete_s42/best.pt`) and inject nonidealities only at inference (`parse_args` has no `--resume` or `--checkpoint` option).
- **Scientific meaning:** Phase E tests how resilient the `28×28` MoS₂ RRAM training dynamics are when hardware imperfections are present **throughout closed-loop on-chip training** (weights adapt around static D2D variations, faults, 16-state read quantization, C2C/read noise, and drift). Results must **never** be described as post-training inference-only robustness curves without a separate inference-only harness.

---

## 6. Scenario Matrix & Parameter Provenance (`configs/rram_nonidealities.yaml` + `--config configs/canonical_nonidealities_28.yaml`)

All scenarios share `seed = 42` → derived independent mechanism seeds **`D2D = 1042`**, **`C2C = 2042`**, **`ReadNoise = 3042`**, **`StuckAt = 4042`**, identical initial weights (`seed = 42`), identical data splits (`50k/10k/10k`, `split_seed = 42`), and identical Phase D discrete RRAM pulse dynamics (`w_max = 0.5`, `lr = 0.5`, `stochastic`):

| YAML Scenario Name | Enabled Mechanisms | Exact Parameters | Isolated / Combined | Provenance |
|---|---|---|---|---|
| `ideal_rram_reference` | None (`{}`) | All disabled *(functionally identical to `D4: canon28_rram_discrete_s42`)* | Reference | Fitted `0.48 µm` Fig. 4e + Phase B calibrated (`w_max=0.5, lr=0.5`) |
| `finite_states_16` | `state_quantization` | `num_states = 16` (read-time only) | Isolated | **Paper/SI simulation setting** (SI Note II, p. 22) |
| `d2d_variability_si_0_35` | `d2d_variability` | `model = gaussian`, `sigma_over_mu = 0.35`, `resample_each_step = false`, `seed = 1042` | Isolated | **Paper/SI worst-case simulation setting** (SI Note II, p. 23) |
| `si_16states_plus_d2d` | `state_quantization` + `d2d_variability` | `num_states = 16` + `sigma/mu = 0.35` (`seed = 1042`) | Combined (Paper/SI pair) | **Paper/SI simulation settings combined** |
| `c2c_variability_exploratory` | `c2c_variability` | `gaussian`, `scale = 0.05`, `relative = true`, `seed = 2042` | Isolated | **Exploratory** (not reported as CNN parameter in paper/SI) |
| `read_noise_exploratory` | `read_noise` | `mode = relative`, `sigma = 0.02`, `seed = 3042` | Isolated | **Exploratory** |
| `conductance_drift_exploratory` | `drift` | `drift_exponent = 0.02`, `t0_s = 1.0`, `time_per_step_s = 10.0`, `initial_elapsed_s = 1.0` | Isolated | **Exploratory** |
| `stuck_at_faults_exploratory` | `stuck_at_faults` | `stuck_hrs_fraction = 0.02`, `stuck_lrs_fraction = 0.02`, `seed = 4042` | **Paired Faults (2% HRS + 2% LRS)** | **Exploratory** |
| `combined_nonidealities_exploratory` | All 6 mechanisms | `16 states` + `D2D 0.35` + `C2C 0.05` + `ReadNoise 0.02` + `Drift 0.02` + `2% HRS + 2% LRS` | All Combined | **Mixed Paper/SI + Exploratory** |

*Note on Stuck-at HRS vs. LRS isolation:* Because `stuck_at_faults_exploratory` enables both `0.02` HRS and `0.02` LRS together, optional separate runs (`stuck_hrs_only: hrs=0.02, lrs=0.0` and `stuck_lrs_only: hrs=0.0, lrs=0.02`) are proposed if you wish to separate asymmetric `G_min` vs. `G_max` rail-pinning effects cleanly without modifying `rram_nonidealities.yaml`.

---

## 7. Checkpoint Selection & Reference Control Strategy

- Each scenario trains from epoch `1` to `100` (`split = 50,000 / 10,000 / 10,000`), selects `checkpoints/<run_name>/<scenario>/best.pt` strictly on `val_accuracy` (zero test leakage), and evaluates `evaluate_rram_model()` once on the `10,000`-sample isolated test set using `best.pt`.
- **Reference Control Policy:** Running `ideal_rram_reference` as scenario 1 (or explicitly verifying parity against `D4 canon28_rram_discrete_s42` at `97.67%`): running `ideal_rram_reference` inside the suite (~29 min) populates a complete self-contained `nonideality_comparison.csv` baseline row and verifies exact Phase D ↔ Phase E runner equivalence (`97.67%`). Alternatively, skipping `ideal_rram_reference` (since `D4` already provides the identical control run) saves ~29 min. We recommend keeping `ideal_rram_reference` or explicitly marking `D4` as the control per user preference — both options are highlighted in Section 12.

---

## 8. Random Seed & Reproducibility Strategy

- Single runtime seed `seed = 42` passed explicitly via `--seed 42` (`set_seed(42, deterministic=True)`, `shuffle_seed = 42`), holding `data.split_seed = 42` fixed across all scenarios.
- `NonidealitiesConfig.from_dict(..., experiment_seed=42)` deterministically assigns orthogonal mechanism RNG streams: `D2D = 1042`, `C2C = 2042`, `ReadNoise = 3042`, `StuckAt = 4042` (confirmed in `TestNonidealitySeedDerivation`).
- Paired comparisons hold model initialization, dataset partitions, minibatch shuffle order, pulse quantization mode (`stochastic`), `lr = 0.5`, `w_max = 0.5`, and `0.48 µm` P/D curve constant while toggling only the scenario's nonideality block.

---

## 9. Architecture Coverage (`28×28` Only)

- Phase E covers **exclusively the `28×28` architecture (`605 → 30 → 10`, `18,740` params)** configured in [`configs/canonical_nonidealities_28.yaml`](../../configs/canonical_nonidealities_28.yaml).
- **No `canonical_nonidealities_14.yaml` exists**, and `28×28` nonideality results **must not be extrapolated to `14×14`** (`2,990` params), particularly because Phase D demonstrated that `14×14` already exhibits late-epoch `conv1` saturation (`22.45%` weights clipped in `D2`) even with all Module 7 nonidealities disabled. `28×28` (`3.22–3.34%` baseline saturation, `97.67%` discrete accuracy) provides a clean, non-collapsed baseline for isolating nonideality sensitivity. *(Also, Phase D continuous-pulse nonideality sweeps are outside current canonical configs.)*

---

## 10. Metrics & Diagnostic Outputs

- **Runner outputs per scenario:** `train.log`, `config_snapshot.yaml`, `scenario_summary.json`, `evaluation_summary.json`, `training_history.csv` (`100` epochs), `per_class_metrics.csv`, `checkpoints/.../{best,last}.pt`.
- **Suite comparison outputs:** `nonideality_comparison.json`, `nonideality_comparison.csv`, `nonideality_comparison.png`.
- **Mandatory post-hoc read-only checkpoint diagnostics:** Recover `best_epoch`, `best_val_accuracy`, `G⁺/G⁻` distributions, rail saturation fractions (`at_Gmin`, `at_Gmax`, `|W_eff| ≥ 0.5`), `quantization_rmse_uS`, `effective_weight_rmse`, realized stuck-at fault counts, and `elapsed_time_s` directly from `best.pt`/`last.pt` and `training_history.csv`.

---

## 11. Experimental Limitations

1. **Single flake P/D curve (`0.48 µm`):** Only `0.48 µm` has digitised Fig. 4e P/D data (`V_read = 0.1 V` provisional, fitted `α_p = -0.7216, α_d = +0.4280`); `1.20 / 2.40 µm` P/D curves remain absent.
2. **D2D setting provenance:** `sigma/mu = 0.35` is an SI Note II worst-case CNN simulation setting rather than a full-array experimental distribution measured at `V_read = 0.1 V`.
3. **Exploratory constants:** C2C `scale = 0.05`, read-noise `sigma = 0.02`, drift exponent `nu = 0.02` (`10 s/step` global clock), and `2% / 2%` stuck-at fractions are exploratory settings, not paper-measured device constants.
4. **No physical hardware / PWM circuit model:** 3-bit input and 4-bit kernel precision remain disabled (`null`), and hardware PWM pulse-train VMM circuitry is not simulated.
5. **Single-seed (`seed = 42`):** Establishes paired mechanistic comparisons at `seed = 42` before any multi-seed variance sweeps.

---

## 12. Proposed Staged Execution Order (Prioritizing Interpretability & Compute Budget)

Each `100`-epoch `28×28` CUDA scenario takes `~29 min` (`~1,740 s`, based on Phase D `D4 = 1,742.22 s`). To keep runtime focused and results easy to interpret, execute sequentially in **three logical batches** under `--config configs/canonical_nonidealities_28.yaml --seed 42 --run-name canon28_nonid_s42`:

### Batch E1 — Paper/SI-Grounded Settings (`3` scenarios, `~1.5 hours`)
1. **`finite_states_16`** — Isolates read-time `16`-state discretization (`SI Note II`).
2. **`d2d_variability_si_0_35`** — Isolates static Gaussian D2D `σ/μ = 0.35` (`SI Note II`).
3. **`si_16states_plus_d2d`** — Evaluates combined interaction of the two SI simulation settings.
*(Note: `D4 canon28_rram_discrete_s42` (`97.67%`) already provides the clean `ideal_rram_reference` baseline; optionally run `ideal_rram_reference` as well if an in-suite CSV reference row is desired, adding `~29 min`.)*

### Batch E2 — Isolated Exploratory Mechanisms (`4` scenarios, `~2.0 hours`)
4. **`c2c_variability_exploratory`** — Isolates stochastic pulse-to-pulse write noise (`scale = 0.05`).
5. **`read_noise_exploratory`** — Isolates transient forward-pass read noise (`sigma = 0.02`).
6. **`conductance_drift_exploratory`** — Isolates global-clock power-law retention drift (`ν = 0.02`, `10 s/batch`).
7. **`stuck_at_faults_exploratory`** — Combined `2% HRS + 2% LRS` fixed faults. *(Optional split: run `2% HRS only` and `2% LRS only` via lightweight CLI/YAML script call if isolated fault-rail comparison is approved.)*

### Batch E3 — Combined Stress Scenario (`1` scenario, `~0.5 hour`)
8. **`combined_nonidealities_exploratory`** — All six mechanisms simultaneously enabled.

**Proposed Command Template (Do Not Execute in Stage 1):**
```powershell
# Example Batch E1 command (sequential, CUDA, seed 42):
$t0 = Get-Date
.\.venv\Scripts\python.exe -m experiments.nonidealities.run_nonidealities `
  --config configs/canonical_nonidealities_28.yaml `
  --seed 42 `
  --run-name canon28_nonid_s42 `
  --scenarios finite_states_16 d2d_variability_si_0_35 si_16states_plus_d2d
Write-Output ("RUN_EXIT=" + $LASTEXITCODE + " RUN_SECONDS=" + [math]::Round(((Get-Date) - $t0).TotalSeconds, 3))
```
*(Note: If running E1, E2, E3 sequentially under separate `--run-name` values — e.g. `canon28_nonid_s42_si`, `canon28_nonid_s42_exp`, `canon28_nonid_s42_comb` — avoids overwriting `nonideality_comparison.json/.csv/.png` on subsequent invocations of `run_nonidealities.py`!)*

---

## 13. Expected Output Paths

For any `--run-name <rn>` and scenario `<sc>`:
- Run logs & snapshots: `experiments/nonidealities/runs/<rn>/<sc>/{train.log, config_snapshot.yaml, scenario_summary.json}`
- Tables: `results/tables/<rn>/<sc>/{evaluation_summary.json, training_history.csv, per_class_metrics.csv}` and suite-level `results/tables/<rn>/{nonideality_comparison.json, nonideality_comparison.csv}`
- Plots: `results/plots/<rn>/nonideality_comparison.png`
- Checkpoints: `checkpoints/<rn>/<sc>/{best.pt, last.pt}`

---

## 14. Critical Risks & Unresolved Questions

1. **Suite overwrite hazard in `run_nonidealities.py`:** Passing the same `--run-name` across multiple `--scenarios` invocations overwrites `nonideality_comparison.json`, `nonideality_comparison.csv`, and `nonideality_comparison.png` with only the last invocation's list (lines `405–466`). **Mitigation:** Either execute selected scenarios in one command or use distinct batch `--run-name` values (`..._si`, `..._exp`, `..._comb`).
2. **Default config fallback hazard:** Invoking `run_nonidealities.py` without `--config configs/canonical_nonidealities_28.yaml` runs a non-canonical `14×14`, no-pooling (`flatten=320`), `54k/6k/10k`, `w_max=1.0`, `lr=0.02` configuration.
3. **Global drift clock interpretation:** Because `elapsed_time_s` increments per minibatch (`~782,000 s` at Ep `100`), drift acts globally across both branches rather than resetting on cell re-programming.
4. **Isolated HRS vs. LRS faults & Phase D `14×14` coverage:** Whether to add isolated `2% HRS` / `2% LRS` runs alongside `stuck_at_faults_exploratory` (and whether to keep Phase E strictly `28×28` vs. adding a `canonical_nonidealities_14.yaml` later) requires explicit approval before Stage 2.
5. **No post-training inference-only mode:** If inference-only degradation of Phase D `D4 best.pt` is desired in addition to nonideality-aware retraining, that would require an explicit small inference-evaluation extension before execution.

---

## 15. Stage 2 Approved Configuration & Batch Structure (`configs/phase_e_nonidealities_28.yaml`)

Following Stage 1 review, [`configs/phase_e_nonidealities_28.yaml`](../../configs/phase_e_nonidealities_28.yaml) preserves `canonical_nonidealities_28.yaml` and `rram_nonidealities.yaml` untouched while defining the complete 11-scenario matrix across three gated execution batches (`seed = 42`, `split_seed = 42`, `28×28`, `50k/10k/10k`, `100` epochs):

- **Batch E1 (`--run-name canon28_nonid_e1_s42`):** `ideal_rram_reference`, `finite_states_16`, `d2d_variability_si_0_35`, `si_16states_plus_d2d` (stop for review after E1).
- **Batch E2 (`--run-name canon28_nonid_e2_s42`):** `c2c_variability_exploratory`, `read_noise_exploratory`, `conductance_drift_exploratory` *(explicitly classified as an exploratory global-clock stress test, not a physically validated per-cell retention model)*, `stuck_at_hrs_only_2pct`, `stuck_at_lrs_only_2pct`, `stuck_at_faults_exploratory` (stop for review after E2).
- **Batch E3 (`--run-name canon28_nonid_e3_s42`):** `combined_nonidealities_exploratory`.
- **Repeated Read-Noise Evaluation Protocol (Part 5):** For read-noise scenarios (`read_noise_exploratory`, `combined_nonidealities_exploratory`), `evaluate_rram_model()` consumes `updater.nonideality_engine._read_gen` transiently without mutating stored `g_pos`/`g_neg`. Therefore, repeated test evaluations on the saved `best.pt` checkpoint across `≥ 5` independent fixed seeds (`_read_gen.manual_seed(read_seed)`) can be run post-hoc via a read-only script without retraining or modifying evaluation code.
