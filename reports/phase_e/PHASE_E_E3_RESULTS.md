# Phase E — Batch E3 Results: Combined Nonidealities Stress Test (`28×28`, `0.48 µm` MoS₂ RRAM)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Execution Git Commit:** `344ff6af4097bf1c1d58312b2c7a7a4fc30d8312` (`main`, `dirty = false`)  
**Configuration:** [`configs/phase_e_nonidealities_28.yaml`](../../configs/phase_e_nonidealities_28.yaml) (`--seed 42 --run-name canon28_nonid_e3_s42 --scenarios combined_nonidealities_exploratory`)  
**Hardware & Software:** Windows workstation, Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  

---

## 1. Executive Summary (Batch E3)

Batch E3 executed the final Phase E nonideality experiment — **`combined_nonidealities_exploratory`** — with **all six device nonideality mechanisms active simultaneously** over `100` full epochs of nonideality-aware training (`28×28 → 605 → 30 → 10`, `18,740` params, `50,000 / 10,000 / 10,000` disjoint MNIST splits, `seed = 42`, `split_seed = 42`, `w_max = 0.5`, `lr = 0.5`, stochastic integer pulses, fitted `0.48 µm` MoS₂ model):

- **Training & Best Validation:** Epoch `1` started at `90.48% train / 94.82% val`; best validation accuracy **`98.37%`** occurred at **Epoch `54`** (`min val_loss = 0.0566` at Epoch `91`; Epoch `100`: `99.23% train / 97.95% val`).
- **Isolated Test Performance (`best.pt` @ Ep `54`):** **`98.32%`** test accuracy (`168` errors out of `10,000`), **`test_loss = 0.052935`**, Macro F1 **`0.9831`**, Weighted F1 **`0.9832`**.
- **Repeated 5-Seed Read-Noise Test Evaluation (`best.pt` fixed, stored conductances unmutated):** Across `read_seed = 6001..6005`, test accuracy measured **`98.296% ± 0.027%`** (`98.27%–98.34%`, `test_loss = 0.053015 ± 0.000324`, `ddof = 1`).
- **Runtime:** `2,810.36 s` internal scenario timer (`2,816.478 s` external process timer). Peak GPU memory is unavailable (not logged by `run_nonidealities.py`).

> **Scientific Integrity & Scope Distinction:**
> - **Nonideality-aware training on a single seed (`seed = 42`):** E3 tests closed-loop adaptation when all six mechanisms operate continuously from Epoch `1`, **not** unadapted inference on a hardware array and **not** a statistically significant multi-seed proof.
> - **Exploratory global-clock drift stress test:** As in E2, the `drift` module (`ν = 0.02`, `10 s/step`) advances one global scalar clock across minibatches rather than tracking per-cell write age; it is **not** a physically validated per-cell retention model.
> - **Simulation scope:** Only `0.48 µm` Fig. 4e P/D data (`V_read = 0.1 V` provisional, fitted parameters) are used; no physical hardware CNN demonstration or exact reproduction of the published `98.02%` CNN is claimed.

---

## 2. Exact Scenario Configuration & Derived Seeds

All six mechanisms enabled simultaneously under [`configs/phase_e_nonidealities_28.yaml`](../../configs/phase_e_nonidealities_28.yaml):

| Mechanism | Parameters | Derived Seed | Storage vs. Readout Effect |
|---|---|---|---|
| `state_quantization` | `enabled = true`, `num_states = 16` | Deterministic | Transient read-time quantization only (`stored` untouched) |
| `d2d_variability` | `enabled = true`, `gaussian`, `σ/μ = 0.35`, `resample_each_step = false` | `1042` | Static per-cell scale fixed at init; transient readout |
| `c2c_variability` | `enabled = true`, `gaussian`, `scale = 0.05`, `relative = true` | `2042` | **Permanent** perturbation on pulsed writes (`pulses > 0`) |
| `read_noise` | `enabled = true`, `mode = relative`, `σ = 0.02` | `3042` | Transient forward-pass noise during train, val, and test |
| `drift` *(stress test)* | `enabled = true`, `ν = 0.02`, `t0_s = 1.0`, `time_per_step_s = 10.0` | Deterministic clock | Transient global-clock decay on readout |
| `stuck_at_faults` | `enabled = true`, `stuck_hrs_fraction = 0.02`, `stuck_lrs_fraction = 0.02` | `4042` | **Permanent** fixed fault masks pinned to `G_min` / `G_max` |

---

## 3. Comprehensive E3 Diagnostics (`best.pt` vs. `last.pt`)

### A. Pulse, Quantization, D2D, Drift & Fault Realizations
- **Pulse activity (`100` epochs):** `mean_pulses_applied = 0.0264`, `mean_nonzero_pulse_fraction = 2.56%` (`Ep 1: 0.0528 / 4.9%`, `Ep 100: 0.0228 / 2.2%`), matching E2 C2C (`0.0266 / 2.51%`) as permanent write noise requires continual corrective pulses.
- **16-state read-time quantization error (`best.pt`):** `quantization_rmse_uS = 5.6742 µS` (`max = 10.3818 µS`), `effective_weight_rmse = 0.013083` (`max = 0.033249`).
- **Realized D2D scaling factors (`37,390` cells, fixed init → Ep `100`):** `mean = 1.0004`, `std = 0.3514`, `max = 2.3636`, `0.23%` clipped at `0.0`.
- **Realized stuck-at faults (`37,390` cells, mutually exclusive, fixed & strictly pinned):** `HRS = 786` (`2.102%` at `G_min = 13.8783 µS`), `LRS = 782` (`2.091%` at `G_max = 325.3347 µS`), total `1,568 / 37,390` (`4.194%`).
- **Global-clock drift state:**
  - `best.pt` (`Ep 54`): `elapsed_time_s = 422,281.0 s` (`~4.89 days`), decay factor `(422281)^(-0.02) = 0.7718` (`-22.82%`).
  - `last.pt` (`Ep 100`): `elapsed_time_s = 782,001.0 s` (`~9.05 days`), decay factor `(782001)^(-0.02) = 0.7623` (`-23.77%`).

### B. Conductance, Effective Weight & Saturation Summary

| Checkpoint | `G⁺` Mean ± SD (µS) | `G⁻` Mean ± SD (µS) | `at_Gmin` | `at_Gmax` | `\|W_nom\| ≥ 0.5` | `W_nom` SD | `W_eff(fwd)` SD |
|---|---|---|---:|---:|---:|---:|---:|
| `best.pt` (`Ep 54`) | `195.06 ± 107.19` | `198.94 ± 106.55` | `3.86%` | `5.98%` | `3.84%` | `0.3029` | `0.2279` |
| `last.pt` (`Ep 100`) | `196.02 ± 112.53` | `200.77 ± 112.01` | `4.05%` | `6.39%` | `4.33%` | `0.3189` | `0.2338` |

### C. Stored Conductance Integrity & Repeated Read-Noise Test Evaluation
Evaluated `best.pt` across `N = 5` independent test-time `_read_gen` seeds (`6001–6005`):
- `6001`: `98.29%` (`0.053011`) | `6002`: `98.34%` (`0.052576`) | `6003`: `98.28%` (`0.052922`) | `6004`: `98.30%` (`0.053094`) | `6005`: `98.27%` (`0.053476`).
- **Repeated Read Summary (`N = 5`, `ddof = 1`):** **`98.296% ± 0.027%`**, `test_loss = 0.053015 ± 0.000324`. Stored `g_pos / g_neg` verified bit-exact before and after all five evaluations (`stored_conductance_unmutated = True`).

---

## 4. Scientific Comparison Across Phase C, Phase D & Phase E (`28×28`, `seed = 42`)

| Run / Scenario | Condition / Batch | Best Ep | Test Acc (`best.pt`) | Δ vs. `D4 / E1 ideal` (`97.67%`) | Test Loss | Macro F1 | Errors (`/10k`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `C1` (`canon28_adam_s42`) | Ideal FP32 `Adam` (`Phase C`) | `68` | `98.35%` | `+0.68 pp` | `0.115504` | `0.9834` | `165` |
| `D4` (`canon28_rram_discrete_s42`) | Clean discrete RRAM (`Phase D`) | `91` | `97.67%` | `0.00 pp` | `0.080077` | `0.9765` | `233` |
| `E1 ideal_rram_reference` | Clean discrete RRAM (`Phase E`) | `91` | `97.67%` | `0.00 pp` | `0.080077` | `0.9765` | `233` |
| `E1 finite_states_16` | `16` read-time states | `99` | `97.69%` | `+0.02 pp` | `0.085893` | `0.9768` | `231` |
| `E1 d2d_variability_si_0_35` | Static D2D `σ/μ = 0.35` | `50` | `98.05%` | `+0.38 pp` | `0.067654` | `0.9804` | `195` |
| `E1 si_16states_plus_d2d` | `16` states + D2D `0.35` | `48` | `98.12%` | `+0.45 pp` | `0.068013` | `0.9810` | `188` |
| `E2 c2c_variability_exploratory` | Permanent C2C (`0.05`) | `78` | **`97.21%`** | **`-0.46 pp`** | `0.093555` | `0.9719` | `279` |
| `E2 read_noise_exploratory` | Transient read noise (`0.02`) | `98` | `98.26%` | `+0.59 pp` | `0.066859` | `0.9825` | `174` |
| `E2 conductance_drift_exploratory` | Global-clock drift (`ν=0.02`) | `84` | **`98.56%`** | `+0.89 pp` | `0.052637` | `0.9855` | `144` |
| `E2 stuck_at_faults_exploratory` | `2%` HRS + `2%` LRS | `87` | `98.14%` | `+0.47 pp` | `0.062503` | `0.9812` | `186` |
| **`E3 combined_nonidealities_exploratory`** | **All 6 mechanisms combined** | **`54`** | **`98.32%`** | **`+0.65 pp`** | **`0.052935`** | **`0.9831`** | **`168`** |

### Interaction Analysis: Sub-Additive & Non-Additive Coupling
- Summing the six isolated test-accuracy deltas (`+0.02 + 0.38 - 0.46 + 0.59 + 0.89 + 0.47 = +1.89 pp`) would linearly predict `99.56%`; E3 actually achieves **`98.32%` (`+0.65 pp` over `ideal`)**, demonstrating **strongly sub-additive** non-linear coupling rather than additive superposition.
- **Mechanistic explanation from checkpoint diagnostics:** Even though C2C write noise degrades accuracy in isolation (`97.21%`, `W_nom std = 0.1995`), in E3 the combination of static D2D symmetry breaking (`Ep 1 = 90.48% / 94.82%`), global-clock drift weight-scale shrinkage (`0.7718` attenuation mapping `W_nom std = 0.3029` down to `W_eff(fwd) std = 0.2279`), and transient read-noise regularization allows the `18,695`-synapse array to compensate around `4.194%` stuck-at faults and C2C write jitter, yielding low test cross-entropy (`0.052935`) and balanced per-class accuracy.

---

## 5. Per-Class Performance & Confusion Matrix (`E3`, `10,000` Test Samples)

- **Per-class accuracy (`0–9`, %):** `98.47`, `99.21`, `97.97`, `98.51`, `98.88`, `97.76`, `98.43`, `98.25`, `97.23`, `98.32`.
- **Per-class F1 (`0–9`):** `0.9872`, `0.9899`, `0.9820`, `0.9837`, `0.9868`, `0.9792`, `0.9864`, `0.9806`, `0.9748`, `0.9802`.
- **Total test errors:** `168 / 10,000` (vs. `233` in `E1 ideal` and `165` in Phase `C1_s42`). Top confusion pairs: `7→2` (`8`), `5→3` (`8`), `8→9` (`7`), `4→9` (`7`), `2→7` (`7`), `0→6` (`6`).

---

## 6. Post-E3 Verification & Phase E Closure

- **Post-E3 unit test suite:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — **`Ran 78 tests in 16.953s` (`OK`, 0 failures, 0 skipped)**.
- **Phase E status:** All `11` scenarios across Batches E1 (`4`), E2 (`6`), and E3 (`1`) are executed, validated, and documented (`PHASE_E_EXPERIMENT_PLAN.md`, `PHASE_E_E1_RESULTS.md`, `PHASE_E_E2_RESULTS.md`, `PHASE_E_E3_RESULTS.md`).
- **Limitations restated:** Single-seed (`seed = 42`), nonideality-aware from-scratch retraining (not inference-only degradation), exploratory global-clock drift stress test (`not` per-cell retention), single `0.48 µm` digitised/fitted P/D model (`V_read = 0.1 V` provisional), and `28×28` architecture only.

**Stopped after Phase E Batch E3 — awaiting review and explicit authorisation before Phase F.**
