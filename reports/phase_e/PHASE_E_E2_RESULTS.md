# Phase E — Batch E2 Results: Exploratory Nonideality Mechanisms (`28×28`, `0.48 µm` MoS₂ RRAM)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Execution Git Commit:** `73db379aaa61be954afdcbd4e7fe953e4e12d6ad` (`main`, `dirty = false` on all six scenarios)  
**Configuration:** [`configs/phase_e_nonidealities_28.yaml`](../../configs/phase_e_nonidealities_28.yaml) (`--seed 42 --run-name canon28_nonid_e2_s42`)  
**Hardware & Software:** Windows workstation, Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  

---

## 1. Executive Summary (Batch E2)

Batch E2 executed all six sequential `100`-epoch **nonideality-aware retraining** experiments for exploratory device mechanisms (`28×28 → 605 → 30 → 10`, `18,740` params, `50,000 / 10,000 / 10,000` disjoint splits, `seed = 42`, `split_seed = 42`, stochastic integer pulses, `w_max = 0.5`, `lr = 0.5`):

1. **`c2c_variability_exploratory` (`scale = 0.05` relative Gaussian, `seed = 2042`):** Permanent write-step noise was the **only Batch E2 mechanism to degrade test accuracy below clean RRAM**, yielding **`97.21%`** (`best_ep = 78`, `best_val = 97.07%`, **`-0.46 pp`** vs. `E1 ideal` / `D4` `97.67%`, `test_loss = 0.093555`, `279` errors) and raising pulse traffic to `mean_nz = 2.51%`.
2. **`read_noise_exploratory` (`sigma = 0.02` relative, `seed = 3042`):** Transient forward-pass noise achieved **`98.26%`** (`best_ep = 98`, `best_val = 98.25%`, **`+0.59 pp`** vs. `ideal`, `test_loss = 0.066859`, `174` errors). Repeated test-time evaluation of `best.pt` across `N = 5` independent read-noise seeds (`6001–6005`, stored conductances verified unmutated) measured **`98.306% ± 0.040%`** (`test_loss = 0.066406 ± 0.000706`).
3. **`conductance_drift_exploratory` (global-clock stress test, `ν = 0.02`, `10 s/step`):** Under global minibatch clock attenuation (`elapsed_time_s = 656,881 s` at `best_ep = 84`, global decay factor `0.7650`, `-23.50%`), closed-loop retraining reached **`98.56%`** (`best_val = 98.42%`, **`+0.89 pp`** vs. `ideal`, `test_loss = 0.052637`, `144` errors).
4. **`stuck_at_hrs_only_2pct` (`786 / 37,390` cells = `2.102%` at `G_min`, `LRS = 0`, `seed = 4042`):** Reached **`97.99%`** (`best_ep = 55`, `best_val = 98.27%`, **`+0.32 pp`** vs. `ideal`, `test_loss = 0.075982`, `201` errors).
5. **`stuck_at_lrs_only_2pct` (`786 / 37,390` cells = `2.102%` at `G_max`, `HRS = 0`, `seed = 4042`):** Reached **`98.08%`** (`best_ep = 69`, `best_val = 97.92%`, **`+0.41 pp`** vs. `ideal`, `test_loss = 0.066679`, `192` errors).
6. **`stuck_at_faults_exploratory` (`786` HRS `2.102%` + `782` LRS `2.091%` = `4.194%` total, `seed = 4042`):** Reached **`98.14%`** (`best_ep = 87`, `best_val = 98.11%`, **`+0.47 pp`** vs. `ideal`, `test_loss = 0.062503`, `186` errors).

> **Scientific Integrity & Scope Distinction:**
> - **Nonideality-aware training, NOT inference-only injection:** All six primary results measure `100`-epoch closed-loop adaptation around each mechanism from Epoch `1` on single seed `42` (`N = 1`, no statistical significance claimed).
> - **Exploratory constants:** C2C (`0.05`), read noise (`0.02`), drift exponent (`ν = 0.02`, `10 s/step`), and `2%` stuck-at fractions are exploratory stress settings, not paper-measured constants.
> - **Drift caveat:** `conductance_drift_exploratory` uses a single global scalar clock advancing across minibatches and attenuating all cells regardless of write age — classified strictly as an **exploratory global-clock stress test**, not a physically validated retention model.

---

## 2. Configuration & Reproducibility Metadata

- **Commit & Tree:** `73db379aaa61be954afdcbd4e7fe953e4e12d6ad` (`main`, `git.dirty = false` recorded in all six `evaluation_summary.json` files).
- **Pre-flight unit tests:** `Ran 78 tests in 20.178s` (`OK`, `0` failures/skipped).
- **Invariants verified across all six scenarios:** `28×28` native input, `Conv(1→5, 7×7) → MaxPool(2,2) → Flatten(605) → FC(30) → FC(10)` (`18,740` params = `18,695` mapped + `45` digital FP32 biases), `50,000 / 10,000 / 10,000` disjoint MNIST splits (`split_seed = 42`), `seed = 42`, `epochs = 100`, `batch_size = 64`, `w_max = 0.5`, `lr = 0.5`, `stochastic` pulse rounding, `0.48 µm` fitted Fig. 4e model (`α_p = -0.7216`, `α_d = +0.4280`, `G ∈ [13.8783, 325.3347] µS`).
- **Derived mechanism seeds:** `D2D = 1042`, `C2C = 2042`, `ReadNoise = 3042`, `StuckAt = 4042` (only each scenario's target mechanism enabled).

---

## 3. Consolidated Batch E2 Results Table (`10,000` Isolated Test Samples)

| Scenario | Mechanism & Params | Best Ep | Best Val Acc | Ep `100` Train / Val Acc | Min Val Loss (Ep) | Test Acc (`best.pt`) | Δ vs. `E1 ideal` / `D4` (`97.67%`) | Test Loss | Macro F1 | Errors (`/10k`) | Runtime (s) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `c2c_variability_exploratory` | C2C Gaussian `scale=0.05` (`2042`) | `78` | `97.07%` | `97.23% / 95.49%` | `0.0989` (`91`) | **`97.21%`** | **`-0.46 pp`** | `0.093555` | `0.9719` | `279` | `41,992.42`* |
| `read_noise_exploratory` | Transient rel. noise `σ=0.02` (`3042`) | `98` | `98.25%` | `99.11% / 97.47%` | `0.0704` (`86`) | **`98.26%`** | `+0.59 pp` | `0.066859` | `0.9825` | `174` | `1,990.68` |
| `conductance_drift_exploratory` | Global-clock drift `ν=0.02`, `10 s/step` | `84` | `98.42%` | `99.07% / 97.83%` | `0.0550` (`63`) | **`98.56%`** | `+0.89 pp` | `0.052637` | `0.9855` | `144` | `1,888.97` |
| `stuck_at_hrs_only_2pct` | `2%` HRS (`G_min`) only (`4042`) | `55` | `98.27%` | `99.37% / 97.46%` | `0.0695` (`22`) | **`97.99%`** | `+0.32 pp` | `0.075982` | `0.9798` | `201` | `2,582.48` |
| `stuck_at_lrs_only_2pct` | `2%` LRS (`G_max`) only (`4042`) | `69` | `97.92%` | `97.32% / 94.35%` | `0.0744` (`69`) | **`98.08%`** | `+0.41 pp` | `0.066679` | `0.9806` | `192` | `3,016.57` |
| `stuck_at_faults_exploratory` | `2%` HRS + `2%` LRS (`4042`) | `87` | `98.11%` | `99.02% / 97.70%` | `0.0726` (`51`) | **`98.14%`** | `+0.47 pp` | `0.062503` | `0.9812` | `186` | `2,157.39` |

*\*Runtime note: `c2c_variability_exploratory` (`21:28:11 → 09:07:58`) spanned an overnight OS sleep/wake pause between Epoch `15` (`21:36:17`) and Epoch `16` (`08:14:14`, `max_ep_delta = 38,277 s`); excluding that `~10.63 hr` sleep interval gives `~3,715 s` active time. Peak GPU memory is unavailable (not logged by `run_nonidealities.py`).*

### Reference Comparison Table (`28×28`, `seed = 42`)
- **Vs. E1 `ideal_rram_reference` (`97.67%`) & Phase D4 (`canon28_rram_discrete_s42`, `97.67%`):** C2C drops `-0.46 pp`, whereas transient read noise (`+0.59 pp`), global-clock drift (`+0.89 pp`), and static stuck-at faults (`+0.32` to `+0.47 pp`) match or exceed `97.67%` after 100-epoch nonideality-aware training.
- **Vs. E1 SI scenarios (`finite_states_16 = 97.69%`, `D2D 0.35 = 98.05%`, `16s+D2D = 98.12%`):** Exploratory static fault scenarios (`97.99%–98.14%`) behave similarly to static D2D (`98.05%`), whereas permanent per-write C2C noise (`97.21%`) degrades accuracy below 16-state quantization (`97.69%`).
- **Vs. Phase C1 Ideal FP32 Adam (`98.35%` s42; 3-seed `98.39% ± 0.05%`):** Only `conductance_drift_exploratory` (`98.56%`) exceeds `C1_s42` on this single seed, with substantially lower test cross-entropy (`0.052637` vs. `0.115504` in `C1_s42`).

---

## 4. Conductance, Saturation & Fault Diagnostics (`best.pt` vs. `last.pt`)

| Scenario (`ckpt` @ Ep) | `G⁺` Mean ± SD (µS) | `G⁻` Mean ± SD (µS) | `at_Gmin` / `at_Gmax` | `\|W_nom\| ≥ 0.5` | `W_nom` SD | `W_eff(fwd)` SD | Mean `Pulses` (`NZ %`) | Realized Faults / Drift State |
|---|---|---|---|---|---|---|---|---|
| `c2c` `best` (`78`) | `181.53 ± 74.18` | `191.01 ± 72.65` | `0.86% / 2.11%` | `1.79%` | `0.1995` | `0.1995` | `0.0266` (`2.51%`) | Permanent write noise (`scale=0.05`) |
| `c2c` `last` (`100`) | `181.99 ± 74.30` | `191.35 ± 73.06` | `0.82% / 1.98%` | `1.61%` | `0.1994` | `0.1994` | — | — |
| `read_noise` `best` (`98`) | `194.96 ± 101.49` | `205.81 ± 98.49` | `2.28% / 5.76%` | `4.56%` | `0.2870` | `0.2870` | `0.0180` (`1.72%`) | Stored `G` unmutated on read |
| `read_noise` `last` (`100`) | `195.04 ± 101.55` | `205.84 ± 98.56` | `2.36% / 5.82%` | `4.74%` | `0.2871` | `0.2871` | — | — |
| `drift` `best` (`84`) | `196.64 ± 102.99` | `202.89 ± 101.42` | `2.43% / 6.08%` | `4.88%` | `0.2936` | **`0.2241`** | `0.0225` (`2.17%`) | `t = 656,881 s`, factor `0.7650` (`-23.50%`) |
| `drift` `last` (`100`) | `196.49 ± 104.62` | `203.79 ± 103.18` | `2.56% / 5.93%` | `5.13%` | `0.2987` | **`0.2272`** | — | `t = 782,001 s`, factor `0.7623` (`-23.77%`) |
| `hrs_only` `best` (`55`) | `194.43 ± 105.52` | `203.94 ± 103.68` | `4.21% / 5.77%` | `4.31%` | `0.2969` | `0.2969` | `0.0169` (`1.63%`) | `HRS = 786` (`2.102%`: `363 G+ / 423 G-`), `LRS = 0` |
| `hrs_only` `last` (`100`) | `195.91 ± 110.22` | `206.05 ± 107.91` | `4.73% / 6.51%` | `5.27%` | `0.3070` | `0.3070` | — | Fixed `HRS = 786` (`2.102%`), `LRS = 0` |
| `lrs_only` `best` (`69`) | `190.67 ± 90.75` | `203.18 ± 88.42` | `1.72% / 6.53%` | `3.46%` | `0.2496` | `0.2496` | `0.0214` (`2.02%`) | `HRS = 0`, `LRS = 786` (`2.102%`: `363 G+ / 423 G-`) |
| `lrs_only` `last` (`100`) | `189.86 ± 91.84` | `204.56 ± 89.64` | `2.00% / 7.35%` | `3.99%` | `0.2525` | `0.2525` | — | Fixed `HRS = 0`, `LRS = 786` (`2.102%`) |
| `hrs+lrs` `best` (`87`) | `192.65 ± 101.00` | `202.19 ± 99.15` | `4.15% / 7.26%` | `4.30%` | `0.2739` | `0.2739` | `0.0196` (`1.88%`) | `HRS = 786` (`2.102%`) + `LRS = 782` (`2.091%`) = `4.194%` |
| `hrs+lrs` `last` (`100`) | `192.80 ± 101.94` | `202.91 ± 100.13` | `4.22% / 7.24%` | `4.43%` | `0.2767` | `0.2767` | — | Fixed `1,568 / 37,390` (`4.194%`) |

---

## 5. Individual Mechanism & Repeated Read-Noise Analysis

### A. Permanent Write Perturbation (`c2c_variability_exploratory`)
- Unlike transient read noise, C2C noise (`scale = 0.05`) permanently corrupts `g_pos / g_neg` whenever `pulses > 0`, preventing fine late-epoch convergence (`train_acc = 97.23%`, `Ep 100 val = 95.49%`), inflating update frequency (`mean_nz = 2.51%`, `mean_pulses = 0.0266`), and compressing weight spread (`W_nom std = 0.1995` vs. `0.2332` ideal) because weights continuously fluctuate under permanent write variance.

### B. Transient Read Noise (`read_noise_exploratory`) & Repeated-Read Evaluation (Part 5)
- `read_noise` (`mode = relative`, `σ = 0.02`) was verified to perturb only forward views during training, validation, and testing (`prepare_forward_weights`) while leaving stored `g_pos / g_neg` untouched. During closed-loop training, transient `2%` forward noise regularized the network (`W_nom std = 0.2870`, fewer pulses `1.72%`) to `98.26%` test accuracy (`loss = 0.066859`).
- **Conditional Repeated Test Evaluation (`N = 5` independent seeds on saved `best.pt`, stored conductances verified unmutated):**

| Read-Noise Eval Seed | Test Accuracy (%) | Test Loss |
|---|---:|---:|
| Primary suite (`seed = 42` stream) | `98.26%` | `0.066859` |
| `read_seed = 6001` | `98.31%` | `0.065960` |
| `read_seed = 6002` | `98.36%` | `0.066657` |
| `read_seed = 6003` | `98.29%` | `0.066391` |
| `read_seed = 6004` | `98.32%` | `0.065586` |
| `read_seed = 6005` | `98.25%` | `0.067436` |
| **Repeated 5-Seed Mean ± SD (`ddof = 1`)** | **`98.306% ± 0.040%`** | **`0.066406 ± 0.000706`** |

*(These five evaluations measure test-time stochastic readout variance conditional on the fixed trained `best.pt` checkpoint without retraining.)*

### C. Exploratory Global-Clock Drift Stress Test (`conductance_drift_exploratory`)
- Advancing the single global scalar `elapsed_time_s` by `10.0 s` per minibatch (`782` steps/epoch) accumulated `t = 656,881 s` at Epoch `84` (`(t/t_0)^(-0.02) = 0.7650`) and `t = 782,001 s` at Epoch `100` (`0.7623`).
- Because both `G⁺` and `G⁻` shrink together by `~0.765`, `W_eff(fwd)` scales down smoothly (`std = 0.2241` vs. stored `W_nom std = 0.2936`) while digital biases (`map_biases = false`) stay unattenuated. Thus global-clock drift acted as progressive multiplicative weight-scale shrinkage rather than per-cell retention loss, yielding `98.56%` (`loss = 0.052637`).

### D. Fault Isolation: HRS-Only vs. LRS-Only vs. Combined Faults
- All fault masks were verified mutually exclusive (`0` overlaps across `37,390` cells), static (`best.pt == last.pt` fault masks), and strictly pinned to `G_min` / `G_max`:
  - `2% HRS-only`: `786 / 37,390` (`2.102%`: `363 G⁺`, `423 G⁻`), `at_Gmin = 4.21–4.73%`, test **`97.99%`**.
  - `2% LRS-only`: `786 / 37,390` (`2.102%`: `363 G⁺`, `423 G⁻`), `at_Gmax = 6.53–7.35%`, test **`98.08%`** (though `Ep 100 val` dipped to `94.35%`).
  - `2% HRS + 2% LRS`: `786` HRS (`2.102%`) + `782` LRS (`2.091%`) = `1,568 / 37,390` (`4.194%`), test **`98.14%`**.
- **Physical interpretation:** Because `18,695` differential weights provide high redundancy and each single-cell fault leaves its companion cell `(G⁻` or `G⁺)` programmable over `[G_min, G_max]`, fault-aware retraining compensates cleanly for `2%–4%` random array defects on seed `42` (even acting similarly to static DropConnect sparsity on `Ep 1`: `train_acc = 90.99–91.38%` vs. `85.93%` ideal). Note that **inference-only** fault injection without retraining would instead degrade accuracy sharply.

---

## 6. Per-Class Accuracy (%) & Confusion Summary (`10,000` Test Samples)

| Digit | `ideal` | `c2c` | `read_noise` | `drift` | `hrs_only` | `lrs_only` | `hrs+lrs` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0` | `98.67` | `98.47` | `99.59` | `99.59` | `99.49` | `99.29` | `98.37` |
| `1` | `99.21` | `98.85` | `99.47` | `99.38` | `97.62` | `99.65` | `99.03` |
| `2` | `98.06` | `96.71` | `98.84` | `98.93` | `99.03` | `98.06` | `98.74` |
| `3` | `97.92` | `96.53` | `99.41` | `98.91` | `96.73` | `98.22` | `98.71` |
| `4` | `97.25` | `98.68` | `98.88` | `98.68` | `97.76` | `99.69` | `99.08` |
| `5` | `96.41` | `97.76` | `98.21` | `98.43` | `98.54` | `97.53` | `96.75` |
| `6` | `98.02` | `97.39` | `97.91` | `97.39` | `97.70` | `98.12` | `98.12` |
| `7` | `97.37` | **`94.94`** | `96.89` | `98.93` | `98.54` | `97.96` | `98.05` |
| `8` | `96.82` | `95.28` | `96.20` | `97.84` | `97.43` | `95.89` | `97.43` |
| `9` | `96.63` | `97.42` | `97.03` | `97.32` | `97.13` | `96.13` | `96.83` |
| **Errors** | `233` | `279` | `174` | `144` | `201` | `192` | `186` |

Top confusion pairs: `c2c` (`8→0: 18`, `3→5: 18`, `7→9: 16`, `7→2: 15`), `read_noise` (`7→2: 14`, `9→4: 11`), `drift` (`6→0: 11`, `5→3: 9`), `hrs_only` (`3→5: 13`, `6→5: 10`), `lrs_only` (`7→2: 11`, `5→3: 11`), `hrs+lrs` (`9→4: 16`, `5→3: 11`).

---

## 7. Limitations, Unresolved Questions & Next Step

1. **Nonideality-aware training vs. unadapted inference:** Results show closed-loop compensation during `100`-epoch retraining (`seed = 42`), not post-training inference robustness when mapping pre-trained weights onto noisy/faulty hardware without retraining.
2. **Global drift clock artifact:** `conductance_drift_exploratory` scales all cells uniformly by `(t/t_0)^(-ν)` rather than tracking per-cell write age; per-cell retention remains deferred for future work.
3. **Single seed (`seed = 42`):** Small `0.3–0.9 pp` differences across `28×28` mechanisms cannot support statistical significance claims without multi-seed evaluation.
4. **Device scope:** Digitised P/D dynamics cover `0.48 µm` MoS₂ only (`V_read = 0.1 V` provisional); `1.20 / 2.40 µm` P/D curves remain unavailable.

**Stopped after Batch E2 — awaiting explicit review and approval before launching Batch E3 (`combined_nonidealities_exploratory`).**
