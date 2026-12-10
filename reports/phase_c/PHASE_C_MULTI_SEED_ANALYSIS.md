# Phase C Multi-Seed Baseline Analysis (Seeds 42, 43, and 44)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Git Commit (`s42` / `s43–s44`):** `f05a5c4` (seed 42) / `481cf5a` (seeds 43–44; doc-only diff between commits, clean working tree at execution)  
**Hardware:** Windows workstation, Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  
**Sample Size & Dispersion Convention:** **`N = 3` random seeds (`42, 43, 44`)** per architecture; all reported `±` dispersion values use **sample standard deviation (`ddof = 1`, divisor `N - 1 = 2`)**. With `N = 3`, **no formal statistical significance is claimed**.

---

## 1. Executive Summary

All six canonical floating-point (FP32) software CNN baseline runs (`2` architectures × `3` runtime seeds) completed `100` full epochs on CUDA over identical disjoint MNIST partitions (`50,000` train / `10,000` validation / `10,000` isolated test; `split_seed = 42` fixed across all runs):

- **Canonical `28×28` CNN (`18,740` parameters; `605 → 30 → 10`):**
  - Test accuracy: **`98.39% ± 0.05%`** (`98.35%`, `98.39%`, `98.44%`; range `0.09 pp`).
  - Best validation accuracy: **`98.58% ± 0.03%`** (`98.61%`, `98.55%`, `98.58%`), selected at Epoch `53.0 ± 33.2` (`68`, `15`, `76`).
  - Test cross-entropy loss (`best.pt`): **`0.087515 ± 0.032268`** (`0.115504`, `0.052220`, `0.094822`).
- **Canonical `14×14` CNN (`2,990` parameters; `80 → 30 → 10`):**
  - Test accuracy: **`97.79% ± 0.28%`** (`97.53%`, `98.08%`, `97.75%`; range `0.55 pp`).
  - Best validation accuracy: **`97.79% ± 0.18%`** (`97.60%`, `97.96%`, `97.82%`), selected at Epoch `74.3 ± 2.1` (`75`, `76`, `72`).
  - Test cross-entropy loss (`best.pt`): **`0.078057 ± 0.011500`** (`0.089842`, `0.066866`, `0.077463`).
- **Paired Per-Seed Gap (`28×28 − 14×14`):** `28×28` outperformed `14×14` on test accuracy in all three seeds by **`+0.61 ± 0.27 pp`** (`+0.82 pp`, `+0.31 pp`, `+0.69 pp`), and on best validation accuracy by **`+0.79 ± 0.21 pp`** (`+1.01 pp`, `+0.59 pp`, `+0.76 pp`), using `6.27×` more trainable parameters (`18,740` vs. `2,990`).

> **Scientific Integrity Notice:**
> - All six runs are **independently executed FP32 software baselines** using provisional choices (`Adam`, `lr = 0.001`, `CrossEntropyLoss`, `batch_size = 64`, `bilinear` `28→14` resize, `zero_one` scaling). None is claimed to be an exact reproduction of the paper's `98.24%` GPU CNN benchmark (*Nature Communications* 13, 3037, 2022, DOI: `10.1038/s41467-022-30519-w`).
> - The primary source's `14×14` (Main Text / Fig. 4g) vs. `28×28` / `605` (SI Table I Row 2) architecture discrepancy remains unresolved; neither candidate was selected or tuned using the isolated test set.
> - Only the `0.48 µm` MoS₂ device has digitised potentiation/depression curves (`fig4e_mos2_0.48um_pd.csv`), and no RRAM constraints were enabled in Phase C.

---

## 2. Pre-Flight & Experimental Invariants

Before executing seeds `43` and `44`, repository and environment checks confirmed:
- Branch `main`, synced with `origin/main` at `481cf5a156f2e07509ee22a12042cde35ca5a52e`, clean working tree.
- Full unit test suite: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — **`Ran 78 tests in 15.439s` (`OK`, 0 failures, 0 skipped)**.
- CUDA device: `NVIDIA RTX 4000 Ada Generation Laptop GPU`; MNIST IDX files (`60,000` `28×28` uint8 training images/labels, `10,000` test images/labels) intact.
- Verified invariants across all 6 `config_snapshot.yaml` and `evaluation_summary.json` files:
  - Fixed disjoint partitions: `train = 50,000`, `val = 10,000`, `test = 10,000`, `split_seed = 42`.
  - Fixed hyperparameters: `epochs = 100`, `batch_size = 64`, `optimizer = adam`, `learning_rate = 0.001`, `weight_decay = 0.0`, `loss_function = cross_entropy`, `deterministic = true`, `num_workers = 0`.
  - Runtime/shuffle seeds varied cleanly: `runtime.seed == data.shuffle_seed == 42 / 43 / 44` (`metadata.provenance.git.dirty = false` on all six runs).

---

## 3. Consolidated Six-Run Results Table

| Run Name | Arch | Seed (`split`) | Params | Best Ep | Best Val Acc | Min Val Loss (Ep) | Ep 100 Train / Val Acc | Ep 100 Val Loss | Test Acc (`best.pt`) | Test Errors (`/10k`) | Test Loss | Macro F1 | Wtd F1 | Process Runtime (s) | Log Span Train / Total (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `canon28_adam_s42` | `28×28` | `42` (`42`) | `18,740` | `68` | `98.61%` | `0.0580` (`19`) | `100.00% / 98.56%` | `0.1265` | `98.35%` | `165` | `0.115504` | `0.9834` | `0.9835` | `1,478.53` | `1,466 / 1,468` |
| `canon28_adam_s43` | `28×28` | `43` (`42`) | `18,740` | `15` | `98.55%` | `0.0586` (`16`) | `100.00% / 98.47%` | `0.1410` | `98.39%` | `161` | `0.052220` | `0.9839` | `0.9839` | `483.53` | `476 / 477` |
| `canon28_adam_s44` | `28×28` | `44` (`42`) | `18,740` | `76` | `98.58%` | `0.0532` (`11`) | `99.95% / 98.25%` | `0.1595` | `98.44%` | `156` | `0.094822` | `0.9843` | `0.9844` | `488.02` | `480 / 480` |
| `canon14_adam_s42` | `14×14` | `42` (`42`) | `2,990` | `75` | `97.60%` | `0.0873` (`58`) | `98.84% / 97.39%` | `0.0958` | `97.53%` | `247` | `0.089842` | `0.9751` | `0.9753` | `2,208.32` | `2,200 / 2,201` |
| `canon14_adam_s43` | `14×14` | `43` (`42`) | `2,990` | `76` | `97.96%` | `0.0760` (`46`) | `99.08% / 97.71%` | `0.0964` | `98.08%` | `192` | `0.066866` | `0.9807` | `0.9808` | `579.99` | `571 / 572` |
| `canon14_adam_s44` | `14×14` | `44` (`42`) | `2,990` | `72` | `97.82%` | `0.0804` (`72`) | `98.78% / 97.50%` | `0.0919` | `97.75%` | `225` | `0.077463` | `0.9772` | `0.9775` | `571.90` | `563 / 564` |

*(Notes: Peak GPU memory was not logged by `run_baseline.py` and is unavailable. "Process Runtime" was measured externally via PowerShell `Get-Date` around the Python subprocess; "Log Span Train / Total" measures elapsed logger timestamps from `Starting baseline CNN experiment` to `Epoch 100/100` and final `Isolated Test Evaluation` log lines.)*

---

## 4. Architecture-Level Summary (`N = 3`, Mean ± Sample Std `ddof = 1`)

| Metric | `28×28` (`18,740` params) Mean ± SD (`ddof=1`) | `28×28` Min – Max | `14×14` (`2,990` params) Mean ± SD (`ddof=1`) | `14×14` Min – Max |
|---|---|---|---|---|
| **Test Accuracy (%)** | **`98.39% ± 0.05%`** | `98.35% – 98.44%` | **`97.79% ± 0.28%`** | `97.53% – 98.08%` |
| **Test Loss (`best.pt`)** | `0.087515 ± 0.032268` | `0.052220 – 0.115504` | `0.078057 ± 0.011500` | `0.066866 – 0.089842` |
| **Best Validation Accuracy (%)** | **`98.58% ± 0.03%`** | `98.55% – 98.61%` | **`97.79% ± 0.18%`** | `97.60% – 97.96%` |
| **Best Validation Epoch** | `53.0 ± 33.2` | `15 – 76` | `74.3 ± 2.1` | `72 – 76` |
| **Min Validation Loss** | `0.056585 ± 0.002988` | `0.053152 – 0.058596` | `0.081218 ± 0.005673` | `0.076021 – 0.087269` |
| **Min Val Loss Epoch** | `15.3 ± 4.0` | `11 – 19` | `58.7 ± 13.0` | `46 – 72` |
| **Macro F1** | `0.9839 ± 0.0004` | `0.9834 – 0.9843` | `0.9777 ± 0.0028` | `0.9751 – 0.9807` |
| **Weighted F1** | `0.9839 ± 0.0004` | `0.9835 – 0.9844` | `0.9779 ± 0.0028` | `0.9753 – 0.9808` |
| **Epoch 100 Train Accuracy (%)** | `99.98% ± 0.03%` | `99.95% – 100.00%` | `98.90% ± 0.16%` | `98.78% – 99.08%` |
| **Epoch 100 Val Accuracy (%)** | `98.43% ± 0.16%` | `98.25% – 98.56%` | `97.53% ± 0.16%` | `97.39% – 97.71%` |
| **Epoch 100 Val Loss** | `0.1423 ± 0.0166` | `0.1265 – 0.1595` | `0.0947 ± 0.0024` | `0.0919 – 0.0964` |
| **Process Runtime (s)** | `816.69 ± 573.17` | `483.53 – 1,478.53` | `1,120.07 ± 942.46` | `571.90 – 2,208.32` |
| **Log Train Span (s)** | `807.3 ± 570.4` | `476 – 1,466` | `1,111.3 ± 942.8` | `563 – 2,200` |

### Paired Per-Seed Architecture Comparison (`28×28 − 14×14`)

| Seed | Test Acc Gap (`pp`) | Best Val Acc Gap (`pp`) | Test Loss Diff |
|---|---:|---:|---:|
| `42` | `+0.82` | `+1.01` | `+0.025662` |
| `43` | `+0.31` | `+0.59` | `-0.014645` |
| `44` | `+0.69` | `+0.76` | `+0.017359` |
| **Mean ± SD (`ddof=1`)** | **`+0.61 ± 0.27`** | **`+0.79 ± 0.21`** | `+0.009459 ± 0.021287` |

---

## 5. Cross-Seed Observations & Scientific Analysis

### 5.1 Accuracy Variability & Parameter Efficiency
- **`28×28` (`18,740` params)** is remarkably tight across seeds: test accuracy spans just `0.09 pp` (`98.35%–98.44%`, SD `0.05 pp`) and best validation accuracy spans `0.06 pp` (`98.55%–98.61%`, SD `0.03 pp`).
- **`14×14` (`2,990` params)** exhibits **`6.1×` higher test-accuracy sample SD** (`0.28 pp`, spanning `97.53%–98.08%`), showing greater sensitivity to initialization/batch order when compressed to a `(5, 4, 4) = 80`-dimensional bottleneck.
- **Paired gap consistency:** `28×28` beats `14×14` on test and validation accuracy in every seed (`+0.31` to `+0.82 pp` test; `+0.59` to `+1.01 pp` val), at `6.27×` parameter count (`18,740` vs. `2,990`). Even at its best seed (`43`, `98.08%`), `14×14` remains `0.31 pp` below its paired `28×28` counterpart (`98.39%`).

### 5.2 Calibration, Late-Epoch Overconfidence & Checkpoint Selection Timing
- **Consistent `val_loss` rebound in `28×28` across all 3 seeds:** Across seeds `42`, `43`, and `44`, `28×28` reaches its minimum validation cross-entropy early — **Epoch `19` (`0.0580`), Epoch `16` (`0.0586`), and Epoch `11` (`0.0532`)** (`mean = 15.3 ± 4.0`) — while `train_accuracy` reaches `99.95%–100.00%` by Epoch `100` and `val_loss` climbs monotonically to **`0.1265–0.1595`** (`mean = 0.1423 ± 0.0166`).
- **Why `28×28` test loss varies widely (`0.0522` to `0.1155`):** Selecting `best.pt` strictly by `val_accuracy` creates high variance in chosen epoch (`68`, `15`, `76`; SD `33.2` epochs) because validation accuracy plateaus near `~98.5–98.6%` for `60+` epochs while validation cross-entropy steadily climbs. When accuracy happens to peak early (`canon28_adam_s43` at Epoch `15`), `best.pt` is well calibrated (`test_loss = 0.052220`); when a tiny `val_accuracy` tie-break occurs late (`s42` ep `68`, `s44` ep `76`), `test_loss` nearly doubles (`0.115504`, `0.094822`) without hurting test accuracy.
- **Behavior in `14×14`:** Because `14×14` never saturates training accuracy (`98.78%–99.08%` at Epoch `100`), its minimum `val_loss` occurs much later (`46–72`, `mean = 58.7 ± 13.0`), `best_epoch` is tightly grouped (`72–76`, `mean = 74.3 ± 2.1`), and Epoch 100 `val_loss` barely drifts (`0.0919–0.0964`). Consequently, **`14×14` achieves lower mean test cross-entropy (`0.0781` vs. `0.0875`) than `28×28` despite lower accuracy**.

### 5.3 Per-Class Consistency & Aggregate Confusion Patterns (`N = 3` seeds, `30,000` test evaluations per arch)

| Digit | `28×28` Mean Acc ± SD (%) | `28×28` Mean F1 ± SD | `14×14` Mean Acc ± SD (%) | `14×14` Mean F1 ± SD | Mean Acc Gap (`28 - 14`) |
|---|---|---|---|---|---|
| `0` | `98.88% ± 0.10%` | `0.9859 ± 0.0003` | `98.44% ± 0.24%` | `0.9839 ± 0.0043` | `+0.44 pp` |
| `1` | **`99.03% ± 0.46%`** | **`0.9913 ± 0.0018`** | `98.59% ± 1.15%` | **`0.9885 ± 0.0051`** | `+0.44 pp` |
| `2` | `98.22% ± 0.31%` | `0.9797 ± 0.0037` | `97.71% ± 0.40%` | `0.9761 ± 0.0022` | `+0.51 pp` |
| `3` | `98.61% ± 0.26%` | `0.9837 ± 0.0037` | `97.92% ± 0.65%` | `0.9733 ± 0.0047` | `+0.69 pp` |
| `4` | `98.47% ± 0.41%` | `0.9877 ± 0.0023` | `97.96% ± 0.37%` | `0.9816 ± 0.0018` | `+0.51 pp` |
| `5` | `98.17% ± 0.17%` | `0.9833 ± 0.0021` | `97.76% ± 0.45%` | **`0.9698 ± 0.0059`** | `+0.41 pp` |
| `6` | `98.47% ± 0.37%` | `0.9871 ± 0.0026` | `98.16% ± 0.64%` | `0.9834 ± 0.0042` | `+0.31 pp` |
| `7` | `98.35% ± 0.26%` | `0.9828 ± 0.0023` | `97.50% ± 0.30%` | `0.9787 ± 0.0010` | `+0.85 pp` |
| `8` | `97.95% ± 0.27%` | **`0.9776 ± 0.0023`** | **`96.78% ± 0.89%`** | `0.9703 ± 0.0066` | **`+1.17 pp`** |
| `9` | **`97.69% ± 0.76%`** | `0.9793 ± 0.0031` | `96.96% ± 0.49%` | `0.9712 ± 0.0009` | `+0.73 pp` |

- **Per-class patterns across seeds:**
  - `28×28` exceeds `14×14` on **mean accuracy and mean F1 for every single digit `0–9`**.
  - Digit `1` has the highest mean F1 in both architectures (`0.9913` vs. `0.9885`), though `14×14` shows a high single-seed dip in seed `42` (`97.27%`, driving SD `1.15%`) that did not recur in seeds `43` (`99.38%`) and `44` (`99.12%`).
  - The largest persistent `14×14` accuracy penalty occurs on **digit `8` (`96.78% ± 0.89%` vs. `97.95% ± 0.27%`, gap `+1.17 pp`)** and **digit `7` (`+0.85 pp`)**, and digit `5` carries the lowest mean F1 in `14×14` (`0.9698 ± 0.0059`).
- **Cumulative Confusion Matrix Sums (`30,000` test evaluations per architecture):**
  - **`28×28` (`482` total errors, `1.61%`):** Top pairs are `7 → 2` (`26`), `5 → 3` (`23`), `4 → 9` (`23`), `9 → 7` (`16`), `9 → 8` (`15`), `6 → 0` (`15`), `8 → 9` (`14`), `3 → 2` (`13`).
  - **`14×14` (`664` total errors, `2.21%`, `+182` errors):** Top pairs are `5 → 3` (`30`), `7 → 2` (`29`), `4 → 9` (`29`), `8 → 3` (`26`), `3 → 5` (`26`), `9 → 4` (`23`), `9 → 5` (`22`), `6 → 5` (`20`). Notably, `14×14` amplifies bidirectional stroke/loop confusions (`3 ↔ 5`: `56` total vs. `31` in `28×28`; `8 → 3`: `26`; `9 → 4`: `23`). The seed-42 spike of `1 → 8` (`14` cases) was specific to seed `42` rather than a universal three-seed top error.

### 5.4 Runtime Observations
- Seeds `43` and `44` completed ~`3×` faster (`483.5–488.0 s` for `28×28`; `571.9–580.0 s` for `14×14`) than the earlier seed-42 session (`1,478.5 s` and `2,208.3 s`), which dominates the 3-seed runtime standard deviations (`± 573 s` and `± 942 s`).
- Crucially, within every seed session, **`14×14` consistently took longer than `28×28`** (`+729.8 s` on `s42`, `+96.5 s` on `s43`, `+83.9 s` on `s44`), matching the observed per-sample CPU `F.interpolate(..., mode="bilinear")` overhead at `num_workers = 0`.
- Process wall-clock time exceeded log total span by only `7–12 s` per run (Python interpreter startup, config/data init, and plot-save teardown).

---

## 6. Reproducibility & Artifact Audit Across All Six Runs

Verified directly via Python inspection of every run:
- `checkpoints/<run>/{best,last}.pt`: All `12` checkpoints load cleanly on CPU, contain `model_state_dict`, `optimizer_state_dict`, and `rng_state`; `best.pt['epoch']` matches `evaluation_summary.json['metadata']['best_epoch']` and `last.pt['epoch'] == 100`.
- `results/tables/<run>/training_history.csv`: All `6` files have `100` non-NaN epoch rows.
- `results/tables/<run>/evaluation_summary.json` & `per_class_metrics.csv`: Verified `num_samples = 10,000`, `split_counts = {train: 50000, val: 10000, test: 10000}`, matching runtime/shuffle seeds (`42 / 43 / 44`) and fixed `split_seed = 42`.
- `results/plots/<run>/`: All `18` PNGs (`accuracy_curve`, `loss_curve`, `confusion_matrix`) generated and visually verified on representative new runs.
- `experiments/baseline/runs/<run>/`: All `config_snapshot.yaml` and `train.log` files intact; `git.dirty = false` recorded for every run.
- Checkpoints, `results/`, and `experiments/**/runs/` remain excluded from Git tracking per `.gitignore`.

---

## 7. Phase C Closure & Readiness for Phase D

Phase C multi-seed ideal baselines are complete, verified, and deterministic:
- **`28×28` canonical baseline (`N=3`):** `98.39% ± 0.05%` test accuracy (`18,740` params).
- **`14×14` canonical baseline (`N=3`):** `97.79% ± 0.28%` test accuracy (`2,990` params).
- Both architectures remain viable, well-characterized software references for subsequent Phase D RRAM-constrained training comparisons upon explicit user approval.
