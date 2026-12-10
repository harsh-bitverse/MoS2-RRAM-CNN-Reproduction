# Phase C Report: Full Ideal CNN Baseline Experiments (Seed 42)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification (`MoS2-RRAM-CNN-Reproduction`)  
**Repository:** `https://github.com/harsh-bitverse/MoS2-RRAM-CNN-Reproduction`  
**Git Commit:** `f05a5c48aca36d6c87f5184b73d95e5c2ce98e08` (`main`, clean working tree at execution)  
**Hardware:** Windows workstation, Python `3.12.10`, PyTorch `2.14.1+cu132`, TorchVision `0.29.1+cu132`, CUDA `13.2`, `NVIDIA RTX 4000 Ada Generation Laptop GPU`  

---

## 1. Executive Summary

Phase C executed the two canonical floating-point (FP32) software CNN baseline experiments (`C1: canon28_adam_s42` and `C2: canon14_adam_s42`) sequentially for `100` full epochs on MNIST (`50,000` training / `10,000` validation / `10,000` isolated test samples) with random seed `42`.

- **Experiment C1 (`canon28_adam_s42`, 28×28 input, `18,740` parameters):** Completed `100` epochs in **`1,478.53 s`** (`~24.6 min`). Achieved best validation accuracy of **`98.61%`** at **Epoch `68`** and isolated test accuracy of **`98.35%`** (`test_loss = 0.115504`, Macro F1 = `0.9834`).
- **Experiment C2 (`canon14_adam_s42`, 14×14 input, `2,990` parameters):** Completed `100` epochs in **`2,208.32 s`** (`~36.8 min`). Achieved best validation accuracy of **`97.60%`** at **Epoch `75`** and isolated test accuracy of **`97.53%`** (`test_loss = 0.089842`, Macro F1 = `0.9751`).

> **Scientific Integrity & Scope Notice:**
> - **Independent Ideal Baselines:** Both C1 and C2 are independently executed software-only FP32 CNN baselines using our documented provisional hyperparameters (`Adam`, `lr = 0.001`, `CrossEntropyLoss`, `batch_size = 64`, `bilinear` resizing, `zero_one` scaling).
> - **Not an Exact Paper Reproduction:** Neither C1 nor C2 is claimed to be an exact reproduction of the paper's `98.24%` GPU benchmark (*Nature Communications* 13, 3037, 2022, DOI: `10.1038/s41467-022-30519-w`).
> - **Unresolved Architecture Conflict:** The paper's main text and Fig. 4g depict `28×28` inputs compressed to `14×14` (`~8×8 → ~4×4` maps), whereas Supplementary Table I Row 2 lists `CN: (7×7, 5, 1)` and `FC: 30×605` (mathematically matching `28×28 → 22×22 → 11×11`). This discrepancy remains unresolved in the primary source.
> - **Device Curve Scope:** At this stage of the project, only the **0.48 µm** MoS₂ flake size has digitised potentiation/depression curves (from Fig. 4e); no RRAM hardware constraints were active in Phase C.

---

## 2. Pre-Flight & Environment Verification

Before Experiment C1 started, the following checks were verified cleanly:
- **Git state:** Branch `main`, synced with `origin/main`, `HEAD = f05a5c48aca36d6c87f5184b73d95e5c2ce98e08`, clean working tree.
- **Unit test suite:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — **`Ran 78 tests in 16.419s` (`OK`, 0 failures, 0 skipped)**.
- **MNIST IDX integrity:** `src.data.inspect_idx --no-show` verified `60,000` `28×28` uint8 training images/labels (`magic 2051 / 2049`), pixel range `[0, 255]`, and disjoint `50,000 / 10,000 / 10,000` splitting (`val_fraction = 1/6`).

---

## 3. Experiment Configurations

Both runs merged `configs/base.yaml`, `configs/mnist.yaml`, `configs/model_cnn.yaml`, and their canonical Phase B YAML (`--seed 42`):

| Parameter | C1 (`canon28_adam_s42`) | C2 (`canon14_adam_s42`) | Provenance Status |
|---|---|---|---|
| Config file | [`configs/canonical_baseline_28.yaml`](../../configs/canonical_baseline_28.yaml) | [`configs/canonical_baseline_14.yaml`](../../configs/canonical_baseline_14.yaml) | Phase B canonical config |
| Input resolution (`H × W × C`) | `28 × 28 × 1` | `14 × 14 × 1` | `28×28` inferred from SI Table I `30×605`; `14×14` from Main Text / Fig. 4g |
| Downsampling & scaling | No resize (`28==28`), `zero_one` `[0, 1]` | `bilinear` interpolation, `zero_one` `[0, 1]` | Exploratory / provisional |
| `conv1` (`filters`, `kernel`, `stride`, `pad`) | `5`, `7×7`, `s=1`, `p=0` → `(5, 22, 22)` | `5`, `7×7`, `s=1`, `p=0` → `(5, 8, 8)` | Filters/kernel paper-reported; `s=1, p=0` inferred |
| `pool` (`MaxPool2d`) | `2×2`, `stride=2` → `(5, 11, 11)` | `2×2`, `stride=2` → `(5, 4, 4)` | Max-pool paper/SI-reported; `2×2, s=2` inferred |
| `flatten_dim` → `FC1` → `FC2` | `605 → 30 → 10` | `80 → 30 → 10` | `30` & `10` paper-reported; `605` SI Table I; `80` derived for `14×14` |
| Activations & biases | `ReLU`, `ReLU`, logits (`conv_bias=true, fc_bias=true`) | `ReLU`, `ReLU`, logits (`conv_bias=true, fc_bias=true`) | `ReLU` paper-reported; bias exploratory |
| Total trainable parameters | **`18,740`** (`18,695` W + `45` B) | **`2,990`** (`2,945` W + `45` B) | Exact derived count |
| Dataset split (`train / val / test`) | `50,000 / 10,000 / 10,000` (`split_seed=42`) | `50,000 / 10,000 / 10,000` (`split_seed=42`) | `50k` train paper-reported; `10k` val/test isolation |
| Epochs, optimizer, LR, batch size, loss | `100`, `Adam`, `0.001`, `64`, `CrossEntropyLoss` | `100`, `Adam`, `0.001`, `64`, `CrossEntropyLoss` | `100` epochs paper-reported; optimizer/LR/BS exploratory |
| Runtime & shuffle seed | `42` (`deterministic=true`, `num_workers=0`) | `42` (`deterministic=true`, `num_workers=0`) | Reproducibility seed |

---

## 4. Results Summary & Side-by-Side Comparison

| Metric | C1 (`canon28_adam_s42`) | C2 (`canon14_adam_s42`) | Difference (`C1 - C2`) |
|---|---|---|---|
| **Epochs completed** | `100 / 100` | `100 / 100` | `0` |
| **Total parameters** | `18,740` | `2,990` | `+15,750` (`6.27×`) |
| **Best validation epoch** | **Epoch `68`** | **Epoch `75`** | `-7` epochs |
| **Best validation accuracy** | **`98.61%`** (`0.9861`) | **`97.60%`** (`0.9760`) | `+1.01 pp` |
| **Min validation loss (epoch)** | `0.0580` (Epoch `19`) | `0.0873` (Epoch `58`) | `-0.0293` |
| **Final Epoch 100 train accuracy** | `100.00%` | `98.844%` | `+1.16 pp` |
| **Final Epoch 100 train loss** | `0.000036` | `0.036942` | `-0.0369` |
| **Final Epoch 100 val accuracy** | `98.56%` | `97.39%` | `+1.17 pp` |
| **Final Epoch 100 val loss** | `0.126458` | `0.095782` | `+0.0307` |
| **Test accuracy (from `best.pt`)** | **`98.35%`** (`0.9835`) | **`97.53%`** (`0.9753`) | **`+0.82 pp`** |
| **Test error count (`10,000` samples)** | `165` (`1.65%`) | `247` (`2.47%`) | `-82` errors (`-33.2%` rel.) |
| **Test cross-entropy loss (`best.pt`)** | `0.115504` | `0.089842` | `+0.025662` |
| **Macro Precision / Recall / F1** | `0.9835 / 0.9834 / 0.9834` | `0.9750 / 0.9754 / 0.9751` | `+0.0085 / +0.0080 / +0.0083` |
| **Weighted F1** | `0.9835` | `0.9753` | `+0.0082` |
| **Wall-clock process runtime** | **`1,478.53 s`** (`~24.6 min`) | **`2,208.32 s`** (`~36.8 min`) | `-729.79 s` (`C2 +49.4%`) |
| **Peak GPU memory** | Unavailable (not logged) | Unavailable (not logged) | — |

---

## 5. Training & Convergence Analysis

### Observed Trajectories (`training_history.csv`)

- **C1 (`canon28_adam_s42`):**
  - Rapid initial convergence: `train_acc` rises from `87.89%` (Epoch 1) to `97.90%` (Epoch 6) and `99.02%` (Epoch 16); `val_acc` reaches `94.24%` (Epoch 1), `98.26%` (Epoch 11), and peaks at `98.61%` (Epoch 68).
  - **Loss divergence / late-epoch overconfidence:** Validation cross-entropy reaches its minimum at **Epoch `19`** (`val_loss = 0.0580`, `val_acc = 98.37%`, `train_loss = 0.0264`). Between Epochs `19` and `100`, `train_loss` drops by three orders of magnitude to `0.000036` (`train_acc = 100.00%` at Epoch `68` and continuously at Epochs `96–100`), **while `val_loss` climbs steadily** to `0.1074` at Epoch `68`, spikes to `0.1600` at Epoch `93`, and ends at `0.1265` (`Epoch 100`). Even when `best.pt` is restored from Epoch `68`, `test_loss` is `0.115504`.
  - **Generalization gap (Train Acc − Val Acc):** `1.39 pp` at best validation Epoch `68` (`100.00% - 98.61%`) and `1.44 pp` at Epoch `100` (`100.00% - 98.56%`).
- **C2 (`canon14_adam_s42`):**
  - Slower initial climb due to smaller capacity and coarser `14×14` inputs: `train_acc` goes from `79.26%` (Epoch 1) to `96.13%` (Epoch 7) and `97.58%` (Epoch 20), reaching only `98.844%` at Epoch `100` (never saturating at `100%`).
  - Validation loss declines smoothly without severe late-epoch rebound: minimum `val_loss = 0.0873` occurs much later at **Epoch `58`** (`val_acc = 97.45%`), and stays near `0.0892` (`best.pt`, Epoch `75`, `val_acc = 97.60%`) and `0.0958` (Epoch `100`, `val_acc = 97.39%`).
  - **Generalization gap:** `1.06 pp` at Epoch `75` (`98.66% - 97.60%`) and `1.45 pp` at Epoch `100` (`98.84% - 97.39%`).

### Separation of Observation vs. Interpretation

- **Observed:** C1 exhibits rising validation cross-entropy after Epoch `19` alongside near-zero training loss (`0.000036` at Epoch `100`), whereas validation accuracy remains stable around `98.3–98.6%` and test cross-entropy (`0.1155`) exceeds C2's (`0.0898`). C2 plateaus in both training (`98.84%`) and validation (`~97.5%`) accuracy with flat late-epoch validation loss.
- **Interpretation:** With unregularized `Adam` (`weight_decay = 0.0`) and `18,740` parameters (`FC1` has `18,150` weights), C1 achieves near-100% training separation and continues growing weight/logit magnitudes to drive cross-entropy toward `0`, increasing confidence on misclassified validation/test examples (late-epoch overconfidence rather than catastrophic accuracy collapse). Conversely, C2's `2,990`-parameter (`80`-feature) representation is capacity-limited and retains a natural bias–variance floor without severe logit inflation. *(Note: weight norms and logit entropy distributions were not separately logged, so logit magnitude growth is inferred from cross-entropy vs. accuracy divergence.)*

---

## 6. Per-Class Performance & Confusion Matrix Analysis

### Per-Class Test Metrics (`per_class_metrics.csv`)

| Digit | Support | C1 Acc (%) | C1 Precision | C1 Recall | C1 F1 | C2 Acc (%) | C2 Precision | C2 Recall | C2 F1 | Δ Acc (`C1 - C2`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `0` | `980` | `98.88%` | `0.9838` | `0.9888` | `0.9863` | `98.57%` | `0.9738` | `0.9857` | `0.9797` | `+0.31 pp` |
| `1` | `1,135` | **`99.30%`** | `0.9930` | `0.9930` | **`0.9930`** | `97.27%` | `0.9928` | `0.9727` | `0.9826` | **`+2.03 pp`** |
| `2` | `1,032` | `97.87%` | `0.9768` | `0.9787` | `0.9777` | `98.16%` | `0.9694` | `0.9816` | `0.9754` | `-0.29 pp` |
| `3` | `1,010` | `98.42%` | `0.9755` | `0.9842` | `0.9798` | `97.33%` | `0.9628` | `0.9733` | `0.9680` | `+1.09 pp` |
| `4` | `982` | `98.47%` | `0.9867` | `0.9847` | `0.9857` | `98.07%` | `0.9847` | `0.9807` | `0.9827` | `+0.40 pp` |
| `5` | `892` | `98.21%` | `0.9865` | `0.9821` | `0.9843` | `97.76%` | `0.9540` | `0.9776` | `0.9657` | `+0.45 pp` |
| `6` | `958` | `98.43%` | `0.9947` | `0.9843` | `0.9895` | `98.02%` | `0.9874` | `0.9802` | `0.9838` | `+0.41 pp` |
| `7` | `1,028` | `98.54%` | `0.9825` | `0.9854` | `0.9840` | `97.57%` | `0.9833` | `0.9757` | `0.9795` | `+0.97 pp` |
| `8` | `974` | `97.74%` | `0.9794` | `0.9774` | `0.9784` | **`96.00%`** | `0.9659` | `0.9600` | **`0.9629`** | **`+1.74 pp`** |
| `9` | `1,009` | **`97.52%`** | `0.9762` | `0.9752` | **`0.9757`** | `96.63%` | `0.9760` | `0.9663` | `0.9711` | `+0.89 pp` |
| **Macro** | `10,000` | — | `0.9835` | `0.9834` | `0.9834` | — | `0.9750` | `0.9754` | `0.9751` | `+0.83 F1` |
| **Weighted** | `10,000` | `98.35%` | `0.9835` | `0.9835` | `0.9835` | `97.53%` | `0.9754` | `0.9753` | `0.9753` | `+0.82 pp` |

### Confusion Matrix Interpretation

- **C1 (`165` total errors):** Errors cluster on standard MNIST morphological similarities: **`4 → 9` (`11` cases)**, **`5 → 3` (`8`)**, `9 → 7` (`6`), `9 → 3` (`6`), `7 → 2` (`6`), `2 → 3` (`6`), `8 → 0` (`5`), `3 → 2` (`5`). Every digit exceeds `97.5%` accuracy.
- **C2 (`247` total errors):** Top off-diagonal confusions shift noticeably toward stroke-blurring pairs: **`1 → 8` (`14` cases, vs `1` in C1)**, **`8 → 3` (`12`)**, **`5 → 3` (`12`)**, **`9 → 5` (`10`)**, `7 → 2` (`9`), `4 → 9` (`9`), `6 → 5` (`8`), `3 → 5` (`8`), `3 → 2` (`8`). Digit `1` recall drops by `2.03 pp` (`99.30% → 97.27%`) and digit `8` recall drops by `1.74 pp` (`97.74% → 96.00%`, lowest class F1 `0.9629`).
- **Interpretation vs. Evidence:** Bilinear `28→14` downsampling followed by `7×7` valid conv and `2×2` max-pooling reduces the spatial bottleneck to `4×4`, which plausibly attenuates fine loop closures and slanted single strokes (`1` vs `8`, `8` vs `3`, `9` vs `5`). Controlled comparison against alternative downsampling (`avg_pool`, `area`) is required to isolate whether `1 → 8` stems from `bilinear` smoothing specifically or `4×4` spatial resolution generally.

---

## 7. Runtime, Hardware & Parameter Efficiency Observations

- **Execution telemetry:** Both runs executed cleanly on `cuda (NVIDIA RTX 4000 Ada Generation Laptop GPU)` with zero CUDA warnings, zero NaNs, and zero interruptions/resumes.
  - C1 (`28×28`, `18,740` params): `12:37:35 → 13:02:01` (`1,478.53 s`, `~14.8 s/epoch`).
  - C2 (`14×14`, `2,990` params): `13:02:30 → 13:39:10` (`2,208.32 s`, `~22.1 s/epoch`).
  - Peak GPU memory was **not** captured by the runner (`evaluation_summary.json` does not log `max_memory_allocated`) and is therefore reported as **unavailable**.
- **Why C2 (`2,990` params) took `49.4%` longer than C1 (`18,740` params):**
  - *Observed code path:* In [`src/data/preprocessing.py`](../../src/data/preprocessing.py), `MNISTPreprocessor._resize` immediately returns the tensor when `height == self.image_size` (`28 == 28` in C1), whereas for C2 (`image_size == 14`) it invokes `torch.nn.functional.interpolate(..., mode="bilinear")` and `.clamp(0.0, 255.0)` inside `__getitem__` on every CPU DataLoader sample (`70,000 × 100 = 7,000,000` individual sample calls at `num_workers = 0`). Meanwhile, GPU forward/backward FLOPs for both tiny networks are negligible compared to CPU DataLoader overhead. *(Note: No profiler was run, so attributing the `+7.3 s/epoch` solely to per-sample `F.interpolate` is an inferred explanation grounded in the verified code difference rather than a direct profiler measurement.)*
- **Parameter Efficiency vs. Accuracy:** C2 compresses parameter count by **`6.27×`** (`2,990` vs `18,740`, reducing `FC1` weights from `18,150` to `2,400`) while losing **`0.82 pp`** test accuracy (`97.53%` vs `98.35%`). In hardware crossbar terms, `14×14 + MaxPool(2,2)` requires ~`6.3×` fewer RRAM synapses at the cost of a small but real accuracy ceiling reduction on `14×14`.

---

## 8. Reproducibility & Artifact Verification

Verified across all output directories after completion:

| Artifact | C1 (`canon28_adam_s42`) | C2 (`canon14_adam_s42`) | Integrity Check |
|---|---|---|---|
| `config_snapshot.yaml` | `experiments/baseline/runs/canon28_adam_s42/config_snapshot.yaml` | `experiments/baseline/runs/canon14_adam_s42/config_snapshot.yaml` | Present (`1,527 B`), exact canonical params |
| `train.log` | `experiments/baseline/runs/canon28_adam_s42/train.log` | `experiments/baseline/runs/canon14_adam_s42/train.log` | Present (`121` lines, `100/100` epochs logged) |
| `evaluation_summary.json` | `runs/...` & `results/tables/...` | `runs/...` & `results/tables/...` | Byte-identical across `runs/` and `results/tables/` |
| `training_history.csv` | `results/tables/canon28_adam_s42/training_history.csv` | `results/tables/canon14_adam_s42/training_history.csv` | Present (`100` rows, epochs `1.0..100.0`) |
| `per_class_metrics.csv` | `results/tables/canon28_adam_s42/per_class_metrics.csv` | `results/tables/canon14_adam_s42/per_class_metrics.csv` | Present (`10` digit rows, matches JSON) |
| Plots (`3` PNGs each) | `results/plots/canon28_adam_s42/{accuracy_curve,loss_curve,confusion_matrix}.png` | `results/plots/canon14_adam_s42/{accuracy_curve,loss_curve,confusion_matrix}.png` | Inspected visually; match CSV/JSON values |
| `best.pt` | `checkpoints/canon28_adam_s42/best.pt` (`256,431 B`, ep `68`) | `checkpoints/canon14_adam_s42/best.pt` (`67,631 B`, ep `75`) | Loadable via `torch.load`; includes optimizer & RNG states |
| `last.pt` | `checkpoints/canon28_adam_s42/last.pt` (`257,839 B`, ep `100`) | `checkpoints/canon14_adam_s42/last.pt` (`68,719 B`, ep `100`) | Loadable via `torch.load`; `100`-epoch history verified |
| Provenance block | `git=f05a5c4`, `dirty=false`, `50k/10k/10k` disjoint, `18,740` params | `git=f05a5c4`, `dirty=false`, `50k/10k/10k` disjoint, `2,990` params | Complete machine-readable metadata |

No test-set leakage occurred: test samples (`10,000`) were isolated throughout training and model selection (`val_accuracy`), and `best.pt` was loaded once for final evaluation.

---

## 9. Deviations, Limitations & Unresolved Questions

1. **Paper benchmark caveat:** Although C1 reaches `98.35%` test accuracy (`98.61%` val) vs. the paper's `98.24%` GPU accuracy, C1 uses exploratory `Adam (lr=0.001)`, FP32 inputs/weights, and `28×28` inputs; this must **not** be presented as an exact reproduction.
2. **Unresolved `14×14` vs `28×28` conflict:** Neither paper text nor `MOESM1_ESM.pdf` resolves whether the paper's CNN used `28×28` (`605` features in SI Table I Row 2) or `14×14` (depicted in Fig. 4g). Both must continue to be carried cleanly until external Refs. 6–7 are inspected or RRAM comparisons require selecting a canonical benchmark.
3. **Unlogged telemetry:** Runner outputs do not natively save `runtime_seconds` or peak CUDA memory inside `evaluation_summary.json`.
4. **Device availability:** Digitised P/D dynamics exist only for the `0.48 µm` MoS₂ device (`fig4e_mos2_0.48um_pd.csv`); `1.20 µm` and `2.40 µm` P/D curves remain unavailable.

---

## 10. Recommendation for Additional Seeds (`43`, `44`) & Next Phases

**Both architectures (`canon28_adam` and `canon14_adam`) are healthy, deterministic, artifact-complete, and ready for seeds `43` and `44`.**

1. **Proceed with seeds `43` and `44`** on both C1 (`28×28`) and C2 (`14×14`) upon explicit approval to establish 3-seed mean ± std baseline distributions (`50k/10k/10k`, 100 epochs).
2. *(Optional non-blocking optimization for later phases)*: Keep `configs/` untouched for C1/C2 seed consistency (`bilinear` on-the-fly CPU resize), so runtime comparisons stay apples-to-apples (~25 min for `28×28`, ~37 min for `14×14` per seed).
3. Do not begin Phase D (RRAM training runs) until the remaining baseline seeds (`43`, `44`) and SGD comparator (if requested) are approved.

---

## 11. Multi-Seed Completion Update (Seeds 42, 43, and 44)

*Added after completing the four sequential multi-seed runs (`canon28_adam_s43`, `canon14_adam_s43`, `canon28_adam_s44`, `canon14_adam_s44`) at commit `481cf5a`, preserving all original Seed-42 sections (`Sections 1–10`) verbatim.*

All `±` standard deviations below report **sample standard deviation (`ddof = 1`, divisor `N - 1 = 2`)** across `N = 3` seeds. With `N = 3`, **no formal statistical significance is claimed**. Detailed per-class, confusion-pair, calibration, and runtime-span analyses are documented in [`PHASE_C_MULTI_SEED_ANALYSIS.md`](PHASE_C_MULTI_SEED_ANALYSIS.md).

### Consolidated Six-Run Baseline Table

| Run | Architecture | Seed (`split`) | Params | Best Epoch | Best Val Acc | Test Acc (`best.pt`) | Test Loss | Macro F1 | Weighted F1 | Process Runtime (s) | Log Train / Total Span (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `canon28_adam_s42` | `28×28` (`605→30→10`) | `42` (`42`) | `18,740` | `68` | `98.61%` | `98.35%` | `0.115504` | `0.9834` | `0.9835` | `1,478.53` | `1,466 / 1,468` |
| `canon28_adam_s43` | `28×28` (`605→30→10`) | `43` (`42`) | `18,740` | `15` | `98.55%` | `98.39%` | `0.052220` | `0.9839` | `0.9839` | `483.53` | `476 / 477` |
| `canon28_adam_s44` | `28×28` (`605→30→10`) | `44` (`42`) | `18,740` | `76` | `98.58%` | `98.44%` | `0.094822` | `0.9843` | `0.9844` | `488.02` | `480 / 480` |
| `canon14_adam_s42` | `14×14` (`80→30→10`) | `42` (`42`) | `2,990` | `75` | `97.60%` | `97.53%` | `0.089842` | `0.9751` | `0.9753` | `2,208.32` | `2,200 / 2,201` |
| `canon14_adam_s43` | `14×14` (`80→30→10`) | `43` (`42`) | `2,990` | `76` | `97.96%` | `98.08%` | `0.066866` | `0.9807` | `0.9808` | `579.99` | `571 / 572` |
| `canon14_adam_s44` | `14×14` (`80→30→10`) | `44` (`42`) | `2,990` | `72` | `97.82%` | `97.75%` | `0.077463` | `0.9772` | `0.9775` | `571.90` | `563 / 564` |

### Architecture-Level Comparison (`N = 3`, Mean ± Sample SD `ddof = 1`)

| Metric | `28×28` (`18,740` params) | `14×14` (`2,990` params) | Paired Gap (`28×28 − 14×14`) |
|---|---|---|---|
| **Test Accuracy** | **`98.39% ± 0.05%`** | **`97.79% ± 0.28%`** | **`+0.61 ± 0.27 pp`** |
| **Best Validation Accuracy** | **`98.58% ± 0.03%`** | **`97.79% ± 0.18%`** | **`+0.79 ± 0.21 pp`** |
| **Test Loss (`best.pt`)** | `0.087515 ± 0.032268` | `0.078057 ± 0.011500` | `+0.009459 ± 0.021287` |
| **Best Validation Epoch** | `53.0 ± 33.2` | `74.3 ± 2.1` | `-21.3` epochs |
| **Process Runtime (s)** | `816.69 ± 573.17` | `1,120.07 ± 942.46` | `-303.38 s` |
| **Log Train Span (s)** | `807.3 ± 570.4` | `1,111.3 ± 942.8` | `-304.0 s` |

Phase C ideal baselines are now complete across seeds `42`, `43`, and `44`. Awaiting explicit approval before starting Phase D.
