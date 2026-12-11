# Final Executive Summary (`Phase F`)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification  
**Reference Work:** Tang et al., *Nature Communications* 13, 3037 (2022), DOI: `10.1038/s41467-022-30519-w`  
**Verified Commit Baseline:** `0448fafb0f0f5d50b95136dd9b41533e3ee6bac6` (`main`, clean working tree)

---

## 1. Objective & Scope Accomplished

This research engineering project developed, audited, and executed a modular PyTorch and CUDA simulation framework for training convolutional neural networks constrained by solution-processed two-dimensional (2D) MoS₂ analog resistive random-access memory (RRAM) characteristics. Across **Phases A–F**, **8 modular software components**, **78 unit tests**, and **21 full 100-epoch canonical training runs** (`50,000` train / `10,000` validation / `10,000` isolated test MNIST digits, `split_seed = 42`) were completed and cross-verified from raw checkpoints and CSV logs.

Rather than claiming exact numerical replication where publication specifications remain incomplete, the work maintains strict **scientific provenance classification** distinguishing directly reported values, digitised Fig. 4e data, fitted nonlinear device curves, inferred topological assumptions, and exploratory stress-test parameters.

---

## 2. Headline Experimental Outcomes

| Experiment Phase | Architecture / Mode | Seeds | Isolated Test Accuracy | Test Loss | Key Takeaway |
|---|---|---:|---:|---:|---|
| **Paper Benchmark** | Unresolved `14×14` vs `28×28` | `—` | `98.24%` (GPU) / `98.02%` (RRAM) | `—` | Published reference (`Fig. 4f`, `SI Table I`) |
| **Phase C** (`FP32` Ideal) | `28×28` (`605` flat, `18,740` params) | `42–44` | **`98.39 ± 0.05%`** | `0.0875 ± 0.0323` | Exceeds paper GPU mark consistently (`98.35%–98.44%`) |
| **Phase C** (`FP32` Ideal) | `14×14` (`80` flat, `2,990` params) | `42–44` | **`97.79 ± 0.28%`** | `0.0781 ± 0.0115` | `6.27×` fewer parameters; higher seed variance |
| **Phase D** (`0.48 µm` RRAM) | `28×28` Cont. / Stochastic (`s=42`) | `42` | **`98.03%`** / **`97.67%`** | `0.0718` / `0.0801` | Hardware update rules retain `>97.6%` (`-0.36 / -0.72 pp`) |
| **Phase D** (`0.48 µm` RRAM) | `14×14` Cont. / Stochastic (`s=42`) | `42` | **`96.78%`** / **`96.83%`** | `0.1044` / `0.1010` | High per-weight pulse demand drives `14.45%` rail saturation |
| **Phase E1** (`SI Settings`) | `28×28` + `16-State` + `D2D σ/μ=0.35` | `42` | **`98.12%`** (`+0.45 pp` vs Ref.) | `0.0680` | Closed-loop retraining adapts around static D2D & quantization |
| **Phase E2** (`C2C 5%`) | `28×28` + `5%` rel. C2C write noise | `42` | **`97.21%`** (`−0.46 pp` vs Ref.) | `0.0936` | Only single mechanism that degraded best-checkpoint accuracy |
| **Phase E2** (`Other Indiv.`) | Read Noise / Drift* / Faults | `42` | **`97.99%` – `98.56%`** | `0.0526` – `0.0760` | Transient noise & weight shrinkage act as implicit regularizers |
| **Phase E3** (`All 6 Combined*`) | All SI + Exploratory Stress Active | `42` | **`98.32%`** (`+0.65 pp` vs Ref.) | `0.0529` | Sub-additive co-adaptation under retraining (`5-read`: `98.30 ± 0.03%`) |

*\*`conductance_drift_exploratory` applies a single global scalar elapsed clock (`t = 782,001 s` by Epoch 100), acting as a global multiplicative weight shrinkage regularizer rather than per-cell aging.*

---

## 3. Core Scientific & Engineering Insights

1. **Resolution of the `14×14` vs. `28×28` Topology Ambiguity:** SI Table I specifies `FC: 30×605` alongside `CN: Convolution Layer + Max-pool Layer`, which uniquely requires `28×28` inputs under valid `7×7` conv and `2×2` max pooling (`5 × 11 × 11 = 605`), whereas Main Fig. 4g illustrates `14×14` inputs (`80` flattened features). Experimental results prove `28×28` delivers significantly higher RRAM headroom (`1.10%–3.34%` vs. `3.33%–7.78%` best-checkpoint clipped weights) and superior FP32 stability.
2. **Pulse Resolution vs. Capacity Bottleneck in Compact Arrays:** Because a single physical `0.48 µm` MoS₂ pulse shifts differential weights by $\Delta W \approx 0.0198$ at mid-range, stochastic pulse sparsity reaches `97.89%` (`2.11%` nonzero updates) in `28×28` vs. `86.12%` (`13.88%` nonzero updates) in `14×14`. In the smaller `2,990`-parameter `14×14` model, larger gradient magnitudes accumulate rail saturation (`14.45%` cells pinned at $G_{\max}$ at Epoch 100 in D2), causing late-epoch validation collapse (`92.17%`).
3. **Closed-Loop Retraining vs. Open-Loop Inference:** Across Phase E, static D2D heterogeneity (`σ/μ = 0.35`), `2%` read noise, `2%` stuck-at faults, and global clock scaling (`0.7623×`) did **not** degrade isolated test accuracy when trained in-situ over 100 epochs (`97.69%–98.56%`), and `combined_nonidealities_exploratory` achieved **`98.32%`**. By contrast, uncompensated **C2C write noise (`5%`)** injected fresh gradient distortion after pulse events, uniquely degrading performance (`97.21%`, `279` errors vs. `233`). Crucially, these findings measure closed-loop training robustness and must not be equated with ex-situ weights dropped onto faulty hardware without retraining.
4. **Flake-Size Gap (`0.48` vs `1.20` & `2.40 µm`):** Primary & SI sources verify sulfur-vacancy ($V_S$) edge migration lowering $V_{\text{set}}$ (`1.08 → 1.29 → 1.52 V`) and its $\text{CV}\%$ (`19.44% → 19.38% → 28.95%`), alongside a visual LRS/HRS trade-off at `0.6 V` (`~18× → ~31× → ~51×` in SI Fig. S24). However, incremental P/D pulse curves and CNN simulations are published **only for `0.48 µm`**, precluding empirical cross-flake CNN curves without new measurements.

---

## 4. Recommended Next Priorities

1. **Multi-Seed RRAM & Nonideality Replication (`N = 3–5` seeds):** Extend Phases D and E beyond `seed = 42` (`N = 1`) to quantify variance bars on stochastic rounding and nonideality interactions.
2. **Open-Loop Inference Transfer Benchmarks:** Evaluate trained Phase C/D checkpoints (`best.pt`) directly under inference-only 16-state quantization, `σ/μ = 0.35` D2D, read noise, and uncompensated faults to quantify the value of in-situ hardware-aware training.
3. **Per-Cell Drift & Hardware Characterization:** Implement per-synapse write-age timers and collect matched P/D + multi-state retention datasets for `1.20 µm` and `2.40 µm` MoS₂ devices before building cross-flake CNN predictions.
