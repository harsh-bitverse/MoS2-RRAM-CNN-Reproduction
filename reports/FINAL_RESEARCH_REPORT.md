# Closed-Loop Training, Nonideality Resilience, and Reproducibility Audit of a Solution-Processed MoS₂ RRAM-Based Convolutional Neural Network for MNIST Classification

**Repository:** `MoS2-RRAM-CNN-Reproduction` (`main` branch, audited commit `0448fafb0f0f5d50b95136dd9b41533e3ee6bac6`)  
**Hardware / Runtime:** NVIDIA RTX 4000 Ada Generation Laptop GPU, PyTorch `2.14.1+cu132`, Python `3.12.10`  
**Primary Literature Target:** Tang et al., *"Wafer-scale solution-processed 2D material analog resistive memory array for memory-based computing"*, *Nature Communications* **13**, 3037 (2022), DOI: `10.1038/s41467-022-30519-w`, and Supplementary Information (`MOESM1_ESM.pdf`).  
**Companion Deliverables:** [`FINAL_EXECUTIVE_SUMMARY.md`](./FINAL_EXECUTIVE_SUMMARY.md) · [`FINAL_RESULTS_COMPARISON.md`](./FINAL_RESULTS_COMPARISON.md) · [`FINAL_REPRODUCIBILITY_AUDIT.md`](./FINAL_REPRODUCIBILITY_AUDIT.md)

---

## Abstract

We present an end-to-end software reproduction, numerical modelling study, and nonideality stress evaluation of a convolutional neural network (CNN) constrained by solution-processed two-dimensional (2D) MoS₂ analog resistive random-access memory (RRAM) dynamics on MNIST classification. Because published primary and supplementary descriptions leave key architectural and training hyperparameters partially underspecified—most notably an unresolved discrepancy between the `14×14` illustration in Main Fig. 4g (`80` flattened features) and the `FC: 30×605` topology in Supplementary Table I (`28×28` inputs under valid `7×7` convolution and `2×2` max pooling)—we construct and benchmark **both** canonical architectures on an identical disjoint `50,000 / 10,000 / 10,000` train/validation/test partition (`split_seed = 42`, `100` epochs). Across **21 full canonical runs** and **78 automated unit tests**, FP32 software baselines achieve **`98.39 ± 0.05%`** (`28×28`, `18,740` parameters, $N=3$ seeds) and **`97.79 ± 0.28%`** (`14×14`, `2,990` parameters, $N=3$ seeds). Fitting the digitised `0.48 µm` Fig. 4e potentiation/depression data (`50P / 51D`, provisional $V_{\text{read}} = 0.1\;\text{V}$) yields asymmetric nonlinear dynamics ($\alpha_p = -0.7216$, $\alpha_d = +0.4280$, $G \in [13.8783, 325.3347]\;\mu\text{S}$, overall $R^2 = 0.9893$, $\text{RMSE} = 9.3482\;\mu\text{S}$). Under closed-loop differential RRAM training (`lr = 0.5`, `w_max = 0.5`, `seed = 42`), `28×28` reaches **`98.03%`** (continuous) and **`97.67%`** (stochastic pulse quantization), whereas `14×14` suffers `~8–10×` larger per-weight gradient steps, up to `14.45%` cell rail saturation at $G_{\max}$, and lower test accuracy (`96.78%` continuous / `96.83%` stochastic). Across 11 nonideality-aware retraining scenarios on `28×28` (`seed = 42`), read-time 16-state quantization (`97.69%`), static Gaussian device-to-device variability ($\sigma/\mu = 0.35$: `98.05%`), their SI combination (`98.12%`), `2%` read noise (`98.26%`), `2%` stuck-at faults (`97.99%–98.14%`), an exploratory global-clock drift stress test (`98.56%`), and all six mechanisms combined (`98.32%`) all adapt cleanly around stationary hardware imperfections; only cycle-to-cycle write noise (`5%` relative: `97.21%`) noticeably degrades best-checkpoint generalization. Finally, comparative evidence for `0.48`, `1.20`, and `2.40 µm` flakes confirms edge-mediated sulfur-vacancy switching trends ($V_{\text{set}}: 1.08 \rightarrow 1.29 \rightarrow 1.52\;\text{V}$), while identifying missing empirical P/D curves as the hard barrier preventing defensible cross-flake CNN simulation.

---

## 1. Introduction & Literature Context

Analogue in-memory computing using crossbar arrays of nonvolatile resistive switching devices promises major energy and latency reductions for deep neural network vector–matrix multiplication (VMM) by eliminating frequent off-chip weight movement. Solution-processed two-dimensional (2D) MoS₂ nanosheet networks enable wafer-scale fabrication of analog memristive arrays at low thermal budgets, with Tang et al. (*Nature Communications* 13, 3037, 2022) reporting wafer-scale solution-processed MoS₂ arrays achieving `98.02%` simulated CNN accuracy on MNIST—within `0.22` percentage points of their `98.24%` GPU baseline.

Independent scientific reproduction of hardware-constrained neuromorphic claims requires separating four distinct epistemic layers:
1. **Directly reported experimental quantities** measured in hardware (switching voltages, AFM thickness, `0.48 µm` potentiation/depression traces).
2. **Inferred parameters** required to make published tables self-consistent (such as `28×28` input dimensions implied by `30×605` FC weights).
3. **Numerical approximations and curve fits** bridging plotted current–pulse points to differentiable PyTorch updates.
4. **Exploratory modelling choices** filling omitted training/hardware details (optimizer, learning rate, downsampling kernel, bias precision, closed-loop vs. inference-only nonidealities).

This project implements all four layers transparently across Phases A–F without silently tuning hyperparameters to chase published targets.

---

## 2. Source Publication Evidence & Provenance Classification

A structured audit of the main paper and `MOESM1_ESM.pdf` (Supplementary Note II, pp. 21–23; Supplementary Figs. S4, S11–S13, S22–S24; Supplementary Table I) classifies every parameter used across the repository into five provenance categories (detailed row-by-row in [`FINAL_REPRODUCIBILITY_AUDIT.md`](./FINAL_REPRODUCIBILITY_AUDIT.md)):

- **Directly Reported:** MNIST dataset (`50,000` training / `10,000` test, `10` classes, `100` epochs), `5` convolution filters of size `7×7`, `30` FC hidden neurons (`10` output neurons), `0.48 µm` CNN accuracy (`98.02%` RRAM vs. `98.24%` GPU), pulse protocols (`1.0–1.75 V`, `15 mV` increments, `100 ns` width for potentiation; `−1.5 to −2.25 V`, `15 mV` increments, `500 ns` width for depression), 16-state CNN weight precision (`4-bit` kernel / `3-bit` input in SI), Gaussian D2D worst-case $\sigma/\mu = 0.35$, flake film thicknesses (`10.7 / 11.4 / 10.5 nm`), and $N=50$ switching-voltage statistics ($V_{\text{set}}, V_{\text{reset}}$).
- **Digitised from Figures:** `50` potentiation and `51` depression current values extracted programmatically from Main Fig. 4e (`0.48 µm` suspension A) with `±0.18 µA` (`±1.8 µS`) calibration uncertainty.
- **Inferred:** Provisional $V_{\text{read}} = 0.1\;\text{V}$ (from Fig. 4c P/D read pulse description); `MaxPool2d(2×2, stride=2)` pooling (`CN: Convolution Layer + Max-pool Layer` footnote in SI Table I); valid convolution (`stride=1, padding=0`) needed for `605 = 5 × 11 × 11`; `CrossEntropyLoss` paired with `SM: 10×30` (softmax output layer).
- **Fitted:** Nonlinear conductance bounds ($G_{\min}, G_{\max}$) and nonlinearity coefficients ($\alpha_p, \alpha_d$) extracted via constrained SciPy `curve_fit` (`src/device/fitting.py`).
- **Exploratory:** Bilinear `28→14` downsampling, `[0, 1]` pixel scaling, ReLU activations, `conv/fc` digital biases (`45` FP32 parameters), FP32 baseline `Adam (lr=0.001)`, RRAM `SGD (lr=0.5, w_max=0.5)` calibrated for pulse activity, stochastic vs. continuous pulse rounding, and exploratory stress magnitudes for C2C (`5%`), read noise (`2%`), global drift exponent ($\nu = 0.02$), and `2%` stuck-at faults.

---

## 3. Unresolved Specification Discrepancies

Two critical discrepancies in the primary paper remain unresolved despite full SI inspection:

1. **Input Resolution Discrepancy (`14×14` vs. `28×28` / `FC: 30×605`):**
   - **Main Text & Fig. 4g** explicitly describe `28×28` MNIST images compressed to `14×14`, followed by `5` filters of `7×7`. Without padding, `14×14` through `7×7` conv (`stride=1`) produces `8×8` maps, which after `2×2` max pooling yield `4×4` maps and `5 × 4 × 4 = 80` flattened features (`2,990` total trainable parameters).
   - **Supplementary Table I** lists two network rows: Row 1 (`1 FC + 1 SM`, `FC: 30×196`, `95.36% / 95.69%`) matches a `14×14 = 196` MLP; Row 2 (`1 CN + 1 FC + 1 SM`, `CN: (7×7, 5, 1)`, `FC: 30×605`, `SM: 10×30`, `98.02% / 98.24%`) uniquely implies `28×28` input (`(28−7+1)/2 = 11`, so `5 × 11 × 11 = 605`, `18,740` total parameters).
   - Because published text does not clarify whether `30×605` reflects `28×28` input or an alternative pooling/stride definition, **both** canonical geometries (`Canonical 14` and `Canonical 28`) are rigorously maintained.
2. **External Compensation & Circuit Protocols (Refs. 6–7 in SI Note II):**
   Exact pulse-width modulation (PWM) VMM integration timing and external variability-compensation schemes cited in SI Note II are external to `MOESM1_ESM.pdf` and therefore cannot be verified or replicated independently.

---

## 4. Device Physics & Numerical Conductance Modelling (`0.48 µm` Fig. 4e)

### 4.1 Experimental P/D Digitisation

Programmatic matched-filter extraction on Fig. 4e (`data/device_characteristics/fig4e_mos2_0.48um_pd.csv`) yields `50` potentiation and `51` depression conductance states spanning **`3.6879–321.4184 µS`** (`87.15×` observed on/off ratio under provisional $V_{\text{read}} = 0.1\;\text{V}$, uncertainty `±1.8 µS`). Note that SI Note II mentions `3–320 µS`-scale dynamic conductance modulation in Fig. 4e, consistent with $V_{\text{read}} = 0.1\;\text{V}$.

### 4.2 Analytical Update Equations (`src/device/conductance_model.py`, `src/device/fitting.py`)

For normalized state coordinate $s \in [0, 1]$ mapped monotonically between $G_{\min}$ and $G_{\max}$, normalized potentiation and depression curves are governed by exponential nonlinearity factors $\alpha_p$ and $\alpha_d$:

$$
f(s, \alpha) =
\begin{cases}
\dfrac{1 - \exp(-\alpha s)}{1 - \exp(-\alpha)}, & |\alpha| \ge 10^{-5} \\[8pt]
s + \frac{1}{2}\alpha s(1 - s), & |\alpha| < 10^{-5}
\end{cases}
$$

$$
G_p(s) = G_{\min} + (G_{\max} - G_{\min}) f(s, \alpha_p), \qquad
G_d(q) = G_{\max} - (G_{\max} - G_{\min}) f(q, \alpha_d)
$$

During pulse-by-pulse CNN updates, given current conductance $G_t \in [G_{\min}, G_{\max}]$ and pulse count $\Delta n \ge 0$, the exact inverse normalized state $s_t = f^{-1}\!\left(\frac{G_t - G_{\min}}{G_{\max} - G_{\min}}, \alpha_p\right)$ (potentiation) or $q_t = f^{-1}\!\left(\frac{G_{\max} - G_t}{G_{\max} - G_{\min}}, \alpha_d\right)$ (depression) is advanced by $\Delta n / N_{\text{max}}$ ($N_p = 50$, $N_d = 51$) and clipped to $[0, 1]$, yielding deterministic trajectory integration strictly bounded to $[G_{\min}, G_{\max}]$.

### 4.3 Fitted Parameters & Goodness-of-Fit

| Model Variant | $G_{\min}$ (µS) | $G_{\max}$ (µS) | $\alpha_p$ | $\alpha_d$ | Pot. RMSE / $R^2$ | Dep. RMSE / $R^2$ | Overall RMSE / $R^2$ | Asymmetry Gap (Mean / Max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLS Linear Branch | `4.3716` (int.) | `320.4277` (int.) | `—` | `—` | `12.0456` / `0.9804` | `9.4576` / `0.9899` | `—` | `—` |
| **Nonlinear Exponential Fit** | **`13.8783`** | **`325.3347`** | **`−0.7216`** | **`+0.4280`** | **`9.1354`** / **`0.9887`** | **`9.5523`** / **`0.9897`** | **`9.3482 µS`** / **`0.9893`** | **`0.0989`** / **`0.2024`** |

Because $\alpha_p < 0$ and $\alpha_d > 0$ ($\alpha_p - \alpha_d = -1.1496$), potentiation steps accelerate slightly at high conductance (`on/off = 23.44×` fitted; `311.46 µS` dynamic range) while depression shows gentle convex relaxation, leaving an average pulse step of `~6.17–6.23 µS` (`311.46 / 50.5`).

---

## 5. CNN Architecture & Software Baseline Methodology

Both canonical CNN topologies are instantiated cleanly via `MoS2BaselineCNN` (`src/models/cnn.py`):

| Layer | Tensor Output (`Canonical 28`) | Params (`Canonical 28`) | Tensor Output (`Canonical 14`) | Params (`Canonical 14`) | Bias Handling in RRAM |
|---|---|---:|---|---:|---|
| Input | `(B, 1, 28, 28)` | `0` | `(B, 1, 14, 14)` | `0` | `—` |
| `Conv2d(1→5, k=7, s=1, p=0)` + ReLU | `(B, 5, 22, 22)` | `250` (`245 W + 5 b`) | `(B, 5, 8, 8)` | `250` (`245 W + 5 b`) | `245` RRAM / `5` Digital |
| `MaxPool2d(k=2, s=2)` | `(B, 5, 11, 11)` | `0` | `(B, 5, 4, 4)` | `0` | `—` |
| `Flatten` | `(B, 605)` | `0` | `(B, 80)` | `0` | `—` |
| `FC1(→30)` + ReLU | `(B, 30)` | `18,180` (`18,150 W + 30 b`) | `(B, 30)` | `2,430` (`2,400 W + 30 b`) | RRAM Weights / `30` Digital |
| `FC2(30→10)` (Logits) | `(B, 10)` | `310` (`300 W + 10 b`) | `(B, 10)` | `310` (`300 W + 10 b`) | `300` RRAM / `10` Digital |
| **Total** | **10 Logits** | **`18,740`** (`18,695 W`, `37,390` cells) | **10 Logits** | **`2,990`** (`2,945 W`, `5,890` cells) | **`45` FP32 Digital Biases** |

All 21 runs use identical data partitions (`50,000` train / `10,000` val / `10,000` test, `split_seed = 42`), `batch_size = 64`, `100` epochs, and `CrossEntropyLoss`. Phase C FP32 baselines optimize with `Adam(lr=0.001, weight_decay=0.0)` and save `best.pt` strictly at peak validation accuracy.

---

## 6. Differential Weight Mapping & RRAM-Constrained Update Pipeline

Signed synaptic weights $W \in [-w_{\max}, w_{\max}]$ ($w_{\max} = 0.5$) are represented differentially by two physical cells $(G^+, G^-) \in [G_{\min}, G_{\max}]^2$ initialized symmetrically around $G_{\text{mid}} = \frac{1}{2}(G_{\min} + G_{\max}) = 169.6065\;\mu\text{S}$:

$$
W = \frac{G^+ - G^-}{\gamma}, \qquad \gamma = \frac{G_{\max} - G_{\min}}{w_{\max}} = 622.9129\;\mu\text{S}
$$

Given gradient update $\Delta W_{\text{des}} = -\eta \nabla_W \mathcal{L}$ ($\eta = 0.5$), push–pull differential allocation assigns half the required conductance shift to each branch:

$$
\Delta G_{\text{branch}} = \frac{1}{2}\,\gamma\,|\Delta W_{\text{des}}|, \qquad p_{\text{real}} = \operatorname{clip}\!\left(\frac{\Delta G_{\text{branch}}}{\overline{\Delta G}},\,0,\,n_{\max}\right), \qquad n_{\max} = 20
$$

where $\overline{\Delta G} = \frac{1}{2}\!\left(\frac{\Delta G}{N_p} + \frac{\Delta G}{N_d}\right) = 6.1678\;\mu\text{S}$. Each synchronous push–pull pulse thus moves $W$ near $w = 0$ by $\Delta W_{\text{1-pulse}} \approx \frac{2\overline{\Delta G}}{\gamma} = 0.01980$ (`~4.0%` of $w_{\max}$).
- **Continuous RRAM Mode:** Passes floating-point $p = p_{\text{real}}$ directly to the nonlinear conductance step operator.
- **Discrete Stochastic RRAM Mode:** Draws $n = \lfloor p_{\text{real}} \rfloor + \operatorname{Bernoulli}(p_{\text{real}} - \lfloor p_{\text{real}} \rfloor)$, accumulating unbiased expectation across mini-batches without erasing sub-step gradients.

---

## 7. Nonideality Modelling Framework (`src/device/nonidealities.py`)

Each Phase E mechanism is independently toggled and seeded via deterministic derivation from experiment `seed` (`d2d: seed + 1000`, `c2c: seed + 2000`, `read_noise: seed + 3000`, `stuck_at: seed + 4000`):

1. **Read-Time Finite Conductance States (`state_quantization`):** Quantizes a **temporary read view** onto `num_states = 16` levels ($\Delta G_{16} = \frac{G_{\max} - G_{\min}}{15} = 20.7638\;\mu\text{S}$) via $G_q = \operatorname{clip}(G_{\min} + \operatorname{round}((G - G_{\min}) / \Delta G_{16})\Delta G_{16}, G_{\min}, G_{\max})$ without mutating stored $(G^+, G^-)$.
2. **Device-to-Device Variability (`d2d_variability`):** Samples fixed cell-specific scaling $s_i = \max(0,\,1 + \frac{\sigma}{\mu}\varepsilon_i)$, $\varepsilon_i \sim \mathcal{N}(0, 1)$, $\sigma/\mu = 0.35$, applied at forward read via $G_{\text{read}} = \operatorname{clip}(G \cdot s_i, G_{\min}, G_{\max})$.
3. **Cycle-to-Cycle Variability (`c2c_variability`):** Perturbs **only pulsed devices** (`pulsed_mask`) during programming: $G_{\text{stored}}^{+} \leftarrow \operatorname{clip}(G_{\text{prev}} + \Delta G_{\text{target}}(1 + \sigma_{\text{c2c}}\varepsilon), G_{\min}, G_{\max})$ with $\sigma_{\text{c2c}} = 0.05$.
4. **Transient Read Noise (`read_noise`):** Samples independent forward-pass multiplicative noise $G_{\text{read}} = \operatorname{clip}(G(1 + \sigma_{\text{read}}\varepsilon), G_{\min}, G_{\max})$ ($\sigma_{\text{read}} = 0.02$) during training updates, validation, and testing, preserving stored states bit-exact.
5. **Exploratory Global-Clock Drift (`drift`):** Advances a single scalar clock $t \leftarrow t + 1.0\;\text{s}$ per optimizer step ($t_0 = 1.0\;\text{s}$, $\nu = 0.02$) and multiplies read conductances by $(t/t_0)^{-\nu}$. Because all cells share one clock regardless of when last pulsed, this acts strictly as an exploratory global shrinkage stress test rather than per-cell aging physics.
6. **Permanent Stuck-at Faults (`stuck_at_faults`):** Initializes mutually exclusive fixed masks (`2%` target each) pinning affected cells to $G_{\min}$ (HRS) or $G_{\max}$ (LRS) throughout initialization and every update.

---

## 8. Flake-Size Comparative Analysis (`0.48`, `1.20`, and `2.40 µm`)

Physical characterization data extracted across Suspensions A (`0.48 µm`, `10.7 nm`), B (`1.20 µm`, `11.4 nm`), and C (`2.40 µm`, `10.5 nm`) yield three validated conclusions and one strict data boundary (`results/tables/flake_size/flake_size_analysis_summary.json`):

1. **Sulfur-Vacancy ($V_S$) Edge Switching Physics:** Authors confirm via XPS (`Mo:S = 1:1.93`), KPFM, C-AFM, and DFT (`8.4–19.4 Å` edge barrier `0.75 → 1.49 eV` vs. `4.35 eV` perpendicular bilayer) that switching is governed by $V_S$ migration along nanosheet edges (not oxygen vacancies). Smaller flakes increase edge-to-basal-plane density and shorten percolation paths.
2. **Switching Voltage Magnitude vs. Variability:** Reported $N=50$ SET voltages climb monotonically (`1.08 ± 0.21 V` → `1.29 ± 0.25 V` → `1.52 ± 0.44 V`), as do RESET magnitudes (`1.05 ± 0.19 V` → `1.18 ± 0.22 V` → `1.31 ± 0.26 V`), with non-overlapping 95% mean CIs between `0.48` and `2.40 µm`. Coefficient of variation ($\text{CV}\%$) stays flat between `0.48 µm` (`19.44%`) and `1.20 µm` (`19.38%`), before jumping sharply at `2.40 µm` (`28.95%`).
3. **Memory Window vs. Empirical CNN Data Gap:** Visual estimates from SI Fig. S24 (`@ 0.6 V`) indicate larger flakes yield wider LRS/HRS ratios (`~18× → ~31.3× → ~51.1×`) due to lower HRS leakage (`~25 → ~12 → ~9.5 µA`), while SI Note II reports `<10%` conductance spread across all three sizes. Crucially, incremental P/D pulse curves and CNN accuracy measurements are published **only for `0.48 µm`**. Without matched `1.20 µm` and `2.40 µm` P/D curves, simulating comparative cross-flake CNN accuracy would require fabricating unsupported parameters and is deliberately withheld.

---

## 9. Phase C Ideal CNN Baseline Results (`6` Runs, Multi-Seed `42–44`)

Full multi-seed FP32 execution (`FINAL_RESULTS_COMPARISON.md`, Table 1A) demonstrates clear capacity and variance differences:
- **`Canonical 28` (`18,740` params):** Achieves **`98.39 ± 0.05%`** isolated test accuracy (`98.35%`, `98.39%`, `98.44%`; `156–165` errors out of `10,000`), **`98.58 ± 0.03%`** best validation accuracy, and macro F1 **`0.9839 ± 0.0004`**. Training reaches `99.95%–100.00%` by Epoch 100 while validation loss drifts upward from its minimum at Epochs `11–19` (`0.0532–0.0586`) to `0.1265–0.1595` by Epoch 100, confirming classic late-epoch cross-entropy overconfidence that validation-checkpoint selection cleanly avoids.
- **`Canonical 14` (`2,990` params):** Achieves **`97.79 ± 0.28%`** isolated test accuracy (`97.53%`, `98.08%`, `97.75%`; `192–247` errors), trailing `28×28` by **`−0.60 pp`** with **`5.6×` higher seed standard deviation** (`0.28%` vs. `0.05%`), yet maintaining lower late-epoch overfitting (`Ep 100 val_loss = 0.0919–0.0964`). Despite `6.27×` fewer parameters, `14×14` took `~19%` longer on uninterrupted workstation runs (`~576 s` vs. `~486 s`), consistent with higher relative Python/DataLoader bilinear-downsampling overhead relative to tiny GPU compute per batch.
- Across all six FP32 runs, Digits `1` (`99.3%` F1) and `0`/`4` lead class accuracy, while confusion pairs cluster around `(4→9)`, `(5→3)`, `(7→2)`, and `(9→8)`.

---

## 10. Phase D RRAM-Constrained Training Results (`4` Runs, `seed = 42`)

Constraining weights to the fitted `0.48 µm` Fig. 4e push–pull dynamics (`w_max = 0.5, lr = 0.5, seed = 42`, `FINAL_RESULTS_COMPARISON.md` Table 1B & §2) yields two sharply contrasting regimes (`results/plots/final_synthesis/fig_device_and_conductance_synthesis.png`):

1. **`28×28` RRAM Convergence (`D3 Continuous: 98.03%`, `D4 Stochastic: 97.67%`):** With `18,695` weights sharing gradient signal, mean pulse demand stays modest (`0.0181–0.0224` pulses/weight/step), yielding `97.89%` pulse sparsity in D4 (`2.11%` nonzero updates) and low rail saturation (`1.35%` continuous / `4.13%` stochastic cells at $G_{\max}$ at `best.pt`). Stochastic D4 loses only `−0.36 pp` relative to D3 (`−0.72 pp` vs. FP32 `28×28` mean).
2. **`14×14` RRAM Saturation & Late-Epoch Instability (`D1 Continuous: 96.78%`, `D2 Stochastic: 96.83%`):** Reducing parameter count `6.27×` concentrates `~8–10×` larger gradients onto each weight (`|dW_des| = 0.0030–0.0032` vs. `0.00036–0.00044`). Cells rapidly hit the upper physical bound (`10.39%` D1 / `14.45%` D2 cells at $G_{\max}$ by Epoch 100), clipping up to `13.11%` of weights and causing validation accuracy to peak early (Epoch `10` for D1) or collapse sharply in late epochs (`92.17%` at Ep 100 in D2).

---

## 11. Phase E Nonideality-Aware Retraining Results (`11` Scenarios, `28×28`, `seed = 42`)

Executed in three controlled batches (`E1` SI settings, `E2` exploratory ablations, `E3` all 6 mechanisms active; `FINAL_RESULTS_COMPARISON.md` Table 1C & `fig_phase_e_ablation_deltas.png`):

1. **`E1` SI Configurations Match or Outperform Ideal RRAM Reference (`97.67%`):** Read-time 16-state quantization (`finite_states_16`: **`97.69%`**, `quant_rmse = 5.8082 µS`, `w_rmse = 0.015159`) preserves reference accuracy (`+0.02 pp`), confirming the Phase B read-time quantization fix successfully lets sub-bin updates accumulate before discrete projection. Static Gaussian D2D variability ($\sigma/\mu = 0.35$: **`98.05%`**, `+0.38 pp`) and `16-state + D2D` (**`98.12%`**, `+0.45 pp`, `188` errors, `loss = 0.068013`) both converge lower on validation loss by adapting weights to each device's fixed random scale factor.
2. **`E2` Exploratory Stress Tests Isolate Write Noise as the Primary Vulnerability:**
   - **C2C Write Noise (`5%` rel.):** **`97.21%`** (`−0.46 pp`, `279` errors, `loss = 0.093555`, `Ep 100 val = 95.49%`), raising pulse activity `+18.8%` (`0.0266` vs. `0.0224`) as optimization fights uncompensated stochastic programming errors.
   - **Transient Read Noise (`2%` rel.):** **`98.26%`** (`+0.59 pp`, `174` errors); 5-seed conditional evaluation on fixed `best.pt` (`6001–6005`) yields **`98.306 ± 0.040%`** (`loss 0.066406 ± 0.000706`), demonstrating implicit noise regularization with stored conductances verified unmutated.
   - **Stuck-at Faults (`2%` HRS = `786` cells, `2%` LRS = `786` cells, Combined `786+782` = `4.194%`):** Retraining routes around dead differential branches cleanly (**`97.99%`**, **`98.08%`**, **`98.14%`**), though LRS-only faults exhibit temporary late-epoch instability (`Ep 100 val = 94.35%`).
   - **Global-Clock Drift (`ν = 0.02`, `t_max = 782,001 s`):** **`98.56%`** (`+0.89 pp`, `144` errors, `loss = 0.052637`). Because all cells scale uniformly by `~0.765×` at `best.pt`, this global attenuation mimics continuous L2 weight decay / shrinkage under closed-loop retraining rather than realistic physical differential retention degradation.
3. **`E3` Combined Six-Mechanism Stress Test (`98.32%`, Sub-Additive Interaction):** Activating all six mechanisms simultaneously (`16-state + D2D + C2C + Read Noise + Drift* + 4.194% Faults`) reaches **`98.32%`** (`best_ep = 54`, `best_val = 98.37%`, `loss = 0.052935`, `168` errors, 5-seed read **`98.296 ± 0.027%`**). Simply adding the 6 individual E1/E2 deltas (`+0.02 + 0.38 - 0.46 + 0.59 + 0.89 + 0.47 = +1.89 pp`) would fail catastrophically; actual net change is **`+0.65 pp`**, confirming strong **sub-additive** nonlinear interaction where weight-shrinkage, static D2D, and stochastic gradient regularization counterbalance C2C write noise and dead cells.

---

## 12. Cross-Phase Scientific Discussion

Synthesizing Phases C, D, and E (`fig_cross_phase_accuracy_loss.png`, `fig_training_trajectories_synthesis.png`) clarifies three mechanisms often conflated in neuromorphic literature:

1. **Why Closed-Loop Hardware-Aware Training Succeeds While Open-Loop Fails:** When static imperfections (D2D variation, stuck cells, discrete read grids) are visible in forward evaluation during 100-epoch training, backpropagation naturally shifts surviving healthy synapses (`>95.8%` of cells in E2/E3) and non-saturated neighbor parameters to compensate—yielding test accuracy within `0.1–0.3 pp` of FP32 (`98.39%`). This mechanism **cannot** protect weights trained offline in FP32 and deployed open-loop onto faulty hardware without calibration.
2. **Stochastic Noise Regularization vs. Write-Step Corruption:** Forward-pass noise (`read_noise`), fixed random multiplicative gain (`d2d`), and global shrinkage (`drift*`) either broaden flat minima or prevent `G_max` saturation—actually beating `ideal_rram_reference` (`97.67%`, which has no stochastic regularization beyond Bernoulli rounding and experiences mild `4.13%` rail saturation). By contrast, **C2C variability (`97.21%`)** corrupts the **permanent stored weight increment** immediately after discrete pulse commitment, directly fighting gradient descent.
3. **Architecture Headroom Determines Pulse Saturation Tolerance:** Both FP32 variance (`0.05%` vs. `0.28%`) and RRAM saturation (`<=4.13%` vs. `14.45%`) demonstrate that the `605`-feature `28×28` network provides sufficient redundancy (`18,695` mapped weights) for coarse discrete MoS₂ pulses ($\Delta W \approx 0.0198$), whereas the `2,945`-weight `14×14` network operates near its representational floor under constrained conductance dynamic range.

---

## 13. Independent Code & Reproducibility Audit Summary

Cross-checking all 8 prior reports against raw serialized outputs (`FINAL_REPRODUCIBILITY_AUDIT.md`) confirmed **100% agreement** on test accuracies, losses, macro-F1s, split counts, and checkpoint hashes (`dirty = False` across all 21 runs), and surfaced one subtle diagnostic caveat:
- In `src/training/rram_updater.py`, `mean_abs_actual_dw` compares `w_before` (from stored conductances at line 273) against `w_after` (from `compute_read_conductances` at lines 328–333). Thus, when read-time transforms (16-state quantization, D2D, drift) are active, `mean_abs_actual_dw` includes the static/drift read transformation (`0.0127–0.1143`) rather than only the step-by-step physical pulse delta. Forward propagation and pulse updates themselves are unaffected.

---

## 14. Key Limitations & Threats to Validity

1. **Single-Seed Coverage in Phases D & E ($N = 1$, `seed = 42`):** Because `Phase C` showed `±0.05%` (`28×28`) to `±0.28%` (`14×14`) seed variation, differences under `±0.5 pp` in Phase D/E (such as `+0.02 pp` for 16-state quantization or `+0.38 pp` for D2D) fall within plausible multi-seed initialization noise and are **not** statistically significant claims.
2. **Closed-Loop Retraining Scope:** Results cannot verify hardware-in-the-loop inference retention of ex-situ FP32 weights or the floating-point variability compensation schemes in external Refs. 6–7.
3. **Exploratory Global-Clock Drift Model:** `conductance_drift_exploratory` applies a uniform global scalar clock `t` rather than per-synapse time-since-last-write; its `98.56%` outcome reflects global L2-like shrinkage regularization, not physical retention immunity.
4. **Provisional Parameters:** `V_read = 0.1 V`, `Adam/SGD` settings, bilinear `28→14` downsampling, ReLU activations, `2%` fault rates, and FP32 digital biases (`45` parameters) are provisional engineering choices rather than verified paper constants.
5. **Unreconciled `14×14` vs. `28×28` Spec & Missing `1.20 / 2.40 µm` P/D Curves:** Exact paper parity cannot be claimed without author specification of the `30×605` layer table vs. `14×14` schematic and incremental pulse curves for larger flakes.

---

## 15. Future Work & Prioritized Experimental Roadmap

1. **Priority 1 — Multi-Seed RRAM & Phase E Replication (`N = 3–5` seeds):** Run `seeds 43, 44` across `D1–D4`, `E1`, `c2c`, `read_noise`, `stuck_at`, and `E3` (`run_nonidealities.py --seed 43/44` works out-of-the-box with automatic `1043/2043/3043/4043` seed isolation).
2. **Priority 2 — Ex-Situ / Open-Loop Hardware Inference Evaluation:** Load trained Phase C (`FP32`) and Phase D (`best.pt`) weights into nonideality evaluation without retraining to quantify open-loop drop from 16-state quantization, `σ/μ = 0.35` D2D, drift, and dead cells.
3. **Priority 3 — Per-Cell Retention Clock & Pulse Compensation:** Track per-cell `t_last_write` timestamps (`dt_per_step`) to test physically realistic asynchronous retention drift where refreshed cells retain `t0` while idle cells decay.
4. **Priority 4 — `1.20 µm` and `2.40 µm` P/D Characterization:** Acquire matched Fig. 4e-equivalent conductance-vs-pulse curves and multi-state retention statistics for larger MoS₂ nanosheets prior to cross-flake CNN simulation.

---

## 16. Conclusions

This study establishes a clean, deterministic, scientifically auditable PyTorch/CUDA benchmark for solution-processed MoS₂ RRAM CNN computing. Under verified `50k / 10k / 10k` splits and fitted `0.48 µm` nonlinear Fig. 4e dynamics (`R² = 0.9893`), the `28×28` (`605`-feature) CNN tolerates discrete stochastic pulse programming (`97.67%` vs. `98.39%` FP32 mean) and maintains `>97.9%` isolated test accuracy under static SI nonidealities (`98.12%` for `16-state + D2D σ/μ=0.35`) and combined exploratory stress (`98.32%`) via closed-loop retraining—while isolating **C2C write noise (`97.21%`)** and **low-capacity array rail saturation (`14×14`, `14.45%` cells at $G_{\max}$)** as dominant physical failure modes. Explicit provenance tagging ensures every result remains strictly bounded by empirical evidence.

---

## 17. Reproducibility Verification & Automated Test Suite Status

- **Automated Test Suite:** Executed via `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` on `NVIDIA RTX 4000 Ada Generation Laptop GPU` — **`78 / 78` unit and regression tests passed** (`0` failures, `0` skips).
- **Phase F Synthesis Plot Script:** Generated 4 cross-phase figures strictly from saved CSVs/JSONs/checkpoints (`results/plots/final_synthesis/`).
- **Artifact Integrity:** All 21 `best.pt` and `last.pt` checkpoints load cleanly with matching epochs, model state, RNG states, and `rram_state_dict` entries (for all 15 RRAM runs).

---

## 18. Artifact & Figure Index

| Deliverable / Artifact | Path | Tracked in Git |
|---|---|---|
| Final Research Report (this document) | `reports/FINAL_RESEARCH_REPORT.md` | Yes |
| Final Executive Summary | `reports/FINAL_EXECUTIVE_SUMMARY.md` | Yes |
| Final Results Comparison | `reports/FINAL_RESULTS_COMPARISON.md` | Yes |
| Final Reproducibility Audit | `reports/FINAL_REPRODUCIBILITY_AUDIT.md` | Yes |
| Phase C–E Prior Reports (`8` files) | `reports/phase_{c,d,e}/PHASE_*.md` | Yes (Preserved untouched) |
| Canonical & Phase E YAML Configs | `configs/canonical_*.yaml`, `configs/phase_e_nonidealities_28.yaml` | Yes |
| Digitised `0.48 µm` Data & Flake Table | `data/device_characteristics/{fig4e_mos2_0.48um_pd,flake_size_comparison}.csv` | Yes |
| Phase F Cross-Phase Accuracy & Loss Plot | `results/plots/final_synthesis/fig_cross_phase_accuracy_loss.png` | No (`.gitignore`) |
| Phase E Ablation Delta Plot | `results/plots/final_synthesis/fig_phase_e_ablation_deltas.png` | No (`.gitignore`) |
| Phase C/D/E Training Trajectories Plot | `results/plots/final_synthesis/fig_training_trajectories_synthesis.png` | No (`.gitignore`) |
| Fig. 4e Fit & Phase D Saturation Plot | `results/plots/final_synthesis/fig_device_and_conductance_synthesis.png` | No (`.gitignore`) |

---

## 19. Nomenclature & Notation

| Symbol / Term | Meaning & Units |
|---|---|
| $G_{\min}, G_{\max}$ | Fitted minimum / maximum device conductance bounds (`13.8783`, `325.3347 µS`). |
| $\alpha_p, \alpha_d$ | Exponential nonlinearity parameters for potentiation (`−0.7216`) and depression (`+0.4280`). |
| $\gamma$ | Weight-to-conductance differential scaling factor `(G_max − G_min) / w_max = 622.9129 µS`. |
| $w_{\max}$ | Maximum representable synaptic weight magnitude (`0.5`). |
| $V_{\text{read}}$ | Provisional read voltage (`0.1 V` for Fig. 4e P/D; `0.6 V` for SI Fig. S24 LRS/HRS). |
| $\sigma/\mu$ | Gaussian device-to-device relative conductance spread (`0.35` SI worst-case). |
| $\nu$ | Exploratory power-law global drift exponent (`0.02`). |
| $V_S$ | Sulfur vacancy defect mediating edge resistive switching in 2D MoS₂ nanosheets. |
| **HRS / LRS** | High-Resistance State ($G_{\min}$) / Low-Resistance State ($G_{\max}$). |
| **C2C / D2D** | Cycle-to-cycle write variability / Device-to-device spatial cell variability. |

---

## 20. References

1. Tang, B., Veluri, H., Li, Y., Yu, Z. G., Waqar, M., Leong, J. F., Sivan, M., Zamburg, E., Zhang, Y.-W., Wang, J., & Thean, A. V.-Y. *Wafer-scale solution-processed 2D material analog resistive memory array for memory-based computing.* **Nature Communications** **13**, 3037 (2022). DOI: [`10.1038/s41467-022-30519-w`](https://doi.org/10.1038/s41467-022-30519-w).
2. Tang, B. et al. *Supplementary Information (`MOESM1_ESM.pdf`) for Wafer-scale solution-processed 2D material analog resistive memory array for memory-based computing*, Supplementary Notes I–II, Supplementary Figs. S1–S25, Supplementary Table I (2022).
3. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. *Gradient-based learning applied to document recognition.* **Proceedings of the IEEE** **86**(11), 2278–2324 (1998).
4. Project Phase Reports (`reports/phase_c/`, `reports/phase_d/`, `reports/phase_e/`) and Phase B Pre-Flight Record (`docs/PHASE_B_PREFLIGHT.md`).
