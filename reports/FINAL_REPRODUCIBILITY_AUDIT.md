# Final Reproducibility & Provenance Audit (`Phase F`)

**Project:** MoS₂ RRAM-Based CNN for MNIST Classification  
**Audit Commit:** `0448fafb0f0f5d50b95136dd9b41533e3ee6bac6` (`main`, clean working tree)  
**Primary Sources Audited:** Main publication (*Nature Communications* 13, 3037, 2022, DOI: `10.1038/s41467-022-30519-w`) and Supplementary Information (`MOESM1_ESM.pdf`).

---

## 1. Executive Verification Summary

All **21 canonical experiments** (`6` Phase C, `4` Phase D, `11` Phase E), Module 5 device fits, Module 8 flake-size analyses, and all **78 automated unit tests** were independently cross-verified directly against source code, YAML configurations, saved `evaluation_summary.json` / `scenario_summary.json`, `training_history.csv`, `per_class_metrics.csv`, and serialized PyTorch checkpoints (`best.pt` and `last.pt`).

| Audit Dimension | Status | Verified Outcome |
|---|---|---|
| Git Provenance (`21/21` runs) | **PASS** | Every run logged `dirty = False` on `main` (`f05a5c4`, `481cf5a`, `15b3dee`, `30e5765`, `73db379`, `344ff6a`). |
| Dataset Partitioning & Isolation | **PASS** | Exact `50,000` train / `10,000` val / `10,000` test disjoint partition (`split_seed = 42`, `train_val_disjoint = True`, `test_split_isolated = True`). |
| Checkpoint Selection & Test Protocol | **PASS** | All `best.pt` epochs match `argmax(val_accuracy)` in `training_history.csv`; `last.pt` reaches epoch `100`; test set is evaluated once from `best.pt`. |
| RRAM State Persistence | **PASS** | All 15 Phase D/E `best.pt` & `last.pt` checkpoints preserve `rram_state_dict`, RNG states, and `best_metric`. |
| Stored vs. Read Conductance Separation | **PASS** | Phase B fix verified in `src/training/rram_updater.py`: `compute_read_conductances()` does not mutate `g_pos` or `g_neg`. |
| Deterministic Nonideality Seeds | **PASS** | `NonidealitiesConfig.from_dict` deterministically derives `1042 / 2042 / 3042 / 4042` from `seed = 42` for D2D, C2C, Read Noise, and Faults. |
| Cross-Report Consistency (`8` reports) | **PASS (with 1 subtle metric note)** | All test accuracies, losses, macro-F1s, and best/Ep-100 val accuracies match raw artifacts; 1 diagnostic column caveat documented in §2.3 below. |

---

## 2. Independent Code Verification & Discovered Implementation Subtlety

### 2.1 Verified Critical Invariants (`src/training/rram_updater.py`, `rram_trainer.py`, `nonidealities.py`)

1. **Differential Cell Mapping (`DifferentialWeightMapper`):** Maps signed weights (`w_max = 0.5`, $\gamma = (G_{\max} - G_{\min}) / w_{\max} \approx 622.9129\;\mu\text{S}$) to `(g_pos, g_neg)` pairs on `conv1.weight`, `fc1.weight`, and `fc2.weight`. Convolution and FC biases (`45` parameters total in both architectures) remain FP32 digital and are updated with PyTorch SGD (`map_biases = false`).
2. **Pulse Resolution & Stochastic Rounding:** A mid-range Fig. 4e pulse steps $G$ by $\sim 6.17\text{–}6.54\;\mu\text{S}$, giving nominal single-pulse step $\Delta W \approx 2 \cdot \Delta G_{\text{avg}} / \gamma \approx 0.0198$ per dual-branch pulse. Using stochastic Bernoulli rounding, sub-unity continuous pulse demands $p \in (0, 1)$ trigger updates proportionally while small gradients below threshold accumulate zero discrete pulses.
3. **Evaluation Fidelity:** `evaluate_rram_model()` calls `updater.prepare_forward_weights(..., apply_read_noise=True)` while leaving `g_pos`/`g_neg` completely unmutated. Verified bit-exact across 5 repeated read-noise evaluations in both E2 (`read_noise_exploratory`) and E3 (`combined_nonidealities_exploratory`).
4. **D4 $\equiv$ E1 Reference Parity:** `D4` (`canon28_rram_discrete_s42`) and `E1 ideal_rram_reference` produced bit-identical results across all epochs (`best_ep = 91`, `val = 97.70%`, `test_acc = 97.67%`, `loss = 0.080077`, `233` errors), confirming full determinism on fixed seed/GPU hardware.

### 2.2 Remaining Implementation Caveats & Code Findings

1. **Phase E `mean_abs_actual_dw` Diagnostic Definition (`src/training/rram_updater.py:273, 328–338`):**
   Audit of `rram_updater.py` confirms that `w_before` is computed from **stored** `(self.g_pos, self.g_neg)` (line 273), whereas `w_after` is reconstructed from **read-view** `compute_read_conductances(..., apply_read_noise=False)` (lines 328–333). Consequently, when read-time transforms are active (`finite_states_16`: `0.012672`, `d2d_variability_si_0_35`: `0.107030`, `conductance_drift_exploratory`: `0.049041`, `combined`: `0.114339`), `mean_abs_actual_dw` reflects `|w_read_after - w_stored_before|` rather than purely the pulse programming delta. Forward pass weights and training updates are unaffected, but this diagnostic column must not be misinterpreted as physical programming drift per step.
2. **Global Scalar Conductance Drift Clock (`src/device/nonidealities.py`):**
   `conductance_drift_exploratory` maintains one shared scalar `elapsed_time_s` incremented by `dt_per_step_s = 1.0 s` per optimizer step across `100` epochs (`~782` steps/epoch; total `t = 656,881 s` at `best.pt`, `782,001 s` at Epoch 100), shrinking read conductances globally toward `G_min` by factor $t^{-\nu}$ (`0.7650` / `0.7623` for $\nu = 0.02$). Because newly programmed cells experience the same global elapsed `t` as unprogrammed cells, this serves strictly as an **exploratory global-clock retention stress test**, not a per-cell retention physics model.
3. **DataLoader RNG & Non-Deterministic CUDA Atomics:**
   Checkpoints save/restore `random`, `numpy`, CPU/CUDA PyTorch RNG, `rram_state_dict`, and DataLoader generator states. However, `torch.use_deterministic_algorithms(True)` is not strictly forced; backward scatter kernels (`MaxPool2d` / `Conv2d`) on different GPU hardware could still exhibit tiny floating-point accumulation differences despite `cudnn.deterministic = True`.
4. **Runner Schema Consistency:**
   - `experiments/baseline/run_baseline.py` and `experiments/rram/run_rram.py` do not record `runtime_seconds` inside `evaluation_summary.json`; process runtimes in Phase C/D reports came from external PowerShell timing.
   - `nonideality_comparison.csv` logs `final_val_accuracy` (Epoch 100) and `test_accuracy` (`best.pt`), omitting `best_epoch` and `best_val_accuracy`; those were extracted from each scenario's `training_history.csv` and `best.pt`.

---

## 3. Complete Parameter Provenance Classification

| Parameter / Component | Configured Value(s) | Classification | Primary Evidence / Rationale |
|---|---|---|---|
| Dataset & Split Count | MNIST `50,000` train / `10,000` test | **Directly reported** | SI Table I (`50,000` train, `#Epochs = 100`, 10 classes); `10,000` val split from PyTorch 60k pool (`val_fraction = 1/6`). |
| Training Duration | `100` epochs | **Directly reported** | Main text & SI Table I (`#Epochs = 100`). |
| Conv Layer Kernel & Count | `5` filters of `7×7` | **Directly reported** | Main text, Fig. 4g, & SI Table I (`CN: (7×7, 5, 1)`). |
| Hidden & Output FC Widths | `30` hidden, `10` output | **Directly reported** | Main text (`30 neurons`), SI Table I (`FC: 30×605`, `SM: 10×30`). |
| Input Image Dimensions | `14×14` vs. `28×28` | **Unresolved discrepancy** | Main text/Fig. 4g show `14×14` (`flatten_dim = 80`); SI Table I `30×605` implies `28×28` (`5×11×11 = 605`). Both canonical topologies run. |
| Pooling Type & Geometry | `MaxPool2d(2×2, s=2)` | **Inferred** | SI Table I footnote `CN: Convolution Layer + Max-pool Layer`; `(2×2, s=2)` required for `(22×22)->(11×11)` giving `5×11×11 = 605`. |
| Conv Stride, Padding, Bias | `stride = 1, padding = 0, bias = True` | **Exploratory / Inferred** | `stride=1, padding=0` required by `28->22`; bias presence not stated in main text or SI. |
| Activations & Loss | `ReLU`, `CrossEntropyLoss` | **Exploratory / Inferred** | Not reported in paper/SI; `CrossEntropyLoss` aligns with SI `SM` (`softmax`) label. |
| Baseline / RRAM Optimizers | Baseline `Adam (lr=0.001)`, RRAM `SGD (lr=0.5, bs=64)` | **Exploratory** | Optimizer, batch size, and learning rate are not specified in paper or SI; `lr=0.5, w_max=0.5` set by Phase B pulse calibration. |
| Compression & Scaling | Bilinear resize (`28→14`), scale `[0, 1]` (`0–1` norm) | **Exploratory** | Exact `28→14` compression algorithm and normalization bounds unstated in paper. |
| `0.48 µm` P/D Waveform | `50P` (`1.0–1.75 V`, `100 ns`), `51D` (`−1.5 to −2.25 V`, `500 ns`) | **Directly reported + Digitised** | Voltage/pulse specs reported in Fig. 4e / Methods; conductance points digitised from Fig. 4e (`±1.8 µS`). |
| Read Voltage $V_{\text{read}}$ | `0.1 V` (provisional) | **Inferred** | Fig. 4c read pulse text gives `0.1 V`; Fig. 4e plots current without printing $V_{\text{read}}$ explicitly in panel caption. |
| Conductance Model Params | $G_{\min}=13.8783$, $G_{\max}=325.3347$, $\alpha_p=-0.7216$, $\alpha_d=0.4280$ | **Fitted** | Joint nonlinear exponential fit to digitised Fig. 4e points (`R² = 0.9893`, `RMSE = 9.35 µS`). |
| Differential Weight Mapping | `G+ − G−` pair, `w_max = 0.5`, digital biases | **Exploratory** | Dual-cell push-pull convention; exact weight mapping equations & PWM circuitry (external Refs. 6–7) omitted from SI. |
| `16`-State Quantization | `num_states = 16`, read-time grid | **Paper SI setting (impl. read-time)** | SI Note II reports `16` states for CNN simulation (`9` states separately for array characterization). |
| D2D Variability (`σ/μ = 0.35`) | Gaussian fixed cell scaling, `std = 0.35` | **Paper SI worst-case setting** | SI Fig. S22–S23 worst-case Gaussian variation on `0.48 µm`; paper also uses external variability-compensation schemes. |
| C2C, Read Noise, Drift, Faults | `C2C=5%`, `Read=2%`, `ν=0.02`, `HRS/LRS=2%` | **Exploratory** | Stress-test magnitudes chosen to probe robustness where empirical multi-state hardware distributions are unprinted. |
| Flake `1.20 / 2.40 µm` Data | $V_{\text{set}}/V_{\text{reset}}$ (`N=50`), S24 `I @ 0.6 V` | **Reported / Visual estimate / Gap** | Switching voltages reported in SI Fig. S12; HRS/LRS read from Fig. S24; **no P/D curves or CNN sims available**. |

---

## 4. Exact Reproduction Gaps Preventing Claim of Exact Paper Reproduction

1. **Unresolved `14×14` vs. `28×28` Topology:** Primary text + Fig. 4g illustrate `14×14` input (`80` flattened features), whereas SI Table I prints `FC: 30×605` (`28×28` with `7×7` valid conv + `2×2` max pool). Neither hypothesis is contradicted cleanly without author clarification.
2. **Omitted Training Hyperparameters & Circuit Models:** Optimizer choice, learning rate, batch size, weight initialization, activation functions, downsampling kernel, `3-bit`/`4-bit` PWM timing circuits, and hardware variability-compensation algorithms (cited as external Refs. 6–7 in SI Note II) are absent from `MOESM1_ESM.pdf`.
3. **Closed-Loop Retraining vs. Off-Chip / Ex-Situ Transfer:** Our Phase D/E experiments perform **in-situ nonideality-aware pulse retraining** over 100 epochs, whereas many hardware-aware CNN works train ex-situ or inject compensation schemes. Therefore, Phase E metrics measure robustness under closed-loop adaptation, **not** post-training open-loop inference collapse or physical MoS₂ array VMM measurement.
4. **Missing `1.20 µm` and `2.40 µm` P/D Curves:** Only `0.48 µm` possesses Fig. 4e incremental conductance curves; comparative CNN accuracies for `1.20 µm` and `2.40 µm` cannot be simulated empirically.

---

## 5. Git History & Test Integrity Check

- **Commit Continuity (`20` commits prior to Phase F):** Repository contains clean chronological history from initial scaffold (`b2144d8`) through Modules 1–8, Phase A/B fixes (`f05a5c4`), Phase C (`9d51550`), Phase D (`7befc55`), and Phase E (`0448faf`). Zero history rewrites or uncommitted code drift occurred.
- **Unit Test Suite Verification:** All **78 unit tests** across all modules (`test_utils`, `test_mnist_scripts`, `test_mnist_pipeline`, `test_cnn_model`, `test_training_evaluation`, `test_device_model`, `test_rram_training`, `test_nonidealities`, `test_flake_size_analysis`, `test_phase_b_preflight`) executed and passed on `NVIDIA RTX 4000 Ada Generation Laptop GPU` (`78/78 ok`).
