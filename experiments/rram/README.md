# RRAM-Constrained CNN Experiment (`experiments/rram`)

This module integrates the fitted `0.48 µm` MoS₂ RRAM conductance update model ([`src/device/conductance_model.py`](../../src/device/conductance_model.py)), differential signed weight mapping ([`src/device/weight_mapping.py`](../../src/device/weight_mapping.py)), and pulse-based weight updater ([`src/training/rram_updater.py`](../../src/training/rram_updater.py)) into CNN training on MNIST.

## 1. Supplementary Information Audit Summary (Phase A)

Audited against the primary paper (*Nature Communications* 13, 3037, 2022, DOI: `10.1038/s41467-022-30519-w`, Fig. 4e–g) and **Supplementary Information (`MOESM1_ESM.pdf`, Note II pp. 21–23, Figs. S22–S24, Table I)**:

### Verified from Paper & Supplementary Information
- **CNN Topology (Fig. 4g & Supplementary Table I):** `CN1 (Convolutions + Max-Pooling + ReLU) -> FC1 (VMM + ReLU) -> FC2 (VMM + Softmax)`, `5` filters of `7×7`, `30` FC1 hidden neurons, `10` outputs, `100` epochs.
- **Training Subset Size (main text):** `50,000` training images used in the paper's DCNN simulation.
- **Reported Accuracies (not independently reproduced):** `98.24%` (GPU), `98.02%` (MoS₂ RRAM, `0.48 µm`).
- **Distinct State-Count Settings in SI Note II:**
  - **9 states (`Fig. S22`):** `20` devices (`5×5 µm²`) measured over `90` identical reset pulses (`-1.7 V / 100 ns`, read at `0.6 V`) showing `2×` linear conductance modulation, partitioned into `9` states to characterize device-to-device variability.
  - **16 states (`SI Note II CNN simulation`, p. 22):** RRAM conductance divided into **`16` discrete states** with **`3`-bit input image** and **`4`-bit kernel resolution**, using pulse-width modulation (PWM) for VMM.
  - **Variability model (`SI Note II`, pp. 22–23):** Gaussian current variation about the mean per discrete state (`σ/μ = 0.35` worst-case scenario for `0.48 µm` CNN simulations; Fig. S24 bootstrap HRS/LRS spread at `0.6 V` is `<10%`).

### Unresolved Details & Discrepancies
1. **Input Size vs. Supplementary Table I Discrepancy:** Main text & Fig. 4g specify `28×28` compressed to `14×14` (which visually shows `8×8` feature maps and `4×4` pooled maps in Fig. 4g), whereas Supplementary Table I lists `CN: (7×7, 5, 1)` and `FC: 30×605` (`605 = 5 × 11 × 11`, matching `28×28 -> 22×22 -> 11×11`). Kept configurable rather than silently altered.
2. **Weight-to-Conductance Mapping & Training Update Rule:** Supplementary Note II defers exact mapping and pulse/quantization training algorithms to external references (Veluri et al., IEEE IoTJ 2021 & IEEE TNNLS 2021, Refs. 6–7). Exact equations are not printed in the SI.
3. **Fig. 4e Read Voltage:** Fig. 4e plots `Current (µA)`; `V_read = 0.1 V` is inferred provisionally from the Fig. 4c P–D text.
4. **Nonideality Noise (Module 7):** Gaussian `σ/μ = 0.35` variability injection is deferred to Module 7 (`experiments/nonidealities/`).

## 2. Weight Mapping & Update Equations (Provisional)

### Differential Pair Mapping (`src/device/weight_mapping.py`)
$$G_0 = \frac{G_{\min} + G_{\max}}{2}, \quad \gamma = \frac{G_{\max} - G_{\min}}{w_{\max}}$$
$$G^+ = \text{clip}\!\left(G_0 + \frac{\gamma}{2} w,\; G_{\min},\; G_{\max}\right), \quad G^- = \text{clip}\!\left(G_0 - \frac{\gamma}{2} w,\; G_{\min},\; G_{\max}\right), \quad w_{\text{eff}} = \frac{G^+ - G^-}{\gamma}$$

### Four Distinct Quantities During Each Training Step (`src/training/rram_updater.py`)
1. **Ideal gradient update:** $-\eta \nabla_{W_{\text{eff}}} \mathcal{L}$
2. **Desired weight change:** $\Delta W_{\text{desired}} = -\eta \nabla_{W_{\text{eff}}} \mathcal{L}$
3. **Device-constrained conductance change:** Converted to $\Delta G_{\text{branch}} = \frac{\gamma}{2}|\Delta W_{\text{desired}}|$, quantized into integer pulses $n_{\text{pulses}}$ (`stochastic` rounding by default using a seeded `torch.Generator`), and applied to $(G^+, G^-)$ via `RRAMConductanceModel.step()` (`potentiation` on $G^+$ and `depression` on $G^-$ when $\Delta W > 0$; reversed when $\Delta W < 0$).
4. **Effective reconstructed weight:** $W_{\text{eff}} = (G^+ - G^-) / \gamma$ is written back into `param.data` for the next forward pass. Biases remain digital FP32 by default (`map_biases: false`). When optional Module 7 nonidealities (`RRAMNonidealityEngine`) are supplied to `RRAMWeightUpdater`, read-time effects (`read_noise`, `drift`, `d2d_variability`, `stuck_at_faults`) are applied cleanly via `prepare_forward_weights()` without mutating stored conductances; when omitted or disabled, Module 6 behaviour is unchanged.

## 3. Update Diagnostics & Pulse-Resolution Trade-off (Validated)

A single-step and 5-epoch diagnostic audit confirmed that the differential mapping, potentiation/depression directions, conductance bounds, and weight reconstruction are **mathematically exact** (with `pulse_quantization="continuous"` closely matching ideal FP32 SGD).

### Why `lr = 0.02, w_max = 1.0` Fires Sparse Pulses (`~0.05%`)
1. **Analytical 1-pulse weight increment:** With $w_{\max} = 1.0$, $N_p = 50$, $N_d = 51$, and $\gamma = (G_{\max} - G_{\min})/w_{\max} = 311.46\,\mu\text{S}$:
   $$\Delta W_{\text{1 pulse, linear}} = w_{\max}\left(\frac{1}{N_p} + \frac{1}{N_d}\right) \approx 0.03961, \qquad \Delta W_{\text{1 pulse, fitted}}(w=0) = \frac{6.5442 - (-6.1740)}{311.4564} = 0.04084$$
2. **Gradient vs. pulse scale mismatch:** On `MoS2BaselineCNN`, initial weights lie in `[-0.182, +0.182]` (using only `56.7 µS` of the `311.5 µS` conductance window when `w_max = 1.0`), and single-batch gradient magnitudes have `median = 4.11e-4`, `mean = 9.91e-4`, `max = 1.69e-2`. At `lr = 0.02`, desired weight steps have `mean = 1.98e-5` (`n_cont` `mean = 5.00e-4`, `max = 8.51e-3 < 0.5`).
3. **Quantisation & bias behaviour:**
   - Under `round` or `floor` at `lr = 0.02`, `0%` of mapped synaptic weights receive pulses; any small loss drop (`-0.000417` in 1 step) arises solely from the `45` unmapped digital biases when `map_biases = false` (`delta_loss = 0.000000` when `map_biases = true`).
   - Under `stochastic` rounding, synapses fire `1` pulse (`±0.041` weight step) with probability `~0.05%` per batch (`~0.01%–0.1%`).
4. **Justified workstation options (without inventing paper parameters):**
   - Tightening `w_max` toward the empirical weight scale (e.g., `w_max = 0.25–0.5`) utilizes more of `[G_min, G_max]` and halves $\Delta W_{\text{1 pulse}}$.
   - Scaling `learning_rate` to match $\Delta W_{\text{1 pulse}}$ (e.g., `lr = 0.5–1.0` with `w_max = 0.5` under `stochastic` rounding) increases pulse firing to `~11.3%` and reduces 5-epoch subset loss from `2.309` to `1.798`.
   - Alternatively, ex-situ training + quantized state mapping (or sub-pulse gradient accumulation) avoids single-step pulse quantization bottlenecks; exact paper selection remains `TBD` pending Refs. 6–7.

## 4. Verification & Lab Execution Commands

```powershell
# Battery-safe 2-epoch subset smoke run (outputs under rram_smoke_test/)
.\.venv\Scripts\python.exe -m experiments.rram.run_rram --smoke

# Full 100-epoch RRAM-constrained run (laboratory workstation)
.\.venv\Scripts\python.exe -m experiments.rram.run_rram --run-name rram_0.48um_full
```
