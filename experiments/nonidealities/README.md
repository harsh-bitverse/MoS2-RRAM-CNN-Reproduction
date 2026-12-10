# RRAM Nonidealities Study (`experiments/nonidealities`)

This module investigates how individual and combined MoS₂ RRAM nonidealities affect CNN training and accuracy on MNIST, while preserving both the ideal FP32 baseline (`experiments/baseline/`) and the Module 6 ideal RRAM reference (`experiments/rram/`).

## Paper-Supported vs. Exploratory Parameters

| Parameter/mechanism | Paper-supported value | Exploratory setting | Default |
|---|---|---|---|
| Finite state quantization (`state_quantization`) | `16` discrete states for CNN simulation (SI Note II, p. 22); `9` states in Fig. S22 is a separate 20-device variability characterization | Any configurable `num_states >= 2` | `enabled: false`, `num_states: 16` |
| Device-to-device variability (`d2d_variability`) | Gaussian variation `sigma/mu = 0.35` worst-case CNN simulation setting for `0.48 µm` (SI Note II, p. 23); Fig. S24 `0.6 V` HRS/LRS spread `<10%` | Fixed per-device multiplicative factor vs `resample_each_step: true` | `enabled: false`, `sigma_over_mu: 0.35`, `resample_each_step: false` |
| Cycle-to-cycle variability (`c2c_variability`) | Qualitative edge-switching C2C mechanism discussed (Fig. S11); no CNN pulse-noise constant reported | Gaussian/uniform programming perturbation (`scale = 0.05`, `relative = true`) | `enabled: false`, `scale: 0.05` |
| Read noise (`read_noise`) | RTN trace observed at `1 V` HRS (Fig. S8); no CNN read-noise `sigma` reported | Transient relative/absolute forward-pass noise (`mode = "relative"`, `sigma = 0.02`) | `enabled: false`, `sigma: 0.02` |
| Conductance drift (`drift`) | Retention measured `10^3 s` (Fig. 4d) / extrapolated `10 yr` (Fig. S15); no drift exponent reported | Power-law drift `G(t) = clip(G0 * (t/t0)^(-nu), g_min, g_max)` (`nu = 0.02`, `10 s/step`) | `enabled: false`, `drift_exponent: 0.0` |
| Stuck-at faults (`stuck_at_faults`) | Not reported as a CNN simulation parameter in paper/SI | Fixed mutually exclusive `stuck_hrs_fraction = 0.02`, `stuck_lrs_fraction = 0.02` | `enabled: false`, `0.0` / `0.0` |
| Nonlinearity & asymmetry (`conductance_model`) | Fitted from digitised Fig. 4e (`0.48 µm`, `50` P / `51` D pulses, `alpha_p = -0.7216`, `alpha_d = 0.4280` at provisional `V_read = 0.1 V`) | Linear reference (`alpha_p = alpha_d = 0.0`); `1.20 / 2.40 µm` P–D curves unavailable | Fitted `0.48 µm` (`configs/device_mos2.yaml`) |

## Mathematical Formulations

- **State Quantization (Read-Time Finite-State Model):** Stored conductances (`g_pos`, `g_neg`) accumulate sub-bin programming pulses without post-step snapping; during forward readout (`compute_read_conductances`), a temporary tensor view is quantized via $\Delta G_q = \frac{G_{\max} - G_{\min}}{N_{\text{states}} - 1}$, $Q(G) = \text{clip}\!\left(G_{\min} + \text{round}\!\left(\frac{G - G_{\min}}{\Delta G_q}\right)\Delta G_q,\; G_{\min},\; G_{\max}\right)$, preserving stored pulse trajectories and reporting `quantization_rmse_uS`.
- **D2D Variability:** Static per-cell factor $m_i \sim \max(0,\, \mathcal{N}(1,\, (\sigma/\mu)^2))$ sampled once at initialization (`resample_each_step=false`, default seed `runtime.seed + 1000`), applied as $\text{clip}(G_i \cdot m_i,\, G_{\min},\, G_{\max})$.
- **C2C Variability:** Applied only on pulsed cells (`pulses > 0`, default seed `runtime.seed + 2000`): $G_{\text{c2c}} = \text{clip}(G_{\text{prev}} + \Delta G_{\text{det}}(1 + \text{scale}\cdot\xi),\, G_{\min},\, G_{\max})$ (when `relative=true`).
- **Read Noise:** Applied transiently to forward weights via `prepare_forward_weights()` without mutating stored `g_pos` / `g_neg` (default seed `runtime.seed + 3000`).
- **Conductance Drift:** Power-law decay $G(t) = \text{clip}(G_0 (t / t_0)^{-\nu},\; G_{\min},\; G_{\max})$ with $t, t_0$ in seconds and dimensionless exponent $\nu \ge 0$ (`enabled=false` by default).
- **Stuck-at Faults:** Fixed cell masks (`STUCK_HRS -> G_min`, `STUCK_LRS -> G_max`) sampled once at initialization (default seed `runtime.seed + 4000`) and re-enforced after every programming step.

## Limitations of Available Experimental Data

1. P/D pulse curves are digitised only for `0.48 µm` (Fig. 4e); `1.20 µm` and `2.40 µm` P/D pulse curves are absent in the paper/SI and are not fabricated.
2. `sigma/mu = 0.35` is an SI worst-case CNN simulation setting rather than a universal measured constant across all devices.
3. C2C scale, read-noise `sigma`, drift exponent `nu`, and stuck-at fault fractions are **exploratory modelling parameters** and must not be cited as paper-measured values.

## Verification & Execution Commands

```powershell
# Battery-safe 1-epoch subset smoke run across selected scenarios
.\.venv\Scripts\python.exe -m experiments.nonidealities.run_nonidealities --smoke --scenarios ideal_rram_reference finite_states_16 d2d_variability_si_0_35 combined_nonidealities_exploratory

# Full nonidealities study (laboratory workstation)
.\.venv\Scripts\python.exe -m experiments.nonidealities.run_nonidealities --run-name nonidealities_full
```
