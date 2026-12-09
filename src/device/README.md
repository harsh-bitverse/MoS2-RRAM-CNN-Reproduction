# MoS₂ RRAM Device Data & Numerical Conductance Model (`src/device`)

This module handles provenance-tracked experimental conductance data, Figure 4e curve digitisation, bounded linear/nonlinear pulse-update models, and curve-fitting diagnostics.

## 1. Data Provenance & Experimental vs. Synthetic Separation

- **Experimental / digitised data** lives exclusively under [`data/device_characteristics/`](../../data/device_characteristics/README.md) and must carry `data_status` in `{"digitised_experimental", "measured_experimental"}`. [`load_experimental_csv`](experimental_data.py) enforces schema validation and rejects synthetic labels.
- **Digitised source ([`fig4e_mos2_0.48um_pd.csv`](../../data/device_characteristics/fig4e_mos2_0.48um_pd.csv)):** Extracted programmatically from the full-resolution Figure 4e PNG of Tang et al., *Nature Communications* 13, 3037 (2022), DOI `10.1038/s41467-022-30519-w` (`0.48 µm` flake).
  - **Calibration:** Linear fit to axis ticks (`X: 0..100` at `4.87 px/pulse`; `Y: 0..40 µA` at `8.8125 px/µA`) with an `11×11` hollow-square matched filter locating each red potentiation (`50` points) and blue depression (`51` points) marker center.
  - **Digitisation uncertainty:** `±0.18 µA` (`±1.8 µS` at `V_read = 0.1 V`), combining `±0.5 px` tick-line uncertainty and `±1.5 px` marker-center uncertainty.
- **Synthetic test fixtures** are generated in-memory solely inside `tests/test_device_model.py` to validate parameter recovery and are never written to `data/device_characteristics/`.

## 2. Mathematical Conductance Model (`conductance_model.py`)

Given conductance bounds $[G_{\min}, G_{\max}]$, pulse counts $N_p, N_d$, and nonlinearity parameters $\alpha_p, \alpha_d \in \mathbb{R}$ (where $\alpha = 0$ gives the exact linear limit):

- **Potentiation** ($s \in [0, 1]$):
  $$G_p(s) = G_{\min} + (G_{\max} - G_{\min}) \, f_{\alpha_p}(s)$$
- **Depression** ($q \in [0, 1]$):
  $$G_d(q) = G_{\max} - (G_{\max} - G_{\min}) \, f_{\alpha_d}(q)$$
- **Normalized nonlinearity kernel:**
  $$f_\alpha(u) = \begin{cases} u + \frac{1}{2}\alpha u(1-u) & \text{if } |\alpha| < 10^{-6} \\ \dfrac{1 - e^{-\alpha u}}{1 - e^{-\alpha}} & \text{otherwise} \end{cases}$$

For single-pulse or multi-pulse updates (`RRAMConductanceModel.step(G, direction, num_pulses)`), the current conductance $G$ is inverted back to its effective normalized state $s_k$ (or $q_k$), incremented by $\Delta n / N$ (clipped to $[0, 1]$), and mapped forward to $G_{k+1} \in [G_{\min}, G_{\max}]$. Both NumPy arrays and PyTorch Tensors are supported for downstream CNN integration.

## 3. Curve Fitting & Diagnostics (`fitting.py`)

- **Linear fit:** Ordinary least-squares regression (`G(k) = intercept + slope * k`) per branch with `RMSE`, `R²`, and mean `|ΔG|` step size.
- **Nonlinear fit:** Joint bounded nonlinear least-squares (`scipy.optimize.curve_fit`) estimating `(G_min, G_max, alpha_p, alpha_d)` (or fixing observed bounds with `fix_bounds=True`).
- **Asymmetry metrics:**
  - Model-free normalized vertical gap $|g_p(t) + g_d(t) - 1|$ over common normalized pulse grid $t \in [0, 1]$ (`mean_asymmetry_gap`, `max_asymmetry_gap`).
  - Parameter asymmetry `alpha_difference = alpha_p - alpha_d`.
- Fitted parameters are explicitly tagged `"parameter_origin": "fitted"`, distinct from measured/digitised summaries.

## 4. Assumptions & Missing Experimental Inputs

1. **Provisional $V_{\text{read}}$ for Fig. 4e:** Figure 4e reports `Current (µA)` on its Y-axis without printing $V_{\text{read}}$ on the panel. Conductances in `uS` use `read_voltage_V = 0.1 V` from the main-text P–D pulse description (Fig. 4c); under a different $V_{\text{read}}$ (e.g., `0.2 V` as in Fig. 4d), absolute conductances scale as $1 / V_{\text{read}}$ while normalized dynamics, $\alpha_p, \alpha_d$, and $R^2$ remain unchanged.
2. **Missing P–D curves for `1.20 µm` and `2.40 µm`:** Only `0.48 µm` has an incremental P–D curve in Fig. 4e; `1.20 µm` and `2.40 µm` P–D curves are not reported in the main paper or Supplementary Information and remain pending.
3. **Note on SI Hysteron Model:** Supplementary Note II / Fig. S22–S23 also discusses a multi-device reset-pulse discretization (`9` or `16` discrete states, `0.6 V` read) and a hysteron-based SPICE compact model calibrated to I–V sweeps, which will be reconciled before Module 6 integration.

## 5. Verification Commands

```powershell
# Fit linear and nonlinear models to digitised Fig. 4e data and generate plots/tables
.\.venv\Scripts\python.exe -m src.device.analyze

# Run Module 5 unit tests
.\.venv\Scripts\python.exe -m unittest tests.test_device_model -v
```

## 6. Nonideality Engine (`nonidealities.py`, Module 7)

[`nonidealities.py`](nonidealities.py) provides `NonidealitiesConfig` and `RRAMNonidealityEngine` with six independently switchable mechanisms (all defaulting to `enabled=False` / neutral):
- `StateQuantizationConfig`: discrete conductance levels (`num_states=16` SI CNN setting).
- `DeviceVariabilityConfig`: static per-device Gaussian D2D scaling (`sigma_over_mu=0.35` SI worst-case setting).
- `CycleVariabilityConfig`: per-pulse stochastic C2C perturbation (exploratory).
- `ReadNoiseConfig`: transient forward-pass conductance noise leaving stored `g_pos`/`g_neg` untouched (exploratory).
- `DriftConfig`: power-law retention drift $G(t) = \text{clip}(G_0 (t/t_0)^{-\nu}, G_{\min}, G_{\max})$ (disabled by default; exploratory).
- `StuckAtFaultConfig`: fixed stuck-at-HRS (`G_min`) and stuck-at-LRS (`G_max`) cell masks (exploratory).

See [`experiments/nonidealities/README.md`](../../experiments/nonidealities/README.md) for the paper-supported vs. exploratory parameter breakdown.

## 7. Flake-Size Comparative Analysis (`flake_size_analysis.py`, Module 8)

[`flake_size_analysis.py`](flake_size_analysis.py) parses and validates [`flake_size_comparison.csv`](../../data/device_characteristics/flake_size_comparison.csv) across `0.48 µm`, `1.20 µm`, and `2.40 µm`, computing CV%, Student-$t$ / chi-squared 95% CIs where $N=50$ is known (SI Fig. S12), derived `0.6 V` separation metrics (explicitly tagged as derived from SI Fig. S24 visual estimates), and separating hypothetical sensitivity inputs (`HypotheticalFlakeSensitivityScenario`) from experimental data. See [`experiments/flake_size/README.md`](../../experiments/flake_size/README.md).
