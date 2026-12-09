# MoS₂ Flake-Size Comparative Analysis (`experiments/flake_size`)

This module performs a scientifically grounded comparison of solution-processed MoS₂ RRAM devices fabricated from lateral flake-size suspensions **0.48 µm** (Suspension A), **1.20 µm** (Suspension B), and **2.40 µm** (Suspension C) reported in *Nature Communications* 13, 3037 (2022), DOI: `10.1038/s41467-022-30519-w`, and its Supplementary Information (`MOESM1_ESM.pdf`).

## Comparative Evidence Table

| Property | 0.48 µm | 1.20 µm | 2.40 µm | Evidence status |
|---|---|---|---|---|
| Suspension batch ID | Suspension A | Suspension B | Suspension C | Directly reported (Main text & Fig. 3a–c) |
| Film step height (AFM) | `10.7 nm` | `11.4 nm` | `10.5 nm` | Directly reported (SI Fig. S4b–d, p. 4) |
| $V_{\text{set}}$ mean $\pm\,\sigma$ ($N=50$) | `1.08 ± 0.21 V` (`CV = 19.44%`, 95% mean CI `[1.020, 1.140] V`) | `1.29 ± 0.25 V` (`CV = 19.38%`, 95% mean CI `[1.219, 1.361] V`) | `1.52 ± 0.44 V` (`CV = 28.95%`, 95% mean CI `[1.395, 1.645] V`) | Directly reported (`mean`, `σ`, `N=50` from SI Fig. S12a–c, p. 9) + Derived (`CV%`, 95% CI) |
| $V_{\text{reset}}$ mean $\pm\,\sigma$ ($N=50$) | `−1.05 ± 0.19 V` (`CV = 18.10%`, 95% mean CI `[−1.104, −0.996] V`) | `−1.18 ± 0.22 V` (`CV = 18.64%`, 95% mean CI `[−1.243, −1.117] V`) | `−1.31 ± 0.26 V` (`CV = 19.85%`, 95% mean CI `[−1.384, −1.236] V`) | Directly reported (`mean`, `σ`, `N=50` from SI Fig. S12d–f, p. 9) + Derived (`CV%`, 95% CI) |
| LRS Set Current @ `0.6 V` | `~450 µA` (`~750 µS`) | `~375 µA` (`~625 µS`) | `~485 µA` (`~808 µS`) | Visual estimate from SI Fig. S24 (p. 18; raw data & $N$ unavailable) |
| HRS Reset Current @ `0.6 V` | `~25.0 µA` (`~41.7 µS`) | `~12.0 µA` (`~20.0 µS`) | `~9.5 µA` (`~15.8 µS`) | Visual estimate from SI Fig. S24 (p. 18; raw data & $N$ unavailable) |
| Derived On/Off Ratio @ `0.6 V` | `~18.0×` | `~31.3×` | `~51.1×` | Derived from SI Fig. S24 visual estimates (CI unavailable without $N$) |
| Conductance spread (SI Note II) | `<10%` of mean | `<10%` of mean | `<10%` of mean | Directly reported qualitative upper bound (SI Note II, p. 23) |
| Incremental P/D pulse curve | Digitised (`Fig. 4e`, `50P/51D`, `3.69–321.4 µS` @ provisional `0.1 V`, fitted `α_p=−0.7216, α_d=0.4280`) | **Unavailable** | **Unavailable** | Digitised (`0.48 µm`) / Unavailable (`1.20`, `2.40 µm`) |
| Reported CNN Accuracy | `98.02%` (`100` epochs, `50,000` train images) | **Unavailable** | **Unavailable** | Directly reported (`0.48 µm`, Fig. 4f) / Unavailable (`1.20`, `2.40 µm`) |

## Physical Interpretation

### Explanations Stated by the Authors
- Resistive switching is mediated by **sulfur vacancies ($V_S$)** migrating along MoS₂ nanosheet edges (not oxygen vacancies; confirmed via KPFM, C-AFM, XPS stoichiometry `Mo:S = 1:1.93`, and DFT calculations).
- Reducing lateral flake size increases the **edge-to-basal-plane ratio**, increasing accessible $V_S$ edge density and lowering the DFT-computed $V_S$ diffusion energy barrier (`0.75 eV` for `8.4 Å` vs `1.49 eV` for `19.4 Å` nanoflakes, and `4.35 eV` perpendicular to perfect bilayer MoS₂).
- Smaller flakes provide shorter, less tortuous, and more uniform $V_S$ percolation paths (SI Fig. S11), lowering both mean switching voltages ($|V_{\text{set}}|, |V_{\text{reset}}|$) and switching-voltage variability ($\sigma$).

### Independent Analysis & Trade-offs
- **Switching uniformity vs. memory window trade-off:** Switching-voltage dispersion ($\text{CV}\%$) stays nearly unchanged from `0.48 µm` (`19.44% / 18.10%`) to `1.20 µm` (`19.38% / 18.64%`), then rises sharply at `2.40 µm` (`28.95% / 19.85%`). Conversely, SI Fig. S24 visual estimates indicate larger flakes exhibit a larger LRS/HRS ratio (`~18× → ~31× → ~51×`) primarily due to lower HRS leakage current (`~25 → ~12 → ~9.5 µA`), while SI Note II reports `<10%` conductance spread across all three sizes without a monotonic pattern.
- **Scale distinction:** DFT diffusion calculations (Fig. 3d / Fig. S13) examine sub-`2 nm` (`8.4–19.4 Å`) model flakes, providing mechanistic trend evidence rather than direct continuum simulations of `0.48–2.40 µm` flakes.

## Implications for CNN Simulation & Required Measurements

- **`0.48 µm`:** Retains the digitised Fig. 4e P/D dataset ([`fig4e_mos2_0.48um_pd.csv`](../../data/device_characteristics/fig4e_mos2_0.48um_pd.csv)) and fitted model used in Modules 5–7.
- **`1.20 µm` and `2.40 µm`:** No synthetic P/D curves or CNN accuracies are fabricated. Although SI Note II (p. 23) argues conceptually that its error-compensation scheme would keep CNN accuracy unaltered across flake sizes, **no empirical P/D curves or CNN runs are reported for `1.20 µm` or `2.40 µm`**.
- **Minimum measurements required for a complete three-size CNN comparison:**
  1. Incremental potentiation and depression conductance-vs-pulse curves under matched pulse protocols for `1.20 µm` and `2.40 µm`.
  2. Explicit read voltage ($V_{\text{read}}$) and cycle-to-cycle / device-to-device distributions across intermediate analog states for `1.20 µm` and `2.40 µm`.
  3. Retention drift and fault/yield statistics at CNN operating biases for all three flake sizes.

*(For exploratory what-if modelling only, `HypotheticalFlakeSensitivityScenario` in [`src/device/flake_size_analysis.py`](../../src/device/flake_size_analysis.py) requires explicit caller-supplied hypothetical parameters and tags outputs `HYPOTHETICAL_SENSITIVITY_ONLY_NOT_EXPERIMENTAL_DATA_OR_REPRODUCTION`.)*

## Execution Commands

```powershell
# Generate comparative flake-size tables, summary JSON, and plots
.\.venv\Scripts\python.exe -m experiments.flake_size.run_flake_size_analysis

# Run Module 8 unit tests
.\.venv\Scripts\python.exe -m unittest tests.test_flake_size_analysis -v
```
