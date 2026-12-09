# Experimental Device Characteristics (`data/device_characteristics`)

This directory stores **only** experimentally measured or paper-digitised MoS₂ RRAM characteristics. Synthetic test fixtures and simulated device outputs are strictly excluded from this folder.

## Files & Provenance

| Flake Size | Status | File | Source & Notes |
|---|---|---|---|
| `0.48 µm` | **Digitised** | [`fig4e_mos2_0.48um_pd.csv`](fig4e_mos2_0.48um_pd.csv) | Digitised from **Fig. 4e** of *Nature Communications* 13, 3037 (2022), DOI: `10.1038/s41467-022-30519-w`. Contains `50` potentiation points (`1.015–1.75 V`, `100 ns`) and `51` depression points (`−1.50 to −2.25 V`, `500 ns`). Fig. 4e plots `Current (µA)` vs `Pulse number`; `conductance_value` (`uS`) is derived using provisional `read_voltage_V = 0.1 V` inferred from the main-text Fig. 4c P–D pulse description. |
| `1.20 µm` | **Unavailable / Pending (P/D)** | [`flake_size_comparison.csv`](flake_size_comparison.csv) | Comparative switching voltages (SI Fig. S12, `N=50`), film thickness (SI Fig. S4), and visual HRS/LRS estimates (SI Fig. S24) catalogued in `flake_size_comparison.csv`; incremental P/D pulse curve unavailable in paper/SI. |
| `2.40 µm` | **Unavailable / Pending (P/D)** | [`flake_size_comparison.csv`](flake_size_comparison.csv) | Comparative switching voltages (SI Fig. S12, `N=50`), film thickness (SI Fig. S4), and visual HRS/LRS estimates (SI Fig. S24) catalogued in `flake_size_comparison.csv`; incremental P/D pulse curve unavailable in paper/SI. |

## CSV Schema

Every row follows the validated schema in [`src/device/experimental_data.py`](../../src/device/experimental_data.py):
`flake_size_um`, `direction`, `pulse_index`, `global_pulse_number`, `applied_voltage_V`, `pulse_width_ns`, `current_uA`, `read_voltage_V`, `conductance_value`, `conductance_units`, `source_figure`, `digitisation_method`, `uncertainty`, `uncertainty_units`, `data_status`, `provenance_notes`.
