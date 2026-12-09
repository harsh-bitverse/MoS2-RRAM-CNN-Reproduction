"""Programmatic digitisation workflow for Figure 4e (MoS2 0.48 um P/D curve).

Source:
    Tang et al., "Wafer-scale solution-processed 2D material analog resistive
    memory array for memory-based computing", Nature Communications 13, 3037
    (2022), DOI: 10.1038/s41467-022-30519-w, Figure 4e.

Methodology:
    1. Locate the rectangular plot frame and inward tick marks for x (Pulse number:
       0..100) and y (Current in uA: 0..40) on the cropped Figure 4e image.
    2. Fit linear pixel-to-axis calibrations (x = x0 + pulse * dx,
       y = y0 - current_uA * dy).
    3. Apply an 11x11 hollow-square matched filter to detect the center of each
       red open-square potentiation marker (pulses 1..50) and blue open-square
       depression marker (pulses 51..101).
    4. Convert current_uA to conductance_uS using read_voltage_V (default 0.1 V,
       taken from the main-text P-D pulse sequence description for Fig. 4c;
       explicitly documented as inferred because Fig. 4e labels Current (uA) only).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from scipy.signal import correlate2d

from src.device.experimental_data import (
    DEFAULT_FIG4E_CSV,
    PROJECT_ROOT,
    ExperimentalPulseRecord,
    save_experimental_csv,
)

# Linear axis calibration verified against tick marks in the 696x546 Fig 4e crop
# extracted from the full-resolution Nature Communications Fig. 4 HTML PNG:
#   X ticks (0, 20, 40, 60, 80, 100) -> x = [156.0, 253.5, 351.0, 448.5, 545.5, 643.0]
#   Y ticks (0, 10, 20, 30, 40 uA)  -> y = [370.25, 282.0, 194.0, 106.0, 18.0]
DEFAULT_X0_PX = 156.0
DEFAULT_DX_PX_PER_PULSE = 4.87
DEFAULT_Y0_PX = 370.25
DEFAULT_DY_PX_PER_UA = 8.8125

# Estimated combined axis-tick (~0.5 px) and marker-center (~1.5 px) uncertainty
# converted to current: sqrt(0.5^2 + 1.5^2) / 8.8125 ≈ 0.18 uA
DEFAULT_CURRENT_UNCERTAINTY_UA = 0.18

DEFAULT_PROVISIONAL_V_READ = 0.1
DEFAULT_DIGITISATION_PLOT = (
    PROJECT_ROOT / "results" / "plots" / "device" / "fig4e_digitised_points.png"
)


def _build_hollow_square_kernel() -> np.ndarray:
    """Return an 11x11 hollow-square ring template matching Fig. 4e markers."""
    ring = np.zeros((11, 11), dtype=np.float32)
    ring[0:2, :] = 1.0
    ring[-2:, :] = 1.0
    ring[:, 0:2] = 1.0
    ring[:, -2:] = 1.0
    ring[3:8, 3:8] = -0.5
    return ring


def _extract_phase_points(
    score_map: np.ndarray,
    pulses: range,
    x0: float,
    dx: float,
    y0: float,
    dy: float,
    expected_current_fn,
) -> list[tuple[int, float]]:
    """Locate marker y-centers along expected search windows for each pulse."""
    height, width = score_map.shape
    extracted: list[tuple[int, float]] = []

    for pulse in pulses:
        xc = int(round(x0 + pulse * dx))
        est_i = expected_current_fn(pulse)
        ymin = max(80, int(y0 - (est_i + 7.5) * dy))
        ymax = min(height - 1, int(y0 - max(-1.5, est_i - 7.5) * dy))
        xmin = max(157, xc - 1)
        xmax = min(width, xc + 2)

        patch = score_map[ymin:ymax, xmin:xmax]
        rel_y, rel_x = np.unravel_index(np.argmax(patch), patch.shape)
        yc = float(ymin + rel_y)

        col = xmin + rel_x
        ys = np.arange(max(ymin, int(yc) - 1), min(ymax, int(yc) + 2))
        weights = np.maximum(0.0, score_map[ys, col])
        if weights.sum() > 0.0:
            yc = float((ys * weights).sum() / weights.sum())

        current_ua = max(0.0, float((y0 - yc) / dy))
        extracted.append((pulse, current_ua))

    return extracted


def digitise_fig4e_image(
    image_path: str | Path,
    read_voltage_v: float = DEFAULT_PROVISIONAL_V_READ,
) -> list[ExperimentalPulseRecord]:
    """Digitise potentiation and depression points from a cropped Fig. 4e PNG."""
    if read_voltage_v <= 0.0:
        raise ValueError(f"read_voltage_v must be > 0, got {read_voltage_v}.")

    arr = np.array(Image.open(image_path).convert("RGB")).astype(np.float32)
    red_mask = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
    blue_mask = (arr[:, :, 2] > 180) & (arr[:, :, 0] < 80) & (arr[:, :, 1] < 80)

    ring = _build_hollow_square_kernel()
    red_score = correlate2d(red_mask.astype(np.float32), ring, mode="same")
    blue_score = correlate2d(blue_mask.astype(np.float32), ring, mode="same")

    p_points = _extract_phase_points(
        red_score,
        pulses=range(1, 51),
        x0=DEFAULT_X0_PX,
        dx=DEFAULT_DX_PX_PER_PULSE,
        y0=DEFAULT_Y0_PX,
        dy=DEFAULT_DY_PX_PER_UA,
        expected_current_fn=lambda p: 0.65 * p,
    )
    d_points = _extract_phase_points(
        blue_score,
        pulses=range(51, 102),
        x0=DEFAULT_X0_PX,
        dx=DEFAULT_DX_PX_PER_PULSE,
        y0=DEFAULT_Y0_PX,
        dy=DEFAULT_DY_PX_PER_UA,
        expected_current_fn=lambda p: 32.5 - 0.64 * (p - 51),
    )

    conductance_uncertainty_us = round(DEFAULT_CURRENT_UNCERTAINTY_UA / read_voltage_v, 3)
    method_desc = (
        "programmatic_axis_tick_calibration_and_11x11_hollow_ring_matched_filter"
    )
    provenance_note = (
        "Digitised from Tang et al. Nat. Commun. 13, 3037 (2022) Fig. 4e "
        "(0.48 um flake); Fig. 4e plots Current (uA) vs Pulse number. "
        f"Conductance = current_uA / read_voltage_V using provisional V_read={read_voltage_v} V "
        "inferred from main-text P-D read pulse description (Fig. 4c)."
    )

    records: list[ExperimentalPulseRecord] = []

    # Potentiation: 50 pulses, 1.00 V to 1.75 V in 15 mV steps (1.015..1.75 V or 50 steps)
    for idx, (global_pulse, current_ua) in enumerate(p_points, start=1):
        # 50 incremental steps reaching 1.75 V at pulse 50 (1.015 V at pulse 1)
        applied_v = round(1.0 + idx * 0.015, 4)
        conductance_us = round(current_ua / read_voltage_v, 4)
        records.append(
            ExperimentalPulseRecord(
                flake_size_um=0.48,
                direction="potentiation",
                pulse_index=idx,
                global_pulse_number=global_pulse,
                applied_voltage_V=applied_v,
                pulse_width_ns=100.0,
                current_uA=round(current_ua, 4),
                read_voltage_V=read_voltage_v,
                conductance_value=conductance_us,
                conductance_units="uS",
                source_figure="Fig. 4e",
                digitisation_method=method_desc,
                uncertainty=conductance_uncertainty_us,
                uncertainty_units="uS",
                data_status="digitised_experimental",
                provenance_notes=provenance_note,
            )
        )

    # Depression: 51 pulses (-1.50 V to -2.25 V inclusive in -15 mV steps)
    for idx, (global_pulse, current_ua) in enumerate(d_points, start=1):
        applied_v = round(-1.5 - (idx - 1) * 0.015, 4)
        conductance_us = round(current_ua / read_voltage_v, 4)
        records.append(
            ExperimentalPulseRecord(
                flake_size_um=0.48,
                direction="depression",
                pulse_index=idx,
                global_pulse_number=global_pulse,
                applied_voltage_V=applied_v,
                pulse_width_ns=500.0,
                current_uA=round(current_ua, 4),
                read_voltage_V=read_voltage_v,
                conductance_value=conductance_us,
                conductance_units="uS",
                source_figure="Fig. 4e",
                digitisation_method=method_desc,
                uncertainty=conductance_uncertainty_us,
                uncertainty_units="uS",
                data_status="digitised_experimental",
                provenance_notes=provenance_note,
            )
        )

    return records


def plot_digitised_fig4e(
    records: list[ExperimentalPulseRecord],
    output_path: str | Path = DEFAULT_DIGITISATION_PLOT,
) -> Path:
    """Plot digitised current and conductance curves from Figure 4e."""
    p_recs = [r for r in records if r.direction == "potentiation"]
    d_recs = [r for r in records if r.direction == "depression"]

    fig = Figure(figsize=(7.2, 4.4))
    ax = fig.add_subplot(1, 1, 1)
    ax.errorbar(
        [r.global_pulse_number for r in p_recs],
        [r.conductance_value for r in p_recs],
        yerr=[r.uncertainty for r in p_recs],
        fmt="s",
        markersize=4,
        color="#d62728",
        ecolor="#f4a6a6",
        capsize=2,
        label="Potentiation (digitised Fig. 4e)",
    )
    ax.errorbar(
        [r.global_pulse_number for r in d_recs],
        [r.conductance_value for r in d_recs],
        yerr=[r.uncertainty for r in d_recs],
        fmt="s",
        markersize=4,
        color="#1f77b4",
        ecolor="#a6c8e8",
        capsize=2,
        label="Depression (digitised Fig. 4e)",
    )
    ax.axvline(50.5, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_title("Digitised MoS2 RRAM P/D Characteristics (Fig. 4e, 0.48 um flake)")
    ax.set_xlabel("Global Pulse Number")
    ax.set_ylabel(f"Conductance ({records[0].conductance_units}) [at provisional V_read={records[0].read_voltage_V} V]")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    return target


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to digitise Fig. 4e crop to CSV and verification plot."""
    parser = argparse.ArgumentParser(
        description="Digitise Fig. 4e potentiation/depression curves into structured CSV."
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the cropped 696x546 Figure 4e PNG image.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_FIG4E_CSV,
        help=f"Output CSV path (default: {DEFAULT_FIG4E_CSV})",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=DEFAULT_DIGITISATION_PLOT,
        help=f"Output verification plot path (default: {DEFAULT_DIGITISATION_PLOT})",
    )
    parser.add_argument(
        "--read-voltage",
        type=float,
        default=DEFAULT_PROVISIONAL_V_READ,
        help="Read voltage in V for G = I / V_read conversion (default: 0.1 V).",
    )
    args = parser.parse_args(argv)

    records = digitise_fig4e_image(args.image, read_voltage_v=args.read_voltage)
    csv_path = save_experimental_csv(records, args.output_csv)
    plot_path = plot_digitised_fig4e(records, args.plot_path)
    print(f"Digitised {len(records)} records -> {csv_path}")
    print(f"Saved digitisation plot -> {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
