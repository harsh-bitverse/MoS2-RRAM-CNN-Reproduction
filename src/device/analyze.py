"""CLI analysis runner for fitting RRAM models to digitised experimental curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.device.experimental_data import (
    DEFAULT_FIG4E_CSV,
    PROJECT_ROOT,
    load_experimental_csv,
)
from src.device.fitting import analyze_experimental_dataset


def main(argv: list[str] | None = None) -> int:
    """Fit linear and nonlinear models to an experimental P/D CSV and plot results."""
    parser = argparse.ArgumentParser(
        description="Fit RRAM conductance models to experimental P/D data."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_FIG4E_CSV,
        help=f"Input experimental CSV (default: {DEFAULT_FIG4E_CSV})",
    )
    parser.add_argument(
        "--flake-size",
        type=float,
        default=0.48,
        help="Flake size in micrometers to analyze (default: 0.48).",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "plots"
        / "device"
        / "fig4e_experimental_vs_fitted.png",
        help="Output path for experimental vs fitted comparison plot.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "tables"
        / "device"
        / "fig4e_fit_summary.json",
        help="Output path for JSON fit summary.",
    )
    args = parser.parse_args(argv)

    dataset = load_experimental_csv(args.csv)
    summary = analyze_experimental_dataset(
        dataset,
        flake_size_um=args.flake_size,
        plot_path=args.plot_path,
        summary_json_path=args.summary_json,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
