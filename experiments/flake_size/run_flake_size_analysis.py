"""Comparative MoS2 flake-size analysis runner (Module 8).

Reads ``data/device_characteristics/flake_size_comparison.csv`` and verifies
that the existing 0.48 um Fig. 4e dataset remains intact, then generates
statistical summaries, plots, and machine-readable tables under
``results/plots/flake_size/``, ``results/tables/flake_size/``, and
``experiments/flake_size/runs/latest/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.device import (
    DEFAULT_FIG4E_CSV,
    DEFAULT_FLAKE_COMPARISON_CSV,
    analyze_flake_size_dataset,
    load_experimental_csv,
    load_flake_comparison_csv,
)
from src.utils import PROJECT_ROOT


def _save_figure(fig: Figure, output_path: Path, dpi: int = 150) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return output_path


def _plot_switching_voltages(summary: dict[str, Any], output_path: Path) -> Path:
    """Plot V_set / |V_reset| means, +-1 std, 95% mean CI, and CV% across flake sizes."""
    sizes = summary["flake_sizes_um"]
    keys = [f"{s:.2f}" for s in sizes]
    pf = summary["per_flake"]

    vset_means = [pf[k]["v_set"]["mean"] for k in keys]
    vset_stds = [pf[k]["v_set"]["std"] for k in keys]
    vset_ci_hw = [
        0.5 * (pf[k]["v_set"]["mean_ci_95_high"] - pf[k]["v_set"]["mean_ci_95_low"])
        for k in keys
    ]
    vset_cvs = [pf[k]["v_set"]["cv_percent"] for k in keys]

    vrst_abs_means = [abs(pf[k]["v_reset"]["mean"]) for k in keys]
    vrst_stds = [pf[k]["v_reset"]["std"] for k in keys]
    vrst_ci_hw = [
        0.5 * (pf[k]["v_reset"]["mean_ci_95_high"] - pf[k]["v_reset"]["mean_ci_95_low"])
        for k in keys
    ]
    vrst_cvs = [pf[k]["v_reset"]["cv_percent"] for k in keys]

    fig = Figure(figsize=(9.5, 4.2))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.errorbar(
        sizes,
        vset_means,
        yerr=vset_stds,
        fmt="o-",
        capsize=4,
        color="#d62728",
        alpha=0.5,
        label="V_set mean ± 1σ",
    )
    ax1.errorbar(
        sizes,
        vset_means,
        yerr=vset_ci_hw,
        fmt="o",
        capsize=3,
        color="#7f0000",
        label="V_set 95% mean CI",
    )
    ax1.errorbar(
        sizes,
        vrst_abs_means,
        yerr=vrst_stds,
        fmt="s-",
        capsize=4,
        color="#1f77b4",
        alpha=0.5,
        label="|V_reset| mean ± 1σ",
    )
    ax1.errorbar(
        sizes,
        vrst_abs_means,
        yerr=vrst_ci_hw,
        fmt="s",
        capsize=3,
        color="#08306b",
        label="|V_reset| 95% mean CI",
    )
    ax1.set_xticks(sizes)
    ax1.set_xlabel("MoS2 Flake Size (µm)")
    ax1.set_ylabel("Switching Voltage Magnitude (V)")
    ax1.set_title("Switching Voltages (SI Fig. S12, N=50/batch)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    x = list(range(len(sizes)))
    width = 0.34
    ax2.bar([i - width / 2 for i in x], vset_cvs, width=width, color="#d62728", label="V_set CV (%)")
    ax2.bar([i + width / 2 for i in x], vrst_cvs, width=width, color="#1f77b4", label="|V_reset| CV (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s:.2f} µm" for s in sizes])
    ax2.set_ylabel("Coefficient of Variation (σ / |μ|, %)")
    ax2.set_title("Switching-Voltage Variability (CV%)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return _save_figure(fig, output_path)


def _plot_hrs_lrs_separation(summary: dict[str, Any], output_path: Path) -> Path:
    """Plot SI Fig. S24 visual-estimate LRS/HRS currents and on/off ratio at 0.6 V."""
    sizes = summary["flake_sizes_um"]
    keys = [f"{s:.2f}" for s in sizes]
    pf = summary["per_flake"]

    lrs_ua = [pf[k]["hrs_lrs_at_0_6V"]["lrs_current_uA"] for k in keys]
    hrs_ua = [pf[k]["hrs_lrs_at_0_6V"]["hrs_current_uA"] for k in keys]
    ratios = [pf[k]["hrs_lrs_at_0_6V"]["on_off_ratio"] for k in keys]

    fig = Figure(figsize=(9.5, 4.2))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(sizes, lrs_ua, "o-", color="#d62728", label="LRS Set Current @ 0.6 V (µA)")
    ax1.set_xlabel("MoS2 Flake Size (µm)")
    ax1.set_ylabel("LRS Current (µA)", color="#d62728")
    ax1.set_xticks(sizes)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax1b = ax1.twinx()
    ax1b.plot(sizes, hrs_ua, "s--", color="#1f77b4", label="HRS Reset Current @ 0.6 V (µA)")
    ax1b.set_ylabel("HRS Current (µA)", color="#1f77b4")
    ax1.set_title("Visual Estimates from SI Fig. S24\n(Raw Data & N Unavailable)")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.bar([f"{s:.2f} µm" for s in sizes], ratios, color="#2ca02c", width=0.5)
    for i, val in enumerate(ratios):
        ax2.text(i, val + 1.0, f"{val:.1f}x", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Derived LRS / HRS Ratio")
    ax2.set_title("Implied Memory Window Ratio\n(Derived from Fig. S24 Visual Estimates)")
    ax2.set_ylim(0, max(ratios) * 1.18)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _save_figure(fig, output_path)


def run_flake_size_analysis(
    comparison_csv: Path | str = DEFAULT_FLAKE_COMPARISON_CSV,
    fig4e_csv: Path | str = DEFAULT_FIG4E_CSV,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Execute the full comparative flake-size analysis and save plots/tables."""
    records = load_flake_comparison_csv(comparison_csv)
    fig4e_dataset = load_experimental_csv(fig4e_csv)

    summary = analyze_flake_size_dataset(records)
    summary["fig4e_0_48um_intact"] = {
        "num_records": len(fig4e_dataset.records),
        "potentiation_points": len(fig4e_dataset.filter("potentiation", flake_size_um=0.48)),
        "depression_points": len(fig4e_dataset.filter("depression", flake_size_um=0.48)),
        "source_csv": str(fig4e_csv),
    }

    base_out = Path(output_root) if output_root is not None else PROJECT_ROOT
    plots_dir = base_out / "results" / "plots" / "flake_size"
    tables_dir = base_out / "results" / "tables" / "flake_size"
    run_dir = base_out / "experiments" / "flake_size" / "runs" / "latest"

    tables_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_json = tables_dir / "flake_size_analysis_summary.json"
    with open(summary_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    run_json = run_dir / "analysis_report.json"
    with open(run_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    metrics_csv = tables_dir / "flake_size_metrics.csv"
    with open(metrics_csv, "w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "flake_size_um",
            "suspension_id",
            "film_thickness_nm",
            "v_set_mean_V",
            "v_set_std_V",
            "v_set_cv_pct",
            "v_set_ci95_low_V",
            "v_set_ci95_high_V",
            "v_reset_mean_V",
            "v_reset_std_V",
            "v_reset_cv_pct",
            "v_reset_ci95_low_V",
            "v_reset_ci95_high_V",
            "lrs_est_uA_at_0_6V",
            "hrs_est_uA_at_0_6V",
            "est_on_off_ratio",
            "pd_curve_available",
            "cnn_reported_accuracy_pct",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for size in summary["flake_sizes_um"]:
            item = summary["per_flake"][f"{size:.2f}"]
            writer.writerow(
                {
                    "flake_size_um": item["flake_size_um"],
                    "suspension_id": item["suspension_id"],
                    "film_thickness_nm": item["film_thickness_nm"],
                    "v_set_mean_V": item["v_set"]["mean"],
                    "v_set_std_V": item["v_set"]["std"],
                    "v_set_cv_pct": round(item["v_set"]["cv_percent"], 4),
                    "v_set_ci95_low_V": round(item["v_set"]["mean_ci_95_low"], 4),
                    "v_set_ci95_high_V": round(item["v_set"]["mean_ci_95_high"], 4),
                    "v_reset_mean_V": item["v_reset"]["mean"],
                    "v_reset_std_V": item["v_reset"]["std"],
                    "v_reset_cv_pct": round(item["v_reset"]["cv_percent"], 4),
                    "v_reset_ci95_low_V": round(item["v_reset"]["mean_ci_95_low"], 4),
                    "v_reset_ci95_high_V": round(item["v_reset"]["mean_ci_95_high"], 4),
                    "lrs_est_uA_at_0_6V": item["hrs_lrs_at_0_6V"]["lrs_current_uA"],
                    "hrs_est_uA_at_0_6V": item["hrs_lrs_at_0_6V"]["hrs_current_uA"],
                    "est_on_off_ratio": round(item["hrs_lrs_at_0_6V"]["on_off_ratio"], 4),
                    "pd_curve_available": item["pd_curve_available"],
                    "cnn_reported_accuracy_pct": item["cnn_reported_accuracy_pct"],
                }
            )

    sw_plot = _plot_switching_voltages(
        summary, plots_dir / "switching_voltages_vs_flake_size.png"
    )
    sep_plot = _plot_hrs_lrs_separation(
        summary, plots_dir / "hrs_lrs_separation_vs_flake_size.png"
    )

    return {
        "summary": summary,
        "summary_json": summary_json,
        "metrics_csv": metrics_csv,
        "run_report_json": run_json,
        "plots": {
            "switching_voltages": sw_plot,
            "hrs_lrs_separation": sep_plot,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run comparative MoS2 flake-size analysis across 0.48, 1.20, and 2.40 um."
    )
    parser.add_argument("--comparison-csv", type=Path, default=DEFAULT_FLAKE_COMPARISON_CSV)
    parser.add_argument("--fig4e-csv", type=Path, default=DEFAULT_FIG4E_CSV)
    args = parser.parse_args(argv)

    out = run_flake_size_analysis(
        comparison_csv=args.comparison_csv,
        fig4e_csv=args.fig4e_csv,
    )
    print(f"Saved summary JSON -> {out['summary_json']}")
    print(f"Saved metrics CSV  -> {out['metrics_csv']}")
    print(f"Saved plots        -> {out['plots']['switching_voltages']}, {out['plots']['hrs_lrs_separation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
