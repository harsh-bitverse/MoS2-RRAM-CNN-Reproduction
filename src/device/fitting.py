"""Curve fitting, goodness-of-fit metrics, asymmetry analysis, and comparison plots."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.optimize import curve_fit

from src.device.conductance_model import (
    RRAMConductanceConfig,
    RRAMConductanceModel,
    _forward_nonlinear_norm,
)
from src.device.experimental_data import ExperimentalCurveDataset


@dataclass(frozen=True)
class LinearBranchFit:
    """Linear least-squares fit ``G(pulse) = intercept + slope * pulse``."""

    slope: float
    intercept: float
    rmse: float
    r2: float
    mean_step_abs: float
    parameter_origin: str = "fitted"


@dataclass(frozen=True)
class NonlinearDeviceFit:
    """Fitted nonlinear RRAM conductance model and diagnostics."""

    g_min: float
    g_max: float
    alpha_p: float
    alpha_d: float
    num_potentiation_pulses: int
    num_depression_pulses: int
    rmse_potentiation: float
    r2_potentiation: float
    rmse_depression: float
    r2_depression: float
    rmse_overall: float
    r2_overall: float
    mean_asymmetry_gap: float
    max_asymmetry_gap: float
    alpha_difference: float
    dynamic_range: float
    on_off_ratio: float
    parameter_origin: str = "fitted"

    def to_model(self, flake_size_um: float | None = None, units: str = "uS") -> RRAMConductanceModel:
        """Construct an :class:`RRAMConductanceModel` from the fitted parameters."""
        return RRAMConductanceModel(
            RRAMConductanceConfig(
                g_min=self.g_min,
                g_max=self.g_max,
                num_potentiation_pulses=self.num_potentiation_pulses,
                num_depression_pulses=self.num_depression_pulses,
                alpha_p=self.alpha_p,
                alpha_d=self.alpha_d,
                conductance_units=units,
                flake_size_um=flake_size_um,
                parameter_origin=self.parameter_origin,
            )
        )


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error between ``y_true`` and ``y_pred``."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Invalid shapes for RMSE: {yt.shape} vs {yp.shape}.")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Invalid shapes for R^2: {yt.shape} vs {yp.shape}.")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def compute_asymmetry(
    g_potentiation: np.ndarray,
    g_depression: np.ndarray,
    g_min: float,
    g_max: float,
    alpha_p: float = 0.0,
    alpha_d: float = 0.0,
) -> dict[str, float]:
    """Compute model-free curve asymmetry and parameter-based asymmetry.

    For ideal symmetric curves interpolated onto a common normalized pulse grid
    ``t in [0, 1]``, ``g_p_norm(t) + g_d_norm(t) == 1.0``, so any non-zero
    ``|g_p_norm(t) + g_d_norm(t) - 1|`` measures potentiation/depression
    asymmetry.
    """
    span = g_max - g_min
    if span <= 0.0:
        raise ValueError("g_max must be strictly greater than g_min.")

    gp_norm = np.clip((np.asarray(g_potentiation, dtype=np.float64) - g_min) / span, 0.0, 1.0)
    gd_norm = np.clip((np.asarray(g_depression, dtype=np.float64) - g_min) / span, 0.0, 1.0)

    grid = np.linspace(0.0, 1.0, max(len(gp_norm), len(gd_norm)))
    gp_interp = np.interp(grid, np.linspace(0.0, 1.0, len(gp_norm)), gp_norm)
    gd_interp = np.interp(grid, np.linspace(0.0, 1.0, len(gd_norm)), gd_norm)
    gap = np.abs(gp_interp + gd_interp - 1.0)

    return {
        "mean_asymmetry_gap": float(np.mean(gap)),
        "max_asymmetry_gap": float(np.max(gap)),
        "alpha_difference": float(alpha_p - alpha_d),
    }


def fit_linear_branch(pulses: np.ndarray, conductances: np.ndarray) -> LinearBranchFit:
    """Fit an ordinary least-squares linear conductance trend ``a + b * pulse``."""
    p = np.asarray(pulses, dtype=np.float64)
    g = np.asarray(conductances, dtype=np.float64)
    if p.size < 2:
        raise ValueError("At least 2 points are required for linear fitting.")

    slope, intercept = np.polyfit(p, g, 1)
    pred = slope * p + intercept
    diffs = np.abs(np.diff(g))
    return LinearBranchFit(
        slope=float(slope),
        intercept=float(intercept),
        rmse=compute_rmse(g, pred),
        r2=compute_r2(g, pred),
        mean_step_abs=float(np.mean(diffs)) if diffs.size > 0 else 0.0,
    )


def fit_nonlinear_pd(
    pulses_p: np.ndarray,
    g_p: np.ndarray,
    pulses_d: np.ndarray,
    g_d: np.ndarray,
    fix_bounds: bool = False,
) -> NonlinearDeviceFit:
    """Fit the joint nonlinear potentiation/depression conductance model.

    Jointly fits shared ``(G_min, G_max)`` and separate ``(alpha_p, alpha_d)``
    unless ``fix_bounds=True`` (which anchors ``G_min, G_max`` to observed min/max
    and fits only ``alpha_p, alpha_d``).
    """
    pp = np.asarray(pulses_p, dtype=np.float64)
    gp = np.asarray(g_p, dtype=np.float64)
    pd = np.asarray(pulses_d, dtype=np.float64)
    gd = np.asarray(g_d, dtype=np.float64)

    n_p = int(round(float(pp.max())))
    n_d = int(round(float(pd.max())))
    s_p = np.clip(pp / float(n_p), 0.0, 1.0)
    q_d = np.clip(pd / float(n_d), 0.0, 1.0)

    g_obs_all = np.concatenate([gp, gd])
    g_min_obs = float(np.min(g_obs_all))
    g_max_obs = float(np.max(g_obs_all))

    if fix_bounds:
        def _branch_p(s: np.ndarray, alpha_p: float) -> np.ndarray:
            return g_min_obs + (g_max_obs - g_min_obs) * _forward_nonlinear_norm(s, alpha_p)

        def _branch_d(q: np.ndarray, alpha_d: float) -> np.ndarray:
            return g_max_obs - (g_max_obs - g_min_obs) * _forward_nonlinear_norm(q, alpha_d)

        popt_p, _ = curve_fit(_branch_p, s_p, gp, p0=[0.0], bounds=(-20.0, 20.0), maxfev=5000)
        popt_d, _ = curve_fit(_branch_d, q_d, gd, p0=[0.0], bounds=(-20.0, 20.0), maxfev=5000)
        g_min_fit, g_max_fit = g_min_obs, g_max_obs
        alpha_p_fit, alpha_d_fit = float(popt_p[0]), float(popt_d[0])
    else:
        n_split = len(s_p)
        x_joint = np.concatenate([s_p, q_d])

        def _joint_model(x: np.ndarray, g_min: float, g_max: float, alpha_p: float, alpha_d: float) -> np.ndarray:
            s = x[:n_split]
            q = x[n_split:]
            span = g_max - g_min
            pred_p = g_min + span * _forward_nonlinear_norm(s, alpha_p)
            pred_d = g_max - span * _forward_nonlinear_norm(q, alpha_d)
            return np.concatenate([pred_p, pred_d])

        p0 = [g_min_obs, g_max_obs, 0.1, 0.1]
        lower = [0.0, g_min_obs + 1e-6, -20.0, -20.0]
        upper = [max(g_min_obs * 2.0, g_max_obs * 0.5), g_max_obs * 2.0 + 1.0, 20.0, 20.0]
        popt, _ = curve_fit(
            _joint_model,
            x_joint,
            g_obs_all,
            p0=p0,
            bounds=(lower, upper),
            maxfev=10000,
        )
        g_min_fit, g_max_fit, alpha_p_fit, alpha_d_fit = (float(v) for v in popt)

    model = RRAMConductanceModel(
        RRAMConductanceConfig(
            g_min=g_min_fit,
            g_max=g_max_fit,
            num_potentiation_pulses=n_p,
            num_depression_pulses=n_d,
            alpha_p=alpha_p_fit,
            alpha_d=alpha_d_fit,
            parameter_origin="fitted",
        )
    )
    pred_p = model.predict_potentiation_curve(pp)
    pred_d = model.predict_depression_curve(pd)
    pred_all = np.concatenate([pred_p, pred_d])

    asym = compute_asymmetry(
        gp,
        gd,
        g_min=g_min_fit,
        g_max=g_max_fit,
        alpha_p=alpha_p_fit,
        alpha_d=alpha_d_fit,
    )

    return NonlinearDeviceFit(
        g_min=g_min_fit,
        g_max=g_max_fit,
        alpha_p=alpha_p_fit,
        alpha_d=alpha_d_fit,
        num_potentiation_pulses=n_p,
        num_depression_pulses=n_d,
        rmse_potentiation=compute_rmse(gp, pred_p),
        r2_potentiation=compute_r2(gp, pred_p),
        rmse_depression=compute_rmse(gd, pred_d),
        r2_depression=compute_r2(gd, pred_d),
        rmse_overall=compute_rmse(g_obs_all, pred_all),
        r2_overall=compute_r2(g_obs_all, pred_all),
        mean_asymmetry_gap=asym["mean_asymmetry_gap"],
        max_asymmetry_gap=asym["max_asymmetry_gap"],
        alpha_difference=asym["alpha_difference"],
        dynamic_range=model.config.dynamic_range,
        on_off_ratio=model.config.on_off_ratio,
    )


def plot_experimental_vs_fitted(
    dataset: ExperimentalCurveDataset,
    linear_p: LinearBranchFit,
    linear_d: LinearBranchFit,
    nonlinear_fit: NonlinearDeviceFit,
    output_path: str | Path,
    flake_size_um: float | None = None,
) -> Path:
    """Generate a comparison plot of digitised experimental points vs linear/nonlinear fits."""
    target_flake = flake_size_um if flake_size_um is not None else dataset.flake_sizes_um[0]
    pp, gp = dataset.arrays("potentiation", flake_size_um=target_flake)
    pd, gd = dataset.arrays("depression", flake_size_um=target_flake)

    p_recs = dataset.filter("potentiation", flake_size_um=target_flake)
    d_recs = dataset.filter("depression", flake_size_um=target_flake)
    gx_p = np.array([r.global_pulse_number for r in p_recs], dtype=np.float64)
    gx_d = np.array([r.global_pulse_number for r in d_recs], dtype=np.float64)

    nl_model = nonlinear_fit.to_model(flake_size_um=target_flake, units=dataset.conductance_units)
    nl_pred_p = nl_model.predict_potentiation_curve(pp)
    nl_pred_d = nl_model.predict_depression_curve(pd)

    lin_pred_p = linear_p.intercept + linear_p.slope * pp
    lin_pred_d = linear_d.intercept + linear_d.slope * pd

    fig = Figure(figsize=(7.8, 4.8))
    ax = fig.add_subplot(1, 1, 1)

    ax.scatter(gx_p, gp, s=20, color="#d62728", alpha=0.8, label="Experimental P (digitised)")
    ax.scatter(gx_d, gd, s=20, color="#1f77b4", alpha=0.8, label="Experimental D (digitised)")

    ax.plot(gx_p, lin_pred_p, "--", color="#7f0000", linewidth=1.6, label=f"Linear P (R²={linear_p.r2:.4f})")
    ax.plot(gx_d, lin_pred_d, "--", color="#08306b", linewidth=1.6, label=f"Linear D (R²={linear_d.r2:.4f})")

    ax.plot(
        gx_p,
        nl_pred_p,
        "-",
        color="#ff7f0e",
        linewidth=2.0,
        label=f"Nonlinear P (alpha={nonlinear_fit.alpha_p:.2f}, R²={nonlinear_fit.r2_potentiation:.4f})",
    )
    ax.plot(
        gx_d,
        nl_pred_d,
        "-",
        color="#2ca02c",
        linewidth=2.0,
        label=f"Nonlinear D (alpha={nonlinear_fit.alpha_d:.2f}, R²={nonlinear_fit.r2_depression:.4f})",
    )

    ax.axvline(float(gx_p.max()) + 0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_title(f"MoS2 RRAM Experimental (Fig. 4e, {target_flake:.2f} um) vs Fitted Models")
    ax.set_xlabel("Global Pulse Number")
    ax.set_ylabel(f"Conductance ({dataset.conductance_units})")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    return target


def analyze_experimental_dataset(
    dataset: ExperimentalCurveDataset,
    flake_size_um: float | None = None,
    plot_path: str | Path | None = None,
    summary_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run linear + nonlinear fitting and asymmetry analysis on an experimental dataset."""
    target_flake = flake_size_um if flake_size_um is not None else dataset.flake_sizes_um[0]
    pp, gp = dataset.arrays("potentiation", flake_size_um=target_flake)
    pd, gd = dataset.arrays("depression", flake_size_um=target_flake)

    lin_p = fit_linear_branch(pp, gp)
    lin_d = fit_linear_branch(pd, gd)
    nl_fit = fit_nonlinear_pd(pp, gp, pd, gd)

    saved_plot: Path | None = None
    if plot_path is not None:
        saved_plot = plot_experimental_vs_fitted(
            dataset=dataset,
            linear_p=lin_p,
            linear_d=lin_d,
            nonlinear_fit=nl_fit,
            output_path=plot_path,
            flake_size_um=target_flake,
        )

    summary: dict[str, Any] = {
        "flake_size_um": target_flake,
        "conductance_units": dataset.conductance_units,
        "measured_summary": {
            "parameter_origin": "digitised_experimental",
            "source_figure": dataset.records[0].source_figure,
            "num_potentiation_points": int(len(gp)),
            "num_depression_points": int(len(gd)),
            "observed_g_min": float(min(gp.min(), gd.min())),
            "observed_g_max": float(max(gp.max(), gd.max())),
            "observed_on_off_ratio": float(
                max(gp.max(), gd.max()) / max(1e-12, min(gp.min(), gd.min()))
            ),
            "read_voltage_V": float(dataset.records[0].read_voltage_V),
        },
        "linear_fit": {
            "potentiation": asdict(lin_p),
            "depression": asdict(lin_d),
        },
        "nonlinear_fit": asdict(nl_fit),
        "plot_path": str(saved_plot) if saved_plot is not None else None,
    }

    if summary_json_path is not None:
        out_json = Path(summary_json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    return summary
