"""Lightweight pulse-resolution calibration diagnostic for RRAM CNN updates."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.training.rram_updater import RRAMWeightUpdater


def _tensor_stats(values: torch.Tensor) -> dict[str, float]:
    """Compute min, mean, median, p95, and max for a 1D non-empty float tensor."""
    flat = values.detach().float().ravel().cpu()
    if flat.numel() == 0:
        return {"min": 0.0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "min": float(flat.min().item()),
        "mean": float(flat.mean().item()),
        "median": float(flat.median().item()),
        "p95": float(torch.quantile(flat, 0.95).item()),
        "max": float(flat.max().item()),
    }


def run_pulse_resolution_diagnostic(
    model: nn.Module,
    updater: RRAMWeightUpdater,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
) -> dict[str, Any]:
    """Run a single forward/backward/pulse-step audit without modifying baseline code.

    Reports desired weight updates, continuous pulse demand, realized quantized pulses,
    updated synapse fraction, conductance utilization, and effective weight error.
    """
    was_training = model.training
    model.train()
    try:
        if updater.has_active_nonidealities:
            updater.prepare_forward_weights(apply_read_noise=True)

        updater.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()

        named = dict(model.named_parameters())
        avg_dg_p = updater.conductance_model.config.dynamic_range / float(
            updater.conductance_model.config.num_potentiation_pulses
        )
        avg_dg_d = updater.conductance_model.config.dynamic_range / float(
            updater.conductance_model.config.num_depression_pulses
        )
        avg_dg = 0.5 * (avg_dg_p + avg_dg_d)

        desired_dw_chunks: list[torch.Tensor] = []
        n_cont_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for name in updater.mapped_param_names:
                param = named[name]
                if param.grad is None:
                    continue
                dw = -updater.config.learning_rate * param.grad
                dg_branch = 0.5 * updater.mapper.config.gamma * torch.abs(dw)
                n_cont = dg_branch / avg_dg
                desired_dw_chunks.append(torch.abs(dw).detach().ravel())
                n_cont_chunks.append(n_cont.detach().ravel())

        all_dw = torch.cat(desired_dw_chunks) if desired_dw_chunks else torch.zeros(1)
        all_n_cont = torch.cat(n_cont_chunks) if n_cont_chunks else torch.zeros(1)

        step_diag = updater.step()
        nonid_diag = updater.collect_nonideality_diagnostics()

        all_g = torch.cat(
            [v.detach().float().ravel() for v in (*updater.g_pos.values(), *updater.g_neg.values())]
        )
        g_min = updater.conductance_model.config.g_min
        g_max = updater.conductance_model.config.g_max
        span = g_max - g_min

        # Check effective reconstructed weight error against ideal desired step
        with torch.no_grad():
            w_eff_all = torch.cat(
                [
                    named[name].data.detach().float().ravel()
                    for name in updater.mapped_param_names
                ]
            )
            w_ideal_all = torch.cat(
                [
                    updater.mapper.conductance_to_weight(
                        updater.g_pos[name],
                        updater.g_neg[name],
                        apply_kernel_quantization=False,
                    ).detach().float().ravel()
                    for name in updater.mapped_param_names
                ]
            )
            recon_diff = torch.abs(w_eff_all - w_ideal_all)

        return {
            "loss": float(loss.item()),
            "pulse_quantization": updater.config.pulse_quantization,
            "learning_rate": updater.config.learning_rate,
            "w_max": updater.mapper.config.w_max,
            "desired_abs_dw_distribution": _tensor_stats(all_dw),
            "continuous_pulse_demand": {
                **_tensor_stats(all_n_cont),
                "fraction_ge_0_5": float((all_n_cont >= 0.5).float().mean().item()),
                "fraction_ge_1_0": float((all_n_cont >= 1.0).float().mean().item()),
            },
            "stochastic_or_quantized_pulse_activity": {
                "mean_pulses_applied": step_diag.mean_pulses_applied,
                "fraction_synapses_updated": step_diag.nonzero_pulse_fraction,
                "mean_abs_actual_dw": step_diag.mean_abs_actual_dw,
            },
            "conductance_bounds": {
                "configured_g_min_uS": g_min,
                "configured_g_max_uS": g_max,
                "observed_min_uS": float(all_g.min().item()),
                "observed_max_uS": float(all_g.max().item()),
                "dynamic_range_utilization": float(
                    (all_g.max().item() - all_g.min().item()) / max(1e-12, span)
                ),
            },
            "effective_weight_reconstruction_error": {
                "rmse_vs_continuous_storage": float(torch.sqrt(torch.mean(recon_diff ** 2)).item()),
                "max_abs_vs_continuous_storage": float(recon_diff.max().item()),
                "quantization_rmse_uS": nonid_diag.get("quantization_rmse_uS", 0.0),
                "kernel_quantization_rmse": nonid_diag.get("kernel_quantization_rmse", 0.0),
            },
        }
    finally:
        model.train(was_training)
