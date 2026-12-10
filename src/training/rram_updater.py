"""Device-constrained pulse-based weight update mechanism for RRAM CNN training.

Distinguishes four quantities at every training step:
    1. Ideal gradient update:      -lr * grad(L, W_eff)
    2. Desired weight change:      dW_desired (clipped/scaled target step)
    3. Device conductance change:  pulse-based RRAMConductanceModel.step updates
                                   applied to differential (G^+, G^-) states
    4. Effective weight:           W_eff = (G^+ - G^-) / gamma reconstructed into
                                   model parameters for the next forward pass
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.device.conductance_model import RRAMConductanceModel
from src.device.nonidealities import NonidealitiesConfig, RRAMNonidealityEngine
from src.device.weight_mapping import DifferentialWeightMapper

SUPPORTED_PULSE_QUANTIZATIONS = (
    "stochastic",
    "round",
    "floor",
    "ceil",
    "continuous",
)


@dataclass(frozen=True)
class PulseUpdateConfig:
    """Configuration for converting desired weight changes to RRAM pulses."""

    learning_rate: float = 0.01
    pulse_quantization: str = "stochastic"
    max_pulses_per_step: int = 20
    quantize_conductance_states: bool = False
    map_biases: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        mode = self.pulse_quantization.strip().lower()
        if mode not in SUPPORTED_PULSE_QUANTIZATIONS:
            raise ValueError(
                f"Unsupported pulse_quantization={self.pulse_quantization!r}. "
                f"Supported: {SUPPORTED_PULSE_QUANTIZATIONS}."
            )
        object.__setattr__(self, "pulse_quantization", mode)
        if self.max_pulses_per_step <= 0:
            raise ValueError(
                f"max_pulses_per_step must be > 0, got {self.max_pulses_per_step}."
            )


@dataclass(frozen=True)
class UpdateStepDiagnostics:
    """Step-level diagnostics contrasting desired weight change vs physical update."""

    mean_abs_desired_dw: float
    mean_abs_actual_dw: float
    mean_pulses_applied: float
    nonzero_pulse_fraction: float
    min_conductance: float
    max_conductance: float


class RRAMWeightUpdater:
    """Maintains differential ``(G^+, G^-)`` device state and applies pulse updates."""

    def __init__(
        self,
        model: nn.Module,
        conductance_model: RRAMConductanceModel,
        weight_mapper: DifferentialWeightMapper,
        update_config: PulseUpdateConfig,
        nonidealities: NonidealitiesConfig | RRAMNonidealityEngine | None = None,
    ) -> None:
        self.model = model
        self.conductance_model = conductance_model
        self.mapper = weight_mapper
        self.config = update_config

        self._device = next(model.parameters()).device
        self._generator = torch.Generator(device=self._device.type)
        self._generator.manual_seed(update_config.seed)

        self.mapped_param_names: tuple[str, ...] = tuple(
            name
            for name, param in model.named_parameters()
            if param.requires_grad and (update_config.map_biases or not name.endswith(".bias"))
        )
        self.unmapped_params: list[nn.Parameter] = [
            param
            for name, param in model.named_parameters()
            if param.requires_grad and name not in self.mapped_param_names
        ]
        self.bias_optimizer = (
            torch.optim.SGD(self.unmapped_params, lr=update_config.learning_rate)
            if self.unmapped_params
            else None
        )

        if isinstance(nonidealities, RRAMNonidealityEngine):
            self.nonideality_engine: RRAMNonidealityEngine | None = nonidealities
        elif isinstance(nonidealities, NonidealitiesConfig) and nonidealities.any_enabled:
            param_shapes = {
                name: dict(model.named_parameters())[name].shape
                for name in self.mapped_param_names
            }
            self.nonideality_engine = RRAMNonidealityEngine(
                config=nonidealities,
                g_min=conductance_model.config.g_min,
                g_max=conductance_model.config.g_max,
                device=self._device,
                param_shapes=param_shapes,
            )
        else:
            self.nonideality_engine = None

        self.g_pos: dict[str, torch.Tensor] = {}
        self.g_neg: dict[str, torch.Tensor] = {}
        self._initialize_conductances()

    @property
    def has_active_nonidealities(self) -> bool:
        """Return True if a nonideality engine with enabled mechanisms is attached."""
        return (
            self.nonideality_engine is not None
            and self.nonideality_engine.config.any_enabled
        )

    def _initialize_conductances(self) -> None:
        """Map initial model weights to bounded differential conductances and sync weights."""
        engine = self.nonideality_engine
        with torch.no_grad():
            named = dict(self.model.named_parameters())
            for name in self.mapped_param_names:
                param = named[name]
                gp, gn = self.mapper.weight_to_conductance(
                    param.data,
                    quantize=self.config.quantize_conductance_states,
                )
                if engine is not None and engine.config.any_enabled:
                    # Read-time finite-state quantization does NOT overwrite stored conductances;
                    # only stuck-at faults constrain physical programmed storage cells.
                    gp, gn = engine.apply_stuck_at_faults(name, gp, gn)
                    self.g_pos[name] = gp.clone()
                    self.g_neg[name] = gn.clone()
                    gp_view, gn_view = engine.compute_read_conductances(
                        name, gp, gn, apply_read_noise=False
                    )
                    param.data.copy_(
                        self.mapper.conductance_to_weight(
                            gp_view,
                            gn_view,
                            apply_kernel_quantization=True,
                        )
                    )
                else:
                    self.g_pos[name] = gp.clone()
                    self.g_neg[name] = gn.clone()
                    param.data.copy_(
                        self.mapper.conductance_to_weight(
                            gp,
                            gn,
                            apply_kernel_quantization=True,
                        )
                    )

    def prepare_forward_weights(
        self,
        *,
        apply_read_noise: bool = True,
        time_s: float | None = None,
    ) -> None:
        """Populate forward-pass weights from stored conductances with read-time effects.

        Stored ``self.g_pos`` and ``self.g_neg`` are never mutated by read-time
        quantization, read noise, or drift during forward computation.
        """
        engine = self.nonideality_engine
        has_kernel_q = self.mapper.config.kernel_quantization_bits is not None
        if (engine is None or not engine.config.any_enabled) and not has_kernel_q:
            return
        with torch.no_grad():
            named = dict(self.model.named_parameters())
            for name in self.mapped_param_names:
                if engine is not None and engine.config.any_enabled:
                    gp_view, gn_view = engine.compute_read_conductances(
                        name,
                        self.g_pos[name],
                        self.g_neg[name],
                        time_s=time_s,
                        apply_read_noise=apply_read_noise,
                    )
                else:
                    gp_view, gn_view = self.g_pos[name], self.g_neg[name]
                named[name].data.copy_(
                    self.mapper.conductance_to_weight(
                        gp_view,
                        gn_view,
                        apply_kernel_quantization=True,
                    )
                )

    def _quantize_pulses(self, continuous_pulses: torch.Tensor) -> torch.Tensor:
        """Quantize continuous pulse counts according to ``pulse_quantization``."""
        capped = torch.clamp(
            continuous_pulses,
            min=0.0,
            max=float(self.config.max_pulses_per_step),
        )
        mode = self.config.pulse_quantization
        if mode == "continuous":
            return capped
        if mode == "round":
            return torch.round(capped)
        if mode == "floor":
            return torch.floor(capped)
        if mode == "ceil":
            return torch.ceil(capped)

        # "stochastic": floor(n) + Bernoulli(n - floor(n))
        base = torch.floor(capped)
        frac = capped - base
        rand_vals = torch.rand(
            frac.shape,
            generator=self._generator,
            device=frac.device,
            dtype=frac.dtype,
        )
        return torch.clamp(
            base + (rand_vals < frac).to(frac.dtype),
            max=float(self.config.max_pulses_per_step),
        )

    def zero_grad(self) -> None:
        """Clear gradients on all model parameters."""
        self.model.zero_grad(set_to_none=False)

    def step(self) -> UpdateStepDiagnostics:
        """Convert parameter gradients into device-constrained conductance pulse updates."""
        named = dict(self.model.named_parameters())
        avg_dg_p = self.conductance_model.config.dynamic_range / float(
            self.conductance_model.config.num_potentiation_pulses
        )
        avg_dg_d = self.conductance_model.config.dynamic_range / float(
            self.conductance_model.config.num_depression_pulses
        )
        avg_dg = 0.5 * (avg_dg_p + avg_dg_d)

        total_elements = 0
        sum_desired_dw = 0.0
        sum_actual_dw = 0.0
        sum_pulses = 0.0
        nonzero_pulses = 0
        global_min_g = float("inf")
        global_max_g = float("-inf")

        with torch.no_grad():
            for name in self.mapped_param_names:
                param = named[name]
                if param.grad is None:
                    continue

                # 1-2. Ideal gradient update -> desired weight change
                desired_dw = -self.config.learning_rate * param.grad
                w_before = self.mapper.conductance_to_weight(
                    self.g_pos[name], self.g_neg[name]
                )

                # Differential push-pull: dW = (dG+ - dG-) / gamma, so dG_branch = 0.5 * gamma * |dW|
                desired_dg_branch = 0.5 * self.mapper.config.gamma * torch.abs(desired_dw)
                pulses = self._quantize_pulses(desired_dg_branch / avg_dg)

                pos_mask = (desired_dw > 0.0) & (pulses > 0.0)
                neg_mask = (desired_dw < 0.0) & (pulses > 0.0)

                gp = self.g_pos[name]
                gn = self.g_neg[name]
                gp_prev = gp.clone() if self.has_active_nonidealities else gp
                gn_prev = gn.clone() if self.has_active_nonidealities else gn

                # 3. Apply physical potentiation/depression pulses per mask
                if bool(torch.any(pos_mask)):
                    gp_up = self.conductance_model.step(
                        gp[pos_mask], "potentiation", pulses[pos_mask]
                    )
                    gn_dn = self.conductance_model.step(
                        gn[pos_mask], "depression", pulses[pos_mask]
                    )
                    gp[pos_mask] = gp_up
                    gn[pos_mask] = gn_dn

                if bool(torch.any(neg_mask)):
                    gp_dn = self.conductance_model.step(
                        gp[neg_mask], "depression", pulses[neg_mask]
                    )
                    gn_up = self.conductance_model.step(
                        gn[neg_mask], "potentiation", pulses[neg_mask]
                    )
                    gp[neg_mask] = gp_dn
                    gn[neg_mask] = gn_up

                engine = self.nonideality_engine
                if engine is not None and engine.config.any_enabled:
                    pulsed_mask = pos_mask | neg_mask
                    gp = engine.apply_c2c_variation(gp_prev, gp, pulsed_mask)
                    gn = engine.apply_c2c_variation(gn_prev, gn, pulsed_mask)
                    if self.config.quantize_conductance_states:
                        gp = self.mapper.quantize_conductance(gp)
                        gn = self.mapper.quantize_conductance(gn)
                    gp, gn = engine.apply_stuck_at_faults(name, gp, gn)
                elif self.config.quantize_conductance_states:
                    gp = self.mapper.quantize_conductance(gp)
                    gn = self.mapper.quantize_conductance(gn)

                self.g_pos[name] = gp
                self.g_neg[name] = gn

                # 4. Reconstruct effective weight for forward computation
                if engine is not None and engine.config.any_enabled:
                    gp_view, gn_view = engine.compute_read_conductances(
                        name, gp, gn, apply_read_noise=False
                    )
                    w_after = self.mapper.conductance_to_weight(
                        gp_view, gn_view, apply_kernel_quantization=True
                    )
                else:
                    w_after = self.mapper.conductance_to_weight(
                        gp, gn, apply_kernel_quantization=True
                    )
                param.data.copy_(w_after)

                n_elem = desired_dw.numel()
                total_elements += n_elem
                sum_desired_dw += float(torch.abs(desired_dw).sum().item())
                sum_actual_dw += float(torch.abs(w_after - w_before).sum().item())
                sum_pulses += float(pulses.sum().item())
                nonzero_pulses += int((pulses > 0.0).sum().item())
                global_min_g = min(global_min_g, float(gp.min().item()), float(gn.min().item()))
                global_max_g = max(global_max_g, float(gp.max().item()), float(gn.max().item()))

        if self.bias_optimizer is not None:
            self.bias_optimizer.step()

        if self.nonideality_engine is not None and self.nonideality_engine.config.any_enabled:
            self.nonideality_engine.advance_time(1)

        if total_elements == 0:
            return UpdateStepDiagnostics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        return UpdateStepDiagnostics(
            mean_abs_desired_dw=sum_desired_dw / total_elements,
            mean_abs_actual_dw=sum_actual_dw / total_elements,
            mean_pulses_applied=sum_pulses / total_elements,
            nonzero_pulse_fraction=nonzero_pulses / total_elements,
            min_conductance=global_min_g,
            max_conductance=global_max_g,
        )

    def collect_nonideality_diagnostics(self) -> dict[str, float]:
        """Collect conductance, quantization-error, drift, and fault diagnostics."""
        all_g = torch.cat(
            [v.detach().float().ravel() for v in (*self.g_pos.values(), *self.g_neg.values())]
        )
        all_w_nom = torch.cat(
            [
                self.mapper.conductance_to_weight(
                    self.g_pos[k], self.g_neg[k], apply_kernel_quantization=False
                ).detach().float().ravel()
                for k in self.mapped_param_names
            ]
        )
        kernel_q_metrics = self.mapper.compute_kernel_quantization_metrics(all_w_nom)
        summary: dict[str, float] = {
            "conductance_mean_uS": float(all_g.mean().item()),
            "conductance_std_uS": float(all_g.std(unbiased=False).item()),
            "conductance_min_uS": float(all_g.min().item()),
            "conductance_max_uS": float(all_g.max().item()),
            "kernel_quantization_rmse": kernel_q_metrics["kernel_quantization_rmse"],
            "kernel_quantization_max_error": kernel_q_metrics["kernel_quantization_max_error"],
        }
        if self.nonideality_engine is not None:
            summary["elapsed_time_s"] = self.nonideality_engine.elapsed_time_s
            summary.update(
                self.nonideality_engine.compute_quantization_metrics(
                    self.g_pos, self.g_neg, self.mapper
                )
            )
            summary.update(self.nonideality_engine.fault_statistics())
        return summary

    def state_dict(self) -> dict[str, Any]:
        """Serialize differential conductances, RNG state, and unmapped optimizer state."""
        payload: dict[str, Any] = {
            "g_pos": {k: v.detach().cpu() for k, v in self.g_pos.items()},
            "g_neg": {k: v.detach().cpu() for k, v in self.g_neg.items()},
            "generator_state": self._generator.get_state().cpu(),
            "bias_optimizer_state_dict": (
                self.bias_optimizer.state_dict() if self.bias_optimizer is not None else None
            ),
        }
        if self.nonideality_engine is not None:
            payload["nonidealities_state"] = self.nonideality_engine.state_dict()
        return payload

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore differential conductances, RNG state, and sync model effective weights."""
        if self.nonideality_engine is not None and "nonidealities_state" in state:
            self.nonideality_engine.load_state_dict(state["nonidealities_state"])

        with torch.no_grad():
            named = dict(self.model.named_parameters())
            for name in self.mapped_param_names:
                gp = state["g_pos"][name].to(device=self._device, dtype=named[name].dtype)
                gn = state["g_neg"][name].to(device=self._device, dtype=named[name].dtype)
                self.g_pos[name] = gp
                self.g_neg[name] = gn
                if self.nonideality_engine is not None and self.nonideality_engine.config.any_enabled:
                    gp_v, gn_v = self.nonideality_engine.compute_read_conductances(
                        name, gp, gn, apply_read_noise=False
                    )
                    named[name].data.copy_(
                        self.mapper.conductance_to_weight(
                            gp_v, gn_v, apply_kernel_quantization=True
                        )
                    )
                else:
                    named[name].data.copy_(
                        self.mapper.conductance_to_weight(
                            gp, gn, apply_kernel_quantization=True
                        )
                    )

        if "generator_state" in state:
            self._generator.set_state(state["generator_state"].to("cpu"))
        if self.bias_optimizer is not None and state.get("bias_optimizer_state_dict") is not None:
            self.bias_optimizer.load_state_dict(state["bias_optimizer_state_dict"])
