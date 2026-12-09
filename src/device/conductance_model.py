"""Numerical conductance update models for MoS2 analog RRAM devices.

Implements both linear and nonlinear pulse-driven potentiation/depression
dynamics with independent potentiation (P) and depression (D) nonlinearity
parameters, strict conductance bounds [G_min, G_max], single-pulse updates,
and multi-pulse sequence simulation.

Mathematical formulation (normalized pulse state s in [0, 1]):
    Potentiation (G increasing from G_min to G_max):
        G_p(s) = G_min + (G_max - G_min) * s                     if |alpha_p| < eps
        G_p(s) = G_min + (G_max - G_min) * (1 - exp(-alpha_p*s)) / (1 - exp(-alpha_p))

    Depression (G decreasing from G_max to G_min):
        G_d(q) = G_max - (G_max - G_min) * q                     if |alpha_d| < eps
        G_d(q) = G_max - (G_max - G_min) * (1 - exp(-alpha_d*q)) / (1 - exp(-alpha_d))

    Pulse-by-pulse step:
        Given current G in [G_min, G_max], invert the corresponding branch curve
        to obtain effective internal state s_k (or q_k), advance by
        delta = num_pulses / N_pulses (clipped to [0, 1]), and evaluate G_{k+1}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Union

import numpy as np
import torch

ArrayLike = Union[float, np.ndarray, torch.Tensor]

_ALPHA_LINEAR_EPS = 1e-6


@dataclass(frozen=True)
class RRAMConductanceConfig:
    """Configuration for a bounded, pulse-programmable RRAM conductance model."""

    g_min: float
    g_max: float
    num_potentiation_pulses: int = 50
    num_depression_pulses: int = 50
    alpha_p: float = 0.0
    alpha_d: float = 0.0
    conductance_units: str = "uS"
    flake_size_um: float | None = None
    parameter_origin: str = "configured"

    def __post_init__(self) -> None:
        if not (np.isfinite(self.g_min) and np.isfinite(self.g_max)):
            raise ValueError("g_min and g_max must be finite.")
        if self.g_min < 0.0:
            raise ValueError(f"g_min must be >= 0, got {self.g_min}.")
        if self.g_max <= self.g_min:
            raise ValueError(
                f"g_max ({self.g_max}) must be strictly greater than g_min ({self.g_min})."
            )
        if self.num_potentiation_pulses <= 0:
            raise ValueError(
                f"num_potentiation_pulses must be > 0, got {self.num_potentiation_pulses}."
            )
        if self.num_depression_pulses <= 0:
            raise ValueError(
                f"num_depression_pulses must be > 0, got {self.num_depression_pulses}."
            )
        if not (np.isfinite(self.alpha_p) and np.isfinite(self.alpha_d)):
            raise ValueError("alpha_p and alpha_d must be finite.")

    @property
    def dynamic_range(self) -> float:
        """Conductance window ``G_max - G_min``."""
        return float(self.g_max - self.g_min)

    @property
    def on_off_ratio(self) -> float:
        """Conductance ratio ``G_max / G_min`` (``inf`` if ``g_min == 0``)."""
        if self.g_min == 0.0:
            return float("inf")
        return float(self.g_max / self.g_min)


def _forward_nonlinear_norm(state: ArrayLike, alpha: float) -> ArrayLike:
    """Map normalized pulse coordinate in [0, 1] to normalized delta in [0, 1].

    Uses a smooth second-order Taylor expansion near ``alpha == 0`` so both
    the function value and its derivative wrt ``alpha`` remain well-defined for
    gradient-free / finite-difference optimizers.
    """
    if abs(alpha) < _ALPHA_LINEAR_EPS:
        return state + 0.5 * alpha * state * (1.0 - state)
    denom = 1.0 - math.exp(-alpha)
    if isinstance(state, torch.Tensor):
        return (1.0 - torch.exp(-alpha * state)) / denom
    if isinstance(state, np.ndarray):
        return (1.0 - np.exp(-alpha * state)) / denom
    return (1.0 - math.exp(-alpha * state)) / denom


def _inverse_nonlinear_norm(norm_val: ArrayLike, alpha: float) -> ArrayLike:
    """Invert normalized conductance delta in [0, 1] back to pulse state [0, 1]."""
    if abs(alpha) < _ALPHA_LINEAR_EPS:
        return norm_val
    one_minus_exp = 1.0 - math.exp(-alpha)
    if isinstance(norm_val, torch.Tensor):
        inner = torch.clamp(1.0 - norm_val * one_minus_exp, min=1e-12)
        return torch.clamp(-torch.log(inner) / alpha, min=0.0, max=1.0)
    if isinstance(norm_val, np.ndarray):
        inner = np.clip(1.0 - norm_val * one_minus_exp, 1e-12, None)
        return np.clip(-np.log(inner) / alpha, 0.0, 1.0)
    inner = max(1e-12, 1.0 - norm_val * one_minus_exp)
    return min(1.0, max(0.0, -math.log(inner) / alpha))


def _clip_bounds(value: ArrayLike, low: float, high: float) -> ArrayLike:
    """Clip scalar, NumPy array, or PyTorch Tensor to ``[low, high]``."""
    if isinstance(value, torch.Tensor):
        return torch.clamp(value, min=low, max=high)
    if isinstance(value, np.ndarray):
        return np.clip(value, low, high)
    return float(min(high, max(low, value)))


class RRAMConductanceModel:
    """Pulse-programmable MoS2 RRAM conductance model for scalar, NumPy, or Tensor states."""

    def __init__(self, config: RRAMConductanceConfig) -> None:
        self.config = config

    def evaluate_potentiation(self, normalized_pulse: ArrayLike) -> ArrayLike:
        """Evaluate potentiation conductance for ``normalized_pulse`` in ``[0, 1]``."""
        s = _clip_bounds(normalized_pulse, 0.0, 1.0)
        frac = _forward_nonlinear_norm(s, self.config.alpha_p)
        g = self.config.g_min + self.config.dynamic_range * frac
        return _clip_bounds(g, self.config.g_min, self.config.g_max)

    def evaluate_depression(self, normalized_pulse: ArrayLike) -> ArrayLike:
        """Evaluate depression conductance for ``normalized_pulse`` in ``[0, 1]``."""
        q = _clip_bounds(normalized_pulse, 0.0, 1.0)
        frac = _forward_nonlinear_norm(q, self.config.alpha_d)
        g = self.config.g_max - self.config.dynamic_range * frac
        return _clip_bounds(g, self.config.g_min, self.config.g_max)

    def step(
        self,
        conductance: ArrayLike,
        direction: str,
        num_pulses: float = 1.0,
    ) -> ArrayLike:
        """Apply ``num_pulses`` potentiation or depression pulses to ``conductance``.

        Args:
            conductance: Current conductance (float, NumPy array, or PyTorch Tensor).
            direction: ``"potentiation"`` (``"p"``) or ``"depression"`` (``"d"``).
            num_pulses: Non-negative number of programming pulses to apply.

        Returns:
            Updated conductance of the same container type, clipped to ``[g_min, g_max]``.
        """
        if isinstance(num_pulses, torch.Tensor):
            if bool(torch.any(num_pulses < 0.0)):
                raise ValueError("num_pulses tensor must contain only values >= 0.")
        elif isinstance(num_pulses, np.ndarray):
            if bool(np.any(num_pulses < 0.0)):
                raise ValueError("num_pulses array must contain only values >= 0.")
        else:
            if num_pulses < 0.0:
                raise ValueError(f"num_pulses must be >= 0, got {num_pulses}.")
            if num_pulses == 0.0:
                return _clip_bounds(conductance, self.config.g_min, self.config.g_max)

        g_cur = _clip_bounds(conductance, self.config.g_min, self.config.g_max)

        key = direction.strip().lower()
        if key in ("potentiation", "p"):
            g_norm = (g_cur - self.config.g_min) / self.config.dynamic_range
            s_cur = _inverse_nonlinear_norm(g_norm, self.config.alpha_p)
            delta_s = num_pulses / float(self.config.num_potentiation_pulses)
            s_next = _clip_bounds(s_cur + delta_s, 0.0, 1.0)
            return self.evaluate_potentiation(s_next)

        if key in ("depression", "d"):
            d_norm = (self.config.g_max - g_cur) / self.config.dynamic_range
            q_cur = _inverse_nonlinear_norm(d_norm, self.config.alpha_d)
            delta_q = num_pulses / float(self.config.num_depression_pulses)
            q_next = _clip_bounds(q_cur + delta_q, 0.0, 1.0)
            return self.evaluate_depression(q_next)

        raise ValueError(
            f"Unsupported pulse direction={direction!r}; expected 'potentiation' or 'depression'."
        )

    def simulate_sequence(
        self,
        initial_conductance: float,
        pulse_directions: Sequence[str] | Iterable[str],
        include_initial: bool = True,
    ) -> np.ndarray:
        """Simulate a pulse-by-pulse conductance trajectory for a sequence of pulses."""
        g = float(_clip_bounds(float(initial_conductance), self.config.g_min, self.config.g_max))
        trace: list[float] = [g] if include_initial else []

        for direction in pulse_directions:
            g = float(self.step(g, direction=direction, num_pulses=1.0))
            trace.append(g)

        return np.array(trace, dtype=np.float64)

    def predict_potentiation_curve(self, pulse_indices: np.ndarray) -> np.ndarray:
        """Predict potentiation conductances at 1-based ``pulse_indices``."""
        n_p = float(self.config.num_potentiation_pulses)
        s = np.clip(pulse_indices / n_p, 0.0, 1.0)
        return np.asarray(self.evaluate_potentiation(s), dtype=np.float64)

    def predict_depression_curve(self, pulse_indices: np.ndarray) -> np.ndarray:
        """Predict depression conductances at 1-based ``pulse_indices``."""
        n_d = float(self.config.num_depression_pulses)
        q = np.clip(pulse_indices / n_d, 0.0, 1.0)
        return np.asarray(self.evaluate_depression(q), dtype=np.float64)
