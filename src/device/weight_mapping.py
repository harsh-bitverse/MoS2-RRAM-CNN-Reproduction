"""Signed neural-network weight to RRAM differential conductance mapping.

Provisional modelling choice:
    Because Supplementary Note II (Nature Communications 2022,
    DOI: 10.1038/s41467-022-30519-w) references external works (Refs. 6-7) for
    its exact floating-point weight-mapping equations, we adopt a standard
    differential-pair conductance representation where each signed synaptic
    weight w in [-w_max, w_max] is represented by two non-negative conductances
    (G^+, G^-) in [G_min, G_max]:

        G_0   = 0.5 * (G_min + G_max)
        gamma = (G_max - G_min) / w_max
        G^+   = clip(G_0 + 0.5 * gamma * w, G_min, G_max)
        G^-   = clip(G_0 - 0.5 * gamma * w, G_min, G_max)
        w_eff = (G^+ - G^-) / gamma

    Optional uniform state quantisation onto ``num_states`` discrete levels
    in [G_min, G_max] is supported (e.g., 16 states as used in SI Note II CNN
    simulations, or ``None`` for continuous analog values).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.device.conductance_model import RRAMConductanceConfig


@dataclass(frozen=True)
class WeightMappingConfig:
    """Configuration for differential weight-to-conductance mapping."""

    g_min: float
    g_max: float
    w_max: float = 1.0
    num_states: int | None = 16
    mapping_mode: str = "differential_symmetric"

    def __post_init__(self) -> None:
        if self.g_min < 0.0:
            raise ValueError(f"g_min must be >= 0, got {self.g_min}.")
        if self.g_max <= self.g_min:
            raise ValueError(
                f"g_max ({self.g_max}) must be strictly greater than g_min ({self.g_min})."
            )
        if self.w_max <= 0.0:
            raise ValueError(f"w_max must be > 0, got {self.w_max}.")
        if self.num_states is not None and self.num_states < 2:
            raise ValueError(
                f"num_states must be >= 2 when enabled, got {self.num_states}."
            )
        if self.mapping_mode != "differential_symmetric":
            raise ValueError(
                f"Unsupported mapping_mode={self.mapping_mode!r}; "
                "expected 'differential_symmetric'."
            )

    @property
    def g_mid(self) -> float:
        """Common-mode baseline conductance ``0.5 * (G_min + G_max)``."""
        return 0.5 * (self.g_min + self.g_max)

    @property
    def gamma(self) -> float:
        """Scaling factor ``(G_max - G_min) / w_max``."""
        return (self.g_max - self.g_min) / self.w_max

    @classmethod
    def from_conductance_config(
        cls,
        conductance_cfg: RRAMConductanceConfig,
        w_max: float = 1.0,
        num_states: int | None = 16,
    ) -> "WeightMappingConfig":
        """Construct a WeightMappingConfig matching ``conductance_cfg`` bounds."""
        return cls(
            g_min=conductance_cfg.g_min,
            g_max=conductance_cfg.g_max,
            w_max=w_max,
            num_states=num_states,
        )


class DifferentialWeightMapper:
    """Convert between signed PyTorch weights and bounded differential conductances."""

    def __init__(self, config: WeightMappingConfig) -> None:
        self.config = config

    def clip_conductance(self, conductance: torch.Tensor) -> torch.Tensor:
        """Clamp conductance tensor to ``[g_min, g_max]``."""
        return torch.clamp(conductance, min=self.config.g_min, max=self.config.g_max)

    def quantize_conductance(self, conductance: torch.Tensor) -> torch.Tensor:
        """Clip and optionally quantize conductance onto ``num_states`` discrete levels."""
        clipped = self.clip_conductance(conductance)
        n_states = self.config.num_states
        if n_states is None:
            return clipped
        step = (self.config.g_max - self.config.g_min) / float(n_states - 1)
        levels = torch.round((clipped - self.config.g_min) / step)
        return self.clip_conductance(self.config.g_min + levels * step)

    def weight_to_conductance(
        self,
        weights: torch.Tensor,
        quantize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map signed weights into bounded differential pair ``(g_pos, g_neg)``."""
        w_clipped = torch.clamp(weights, min=-self.config.w_max, max=self.config.w_max)
        half_delta = 0.5 * self.config.gamma * w_clipped
        g_pos = self.clip_conductance(self.config.g_mid + half_delta)
        g_neg = self.clip_conductance(self.config.g_mid - half_delta)
        if quantize:
            g_pos = self.quantize_conductance(g_pos)
            g_neg = self.quantize_conductance(g_neg)
        return g_pos, g_neg

    def conductance_to_weight(
        self,
        g_pos: torch.Tensor,
        g_neg: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct signed weights ``w_eff = (G^+ - G^-) / gamma``."""
        g_pos_c = self.clip_conductance(g_pos)
        g_neg_c = self.clip_conductance(g_neg)
        return (g_pos_c - g_neg_c) / self.config.gamma
