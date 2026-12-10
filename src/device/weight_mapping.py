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

    Optional uniform state quantisation onto ``num_states`` discrete conductance
    levels in ``[G_min, G_max]`` is supported (16 physical cell states in SI Note II).

    Distinct from physical cell-level ``num_states``, signed **kernel weight bit
    quantization** (``kernel_quantization_bits``, e.g., 4-bit symmetric weight
    resolution over ``[-w_max, w_max]`` using ``q_max = 2^(b-1) - 1 = 7`` signed
    zero-preserving levels) is also configurable and defaults to ``None``.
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
    kernel_quantization_bits: int | None = None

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
        if self.kernel_quantization_bits is not None:
            bits = int(self.kernel_quantization_bits)
            if bits < 2 or bits > 8:
                raise ValueError(
                    f"kernel_quantization_bits must be in [2, 8], got {bits}."
                )
            object.__setattr__(self, "kernel_quantization_bits", bits)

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
        kernel_quantization_bits: int | None = None,
    ) -> "WeightMappingConfig":
        """Construct a WeightMappingConfig matching ``conductance_cfg`` bounds."""
        return cls(
            g_min=conductance_cfg.g_min,
            g_max=conductance_cfg.g_max,
            w_max=w_max,
            num_states=num_states,
            kernel_quantization_bits=kernel_quantization_bits,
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

    def quantize_kernel_weights(self, weights: torch.Tensor) -> torch.Tensor:
        """Optionally quantize signed kernel weights onto symmetric b-bit levels.

        Distinct from physical device ``num_states``: quantizes reconstructed
        synaptic weight ``w in [-w_max, w_max]`` onto ``2 * (2^(b-1) - 1) + 1``
        zero-preserving symmetric levels (e.g., ``{-7..+7} * w_max / 7`` for 4-bit).
        """
        clipped = torch.clamp(weights, min=-self.config.w_max, max=self.config.w_max)
        bits = self.config.kernel_quantization_bits
        if bits is None:
            return clipped
        q_max = float((1 << (bits - 1)) - 1)
        quant_int = torch.round((clipped / self.config.w_max) * q_max)
        quant_int = torch.clamp(quant_int, min=-q_max, max=q_max)
        return (quant_int / q_max) * self.config.w_max

    def compute_kernel_quantization_metrics(
        self,
        weights: torch.Tensor,
    ) -> dict[str, float]:
        """Compute RMSE and max error induced by ``kernel_quantization_bits``."""
        if self.config.kernel_quantization_bits is None:
            return {"kernel_quantization_rmse": 0.0, "kernel_quantization_max_error": 0.0}
        clipped = torch.clamp(weights, min=-self.config.w_max, max=self.config.w_max)
        q_w = self.quantize_kernel_weights(clipped)
        diff = torch.abs(q_w - clipped)
        return {
            "kernel_quantization_rmse": float(torch.sqrt(torch.mean(diff ** 2)).item()),
            "kernel_quantization_max_error": float(diff.max().item()) if diff.numel() > 0 else 0.0,
        }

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
        *,
        apply_kernel_quantization: bool = False,
    ) -> torch.Tensor:
        """Reconstruct signed weights ``w_eff = (G^+ - G^-) / gamma``."""
        g_pos_c = self.clip_conductance(g_pos)
        g_neg_c = self.clip_conductance(g_neg)
        w = (g_pos_c - g_neg_c) / self.config.gamma
        if apply_kernel_quantization and self.config.kernel_quantization_bits is not None:
            return self.quantize_kernel_weights(w)
        return w
