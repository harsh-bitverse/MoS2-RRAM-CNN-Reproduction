"""Modular, independently switchable RRAM nonideality models.

Each nonideality defaults to disabled / neutral so Module 6 RRAM-constrained
training behaviour remains unchanged unless mechanisms are explicitly enabled.

Scientific provenance distinction:
- Paper/SI-reported simulation settings:
    * 16 discrete conductance states for CNN simulation (SI Note II, p. 22).
      Note: Fig. S22 separately uses 9 states for 20-device variability plots.
    * Device-to-device Gaussian variation sigma/mu = 0.35 (worst-case 0.48 um
      CNN simulation setting, SI Note II, p. 23).
    * Potentiation/depression nonlinearity from fitted Fig. 4e (Module 5).
- Exploratory settings (NOT reported as measured MoS2 constants in paper/SI):
    * Cycle-to-cycle programming variation scale, read-noise sigma,
      power-law conductance drift exponent nu, and stuck-at-HRS / stuck-at-LRS
      fault fractions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from src.device.weight_mapping import DifferentialWeightMapper

SUPPORTED_C2C_DISTRIBUTIONS = ("gaussian", "uniform")
SUPPORTED_READ_NOISE_MODES = ("relative", "absolute")

D2D_SEED_OFFSET = 1000
C2C_SEED_OFFSET = 2000
READ_NOISE_SEED_OFFSET = 3000
STUCK_AT_SEED_OFFSET = 4000


def derive_mechanism_seed(
    explicit_seed: Any,
    experiment_seed: int | None,
    offset: int,
    fallback_seed: int,
) -> int:
    """Resolve a mechanism RNG seed cleanly from explicit override or experiment seed.

    Precedence:
    1. Explicit non-None integer seed supplied by caller/config.
    2. Deterministic derivation ``experiment_seed + offset`` when ``experiment_seed`` is set.
    3. Legacy fallback seed (``101/202/303/404``) when neither is given.
    """
    if explicit_seed is not None:
        return int(explicit_seed)
    if experiment_seed is not None:
        return int(experiment_seed) + int(offset)
    return int(fallback_seed)


@dataclass(frozen=True)
class StateQuantizationConfig:
    """Finite discrete conductance-state quantization settings."""

    enabled: bool = False
    # 16 states matches SI Note II CNN simulation (distinct from Fig. S22 9-state plot).
    num_states: int = 16

    def __post_init__(self) -> None:
        if self.num_states < 2:
            raise ValueError(f"num_states must be >= 2, got {self.num_states}.")


@dataclass(frozen=True)
class DeviceVariabilityConfig:
    """Device-to-device (D2D) static variation across cells."""

    enabled: bool = False
    model: str = "gaussian"
    # SI Note II (p. 23) reports sigma/mu = 0.35 as worst-case 0.48 um CNN setting.
    sigma_over_mu: float = 0.35
    resample_each_step: bool = False
    seed: int = 101

    def __post_init__(self) -> None:
        if self.model.strip().lower() != "gaussian":
            raise ValueError(
                f"Unsupported D2D variability model={self.model!r}; expected 'gaussian'."
            )
        object.__setattr__(self, "model", "gaussian")
        if self.sigma_over_mu < 0.0:
            raise ValueError(
                f"sigma_over_mu must be >= 0, got {self.sigma_over_mu}."
            )


@dataclass(frozen=True)
class CycleVariabilityConfig:
    """Cycle-to-cycle (C2C) stochastic variation per programming update."""

    enabled: bool = False
    distribution: str = "gaussian"
    scale: float = 0.05
    relative: bool = True
    seed: int = 202

    def __post_init__(self) -> None:
        dist = self.distribution.strip().lower()
        if dist not in SUPPORTED_C2C_DISTRIBUTIONS:
            raise ValueError(
                f"Unsupported C2C distribution={self.distribution!r}. "
                f"Supported: {SUPPORTED_C2C_DISTRIBUTIONS}."
            )
        object.__setattr__(self, "distribution", dist)
        if self.scale < 0.0:
            raise ValueError(f"C2C scale must be >= 0, got {self.scale}.")


@dataclass(frozen=True)
class ReadNoiseConfig:
    """Conductance read noise applied transiently during forward computation only."""

    enabled: bool = False
    mode: str = "relative"
    sigma: float = 0.02
    seed: int = 303

    def __post_init__(self) -> None:
        mode = self.mode.strip().lower()
        if mode not in SUPPORTED_READ_NOISE_MODES:
            raise ValueError(
                f"Unsupported read-noise mode={self.mode!r}. "
                f"Supported: {SUPPORTED_READ_NOISE_MODES}."
            )
        object.__setattr__(self, "mode", mode)
        if self.sigma < 0.0:
            raise ValueError(f"Read noise sigma must be >= 0, got {self.sigma}.")


@dataclass(frozen=True)
class DriftConfig:
    """Power-law conductance drift: G(t) = clip(G0 * (t / t0)^(-nu), g_min, g_max).

    Units:
        ``t0_s``, ``time_per_step_s``, and ``initial_elapsed_s`` are in seconds;
        ``drift_exponent`` (nu >= 0) is dimensionless.
    Default:
        Disabled (``enabled=False``, ``drift_exponent=0.0``) because no
        retention drift power-law exponent is provided in the paper/SI.
    """

    enabled: bool = False
    drift_exponent: float = 0.0
    t0_s: float = 1.0
    time_per_step_s: float = 0.0
    initial_elapsed_s: float = 1.0

    def __post_init__(self) -> None:
        if self.drift_exponent < 0.0:
            raise ValueError(
                f"drift_exponent must be >= 0, got {self.drift_exponent}."
            )
        if self.t0_s <= 0.0:
            raise ValueError(f"t0_s must be > 0, got {self.t0_s}.")
        if self.time_per_step_s < 0.0:
            raise ValueError(
                f"time_per_step_s must be >= 0, got {self.time_per_step_s}."
            )
        if self.initial_elapsed_s < self.t0_s:
            raise ValueError(
                f"initial_elapsed_s ({self.initial_elapsed_s}) must be >= t0_s ({self.t0_s})."
            )


@dataclass(frozen=True)
class StuckAtFaultConfig:
    """Fixed stuck-at-HRS (G_min) and stuck-at-LRS (G_max) device faults."""

    enabled: bool = False
    stuck_hrs_fraction: float = 0.0
    stuck_lrs_fraction: float = 0.0
    seed: int = 404

    def __post_init__(self) -> None:
        if not (0.0 <= self.stuck_hrs_fraction <= 1.0):
            raise ValueError(
                f"stuck_hrs_fraction must be in [0, 1], got {self.stuck_hrs_fraction}."
            )
        if not (0.0 <= self.stuck_lrs_fraction <= 1.0):
            raise ValueError(
                f"stuck_lrs_fraction must be in [0, 1], got {self.stuck_lrs_fraction}."
            )
        if self.stuck_hrs_fraction + self.stuck_lrs_fraction > 1.0 + 1e-12:
            raise ValueError(
                "stuck_hrs_fraction + stuck_lrs_fraction must be <= 1.0, got "
                f"{self.stuck_hrs_fraction + self.stuck_lrs_fraction}."
            )


@dataclass(frozen=True)
class NonidealitiesConfig:
    """Top-level configuration aggregating all RRAM nonideality mechanisms."""

    state_quantization: StateQuantizationConfig = field(
        default_factory=StateQuantizationConfig
    )
    d2d_variability: DeviceVariabilityConfig = field(
        default_factory=DeviceVariabilityConfig
    )
    c2c_variability: CycleVariabilityConfig = field(
        default_factory=CycleVariabilityConfig
    )
    read_noise: ReadNoiseConfig = field(default_factory=ReadNoiseConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    stuck_at_faults: StuckAtFaultConfig = field(default_factory=StuckAtFaultConfig)

    @property
    def any_enabled(self) -> bool:
        """Return True if at least one nonideality mechanism is enabled."""
        return any(
            (
                self.state_quantization.enabled,
                self.d2d_variability.enabled,
                self.c2c_variability.enabled,
                self.read_noise.enabled,
                self.drift.enabled,
                self.stuck_at_faults.enabled,
            )
        )

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any] | None,
        *,
        experiment_seed: int | None = None,
    ) -> "NonidealitiesConfig":
        """Build a validated :class:`NonidealitiesConfig` from a YAML dictionary.

        When a mechanism's ``seed`` is ``None``/omitted and ``experiment_seed`` is
        provided, seeds are derived deterministically via ``experiment_seed + offset``
        (+1000 D2D, +2000 C2C, +3000 read noise, +4000 stuck-at faults). Explicit
        non-None seeds override this derivation.
        """
        if not raw:
            return cls(
                d2d_variability=DeviceVariabilityConfig(
                    seed=derive_mechanism_seed(None, experiment_seed, D2D_SEED_OFFSET, 101)
                ),
                c2c_variability=CycleVariabilityConfig(
                    seed=derive_mechanism_seed(None, experiment_seed, C2C_SEED_OFFSET, 202)
                ),
                read_noise=ReadNoiseConfig(
                    seed=derive_mechanism_seed(None, experiment_seed, READ_NOISE_SEED_OFFSET, 303)
                ),
                stuck_at_faults=StuckAtFaultConfig(
                    seed=derive_mechanism_seed(None, experiment_seed, STUCK_AT_SEED_OFFSET, 404)
                ),
            )

        sq = raw.get("state_quantization", {}) or {}
        d2d = raw.get("d2d_variability", {}) or {}
        c2c = raw.get("c2c_variability", {}) or {}
        rn = raw.get("read_noise", {}) or {}
        dr = raw.get("drift", {}) or {}
        sf = raw.get("stuck_at_faults", {}) or {}

        return cls(
            state_quantization=StateQuantizationConfig(
                enabled=bool(sq.get("enabled", False)),
                num_states=int(sq.get("num_states", 16)),
            ),
            d2d_variability=DeviceVariabilityConfig(
                enabled=bool(d2d.get("enabled", False)),
                model=str(d2d.get("model", "gaussian")),
                sigma_over_mu=float(d2d.get("sigma_over_mu", 0.35)),
                resample_each_step=bool(d2d.get("resample_each_step", False)),
                seed=derive_mechanism_seed(
                    d2d.get("seed"), experiment_seed, D2D_SEED_OFFSET, 101
                ),
            ),
            c2c_variability=CycleVariabilityConfig(
                enabled=bool(c2c.get("enabled", False)),
                distribution=str(c2c.get("distribution", "gaussian")),
                scale=float(c2c.get("scale", 0.05)),
                relative=bool(c2c.get("relative", True)),
                seed=derive_mechanism_seed(
                    c2c.get("seed"), experiment_seed, C2C_SEED_OFFSET, 202
                ),
            ),
            read_noise=ReadNoiseConfig(
                enabled=bool(rn.get("enabled", False)),
                mode=str(rn.get("mode", "relative")),
                sigma=float(rn.get("sigma", 0.02)),
                seed=derive_mechanism_seed(
                    rn.get("seed"), experiment_seed, READ_NOISE_SEED_OFFSET, 303
                ),
            ),
            drift=DriftConfig(
                enabled=bool(dr.get("enabled", False)),
                drift_exponent=float(dr.get("drift_exponent", 0.0)),
                t0_s=float(dr.get("t0_s", 1.0)),
                time_per_step_s=float(dr.get("time_per_step_s", 0.0)),
                initial_elapsed_s=float(dr.get("initial_elapsed_s", 1.0)),
            ),
            stuck_at_faults=StuckAtFaultConfig(
                enabled=bool(sf.get("enabled", False)),
                stuck_hrs_fraction=float(sf.get("stuck_hrs_fraction", 0.0)),
                stuck_lrs_fraction=float(sf.get("stuck_lrs_fraction", 0.0)),
                seed=derive_mechanism_seed(
                    sf.get("seed"), experiment_seed, STUCK_AT_SEED_OFFSET, 404
                ),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to nested plain dictionaries."""
        return asdict(self)


class RRAMNonidealityEngine:
    """Stateful engine applying configured RRAM nonidealities to conductance pairs."""

    # Fault encoding: 0 = healthy, 1 = stuck-at-HRS (G_min), 2 = stuck-at-LRS (G_max)
    HEALTHY = 0
    STUCK_HRS = 1
    STUCK_LRS = 2

    def __init__(
        self,
        config: NonidealitiesConfig,
        g_min: float,
        g_max: float,
        device: torch.device,
        param_shapes: dict[str, torch.Size],
    ) -> None:
        self.config = config
        self.g_min = float(g_min)
        self.g_max = float(g_max)
        self.device = device
        self.param_shapes = dict(param_shapes)

        self._d2d_gen = torch.Generator(device=device.type)
        self._d2d_gen.manual_seed(config.d2d_variability.seed)
        self._c2c_gen = torch.Generator(device=device.type)
        self._c2c_gen.manual_seed(config.c2c_variability.seed)
        self._read_gen = torch.Generator(device=device.type)
        self._read_gen.manual_seed(config.read_noise.seed)
        self._fault_gen = torch.Generator(device=device.type)
        self._fault_gen.manual_seed(config.stuck_at_faults.seed)

        self.elapsed_time_s = float(config.drift.initial_elapsed_s)

        self.d2d_scale_pos: dict[str, torch.Tensor] = {}
        self.d2d_scale_neg: dict[str, torch.Tensor] = {}
        self.fault_mask_pos: dict[str, torch.Tensor] = {}
        self.fault_mask_neg: dict[str, torch.Tensor] = {}

        if config.d2d_variability.enabled:
            self._init_d2d_scales()
        if config.stuck_at_faults.enabled:
            self._init_fault_masks()

    def _sample_d2d_tensor(self, shape: torch.Size, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Sample multiplicative D2D scale factors N(1.0, (sigma/mu)^2) clipped >= 0."""
        sigma = self.config.d2d_variability.sigma_over_mu
        if sigma == 0.0:
            return torch.ones(shape, device=self.device, dtype=dtype)
        noise = torch.randn(shape, generator=self._d2d_gen, device=self.device, dtype=dtype)
        return torch.clamp(1.0 + sigma * noise, min=0.0)

    def _init_d2d_scales(self) -> None:
        for name, shape in self.param_shapes.items():
            self.d2d_scale_pos[name] = self._sample_d2d_tensor(shape)
            self.d2d_scale_neg[name] = self._sample_d2d_tensor(shape)

    def _sample_fault_tensor(self, shape: torch.Size) -> torch.Tensor:
        """Sample mutually exclusive stuck-at-HRS / stuck-at-LRS fault mask."""
        hrs_p = self.config.stuck_at_faults.stuck_hrs_fraction
        lrs_p = self.config.stuck_at_faults.stuck_lrs_fraction
        u = torch.rand(shape, generator=self._fault_gen, device=self.device, dtype=torch.float32)
        mask = torch.zeros(shape, device=self.device, dtype=torch.int8)
        if hrs_p > 0.0:
            mask[u < hrs_p] = self.STUCK_HRS
        if lrs_p > 0.0:
            mask[(u >= hrs_p) & (u < hrs_p + lrs_p)] = self.STUCK_LRS
        return mask

    def _init_fault_masks(self) -> None:
        for name, shape in self.param_shapes.items():
            self.fault_mask_pos[name] = self._sample_fault_tensor(shape)
            self.fault_mask_neg[name] = self._sample_fault_tensor(shape)

    def quantize_conductance(self, g: torch.Tensor) -> torch.Tensor:
        """Quantize ``g`` onto ``state_quantization.num_states`` discrete levels."""
        clipped = torch.clamp(g, min=self.g_min, max=self.g_max)
        if not self.config.state_quantization.enabled:
            return clipped
        n_states = self.config.state_quantization.num_states
        step = (self.g_max - self.g_min) / float(n_states - 1)
        levels = torch.round((clipped - self.g_min) / step)
        return torch.clamp(self.g_min + levels * step, min=self.g_min, max=self.g_max)

    def apply_stuck_at_faults(
        self,
        name: str,
        g_pos: torch.Tensor,
        g_neg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Enforce fixed stuck-at-HRS (G_min) and stuck-at-LRS (G_max) cells."""
        if not self.config.stuck_at_faults.enabled:
            return g_pos, g_neg

        gp = g_pos.clone()
        gn = g_neg.clone()
        m_pos = self.fault_mask_pos[name]
        m_neg = self.fault_mask_neg[name]

        gp[m_pos == self.STUCK_HRS] = self.g_min
        gp[m_pos == self.STUCK_LRS] = self.g_max
        gn[m_neg == self.STUCK_HRS] = self.g_min
        gn[m_neg == self.STUCK_LRS] = self.g_max
        return gp, gn

    def apply_c2c_variation(
        self,
        g_before: torch.Tensor,
        g_after: torch.Tensor,
        pulsed_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply cycle-to-cycle stochastic variation only on pulsed devices."""
        if not self.config.c2c_variability.enabled or not bool(torch.any(pulsed_mask)):
            return g_after

        scale = self.config.c2c_variability.scale
        if scale == 0.0:
            return torch.clamp(g_after, min=self.g_min, max=self.g_max)

        out = g_after.clone()
        target_dg = g_after[pulsed_mask] - g_before[pulsed_mask]
        dist = self.config.c2c_variability.distribution

        if dist == "gaussian":
            noise = torch.randn(
                target_dg.shape,
                generator=self._c2c_gen,
                device=target_dg.device,
                dtype=target_dg.dtype,
            )
        else:  # "uniform" in [-sqrt(3), +sqrt(3)] for unit-variance or [-1, 1] scaled
            noise = (
                2.0
                * torch.rand(
                    target_dg.shape,
                    generator=self._c2c_gen,
                    device=target_dg.device,
                    dtype=target_dg.dtype,
                )
                - 1.0
            )

        if self.config.c2c_variability.relative:
            perturbed = g_before[pulsed_mask] + target_dg * (1.0 + scale * noise)
        else:
            perturbed = g_after[pulsed_mask] + scale * noise

        out[pulsed_mask] = torch.clamp(perturbed, min=self.g_min, max=self.g_max)
        return out

    def apply_drift(
        self,
        g: torch.Tensor,
        time_s: float | None = None,
    ) -> torch.Tensor:
        """Apply power-law retention drift G(t) = clip(G0 * (t / t0)^(-nu), g_min, g_max)."""
        clipped = torch.clamp(g, min=self.g_min, max=self.g_max)
        if not self.config.drift.enabled:
            return clipped

        nu = self.config.drift.drift_exponent
        if nu == 0.0:
            return clipped

        t = self.elapsed_time_s if time_s is None else float(time_s)
        t0 = self.config.drift.t0_s
        if t < t0:
            raise ValueError(f"Drift time_s ({t}) must be >= t0_s ({t0}).")
        if t == t0:
            return clipped

        factor = (t / t0) ** (-nu)
        return torch.clamp(clipped * factor, min=self.g_min, max=self.g_max)

    def apply_d2d_to_conductances(
        self,
        name: str,
        g_pos: torch.Tensor,
        g_neg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply static (or configured resampled) D2D multiplicative variations."""
        if not self.config.d2d_variability.enabled:
            return g_pos, g_neg

        if self.config.d2d_variability.resample_each_step:
            s_pos = self._sample_d2d_tensor(g_pos.shape, dtype=g_pos.dtype)
            s_neg = self._sample_d2d_tensor(g_neg.shape, dtype=g_neg.dtype)
        else:
            s_pos = self.d2d_scale_pos[name].to(dtype=g_pos.dtype)
            s_neg = self.d2d_scale_neg[name].to(dtype=g_neg.dtype)

        gp = torch.clamp(g_pos * s_pos, min=self.g_min, max=self.g_max)
        gn = torch.clamp(g_neg * s_neg, min=self.g_min, max=self.g_max)
        return gp, gn

    def apply_read_noise(self, g: torch.Tensor) -> torch.Tensor:
        """Apply transient read noise for forward computation without mutating stored state."""
        clipped = torch.clamp(g, min=self.g_min, max=self.g_max)
        if not self.config.read_noise.enabled or self.config.read_noise.sigma == 0.0:
            return clipped

        noise = torch.randn(
            clipped.shape,
            generator=self._read_gen,
            device=clipped.device,
            dtype=clipped.dtype,
        )
        sigma = self.config.read_noise.sigma
        if self.config.read_noise.mode == "relative":
            noisy = clipped * (1.0 + sigma * noise)
        else:
            noisy = clipped + sigma * noise
        return torch.clamp(noisy, min=self.g_min, max=self.g_max)

    def advance_time(self, num_steps: int = 1) -> None:
        """Advance simulated retention time after programming steps."""
        if self.config.drift.enabled and self.config.drift.time_per_step_s > 0.0:
            self.elapsed_time_s += float(num_steps) * self.config.drift.time_per_step_s

    def compute_read_conductances(
        self,
        name: str,
        g_pos: torch.Tensor,
        g_neg: torch.Tensor,
        *,
        time_s: float | None = None,
        apply_read_noise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute temporary readout conductances (quantize -> D2D -> drift -> faults -> read noise).

        Read-time finite-state quantization operates purely on a temporary tensor view
        so accumulated sub-bin programming updates in ``g_pos`` / ``g_neg`` are never
        erased during training.
        """
        gp = self.quantize_conductance(g_pos)
        gn = self.quantize_conductance(g_neg)
        gp, gn = self.apply_d2d_to_conductances(name, gp, gn)
        gp = self.apply_drift(gp, time_s=time_s)
        gn = self.apply_drift(gn, time_s=time_s)
        gp, gn = self.apply_stuck_at_faults(name, gp, gn)
        if apply_read_noise:
            gp = self.apply_read_noise(gp)
            gn = self.apply_read_noise(gn)
            # Faulty cells remain pinned even on readout; keep read noise on healthy cells.
            gp, gn = self.apply_stuck_at_faults(name, gp, gn)
        return gp, gn

    def compute_quantization_metrics(
        self,
        g_pos_map: dict[str, torch.Tensor],
        g_neg_map: dict[str, torch.Tensor],
        mapper: DifferentialWeightMapper,
    ) -> dict[str, float]:
        """Measure conductance quantization error and resulting effective weight error."""
        sq_g_err = 0.0
        max_g_err = 0.0
        sq_w_err = 0.0
        max_w_err = 0.0
        n_cells = 0
        n_weights = 0

        for name, gp in g_pos_map.items():
            gn = g_neg_map[name]
            gp_q = self.quantize_conductance(gp)
            gn_q = self.quantize_conductance(gn)

            err_p = torch.abs(gp_q - gp)
            err_n = torch.abs(gn_q - gn)
            sq_g_err += float((err_p ** 2).sum().item() + (err_n ** 2).sum().item())
            max_g_err = max(max_g_err, float(err_p.max().item()), float(err_n.max().item()))
            n_cells += 2 * gp.numel()

            w_nom = mapper.conductance_to_weight(gp, gn)
            w_q = mapper.conductance_to_weight(gp_q, gn_q)
            err_w = torch.abs(w_q - w_nom)
            sq_w_err += float((err_w ** 2).sum().item())
            max_w_err = max(max_w_err, float(err_w.max().item()))
            n_weights += gp.numel()

        return {
            "quantization_rmse_uS": (sq_g_err / max(1, n_cells)) ** 0.5,
            "max_quantization_error_uS": max_g_err,
            "effective_weight_rmse": (sq_w_err / max(1, n_weights)) ** 0.5,
            "max_effective_weight_error": max_w_err,
        }

    def fault_statistics(self) -> dict[str, float]:
        """Return actual realized HRS/LRS fault counts and fractions across cells."""
        if not self.config.stuck_at_faults.enabled:
            return {
                "total_cells": 0.0,
                "stuck_hrs_count": 0.0,
                "stuck_lrs_count": 0.0,
                "stuck_hrs_fraction_realized": 0.0,
                "stuck_lrs_fraction_realized": 0.0,
            }
        total = 0
        hrs = 0
        lrs = 0
        for name in self.param_shapes:
            for m in (self.fault_mask_pos[name], self.fault_mask_neg[name]):
                total += m.numel()
                hrs += int((m == self.STUCK_HRS).sum().item())
                lrs += int((m == self.STUCK_LRS).sum().item())
        return {
            "total_cells": float(total),
            "stuck_hrs_count": float(hrs),
            "stuck_lrs_count": float(lrs),
            "stuck_hrs_fraction_realized": hrs / max(1, total),
            "stuck_lrs_fraction_realized": lrs / max(1, total),
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize fixed D2D scales, fault masks, elapsed drift time, and RNG states."""
        return {
            "elapsed_time_s": self.elapsed_time_s,
            "d2d_scale_pos": {k: v.detach().cpu() for k, v in self.d2d_scale_pos.items()},
            "d2d_scale_neg": {k: v.detach().cpu() for k, v in self.d2d_scale_neg.items()},
            "fault_mask_pos": {k: v.detach().cpu() for k, v in self.fault_mask_pos.items()},
            "fault_mask_neg": {k: v.detach().cpu() for k, v in self.fault_mask_neg.items()},
            "d2d_gen_state": self._d2d_gen.get_state().cpu(),
            "c2c_gen_state": self._c2c_gen.get_state().cpu(),
            "read_gen_state": self._read_gen.get_state().cpu(),
            "fault_gen_state": self._fault_gen.get_state().cpu(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore fixed D2D scales, fault masks, drift clock, and RNG states."""
        self.elapsed_time_s = float(state.get("elapsed_time_s", self.elapsed_time_s))
        for k, v in state.get("d2d_scale_pos", {}).items():
            self.d2d_scale_pos[k] = v.to(self.device)
        for k, v in state.get("d2d_scale_neg", {}).items():
            self.d2d_scale_neg[k] = v.to(self.device)
        for k, v in state.get("fault_mask_pos", {}).items():
            self.fault_mask_pos[k] = v.to(self.device)
        for k, v in state.get("fault_mask_neg", {}).items():
            self.fault_mask_neg[k] = v.to(self.device)

        if "d2d_gen_state" in state:
            self._d2d_gen.set_state(state["d2d_gen_state"].to("cpu"))
        if "c2c_gen_state" in state:
            self._c2c_gen.set_state(state["c2c_gen_state"].to("cpu"))
        if "read_gen_state" in state:
            self._read_gen.set_state(state["read_gen_state"].to("cpu"))
        if "fault_gen_state" in state:
            self._fault_gen.set_state(state["fault_gen_state"].to("cpu"))
