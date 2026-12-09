"""Regression tests verifying RRAM update math, pulse resolution, and bias handling."""

from __future__ import annotations

import unittest
from copy import deepcopy

import torch

from src.data import create_mnist_dataloaders_from_config
from src.device import (
    DifferentialWeightMapper,
    RRAMConductanceConfig,
    RRAMConductanceModel,
    WeightMappingConfig,
)
from src.models import build_cnn_from_config
from src.training import (
    PulseUpdateConfig,
    RRAMWeightUpdater,
    build_loss_function,
)
from src.utils import load_merged_configs, set_seed


class TestRRAMUpdateDiagnostics(unittest.TestCase):
    """Regression checks derived from the Module 6 update path audit."""

    def _build_device_and_mapper(
        self, w_max: float = 1.0
    ) -> tuple[RRAMConductanceModel, DifferentialWeightMapper]:
        cond_cfg = RRAMConductanceConfig(
            g_min=13.8783,
            g_max=325.3347,
            num_potentiation_pulses=50,
            num_depression_pulses=51,
            alpha_p=-0.7216,
            alpha_d=0.4280,
        )
        return (
            RRAMConductanceModel(cond_cfg),
            DifferentialWeightMapper(
                WeightMappingConfig.from_conductance_config(
                    cond_cfg, w_max=w_max, num_states=16
                )
            ),
        )

    def test_single_pulse_effective_weight_increment_matches_derivation(self) -> None:
        cond_model, mapper = self._build_device_and_mapper(w_max=1.0)
        gp0, gn0 = mapper.weight_to_conductance(torch.tensor([0.0]), quantize=False)
        gp1 = cond_model.step(gp0, "potentiation", 1.0)
        gn1 = cond_model.step(gn0, "depression", 1.0)
        dw = float(mapper.conductance_to_weight(gp1, gn1).item())
        # Linear estimate w_max * (1/50 + 1/51) = 0.039608; nonlinear midpoint is ~0.040835.
        self.assertAlmostEqual(dw, 0.040835, places=4)

    def test_continuous_pulse_mode_matches_ideal_sgd_step(self) -> None:
        cfg = load_merged_configs(
            [
                "configs/base.yaml",
                "configs/mnist.yaml",
                "configs/model_cnn.yaml",
                "configs/device_mos2.yaml",
                "configs/rram_train.yaml",
            ]
        )
        set_seed(42)
        loaders = create_mnist_dataloaders_from_config(config=cfg)
        bx, by = next(iter(loaders.train))
        criterion = build_loss_function("cross_entropy")

        set_seed(42)
        base = build_cnn_from_config(config=cfg)
        cond_model, mapper = self._build_device_and_mapper(w_max=1.0)

        # Ideal SGD model initialized identically to mapped continuous weights
        ideal_model = deepcopy(base)
        with torch.no_grad():
            for name, p in ideal_model.named_parameters():
                if not name.endswith(".bias"):
                    gp, gn = mapper.weight_to_conductance(p.data, quantize=False)
                    p.data.copy_(mapper.conductance_to_weight(gp, gn))

        rram_model = deepcopy(ideal_model)
        updater = RRAMWeightUpdater(
            rram_model,
            cond_model,
            mapper,
            PulseUpdateConfig(
                learning_rate=0.02,
                pulse_quantization="continuous",
                seed=42,
            ),
        )

        # One step on identical batch
        opt = torch.optim.SGD(ideal_model.parameters(), lr=0.02)
        opt.zero_grad()
        loss_ideal_before = float(criterion(ideal_model(bx), by).item())
        opt.zero_grad()
        criterion(ideal_model(bx), by).backward()
        opt.step()

        updater.zero_grad()
        loss_rram_before = float(criterion(rram_model(bx), by).item())
        updater.zero_grad()
        criterion(rram_model(bx), by).backward()
        diag = updater.step()

        with torch.no_grad():
            loss_ideal_after = float(criterion(ideal_model(bx), by).item())
            loss_rram_after = float(criterion(rram_model(bx), by).item())

        self.assertAlmostEqual(loss_ideal_before, loss_rram_before, places=6)
        self.assertLess(loss_rram_after, loss_rram_before)
        self.assertAlmostEqual(loss_ideal_after, loss_rram_after, places=3)
        self.assertGreater(diag.nonzero_pulse_fraction, 0.5)

    def test_round_zero_pulses_with_mapped_biases_preserves_loss(self) -> None:
        cfg = load_merged_configs(
            [
                "configs/base.yaml",
                "configs/mnist.yaml",
                "configs/model_cnn.yaml",
                "configs/device_mos2.yaml",
                "configs/rram_train.yaml",
            ]
        )
        set_seed(42)
        loaders = create_mnist_dataloaders_from_config(config=cfg)
        bx, by = next(iter(loaders.train))
        criterion = build_loss_function("cross_entropy")

        set_seed(42)
        model = build_cnn_from_config(config=cfg)
        cond_model, mapper = self._build_device_and_mapper(w_max=1.0)
        updater = RRAMWeightUpdater(
            model,
            cond_model,
            mapper,
            PulseUpdateConfig(
                learning_rate=0.02,
                pulse_quantization="round",
                map_biases=True,
                seed=42,
            ),
        )

        with torch.no_grad():
            l0 = float(criterion(model(bx), by).item())
        updater.zero_grad()
        criterion(model(bx), by).backward()
        diag = updater.step()
        with torch.no_grad():
            l1 = float(criterion(model(bx), by).item())

        self.assertEqual(diag.mean_pulses_applied, 0.0)
        self.assertEqual(diag.nonzero_pulse_fraction, 0.0)
        self.assertEqual(l0, l1)

    def test_scaled_pulse_regime_fires_pulses_and_reduces_loss(self) -> None:
        cfg = load_merged_configs(
            [
                "configs/base.yaml",
                "configs/mnist.yaml",
                "configs/model_cnn.yaml",
                "configs/device_mos2.yaml",
                "configs/rram_train.yaml",
            ]
        )
        set_seed(42)
        loaders = create_mnist_dataloaders_from_config(config=cfg)
        bx, by = next(iter(loaders.train))
        criterion = build_loss_function("cross_entropy")

        set_seed(42)
        model = build_cnn_from_config(config=cfg)
        cond_model, mapper = self._build_device_and_mapper(w_max=0.5)
        updater = RRAMWeightUpdater(
            model,
            cond_model,
            mapper,
            PulseUpdateConfig(
                learning_rate=1.0,
                pulse_quantization="stochastic",
                map_biases=False,
                seed=42,
            ),
        )

        with torch.no_grad():
            l0 = float(criterion(model(bx), by).item())

        nz_rates = []
        for _ in range(4):
            updater.zero_grad()
            criterion(model(bx), by).backward()
            diag = updater.step()
            nz_rates.append(diag.nonzero_pulse_fraction)

        with torch.no_grad():
            l_end = float(criterion(model(bx), by).item())

        self.assertGreater(max(nz_rates), 0.05)
        self.assertLess(l_end, l0)


if __name__ == "__main__":
    unittest.main()
