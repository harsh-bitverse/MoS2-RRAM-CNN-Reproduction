"""Unit and smoke tests for Module 7 RRAM nonidealities."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.nonidealities.run_nonidealities import run_nonidealities_suite
from src.device import (
    CycleVariabilityConfig,
    DeviceVariabilityConfig,
    DifferentialWeightMapper,
    DriftConfig,
    NonidealitiesConfig,
    ReadNoiseConfig,
    RRAMConductanceConfig,
    RRAMConductanceModel,
    RRAMNonidealityEngine,
    StateQuantizationConfig,
    StuckAtFaultConfig,
    WeightMappingConfig,
)
from src.models import MoS2BaselineCNN, MoS2CNNConfig
from src.training import (
    PulseUpdateConfig,
    RRAMWeightUpdater,
    build_loss_function,
    evaluate_rram_model,
    load_rram_checkpoint,
    save_rram_checkpoint,
    train_one_epoch_rram,
)
from src.utils import set_seed


def _base_device_and_mapper() -> tuple[RRAMConductanceModel, DifferentialWeightMapper]:
    cfg = RRAMConductanceConfig(
        g_min=13.8783,
        g_max=325.3347,
        num_potentiation_pulses=50,
        num_depression_pulses=51,
        alpha_p=-0.7216,
        alpha_d=0.4280,
    )
    return (
        RRAMConductanceModel(cfg),
        DifferentialWeightMapper(
            WeightMappingConfig.from_conductance_config(cfg, w_max=1.0, num_states=16)
        ),
    )


class TestIndividualNonidealities(unittest.TestCase):
    """Test each nonideality mechanism independently and verify disabled neutrality."""

    def test_disabled_nonidealities_match_module6_exactly(self) -> None:
        set_seed(42)
        m1 = MoS2BaselineCNN(MoS2CNNConfig())
        m2 = deepcopy(m1)
        cond, mapper = _base_device_and_mapper()
        pc = PulseUpdateConfig(learning_rate=0.5, pulse_quantization="stochastic", seed=42)

        u_none = RRAMWeightUpdater(m1, cond, mapper, pc, nonidealities=None)
        u_off = RRAMWeightUpdater(
            m2, cond, mapper, pc, nonidealities=NonidealitiesConfig()
        )

        x = torch.randn(8, 1, 14, 14)
        y = torch.arange(8) % 10
        loss_fn = build_loss_function("cross_entropy")

        for m, u in ((m1, u_none), (m2, u_off)):
            u.zero_grad()
            loss_fn(m(x), y).backward()
            u.step()

        for k in u_none.mapped_param_names:
            self.assertTrue(torch.equal(u_none.g_pos[k], u_off.g_pos[k]))
            self.assertTrue(torch.equal(u_none.g_neg[k], u_off.g_neg[k]))

    def test_finite_state_quantization_and_error_metrics(self) -> None:
        cond, mapper = _base_device_and_mapper()
        nonid = NonidealitiesConfig(
            state_quantization=StateQuantizationConfig(enabled=True, num_states=16)
        )
        m = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            m.weight.fill_(0.05)  # Intermediate weight between discrete 16-state levels
        u = RRAMWeightUpdater(
            m,
            cond,
            mapper,
            PulseUpdateConfig(learning_rate=0.5, pulse_quantization="round"),
            nonidealities=nonid,
        )
        # 1. Read-time forward weights are quantized onto the 16 discrete conductance levels,
        #    while stored conductances retain unquantized continuous target values.
        gp_view, gn_view = u.nonideality_engine.compute_read_conductances(
            "weight", u.g_pos["weight"], u.g_neg["weight"], apply_read_noise=False
        )
        step = (cond.config.g_max - cond.config.g_min) / 15.0
        levels = torch.round((gp_view - cond.config.g_min) / step)
        expected = cond.config.g_min + levels * step
        self.assertTrue(torch.allclose(gp_view, expected, atol=1e-5))
        self.assertFalse(torch.allclose(u.g_pos["weight"], expected, atol=1e-4))
        self.assertTrue(
            torch.allclose(
                m.weight.data,
                mapper.conductance_to_weight(gp_view, gn_view),
                atol=1e-6,
            )
        )

        # 2. Quantization error diagnostics reflect non-zero gap between stored and 16-state read
        diags = u.collect_nonideality_diagnostics()
        self.assertGreater(diags["quantization_rmse_uS"], 0.0)
        self.assertGreater(diags["effective_weight_rmse"], 0.0)

        # 3. A single sub-bin pulse changes stored conductance and repeated pulses accumulate
        gp_before = u.g_pos["weight"].clone()
        gn_before = u.g_neg["weight"].clone()
        single_step = u.conductance_model.step(gp_before, "potentiation", 1.0) - gp_before
        self.assertLess(float(single_step.abs().max().item()), 0.5 * step)

        # Force exactly 1 pulse via gradient sized for n_cont ~= 1.0
        avg_dg = cond.config.dynamic_range * 0.5 * ((1.0 / 50.0) + (1.0 / 51.0))
        grad_one_pulse = -(2.0 * avg_dg) / (mapper.config.gamma * u.config.learning_rate)
        m.weight.grad = torch.full_like(m.weight, grad_one_pulse)
        u.step()
        delta_1 = u.g_pos["weight"] - gp_before
        self.assertTrue(bool(torch.all(delta_1 > 0.0)))
        self.assertTrue(bool(torch.all(u.g_neg["weight"] < gn_before)))

        m.weight.grad = torch.full_like(m.weight, grad_one_pulse)
        u.step()
        delta_2 = u.g_pos["weight"] - gp_before
        self.assertTrue(bool(torch.all(delta_2 > delta_1)))

        # 4. Reading with prepare_forward_weights must not mutate stored conductances
        stored_gp_after = u.g_pos["weight"].clone()
        stored_gn_after = u.g_neg["weight"].clone()
        u.prepare_forward_weights(apply_read_noise=False)
        self.assertTrue(torch.equal(u.g_pos["weight"], stored_gp_after))
        self.assertTrue(torch.equal(u.g_neg["weight"], stored_gn_after))

    def test_d2d_variability_fixed_after_init_and_reproducible(self) -> None:
        cond, mapper = _base_device_and_mapper()
        cfg = NonidealitiesConfig(
            d2d_variability=DeviceVariabilityConfig(
                enabled=True, model="gaussian", sigma_over_mu=0.35, seed=101
            )
        )
        m1 = nn.Linear(6, 4, bias=False)
        m2 = deepcopy(m1)
        u1 = RRAMWeightUpdater(m1, cond, mapper, PulseUpdateConfig(seed=42), nonidealities=cfg)
        u2 = RRAMWeightUpdater(m2, cond, mapper, PulseUpdateConfig(seed=42), nonidealities=cfg)

        s1 = u1.nonideality_engine.d2d_scale_pos["weight"]
        s2 = u2.nonideality_engine.d2d_scale_pos["weight"]
        self.assertTrue(torch.equal(s1, s2))
        self.assertGreater(float(s1.std().item()), 0.05)

        # Remains fixed across programming steps when resample_each_step=False
        s1_before = s1.clone()
        u1.prepare_forward_weights(apply_read_noise=False)
        m1.weight.grad = torch.ones_like(m1.weight)
        u1.step()
        self.assertTrue(torch.equal(s1_before, u1.nonideality_engine.d2d_scale_pos["weight"]))

    def test_c2c_variability_applies_only_to_pulsed_cells(self) -> None:
        cond, mapper = _base_device_and_mapper()
        nonid = NonidealitiesConfig(
            c2c_variability=CycleVariabilityConfig(
                enabled=True, distribution="gaussian", scale=0.1, relative=True, seed=202
            )
        )
        m = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            m.weight.zero_()
        u = RRAMWeightUpdater(
            m,
            cond,
            mapper,
            PulseUpdateConfig(learning_rate=1.0, pulse_quantization="round", seed=42),
            nonidealities=nonid,
        )
        gp_before = u.g_pos["weight"].clone()
        # Index 0 gets zero gradient (0 pulses) -> must stay identical; index 1 gets pulsed
        m.weight.grad = torch.tensor([[0.0, -1.0]])
        u.step()
        self.assertEqual(float(u.g_pos["weight"][0, 0]), float(gp_before[0, 0]))
        self.assertGreater(float(u.g_pos["weight"][0, 1]), float(gp_before[0, 1]))
        self.assertGreaterEqual(float(u.g_pos["weight"].min()), cond.config.g_min)
        self.assertLessEqual(float(u.g_pos["weight"].max()), cond.config.g_max)

    def test_read_noise_does_not_mutate_stored_conductance_and_zero_noise_matches(self) -> None:
        cond, mapper = _base_device_and_mapper()
        m_zero = nn.Linear(4, 3, bias=False)
        m_noisy = deepcopy(m_zero)

        u_zero = RRAMWeightUpdater(
            m_zero,
            cond,
            mapper,
            PulseUpdateConfig(),
            nonidealities=NonidealitiesConfig(
                read_noise=ReadNoiseConfig(enabled=True, mode="relative", sigma=0.0)
            ),
        )
        u_noisy = RRAMWeightUpdater(
            m_noisy,
            cond,
            mapper,
            PulseUpdateConfig(),
            nonidealities=NonidealitiesConfig(
                read_noise=ReadNoiseConfig(enabled=True, mode="relative", sigma=0.05, seed=303)
            ),
        )

        stored_gp = u_noisy.g_pos["weight"].clone()
        stored_gn = u_noisy.g_neg["weight"].clone()
        w_clean = m_noisy.weight.data.clone()

        u_zero.prepare_forward_weights(apply_read_noise=True)
        self.assertTrue(torch.allclose(m_zero.weight.data, w_clean))

        u_noisy.prepare_forward_weights(apply_read_noise=True)
        # Forward weights changed by read noise, but stored conductances stayed untouched
        self.assertFalse(torch.allclose(m_noisy.weight.data, w_clean))
        self.assertTrue(torch.equal(u_noisy.g_pos["weight"], stored_gp))
        self.assertTrue(torch.equal(u_noisy.g_neg["weight"], stored_gn))

    def test_conductance_drift_zero_equivalence_and_monotonicity(self) -> None:
        cond, _ = _base_device_and_mapper()
        g0 = torch.tensor([50.0, 150.0, 300.0])

        # Disabled / zero-exponent drift is an identity transform
        eng_zero = RRAMNonidealityEngine(
            NonidealitiesConfig(drift=DriftConfig(enabled=True, drift_exponent=0.0, t0_s=1.0)),
            cond.config.g_min,
            cond.config.g_max,
            torch.device("cpu"),
            {"w": g0.shape},
        )
        self.assertTrue(torch.equal(eng_zero.apply_drift(g0, time_s=1000.0), g0))

        # Positive exponent decays monotonically with elapsed time and respects g_min
        eng_pos = RRAMNonidealityEngine(
            NonidealitiesConfig(drift=DriftConfig(enabled=True, drift_exponent=0.05, t0_s=1.0)),
            cond.config.g_min,
            cond.config.g_max,
            torch.device("cpu"),
            {"w": g0.shape},
        )
        g_t1 = eng_pos.apply_drift(g0, time_s=1.0)
        g_t10 = eng_pos.apply_drift(g0, time_s=10.0)
        g_t1000 = eng_pos.apply_drift(g0, time_s=1000.0)
        self.assertTrue(torch.equal(g_t1, g0))
        self.assertTrue(bool(torch.all(g_t10 <= g_t1)))
        self.assertTrue(bool(torch.all(g_t1000 <= g_t10)))
        self.assertGreaterEqual(float(g_t1000.min()), cond.config.g_min)

    def test_stuck_at_faults_fixed_and_validated(self) -> None:
        with self.assertRaises(ValueError):
            StuckAtFaultConfig(enabled=True, stuck_hrs_fraction=0.6, stuck_lrs_fraction=0.5)

        cond, mapper = _base_device_and_mapper()
        nonid = NonidealitiesConfig(
            stuck_at_faults=StuckAtFaultConfig(
                enabled=True, stuck_hrs_fraction=0.2, stuck_lrs_fraction=0.2, seed=404
            )
        )
        m = nn.Linear(10, 10, bias=False)
        u = RRAMWeightUpdater(
            m,
            cond,
            mapper,
            PulseUpdateConfig(learning_rate=1.0, pulse_quantization="round"),
            nonidealities=nonid,
        )

        mask_p = u.nonideality_engine.fault_mask_pos["weight"]
        hrs_idx = mask_p == RRAMNonidealityEngine.STUCK_HRS
        lrs_idx = mask_p == RRAMNonidealityEngine.STUCK_LRS
        self.assertTrue(bool(torch.any(hrs_idx)))
        self.assertTrue(bool(torch.any(lrs_idx)))

        # Apply aggressive gradients: faulty cells must stay pinned to G_min / G_max
        m.weight.grad = torch.ones_like(m.weight) * 5.0
        u.step()
        m.weight.grad = -torch.ones_like(m.weight) * 5.0
        u.step()

        self.assertTrue(torch.allclose(u.g_pos["weight"][hrs_idx], torch.tensor(cond.config.g_min)))
        self.assertTrue(torch.allclose(u.g_pos["weight"][lrs_idx], torch.tensor(cond.config.g_max)))


class TestCombinedNonidealitiesAndRunner(unittest.TestCase):
    """Verify combined mechanism interactions, checkpoints, and smoke suite runner."""

    def test_combined_nonidealities_bounds_reproducibility_and_checkpoint(self) -> None:
        cond, mapper = _base_device_and_mapper()
        combined_cfg = NonidealitiesConfig(
            state_quantization=StateQuantizationConfig(enabled=True, num_states=16),
            d2d_variability=DeviceVariabilityConfig(enabled=True, sigma_over_mu=0.35, seed=101),
            c2c_variability=CycleVariabilityConfig(enabled=True, scale=0.05, seed=202),
            read_noise=ReadNoiseConfig(enabled=True, mode="relative", sigma=0.02, seed=303),
            drift=DriftConfig(enabled=True, drift_exponent=0.02, t0_s=1.0, time_per_step_s=5.0),
            stuck_at_faults=StuckAtFaultConfig(
                enabled=True, stuck_hrs_fraction=0.05, stuck_lrs_fraction=0.05, seed=404
            ),
        )

        def _run_two_batches() -> tuple[RRAMWeightUpdater, float]:
            set_seed(42)
            model = MoS2BaselineCNN(MoS2CNNConfig())
            updater = RRAMWeightUpdater(
                model,
                cond,
                mapper,
                PulseUpdateConfig(learning_rate=0.5, pulse_quantization="stochastic", seed=42),
                nonidealities=combined_cfg,
            )
            gen = torch.Generator().manual_seed(9)
            loader = DataLoader(
                TensorDataset(torch.rand(16, 1, 14, 14, generator=gen), torch.arange(16) % 10),
                batch_size=8,
            )
            crit = build_loss_function("cross_entropy")
            loss, _, _ = train_one_epoch_rram(model, loader, crit, updater, torch.device("cpu"))
            return updater, loss

        u1, loss1 = _run_two_batches()
        u2, loss2 = _run_two_batches()
        self.assertAlmostEqual(loss1, loss2, places=6)
        for k in u1.mapped_param_names:
            self.assertTrue(torch.equal(u1.g_pos[k], u2.g_pos[k]))
            self.assertTrue(torch.equal(u1.g_neg[k], u2.g_neg[k]))
            self.assertGreaterEqual(float(u1.g_pos[k].min()), cond.config.g_min - 1e-5)
            self.assertLessEqual(float(u1.g_pos[k].max()), cond.config.g_max + 1e-4)

        # Checkpoint roundtrip preserves D2D scales, fault masks, and drift clock
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "nonid.pt"
            save_rram_checkpoint(
                ckpt_path,
                model=u1.model,
                updater=u1,
                epoch=1,
                history={"epoch": [1.0]},
                config={},
                seed=42,
            )
            fresh_model = MoS2BaselineCNN(MoS2CNNConfig())
            fresh_updater = RRAMWeightUpdater(
                fresh_model,
                cond,
                mapper,
                PulseUpdateConfig(learning_rate=0.5, pulse_quantization="stochastic", seed=42),
                nonidealities=combined_cfg,
            )
            load_rram_checkpoint(ckpt_path, fresh_model, fresh_updater)
            self.assertEqual(
                fresh_updater.nonideality_engine.elapsed_time_s,
                u1.nonideality_engine.elapsed_time_s,
            )
            self.assertTrue(
                torch.equal(
                    fresh_updater.nonideality_engine.fault_mask_pos["fc1.weight"],
                    u1.nonideality_engine.fault_mask_pos["fc1.weight"],
                )
            )
            # Isolated evaluation helper executes cleanly
            ev_loader = DataLoader(
                TensorDataset(torch.rand(8, 1, 14, 14), torch.arange(8) % 10),
                batch_size=4,
            )
            ev = evaluate_rram_model(
                fresh_model,
                ev_loader,
                build_loss_function("cross_entropy"),
                fresh_updater,
                torch.device("cpu"),
            )
            self.assertEqual(ev.num_samples, 8)

    def test_nonidealities_runner_smoke_temp_dir(self) -> None:
        run_name = "unit_nonid_smoke"
        scenarios = ["ideal_rram_reference", "finite_states_16", "d2d_variability_si_0_35"]
        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_nonidealities_suite(
                scenarios=scenarios,
                overrides={
                    "experiment": {"run_name": run_name, "mode": "smoke_test"},
                    "training": {
                        "epochs": 1,
                        "subset_train_samples": 64,
                        "subset_val_samples": 32,
                        "subset_test_samples": 32,
                    },
                },
                output_root=Path(tmpdir),
            )
            try:
                self.assertTrue(out["summary_json"].is_file())
                self.assertTrue(out["summary_csv"].is_file())
                self.assertTrue(out["comparison_plot"].is_file())
                payload = json.loads(out["summary_json"].read_text(encoding="utf-8"))
                self.assertEqual([r["scenario"] for r in payload], scenarios)
            finally:
                for sc in scenarios:
                    logger = logging.getLogger(f"nonidealities.{run_name}.{sc}")
                    for handler in list(logger.handlers):
                        handler.close()
                        logger.removeHandler(handler)


if __name__ == "__main__":
    unittest.main()
