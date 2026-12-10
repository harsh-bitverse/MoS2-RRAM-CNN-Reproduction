"""Phase B regression tests: canonical configs, quantization, seeds, resume, provenance."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.baseline.run_baseline import (
    DEFAULT_CONFIG_CHAIN,
    run_baseline_experiment,
)
from experiments.nonidealities.run_nonidealities import (
    DEFAULT_NONIDEALITIES_CONFIG_CHAIN,
    run_nonidealities_suite,
)
from experiments.rram.calibrate_pulse_resolution import calibrate_from_config
from experiments.rram.run_rram import DEFAULT_RRAM_CONFIG_CHAIN, run_rram_experiment
from src.data import (
    MNISTPreprocessor,
    compute_input_quantization_error,
    create_mnist_dataloaders_from_config,
)
from src.device import (
    C2C_SEED_OFFSET,
    D2D_SEED_OFFSET,
    READ_NOISE_SEED_OFFSET,
    STUCK_AT_SEED_OFFSET,
    DifferentialWeightMapper,
    NonidealitiesConfig,
    RRAMConductanceConfig,
    RRAMConductanceModel,
    WeightMappingConfig,
)
from src.models import MoS2BaselineCNN, MoS2CNNConfig, build_cnn_from_config
from src.training import (
    PulseUpdateConfig,
    RRAMWeightUpdater,
    build_loss_function,
    build_optimizer,
    fit,
    fit_rram,
)
from src.utils import PROJECT_ROOT, load_merged_configs, set_seed


class TestCanonicalArchitectureAndSplits(unittest.TestCase):
    """Verify canonical 14/28 configs, flatten dims (80 vs 605), and 50k/10k/10k split."""

    def test_canonical_configs_shapes_and_exact_50k_split(self) -> None:
        cases = (
            ("configs/canonical_baseline_14.yaml", DEFAULT_CONFIG_CHAIN, (1, 14, 14), 80, 2990),
            ("configs/canonical_baseline_28.yaml", DEFAULT_CONFIG_CHAIN, (1, 28, 28), 605, 18740),
            ("configs/canonical_rram_14_continuous.yaml", DEFAULT_RRAM_CONFIG_CHAIN, (1, 14, 14), 80, 2990),
            ("configs/canonical_rram_14_discrete.yaml", DEFAULT_RRAM_CONFIG_CHAIN, (1, 14, 14), 80, 2990),
            ("configs/canonical_rram_28_continuous.yaml", DEFAULT_RRAM_CONFIG_CHAIN, (1, 28, 28), 605, 18740),
            ("configs/canonical_rram_28_discrete.yaml", DEFAULT_RRAM_CONFIG_CHAIN, (1, 28, 28), 605, 18740),
        )
        for rel_path, chain, expected_hw, expected_flat, expected_params in cases:
            paths = [*chain[:-1], PROJECT_ROOT / rel_path]
            cfg = load_merged_configs(paths)
            model = build_cnn_from_config(config=cfg)
            self.assertEqual(model.flatten_dim, expected_flat, msg=rel_path)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected_params, msg=rel_path)

            x = torch.zeros((2, *expected_hw), dtype=torch.float32)
            out = model(x)
            self.assertEqual(tuple(out.shape), (2, 10), msg=rel_path)

        # Verify canonical 50,000 / 10,000 / 10,000 split on configs/canonical_baseline_28.yaml
        cfg_28 = load_merged_configs(
            [*DEFAULT_CONFIG_CHAIN[:-1], PROJECT_ROOT / "configs/canonical_baseline_28.yaml"]
        )
        loaders = create_mnist_dataloaders_from_config(config=cfg_28)
        self.assertEqual(len(loaders.train.dataset), 50000)
        self.assertEqual(len(loaders.val.dataset), 10000)
        self.assertEqual(len(loaders.test.dataset), 10000)
        self.assertEqual(len(set(loaders.train_indices).intersection(loaders.val_indices)), 0)


class TestInputAndKernelQuantization(unittest.TestCase):
    """Verify configurable 3-bit input and 4-bit kernel quantization vs 16-state cells."""

    def test_3bit_input_quantization_disabled_by_default_and_rmse(self) -> None:
        raw = np.linspace(0, 255, 28 * 28, dtype=np.uint8).reshape(28, 28)
        pre_cont = MNISTPreprocessor(image_size=14, normalization="zero_one")
        self.assertIsNone(pre_cont.input_quantization_bits)
        t_cont = pre_cont(raw)

        pre_3bit = MNISTPreprocessor(
            image_size=14, normalization="zero_one", input_quantization_bits=3
        )
        t_3bit = pre_3bit(raw)
        unique_scaled = torch.unique(torch.round(t_3bit * 7.0))
        self.assertLessEqual(len(unique_scaled), 8)
        self.assertGreaterEqual(float(t_3bit.min()), 0.0)
        self.assertLessEqual(float(t_3bit.max()), 1.0)

        err = compute_input_quantization_error(t_cont, t_3bit)
        reported = pre_3bit.measure_quantization_error(raw)
        self.assertAlmostEqual(err["input_quantization_rmse"], reported["input_quantization_rmse"], places=6)
        self.assertGreater(err["input_quantization_rmse"], 0.0)

    def test_4bit_kernel_quantization_distinct_from_16_conductance_states(self) -> None:
        cond_cfg = RRAMConductanceConfig(
            g_min=13.8783,
            g_max=325.3347,
            num_potentiation_pulses=50,
            num_depression_pulses=51,
            alpha_p=-0.7216,
            alpha_d=0.4280,
        )
        # 4-bit symmetric weight quantization disabled by default
        mapper_default = DifferentialWeightMapper(
            WeightMappingConfig.from_conductance_config(cond_cfg, w_max=0.5, num_states=16)
        )
        self.assertIsNone(mapper_default.config.kernel_quantization_bits)

        # 4-bit kernel weight quantization ([-7..+7]/7 * w_max = 15 symmetric zero-preserving levels)
        mapper_4bit = DifferentialWeightMapper(
            WeightMappingConfig.from_conductance_config(
                cond_cfg, w_max=0.5, num_states=16, kernel_quantization_bits=4
            )
        )
        w = torch.linspace(-0.5, 0.5, 101)
        gp, gn = mapper_4bit.weight_to_conductance(w, quantize=False)
        w_q = mapper_4bit.conductance_to_weight(gp, gn, apply_kernel_quantization=True)
        unique_levels = torch.unique(torch.round((w_q / 0.5) * 7.0))
        self.assertEqual(len(unique_levels), 15)

        # Compare against 16 physical conductance states (31 differential weight combinations)
        gp_16 = mapper_4bit.quantize_conductance(gp)
        gn_16 = mapper_4bit.quantize_conductance(gn)
        w_16 = mapper_4bit.conductance_to_weight(gp_16, gn_16, apply_kernel_quantization=False)
        self.assertGreater(len(torch.unique(torch.round(w_16 * 1e4))), 15)

        k_metrics = mapper_4bit.compute_kernel_quantization_metrics(w)
        self.assertGreater(k_metrics["kernel_quantization_rmse"], 0.0)


class TestNonidealitySeedDerivation(unittest.TestCase):
    """Verify deterministic mechanism seeds from experiment seed without scenario override bug."""

    def test_mechanism_seed_offsets_and_explicit_override_precedence(self) -> None:
        cfg_file = load_merged_configs(DEFAULT_NONIDEALITIES_CONFIG_CHAIN)
        sc_block = cfg_file["scenarios"]["combined_nonidealities_exploratory"]["nonidealities"]

        n42_a = NonidealitiesConfig.from_dict(sc_block, experiment_seed=42)
        n42_b = NonidealitiesConfig.from_dict(sc_block, experiment_seed=42)
        n43 = NonidealitiesConfig.from_dict(sc_block, experiment_seed=43)

        self.assertEqual(n42_a, n42_b)
        self.assertEqual(n42_a.d2d_variability.seed, 42 + D2D_SEED_OFFSET)
        self.assertEqual(n42_a.c2c_variability.seed, 42 + C2C_SEED_OFFSET)
        self.assertEqual(n42_a.read_noise.seed, 42 + READ_NOISE_SEED_OFFSET)
        self.assertEqual(n42_a.stuck_at_faults.seed, 42 + STUCK_AT_SEED_OFFSET)
        self.assertEqual(len({
            n42_a.d2d_variability.seed,
            n42_a.c2c_variability.seed,
            n42_a.read_noise.seed,
            n42_a.stuck_at_faults.seed,
        }), 4)
        self.assertNotEqual(n42_a.d2d_variability.seed, n43.d2d_variability.seed)

        # Explicit user override takes documented precedence
        override_block = {**sc_block, "d2d_variability": {**sc_block["d2d_variability"], "seed": 999}}
        n_override = NonidealitiesConfig.from_dict(override_block, experiment_seed=42)
        self.assertEqual(n_override.d2d_variability.seed, 999)
        self.assertEqual(n_override.c2c_variability.seed, 42 + C2C_SEED_OFFSET)

    def test_runner_produces_distinct_realizations_across_seeds_and_reproduces_same_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            common = {
                "experiment": {"mode": "smoke_test"},
                "training": {
                    "epochs": 1,
                    "subset_train_samples": 32,
                    "subset_val_samples": 16,
                    "subset_test_samples": 16,
                },
            }
            r42a = run_nonidealities_suite(
                scenarios=["combined_nonidealities_exploratory"],
                overrides={**common, "runtime": {"seed": 42, "device": "cpu"}, "experiment": {"run_name": "s42a", "mode": "smoke_test"}},
                output_root=root,
            )
            r42b = run_nonidealities_suite(
                scenarios=["combined_nonidealities_exploratory"],
                overrides={**common, "runtime": {"seed": 42, "device": "cpu"}, "experiment": {"run_name": "s42b", "mode": "smoke_test"}},
                output_root=root,
            )
            r43 = run_nonidealities_suite(
                scenarios=["combined_nonidealities_exploratory"],
                overrides={**common, "runtime": {"seed": 43, "device": "cpu"}, "experiment": {"run_name": "s43", "mode": "smoke_test"}},
                output_root=root,
            )
            try:
                rec42a = r42a["results"][0]
                rec42b = r42b["results"][0]
                rec43 = r43["results"][0]
                self.assertEqual(rec42a["nonidealities_config"], rec42b["nonidealities_config"])
                self.assertAlmostEqual(rec42a["final_train_loss"], rec42b["final_train_loss"], places=6)
                self.assertNotEqual(
                    rec42a["nonidealities_config"]["d2d_variability"]["seed"],
                    rec43["nonidealities_config"]["d2d_variability"]["seed"],
                )
                self.assertNotEqual(
                    rec42a["diagnostics"]["stuck_hrs_count"],
                    rec43["diagnostics"]["stuck_hrs_count"],
                )
            finally:
                for rn in ("s42a", "s42b", "s43"):
                    lg = logging.getLogger(f"nonidealities.{rn}.combined_nonidealities_exploratory")
                    for h in list(lg.handlers):
                        h.close()
                        lg.removeHandler(h)


class TestCheckpointResumeExactEquivalence(unittest.TestCase):
    """Compare uninterrupted 2-epoch training vs 1+1 resumed training for baseline and RRAM."""

    @staticmethod
    def _make_loader(data_seed: int, shuffle_seed: int | None = None) -> tuple[DataLoader, DataLoader]:
        gen = torch.Generator().manual_seed(data_seed)
        x = torch.rand(24, 1, 14, 14, generator=gen)
        y = torch.arange(24) % 10
        shuf_gen = torch.Generator().manual_seed(data_seed if shuffle_seed is None else shuffle_seed)
        train_loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True, generator=shuf_gen)
        val_loader = DataLoader(TensorDataset(x[:8], y[:8]), batch_size=8, shuffle=False)
        return train_loader, val_loader

    def test_baseline_uninterrupted_vs_resumed_exact_match(self) -> None:
        set_seed(11)
        tr_full, va_full = self._make_loader(11)
        m_full = MoS2BaselineCNN(MoS2CNNConfig())
        res_full = fit(
            m_full, tr_full, va_full, build_loss_function("cross_entropy"),
            build_optimizer(m_full, "adam", 1e-3), torch.device("cpu"),
            epochs=2, config={}, seed=11,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            set_seed(11)
            tr_a, va_a = self._make_loader(11)
            m_a = MoS2BaselineCNN(MoS2CNNConfig())
            opt_a = build_optimizer(m_a, "adam", 1e-3)
            fit(
                m_a, tr_a, va_a, build_loss_function("cross_entropy"), opt_a,
                torch.device("cpu"), epochs=1, config={}, seed=11, checkpoint_dir=ckpt_dir,
            )

            # Mutate global + DataLoader RNG before resume to prove checkpoint restores RNG states
            _ = torch.rand(17)
            np.random.rand(13)
            tr_b, va_b = self._make_loader(data_seed=11, shuffle_seed=999)
            m_b = MoS2BaselineCNN(MoS2CNNConfig())
            opt_b = build_optimizer(m_b, "adam", 1e-3)
            res_resumed = fit(
                m_b, tr_b, va_b, build_loss_function("cross_entropy"), opt_b,
                torch.device("cpu"), epochs=2, config={}, seed=11,
                checkpoint_dir=ckpt_dir, resume_from=ckpt_dir / "last.pt",
            )

        self.assertEqual(res_full.history["train_loss"], res_resumed.history["train_loss"])
        for p1, p2 in zip(m_full.parameters(), m_b.parameters()):
            self.assertTrue(torch.equal(p1, p2))

    def test_rram_nonideality_uninterrupted_vs_resumed_exact_match(self) -> None:
        cond = RRAMConductanceModel(
            RRAMConductanceConfig(13.8783, 325.3347, 50, 51, -0.7216, 0.4280)
        )
        mapper = DifferentialWeightMapper(
            WeightMappingConfig.from_conductance_config(cond.config, w_max=0.5, num_states=16)
        )
        nonid = NonidealitiesConfig.from_dict(
            {
                "state_quantization": {"enabled": True, "num_states": 16},
                "d2d_variability": {"enabled": True, "sigma_over_mu": 0.35},
                "c2c_variability": {"enabled": True, "scale": 0.05},
                "read_noise": {"enabled": True, "sigma": 0.02},
                "drift": {"enabled": True, "drift_exponent": 0.02, "t0_s": 1.0, "time_per_step_s": 5.0},
                "stuck_at_faults": {"enabled": True, "stuck_hrs_fraction": 0.05, "stuck_lrs_fraction": 0.05},
            },
            experiment_seed=19,
        )

        set_seed(19)
        tr_full, va_full = self._make_loader(19)
        m_full = MoS2BaselineCNN(MoS2CNNConfig())
        u_full = RRAMWeightUpdater(
            m_full, cond, mapper, PulseUpdateConfig(learning_rate=0.5, seed=19), nonidealities=nonid
        )
        res_full = fit_rram(
            m_full, tr_full, va_full, build_loss_function("cross_entropy"), u_full,
            torch.device("cpu"), epochs=2, config={}, seed=19,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            set_seed(19)
            tr_a, va_a = self._make_loader(19)
            m_a = MoS2BaselineCNN(MoS2CNNConfig())
            u_a = RRAMWeightUpdater(
                m_a, cond, mapper, PulseUpdateConfig(learning_rate=0.5, seed=19), nonidealities=nonid
            )
            fit_rram(
                m_a, tr_a, va_a, build_loss_function("cross_entropy"), u_a,
                torch.device("cpu"), epochs=1, config={}, seed=19, checkpoint_dir=ckpt_dir,
            )

            _ = torch.rand(25)
            tr_b, va_b = self._make_loader(data_seed=19, shuffle_seed=888)
            m_b = MoS2BaselineCNN(MoS2CNNConfig())
            u_b = RRAMWeightUpdater(
                m_b, cond, mapper, PulseUpdateConfig(learning_rate=0.5, seed=19), nonidealities=nonid
            )
            res_resumed = fit_rram(
                m_b, tr_b, va_b, build_loss_function("cross_entropy"), u_b,
                torch.device("cpu"), epochs=2, config={}, seed=19,
                checkpoint_dir=ckpt_dir, resume_from=ckpt_dir / "last.pt",
            )

        self.assertEqual(res_full.history["train_loss"], res_resumed.history["train_loss"])
        for k in u_full.mapped_param_names:
            self.assertTrue(torch.equal(u_full.g_pos[k], u_b.g_pos[k]))
            self.assertTrue(torch.equal(u_full.g_neg[k], u_b.g_neg[k]))
        self.assertEqual(
            u_full.nonideality_engine.elapsed_time_s,
            u_b.nonideality_engine.elapsed_time_s,
        )


class TestProvenanceAndCalibrationDiagnostic(unittest.TestCase):
    """Verify machine-readable provenance metadata and pulse calibration diagnostic."""

    def test_baseline_and_rram_metadata_provenance_and_diagnostic(self) -> None:
        diag = calibrate_from_config(PROJECT_ROOT / "configs/canonical_rram_28_discrete.yaml", seed=42)
        self.assertEqual(diag["flatten_dim"], 605)
        self.assertGreater(diag["stochastic_or_quantized_pulse_activity"]["fraction_synapses_updated"], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            b_res = run_baseline_experiment(
                config_path=PROJECT_ROOT / "configs/canonical_baseline_14.yaml",
                overrides={
                    "experiment": {"run_name": "prov_b14", "mode": "smoke_test"},
                    "training": {"epochs": 1, "subset_train_samples": 32, "subset_val_samples": 16, "subset_test_samples": 16},
                    "runtime": {"device": "cpu"},
                },
                output_root=root,
            )
            r_res = run_rram_experiment(
                config_path=PROJECT_ROOT / "configs/canonical_rram_28_discrete.yaml",
                overrides={
                    "experiment": {"run_name": "prov_r28", "mode": "smoke_test"},
                    "training": {"epochs": 1, "subset_train_samples": 32, "subset_val_samples": 16, "subset_test_samples": 16},
                    "runtime": {"device": "cpu"},
                },
                output_root=root,
            )
            try:
                b_json = json.loads(b_res["run_summary_json"].read_text(encoding="utf-8"))
                r_json = json.loads(r_res["run_summary_json"].read_text(encoding="utf-8"))
                for payload in (b_json, r_json):
                    prov = payload["metadata"]["provenance"]
                    self.assertIn("commit", prov["git"])
                    self.assertEqual(prov["dataset_splits"]["train_samples"], 32)
                    self.assertTrue(prov["dataset_splits"]["train_val_disjoint"])
                    self.assertIn("parameter_provenance", prov)
                self.assertEqual(b_json["metadata"]["provenance"]["architecture_dimensions"]["flatten_dim"], 80)
                self.assertEqual(r_json["metadata"]["provenance"]["architecture_dimensions"]["flatten_dim"], 605)
                self.assertEqual(r_json["metadata"]["provenance"]["device_model"]["flake_size_um"], 0.48)

                n_res = run_nonidealities_suite(
                    scenarios=["ideal_rram_reference", "finite_states_16"],
                    config_path=PROJECT_ROOT / "configs/canonical_nonidealities_28.yaml",
                    overrides={
                        "experiment": {"run_name": "prov_n28", "mode": "smoke_test"},
                        "training": {"epochs": 1, "subset_train_samples": 32, "subset_val_samples": 16, "subset_test_samples": 16},
                        "runtime": {"device": "cpu", "seed": 42},
                    },
                    output_root=root,
                )
                self.assertEqual(len(n_res["results"]), 2)
                self.assertEqual(
                    n_res["results"][1]["provenance"]["architecture_dimensions"]["flatten_dim"],
                    605,
                )
            finally:
                for name in (
                    "baseline.prov_b14",
                    "rram.prov_r28",
                    "nonidealities.prov_n28.ideal_rram_reference",
                    "nonidealities.prov_n28.finite_states_16",
                ):
                    lg = logging.getLogger(name)
                    for h in list(lg.handlers):
                        h.close()
                        lg.removeHandler(h)


if __name__ == "__main__":
    unittest.main()
