"""Unit and smoke tests for Module 6 RRAM weight mapping and RRAM-constrained training."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.rram.run_rram import run_rram_experiment
from src.device import (
    DifferentialWeightMapper,
    RRAMConductanceConfig,
    RRAMConductanceModel,
    WeightMappingConfig,
)
from src.models import MoS2BaselineCNN, MoS2CNNConfig
from src.training import (
    PulseUpdateConfig,
    RRAMWeightUpdater,
    build_loss_function,
    fit_rram,
    load_rram_checkpoint,
    save_rram_checkpoint,
    train_one_epoch_rram,
)
from src.utils import get_device, set_seed


def _make_synthetic_loaders(
    n_train: int = 32,
    n_val: int = 16,
    batch_size: int = 8,
    seed: int = 13,
) -> tuple[DataLoader, DataLoader]:
    gen = torch.Generator().manual_seed(seed)
    x_tr = torch.rand(n_train, 1, 14, 14, generator=gen)
    y_tr = torch.arange(n_train) % 10
    x_va = torch.rand(n_val, 1, 14, 14, generator=gen)
    y_va = torch.arange(n_val) % 10
    return (
        DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(x_va, y_va), batch_size=batch_size, shuffle=False),
    )


def _make_rram_components(
    model: nn.Module,
    *,
    quantization: str = "stochastic",
    num_states: int | None = 16,
    quantize_after_update: bool = False,
    seed: int = 42,
    lr: float = 0.05,
) -> tuple[RRAMConductanceModel, DifferentialWeightMapper, RRAMWeightUpdater]:
    cond_cfg = RRAMConductanceConfig(
        g_min=13.8783,
        g_max=325.3347,
        num_potentiation_pulses=50,
        num_depression_pulses=51,
        alpha_p=-0.7216,
        alpha_d=0.4280,
    )
    cond_model = RRAMConductanceModel(cond_cfg)
    mapper = DifferentialWeightMapper(
        WeightMappingConfig.from_conductance_config(
            cond_cfg, w_max=1.0, num_states=num_states
        )
    )
    updater = RRAMWeightUpdater(
        model=model,
        conductance_model=cond_model,
        weight_mapper=mapper,
        update_config=PulseUpdateConfig(
            learning_rate=lr,
            pulse_quantization=quantization,
            max_pulses_per_step=20,
            quantize_conductance_states=quantize_after_update,
            map_biases=False,
            seed=seed,
        ),
    )
    return cond_model, mapper, updater


class TestWeightMapping(unittest.TestCase):
    """Verify signed differential mapping, bounds, and state quantization."""

    def test_signed_mapping_roundtrip_and_bounds(self) -> None:
        mapper = DifferentialWeightMapper(
            WeightMappingConfig(g_min=10.0, g_max=110.0, w_max=2.0, num_states=16)
        )
        weights = torch.tensor([-2.5, -2.0, -0.5, 0.0, 0.5, 2.0, 2.5])

        # Continuous roundtrip within [-w_max, w_max] is exact
        gp, gn = mapper.weight_to_conductance(weights, quantize=False)
        self.assertTrue(bool(torch.all((gp >= 10.0) & (gp <= 110.0))))
        self.assertTrue(bool(torch.all((gn >= 10.0) & (gn <= 110.0))))
        rec = mapper.conductance_to_weight(gp, gn)
        expected = torch.clamp(weights, -2.0, 2.0)
        self.assertTrue(torch.allclose(rec, expected, atol=1e-5))

        # Symmetric sign check: w=0 -> gp == gn == g_mid
        self.assertAlmostEqual(float(gp[3]), 60.0)
        self.assertAlmostEqual(float(gn[3]), 60.0)
        # Positive w -> gp > gn; negative w -> gp < gn
        self.assertGreater(float(gp[4]), float(gn[4]))
        self.assertLess(float(gp[2]), float(gn[2]))

    def test_state_quantization_levels(self) -> None:
        mapper = DifferentialWeightMapper(
            WeightMappingConfig(g_min=0.0, g_max=15.0, w_max=1.0, num_states=16)
        )
        g = torch.tensor([-1.0, 0.2, 3.6, 14.7, 20.0])
        gq = mapper.quantize_conductance(g)
        self.assertTrue(torch.allclose(gq, torch.tensor([0.0, 0.0, 4.0, 15.0, 15.0])))


class TestDeviceConstrainedUpdates(unittest.TestCase):
    """Verify potentiation/depression direction, quantization, bounds, and reproducibility."""

    def test_potentiation_and_depression_direction_and_weight_reconstruction(self) -> None:
        linear = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            linear.weight.zero_()
        cond_model, mapper, updater = _make_rram_components(
            linear, quantization="round", lr=0.2
        )

        # Positive gradient on idx 0 -> desired_dw < 0 (depress G+, potentiate G-)
        # Negative gradient on idx 1 -> desired_dw > 0 (potentiate G+, depress G-)
        gp_before = updater.g_pos["weight"].clone()
        gn_before = updater.g_neg["weight"].clone()
        linear.weight.grad = torch.tensor([[1.0, -1.0]])

        diag = updater.step()
        gp_after = updater.g_pos["weight"]
        gn_after = updater.g_neg["weight"]

        self.assertLess(float(gp_after[0, 0]), float(gp_before[0, 0]))
        self.assertGreater(float(gn_after[0, 0]), float(gn_before[0, 0]))
        self.assertGreater(float(gp_after[0, 1]), float(gp_before[0, 1]))
        self.assertLess(float(gn_after[0, 1]), float(gn_before[0, 1]))

        # Bounds strictly preserved
        self.assertGreaterEqual(diag.min_conductance, cond_model.config.g_min)
        self.assertLessEqual(diag.max_conductance, cond_model.config.g_max)

        # Model weight matches reconstructed effective weight from conductances
        expected_w = mapper.conductance_to_weight(gp_after, gn_after)
        self.assertTrue(torch.allclose(linear.weight.data, expected_w, atol=1e-6))

        # Subsequent forward pass reflects reconstructed weights
        x = torch.tensor([[1.0, 1.0]])
        out = linear(x)
        self.assertAlmostEqual(float(out.item()), float((x * expected_w).sum().item()), places=5)

    def test_pulse_quantization_modes_and_reproducibility(self) -> None:
        for mode in ("stochastic", "round", "floor", "ceil", "continuous"):
            set_seed(77)
            m1 = MoS2BaselineCNN(MoS2CNNConfig())
            _, _, u1 = _make_rram_components(m1, quantization=mode, seed=77)
            set_seed(77)
            m2 = MoS2BaselineCNN(MoS2CNNConfig())
            _, _, u2 = _make_rram_components(m2, quantization=mode, seed=77)

            x = torch.randn(4, 1, 14, 14)
            y = torch.tensor([0, 1, 2, 3])
            loss_fn = build_loss_function("cross_entropy")

            for model, updater in ((m1, u1), (m2, u2)):
                updater.zero_grad()
                loss_fn(model(x), y).backward()
                updater.step()

            for name in u1.mapped_param_names:
                self.assertTrue(torch.equal(u1.g_pos[name], u2.g_pos[name]), msg=mode)
                self.assertTrue(torch.equal(u1.g_neg[name], u2.g_neg[name]), msg=mode)

    def test_rram_training_step_checkpoint_resume_and_cuda(self) -> None:
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for dev_name in devices:
            set_seed(21)
            device = get_device(dev_name)
            model = MoS2BaselineCNN(MoS2CNNConfig()).to(device)
            _, _, updater = _make_rram_components(model, quantization="stochastic", seed=21)
            criterion = build_loss_function("cross_entropy")
            train_loader, val_loader = _make_synthetic_loaders()

            loss, acc, diags = train_one_epoch_rram(
                model, train_loader, criterion, updater, device=device, max_batches=2
            )
            self.assertGreater(loss, 0.0)
            self.assertTrue(0.0 <= acc <= 1.0)
            self.assertGreater(diags["mean_pulses_applied"], 0.0)

        # Checkpoint save/load and fit_rram resume on CPU
        set_seed(21)
        train_loader, val_loader = _make_synthetic_loaders()
        model = MoS2BaselineCNN(MoS2CNNConfig())
        _, _, updater = _make_rram_components(model, seed=21)
        criterion = build_loss_function("cross_entropy")

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "rram_ckpts"
            res1 = fit_rram(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                updater=updater,
                device=torch.device("cpu"),
                epochs=1,
                config={"seed": 21},
                seed=21,
                checkpoint_dir=ckpt_dir,
            )
            self.assertEqual(res1.epochs_completed, 1)
            self.assertTrue((ckpt_dir / "best.pt").is_file())
            self.assertTrue((ckpt_dir / "last.pt").is_file())

            # Explicit save/load roundtrip preserves RRAM conductances exactly
            manual_path = Path(tmpdir) / "manual_rram.pt"
            save_rram_checkpoint(
                manual_path,
                model=model,
                updater=updater,
                epoch=1,
                history=res1.history,
                config={"seed": 21},
                seed=21,
                best_metric=res1.best_metric_value,
            )

            fresh_model = MoS2BaselineCNN(MoS2CNNConfig())
            _, _, fresh_updater = _make_rram_components(fresh_model, seed=21)
            load_rram_checkpoint(manual_path, fresh_model, fresh_updater)
            for name in updater.mapped_param_names:
                self.assertTrue(torch.equal(updater.g_pos[name], fresh_updater.g_pos[name]))
                self.assertTrue(torch.equal(updater.g_neg[name], fresh_updater.g_neg[name]))

            res2 = fit_rram(
                model=fresh_model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                updater=fresh_updater,
                device=torch.device("cpu"),
                epochs=2,
                config={"seed": 21},
                seed=21,
                checkpoint_dir=ckpt_dir,
                resume_from=ckpt_dir / "last.pt",
            )
            self.assertEqual(res2.epochs_completed, 2)
            self.assertEqual(res2.history["epoch"], [1.0, 2.0])

    def test_end_to_end_rram_smoke_runner_in_temp_dir(self) -> None:
        run_name = "unit_rram_smoke"
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_rram_experiment(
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
                self.assertTrue(res["config_snapshot"].is_file())
                self.assertTrue(res["run_summary_json"].is_file())
                self.assertTrue((res["checkpoints_dir"] / "best.pt").is_file())
                payload = json.loads(res["run_summary_json"].read_text(encoding="utf-8"))
                self.assertEqual(payload["metadata"]["experiment_mode"], "smoke_test")
                self.assertEqual(payload["metadata"]["num_states"], 16)
            finally:
                logger = logging.getLogger(f"rram.{run_name}")
                for handler in list(logger.handlers):
                    handler.close()
                    logger.removeHandler(handler)


if __name__ == "__main__":
    unittest.main()
