"""Unit and lightweight smoke tests for Module 4 training and evaluation."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.baseline.run_baseline import run_baseline_experiment
from src.evaluation import (
    compute_classification_metrics,
    evaluate_model,
    format_classification_report,
    plot_accuracy_curve,
    plot_confusion_matrix,
    plot_loss_curve,
    save_evaluation_outputs,
)
from src.models import MoS2BaselineCNN, MoS2CNNConfig
from src.training import (
    build_loss_function,
    build_optimizer,
    evaluate_epoch,
    fit,
    load_checkpoint,
    save_checkpoint,
    train_one_epoch,
)
from src.utils import get_device, set_seed


def _make_synthetic_loaders(
    n_train: int = 32,
    n_val: int = 16,
    n_test: int = 16,
    batch_size: int = 8,
    seed: int = 7,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    gen = torch.Generator().manual_seed(seed)
    x_tr = torch.rand(n_train, 1, 14, 14, generator=gen)
    y_tr = torch.arange(n_train) % 10
    x_va = torch.rand(n_val, 1, 14, 14, generator=gen)
    y_va = torch.arange(n_val) % 10
    x_te = torch.rand(n_test, 1, 14, 14, generator=gen)
    y_te = torch.arange(n_test) % 10

    return (
        DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(x_va, y_va), batch_size=batch_size, shuffle=False),
        DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size, shuffle=False),
    )


class TestTrainingAndCheckpointing(unittest.TestCase):
    """Verify single-batch training, no-grad validation, checkpointing, and resume."""

    def test_one_batch_training_updates_weights(self) -> None:
        set_seed(42)
        model = MoS2BaselineCNN(MoS2CNNConfig())
        criterion = build_loss_function("cross_entropy")
        optimizer = build_optimizer(model, name="adam", learning_rate=1e-2)
        train_loader, _, _ = _make_synthetic_loaders(n_train=16, batch_size=8)

        before = [p.detach().clone() for p in model.parameters()]
        loss, acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device=torch.device("cpu"),
            max_batches=1,
        )

        self.assertTrue(np.isfinite(loss))
        self.assertTrue(0.0 <= acc <= 1.0)
        changed = any(
            not torch.equal(p0, p1.detach())
            for p0, p1 in zip(before, model.parameters())
        )
        self.assertTrue(changed, "Expected at least one parameter tensor to update.")

    def test_validation_has_no_gradient_updates(self) -> None:
        set_seed(42)
        model = MoS2BaselineCNN(MoS2CNNConfig())
        criterion = build_loss_function("cross_entropy")
        _, val_loader, _ = _make_synthetic_loaders()

        for p in model.parameters():
            p.grad = None
        before = [p.detach().clone() for p in model.parameters()]

        val_loss, val_acc = evaluate_epoch(
            model, val_loader, criterion, device=torch.device("cpu")
        )
        self.assertTrue(np.isfinite(val_loss))
        self.assertTrue(0.0 <= val_acc <= 1.0)

        for p0, p1 in zip(before, model.parameters()):
            self.assertIsNone(p1.grad)
            self.assertTrue(torch.equal(p0, p1.detach()))

    def test_one_epoch_smoke_checkpoint_and_resume(self) -> None:
        set_seed(11)
        train_loader, val_loader, _ = _make_synthetic_loaders()
        model = MoS2BaselineCNN(MoS2CNNConfig())
        criterion = build_loss_function("cross_entropy")
        optimizer = build_optimizer(model, name="sgd", learning_rate=1e-2, momentum=0.9)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "ckpts"
            res1 = fit(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=torch.device("cpu"),
                epochs=1,
                config={"seed": 11},
                seed=11,
                checkpoint_dir=ckpt_dir,
            )
            self.assertEqual(res1.epochs_completed, 1)
            self.assertTrue((ckpt_dir / "best.pt").is_file())
            self.assertTrue((ckpt_dir / "last.pt").is_file())

            # Verify explicit checkpoint save/load payload fields.
            manual_ckpt = Path(tmpdir) / "manual.pt"
            save_checkpoint(
                manual_ckpt,
                model=model,
                optimizer=optimizer,
                epoch=1,
                history=res1.history,
                config={"seed": 11},
                seed=11,
                best_metric=res1.best_metric_value,
            )
            reloaded_model = MoS2BaselineCNN(MoS2CNNConfig())
            reloaded_opt = build_optimizer(reloaded_model, name="sgd", learning_rate=1e-2)
            ckpt_data = load_checkpoint(manual_ckpt, reloaded_model, reloaded_opt)
            self.assertEqual(ckpt_data["epoch"], 1)
            self.assertEqual(ckpt_data["seed"], 11)
            self.assertEqual(ckpt_data["config"], {"seed": 11})

            # Resume to epoch 2 on fresh instances.
            res2 = fit(
                model=reloaded_model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=reloaded_opt,
                device=torch.device("cpu"),
                epochs=2,
                config={"seed": 11},
                seed=11,
                checkpoint_dir=ckpt_dir,
                resume_from=ckpt_dir / "last.pt",
            )
            self.assertEqual(res2.epochs_completed, 2)
            self.assertEqual(res2.history["epoch"], [1.0, 2.0])


class TestEvaluationMetricsAndOutputs(unittest.TestCase):
    """Verify exact metric calculations, evaluation summary, and output artifacts."""

    def test_exact_confusion_matrix_and_classification_metrics(self) -> None:
        # 4 samples across 3 classes:
        # class 0: 2 true, 2 predicted -> P=2/3, R=1.0, F1=0.8
        # class 1: 1 true, 0 predicted -> P=0.0, R=0.0, F1=0.0
        # class 2: 1 true, 1 predicted -> P=1.0, R=1.0, F1=1.0
        y_true = np.array([0, 0, 1, 2])
        y_pred = np.array([0, 0, 0, 2])
        metrics = compute_classification_metrics(y_true, y_pred, num_classes=3)

        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(
            metrics["confusion_matrix"].tolist(),
            [[2, 0, 0], [1, 0, 0], [0, 0, 1]],
        )
        per_cls = metrics["per_class"]
        self.assertAlmostEqual(per_cls[0].precision, 2.0 / 3.0)
        self.assertAlmostEqual(per_cls[0].recall, 1.0)
        self.assertAlmostEqual(per_cls[0].f1, 0.8)
        self.assertAlmostEqual(per_cls[1].accuracy, 0.0)
        self.assertAlmostEqual(per_cls[2].f1, 1.0)

    def test_evaluate_model_plots_and_exports(self) -> None:
        set_seed(5)
        model = MoS2BaselineCNN(MoS2CNNConfig())
        criterion = build_loss_function("cross_entropy")
        _, _, test_loader = _make_synthetic_loaders(n_test=16, batch_size=8)

        summary = evaluate_model(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=torch.device("cpu"),
            num_classes=10,
            num_prediction_samples=6,
        )
        self.assertEqual(summary.num_samples, 16)
        self.assertEqual(len(summary.confusion_matrix), 10)
        self.assertEqual(len(summary.per_class), 10)
        self.assertEqual(len(summary.prediction_samples), 6)
        report = format_classification_report(summary)
        self.assertIn("Test Accuracy:", report)

        history = {
            "epoch": [1.0, 2.0],
            "train_loss": [2.2, 1.9],
            "train_accuracy": [0.2, 0.35],
            "val_loss": [2.1, 1.85],
            "val_accuracy": [0.25, 0.4],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tables = save_evaluation_outputs(summary, history, root / "tables")
            loss_png = plot_loss_curve(history, root / "plots" / "loss.png")
            acc_png = plot_accuracy_curve(history, root / "plots" / "acc.png")
            cm_png = plot_confusion_matrix(
                summary.confusion_matrix, root / "plots" / "cm.png"
            )
            self.assertTrue(tables["evaluation_summary_json"].is_file())
            self.assertTrue(tables["per_class_metrics_csv"].is_file())
            self.assertTrue(tables["training_history_csv"].is_file())
            self.assertTrue(loss_png.is_file())
            self.assertTrue(acc_png.is_file())
            self.assertTrue(cm_png.is_file())

    def test_cpu_and_cuda_training_step(self) -> None:
        for dev_name in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            device = get_device(dev_name)
            model = MoS2BaselineCNN(MoS2CNNConfig()).to(device)
            criterion = build_loss_function("cross_entropy")
            optimizer = build_optimizer(model, name="adam", learning_rate=1e-3)
            train_loader, val_loader, _ = _make_synthetic_loaders(n_train=8, n_val=8)

            loss, acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device=device, max_batches=1
            )
            val_loss, val_acc = evaluate_epoch(
                model, val_loader, criterion, device=device, max_batches=1
            )
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(np.isfinite(val_loss))
            self.assertTrue(0.0 <= acc <= 1.0)
            self.assertTrue(0.0 <= val_acc <= 1.0)

    def test_end_to_end_smoke_runner_in_temp_dir(self) -> None:
        run_name = "unit_smoke_test"
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_baseline_experiment(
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
                self.assertTrue(result["config_snapshot"].is_file())
                self.assertTrue(result["run_summary_json"].is_file())
                self.assertTrue(result["plots"]["loss_curve"].is_file())
                self.assertTrue(result["plots"]["accuracy_curve"].is_file())
                self.assertTrue(result["plots"]["confusion_matrix"].is_file())
                self.assertTrue((result["checkpoints_dir"] / "best.pt").is_file())

                payload = json.loads(
                    result["run_summary_json"].read_text(encoding="utf-8")
                )
                self.assertEqual(payload["metadata"]["experiment_mode"], "smoke_test")
                self.assertEqual(payload["num_samples"], 32)
            finally:
                logger = logging.getLogger(f"baseline.{run_name}")
                for handler in list(logger.handlers):
                    handler.close()
                    logger.removeHandler(handler)


if __name__ == "__main__":
    unittest.main()
