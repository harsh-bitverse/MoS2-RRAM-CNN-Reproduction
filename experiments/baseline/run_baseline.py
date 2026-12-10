"""Baseline FP32 CNN training and isolated test evaluation runner.

Integrates Modules 1-4:
- Configs: ``configs/base.yaml``, ``configs/mnist.yaml``,
  ``configs/model_cnn.yaml``, and ``configs/baseline_train.yaml``
- Seeding, compute device selection, and logging (``src/utils``)
- MNIST IDX DataLoaders (``src/data``)
- Configurable 1-Conv + 2-FC CNN (``src/models``)
- Training/checkpointing (``src/training``) and evaluation/plots (``src/evaluation``)

Use ``--smoke`` for lightweight battery-safe verification on a tiny subset.
Reserve full 100-epoch training for a powered workstation.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data import create_mnist_dataloaders_from_config
from src.models import build_cnn_from_config
from src.training import (
    build_loss_function,
    build_optimizer,
    fit,
    load_checkpoint,
)
from src.evaluation import (
    evaluate_model,
    format_classification_report,
    plot_accuracy_curve,
    plot_confusion_matrix,
    plot_loss_curve,
    save_evaluation_outputs,
)
from src.utils import (
    PROJECT_ROOT,
    build_experiment_provenance,
    get_device,
    get_device_info,
    load_merged_configs,
    resolve_path,
    seed_worker,
    set_seed,
    setup_logger,
    verify_and_summarize_splits,
)

DEFAULT_CONFIG_CHAIN = (
    PROJECT_ROOT / "configs" / "base.yaml",
    PROJECT_ROOT / "configs" / "mnist.yaml",
    PROJECT_ROOT / "configs" / "model_cnn.yaml",
    PROJECT_ROOT / "configs" / "baseline_train.yaml",
)


def _cap_loader_samples(
    loader: DataLoader | None,
    max_samples: int | None,
    shuffle: bool,
    seed: int,
) -> DataLoader | None:
    """Optionally restrict ``loader`` to its first ``max_samples`` items."""
    if loader is None or max_samples is None:
        return loader
    count = min(int(max_samples), len(loader.dataset))
    subset = Subset(loader.dataset, list(range(count)))
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        subset,
        batch_size=loader.batch_size or 64,
        shuffle=shuffle,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        generator=generator,
        worker_init_fn=seed_worker if loader.num_workers > 0 else None,
    )


def run_baseline_experiment(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    resume_from: str | Path | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute training, validation checkpoint selection, and isolated test evaluation."""
    config_paths = list(DEFAULT_CONFIG_CHAIN[:-1])
    config_paths.append(
        Path(config_path) if config_path is not None else DEFAULT_CONFIG_CHAIN[-1]
    )
    cfg = load_merged_configs(config_paths, overrides=overrides)

    runtime_cfg = cfg.get("runtime", {})
    exp_cfg = cfg.get("experiment", {})
    train_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})
    paths_cfg = cfg.get("paths", {})

    seed = int(runtime_cfg.get("seed", 42))
    deterministic = bool(runtime_cfg.get("deterministic", True))
    set_seed(seed, deterministic=deterministic)

    device = get_device(str(runtime_cfg.get("device", "auto")))
    device_info = get_device_info(device)

    run_name = str(exp_cfg.get("run_name", "baseline_full"))
    exp_mode = str(exp_cfg.get("mode", "full"))

    base_out = Path(output_root) if output_root is not None else PROJECT_ROOT
    run_dir = (
        base_out / "experiments" / "baseline" / "runs" / run_name
        if output_root is not None
        else resolve_path(f"experiments/baseline/runs/{run_name}")
    )
    plots_dir = (
        base_out / "results" / "plots" / run_name
        if output_root is not None
        else resolve_path(paths_cfg.get("results_dir", "results")) / "plots" / run_name
    )
    tables_dir = (
        base_out / "results" / "tables" / run_name
        if output_root is not None
        else resolve_path(paths_cfg.get("results_dir", "results")) / "tables" / run_name
    )
    ckpt_dir = (
        base_out / "checkpoints" / run_name
        if output_root is not None
        else resolve_path(paths_cfg.get("checkpoints_dir", "checkpoints")) / run_name
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    logger = setup_logger(
        name=f"baseline.{run_name}",
        level=runtime_cfg.get("log_level", "INFO"),
        log_file=log_path,
    )

    logger.info(
        "Starting baseline CNN experiment | run_name=%s | mode=%s | seed=%d | device=%s (%s)",
        run_name,
        exp_mode,
        seed,
        device_info["device"],
        device_info["gpu_name"] or "CPU",
    )

    # Save resolved configuration snapshot for reproducibility.
    snapshot_path = run_dir / "config_snapshot.yaml"
    with open(snapshot_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)

    loaders = create_mnist_dataloaders_from_config(config=cfg)
    train_loader = _cap_loader_samples(
        loaders.train,
        train_cfg.get("subset_train_samples"),
        shuffle=bool(cfg.get("data", {}).get("shuffle_train", True)),
        seed=seed,
    )
    val_loader = _cap_loader_samples(
        loaders.val,
        train_cfg.get("subset_val_samples"),
        shuffle=False,
        seed=seed,
    )
    test_loader = _cap_loader_samples(
        loaders.test,
        train_cfg.get("subset_test_samples"),
        shuffle=False,
        seed=seed,
    )
    split_summary = verify_and_summarize_splits(
        loaders.train_indices,
        loaders.val_indices,
        len(train_loader.dataset),
        len(val_loader.dataset) if val_loader is not None else 0,
        len(test_loader.dataset),
        val_fraction=float(cfg.get("data", {}).get("val_fraction", 0.1)),
    )
    logger.info(
        "Verified disjoint dataset splits | train=%d | val=%d | test=%d",
        split_summary["train_samples"],
        split_summary["val_samples"],
        split_summary["test_samples"],
    )

    model = build_cnn_from_config(config=cfg).to(device)
    criterion = build_loss_function(str(train_cfg.get("loss_function", "cross_entropy")))
    optimizer = build_optimizer(
        model,
        name=str(train_cfg.get("optimizer", "adam")),
        learning_rate=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        momentum=float(train_cfg.get("momentum", 0.9)),
    )

    train_result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=int(train_cfg.get("epochs", 100)),
        config=cfg,
        seed=seed,
        checkpoint_dir=ckpt_dir,
        selection_metric=str(train_cfg.get("selection_metric", "val_accuracy")),
        resume_from=resume_from,
        max_train_batches=train_cfg.get("max_train_batches"),
        max_val_batches=train_cfg.get("max_val_batches"),
        grad_clip_norm=train_cfg.get("grad_clip_norm"),
        logger=logger,
    )

    # Load the validation-selected best checkpoint for isolated test evaluation.
    if train_result.best_checkpoint_path is not None:
        load_checkpoint(
            train_result.best_checkpoint_path,
            model=model,
            map_location=device,
        )
        logger.info(
            "Loaded best checkpoint (epoch %d, %s=%.4f) for isolated test evaluation.",
            train_result.best_epoch,
            train_result.best_metric_name,
            train_result.best_metric_value,
        )

    eval_summary = evaluate_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
        num_classes=int(cfg.get("model", {}).get("num_classes", 10)),
        num_prediction_samples=int(eval_cfg.get("num_prediction_samples", 16)),
        max_batches=train_cfg.get("max_test_batches"),
    )

    report_text = format_classification_report(eval_summary)
    logger.info("Isolated Test Evaluation:\n%s", report_text)

    provenance = build_experiment_provenance(
        cfg=cfg,
        model=model,
        seed=seed,
        split_summary=split_summary,
    )
    metadata = {
        "experiment_name": exp_cfg.get("name", "baseline_cnn"),
        "run_name": run_name,
        "experiment_mode": exp_mode,
        "seed": seed,
        "device": device_info,
        "best_epoch": train_result.best_epoch,
        "best_selection_metric": train_result.best_metric_name,
        "best_selection_value": train_result.best_metric_value,
        "paper_reported_gpu_accuracy": 0.9824,
        "reproduction_status": (
            "smoke_test_only_not_paper_reproduction"
            if exp_mode == "smoke_test"
            else "measured_provisional_baseline_not_verified_reproduction"
        ),
        "provenance": provenance,
    }

    table_paths = save_evaluation_outputs(
        summary=eval_summary,
        history=train_result.history,
        tables_dir=tables_dir,
        metadata=metadata,
    )
    run_summary_path = run_dir / "evaluation_summary.json"
    with open(run_summary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {**eval_summary.to_dict(), "metadata": deepcopy(metadata)},
            handle,
            indent=2,
        )

    loss_plot = plot_loss_curve(
        train_result.history,
        plots_dir / "loss_curve.png",
        title=f"Baseline CNN Loss ({run_name})",
    )
    acc_plot = plot_accuracy_curve(
        train_result.history,
        plots_dir / "accuracy_curve.png",
        title=f"Baseline CNN Accuracy ({run_name})",
    )
    cm_plot = plot_confusion_matrix(
        eval_summary.confusion_matrix,
        plots_dir / "confusion_matrix.png",
        title=f"Baseline CNN Test Confusion Matrix ({run_name})",
    )

    return {
        "run_dir": run_dir,
        "plots_dir": plots_dir,
        "tables_dir": tables_dir,
        "checkpoints_dir": ckpt_dir,
        "config_snapshot": snapshot_path,
        "run_summary_json": run_summary_path,
        "log_file": log_path,
        "plots": {
            "loss_curve": loss_plot,
            "accuracy_curve": acc_plot,
            "confusion_matrix": cm_plot,
        },
        "tables": table_paths,
        "train_result": train_result,
        "evaluation_summary": eval_summary,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the baseline CNN experiment runner."""
    parser = argparse.ArgumentParser(
        description="Run baseline FP32 CNN training and isolated test evaluation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional override YAML config replacing configs/baseline_train.yaml.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a lightweight 2-epoch subset smoke test separated from full outputs.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional output subdirectory name under runs/, plots/, tables/, checkpoints/.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of training epochs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional runtime and training shuffle seed override (keeps split_seed fixed).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override ('auto', 'cpu', or 'cuda').",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume training from.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    overrides: dict[str, Any] = {}

    if args.smoke:
        overrides = {
            "experiment": {
                "run_name": args.run_name or "smoke_test",
                "mode": "smoke_test",
            },
            "training": {
                "epochs": args.epochs if args.epochs is not None else 2,
                "subset_train_samples": 256,
                "subset_val_samples": 128,
                "subset_test_samples": 128,
            },
        }
    else:
        if args.run_name is not None:
            overrides.setdefault("experiment", {})["run_name"] = args.run_name
        if args.epochs is not None:
            overrides.setdefault("training", {})["epochs"] = args.epochs

    if args.seed is not None:
        overrides.setdefault("runtime", {})["seed"] = int(args.seed)
        overrides.setdefault("data", {})["shuffle_seed"] = int(args.seed)

    if args.device is not None:
        overrides.setdefault("runtime", {})["device"] = args.device

    run_baseline_experiment(
        config_path=args.config,
        overrides=overrides or None,
        resume_from=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
