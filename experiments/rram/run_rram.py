"""RRAM-constrained CNN training and isolated test evaluation runner.

Integrates Modules 1-6 without modifying the ideal FP32 baseline pipeline:
- Config chain: ``base.yaml``, ``mnist.yaml``, ``model_cnn.yaml``,
  ``device_mos2.yaml``, and ``rram_train.yaml``
- Device model: ``RRAMConductanceModel`` parameterized from ``device_mos2.yaml``
- Weight mapper: ``DifferentialWeightMapper``
- Device-constrained updater: ``RRAMWeightUpdater``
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
from src.device import (
    DifferentialWeightMapper,
    RRAMConductanceConfig,
    RRAMConductanceModel,
    WeightMappingConfig,
)
from src.evaluation import (
    format_classification_report,
    plot_accuracy_curve,
    plot_confusion_matrix,
    plot_loss_curve,
    save_evaluation_outputs,
)
from src.models import build_cnn_from_config
from src.training import (
    PulseUpdateConfig,
    RRAMWeightUpdater,
    build_loss_function,
    evaluate_rram_model,
    fit_rram,
    load_rram_checkpoint,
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

DEFAULT_RRAM_CONFIG_CHAIN = (
    PROJECT_ROOT / "configs" / "base.yaml",
    PROJECT_ROOT / "configs" / "mnist.yaml",
    PROJECT_ROOT / "configs" / "model_cnn.yaml",
    PROJECT_ROOT / "configs" / "device_mos2.yaml",
    PROJECT_ROOT / "configs" / "rram_train.yaml",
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


def build_rram_components_from_config(
    cfg: dict[str, Any],
    model: torch.nn.Module,
    seed: int,
) -> tuple[RRAMConductanceModel, DifferentialWeightMapper, RRAMWeightUpdater]:
    """Build conductance model, differential mapper, and pulse updater from config."""
    device_cfg = cfg.get("device", {})
    fitted = device_cfg.get("fitted_model_0_48um", {})
    mapping_cfg = cfg.get("rram_mapping", {})
    update_cfg = cfg.get("rram_update", {})

    conductance_cfg = RRAMConductanceConfig(
        g_min=float(fitted.get("g_min_uS", 13.8783)),
        g_max=float(fitted.get("g_max_uS", 325.3347)),
        num_potentiation_pulses=int(fitted.get("num_potentiation_pulses", 50)),
        num_depression_pulses=int(fitted.get("num_depression_pulses", 51)),
        alpha_p=float(fitted.get("alpha_p", -0.7216)),
        alpha_d=float(fitted.get("alpha_d", 0.4280)),
        conductance_units="uS",
        flake_size_um=float(device_cfg.get("flake_size_um", 0.48)),
        parameter_origin=str(fitted.get("parameter_origin", "fitted")),
    )
    conductance_model = RRAMConductanceModel(conductance_cfg)

    raw_states = mapping_cfg.get("num_states", 16)
    raw_kernel_bits = mapping_cfg.get("kernel_quantization_bits", None)
    weight_map_cfg = WeightMappingConfig(
        g_min=conductance_cfg.g_min,
        g_max=conductance_cfg.g_max,
        w_max=float(mapping_cfg.get("w_max", 1.0)),
        num_states=int(raw_states) if raw_states is not None else None,
        mapping_mode=str(mapping_cfg.get("mapping_mode", "differential_symmetric")),
        kernel_quantization_bits=(
            int(raw_kernel_bits) if raw_kernel_bits is not None else None
        ),
    )
    mapper = DifferentialWeightMapper(weight_map_cfg)

    pulse_cfg = PulseUpdateConfig(
        learning_rate=float(update_cfg.get("learning_rate", 0.02)),
        pulse_quantization=str(update_cfg.get("pulse_quantization", "stochastic")),
        max_pulses_per_step=int(update_cfg.get("max_pulses_per_step", 20)),
        quantize_conductance_states=bool(
            update_cfg.get("quantize_conductance_states", False)
        ),
        map_biases=bool(update_cfg.get("map_biases", False)),
        seed=seed,
    )
    updater = RRAMWeightUpdater(
        model=model,
        conductance_model=conductance_model,
        weight_mapper=mapper,
        update_config=pulse_cfg,
    )
    return conductance_model, mapper, updater


def run_rram_experiment(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    resume_from: str | Path | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute RRAM-constrained training, validation checkpointing, and test evaluation."""
    config_paths = list(DEFAULT_RRAM_CONFIG_CHAIN[:-1])
    config_paths.append(
        Path(config_path) if config_path is not None else DEFAULT_RRAM_CONFIG_CHAIN[-1]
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

    run_name = str(exp_cfg.get("run_name", "rram_0.48um_full"))
    exp_mode = str(exp_cfg.get("mode", "full"))

    base_out = Path(output_root) if output_root is not None else PROJECT_ROOT
    run_dir = (
        base_out / "experiments" / "rram" / "runs" / run_name
        if output_root is not None
        else resolve_path(f"experiments/rram/runs/{run_name}")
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
        name=f"rram.{run_name}",
        level=runtime_cfg.get("log_level", "INFO"),
        log_file=log_path,
    )

    logger.info(
        "Starting RRAM-constrained CNN experiment | run_name=%s | mode=%s | seed=%d | device=%s (%s)",
        run_name,
        exp_mode,
        seed,
        device_info["device"],
        device_info["gpu_name"] or "CPU",
    )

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
    conductance_model, mapper, updater = build_rram_components_from_config(
        cfg=cfg,
        model=model,
        seed=seed,
    )

    train_result = fit_rram(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        updater=updater,
        device=device,
        epochs=int(train_cfg.get("epochs", 100)),
        config=cfg,
        seed=seed,
        checkpoint_dir=ckpt_dir,
        selection_metric=str(train_cfg.get("selection_metric", "val_accuracy")),
        resume_from=resume_from,
        max_train_batches=train_cfg.get("max_train_batches"),
        max_val_batches=train_cfg.get("max_val_batches"),
        logger=logger,
    )

    if train_result.best_checkpoint_path is not None:
        load_rram_checkpoint(
            train_result.best_checkpoint_path,
            model=model,
            updater=updater,
            map_location=device,
        )
        logger.info(
            "Loaded best RRAM checkpoint (epoch %d, %s=%.4f) for isolated test evaluation.",
            train_result.best_epoch,
            train_result.best_metric_name,
            train_result.best_metric_value,
        )

    eval_summary = evaluate_rram_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        updater=updater,
        device=device,
        num_classes=int(cfg.get("model", {}).get("num_classes", 10)),
        num_prediction_samples=int(eval_cfg.get("num_prediction_samples", 16)),
        max_batches=train_cfg.get("max_test_batches"),
    )
    logger.info(
        "Isolated RRAM Test Evaluation:\n%s",
        format_classification_report(eval_summary),
    )

    provenance = build_experiment_provenance(
        cfg=cfg,
        model=model,
        seed=seed,
        split_summary=split_summary,
        device_model=conductance_model,
        weight_mapper=mapper,
        updater=updater,
    )
    metadata = {
        "experiment_name": exp_cfg.get("name", "rram_cnn_0_48um"),
        "run_name": run_name,
        "experiment_mode": exp_mode,
        "seed": seed,
        "device": device_info,
        "flake_size_um": conductance_model.config.flake_size_um,
        "conductance_bounds_uS": [
            conductance_model.config.g_min,
            conductance_model.config.g_max,
        ],
        "alpha_p": conductance_model.config.alpha_p,
        "alpha_d": conductance_model.config.alpha_d,
        "num_states": mapper.config.num_states,
        "kernel_quantization_bits": mapper.config.kernel_quantization_bits,
        "pulse_quantization": updater.config.pulse_quantization,
        "best_epoch": train_result.best_epoch,
        "best_selection_metric": train_result.best_metric_name,
        "best_selection_value": train_result.best_metric_value,
        "paper_reported_rram_accuracy": 0.9802,
        "reproduction_status": (
            "smoke_test_only_not_paper_reproduction"
            if exp_mode == "smoke_test"
            else "measured_provisional_rram_not_verified_reproduction"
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
        title=f"RRAM-Constrained CNN Loss ({run_name})",
    )
    acc_plot = plot_accuracy_curve(
        train_result.history,
        plots_dir / "accuracy_curve.png",
        title=f"RRAM-Constrained CNN Accuracy ({run_name})",
    )
    cm_plot = plot_confusion_matrix(
        eval_summary.confusion_matrix,
        plots_dir / "confusion_matrix.png",
        title=f"RRAM-Constrained CNN Test Confusion Matrix ({run_name})",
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
    """Parse CLI arguments for the RRAM-constrained CNN runner."""
    parser = argparse.ArgumentParser(
        description="Run RRAM-constrained CNN training and isolated test evaluation."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    overrides: dict[str, Any] = {}

    if args.smoke:
        overrides = {
            "experiment": {
                "run_name": args.run_name or "rram_smoke_test",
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

    run_rram_experiment(
        config_path=args.config,
        overrides=overrides or None,
        resume_from=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
