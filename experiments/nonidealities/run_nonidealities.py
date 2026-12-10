"""Reproducible RRAM nonidealities experiment runner (Module 7).

Supports running:
1. Ideal RRAM reference (all Module 7 nonidealities disabled)
2. Each nonideality individually
3. Selected combinations (e.g., 16-state quantization + D2D sigma/mu=0.35)
4. Combined nonidealities

Outputs per scenario and a cross-scenario summary table & plot under
``experiments/nonidealities/runs/<run_name>/``, ``results/tables/<run_name>/``,
and ``results/plots/<run_name>/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from experiments.rram.run_rram import _cap_loader_samples
from src.data import create_mnist_dataloaders_from_config
from src.device import (
    DifferentialWeightMapper,
    NonidealitiesConfig,
    RRAMConductanceConfig,
    RRAMConductanceModel,
    RRAMNonidealityEngine,
    WeightMappingConfig,
)
from src.evaluation import save_evaluation_outputs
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
    set_seed,
    setup_logger,
    verify_and_summarize_splits,
)

DEFAULT_NONIDEALITIES_CONFIG_CHAIN = (
    PROJECT_ROOT / "configs" / "base.yaml",
    PROJECT_ROOT / "configs" / "mnist.yaml",
    PROJECT_ROOT / "configs" / "model_cnn.yaml",
    PROJECT_ROOT / "configs" / "device_mos2.yaml",
    PROJECT_ROOT / "configs" / "rram_train.yaml",
    PROJECT_ROOT / "configs" / "rram_nonidealities.yaml",
)


def _plot_scenario_comparison(
    rows: list[dict[str, Any]],
    output_path: Path,
    title: str,
) -> Path:
    """Plot final validation and test accuracy across nonideality scenarios."""
    names = [r["scenario"] for r in rows]
    val_accs = [r["final_val_accuracy"] * 100.0 for r in rows]
    test_accs = [r["test_accuracy"] * 100.0 for r in rows]

    fig = Figure(figsize=(9.5, 4.8))
    ax = fig.add_subplot(1, 1, 1)
    x = list(range(len(names)))
    width = 0.36
    ax.bar([i - width / 2 for i in x], val_accs, width=width, label="Validation Acc (%)")
    ax.bar([i + width / 2 for i in x], test_accs, width=width, label="Test Acc (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return output_path


def run_single_nonideality_scenario(
    scenario_name: str,
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    tables_dir: Path,
    ckpt_dir: Path,
    logger_name: str,
) -> dict[str, Any]:
    """Run one reproducible RRAM nonideality scenario and return metrics + diagnostics."""
    t_start = time.perf_counter()
    runtime_cfg = cfg.get("runtime", {})
    train_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})
    device_cfg = cfg.get("device", {})
    fitted = device_cfg.get("fitted_model_0_48um", {})
    mapping_cfg = cfg.get("rram_mapping", {})
    update_cfg = cfg.get("rram_update", {})

    seed = int(runtime_cfg.get("seed", 42))
    set_seed(seed, deterministic=bool(runtime_cfg.get("deterministic", True)))
    device = get_device(str(runtime_cfg.get("device", "auto")))
    device_info = get_device_info(device)

    scenario_dir = run_dir / scenario_name
    scenario_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name=f"{logger_name}.{scenario_name}",
        level=runtime_cfg.get("log_level", "INFO"),
        log_file=scenario_dir / "train.log",
    )

    with open(scenario_dir / "config_snapshot.yaml", "w", encoding="utf-8") as handle:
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

    cond_cfg = RRAMConductanceConfig(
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
    cond_model = RRAMConductanceModel(cond_cfg)

    nonid_cfg = NonidealitiesConfig.from_dict(
        cfg.get("nonidealities"), experiment_seed=seed
    )
    raw_states = (
        nonid_cfg.state_quantization.num_states
        if nonid_cfg.state_quantization.enabled
        else mapping_cfg.get("num_states", 16)
    )
    raw_kernel_bits = mapping_cfg.get("kernel_quantization_bits", None)
    mapper = DifferentialWeightMapper(
        WeightMappingConfig(
            g_min=cond_cfg.g_min,
            g_max=cond_cfg.g_max,
            w_max=float(mapping_cfg.get("w_max", 1.0)),
            num_states=int(raw_states) if raw_states is not None else None,
            mapping_mode=str(mapping_cfg.get("mapping_mode", "differential_symmetric")),
            kernel_quantization_bits=(
                int(raw_kernel_bits) if raw_kernel_bits is not None else None
            ),
        )
    )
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

    param_shapes = {
        name: p.shape
        for name, p in model.named_parameters()
        if p.requires_grad and (pulse_cfg.map_biases or not name.endswith(".bias"))
    }
    nonid_engine = (
        RRAMNonidealityEngine(
            config=nonid_cfg,
            g_min=cond_cfg.g_min,
            g_max=cond_cfg.g_max,
            device=device,
            param_shapes=param_shapes,
        )
        if nonid_cfg.any_enabled
        else None
    )
    updater = RRAMWeightUpdater(
        model=model,
        conductance_model=cond_model,
        weight_mapper=mapper,
        update_config=pulse_cfg,
        nonidealities=nonid_engine,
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
        checkpoint_dir=ckpt_dir / scenario_name,
        selection_metric=str(train_cfg.get("selection_metric", "val_accuracy")),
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

    runtime_s = time.perf_counter() - t_start
    diags = updater.collect_nonideality_diagnostics()
    history = train_result.history
    provenance = build_experiment_provenance(
        cfg=cfg,
        model=model,
        seed=seed,
        split_summary=split_summary,
        device_model=cond_model,
        weight_mapper=mapper,
        updater=updater,
        nonidealities_cfg=nonid_cfg,
    )

    record = {
        "scenario": scenario_name,
        "seed": seed,
        "device": device_info["device"],
        "epochs_completed": train_result.epochs_completed,
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_accuracy"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_accuracy": history["val_accuracy"][-1],
        "test_loss": eval_summary.loss,
        "test_accuracy": eval_summary.accuracy,
        "mean_pulses_applied": float(
            sum(history["mean_pulses_applied"]) / max(1, len(history["mean_pulses_applied"]))
        ),
        "mean_nonzero_pulse_fraction": float(
            sum(history["nonzero_pulse_fraction"])
            / max(1, len(history["nonzero_pulse_fraction"]))
        ),
        "runtime_seconds": round(runtime_s, 4),
        "nonidealities_config": nonid_cfg.to_dict(),
        "diagnostics": diags,
        "provenance": provenance,
    }

    save_evaluation_outputs(
        summary=eval_summary,
        history=history,
        tables_dir=tables_dir / scenario_name,
        metadata=record,
    )
    with open(scenario_dir / "scenario_summary.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)

    logger.info(
        "Scenario %s finished in %.2fs | test_acc=%.2f%% | quant_rmse=%.4f uS | w_err=%.6f",
        scenario_name,
        runtime_s,
        eval_summary.accuracy * 100.0,
        diags.get("quantization_rmse_uS", 0.0),
        diags.get("effective_weight_rmse", 0.0),
    )
    return record


def run_nonidealities_suite(
    scenarios: list[str] | None = None,
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one or more nonideality scenarios and export comparative summaries."""
    config_paths = list(DEFAULT_NONIDEALITIES_CONFIG_CHAIN)
    if config_path is not None:
        config_paths.append(Path(config_path))
    base_cfg = load_merged_configs(config_paths, overrides=overrides)

    exp_cfg = base_cfg.get("experiment", {})
    paths_cfg = base_cfg.get("paths", {})
    run_name = str(exp_cfg.get("run_name", "nonidealities_full"))

    base_out = Path(output_root) if output_root is not None else PROJECT_ROOT
    run_dir = (
        base_out / "experiments" / "nonidealities" / "runs" / run_name
        if output_root is not None
        else resolve_path(f"experiments/nonidealities/runs/{run_name}")
    )
    tables_dir = (
        base_out / "results" / "tables" / run_name
        if output_root is not None
        else resolve_path(paths_cfg.get("results_dir", "results")) / "tables" / run_name
    )
    plots_dir = (
        base_out / "results" / "plots" / run_name
        if output_root is not None
        else resolve_path(paths_cfg.get("results_dir", "results")) / "plots" / run_name
    )
    ckpt_dir = (
        base_out / "checkpoints" / run_name
        if output_root is not None
        else resolve_path(paths_cfg.get("checkpoints_dir", "checkpoints")) / run_name
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    available = base_cfg.get("scenarios", {})
    selected = list(scenarios) if scenarios else list(available.keys())
    for name in selected:
        if name not in available:
            raise ValueError(
                f"Unknown scenario {name!r}. Available: {list(available.keys())}."
            )

    results: list[dict[str, Any]] = []
    for name in selected:
        scenario_cfg = deepcopy(base_cfg)
        scenario_nonid = deepcopy(base_cfg.get("nonidealities", {}))
        for mech, vals in (available[name].get("nonidealities") or {}).items():
            if isinstance(vals, dict) and isinstance(scenario_nonid.get(mech), dict):
                scenario_nonid[mech].update(vals)
            else:
                scenario_nonid[mech] = vals
        scenario_cfg["nonidealities"] = scenario_nonid
        results.append(
            run_single_nonideality_scenario(
                scenario_name=name,
                cfg=scenario_cfg,
                run_dir=run_dir,
                tables_dir=tables_dir,
                ckpt_dir=ckpt_dir,
                logger_name=f"nonidealities.{run_name}",
            )
        )

    summary_json = tables_dir / "nonideality_comparison.json"
    with open(summary_json, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    summary_csv = tables_dir / "nonideality_comparison.csv"
    with open(summary_csv, "w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "scenario",
            "seed",
            "epochs_completed",
            "final_train_loss",
            "final_train_accuracy",
            "final_val_loss",
            "final_val_accuracy",
            "test_loss",
            "test_accuracy",
            "mean_pulses_applied",
            "mean_nonzero_pulse_fraction",
            "conductance_mean_uS",
            "quantization_rmse_uS",
            "effective_weight_rmse",
            "stuck_hrs_fraction_realized",
            "stuck_lrs_fraction_realized",
            "elapsed_time_s",
            "runtime_seconds",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            diags = row["diagnostics"]
            writer.writerow(
                {
                    "scenario": row["scenario"],
                    "seed": row["seed"],
                    "epochs_completed": row["epochs_completed"],
                    "final_train_loss": row["final_train_loss"],
                    "final_train_accuracy": row["final_train_accuracy"],
                    "final_val_loss": row["final_val_loss"],
                    "final_val_accuracy": row["final_val_accuracy"],
                    "test_loss": row["test_loss"],
                    "test_accuracy": row["test_accuracy"],
                    "mean_pulses_applied": row["mean_pulses_applied"],
                    "mean_nonzero_pulse_fraction": row["mean_nonzero_pulse_fraction"],
                    "conductance_mean_uS": diags.get("conductance_mean_uS", 0.0),
                    "quantization_rmse_uS": diags.get("quantization_rmse_uS", 0.0),
                    "effective_weight_rmse": diags.get("effective_weight_rmse", 0.0),
                    "stuck_hrs_fraction_realized": diags.get(
                        "stuck_hrs_fraction_realized", 0.0
                    ),
                    "stuck_lrs_fraction_realized": diags.get(
                        "stuck_lrs_fraction_realized", 0.0
                    ),
                    "elapsed_time_s": diags.get("elapsed_time_s", 0.0),
                    "runtime_seconds": row["runtime_seconds"],
                }
            )

    comp_plot = _plot_scenario_comparison(
        results,
        plots_dir / "nonideality_comparison.png",
        title=f"RRAM Nonidealities Study ({run_name})",
    )

    return {
        "run_dir": run_dir,
        "tables_dir": tables_dir,
        "plots_dir": plots_dir,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "comparison_plot": comp_plot,
        "results": results,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the nonidealities experiment runner."""
    parser = argparse.ArgumentParser(
        description="Run modular RRAM nonideality experiments."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenario names to run.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    overrides: dict[str, Any] = {}

    if args.smoke:
        overrides = {
            "experiment": {
                "run_name": args.run_name or "nonidealities_smoke_test",
                "mode": "smoke_test",
            },
            "training": {
                "epochs": args.epochs if args.epochs is not None else 1,
                "subset_train_samples": 128,
                "subset_val_samples": 64,
                "subset_test_samples": 64,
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

    run_nonidealities_suite(
        scenarios=args.scenarios,
        config_path=args.config,
        overrides=overrides or None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
