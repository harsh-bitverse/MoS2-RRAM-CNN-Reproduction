"""RRAM-constrained CNN training loop with validation, diagnostics, and checkpointing."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import EvaluationSummary, evaluate_model
from src.training.checkpoint import capture_rng_states, restore_rng_states
from src.training.rram_updater import RRAMWeightUpdater
from src.training.trainer import (
    SUPPORTED_SELECTION_METRICS,
    _is_better_metric,
    evaluate_epoch,
)


@dataclass
class RRAMTrainingResult:
    """Summary returned after an RRAM-constrained training run."""

    epochs_completed: int
    history: dict[str, list[float]]
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    best_checkpoint_path: Path | None
    last_checkpoint_path: Path | None


def save_rram_checkpoint(
    path: str | Path,
    model: nn.Module,
    updater: RRAMWeightUpdater,
    epoch: int,
    history: dict[str, list[float]],
    config: dict[str, Any],
    seed: int,
    best_metric: float | None = None,
    extra: dict[str, Any] | None = None,
    rng_states: dict[str, Any] | None = None,
) -> Path:
    """Save model weights, RRAM conductance/nonideality states, history, config, and RNG states."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "rram_state_dict": updater.state_dict(),
        "history": deepcopy(history),
        "config": deepcopy(config),
        "seed": int(seed),
        "best_metric": best_metric,
    }
    if rng_states is not None:
        payload["rng_state"] = rng_states
    if extra:
        payload["extra"] = deepcopy(extra)
    torch.save(payload, target)
    return target


def load_rram_checkpoint(
    path: str | Path,
    model: nn.Module,
    updater: RRAMWeightUpdater | None = None,
    map_location: str | torch.device = "cpu",
    train_loader: DataLoader | None = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load an RRAM training checkpoint into ``model``, ``updater``, and RNG states."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"RRAM checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if updater is not None and "rram_state_dict" in checkpoint:
        updater.load_state_dict(checkpoint["rram_state_dict"])
    if restore_rng and "rng_state" in checkpoint:
        restore_rng_states(checkpoint["rng_state"], train_loader=train_loader)
    return checkpoint


def train_one_epoch_rram(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    updater: RRAMWeightUpdater,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float, dict[str, float]]:
    """Train one epoch with physical RRAM pulse updates and return metrics + diagnostics."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    diag_sums = {
        "mean_abs_desired_dw": 0.0,
        "mean_abs_actual_dw": 0.0,
        "mean_pulses_applied": 0.0,
        "nonzero_pulse_fraction": 0.0,
    }
    num_steps = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        inputs = inputs.to(device)
        targets = targets.to(device)

        if updater.has_active_nonidealities:
            updater.prepare_forward_weights(apply_read_noise=True)

        updater.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        step_diag = updater.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

        diag_sums["mean_abs_desired_dw"] += step_diag.mean_abs_desired_dw
        diag_sums["mean_abs_actual_dw"] += step_diag.mean_abs_actual_dw
        diag_sums["mean_pulses_applied"] += step_diag.mean_pulses_applied
        diag_sums["nonzero_pulse_fraction"] += step_diag.nonzero_pulse_fraction
        num_steps += 1

    if total_samples == 0:
        raise ValueError("RRAM training DataLoader produced 0 samples.")

    mean_diags = {k: v / max(1, num_steps) for k, v in diag_sums.items()}
    return total_loss / total_samples, total_correct / total_samples, mean_diags


def evaluate_rram_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    updater: RRAMWeightUpdater,
    device: torch.device,
    max_batches: int | None = None,
    time_s: float | None = None,
) -> tuple[float, float]:
    """Evaluate ``model`` with read-time nonidealities without mutating stored state."""
    if not updater.has_active_nonidealities:
        return evaluate_epoch(model, loader, criterion, device, max_batches=max_batches)

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            updater.prepare_forward_weights(apply_read_noise=True, time_s=time_s)
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    updater.prepare_forward_weights(apply_read_noise=False, time_s=time_s)
    if total_samples == 0:
        raise ValueError("Validation DataLoader produced 0 samples.")
    return total_loss / total_samples, total_correct / total_samples


def evaluate_rram_model(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    updater: RRAMWeightUpdater,
    device: torch.device,
    num_classes: int = 10,
    num_prediction_samples: int = 16,
    max_batches: int | None = None,
    time_s: float | None = None,
) -> EvaluationSummary:
    """Evaluate ``model`` on the isolated test set with active read-time nonidealities."""
    if not updater.has_active_nonidealities:
        return evaluate_model(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            num_prediction_samples=num_prediction_samples,
            max_batches=max_batches,
        )

    def _pre_forward_hook(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
        updater.prepare_forward_weights(apply_read_noise=True, time_s=time_s)

    handle = model.register_forward_pre_hook(_pre_forward_hook)
    try:
        summary = evaluate_model(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            num_prediction_samples=num_prediction_samples,
            max_batches=max_batches,
        )
    finally:
        handle.remove()
        updater.prepare_forward_weights(apply_read_noise=False, time_s=time_s)
    return summary


def fit_rram(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: nn.Module,
    updater: RRAMWeightUpdater,
    device: torch.device,
    epochs: int,
    config: dict[str, Any],
    seed: int,
    checkpoint_dir: str | Path | None = None,
    selection_metric: str = "val_accuracy",
    resume_from: str | Path | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    logger: logging.Logger | None = None,
) -> RRAMTrainingResult:
    """Train ``model`` for ``epochs`` using device-constrained RRAM pulse updates."""
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")
    if selection_metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported selection_metric={selection_metric!r}. "
            f"Supported: {SUPPORTED_SELECTION_METRICS}."
        )

    active_metric = selection_metric
    if val_loader is None:
        active_metric = "train_loss" if selection_metric == "val_loss" else "train_accuracy"

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "mean_abs_desired_dw": [],
        "mean_abs_actual_dw": [],
        "mean_pulses_applied": [],
        "nonzero_pulse_fraction": [],
    }
    start_epoch = 1
    best_metric: float | None = None
    best_epoch = 0

    if resume_from is not None:
        ckpt = load_rram_checkpoint(
            resume_from,
            model=model,
            updater=updater,
            map_location=device,
            train_loader=train_loader,
            restore_rng=True,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        loaded_history = ckpt.get("history")
        if isinstance(loaded_history, dict):
            for key in history:
                if key in loaded_history:
                    history[key] = list(loaded_history[key])
        best_metric = ckpt.get("best_metric")
        best_epoch = int(ckpt.get("extra", {}).get("best_epoch", ckpt["epoch"]))

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    best_path = (ckpt_root / "best.pt") if ckpt_root is not None else None
    last_path = (ckpt_root / "last.pt") if ckpt_root is not None else None

    for epoch in range(start_epoch, epochs + 1):
        train_loss, train_acc, diags = train_one_epoch_rram(
            model=model,
            loader=train_loader,
            criterion=criterion,
            updater=updater,
            device=device,
            max_batches=max_train_batches,
        )

        if val_loader is not None:
            if updater.has_active_nonidealities:
                val_loss, val_acc = evaluate_rram_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    updater=updater,
                    device=device,
                    max_batches=max_val_batches,
                )
            else:
                val_loss, val_acc = evaluate_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    max_batches=max_val_batches,
                )
        else:
            val_loss, val_acc = float("nan"), float("nan")

        history["epoch"].append(float(epoch))
        history["train_loss"].append(float(train_loss))
        history["train_accuracy"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_accuracy"].append(float(val_acc))
        history["mean_abs_desired_dw"].append(float(diags["mean_abs_desired_dw"]))
        history["mean_abs_actual_dw"].append(float(diags["mean_abs_actual_dw"]))
        history["mean_pulses_applied"].append(float(diags["mean_pulses_applied"]))
        history["nonzero_pulse_fraction"].append(float(diags["nonzero_pulse_fraction"]))

        metric_lookup = {
            "val_accuracy": val_acc,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "train_loss": train_loss,
        }
        current_metric = float(metric_lookup[active_metric])
        is_best = _is_better_metric(active_metric, current_metric, best_metric)
        if is_best:
            best_metric = current_metric
            best_epoch = epoch

        if ckpt_root is not None:
            extra_meta = {
                "best_epoch": best_epoch,
                "selection_metric": active_metric,
            }
            rng_snapshot = capture_rng_states(train_loader)
            if is_best and best_path is not None:
                save_rram_checkpoint(
                    best_path,
                    model=model,
                    updater=updater,
                    epoch=epoch,
                    history=history,
                    config=config,
                    seed=seed,
                    best_metric=best_metric,
                    extra=extra_meta,
                    rng_states=rng_snapshot,
                )
            if last_path is not None:
                save_rram_checkpoint(
                    last_path,
                    model=model,
                    updater=updater,
                    epoch=epoch,
                    history=history,
                    config=config,
                    seed=seed,
                    best_metric=best_metric,
                    extra=extra_meta,
                    rng_states=rng_snapshot,
                )

        if logger is not None:
            val_msg = (
                f"val_loss={val_loss:.4f} val_acc={val_acc * 100:.2f}%"
                if val_loader is not None
                else "val=disabled"
            )
            logger.info(
                "RRAM Epoch %d/%d | train_loss=%.4f train_acc=%.2f%% | %s | "
                "pulses=%.3f nz=%.1f%%%s",
                epoch,
                epochs,
                train_loss,
                train_acc * 100.0,
                val_msg,
                diags["mean_pulses_applied"],
                diags["nonzero_pulse_fraction"] * 100.0,
                " [BEST]" if is_best else "",
            )

    return RRAMTrainingResult(
        epochs_completed=len(history["epoch"]),
        history=history,
        best_epoch=best_epoch,
        best_metric_name=active_metric,
        best_metric_value=0.0 if best_metric is None else float(best_metric),
        best_checkpoint_path=best_path if best_path and best_path.exists() else None,
        last_checkpoint_path=last_path if last_path and last_path.exists() else None,
    )
