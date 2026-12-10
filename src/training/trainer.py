"""Baseline floating-point CNN training and validation loops."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.checkpoint import (
    capture_rng_states,
    load_checkpoint,
    save_checkpoint,
)

SUPPORTED_LOSSES = ("cross_entropy",)
SUPPORTED_OPTIMIZERS = ("adam", "sgd")
SUPPORTED_SELECTION_METRICS = ("val_accuracy", "val_loss")


@dataclass
class TrainingResult:
    """Summary returned after a training run finishes."""

    epochs_completed: int
    history: dict[str, list[float]]
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    best_checkpoint_path: Path | None
    last_checkpoint_path: Path | None


def build_loss_function(name: str = "cross_entropy") -> nn.Module:
    """Create the configured PyTorch loss function."""
    key = name.strip().lower()
    if key == "cross_entropy":
        return nn.CrossEntropyLoss()
    raise ValueError(
        f"Unsupported loss_function={name!r}. Supported: {SUPPORTED_LOSSES}."
    )


def build_optimizer(
    model: nn.Module,
    name: str = "adam",
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
    """Create the configured optimizer for ``model`` parameters."""
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")

    key = name.strip().lower()
    if key == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    if key == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    raise ValueError(
        f"Unsupported optimizer={name!r}. Supported: {SUPPORTED_OPTIMIZERS}."
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
    grad_clip_norm: float | None = None,
) -> tuple[float, float]:
    """Run one training epoch and return ``(average_loss, accuracy)``."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training DataLoader produced 0 samples.")
    return total_loss / total_samples, total_correct / total_samples


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Evaluate ``model`` without gradient tracking; return ``(loss, accuracy)``."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Validation DataLoader produced 0 samples.")
    return total_loss / total_samples, total_correct / total_samples


def _is_better_metric(
    metric_name: str,
    candidate: float,
    best_so_far: float | None,
) -> bool:
    """Return True if ``candidate`` improves upon ``best_so_far``."""
    if best_so_far is None:
        return True
    if metric_name.endswith("loss"):
        return candidate < best_so_far
    return candidate > best_so_far


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    config: dict[str, Any],
    seed: int,
    checkpoint_dir: str | Path | None = None,
    selection_metric: str = "val_accuracy",
    resume_from: str | Path | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    grad_clip_norm: float | None = None,
    logger: logging.Logger | None = None,
) -> TrainingResult:
    """Train ``model`` for ``epochs`` with validation and checkpoint management."""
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
        if logger is not None:
            logger.warning(
                "No validation loader provided; selecting best checkpoint by %s.",
                active_metric,
            )

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    start_epoch = 1
    best_metric: float | None = None
    best_epoch = 0

    if resume_from is not None:
        ckpt = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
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
        extra = ckpt.get("extra", {})
        best_epoch = int(extra.get("best_epoch", ckpt["epoch"]))
        if logger is not None:
            logger.info(
                "Resumed from %s (completed epoch %d, next epoch %d).",
                resume_from,
                ckpt["epoch"],
                start_epoch,
            )

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    best_path = (ckpt_root / "best.pt") if ckpt_root is not None else None
    last_path = (ckpt_root / "last.pt") if ckpt_root is not None else None

    for epoch in range(start_epoch, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_batches=max_train_batches,
            grad_clip_norm=grad_clip_norm,
        )

        if val_loader is not None:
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
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    history=history,
                    config=config,
                    seed=seed,
                    best_metric=best_metric,
                    extra=extra_meta,
                    rng_states=rng_snapshot,
                )
            if last_path is not None:
                save_checkpoint(
                    last_path,
                    model=model,
                    optimizer=optimizer,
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
                "Epoch %d/%d | train_loss=%.4f train_acc=%.2f%% | %s%s",
                epoch,
                epochs,
                train_loss,
                train_acc * 100.0,
                val_msg,
                " [BEST]" if is_best else "",
            )

    return TrainingResult(
        epochs_completed=len(history["epoch"]),
        history=history,
        best_epoch=best_epoch,
        best_metric_name=active_metric,
        best_metric_value=0.0 if best_metric is None else float(best_metric),
        best_checkpoint_path=best_path if best_path and best_path.exists() else None,
        last_checkpoint_path=last_path if last_path and last_path.exists() else None,
    )
