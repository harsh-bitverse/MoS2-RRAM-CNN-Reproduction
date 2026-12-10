"""Checkpoint serialization and restoration utilities."""

from __future__ import annotations

import random
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def capture_rng_states(train_loader: DataLoader | None = None) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and DataLoader RNG states."""
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = [s.detach().cpu() for s in torch.cuda.get_rng_state_all()]

    dl_gen_state = None
    if train_loader is not None and getattr(train_loader, "generator", None) is not None:
        dl_gen_state = train_loader.generator.get_state().detach().cpu()

    return {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state().detach().cpu(),
        "torch_cuda_rng_state_all": cuda_states,
        "dataloader_generator_state": dl_gen_state,
    }


def restore_rng_states(
    rng_states: dict[str, Any] | None,
    train_loader: DataLoader | None = None,
) -> None:
    """Restore Python, NumPy, PyTorch CPU/CUDA, and DataLoader RNG states."""
    if not rng_states:
        return
    if rng_states.get("python_rng_state") is not None:
        random.setstate(rng_states["python_rng_state"])
    if rng_states.get("numpy_rng_state") is not None:
        np.random.set_state(rng_states["numpy_rng_state"])
    if rng_states.get("torch_cpu_rng_state") is not None:
        torch.set_rng_state(rng_states["torch_cpu_rng_state"].to("cpu"))
    cuda_states = rng_states.get("torch_cuda_rng_state_all")
    if cuda_states is not None and torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        restored = [s.to("cpu") for s in cuda_states[:device_count]]
        if len(restored) == device_count:
            torch.cuda.set_rng_state_all(restored)
    dl_state = rng_states.get("dataloader_generator_state")
    if (
        dl_state is not None
        and train_loader is not None
        and getattr(train_loader, "generator", None) is not None
    ):
        train_loader.generator.set_state(dl_state.to("cpu"))


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict[str, list[float]],
    config: dict[str, Any],
    seed: int,
    best_metric: float | None = None,
    extra: dict[str, Any] | None = None,
    rng_states: dict[str, Any] | None = None,
) -> Path:
    """Save model/optimizer state, epoch, history, config, seed, and RNG states."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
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


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    train_loader: DataLoader | None = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load a checkpoint into ``model``, ``optimizer``, and optionally RNG states."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")

    checkpoint = torch.load(source, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng and "rng_state" in checkpoint:
        restore_rng_states(checkpoint["rng_state"], train_loader=train_loader)
    return checkpoint
