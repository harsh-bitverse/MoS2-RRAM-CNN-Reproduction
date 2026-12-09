"""Compute device selection and environment diagnostics (CUDA / CPU)."""

from __future__ import annotations

from typing import Any

import torch


def get_device(preferred: str = "auto") -> torch.device:
    """Select a PyTorch compute device.

    Args:
        preferred: ``"auto"`` (select CUDA when available, else CPU), ``"cpu"``,
            or a CUDA device specifier such as ``"cuda"`` or ``"cuda:0"``.

    Returns:
        Selected ``torch.device``.

    Raises:
        ValueError: If ``preferred`` is not a recognized device specification.
        RuntimeError: If a CUDA device is explicitly requested when CUDA is
            unavailable.
    """
    choice = preferred.strip().lower()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if choice == "cpu":
        return torch.device("cpu")

    if choice == "cuda" or choice.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{preferred}', but CUDA is not available."
            )
        device = torch.device(choice)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(
                f"Requested CUDA index {device.index}, but only "
                f"{torch.cuda.device_count()} device(s) available."
            )
        return device

    raise ValueError(
        f"Unsupported device preference '{preferred}'. Use 'auto', 'cpu', or 'cuda[:idx]'."
    )


def get_device_info(device: torch.device | None = None) -> dict[str, Any]:
    """Return a summary dictionary describing the selected compute device."""
    target = device if device is not None else get_device("auto")
    info: dict[str, Any] = {
        "device": str(target),
        "type": target.type,
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": None,
    }
    if target.type == "cuda" and torch.cuda.is_available():
        idx = target.index if target.index is not None else torch.cuda.current_device()
        info["gpu_name"] = torch.cuda.get_device_name(idx)
    return info
