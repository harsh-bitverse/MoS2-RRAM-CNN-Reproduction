"""Reproducible train/validation/test DataLoader pipeline for MNIST IDX data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from src.data.mnist_dataset import DEFAULT_IDX_DIR, MNISTIDXDataset
from src.data.preprocessing import (
    PROVISIONAL_IMAGE_SIZE,
    PROVISIONAL_NORM_MEAN,
    PROVISIONAL_NORM_STD,
    PROVISIONAL_NORMALIZATION,
    PROVISIONAL_RESIZE_METHOD,
    MNISTPreprocessor,
)
from src.utils.config import PROJECT_ROOT, load_config, resolve_path
from src.utils.seed import seed_worker

DEFAULT_MNIST_CONFIG_PATH = PROJECT_ROOT / "configs" / "mnist.yaml"

# Provisional defaults; not yet verified against the paper or Supplementary Note II.
PROVISIONAL_BATCH_SIZE = 64
PROVISIONAL_VAL_FRACTION = 0.1


@dataclass(frozen=True)
class MNISTDataLoaders:
    """Container holding separate train, optional validation, and test DataLoaders."""

    train: DataLoader
    val: DataLoader | None
    test: DataLoader
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]


def split_train_val_indices(
    num_train: int,
    val_fraction: float = PROVISIONAL_VAL_FRACTION,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Create disjoint, reproducible train and validation indices from ``0..num_train-1``.

    Test data is never included in this split.
    """
    if num_train <= 0:
        raise ValueError(f"num_train must be positive, got {num_train}.")
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError(
            f"val_fraction must be in [0.0, 1.0), got {val_fraction}."
        )
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}.")

    val_size = int(round(num_train * val_fraction))
    if val_fraction > 0.0 and val_size == 0:
        val_size = 1
    if val_size >= num_train:
        raise ValueError(
            f"val_fraction={val_fraction} leaves 0 training samples out of {num_train}."
        )

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_train, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]
    return train_indices, val_indices


def _build_loader(
    dataset: MNISTIDXDataset | Subset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    shuffle_seed: int | None = None,
) -> DataLoader:
    """Construct a PyTorch DataLoader with reproducible shuffling/workers."""
    generator = None
    if shuffle and shuffle_seed is not None:
        generator = torch.Generator().manual_seed(shuffle_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )


def create_mnist_dataloaders(
    idx_dir: str | Path = DEFAULT_IDX_DIR,
    preprocessor: MNISTPreprocessor | None = None,
    batch_size: int = PROVISIONAL_BATCH_SIZE,
    val_fraction: float = PROVISIONAL_VAL_FRACTION,
    split_seed: int = 42,
    shuffle_train: bool = True,
    shuffle_seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> MNISTDataLoaders:
    """Build strictly separated train, validation, and test DataLoaders for MNIST.

    - ``train`` and ``val`` are drawn exclusively from the 60,000-sample training split.
    - ``test`` is always loaded separately from ``t10k-*-ubyte`` with ``shuffle=False``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}.")

    active_preprocessor = (
        preprocessor if preprocessor is not None else MNISTPreprocessor()
    )

    full_train_dataset = MNISTIDXDataset(
        idx_dir=idx_dir,
        train=True,
        preprocessor=active_preprocessor,
    )
    test_dataset = MNISTIDXDataset(
        idx_dir=idx_dir,
        train=False,
        preprocessor=active_preprocessor,
    )

    train_idx, val_idx = split_train_val_indices(
        num_train=len(full_train_dataset),
        val_fraction=val_fraction,
        seed=split_seed,
    )

    train_subset = Subset(full_train_dataset, train_idx)
    train_loader = _build_loader(
        train_subset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle_seed=shuffle_seed,
    )

    val_loader: DataLoader | None = None
    if val_idx:
        val_subset = Subset(full_train_dataset, val_idx)
        val_loader = _build_loader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    test_loader = _build_loader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return MNISTDataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        train_indices=tuple(train_idx),
        val_indices=tuple(val_idx),
    )


def create_mnist_dataloaders_from_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> MNISTDataLoaders:
    """Load YAML configuration (default ``configs/mnist.yaml``) and build DataLoaders."""
    if config is not None:
        cfg = config
    else:
        target_cfg = (
            Path(config_path) if config_path is not None else DEFAULT_MNIST_CONFIG_PATH
        )
        cfg = load_config(target_cfg, overrides=overrides)

    paths_cfg = cfg.get("paths", {})
    data_cfg = cfg.get("data", {})
    runtime_cfg = cfg.get("runtime", {})

    idx_dir = resolve_path(paths_cfg.get("mnist_idx_dir", "data/mnist/idx"))
    default_seed = int(runtime_cfg.get("seed", 42))

    raw_q_bits = data_cfg.get("input_quantization_bits", None)
    preprocessor = MNISTPreprocessor(
        image_size=data_cfg.get("image_size", PROVISIONAL_IMAGE_SIZE),
        resize_method=data_cfg.get("resize_method", PROVISIONAL_RESIZE_METHOD),
        normalization=data_cfg.get("normalization", PROVISIONAL_NORMALIZATION),
        norm_mean=float(data_cfg.get("norm_mean", PROVISIONAL_NORM_MEAN)),
        norm_std=float(data_cfg.get("norm_std", PROVISIONAL_NORM_STD)),
        input_quantization_bits=int(raw_q_bits) if raw_q_bits is not None else None,
    )

    return create_mnist_dataloaders(
        idx_dir=idx_dir,
        preprocessor=preprocessor,
        batch_size=int(data_cfg.get("batch_size", PROVISIONAL_BATCH_SIZE)),
        val_fraction=float(data_cfg.get("val_fraction", PROVISIONAL_VAL_FRACTION)),
        split_seed=int(data_cfg.get("split_seed", default_seed)),
        shuffle_train=bool(data_cfg.get("shuffle_train", True)),
        shuffle_seed=int(data_cfg.get("shuffle_seed", default_seed)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", False)),
    )
