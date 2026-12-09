"""PyTorch Dataset backed directly by extracted MNIST IDX ``-ubyte`` files."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.idx_io import load_idx_images, load_idx_labels
from src.data.preprocessing import MNISTPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IDX_DIR = PROJECT_ROOT / "data" / "mnist" / "idx"


class MNISTIDXDataset(Dataset):
    """PyTorch Dataset reading local extracted MNIST IDX files directly.

    Uses ``train-images-idx3-ubyte`` / ``train-labels-idx1-ubyte`` for ``train=True``
    and ``t10k-images-idx3-ubyte`` / ``t10k-labels-idx1-ubyte`` for ``train=False``.
    Never downloads or duplicates the dataset.
    """

    def __init__(
        self,
        idx_dir: str | Path = DEFAULT_IDX_DIR,
        train: bool = True,
        preprocessor: MNISTPreprocessor | None = None,
    ) -> None:
        super().__init__()
        self.idx_dir = Path(idx_dir)
        self.train = bool(train)
        self.preprocessor = (
            preprocessor if preprocessor is not None else MNISTPreprocessor()
        )

        prefix = "train" if self.train else "t10k"
        self.image_file = self.idx_dir / f"{prefix}-images-idx3-ubyte"
        self.label_file = self.idx_dir / f"{prefix}-labels-idx1-ubyte"

        self.images = load_idx_images(self.image_file)
        self.labels = load_idx_labels(self.label_file)

        if len(self.images) != len(self.labels):
            raise ValueError(
                f"Image/label count mismatch for {prefix} split: "
                f"{len(self.images)} images vs {len(self.labels)} labels."
            )

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_tensor = self.preprocessor(self.images[index])
        label = int(self.labels[index])
        return image_tensor, label
