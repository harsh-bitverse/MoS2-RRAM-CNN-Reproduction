"""Inspect extracted MNIST IDX files and optionally display a sample digit."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDX_DIR = PROJECT_ROOT / "data" / "mnist" / "idx"

IMAGE_FILE = IDX_DIR / "train-images-idx3-ubyte"
LABEL_FILE = IDX_DIR / "train-labels-idx1-ubyte"


def read_idx_image_header(image_file: Path) -> tuple[int, int, int, int]:
    """Read and unpack the 16-byte IDX3 image file header."""
    with open(image_file, "rb") as file:
        header = file.read(16)
    if len(header) != 16:
        raise ValueError(f"Invalid IDX image header in {image_file}")
    return struct.unpack(">IIII", header)


def read_idx_label_header(label_file: Path) -> tuple[int, int]:
    """Read and unpack the 8-byte IDX1 label file header."""
    with open(label_file, "rb") as file:
        header = file.read(8)
    if len(header) != 8:
        raise ValueError(f"Invalid IDX label header in {label_file}")
    return struct.unpack(">II", header)


def read_sample(
    image_file: Path,
    label_file: Path,
    index: int = 0,
) -> tuple[np.ndarray, int]:
    """Read a single ``(image, label)`` pair from extracted MNIST IDX files."""
    _, num_images, rows, cols = read_idx_image_header(image_file)
    _, num_labels = read_idx_label_header(label_file)

    if not (0 <= index < min(num_images, num_labels)):
        raise IndexError(
            f"Sample index {index} out of range [0, {min(num_images, num_labels)})"
        )

    image_size = rows * cols
    with open(image_file, "rb") as file:
        file.seek(16 + index * image_size)
        image_bytes = file.read(image_size)

    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape(rows, cols)

    with open(label_file, "rb") as file:
        file.seek(8 + index)
        label = file.read(1)[0]

    return image, int(label)


def inspect_idx(
    image_file: Path | str = IMAGE_FILE,
    label_file: Path | str = LABEL_FILE,
    index: int = 0,
    show: bool = True,
) -> tuple[np.ndarray, int]:
    """Print IDX header/sample metadata and optionally display the sample."""
    img_path = Path(image_file)
    lbl_path = Path(label_file)

    magic, num_images, rows, cols = read_idx_image_header(img_path)
    label_magic, num_labels = read_idx_label_header(lbl_path)
    image, label = read_sample(img_path, lbl_path, index=index)

    print("IMAGE FILE HEADER")
    print("Magic number:", magic)
    print("Number of images:", num_images)
    print("Rows:", rows)
    print("Columns:", cols)

    print("\nLABEL FILE HEADER")
    print("Magic number:", label_magic)
    print("Number of labels:", num_labels)

    print(f"\nSAMPLE IMAGE [{index}]")
    print("Image shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum pixel:", int(image.min()))
    print("Maximum pixel:", int(image.max()))
    print("Label:", label)

    if show:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        ax.imshow(image, cmap="gray")
        ax.set_title(f"MNIST digit [{index}]: {label}")
        ax.axis("off")
        plt.show()
        plt.close(fig)

    return image, label


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for inspecting extracted MNIST IDX files."""
    parser = argparse.ArgumentParser(
        description="Inspect extracted MNIST IDX image and label files."
    )
    parser.add_argument(
        "--image-file",
        type=Path,
        default=IMAGE_FILE,
        help=f"Path to IDX image file (default: {IMAGE_FILE})",
    )
    parser.add_argument(
        "--label-file",
        type=Path,
        default=LABEL_FILE,
        help=f"Path to IDX label file (default: {LABEL_FILE})",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Sample index to inspect (default: 0)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Print header and sample info without opening a matplotlib window.",
    )
    args = parser.parse_args(argv)
    inspect_idx(
        image_file=args.image_file,
        label_file=args.label_file,
        index=args.index,
        show=not args.no_show,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
