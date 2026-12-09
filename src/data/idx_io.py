"""Low-level MNIST IDX binary parser and integrity validator.

Reads existing ``-ubyte`` IDX files directly without downloading or copying
dataset archives.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

MNIST_IMAGE_MAGIC = 2051
MNIST_LABEL_MAGIC = 2049


def read_idx_image_header(image_file: Path | str) -> tuple[int, int, int, int]:
    """Read and validate the 16-byte IDX3 image file header.

    Returns:
        ``(magic, num_images, rows, cols)`` unpacked as big-endian uint32 ints.

    Raises:
        FileNotFoundError: If ``image_file`` does not exist.
        ValueError: If the header is truncated, magic number != 2051, or
            dimensions are non-positive.
    """
    path = Path(image_file)
    if not path.is_file():
        raise FileNotFoundError(f"IDX image file not found: {path}")

    with open(path, "rb") as handle:
        header = handle.read(16)
    if len(header) != 16:
        raise ValueError(
            f"Truncated IDX image header in {path}: expected 16 bytes, got {len(header)}."
        )

    magic, num_images, rows, cols = struct.unpack(">IIII", header)
    if magic != MNIST_IMAGE_MAGIC:
        raise ValueError(
            f"Invalid IDX image magic number in {path}: expected {MNIST_IMAGE_MAGIC}, got {magic}."
        )
    if num_images == 0 or rows == 0 or cols == 0:
        raise ValueError(
            f"Invalid IDX image dimensions in {path}: {(num_images, rows, cols)}."
        )
    return magic, num_images, rows, cols


def read_idx_label_header(label_file: Path | str) -> tuple[int, int]:
    """Read and validate the 8-byte IDX1 label file header.

    Returns:
        ``(magic, num_labels)`` unpacked as big-endian uint32 ints.

    Raises:
        FileNotFoundError: If ``label_file`` does not exist.
        ValueError: If the header is truncated, magic number != 2049, or label
            count is zero.
    """
    path = Path(label_file)
    if not path.is_file():
        raise FileNotFoundError(f"IDX label file not found: {path}")

    with open(path, "rb") as handle:
        header = handle.read(8)
    if len(header) != 8:
        raise ValueError(
            f"Truncated IDX label header in {path}: expected 8 bytes, got {len(header)}."
        )

    magic, num_labels = struct.unpack(">II", header)
    if magic != MNIST_LABEL_MAGIC:
        raise ValueError(
            f"Invalid IDX label magic number in {path}: expected {MNIST_LABEL_MAGIC}, got {magic}."
        )
    if num_labels == 0:
        raise ValueError(f"Invalid IDX label count in {path}: 0.")
    return magic, num_labels


def load_idx_images(image_file: Path | str) -> np.ndarray:
    """Load all images from an IDX3 ``-ubyte`` file as ``(N, H, W)`` uint8."""
    path = Path(image_file)
    _, num_images, rows, cols = read_idx_image_header(path)
    expected_payload_bytes = num_images * rows * cols

    with open(path, "rb") as handle:
        handle.seek(16)
        payload = handle.read()

    if len(payload) != expected_payload_bytes:
        raise ValueError(
            f"Corrupted IDX image payload in {path}: expected {expected_payload_bytes} "
            f"bytes, got {len(payload)}."
        )

    return np.frombuffer(payload, dtype=np.uint8).reshape(num_images, rows, cols).copy()


def load_idx_labels(label_file: Path | str) -> np.ndarray:
    """Load all labels from an IDX1 ``-ubyte`` file as ``(N,)`` uint8."""
    path = Path(label_file)
    _, num_labels = read_idx_label_header(path)

    with open(path, "rb") as handle:
        handle.seek(8)
        payload = handle.read()

    if len(payload) != num_labels:
        raise ValueError(
            f"Corrupted IDX label payload in {path}: expected {num_labels} "
            f"bytes, got {len(payload)}."
        )

    labels = np.frombuffer(payload, dtype=np.uint8).copy()
    if np.any(labels > 9):
        raise ValueError(
            f"Invalid MNIST label values in {path}: expected [0, 9], "
            f"found range [{int(labels.min())}, {int(labels.max())}]."
        )
    return labels
