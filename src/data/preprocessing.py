"""Configurable MNIST image preprocessing (resizing and normalization).

The primary paper reports compressing MNIST inputs from 28x28 to 14x14, but
the exact compression method and pixel normalization are not yet verified
against Supplementary Note II. All options here are configurable and defaults
are explicitly provisional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

SUPPORTED_IMAGE_SIZES = (14, 28)
SUPPORTED_RESIZE_METHODS = (
    "bilinear",
    "bicubic",
    "nearest",
    "area",
    "avg_pool",
    "max_pool",
)
SUPPORTED_NORMALIZATIONS = (
    "none",
    "zero_one",
    "neg_one_one",
    "standardize",
)

# Provisional defaults (not yet verified against Supplementary Note II)
PROVISIONAL_IMAGE_SIZE = 14
PROVISIONAL_RESIZE_METHOD = "bilinear"
PROVISIONAL_NORMALIZATION = "zero_one"
PROVISIONAL_NORM_MEAN = 0.1307
PROVISIONAL_NORM_STD = 0.3081


def _normalize_image_size(image_size: int | tuple[int, int]) -> int:
    """Validate and normalize ``image_size`` to an integer side length."""
    if isinstance(image_size, tuple):
        if len(image_size) != 2 or image_size[0] != image_size[1]:
            raise ValueError(
                f"Expected square image_size, got {image_size}."
            )
        size = int(image_size[0])
    else:
        size = int(image_size)

    if size not in SUPPORTED_IMAGE_SIZES:
        raise ValueError(
            f"Unsupported image_size={size}. Supported sizes: {SUPPORTED_IMAGE_SIZES}."
        )
    return size


@dataclass(frozen=True)
class MNISTPreprocessor:
    """Transform single raw ``(28, 28)`` uint8 MNIST images into float32 tensors.

    Attributes:
        image_size: Output spatial dimension (``28`` or ``14``).
        resize_method: Resizing/downsampling method used when ``image_size == 14``.
            Provisional default: ``"bilinear"``.
        normalization: Pixel scaling/normalization mode:
            - ``"none"``: raw ``[0.0, 255.0]`` float32 pixels.
            - ``"zero_one"``: scaled to ``[0.0, 1.0]`` (provisional default).
            - ``"neg_one_one"``: scaled to ``[-1.0, 1.0]``.
            - ``"standardize"``: ``(x / 255.0 - norm_mean) / norm_std``.
        norm_mean: Mean used when ``normalization == "standardize"``.
        norm_std: Standard deviation used when ``normalization == "standardize"``.
    """

    image_size: int = PROVISIONAL_IMAGE_SIZE
    resize_method: str = PROVISIONAL_RESIZE_METHOD
    normalization: str = PROVISIONAL_NORMALIZATION
    norm_mean: float = PROVISIONAL_NORM_MEAN
    norm_std: float = PROVISIONAL_NORM_STD

    def __post_init__(self) -> None:
        validated_size = _normalize_image_size(self.image_size)
        object.__setattr__(self, "image_size", validated_size)

        method = self.resize_method.strip().lower()
        if method not in SUPPORTED_RESIZE_METHODS:
            raise ValueError(
                f"Unsupported resize_method={self.resize_method!r}. "
                f"Supported: {SUPPORTED_RESIZE_METHODS}."
            )
        object.__setattr__(self, "resize_method", method)

        norm = self.normalization.strip().lower()
        if norm not in SUPPORTED_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported normalization={self.normalization!r}. "
                f"Supported: {SUPPORTED_NORMALIZATIONS}."
            )
        object.__setattr__(self, "normalization", norm)

        if norm == "standardize" and self.norm_std <= 0.0:
            raise ValueError(f"norm_std must be > 0, got {self.norm_std}.")

    def _resize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Resize a ``(1, H, W)`` float32 tensor if ``image_size`` differs."""
        _, height, width = tensor.shape
        if height == self.image_size and width == self.image_size:
            return tensor

        batched = tensor.unsqueeze(0)  # (1, 1, H, W)
        if self.resize_method == "avg_pool":
            kernel = height // self.image_size
            resized = F.avg_pool2d(batched, kernel_size=kernel, stride=kernel)
        elif self.resize_method == "max_pool":
            kernel = height // self.image_size
            resized = F.max_pool2d(batched, kernel_size=kernel, stride=kernel)
        elif self.resize_method in ("bilinear", "bicubic"):
            resized = F.interpolate(
                batched,
                size=(self.image_size, self.image_size),
                mode=self.resize_method,
                align_corners=False,
            )
        else:  # "nearest" or "area"
            resized = F.interpolate(
                batched,
                size=(self.image_size, self.image_size),
                mode=self.resize_method,
            )

        # Prevent bicubic overshoot outside valid raw intensity bounds [0, 255].
        resized = resized.clamp(0.0, 255.0)
        return resized.squeeze(0)

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply configured pixel scaling/normalization to ``[0, 255]`` float32."""
        if self.normalization == "none":
            return tensor
        if self.normalization == "zero_one":
            return tensor / 255.0
        if self.normalization == "neg_one_one":
            return (tensor / 127.5) - 1.0
        # "standardize"
        return ((tensor / 255.0) - self.norm_mean) / self.norm_std

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """Convert a ``(28, 28)`` uint8 NumPy image to ``(1, S, S)`` float32."""
        if image.ndim != 2:
            raise ValueError(f"Expected 2D image array, got shape {image.shape}.")
        tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).to(
            dtype=torch.float32
        )
        tensor = self._resize(tensor)
        return self._normalize(tensor)
