"""Configurable baseline CNN architecture for MNIST classification.

Architecture reported in the primary paper (Nature Communications 2022,
DOI: 10.1038/s41467-022-30519-w):
- Input: 14x14 compressed MNIST image (1 channel)
- 1 convolutional layer: 5 filters of size 7x7
- 2 fully connected layers: 30 hidden neurons -> 10 output classes

Topological details not explicitly stated in the main paper (convolution
stride, padding, pooling presence, activation functions, bias usage) are kept
explicitly configurable with provisional engineering defaults and must be
verified against Supplementary Note II and Supplementary Figs. S22-S24 before
claiming exact reproduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.utils.config import PROJECT_ROOT, load_config

DEFAULT_CNN_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_cnn.yaml"

SUPPORTED_ACTIVATIONS = ("relu", "sigmoid", "tanh", "leaky_relu", "none")
SUPPORTED_POOLING_TYPES = ("none", "max", "avg")


def _parse_hw(value: int | tuple[int, int] | list[int], name: str) -> tuple[int, int]:
    """Normalize an integer or 2-element sequence into ``(height, width)``."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must have 2 elements, got {value!r}.")
        h, w = int(value[0]), int(value[1])
    else:
        h = w = int(value)
    if h <= 0 or w <= 0:
        raise ValueError(f"{name} dimensions must be positive, got {(h, w)}.")
    return h, w


def _build_activation(name: str) -> nn.Module:
    """Create an activation module from a supported name."""
    key = name.strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "tanh":
        return nn.Tanh()
    if key == "leaky_relu":
        return nn.LeakyReLU()
    if key == "none":
        return nn.Identity()
    raise ValueError(
        f"Unsupported activation {name!r}. Supported: {SUPPORTED_ACTIVATIONS}."
    )


def _compute_conv2d_output_hw(
    in_hw: tuple[int, int],
    kernel_size: int,
    stride: int,
    padding: int,
) -> tuple[int, int]:
    """Compute spatial ``(H_out, W_out)`` after a 2D convolution."""
    h_in, w_in = in_hw
    h_out = ((h_in + 2 * padding - kernel_size) // stride) + 1
    w_out = ((w_in + 2 * padding - kernel_size) // stride) + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(
            "Invalid convolution geometry producing non-positive spatial size "
            f"{(h_out, w_out)} for input={in_hw}, kernel={kernel_size}, "
            f"stride={stride}, padding={padding}."
        )
    return h_out, w_out


def _compute_pool2d_output_hw(
    in_hw: tuple[int, int],
    kernel_size: int,
    stride: int,
) -> tuple[int, int]:
    """Compute spatial ``(H_out, W_out)`` after a 2D pooling layer."""
    h_in, w_in = in_hw
    h_out = ((h_in - kernel_size) // stride) + 1
    w_out = ((w_in - kernel_size) // stride) + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(
            "Invalid pooling geometry producing non-positive spatial size "
            f"{(h_out, w_out)} for input={in_hw}, pool_kernel={kernel_size}, "
            f"pool_stride={stride}."
        )
    return h_out, w_out


@dataclass(frozen=True)
class MoS2CNNConfig:
    """Validated configuration for :class:`MoS2BaselineCNN`.

    Paper-reported values:
    - ``in_channels=1``, ``input_size=(14, 14)``
    - ``conv_out_channels=5``, ``conv_kernel_size=7``
    - ``fc_hidden_dim=30``, ``num_classes=10``

    Provisional defaults (pending Supplementary Note II / Figs. S22-S24):
    - ``conv_stride=1``, ``conv_padding=0``
    - ``conv_activation="relu"``, ``fc_activation="relu"``
    - ``pooling_type="none"`` (disabled)
    - ``conv_bias=True``, ``fc_bias=True``
    """

    in_channels: int = 1
    input_size: int | tuple[int, int] = 14
    conv_out_channels: int = 5
    conv_kernel_size: int = 7
    conv_stride: int = 1
    conv_padding: int = 0
    conv_activation: str = "relu"
    conv_bias: bool = True
    pooling_type: str | None = "none"
    pool_kernel_size: int = 2
    pool_stride: int | None = None
    fc_hidden_dim: int = 30
    fc_activation: str = "relu"
    fc_bias: bool = True
    num_classes: int = 10

    def __post_init__(self) -> None:
        hw = _parse_hw(self.input_size, "input_size")
        object.__setattr__(self, "input_size", hw)

        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {self.in_channels}.")
        if self.conv_out_channels <= 0:
            raise ValueError(
                f"conv_out_channels must be > 0, got {self.conv_out_channels}."
            )
        if self.conv_kernel_size <= 0:
            raise ValueError(
                f"conv_kernel_size must be > 0, got {self.conv_kernel_size}."
            )
        if self.conv_stride <= 0:
            raise ValueError(f"conv_stride must be > 0, got {self.conv_stride}.")
        if self.conv_padding < 0:
            raise ValueError(f"conv_padding must be >= 0, got {self.conv_padding}.")
        if self.fc_hidden_dim <= 0:
            raise ValueError(f"fc_hidden_dim must be > 0, got {self.fc_hidden_dim}.")
        if self.num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {self.num_classes}.")

        conv_act = self.conv_activation.strip().lower()
        fc_act = self.fc_activation.strip().lower()
        if conv_act not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported conv_activation={self.conv_activation!r}. "
                f"Supported: {SUPPORTED_ACTIVATIONS}."
            )
        if fc_act not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported fc_activation={self.fc_activation!r}. "
                f"Supported: {SUPPORTED_ACTIVATIONS}."
            )
        object.__setattr__(self, "conv_activation", conv_act)
        object.__setattr__(self, "fc_activation", fc_act)

        pool_type = "none" if self.pooling_type is None else self.pooling_type.strip().lower()
        if pool_type not in SUPPORTED_POOLING_TYPES:
            raise ValueError(
                f"Unsupported pooling_type={self.pooling_type!r}. "
                f"Supported: {SUPPORTED_POOLING_TYPES}."
            )
        object.__setattr__(self, "pooling_type", pool_type)

        if self.pool_kernel_size <= 0:
            raise ValueError(
                f"pool_kernel_size must be > 0, got {self.pool_kernel_size}."
            )
        resolved_pool_stride = (
            self.pool_kernel_size if self.pool_stride is None else int(self.pool_stride)
        )
        if resolved_pool_stride <= 0:
            raise ValueError(
                f"pool_stride must be > 0, got {resolved_pool_stride}."
            )
        object.__setattr__(self, "pool_stride", resolved_pool_stride)

        # Validate resulting feature map geometry eagerly.
        conv_hw = _compute_conv2d_output_hw(
            hw,
            kernel_size=self.conv_kernel_size,
            stride=self.conv_stride,
            padding=self.conv_padding,
        )
        if pool_type != "none":
            _compute_pool2d_output_hw(
                conv_hw,
                kernel_size=self.pool_kernel_size,
                stride=resolved_pool_stride,
            )


@dataclass(frozen=True)
class LayerSummary:
    """Summary entry for a single layer in the model."""

    name: str
    layer_type: str
    output_shape: tuple[int, ...]
    trainable_params: int
    total_params: int


@dataclass(frozen=True)
class ModelSummary:
    """Structured summary of model layers, output shapes, and parameter counts."""

    input_shape: tuple[int, ...]
    layers: tuple[LayerSummary, ...]
    trainable_params: int
    non_trainable_params: int
    total_params: int

    def format_table(self) -> str:
        """Render a human-readable ASCII summary table."""
        header = (
            f"{'Layer':<14} {'Type':<14} {'Output Shape':<20} "
            f"{'Trainable':>10} {'Total':>10}"
        )
        sep = "-" * len(header)
        lines = [f"Input shape: {self.input_shape}", sep, header, sep]
        for layer in self.layers:
            lines.append(
                f"{layer.name:<14} {layer.layer_type:<14} "
                f"{str(layer.output_shape):<20} "
                f"{layer.trainable_params:>10,d} {layer.total_params:>10,d}"
            )
        lines.extend(
            [
                sep,
                f"Trainable parameters:     {self.trainable_params:,d}",
                f"Non-trainable parameters: {self.non_trainable_params:,d}",
                f"Total parameters:         {self.total_params:,d}",
            ]
        )
        return "\n".join(lines)


class MoS2BaselineCNN(nn.Module):
    """Configurable 1-conv + 2-FC CNN following the main paper specification.

    Interpreted topology: ``Conv -> Activation -> [Optional Pool] -> Flatten ->
    FC(30) -> Activation -> FC(10)``.
    Returns raw classification logits (no softmax applied in ``forward``).
    """

    def __init__(self, config: MoS2CNNConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else MoS2CNNConfig()
        cfg = self.config

        self.conv1 = nn.Conv2d(
            in_channels=cfg.in_channels,
            out_channels=cfg.conv_out_channels,
            kernel_size=cfg.conv_kernel_size,
            stride=cfg.conv_stride,
            padding=cfg.conv_padding,
            bias=cfg.conv_bias,
        )
        self.conv_act = _build_activation(cfg.conv_activation)

        conv_hw = _compute_conv2d_output_hw(
            cfg.input_size,
            kernel_size=cfg.conv_kernel_size,
            stride=cfg.conv_stride,
            padding=cfg.conv_padding,
        )
        self.conv_output_shape = (cfg.conv_out_channels, *conv_hw)

        if cfg.pooling_type == "max":
            self.pool: nn.Module | None = nn.MaxPool2d(
                kernel_size=cfg.pool_kernel_size,
                stride=cfg.pool_stride,
            )
            feat_hw = _compute_pool2d_output_hw(
                conv_hw,
                kernel_size=cfg.pool_kernel_size,
                stride=cfg.pool_stride,
            )
        elif cfg.pooling_type == "avg":
            self.pool = nn.AvgPool2d(
                kernel_size=cfg.pool_kernel_size,
                stride=cfg.pool_stride,
            )
            feat_hw = _compute_pool2d_output_hw(
                conv_hw,
                kernel_size=cfg.pool_kernel_size,
                stride=cfg.pool_stride,
            )
        else:
            self.pool = None
            feat_hw = conv_hw

        self.feature_map_shape = (cfg.conv_out_channels, *feat_hw)
        self.flatten = nn.Flatten()
        self.flatten_dim = cfg.conv_out_channels * feat_hw[0] * feat_hw[1]

        self.fc1 = nn.Linear(self.flatten_dim, cfg.fc_hidden_dim, bias=cfg.fc_bias)
        self.fc_act = _build_activation(cfg.fc_activation)
        self.fc2 = nn.Linear(cfg.fc_hidden_dim, cfg.num_classes, bias=cfg.fc_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for input batch ``(B, C_in, H_in, W_in)``."""
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}."
            )
        expected_tail = (self.config.in_channels, *self.config.input_size)
        if tuple(x.shape[1:]) != expected_tail:
            raise ValueError(
                f"Expected input sample shape {expected_tail}, got {tuple(x.shape[1:])}."
            )

        out = self.conv1(x)
        out = self.conv_act(out)
        if self.pool is not None:
            out = self.pool(out)
        out = self.flatten(out)
        out = self.fc1(out)
        out = self.fc_act(out)
        out = self.fc2(out)
        return out

    def summary(self, batch_size: int = 1) -> ModelSummary:
        """Return a structured layer-by-layer summary for ``batch_size``."""
        return summarize_model(self, batch_size=batch_size)


def summarize_model(
    model: MoS2BaselineCNN,
    batch_size: int = 1,
) -> ModelSummary:
    """Run a lightweight no-grad forward pass to record layer shapes and param counts."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    cfg = model.config
    input_shape = (batch_size, cfg.in_channels, *cfg.input_size)
    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    dtype = first_param.dtype if first_param is not None else torch.float32

    records: list[LayerSummary] = []
    hooks = []

    def _make_hook(layer_name: str):
        def _hook(module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total = sum(p.numel() for p in module.parameters())
            records.append(
                LayerSummary(
                    name=layer_name,
                    layer_type=module.__class__.__name__,
                    output_shape=tuple(output.shape),
                    trainable_params=trainable,
                    total_params=total,
                )
            )

        return _hook

    for name, child in model.named_children():
        if child is not None:
            hooks.append(child.register_forward_hook(_make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(input_shape, device=device, dtype=dtype)
            model(dummy)
    finally:
        for handle in hooks:
            handle.remove()
        model.train(was_training)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return ModelSummary(
        input_shape=input_shape,
        layers=tuple(records),
        trainable_params=trainable_params,
        non_trainable_params=total_params - trainable_params,
        total_params=total_params,
    )


def build_cnn_from_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> MoS2BaselineCNN:
    """Build :class:`MoS2BaselineCNN` from YAML config (default ``configs/model_cnn.yaml``)."""
    if config is not None:
        cfg_dict = config
    else:
        target = Path(config_path) if config_path is not None else DEFAULT_CNN_CONFIG_PATH
        cfg_dict = load_config(target, overrides=overrides)

    model_cfg_raw = cfg_dict.get("model", cfg_dict)
    if not isinstance(model_cfg_raw, dict):
        raise ValueError("Model configuration section must be a mapping.")

    use_bias_default = model_cfg_raw.get("use_bias", True)
    cnn_cfg = MoS2CNNConfig(
        in_channels=int(model_cfg_raw.get("in_channels", 1)),
        input_size=model_cfg_raw.get("input_size", 14),
        conv_out_channels=int(model_cfg_raw.get("conv_out_channels", 5)),
        conv_kernel_size=int(model_cfg_raw.get("conv_kernel_size", 7)),
        conv_stride=int(model_cfg_raw.get("conv_stride", 1)),
        conv_padding=int(model_cfg_raw.get("conv_padding", 0)),
        conv_activation=str(model_cfg_raw.get("conv_activation", "relu")),
        conv_bias=bool(model_cfg_raw.get("conv_bias", use_bias_default)),
        pooling_type=model_cfg_raw.get("pooling_type", "none"),
        pool_kernel_size=int(model_cfg_raw.get("pool_kernel_size", 2)),
        pool_stride=model_cfg_raw.get("pool_stride", None),
        fc_hidden_dim=int(model_cfg_raw.get("fc_hidden_dim", 30)),
        fc_activation=str(model_cfg_raw.get("fc_activation", "relu")),
        fc_bias=bool(model_cfg_raw.get("fc_bias", use_bias_default)),
        num_classes=int(model_cfg_raw.get("num_classes", 10)),
    )
    return MoS2BaselineCNN(cnn_cfg)
