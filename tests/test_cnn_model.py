"""Unit tests for Module 3 configurable baseline CNN architecture."""

from __future__ import annotations

import unittest

import torch

from src.models import (
    MoS2BaselineCNN,
    MoS2CNNConfig,
    build_cnn_from_config,
    summarize_model,
)
from src.utils import get_device


class TestMoS2BaselineCNN(unittest.TestCase):
    """Verify construction, tensor shapes, parameter counts, and device support."""

    def test_default_construction_and_dimensions(self) -> None:
        model = build_cnn_from_config()
        self.assertIsInstance(model, MoS2BaselineCNN)
        self.assertEqual(model.config.input_size, (14, 14))
        self.assertEqual(model.conv_output_shape, (5, 8, 8))
        self.assertEqual(model.feature_map_shape, (5, 8, 8))
        self.assertEqual(model.flatten_dim, 320)
        self.assertIsNone(model.pool)

    def test_forward_pass_batch_processing_and_output_shape(self) -> None:
        model = build_cnn_from_config()
        model.eval()
        with torch.no_grad():
            for batch_size in (1, 8, 64):
                x = torch.randn(batch_size, 1, 14, 14)
                logits = model(x)
                self.assertEqual(logits.shape, (batch_size, 10))
                self.assertEqual(logits.dtype, torch.float32)

    def test_parameter_count_and_summary(self) -> None:
        model = build_cnn_from_config()
        summary = summarize_model(model, batch_size=64)

        self.assertEqual(summary.input_shape, (64, 1, 14, 14))
        self.assertEqual(summary.trainable_params, 10190)
        self.assertEqual(summary.non_trainable_params, 0)
        self.assertEqual(summary.total_params, 10190)

        by_name = {layer.name: layer for layer in summary.layers}
        self.assertEqual(by_name["conv1"].output_shape, (64, 5, 8, 8))
        self.assertEqual(by_name["conv1"].trainable_params, 250)
        self.assertEqual(by_name["conv_act"].output_shape, (64, 5, 8, 8))
        self.assertEqual(by_name["flatten"].output_shape, (64, 320))
        self.assertEqual(by_name["fc1"].output_shape, (64, 30))
        self.assertEqual(by_name["fc1"].trainable_params, 9630)
        self.assertEqual(by_name["fc_act"].output_shape, (64, 30))
        self.assertEqual(by_name["fc2"].output_shape, (64, 10))
        self.assertEqual(by_name["fc2"].trainable_params, 310)
        self.assertIn("Total parameters:         10,190", summary.format_table())

    def test_configurable_28x28_pooling_stride_padding_and_no_bias(self) -> None:
        cfg = MoS2CNNConfig(
            input_size=28,
            conv_stride=1,
            conv_padding=1,
            pooling_type="max",
            pool_kernel_size=2,
            conv_activation="tanh",
            fc_activation="sigmoid",
            conv_bias=False,
            fc_bias=False,
        )
        model = MoS2BaselineCNN(cfg)
        # Conv(28, k=7, s=1, p=1) -> 24x24; MaxPool(2) -> 12x12; flatten=5*12*12=720
        self.assertEqual(model.conv_output_shape, (5, 24, 24))
        self.assertEqual(model.feature_map_shape, (5, 12, 12))
        self.assertEqual(model.flatten_dim, 720)

        summary = model.summary(batch_size=4)
        # 5*1*7*7 (245) + 720*30 (21600) + 30*10 (300) = 22145
        self.assertEqual(summary.total_params, 22145)
        self.assertEqual(summary.layers[-1].output_shape, (4, 10))

    def test_cpu_and_cuda_compatibility(self) -> None:
        cpu_model = build_cnn_from_config().to(torch.device("cpu"))
        cpu_out = cpu_model(torch.zeros(2, 1, 14, 14, device="cpu"))
        self.assertEqual(cpu_out.device.type, "cpu")
        self.assertEqual(cpu_out.shape, (2, 10))

        if torch.cuda.is_available():
            cuda_device = get_device("cuda")
            cuda_model = build_cnn_from_config().to(cuda_device)
            with torch.no_grad():
                cuda_out = cuda_model(torch.zeros(2, 1, 14, 14, device=cuda_device))
            self.assertEqual(cuda_out.device.type, "cuda")
            self.assertEqual(cuda_out.shape, (2, 10))

    def test_invalid_configurations_and_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            MoS2CNNConfig(conv_stride=0)
        with self.assertRaises(ValueError):
            MoS2CNNConfig(conv_padding=-1)
        with self.assertRaises(ValueError):
            MoS2CNNConfig(conv_activation="gelu")
        with self.assertRaises(ValueError):
            MoS2CNNConfig(pooling_type="stochastic")
        with self.assertRaises(ValueError):
            MoS2CNNConfig(input_size=5, conv_kernel_size=7, conv_padding=0)
        with self.assertRaises(ValueError):
            MoS2CNNConfig(
                input_size=14,
                conv_kernel_size=7,
                conv_stride=4,
                pooling_type="avg",
                pool_kernel_size=3,
            )

        model = build_cnn_from_config()
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 1, 28, 28))  # wrong spatial size for 14x14 model
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 14, 14))  # non-4D input


if __name__ == "__main__":
    unittest.main()
