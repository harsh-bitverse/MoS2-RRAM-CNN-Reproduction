"""Unit tests for Module 1 infrastructure utilities (config, seed, device, logging)."""

from __future__ import annotations

import logging
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.utils import (
    PROJECT_ROOT,
    get_device,
    get_device_info,
    load_config,
    resolve_path,
    set_seed,
    setup_logger,
)


class TestConfigUtils(unittest.TestCase):
    """Tests for YAML configuration loading and path resolution."""

    def test_load_default_base_config(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg["project"]["name"], "MoS2-RRAM-CNN-Reproduction")
        self.assertEqual(cfg["runtime"]["seed"], 42)
        self.assertEqual(cfg["paths"]["mnist_idx_dir"], "data/mnist/idx")

    def test_load_config_with_overrides(self) -> None:
        cfg = load_config(overrides={"runtime": {"seed": 123}})
        self.assertEqual(cfg["runtime"]["seed"], 123)
        self.assertEqual(cfg["runtime"]["device"], "auto")

    def test_missing_config_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_config(PROJECT_ROOT / "configs" / "does_not_exist.yaml")

    def test_non_mapping_yaml_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_cfg = Path(tmpdir) / "bad.yaml"
            bad_cfg.write_text("- item1\n- item2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_cfg)

    def test_resolve_path(self) -> None:
        resolved = resolve_path("data/mnist/idx")
        self.assertEqual(resolved, (PROJECT_ROOT / "data" / "mnist" / "idx").resolve())


class TestSeedUtils(unittest.TestCase):
    """Tests for deterministic seeding utilities."""

    def test_set_seed_reproducibility(self) -> None:
        set_seed(77, deterministic=True)
        py_a = [random.random() for _ in range(4)]
        np_a = np.random.rand(4)
        th_a = torch.rand(4)

        set_seed(77, deterministic=True)
        py_b = [random.random() for _ in range(4)]
        np_b = np.random.rand(4)
        th_b = torch.rand(4)

        self.assertEqual(py_a, py_b)
        np.testing.assert_array_equal(np_a, np_b)
        self.assertTrue(torch.equal(th_a, th_b))

        if hasattr(torch.backends, "cudnn"):
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.benchmark)

    def test_negative_seed_raises(self) -> None:
        with self.assertRaises(ValueError):
            set_seed(-1)


class TestDeviceUtils(unittest.TestCase):
    """Tests for CUDA/CPU device selection utilities."""

    def test_cpu_selection(self) -> None:
        device = get_device("cpu")
        self.assertEqual(device.type, "cpu")

    def test_auto_selection_and_info(self) -> None:
        device = get_device("auto")
        expected_type = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(device.type, expected_type)

        info = get_device_info(device)
        self.assertEqual(info["type"], expected_type)
        self.assertIn("torch_version", info)
        self.assertIn("cuda_available", info)

    def test_invalid_device_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_device("tpu")


class TestLoggingUtils(unittest.TestCase):
    """Tests for lightweight logger configuration."""

    def test_logger_no_duplicate_handlers_and_file_output(self) -> None:
        logger_name = "test_mos2_rram_module1"
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "run.log"
            logger1 = setup_logger(logger_name, level="DEBUG", log_file=log_path)
            logger2 = setup_logger(logger_name, level="INFO", log_file=log_path)

            self.assertIs(logger1, logger2)
            self.assertEqual(len(logger2.handlers), 2)

            logger2.info("module1 smoke log")
            for handler in list(logger2.handlers):
                handler.flush()
                handler.close()
                if isinstance(handler, logging.FileHandler):
                    logger2.removeHandler(handler)

            content = log_path.read_text(encoding="utf-8")
            self.assertIn("module1 smoke log", content)


if __name__ == "__main__":
    unittest.main()
