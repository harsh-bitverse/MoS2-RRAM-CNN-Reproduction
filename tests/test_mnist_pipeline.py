"""Unit tests for Module 2 PyTorch MNIST IDX Dataset, preprocessing, and DataLoaders."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data import (
    DEFAULT_IDX_DIR,
    MNISTIDXDataset,
    MNISTPreprocessor,
    SUPPORTED_RESIZE_METHODS,
    create_mnist_dataloaders,
    create_mnist_dataloaders_from_config,
    load_idx_images,
    load_idx_labels,
    split_train_val_indices,
)


def _write_idx_images(path: Path, images: np.ndarray, magic: int = 2051) -> None:
    n, rows, cols = images.shape
    with open(path, "wb") as handle:
        handle.write(struct.pack(">IIII", magic, n, rows, cols))
        handle.write(images.astype(np.uint8).tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray, magic: int = 2049) -> None:
    n = len(labels)
    with open(path, "wb") as handle:
        handle.write(struct.pack(">II", magic, n))
        handle.write(labels.astype(np.uint8).tobytes())


class TestMNISTIDXDatasetAndPreprocessing(unittest.TestCase):
    """Verify dataset lengths, shapes, dtypes, label bounds, and normalizations."""

    def test_train_and_test_dataset_lengths_and_sample_properties(self) -> None:
        train_ds = MNISTIDXDataset(
            idx_dir=DEFAULT_IDX_DIR,
            train=True,
            preprocessor=MNISTPreprocessor(image_size=28, normalization="zero_one"),
        )
        test_ds = MNISTIDXDataset(
            idx_dir=DEFAULT_IDX_DIR,
            train=False,
            preprocessor=MNISTPreprocessor(image_size=28, normalization="zero_one"),
        )

        self.assertEqual(len(train_ds), 60000)
        self.assertEqual(len(test_ds), 10000)

        img, label = train_ds[0]
        self.assertIsInstance(img, torch.Tensor)
        self.assertEqual(img.shape, (1, 28, 28))
        self.assertEqual(img.dtype, torch.float32)
        self.assertIsInstance(label, int)
        self.assertTrue(0 <= label <= 9)

        self.assertTrue(np.all((train_ds.labels >= 0) & (train_ds.labels <= 9)))
        self.assertTrue(np.all((test_ds.labels >= 0) & (test_ds.labels <= 9)))

    def test_28_and_14_dimensions_across_resize_methods(self) -> None:
        ds_28 = MNISTIDXDataset(
            idx_dir=DEFAULT_IDX_DIR,
            train=False,
            preprocessor=MNISTPreprocessor(image_size=28, normalization="zero_one"),
        )
        img_28, _ = ds_28[0]
        self.assertEqual(img_28.shape, (1, 28, 28))

        raw_img = ds_28.images[0]
        for method in SUPPORTED_RESIZE_METHODS:
            prep_14 = MNISTPreprocessor(
                image_size=14,
                resize_method=method,
                normalization="zero_one",
            )
            img_14 = prep_14(raw_img)
            self.assertEqual(img_14.shape, (1, 14, 14), msg=f"method={method}")
            self.assertEqual(img_14.dtype, torch.float32)
            self.assertGreaterEqual(float(img_14.min()), 0.0)
            self.assertLessEqual(float(img_14.max()), 1.0)

    def test_pixel_ranges_for_supported_normalizations(self) -> None:
        raw = np.array([[0, 255] * 14] * 28, dtype=np.uint8)

        out_none = MNISTPreprocessor(image_size=28, normalization="none")(raw)
        self.assertAlmostEqual(float(out_none.min()), 0.0, places=5)
        self.assertAlmostEqual(float(out_none.max()), 255.0, places=5)

        out_zero_one = MNISTPreprocessor(image_size=28, normalization="zero_one")(raw)
        self.assertAlmostEqual(float(out_zero_one.min()), 0.0, places=5)
        self.assertAlmostEqual(float(out_zero_one.max()), 1.0, places=5)

        out_neg_one = MNISTPreprocessor(image_size=28, normalization="neg_one_one")(raw)
        self.assertAlmostEqual(float(out_neg_one.min()), -1.0, places=5)
        self.assertAlmostEqual(float(out_neg_one.max()), 1.0, places=5)

        out_std = MNISTPreprocessor(
            image_size=28,
            normalization="standardize",
            norm_mean=0.1307,
            norm_std=0.3081,
        )(raw)
        expected_min = (0.0 - 0.1307) / 0.3081
        expected_max = (1.0 - 0.1307) / 0.3081
        self.assertAlmostEqual(float(out_std.min()), expected_min, places=4)
        self.assertAlmostEqual(float(out_std.max()), expected_max, places=4)

    def test_invalid_preprocessing_options_raise(self) -> None:
        with self.assertRaises(ValueError):
            MNISTPreprocessor(image_size=16)
        with self.assertRaises(ValueError):
            MNISTPreprocessor(resize_method="lanczos")
        with self.assertRaises(ValueError):
            MNISTPreprocessor(normalization="unknown")
        with self.assertRaises(ValueError):
            MNISTPreprocessor(normalization="standardize", norm_std=0.0)


class TestMNISTDataLoadersAndSplitting(unittest.TestCase):
    """Verify DataLoader batching, config loading, and reproducible disjoint splits."""

    def test_reproducible_and_disjoint_train_val_split(self) -> None:
        tr1, va1 = split_train_val_indices(num_train=60000, val_fraction=0.1, seed=42)
        tr2, va2 = split_train_val_indices(num_train=60000, val_fraction=0.1, seed=42)
        tr3, va3 = split_train_val_indices(num_train=60000, val_fraction=0.1, seed=99)

        self.assertEqual(len(tr1), 54000)
        self.assertEqual(len(va1), 6000)
        self.assertEqual(tr1, tr2)
        self.assertEqual(va1, va2)
        self.assertNotEqual(va1, va3)
        self.assertTrue(set(tr1).isdisjoint(set(va1)))
        self.assertEqual(len(set(tr1) | set(va1)), 60000)

    def test_dataloaders_from_config_shapes_and_isolation(self) -> None:
        loaders = create_mnist_dataloaders_from_config()

        self.assertIsNotNone(loaders.val)
        self.assertEqual(len(loaders.train.dataset), 54000)
        self.assertEqual(len(loaders.val.dataset), 6000)
        self.assertEqual(len(loaders.test.dataset), 10000)
        self.assertTrue(set(loaders.train_indices).isdisjoint(set(loaders.val_indices)))

        train_x, train_y = next(iter(loaders.train))
        val_x, val_y = next(iter(loaders.val))
        test_x, test_y = next(iter(loaders.test))

        for batch_x, batch_y in ((train_x, train_y), (val_x, val_y), (test_x, test_y)):
            self.assertEqual(batch_x.shape, (64, 1, 14, 14))
            self.assertEqual(batch_x.dtype, torch.float32)
            self.assertEqual(batch_y.shape, (64,))
            self.assertEqual(batch_y.dtype, torch.int64)
            self.assertTrue(bool(torch.all((batch_y >= 0) & (batch_y <= 9))))

    def test_zero_val_fraction_disables_val_loader(self) -> None:
        loaders = create_mnist_dataloaders(
            idx_dir=DEFAULT_IDX_DIR,
            preprocessor=MNISTPreprocessor(image_size=28, normalization="zero_one"),
            batch_size=32,
            val_fraction=0.0,
        )
        self.assertIsNone(loaders.val)
        self.assertEqual(len(loaders.train.dataset), 60000)
        self.assertEqual(len(loaders.test.dataset), 10000)

        batch_x, batch_y = next(iter(loaders.train))
        self.assertEqual(batch_x.shape, (32, 1, 28, 28))
        self.assertEqual(batch_y.shape, (32,))


class TestIDXIntegrityAndMalformedFiles(unittest.TestCase):
    """Verify strict error handling on missing or malformed IDX files."""

    def test_missing_idx_files_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                MNISTIDXDataset(idx_dir=Path(tmpdir), train=True)

    def test_invalid_magic_and_truncated_payload_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_img = root / "bad-magic-images"
            _write_idx_images(bad_img, np.zeros((2, 28, 28), dtype=np.uint8), magic=9999)
            with self.assertRaises(ValueError):
                load_idx_images(bad_img)

            trunc_lbl = root / "trunc-labels"
            with open(trunc_lbl, "wb") as handle:
                handle.write(struct.pack(">II", 2049, 5))
                handle.write(b"\x00\x01")  # only 2 of 5 labels
            with self.assertRaises(ValueError):
                load_idx_labels(trunc_lbl)

    def test_out_of_range_label_and_count_mismatch_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_idx_images(
                root / "train-images-idx3-ubyte",
                np.zeros((3, 28, 28), dtype=np.uint8),
            )
            _write_idx_labels(
                root / "train-labels-idx1-ubyte",
                np.array([0, 1], dtype=np.uint8),  # 2 labels vs 3 images
            )
            with self.assertRaises(ValueError):
                MNISTIDXDataset(idx_dir=root, train=True)

            bad_lbl = root / "bad-range-labels"
            _write_idx_labels(bad_lbl, np.array([0, 12], dtype=np.uint8))
            with self.assertRaises(ValueError):
                load_idx_labels(bad_lbl)


if __name__ == "__main__":
    unittest.main()
