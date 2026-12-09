"""Unit tests for Module 1 MNIST download, extraction, and IDX inspection scripts."""

from __future__ import annotations

import contextlib
import gzip
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import download_mnist, extract_mnist, inspect_idx


class TestMnistScripts(unittest.TestCase):
    """Tests for data/mnist raw download, extraction, and IDX inspection helpers."""

    def test_download_skips_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir)
            filenames = ("dummy-a.gz", "dummy-b.gz")
            for name in filenames:
                (raw_dir / name).write_bytes(b"existing-archive")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                paths = download_mnist.download_mnist(
                    data_dir=raw_dir,
                    files=filenames,
                    base_url="https://invalid.example.invalid/",
                )

            self.assertEqual(len(paths), 2)
            self.assertIn("Already downloaded: dummy-a.gz", stdout.getvalue())

    def test_extract_mnist_roundtrip_and_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_dir = root / "raw"
            idx_dir = root / "idx"
            raw_dir.mkdir(parents=True, exist_ok=True)

            payload = b"mnist-idx-payload"
            archive_name = "sample-ubyte.gz"
            with gzip.open(raw_dir / archive_name, "wb") as gz:
                gz.write(payload)

            extracted = extract_mnist.extract_mnist(
                raw_dir=raw_dir,
                idx_dir=idx_dir,
                archives=(archive_name,),
            )
            self.assertEqual(len(extracted), 1)
            self.assertEqual(extracted[0].read_bytes(), payload)

            # Second invocation skips existing extracted file.
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                extract_mnist.extract_mnist(
                    raw_dir=raw_dir,
                    idx_dir=idx_dir,
                    archives=(archive_name,),
                )
            self.assertIn("Already extracted: sample-ubyte", stdout.getvalue())

    def test_extract_missing_archive_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                extract_mnist.extract_mnist(
                    raw_dir=Path(tmpdir),
                    idx_dir=Path(tmpdir) / "idx",
                    archives=("missing.gz",),
                )

    def test_inspect_existing_idx_dataset(self) -> None:
        img_file = inspect_idx.IMAGE_FILE
        lbl_file = inspect_idx.LABEL_FILE
        self.assertTrue(img_file.exists(), f"Missing {img_file}")
        self.assertTrue(lbl_file.exists(), f"Missing {lbl_file}")

        magic, n_img, rows, cols = inspect_idx.read_idx_image_header(img_file)
        lbl_magic, n_lbl = inspect_idx.read_idx_label_header(lbl_file)
        self.assertEqual((magic, n_img, rows, cols), (2051, 60000, 28, 28))
        self.assertEqual((lbl_magic, n_lbl), (2049, 60000))

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            image, label = inspect_idx.inspect_idx(show=False)

        self.assertEqual(image.shape, (28, 28))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(0 <= label <= 9)
        self.assertIn("Number of images: 60000", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
