"""Extract raw MNIST ``.gz`` archives into IDX ``.ubyte`` files.

Preserves already-extracted IDX files without overwriting them.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "mnist" / "raw"
IDX_DIR = PROJECT_ROOT / "data" / "mnist" / "idx"

ARCHIVES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def extract_mnist(
    raw_dir: Path | str = RAW_DIR,
    idx_dir: Path | str = IDX_DIR,
    archives: Iterable[str] = ARCHIVES,
) -> list[Path]:
    """Decompress MNIST ``.gz`` archives into ``idx_dir``.

    Args:
        raw_dir: Directory containing downloaded ``.gz`` archives.
        idx_dir: Destination directory for extracted ``-ubyte`` IDX files.
        archives: Archive filenames to extract.

    Returns:
        List of extracted IDX file paths.

    Raises:
        FileNotFoundError: If a required ``.gz`` archive is missing.
    """
    source_dir = Path(raw_dir)
    target_dir = Path(idx_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    extracted_paths: list[Path] = []
    for archive_name in archives:
        compressed_path = source_dir / archive_name
        output_name = archive_name.removesuffix(".gz")
        output_path = target_dir / output_name

        if not compressed_path.exists():
            raise FileNotFoundError(f"Missing archive: {compressed_path}")

        if output_path.exists():
            print(f"Already extracted: {output_name}")
            extracted_paths.append(output_path)
            continue

        print(f"Extracting: {archive_name}")
        with gzip.open(compressed_path, "rb") as source:
            with open(output_path, "wb") as destination:
                shutil.copyfileobj(source, destination)

        print(f"Saved: {output_path}")
        extracted_paths.append(output_path)

    return extracted_paths


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for extracting MNIST archives."""
    parser = argparse.ArgumentParser(
        description="Extract raw MNIST .gz archives to IDX format."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR,
        help=f"Directory containing .gz archives (default: {RAW_DIR})",
    )
    parser.add_argument(
        "--idx-dir",
        type=Path,
        default=IDX_DIR,
        help=f"Directory for extracted IDX files (default: {IDX_DIR})",
    )
    args = parser.parse_args(argv)
    extract_mnist(raw_dir=args.raw_dir, idx_dir=args.idx_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
