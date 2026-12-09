"""Download raw MNIST archives into ``data/mnist/raw/``.

Preserves existing archives without re-downloading them.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "mnist" / "raw"

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def download_mnist(
    data_dir: Path | str = DATA_DIR,
    files: Iterable[str] = FILES,
    base_url: str = BASE_URL,
) -> list[Path]:
    """Download compressed MNIST archives if they are not already present.

    Args:
        data_dir: Target directory for ``.gz`` archives.
        files: Archive filenames to download.
        base_url: Base URL hosting the MNIST archives.

    Returns:
        List of local file paths corresponding to ``files``.
    """
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for filename in files:
        url = base_url + filename
        destination = target_dir / filename

        if destination.exists():
            print(f"Already downloaded: {filename}")
            saved_paths.append(destination)
            continue

        print(f"Downloading: {filename}")
        urlretrieve(url, destination)
        print(f"Saved to: {destination}")
        saved_paths.append(destination)

    return saved_paths


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for downloading raw MNIST archives."""
    parser = argparse.ArgumentParser(
        description="Download raw MNIST .gz archives if not already present."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory to store raw .gz files (default: {DATA_DIR})",
    )
    args = parser.parse_args(argv)
    download_mnist(data_dir=args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
