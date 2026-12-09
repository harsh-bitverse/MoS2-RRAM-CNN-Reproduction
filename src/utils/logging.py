"""Lightweight structured console and optional file logging utilities."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def _parse_level(level: str | int) -> int:
    """Convert a string or integer log level into a ``logging`` level."""
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(level.upper())
    if not isinstance(resolved, int):
        raise ValueError(f"Invalid log level: {level!r}")
    return resolved


def setup_logger(
    name: str = "mos2_rram",
    level: str | int = "INFO",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Configure and return a logger without duplicating handlers.

    Args:
        name: Logger name.
        level: Logging level (e.g., ``"INFO"``, ``"DEBUG"``, or ``logging.INFO``).
        log_file: Optional file path to also write log records.

    Returns:
        Configured ``logging.Logger``.
    """
    logger = logging.getLogger(name)
    numeric_level = _parse_level(level)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    ):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        target = Path(log_file).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        existing_files = {
            Path(h.baseFilename).resolve()
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        }
        if target not in existing_files:
            file_handler = logging.FileHandler(target, encoding="utf-8")
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    for handler in logger.handlers:
        handler.setLevel(numeric_level)

    return logger
