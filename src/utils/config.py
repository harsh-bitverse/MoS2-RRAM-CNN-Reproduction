"""Minimal YAML configuration loading and path resolution helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overrides`` onto a copy of ``base``."""
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file and apply optional dictionary overrides.

    Args:
        config_path: Path to a YAML file. Defaults to ``configs/base.yaml``.
        overrides: Optional nested mapping of keys to override after loading.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        ValueError: If the YAML root document is not a mapping.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration root in {path} must be a mapping, got {type(data).__name__}."
        )

    if overrides:
        return _deep_merge(data, overrides)
    return data


def load_merged_configs(
    config_paths: list[str | Path] | tuple[str | Path, ...],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and deep-merge multiple YAML configuration files in order."""
    merged: dict[str, Any] = {}
    for cfg_path in config_paths:
        loaded = load_config(cfg_path)
        merged = _deep_merge(merged, loaded)
    if overrides:
        merged = _deep_merge(merged, overrides)
    return merged


def resolve_path(path_value: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve a relative configuration path against ``base_dir``."""
    path = Path(path_value)
    return path if path.is_absolute() else (base_dir / path).resolve()
