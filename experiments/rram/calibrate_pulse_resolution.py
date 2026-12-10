"""CLI calibration diagnostic for canonical RRAM pulse resolution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.rram.run_rram import (
    DEFAULT_RRAM_CONFIG_CHAIN,
    build_rram_components_from_config,
)
from src.data import create_mnist_dataloaders_from_config
from src.models import build_cnn_from_config
from src.training import build_loss_function, run_pulse_resolution_diagnostic
from src.utils import get_device, load_merged_configs, set_seed


def calibrate_from_config(
    config_path: str | Path | None = None,
    seed: int = 42,
    device_pref: str = "cpu",
) -> dict[str, Any]:
    """Run a single-batch pulse-resolution calibration audit for a given RRAM YAML."""
    paths = list(DEFAULT_RRAM_CONFIG_CHAIN[:-1])
    paths.append(Path(config_path) if config_path is not None else DEFAULT_RRAM_CONFIG_CHAIN[-1])
    cfg = load_merged_configs(paths, overrides={"runtime": {"seed": seed}})

    set_seed(seed, deterministic=True)
    device = get_device(device_pref)

    loaders = create_mnist_dataloaders_from_config(config=cfg)
    inputs, targets = next(iter(loaders.train))
    inputs, targets = inputs.to(device), targets.to(device)

    model = build_cnn_from_config(config=cfg).to(device)
    criterion = build_loss_function("cross_entropy")
    _, _, updater = build_rram_components_from_config(cfg=cfg, model=model, seed=seed)

    report = run_pulse_resolution_diagnostic(model, updater, inputs, targets, criterion)
    report["config_file"] = str(paths[-1])
    report["flatten_dim"] = model.flatten_dim
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-batch RRAM pulse-resolution diagnostic.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)
    report = calibrate_from_config(args.config, seed=args.seed, device_pref=args.device)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
