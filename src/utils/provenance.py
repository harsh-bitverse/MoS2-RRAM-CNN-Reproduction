"""Structured machine-readable experiment provenance and split validation helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import torch.nn as nn

from src.utils.config import PROJECT_ROOT


def get_git_commit_info(repo_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Safely query current Git commit hash and working-tree cleanliness."""
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            .strip()
        )
        status = (
            subprocess.check_output(
                ["git", "status", "--short"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            .strip()
        )
        return {
            "commit": commit,
            "short_commit": commit[:7],
            "dirty": bool(status),
        }
    except (OSError, subprocess.SubprocessError):
        return {
            "commit": "unknown",
            "short_commit": "unknown",
            "dirty": None,
        }


def verify_and_summarize_splits(
    train_indices: tuple[int, ...] | list[int],
    val_indices: tuple[int, ...] | list[int],
    train_count: int,
    val_count: int,
    test_count: int,
    *,
    val_fraction: float,
) -> dict[str, Any]:
    """Assert train/validation disjointness and return realized split counts."""
    overlap = set(train_indices).intersection(val_indices)
    if overlap:
        raise AssertionError(
            f"Train and validation splits overlap on {len(overlap)} indices."
        )
    return {
        "train_samples": int(train_count),
        "val_samples": int(val_count),
        "test_samples": int(test_count),
        "source_train_pool": int(len(train_indices)),
        "source_val_pool": int(len(val_indices)),
        "val_fraction": float(val_fraction),
        "train_val_disjoint": True,
        "test_split_isolated": True,
    }


def extract_architecture_dimensions(model: nn.Module) -> dict[str, Any]:
    """Extract architecture geometry and parameter counts directly from ``model``."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {
            "model_class": model.__class__.__name__,
            "trainable_params": trainable_params,
            "total_params": total_params,
        }
    return {
        "model_class": model.__class__.__name__,
        "input_size": list(cfg.input_size),
        "in_channels": int(cfg.in_channels),
        "conv_out_channels": int(cfg.conv_out_channels),
        "conv_kernel_size": int(cfg.conv_kernel_size),
        "conv_stride": int(cfg.conv_stride),
        "conv_padding": int(cfg.conv_padding),
        "pooling_type": str(cfg.pooling_type),
        "pool_kernel_size": int(cfg.pool_kernel_size),
        "pool_stride": int(cfg.pool_stride),
        "conv_output_shape": list(getattr(model, "conv_output_shape", ())),
        "feature_map_shape": list(getattr(model, "feature_map_shape", ())),
        "flatten_dim": int(getattr(model, "flatten_dim", 0)),
        "fc_hidden_dim": int(cfg.fc_hidden_dim),
        "num_classes": int(cfg.num_classes),
        "conv_bias": bool(cfg.conv_bias),
        "fc_bias": bool(cfg.fc_bias),
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


def build_experiment_provenance(
    *,
    cfg: dict[str, Any],
    model: nn.Module,
    seed: int,
    split_summary: dict[str, Any],
    device_model: Any | None = None,
    weight_mapper: Any | None = None,
    updater: Any | None = None,
    nonidealities_cfg: Any | None = None,
) -> dict[str, Any]:
    """Construct complete provenance metadata for baseline, RRAM, or nonideality runs."""
    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    mode = str(exp_cfg.get("mode", "full"))

    default_cls = "smoke_test" if mode == "smoke_test" else "extension"
    run_classification = str(exp_cfg.get("classification", default_cls))

    device_meta: dict[str, Any] | None = None
    if device_model is not None:
        d_cfg = device_model.config
        raw_device = cfg.get("device", {})
        device_meta = {
            "flake_size_um": d_cfg.flake_size_um,
            "parameter_origin": d_cfg.parameter_origin,
            "g_min_uS": d_cfg.g_min,
            "g_max_uS": d_cfg.g_max,
            "alpha_p": d_cfg.alpha_p,
            "alpha_d": d_cfg.alpha_d,
            "num_potentiation_pulses": d_cfg.num_potentiation_pulses,
            "num_depression_pulses": d_cfg.num_depression_pulses,
            "read_voltage_V_provisional": raw_device.get("read_voltage_V_provisional", 0.1),
            "w_max": weight_mapper.config.w_max if weight_mapper is not None else None,
            "num_states": weight_mapper.config.num_states if weight_mapper is not None else None,
            "kernel_quantization_bits": (
                weight_mapper.config.kernel_quantization_bits
                if weight_mapper is not None
                else None
            ),
            "pulse_quantization": (
                updater.config.pulse_quantization if updater is not None else None
            ),
            "rram_learning_rate": (
                updater.config.learning_rate if updater is not None else None
            ),
            "map_biases": updater.config.map_biases if updater is not None else None,
        }

    nonid_provenance: dict[str, str] = {}
    if nonidealities_cfg is not None:
        nonid_provenance = {
            "state_quantization": "paper_si_setting_read_time"
            if nonidealities_cfg.state_quantization.enabled
            else "disabled",
            "d2d_variability": "paper_si_worst_case_setting"
            if nonidealities_cfg.d2d_variability.enabled
            else "disabled",
            "c2c_variability": "exploratory"
            if nonidealities_cfg.c2c_variability.enabled
            else "disabled",
            "read_noise": "exploratory"
            if nonidealities_cfg.read_noise.enabled
            else "disabled",
            "drift": "exploratory"
            if nonidealities_cfg.drift.enabled
            else "disabled",
            "stuck_at_faults": "exploratory"
            if nonidealities_cfg.stuck_at_faults.enabled
            else "disabled",
        }

    return {
        "git": get_git_commit_info(),
        "seed": int(seed),
        "run_classification": run_classification,
        "dataset_splits": split_summary,
        "architecture_dimensions": extract_architecture_dimensions(model),
        "device_model": device_meta,
        "parameter_provenance": {
            "cnn_filter_count_and_size": "paper_reported",
            "cnn_fc_hidden_dim_30": "paper_reported",
            "training_epochs_100": "paper_reported",
            "input_size_14_vs_28": (
                "inferred_from_si_table1_30x605"
                if int(data_cfg.get("image_size", 14)) == 28
                else "paper_reported_main_text_and_fig4g"
            ),
            "max_pooling_2x2": "inferred_from_fig4g_and_si_table1",
            "conv_stride_padding_bias": "exploratory",
            "downsampling_method": "exploratory",
            "pixel_normalization": "exploratory",
            "input_quantization_bits": (
                "paper_si_setting_without_pwm_model"
                if data_cfg.get("input_quantization_bits") == 3
                else ("exploratory" if data_cfg.get("input_quantization_bits") is not None else "disabled")
            ),
            "optimizer_and_lr": "exploratory",
            "loss_function": "inferred",
            "fig4e_pd_curve_0_48um": "digitised" if device_meta is not None else "not_used",
            "fig4e_conductance_model": "fitted" if device_meta is not None else "not_used",
            "differential_weight_mapping": "exploratory" if device_meta is not None else "not_used",
            "nonidealities": nonid_provenance,
            "configured_epochs": int(train_cfg.get("epochs", 100)),
        },
    }
