"""Shared infrastructure utilities: configuration, seeding, device, and logging."""

from src.utils.config import PROJECT_ROOT, load_config, load_merged_configs, resolve_path
from src.utils.device import get_device, get_device_info
from src.utils.logging import setup_logger
from src.utils.provenance import (
    build_experiment_provenance,
    extract_architecture_dimensions,
    get_git_commit_info,
    verify_and_summarize_splits,
)
from src.utils.seed import seed_worker, set_seed

__all__ = [
    "PROJECT_ROOT",
    "build_experiment_provenance",
    "extract_architecture_dimensions",
    "get_device",
    "get_device_info",
    "get_git_commit_info",
    "load_config",
    "load_merged_configs",
    "resolve_path",
    "seed_worker",
    "set_seed",
    "setup_logger",
    "verify_and_summarize_splits",
]
