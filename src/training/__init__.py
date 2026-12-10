"""Training routines and checkpointing utilities."""

from src.training.checkpoint import (
    capture_rng_states,
    load_checkpoint,
    restore_rng_states,
    save_checkpoint,
)
from src.training.rram_diagnostics import run_pulse_resolution_diagnostic
from src.training.rram_trainer import (
    RRAMTrainingResult,
    evaluate_rram_epoch,
    evaluate_rram_model,
    fit_rram,
    load_rram_checkpoint,
    save_rram_checkpoint,
    train_one_epoch_rram,
)
from src.training.rram_updater import (
    SUPPORTED_PULSE_QUANTIZATIONS,
    PulseUpdateConfig,
    RRAMWeightUpdater,
    UpdateStepDiagnostics,
)
from src.training.trainer import (
    SUPPORTED_LOSSES,
    SUPPORTED_OPTIMIZERS,
    SUPPORTED_SELECTION_METRICS,
    TrainingResult,
    build_loss_function,
    build_optimizer,
    evaluate_epoch,
    fit,
    train_one_epoch,
)

__all__ = [
    "PulseUpdateConfig",
    "RRAMTrainingResult",
    "RRAMWeightUpdater",
    "SUPPORTED_LOSSES",
    "SUPPORTED_OPTIMIZERS",
    "SUPPORTED_PULSE_QUANTIZATIONS",
    "SUPPORTED_SELECTION_METRICS",
    "TrainingResult",
    "UpdateStepDiagnostics",
    "build_loss_function",
    "build_optimizer",
    "capture_rng_states",
    "evaluate_epoch",
    "evaluate_rram_epoch",
    "evaluate_rram_model",
    "fit",
    "fit_rram",
    "load_checkpoint",
    "load_rram_checkpoint",
    "restore_rng_states",
    "run_pulse_resolution_diagnostic",
    "save_checkpoint",
    "save_rram_checkpoint",
    "train_one_epoch",
    "train_one_epoch_rram",
]
