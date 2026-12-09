"""MoS2 RRAM experimental data, digitisation, conductance update, and fitting utilities."""

from src.device.conductance_model import (
    RRAMConductanceConfig,
    RRAMConductanceModel,
)
from src.device.experimental_data import (
    ALLOWED_EXPERIMENTAL_STATUSES,
    DEFAULT_DEVICE_DATA_DIR,
    DEFAULT_FIG4E_CSV,
    REQUIRED_CSV_COLUMNS,
    SUPPORTED_DIRECTIONS,
    SUPPORTED_FLAKE_SIZES_UM,
    ExperimentalCurveDataset,
    ExperimentalPulseRecord,
    describe_flake_availability,
    load_experimental_csv,
    save_experimental_csv,
)
from src.device.fitting import (
    LinearBranchFit,
    NonlinearDeviceFit,
    analyze_experimental_dataset,
    compute_asymmetry,
    compute_r2,
    compute_rmse,
    fit_linear_branch,
    fit_nonlinear_pd,
    plot_experimental_vs_fitted,
)
from src.device.weight_mapping import (
    DifferentialWeightMapper,
    WeightMappingConfig,
)

__all__ = [
    "ALLOWED_EXPERIMENTAL_STATUSES",
    "DEFAULT_DEVICE_DATA_DIR",
    "DEFAULT_FIG4E_CSV",
    "DifferentialWeightMapper",
    "ExperimentalCurveDataset",
    "ExperimentalPulseRecord",
    "LinearBranchFit",
    "NonlinearDeviceFit",
    "REQUIRED_CSV_COLUMNS",
    "RRAMConductanceConfig",
    "RRAMConductanceModel",
    "SUPPORTED_DIRECTIONS",
    "SUPPORTED_FLAKE_SIZES_UM",
    "WeightMappingConfig",
    "analyze_experimental_dataset",
    "compute_asymmetry",
    "compute_r2",
    "compute_rmse",
    "describe_flake_availability",
    "fit_linear_branch",
    "fit_nonlinear_pd",
    "load_experimental_csv",
    "plot_experimental_vs_fitted",
    "save_experimental_csv",
]
