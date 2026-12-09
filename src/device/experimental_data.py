"""Experimental RRAM conductance data schema, CSV I/O, and provenance validation.

Strictly separates experimentally measured / paper-digitised data from synthetic
test fixtures and fitted numerical model outputs.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEVICE_DATA_DIR = PROJECT_ROOT / "data" / "device_characteristics"
DEFAULT_FIG4E_CSV = DEFAULT_DEVICE_DATA_DIR / "fig4e_mos2_0.48um_pd.csv"

SUPPORTED_DIRECTIONS = ("potentiation", "depression")
SUPPORTED_FLAKE_SIZES_UM = (0.48, 1.20, 2.40)
ALLOWED_EXPERIMENTAL_STATUSES = ("digitised_experimental", "measured_experimental")

REQUIRED_CSV_COLUMNS = (
    "flake_size_um",
    "direction",
    "pulse_index",
    "global_pulse_number",
    "applied_voltage_V",
    "pulse_width_ns",
    "current_uA",
    "read_voltage_V",
    "conductance_value",
    "conductance_units",
    "source_figure",
    "digitisation_method",
    "uncertainty",
    "uncertainty_units",
    "data_status",
    "provenance_notes",
)


@dataclass(frozen=True)
class ExperimentalPulseRecord:
    """Single experimentally measured or paper-digitised P/D pulse record."""

    flake_size_um: float
    direction: str
    pulse_index: int
    global_pulse_number: int
    applied_voltage_V: float
    pulse_width_ns: float
    current_uA: float
    read_voltage_V: float
    conductance_value: float
    conductance_units: str
    source_figure: str
    digitisation_method: str
    uncertainty: float
    uncertainty_units: str
    data_status: str
    provenance_notes: str

    def __post_init__(self) -> None:
        if self.flake_size_um <= 0.0:
            raise ValueError(
                f"flake_size_um must be positive, got {self.flake_size_um}."
            )
        direction = self.direction.strip().lower()
        if direction not in SUPPORTED_DIRECTIONS:
            raise ValueError(
                f"direction must be one of {SUPPORTED_DIRECTIONS}, got {self.direction!r}."
            )
        object.__setattr__(self, "direction", direction)

        if self.pulse_index <= 0:
            raise ValueError(f"pulse_index must be >= 1, got {self.pulse_index}.")
        if self.global_pulse_number <= 0:
            raise ValueError(
                f"global_pulse_number must be >= 1, got {self.global_pulse_number}."
            )
        if self.pulse_width_ns <= 0.0:
            raise ValueError(
                f"pulse_width_ns must be > 0, got {self.pulse_width_ns}."
            )
        if not np.isfinite(self.current_uA):
            raise ValueError(f"current_uA must be finite, got {self.current_uA}.")
        if self.read_voltage_V <= 0.0:
            raise ValueError(
                f"read_voltage_V must be > 0, got {self.read_voltage_V}."
            )
        if not np.isfinite(self.conductance_value) or self.conductance_value < 0.0:
            raise ValueError(
                f"conductance_value must be finite and >= 0, got {self.conductance_value}."
            )
        if not self.conductance_units.strip():
            raise ValueError("conductance_units must not be empty.")
        if not self.source_figure.strip():
            raise ValueError("source_figure must not be empty.")
        if not self.digitisation_method.strip():
            raise ValueError("digitisation_method must not be empty.")
        if self.uncertainty < 0.0 or not np.isfinite(self.uncertainty):
            raise ValueError(
                f"uncertainty must be finite and >= 0, got {self.uncertainty}."
            )
        status = self.data_status.strip().lower()
        if status not in ALLOWED_EXPERIMENTAL_STATUSES:
            raise ValueError(
                f"data_status must be one of {ALLOWED_EXPERIMENTAL_STATUSES}, "
                f"got {self.data_status!r}. Synthetic data must not be stored as experimental."
            )
        object.__setattr__(self, "data_status", status)


@dataclass(frozen=True)
class ExperimentalCurveDataset:
    """Validated collection of experimental potentiation/depression records."""

    records: tuple[ExperimentalPulseRecord, ...]

    def __post_init__(self) -> None:
        if not self.records:
            raise ValueError("ExperimentalCurveDataset cannot be empty.")

    @property
    def flake_sizes_um(self) -> tuple[float, ...]:
        """Sorted unique flake sizes present in the dataset."""
        return tuple(sorted({rec.flake_size_um for rec in self.records}))

    @property
    def conductance_units(self) -> str:
        """Conductance units shared by records in the dataset."""
        units = {rec.conductance_units for rec in self.records}
        if len(units) != 1:
            raise ValueError(f"Inconsistent conductance units in dataset: {units}.")
        return next(iter(units))

    def filter(
        self,
        direction: str | None = None,
        flake_size_um: float | None = None,
    ) -> list[ExperimentalPulseRecord]:
        """Filter records by direction and/or flake size, ordered by pulse_index."""
        items = list(self.records)
        if flake_size_um is not None:
            items = [r for r in items if np.isclose(r.flake_size_um, flake_size_um)]
        if direction is not None:
            target_dir = direction.strip().lower()
            if target_dir not in SUPPORTED_DIRECTIONS:
                raise ValueError(
                    f"Unsupported direction={direction!r}; expected {SUPPORTED_DIRECTIONS}."
                )
            items = [r for r in items if r.direction == target_dir]
        return sorted(items, key=lambda r: r.pulse_index)

    def arrays(
        self,
        direction: str,
        flake_size_um: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pulse_indices, conductances)`` arrays for one direction."""
        subset = self.filter(direction=direction, flake_size_um=flake_size_um)
        if not subset:
            raise ValueError(
                f"No records found for direction={direction!r}, flake_size_um={flake_size_um}."
            )
        pulses = np.array([r.pulse_index for r in subset], dtype=np.float64)
        conductances = np.array([r.conductance_value for r in subset], dtype=np.float64)
        return pulses, conductances


def save_experimental_csv(
    records: Sequence[ExperimentalPulseRecord],
    csv_path: str | Path,
) -> Path:
    """Validate and serialize experimental pulse records to CSV."""
    if not records:
        raise ValueError("Cannot write an empty experimental record sequence.")
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REQUIRED_CSV_COLUMNS))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))
    return target


def load_experimental_csv(csv_path: str | Path) -> ExperimentalCurveDataset:
    """Load and strictly validate an experimental conductance CSV file."""
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"Experimental data CSV not found: {source}")

    with open(source, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {source} has no header row.")
        missing = [col for col in REQUIRED_CSV_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV file {source} is missing required columns: {missing}."
            )

        records: list[ExperimentalPulseRecord] = []
        for row_num, row in enumerate(reader, start=2):
            try:
                records.append(
                    ExperimentalPulseRecord(
                        flake_size_um=float(row["flake_size_um"]),
                        direction=str(row["direction"]),
                        pulse_index=int(row["pulse_index"]),
                        global_pulse_number=int(row["global_pulse_number"]),
                        applied_voltage_V=float(row["applied_voltage_V"]),
                        pulse_width_ns=float(row["pulse_width_ns"]),
                        current_uA=float(row["current_uA"]),
                        read_voltage_V=float(row["read_voltage_V"]),
                        conductance_value=float(row["conductance_value"]),
                        conductance_units=str(row["conductance_units"]),
                        source_figure=str(row["source_figure"]),
                        digitisation_method=str(row["digitisation_method"]),
                        uncertainty=float(row["uncertainty"]),
                        uncertainty_units=str(row["uncertainty_units"]),
                        data_status=str(row["data_status"]),
                        provenance_notes=str(row["provenance_notes"]),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid experimental record at {source}:{row_num}: {exc}"
                ) from exc

    return ExperimentalCurveDataset(tuple(records))


def describe_flake_availability(data_dir: Path | str = DEFAULT_DEVICE_DATA_DIR) -> dict[float, dict[str, str | bool]]:
    """Report experimental P/D curve availability across the paper's flake sizes."""
    root = Path(data_dir)
    fig4e = root / "fig4e_mos2_0.48um_pd.csv"
    return {
        0.48: {
            "pd_curve_available": fig4e.is_file(),
            "csv_path": str(fig4e) if fig4e.is_file() else "",
            "notes": "Digitised from Fig. 4e (Nature Communications 2022, 0.48 um flake).",
        },
        1.20: {
            "pd_curve_available": False,
            "csv_path": "",
            "notes": (
                "Pending/unavailable in primary paper & SI: only DC I-V (Fig. 3b), "
                "Vset/Vreset histograms (Fig. S12), and HRS/LRS 0.6 V currents (Fig. S24) reported."
            ),
        },
        2.40: {
            "pd_curve_available": False,
            "csv_path": "",
            "notes": (
                "Pending/unavailable in primary paper & SI: only DC I-V (Fig. 3c), "
                "Vset/Vreset histograms (Fig. S12), and HRS/LRS 0.6 V currents (Fig. S24) reported."
            ),
        },
    }
