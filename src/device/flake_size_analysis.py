"""Comparative quantitative analysis across MoS2 RRAM flake sizes (0.48, 1.20, 2.40 um).

Maintains strict separation between:
- directly reported values (e.g., SI Fig. S12 switching voltage mean/std, N=50),
- digitised measurements (0.48 um Fig. 4e P/D curve),
- visual estimates (SI Fig. S24 0.6 V HRS/LRS currents where raw tables & N are absent),
- derived statistics (CV%, 95% confidence intervals when N is known, on/off separation),
- unavailable data (1.20 um and 2.40 um P/D pulse curves and CNN simulations),
- explicitly labelled hypothetical sensitivity inputs (never mixed with experimental data).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scipy import stats

from src.device.conductance_model import RRAMConductanceConfig, RRAMConductanceModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FLAKE_COMPARISON_CSV = (
    PROJECT_ROOT / "data" / "device_characteristics" / "flake_size_comparison.csv"
)

ALLOWED_EVIDENCE_STATUSES = (
    "directly_reported",
    "digitised",
    "derived",
    "visual_estimate",
    "unavailable",
)

REQUIRED_FLAKE_CSV_COLUMNS = (
    "flake_size_um",
    "suspension_id",
    "property_name",
    "category",
    "value",
    "uncertainty_or_std",
    "uncertainty_type",
    "units",
    "sample_size_n",
    "measurement_conditions",
    "source_location",
    "evidence_status",
    "notes",
)


@dataclass(frozen=True)
class FlakePropertyRecord:
    """Single validated property record for one MoS2 flake size."""

    flake_size_um: float
    suspension_id: str
    property_name: str
    category: str
    value: float | None
    uncertainty_or_std: float | None
    uncertainty_type: str
    units: str
    sample_size_n: int | None
    measurement_conditions: str
    source_location: str
    evidence_status: str
    notes: str

    def __post_init__(self) -> None:
        if self.flake_size_um <= 0.0:
            raise ValueError(
                f"flake_size_um must be positive, got {self.flake_size_um}."
            )
        status = self.evidence_status.strip().lower()
        if status not in ALLOWED_EVIDENCE_STATUSES:
            raise ValueError(
                f"Invalid evidence_status={self.evidence_status!r}. "
                f"Allowed: {ALLOWED_EVIDENCE_STATUSES}."
            )
        object.__setattr__(self, "evidence_status", status)
        if status == "unavailable" and self.value is not None:
            raise ValueError(
                f"Record {self.property_name} ({self.flake_size_um} um) marked "
                "unavailable must not have a numeric value."
            )
        if self.sample_size_n is not None and self.sample_size_n <= 0:
            raise ValueError(
                f"sample_size_n must be positive when provided, got {self.sample_size_n}."
            )


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    return None if text == "" else float(text)


def _parse_optional_int(raw: str) -> int | None:
    text = raw.strip()
    return None if text == "" else int(text)


def load_flake_comparison_csv(
    csv_path: str | Path = DEFAULT_FLAKE_COMPARISON_CSV,
) -> tuple[FlakePropertyRecord, ...]:
    """Load and validate the comparative flake-size dataset CSV."""
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"Flake-size comparison CSV not found: {source}")

    with open(source, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {source} has no header row.")
        missing = [c for c in REQUIRED_FLAKE_CSV_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV file {source} missing required columns: {missing}.")

        records: list[FlakePropertyRecord] = []
        for row_idx, row in enumerate(reader, start=2):
            try:
                records.append(
                    FlakePropertyRecord(
                        flake_size_um=float(row["flake_size_um"]),
                        suspension_id=str(row["suspension_id"]).strip(),
                        property_name=str(row["property_name"]).strip(),
                        category=str(row["category"]).strip(),
                        value=_parse_optional_float(str(row["value"])),
                        uncertainty_or_std=_parse_optional_float(
                            str(row["uncertainty_or_std"])
                        ),
                        uncertainty_type=str(row["uncertainty_type"]).strip(),
                        units=str(row["units"]).strip(),
                        sample_size_n=_parse_optional_int(str(row["sample_size_n"])),
                        measurement_conditions=str(row["measurement_conditions"]).strip(),
                        source_location=str(row["source_location"]).strip(),
                        evidence_status=str(row["evidence_status"]).strip(),
                        notes=str(row["notes"]).strip(),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid record in {source}:{row_idx}: {exc}") from exc

    if not records:
        raise ValueError(f"No records found in {source}.")
    return tuple(records)


def compute_normal_summary_ci(
    mean: float,
    std: float,
    sample_size_n: int,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Compute CV%, standard error, and 95% Student-t / chi-squared CIs.

    Only valid when ``sample_size_n >= 2`` and ``std >= 0`` are explicitly known.
    """
    if sample_size_n < 2:
        raise ValueError(f"sample_size_n must be >= 2, got {sample_size_n}.")
    if std < 0.0:
        raise ValueError(f"std must be >= 0, got {std}.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    if abs(mean) == 0.0:
        raise ValueError("mean cannot be 0 when computing CV%.")

    df = sample_size_n - 1
    alpha = 1.0 - confidence
    se = std / math.sqrt(sample_size_n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    mean_ci_low = mean - t_crit * se
    mean_ci_high = mean + t_crit * se

    chi2_high = float(stats.chi2.ppf(1.0 - alpha / 2.0, df=df))
    chi2_low = float(stats.chi2.ppf(alpha / 2.0, df=df))
    std_ci_low = std * math.sqrt(df / chi2_high)
    std_ci_high = std * math.sqrt(df / chi2_low)

    return {
        "mean": float(mean),
        "std": float(std),
        "sample_size_n": int(sample_size_n),
        "cv_percent": float((std / abs(mean)) * 100.0),
        "standard_error": float(se),
        "mean_ci_95_low": float(mean_ci_low),
        "mean_ci_95_high": float(mean_ci_high),
        "std_ci_95_low": float(std_ci_low),
        "std_ci_95_high": float(std_ci_high),
    }


def compute_hrs_lrs_separation(
    lrs_current_ua: float,
    hrs_current_ua: float,
    read_voltage_v: float = 0.6,
) -> dict[str, float]:
    """Compute derived LRS/HRS conductances (uS), on/off ratio, and memory window."""
    if read_voltage_v <= 0.0:
        raise ValueError(f"read_voltage_v must be > 0, got {read_voltage_v}.")
    if lrs_current_ua <= 0.0 or hrs_current_ua <= 0.0:
        raise ValueError("LRS and HRS currents must be positive.")

    g_lrs = lrs_current_ua / read_voltage_v
    g_hrs = hrs_current_ua / read_voltage_v
    return {
        "read_voltage_V": float(read_voltage_v),
        "lrs_current_uA": float(lrs_current_ua),
        "hrs_current_uA": float(hrs_current_ua),
        "lrs_conductance_uS": float(g_lrs),
        "hrs_conductance_uS": float(g_hrs),
        "on_off_ratio": float(lrs_current_ua / hrs_current_ua),
        "memory_window_uA": float(lrs_current_ua - hrs_current_ua),
        "memory_window_uS": float(g_lrs - g_hrs),
    }


def analyze_flake_size_dataset(
    records: tuple[FlakePropertyRecord, ...],
) -> dict[str, Any]:
    """Produce structured quantitative comparisons across 0.48, 1.20, and 2.40 um."""
    by_flake: dict[float, dict[str, FlakePropertyRecord]] = {}
    for rec in records:
        by_flake.setdefault(rec.flake_size_um, {})[rec.property_name] = rec

    flake_sizes = sorted(by_flake.keys())
    per_flake_summaries: dict[str, Any] = {}

    for size in flake_sizes:
        props = by_flake[size]
        vset_rec = props["v_set_mean"]
        vrst_rec = props["v_reset_mean"]
        lrs_rec = props["lrs_set_current_uA"]
        hrs_rec = props["hrs_reset_current_uA"]

        assert vset_rec.value is not None and vset_rec.uncertainty_or_std is not None
        assert vset_rec.sample_size_n is not None
        assert vrst_rec.value is not None and vrst_rec.uncertainty_or_std is not None
        assert vrst_rec.sample_size_n is not None
        assert lrs_rec.value is not None and hrs_rec.value is not None

        vset_stats = compute_normal_summary_ci(
            mean=vset_rec.value,
            std=vset_rec.uncertainty_or_std,
            sample_size_n=vset_rec.sample_size_n,
        )
        vrst_stats = compute_normal_summary_ci(
            mean=vrst_rec.value,
            std=vrst_rec.uncertainty_or_std,
            sample_size_n=vrst_rec.sample_size_n,
        )

        # Notice: Fig. S24 does NOT publish sample size N, so CIs are explicitly omitted.
        sep_stats = compute_hrs_lrs_separation(
            lrs_current_ua=lrs_rec.value,
            hrs_current_ua=hrs_rec.value,
            read_voltage_v=0.6,
        )
        sep_stats["evidence_status"] = "derived_from_visual_estimate"
        sep_stats["ci_status"] = "unavailable_sample_size_N_not_reported_in_SI_Fig_S24"

        pd_min_rec = props.get("pd_g_min_uS")
        pd_max_rec = props.get("pd_g_max_uS")
        cnn_rec = props.get("cnn_reported_accuracy_pct")

        per_flake_summaries[f"{size:.2f}"] = {
            "flake_size_um": size,
            "suspension_id": vset_rec.suspension_id,
            "film_thickness_nm": (
                props["film_thickness_nm"].value if "film_thickness_nm" in props else None
            ),
            "v_set": {**vset_stats, "evidence_status": vset_rec.evidence_status},
            "v_reset": {**vrst_stats, "evidence_status": vrst_rec.evidence_status},
            "hrs_lrs_at_0_6V": sep_stats,
            "pd_curve_available": bool(
                pd_min_rec is not None
                and pd_min_rec.evidence_status != "unavailable"
                and pd_max_rec is not None
                and pd_max_rec.evidence_status != "unavailable"
            ),
            "cnn_reported_accuracy_pct": (
                cnn_rec.value if cnn_rec is not None else None
            ),
            "cnn_simulation_status": (
                cnn_rec.evidence_status if cnn_rec is not None else "unavailable"
            ),
        }

    return {
        "flake_sizes_um": flake_sizes,
        "per_flake": per_flake_summaries,
        "physical_interpretation": {
            "author_stated_mechanisms": [
                "Resistive switching is governed by sulfur vacancies (V_S) migrating along MoS2 nanosheet edges (not oxygen vacancies).",
                "Smaller nanosheets have a higher edge-to-basal-plane ratio, yielding higher V_S defect density and lower DFT-calculated V_S diffusion barriers (0.75 eV at 8.4 A vs 1.49 eV at 19.4 A; 4.35 eV perpendicular to perfect bilayer).",
                "Smaller flakes provide shorter, more uniform V_S percolation pathways, reducing mean switching voltages (V_set: 1.08 -> 1.29 -> 1.52 V; |V_reset|: 1.05 -> 1.18 -> 1.31 V) and switching-voltage variability (sigma_set: 0.21 -> 0.25 -> 0.44 V).",
            ],
            "comparative_observations_and_tradeoffs": [
                "Switching-voltage CV% is nearly flat between 0.48 um (19.44% set / 18.10% reset) and 1.20 um (19.38% / 18.64%), then jumps sharply at 2.40 um (28.95% set / 19.85% reset).",
                "Visual estimates from SI Fig. S24 (0.6 V read) indicate a trade-off: larger flakes show wider LRS/HRS on/off separation (~18x -> ~31x -> ~51x) while SI Note II reports <10% conductance spread across all three sizes without a monotonic trend.",
                "Because incremental P/D pulse curves are only published for 0.48 um (Fig. 4e), CNN learning-accuracy differences across 0.48, 1.20, and 2.40 um cannot be empirically simulated without fabricating unmeasured P/D data.",
            ],
        },
        "minimum_measurements_required_for_three_size_cnn": [
            "Incremental potentiation and depression conductance-vs-pulse curves under matched pulse schemes for 1.20 um and 2.40 um devices.",
            "Explicit read voltage (V_read) and cycle-to-cycle / device-to-device variability distributions at intermediate analog states for 1.20 um and 2.40 um.",
            "Multi-state retention/drift and yield measurements for 1.20 um and 2.40 um arrays.",
        ],
    }


@dataclass(frozen=True)
class HypotheticalFlakeSensitivityScenario:
    """Explicitly non-experimental container for what-if sensitivity exploration.

    Never store instances of this class in ``data/device_characteristics/`` and
    never report outputs as paper reproduction or measured flake-size behaviour.
    """

    label: str
    assumed_flake_size_um: float
    g_min_uS: float
    g_max_uS: float
    alpha_p: float
    alpha_d: float
    num_potentiation_pulses: int = 50
    num_depression_pulses: int = 51
    provenance_disclaimer: str = (
        "HYPOTHETICAL_SENSITIVITY_ONLY_NOT_EXPERIMENTAL_DATA_OR_REPRODUCTION"
    )

    def to_conductance_model(self) -> RRAMConductanceModel:
        """Build an RRAMConductanceModel clearly marked as hypothetical."""
        return RRAMConductanceModel(
            RRAMConductanceConfig(
                g_min=self.g_min_uS,
                g_max=self.g_max_uS,
                num_potentiation_pulses=self.num_potentiation_pulses,
                num_depression_pulses=self.num_depression_pulses,
                alpha_p=self.alpha_p,
                alpha_d=self.alpha_d,
                conductance_units="uS",
                flake_size_um=self.assumed_flake_size_um,
                parameter_origin=self.provenance_disclaimer,
            )
        )
