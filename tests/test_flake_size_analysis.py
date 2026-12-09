"""Unit tests for Module 8 MoS2 flake-size comparative dataset and analysis."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from experiments.flake_size.run_flake_size_analysis import run_flake_size_analysis
from src.device import (
    DEFAULT_FIG4E_CSV,
    DEFAULT_FLAKE_COMPARISON_CSV,
    FlakePropertyRecord,
    HypotheticalFlakeSensitivityScenario,
    analyze_flake_size_dataset,
    compute_hrs_lrs_separation,
    compute_normal_summary_ci,
    load_experimental_csv,
    load_flake_comparison_csv,
)


class TestFlakeSizeDataAndProvenance(unittest.TestCase):
    """Verify CSV schema, provenance status tags, missing-data handling, and 0.48 um integrity."""

    def test_load_flake_comparison_csv_and_missing_pd_status(self) -> None:
        records = load_flake_comparison_csv(DEFAULT_FLAKE_COMPARISON_CSV)
        sizes = sorted({r.flake_size_um for r in records})
        self.assertEqual(sizes, [0.48, 1.2, 2.4])

        # Ensure 1.20 and 2.40 um P/D records remain strictly marked unavailable with value=None
        for r in records:
            if r.flake_size_um in (1.2, 2.4) and r.category in ("pd_dynamics", "cnn_simulation"):
                self.assertEqual(r.evidence_status, "unavailable")
                self.assertIsNone(r.value)

    def test_invalid_evidence_status_and_unavailable_with_value_raise(self) -> None:
        with self.assertRaises(ValueError):
            FlakePropertyRecord(
                flake_size_um=1.2,
                suspension_id="B",
                property_name="pd_g_min_uS",
                category="pd_dynamics",
                value=10.0,
                uncertainty_or_std=None,
                uncertainty_type="unavailable",
                units="uS",
                sample_size_n=None,
                measurement_conditions="none",
                source_location="none",
                evidence_status="unavailable",
                notes="must fail when numeric value provided for unavailable",
            )
        with self.assertRaises(ValueError):
            FlakePropertyRecord(
                flake_size_um=0.48,
                suspension_id="A",
                property_name="v_set_mean",
                category="switching_voltage",
                value=1.08,
                uncertainty_or_std=0.21,
                uncertainty_type="std_dev",
                units="V",
                sample_size_n=50,
                measurement_conditions="DC",
                source_location="SI Fig. S12a",
                evidence_status="fabricated",
                notes="invalid status",
            )

    def test_existing_0_48um_fig4e_data_unchanged(self) -> None:
        ds = load_experimental_csv(DEFAULT_FIG4E_CSV)
        self.assertEqual(len(ds.records), 101)
        self.assertEqual(len(ds.filter("potentiation", flake_size_um=0.48)), 50)
        self.assertEqual(len(ds.filter("depression", flake_size_um=0.48)), 51)


class TestFlakeSizeQuantitativeAnalysis(unittest.TestCase):
    """Verify hand-calculated statistics, CIs, separation, reproducibility, and hypothetical guard."""

    def test_hand_calculated_ci_and_separation(self) -> None:
        # Hand-checked: mean=1.08, std=0.21, N=50 -> CV=19.4444%, SE=0.21/sqrt(50)
        res = compute_normal_summary_ci(mean=1.08, std=0.21, sample_size_n=50)
        expected_cv = (0.21 / 1.08) * 100.0
        expected_se = 0.21 / math.sqrt(50.0)
        self.assertAlmostEqual(res["cv_percent"], expected_cv, places=6)
        self.assertAlmostEqual(res["standard_error"], expected_se, places=6)
        self.assertLess(res["mean_ci_95_low"], 1.08)
        self.assertGreater(res["mean_ci_95_high"], 1.08)
        self.assertLess(res["std_ci_95_low"], 0.21)
        self.assertGreater(res["std_ci_95_high"], 0.21)

        with self.assertRaises(ValueError):
            compute_normal_summary_ci(mean=1.0, std=0.1, sample_size_n=1)

        # Hand-checked separation at 0.6 V: LRS=450 uA (750 uS), HRS=25 uA (41.6667 uS), ratio=18.0
        sep = compute_hrs_lrs_separation(450.0, 25.0, read_voltage_v=0.6)
        self.assertAlmostEqual(sep["lrs_conductance_uS"], 750.0, places=4)
        self.assertAlmostEqual(sep["hrs_conductance_uS"], 25.0 / 0.6, places=4)
        self.assertAlmostEqual(sep["on_off_ratio"], 18.0, places=6)

    def test_analysis_output_reproducibility_and_runner(self) -> None:
        records = load_flake_comparison_csv(DEFAULT_FLAKE_COMPARISON_CSV)
        s1 = analyze_flake_size_dataset(records)
        s2 = analyze_flake_size_dataset(records)
        self.assertEqual(s1, s2)

        self.assertTrue(s1["per_flake"]["0.48"]["pd_curve_available"])
        self.assertFalse(s1["per_flake"]["1.20"]["pd_curve_available"])
        self.assertFalse(s1["per_flake"]["2.40"]["pd_curve_available"])
        self.assertEqual(
            s1["per_flake"]["1.20"]["hrs_lrs_at_0_6V"]["ci_status"],
            "unavailable_sample_size_N_not_reported_in_SI_Fig_S24",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_flake_size_analysis(output_root=Path(tmpdir))
            self.assertTrue(out["summary_json"].is_file())
            self.assertTrue(out["metrics_csv"].is_file())
            self.assertTrue(out["run_report_json"].is_file())
            self.assertTrue(out["plots"]["switching_voltages"].is_file())
            self.assertTrue(out["plots"]["hrs_lrs_separation"].is_file())
            loaded = json.loads(out["summary_json"].read_text(encoding="utf-8"))
            self.assertEqual(loaded["fig4e_0_48um_intact"]["num_records"], 101)

    def test_hypothetical_sensitivity_interface_is_explicitly_labelled(self) -> None:
        scenario = HypotheticalFlakeSensitivityScenario(
            label="hypothetical_1.20um_what_if",
            assumed_flake_size_um=1.20,
            g_min_uS=20.0,
            g_max_uS=625.0,
            alpha_p=0.5,
            alpha_d=0.5,
        )
        model = scenario.to_conductance_model()
        self.assertEqual(
            model.config.parameter_origin,
            "HYPOTHETICAL_SENSITIVITY_ONLY_NOT_EXPERIMENTAL_DATA_OR_REPRODUCTION",
        )
        self.assertEqual(model.config.flake_size_um, 1.20)


if __name__ == "__main__":
    unittest.main()
