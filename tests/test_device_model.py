"""Unit tests for Module 5 experimental RRAM schema, conductance model, and fitting."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.device import (
    DEFAULT_DEVICE_DATA_DIR,
    DEFAULT_FIG4E_CSV,
    REQUIRED_CSV_COLUMNS,
    ExperimentalPulseRecord,
    RRAMConductanceConfig,
    RRAMConductanceModel,
    analyze_experimental_dataset,
    compute_asymmetry,
    compute_r2,
    compute_rmse,
    describe_flake_availability,
    fit_linear_branch,
    fit_nonlinear_pd,
    load_experimental_csv,
    save_experimental_csv,
)


def _sample_record(
    *,
    flake_size_um: float = 0.48,
    direction: str = "potentiation",
    pulse_index: int = 1,
    conductance_value: float = 30.0,
    data_status: str = "digitised_experimental",
) -> ExperimentalPulseRecord:
    return ExperimentalPulseRecord(
        flake_size_um=flake_size_um,
        direction=direction,
        pulse_index=pulse_index,
        global_pulse_number=pulse_index if direction == "potentiation" else 50 + pulse_index,
        applied_voltage_V=1.015 if direction == "potentiation" else -1.5,
        pulse_width_ns=100.0 if direction == "potentiation" else 500.0,
        current_uA=conductance_value * 0.1,
        read_voltage_V=0.1,
        conductance_value=conductance_value,
        conductance_units="uS",
        source_figure="Fig. 4e",
        digitisation_method="test_fixture",
        uncertainty=1.8,
        uncertainty_units="uS",
        data_status=data_status,
        provenance_notes="unit test provenance",
    )


class TestExperimentalSchemaAndCSV(unittest.TestCase):
    """Verify schema validation, CSV roundtrip, and experimental/synthetic separation."""

    def test_load_digitised_fig4e_csv_and_flake_availability(self) -> None:
        dataset = load_experimental_csv(DEFAULT_FIG4E_CSV)
        self.assertEqual(dataset.flake_sizes_um, (0.48,))
        self.assertEqual(dataset.conductance_units, "uS")
        self.assertEqual(len(dataset.filter("potentiation")), 50)
        self.assertEqual(len(dataset.filter("depression")), 51)
        for rec in dataset.records:
            self.assertEqual(rec.data_status, "digitised_experimental")
            self.assertGreaterEqual(rec.conductance_value, 0.0)

        avail = describe_flake_availability(DEFAULT_DEVICE_DATA_DIR)
        self.assertTrue(avail[0.48]["pd_curve_available"])
        self.assertFalse(avail[1.20]["pd_curve_available"])
        self.assertFalse(avail[2.40]["pd_curve_available"])

    def test_csv_roundtrip_and_invalid_schema_rejection(self) -> None:
        records = [
            _sample_record(direction="potentiation", pulse_index=1, conductance_value=20.0),
            _sample_record(direction="potentiation", pulse_index=2, conductance_value=40.0),
            _sample_record(direction="depression", pulse_index=1, conductance_value=40.0),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "exp.csv"
            save_experimental_csv(records, csv_path)
            loaded = load_experimental_csv(csv_path)
            self.assertEqual(len(loaded.records), 3)

            # Missing required column must raise ValueError.
            bad_col_path = Path(tmpdir) / "missing_col.csv"
            with open(bad_col_path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(REQUIRED_CSV_COLUMNS[:-1])
                writer.writerow(["x"] * (len(REQUIRED_CSV_COLUMNS) - 1))
            with self.assertRaises(ValueError):
                load_experimental_csv(bad_col_path)

        # Synthetic status must never be accepted as experimental data.
        with self.assertRaises(ValueError):
            _sample_record(data_status="synthetic")
        with self.assertRaises(ValueError):
            _sample_record(direction="invalid_dir")
        with self.assertRaises(ValueError):
            _sample_record(conductance_value=-5.0)


class TestNumericalConductanceModel(unittest.TestCase):
    """Verify linear/nonlinear updates, bounds, pulse sequences, and Tensor support."""

    def test_linear_pulse_sequence_and_bounds_clipping(self) -> None:
        cfg = RRAMConductanceConfig(
            g_min=10.0,
            g_max=110.0,
            num_potentiation_pulses=10,
            num_depression_pulses=10,
            alpha_p=0.0,
            alpha_d=0.0,
        )
        model = RRAMConductanceModel(cfg)

        # 12 potentiation pulses exceed 10-pulse span -> must saturate at g_max=110.0
        p_trace = model.simulate_sequence(10.0, ["potentiation"] * 12)
        self.assertEqual(len(p_trace), 13)
        self.assertTrue(np.all(np.diff(p_trace) >= -1e-12))
        self.assertAlmostEqual(p_trace[1], 20.0, places=6)
        self.assertAlmostEqual(p_trace[10], 110.0, places=6)
        self.assertAlmostEqual(p_trace[-1], 110.0, places=6)

        # 12 depression pulses from g_max -> must saturate at g_min=10.0
        d_trace = model.simulate_sequence(110.0, ["depression"] * 12)
        self.assertTrue(np.all(np.diff(d_trace) <= 1e-12))
        self.assertAlmostEqual(d_trace[1], 100.0, places=6)
        self.assertAlmostEqual(d_trace[-1], 10.0, places=6)

    def test_nonlinear_asymmetry_and_tensor_vectorization(self) -> None:
        cfg = RRAMConductanceConfig(
            g_min=20.0,
            g_max=320.0,
            num_potentiation_pulses=50,
            num_depression_pulses=50,
            alpha_p=2.5,
            alpha_d=-1.5,
        )
        model = RRAMConductanceModel(cfg)

        # Midpoint of alpha_p > 0 is above linear midpoint (170.0)
        g_mid_p = float(model.evaluate_potentiation(0.5))
        self.assertGreater(g_mid_p, 170.0)

        # Tensor step preserves shape/bounds and moves in opposite directions for P vs D
        g_tensor = torch.tensor([[20.0, 150.0], [320.0, 200.0]], dtype=torch.float32)
        g_up = model.step(g_tensor, "potentiation", num_pulses=1.0)
        g_down = model.step(g_tensor, "depression", num_pulses=1.0)
        self.assertIsInstance(g_up, torch.Tensor)
        self.assertEqual(g_up.shape, (2, 2))
        self.assertTrue(bool(torch.all((g_up >= 20.0) & (g_up <= 320.0))))
        self.assertTrue(bool(torch.all(g_up >= g_tensor)))
        self.assertTrue(bool(torch.all(g_down <= g_tensor)))

        with self.assertRaises(ValueError):
            model.step(100.0, "sideways")


class TestCurveFittingAndMetrics(unittest.TestCase):
    """Verify RMSE, R^2, asymmetry, and synthetic curve-fitting parameter recovery."""

    def test_rmse_r2_and_asymmetry_exact(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0])
        y_hat = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(compute_rmse(y, y_hat), 0.0)
        self.assertAlmostEqual(compute_r2(y, y_hat), 1.0)

        y_off = np.array([2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(compute_rmse(y, y_off), 1.0)
        self.assertAlmostEqual(compute_r2(y, y_off), 0.2)

        # Perfect linear symmetric P and D curves have zero asymmetry gap
        gp = np.linspace(10.0, 110.0, 11)
        gd = np.linspace(110.0, 10.0, 11)
        asym = compute_asymmetry(gp, gd, g_min=10.0, g_max=110.0, alpha_p=0.0, alpha_d=0.0)
        self.assertAlmostEqual(asym["mean_asymmetry_gap"], 0.0)
        self.assertAlmostEqual(asym["max_asymmetry_gap"], 0.0)

    def test_synthetic_fixture_parameter_recovery(self) -> None:
        # Synthetic test fixture (explicitly NOT experimental data)
        true_cfg = RRAMConductanceConfig(
            g_min=25.0,
            g_max=275.0,
            num_potentiation_pulses=50,
            num_depression_pulses=50,
            alpha_p=1.8,
            alpha_d=-0.9,
            parameter_origin="synthetic_test_fixture",
        )
        true_model = RRAMConductanceModel(true_cfg)
        pp = np.arange(1, 51, dtype=np.float64)
        pd = np.arange(1, 51, dtype=np.float64)
        gp = true_model.predict_potentiation_curve(pp)
        gd = true_model.predict_depression_curve(pd)

        fit = fit_nonlinear_pd(pp, gp, pd, gd)
        self.assertAlmostEqual(fit.g_min, 25.0, places=3)
        self.assertAlmostEqual(fit.g_max, 275.0, places=3)
        self.assertAlmostEqual(fit.alpha_p, 1.8, places=3)
        self.assertAlmostEqual(fit.alpha_d, -0.9, places=3)
        self.assertGreater(fit.r2_overall, 0.999999)
        self.assertLess(fit.rmse_overall, 1e-4)

        lin = fit_linear_branch(pp, 10.0 + 2.5 * pp)
        self.assertAlmostEqual(lin.slope, 2.5, places=6)
        self.assertAlmostEqual(lin.intercept, 10.0, places=6)
        self.assertGreater(lin.r2, 0.999999)

    def test_analyze_fig4e_dataset_generates_plot_and_summary(self) -> None:
        dataset = load_experimental_csv(DEFAULT_FIG4E_CSV)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            summary = analyze_experimental_dataset(
                dataset,
                flake_size_um=0.48,
                plot_path=root / "compare.png",
                summary_json_path=root / "summary.json",
            )
            self.assertEqual(summary["measured_summary"]["parameter_origin"], "digitised_experimental")
            self.assertEqual(summary["nonlinear_fit"]["parameter_origin"], "fitted")
            self.assertGreater(summary["nonlinear_fit"]["r2_overall"], 0.95)
            self.assertTrue((root / "compare.png").is_file())
            self.assertTrue((root / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
