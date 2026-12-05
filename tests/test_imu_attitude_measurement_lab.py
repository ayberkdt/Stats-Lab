"""Regression tests for ``examples/imu_attitude_measurement_lab.py``.

Oracles: the NIST SP 1065 printed deviations (FX-10-SP1065-SUITES) read from
the fixture file; the white-noise Allan variance ``sigma^2 / m``
(FX-10-ALLAN-WHITE); the static gravity-vector geometry
(FX-16-LAB-BASELINES); closed forms recomputed here for the angle drift of a
gyro, the tilt gradient with independent scale errors and the steady-state
attitude covariance; the rotation-matrix convention; and seeded Monte Carlo
studies judged by their standard error, never by a pinned value.

References:
    [REF-RILEY-2008], [REF-JCGM-100-2008], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import unittest
from pathlib import Path

from uncertis.foundations import RandomStream
from uncertis.measurement import (
    WhiteNoise,
    allan_deviation_interval,
    rotation_matrix,
    tilt_from_gravity,
    tilt_uncertainty,
)

ROOT = Path(__file__).parents[1]
LAB_PATH = ROOT / "examples" / "imu_attitude_measurement_lab.py"
FIXTURES = ROOT / "docs" / "research" / "measurement-roadmap" / "data" / "fixtures.json"


def _load_lab():  # type: ignore[no-untyped-def]
    """Import the laboratory as a module without running it.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    name = "_uncertis_imu_attitude_measurement_lab"
    spec = importlib.util.spec_from_file_location(name, LAB_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lab = _load_lab()


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def fixture(identifier: str) -> dict:  # type: ignore[type-arg]
    """Return one fixture record by identifier.

    Args:
        identifier: Fixture ID.

    Returns:
        The record.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    return next(item for item in data["fixtures"] if item["id"] == identifier)


class Sp1065Tests(unittest.TestCase):
    """Estimator validation on the NIST test suites."""

    def test_fx_10_sp1065_suites_printed_table_matches_the_fixture(self) -> None:
        """The printed values the lab compares with are those of the fixture."""
        out = fixture("FX-10-SP1065-SUITES")["outputs"]
        order = lab.SUITE_LABELS
        for m, row in lab.PRINTED_NBS.items():
            self.assertEqual(row, tuple(out[f"NBS_m{m}"][k] for k in order))
        for m, row in lab.PRINTED_1000.items():
            self.assertEqual(row, tuple(out[f"1000_m{m}"][k] for k in order))
        inputs = fixture("FX-10-SP1065-SUITES")["inputs"]
        self.assertEqual(tuple(inputs["nbs_frequency_data"]), lab.NBS_FREQUENCY)

    def test_fx_10_sp1065_suites_all_35_deviations(self) -> None:
        """FX-10-SP1065-SUITES: all 35 deviations to the printed digits (5e-7)."""
        self.assertLess(lab.suite_deviation(), 5e-7)

    def test_fx_10_sp1065_suites_generator_check_values(self) -> None:
        """FX-10-SP1065-SUITES: the generator mean and standard deviation."""
        data = lab.suite_generator()
        mean = sum(data) / len(data)
        sd = math.sqrt(sum((v - mean) ** 2 for v in data) / (len(data) - 1))
        self.assertLessEqual(abs(mean - 0.4897745), half_unit("0.4897745"))
        self.assertLessEqual(abs(sd - 0.2884664), half_unit("0.2884664"))


class WhiteNoiseTests(unittest.TestCase):
    """Allan variance of white rate noise."""

    def test_fx_10_allan_white_single_record(self) -> None:
        """FX-10-ALLAN-WHITE: AVAR(m) = 1/m within 10 % and 4 standard errors."""
        check = lab.white_check(random.Random(lab.SEED))
        for variance, expected, z in zip(
            check.variances, check.expected, check.z_scores, strict=True
        ):
            self.assertLess(abs(variance / expected - 1.0), 0.10)
            self.assertLess(abs(z), 4.0)
        self.assertEqual(check.expected, (1.0, 0.25, 0.0625, 0.015625))

    def test_fx_10_allan_white_interval_coverage_across_seeds(self) -> None:
        """The 95 % interval holds sigma/sqrt(m) at the stated rate over 80 seeds."""
        m = 8
        hits = 0
        runs = 80
        for seed in range(runs):
            y = WhiteNoise(1.0).simulate(2048, 1.0, random.Random(seed))
            interval = allan_deviation_interval(y, 1.0, m, alpha=0, confidence=0.95)
            hits += interval.lower <= math.sqrt(1.0 / m) <= interval.upper
        self.assertLess(abs(hits / runs - 0.95), 4.0 * math.sqrt(0.0475 / runs))


class TiltTests(unittest.TestCase):
    """The static gravity-vector geometry."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the tilt Monte Carlo once."""
        cls.rows = lab.tilt_check(random.Random(lab.SEED))

    def test_fx_16_lab_baselines_stored_values(self) -> None:
        """FX-16-LAB-BASELINES: u(pitch) 0.00102; u(roll) 0.002039 and 0.005872."""
        tilt = fixture("FX-16-LAB-BASELINES")["outputs"]["tilt"]
        by_pitch = {row.pitch_deg: row for row in self.rows}
        for key, degrees in (("pitch_0", 0.0), ("pitch_60", 60.0), ("pitch_80", 80.0)):
            row = by_pitch[degrees]
            stored = tilt[key]
            self.assertLessEqual(abs(row.u_pitch - stored["u_pitch_analytic"]), 0.5e-5)
            self.assertLessEqual(abs(row.u_roll - stored["u_roll_analytic"]), 0.5e-6)

    def test_first_order_formulas_recomputed(self) -> None:
        """``sigma / g`` and ``sigma / (g cos p)`` at relative 1e-12."""
        for row in self.rows:
            level = lab.SIGMA_ACC / lab.GRAVITY
            self.assertAlmostEqual(row.u_pitch / level, 1.0, delta=1e-12)
            expected = level / math.cos(math.radians(row.pitch_deg))
            self.assertAlmostEqual(row.u_roll / expected, 1.0, delta=1e-12)

    def test_monte_carlo_agrees_within_four_standard_errors(self) -> None:
        """Seeded Monte Carlo standard deviations match the first-order values."""
        se = 1.0 / math.sqrt(2.0 * (lab.TILT_DRAWS - 1))
        for row in self.rows:
            self.assertLess(abs(row.mc_pitch / row.u_pitch - 1.0), 4.0 * se)
            self.assertLess(abs(row.mc_roll / row.u_roll - 1.0), 4.0 * se)

    def test_roll_growth_at_80_degrees_is_5_8_times_the_level_value(self) -> None:
        """FX-16-LAB-BASELINES: roll uncertainty grows as 1 / cos(pitch)."""
        by_pitch = {row.pitch_deg: row for row in self.rows}
        ratio = by_pitch[80.0].u_roll / by_pitch[0.0].u_roll
        self.assertAlmostEqual(ratio, 1.0 / math.cos(math.radians(80.0)), delta=1e-9)
        self.assertAlmostEqual(ratio, 5.7588, delta=1e-3)

    def test_vertical_attitude_is_flagged_not_estimated(self) -> None:
        """Negative case: at pitch 90 degrees the first-order roll is refused."""
        vertical = tilt_uncertainty(math.pi / 2.0, lab.SIGMA_ACC, lab.GRAVITY)
        self.assertFalse(vertical.first_order_valid)
        self.assertEqual(vertical.u_roll, math.inf)
        near = tilt_uncertainty(math.radians(89.99), lab.SIGMA_ACC, lab.GRAVITY)
        self.assertFalse(near.first_order_valid)


class ScaleSourceTests(unittest.TestCase):
    """Common and independent calibration sources in the tilt."""

    def test_common_scale_error_cancels_from_the_tilt(self) -> None:
        """Pitch and roll are homogeneous of degree zero: ``J . a = 0``."""
        result = lab.scale_comparison(30.0)
        self.assertLess(abs(result.gradient_dot_force), 1e-8)
        self.assertAlmostEqual(result.common[0], result.noise_only[0], delta=1e-10)
        self.assertAlmostEqual(result.common[1], result.noise_only[1], delta=1e-10)

    def test_independent_scale_errors_add_in_quadrature(self) -> None:
        """``u^2 = sigma^2 / g^2 + u_s^2 sum (J_i a_i)^2`` with the analytic ``J``."""
        pitch = math.radians(30.0)
        a = lab.specific_force(pitch, lab.ROLL)
        g2 = sum(v * v for v in a)
        rho = math.hypot(a[1], a[2])
        j = (-rho / g2, a[0] * a[1] / (rho * g2), a[0] * a[2] / (rho * g2))
        expected = math.sqrt(
            lab.SIGMA_ACC**2 * sum(v * v for v in j)
            + lab.SCALE_UNCERTAINTY**2 * sum((j[i] * a[i]) ** 2 for i in range(3))
        )
        result = lab.scale_comparison(30.0)
        self.assertAlmostEqual(result.independent[0] / expected, 1.0, delta=1e-6)
        self.assertGreater(result.independent[0], result.noise_only[0] * 1.1)

    def test_rotation_convention_returns_the_building_angles(self) -> None:
        """``R = Rz Ry Rx`` and ``a = R^T (0, 0, g)`` invert to pitch and roll."""
        self.assertLess(lab.convention_residual(30.0, 20.0), 1e-12)
        self.assertLess(lab.convention_residual(-70.0, 140.0), 1e-12)

    def test_wrong_composition_order_is_detected(self) -> None:
        """Negative case: ``Rx Ry Rz`` does not return the angles that built it."""
        pitch, roll, yaw = math.radians(30.0), math.radians(20.0), 0.7
        rz = rotation_matrix((0.0, 0.0, 1.0), yaw)
        ry = rotation_matrix((0.0, 1.0, 0.0), pitch)
        rx = rotation_matrix((1.0, 0.0, 0.0), roll)
        wrong = lab._matmul(lab._matmul(rx, ry), rz)
        f = tuple(lab.GRAVITY * wrong[2][i] for i in range(3))
        p, r = tilt_from_gravity(*f)
        self.assertGreater(max(abs(p - pitch), abs(r - roll)), 0.05)


class GyroTests(unittest.TestCase):
    """Allan characterization of the simulated record."""

    @classmethod
    def setUpClass(cls) -> None:
        """Simulate and characterize the record once."""
        cls.record = lab.simulate_gyro(RandomStream(lab.SEED).child("gyro").generator())
        cls.result = lab.characterize_gyro(cls.record)

    def test_quantization_equivalent_arw_is_the_closed_form(self) -> None:
        """``sigma_eff^2 = sigma_v^2 + dt Delta^2 / 12`` at relative 1e-12."""
        expected = math.sqrt(lab.SIGMA_V**2 + lab.DT_GYRO * lab.GYRO_STEP**2 / 12.0)
        self.assertAlmostEqual(
            lab.effective_arw(lab.SIGMA_V, lab.DT_GYRO, lab.GYRO_STEP) / expected,
            1.0,
            delta=1e-12,
        )

    def test_record_is_quantized_and_has_the_turn_on_bias(self) -> None:
        """Readings are integer multiples of the step; the mean is bias plus walk."""
        for value in self.record[:200]:
            ratio = value / lab.GYRO_STEP
            self.assertAlmostEqual(ratio, round(ratio), delta=1e-9)
        mean = sum(self.record) / len(self.record)
        seconds = lab.GYRO_SAMPLES * lab.DT_GYRO
        walk_sd = lab.SIGMA_U * math.sqrt(seconds / 3.0)  # sd of the walk's mean
        self.assertLess(abs(mean - lab.TURN_ON_BIAS), 4.0 * walk_sd)

    def test_fit_recovers_the_noise_densities(self) -> None:
        """Both densities lie within three reported standard errors of the truth."""
        r = self.result
        self.assertLess(abs(r.sigma_v - r.sigma_v_expected), 3.0 * r.sigma_v_error)
        self.assertLess(abs(r.sigma_u - lab.SIGMA_U), 3.0 * r.sigma_u_error)

    def test_noise_types_and_slopes_are_interpreted(self) -> None:
        """White FM at short times, random-walk FM at long ones; slope -1/2 then up."""
        rows = self.result.rows
        self.assertTrue(all(r.noise == "W FM" for r in rows[:6]))
        self.assertEqual(rows[-1].noise, "RW FM")
        self.assertAlmostEqual(self.result.slope_short, -0.5, delta=0.03)
        self.assertGreater(self.result.slope_long, 0.2)

    def test_intervals_hold_the_model_curve_at_a_plausible_rate(self) -> None:
        """At least half of the 68 % intervals hold the true model curve."""
        rows = self.result.rows
        truth = [
            math.sqrt(
                lab.allan_model_variance(
                    lab.effective_arw(lab.SIGMA_V, lab.DT_GYRO, lab.GYRO_STEP),
                    lab.SIGMA_U,
                    lab.DT_GYRO,
                    r.m,
                )
            )
            for r in rows
        ]
        inside = sum(r.lower <= t <= r.upper for r, t in zip(rows, truth, strict=True))
        self.assertGreaterEqual(inside / len(rows), 0.5)

    def test_drift_variance_matches_the_brute_force_sum(self) -> None:
        """The sampled-angle variance equals the explicit double sum."""
        n, dt = 40, 0.5
        brute = lab.SIGMA_V**2 * n * dt + lab.SIGMA_U**2 * dt**3 * sum(
            (n - j + 1) ** 2 for j in range(1, n + 1)
        )
        self.assertAlmostEqual(
            lab.drift_variance(lab.SIGMA_V, lab.SIGMA_U, dt, n) / brute,
            1.0,
            delta=1e-12,
        )
        steps = 100_000
        continuous = lab.SIGMA_V**2 * steps + lab.SIGMA_U**2 * steps**3 / 3.0
        self.assertAlmostEqual(
            lab.drift_variance(lab.SIGMA_V, lab.SIGMA_U, 1.0, steps) / continuous,
            1.0,
            delta=1e-4,
        )

    def test_white_only_model_underestimates_the_drift(self) -> None:
        """Negative case: the white-only drift is far below the observed drift."""
        stream = RandomStream(lab.SEED).child("drift")
        check = lab.drift_check(self.result.sigma_v_white, stream)
        self.assertLess(abs(check.observed_sd - check.full_sd), 4.0 * check.observed_se)
        self.assertGreater(check.observed_sd, 10.0 * check.white_sd)
        self.assertAlmostEqual(
            check.ratio,
            math.sqrt(
                lab.drift_variance(lab.SIGMA_V, lab.SIGMA_U, 1.0, lab.DRIFT_SECONDS)
                / (self.result.sigma_v_white**2 * lab.DRIFT_SECONDS)
            ),
            delta=1e-9,
        )


class FilterTests(unittest.TestCase):
    """The attitude filter and its consistency check."""

    @classmethod
    def setUpClass(cls) -> None:
        """Characterize the gyro and run both filters on held-out trajectories."""
        stream = RandomStream(lab.SEED)
        record = lab.simulate_gyro(stream.child("gyro").generator())
        cls.gyro = lab.characterize_gyro(record)
        sigma_n = lab.SIGMA_ACC / lab.GRAVITY
        cls.truth = lab.GyroStarTrackerModel(
            lab.SIGMA_V, lab.SIGMA_U, sigma_n, lab.DT_FILTER
        )
        cls.fitted = lab.GyroStarTrackerModel(
            cls.gyro.sigma_v, cls.gyro.sigma_u, sigma_n, lab.DT_FILTER
        )
        cls.white = lab.GyroStarTrackerModel(
            cls.gyro.sigma_v_white, lab.WHITE_ONLY_SIGMA_U, sigma_n, lab.DT_FILTER
        )
        holdout = stream.child("holdout")
        cls.good = lab.run_filter("fitted", cls.fitted, cls.truth, holdout)
        cls.bad = lab.run_filter("white only", cls.white, cls.truth, holdout)

    def test_filter_covariance_equals_the_analytic_steady_state(self) -> None:
        """Analytic linear KF case: the converged ``P`` is the closed form."""
        check = lab.steady_check(self.fitted)
        self.assertLess(check.relative_difference, 1e-9)
        self.assertAlmostEqual(check.filter_value / check.closed_form, 1.0, delta=1e-9)

    def test_tracker_noise_is_the_tilt_uncertainty(self) -> None:
        """The measurement noise of the filter is ``sigma / g``, the tilt formula."""
        check = lab.steady_check(self.fitted)
        self.assertAlmostEqual(check.sigma_n / check.sigma_n_tilt, 1.0, delta=1e-12)

    def test_attitude_and_bias_are_observable_from_the_tilt(self) -> None:
        """``[H; H F]`` has determinant ``-dt`` and full rank."""
        check = lab.steady_check(self.fitted)
        self.assertAlmostEqual(check.observability_det, -lab.DT_FILTER, delta=1e-12)
        self.assertGreater(check.observability_min, 0.5)

    def test_calibrated_filter_is_consistent_on_held_out_trajectories(self) -> None:
        """The mean NEES of independent runs lies inside the chi-square bounds."""
        self.assertTrue(self.good.consistent)
        self.assertGreater(self.good.nees_mean, self.good.lower)
        self.assertLess(self.good.nees_mean, self.good.upper)
        self.assertLess(self.good.rms_error, 1.3 * self.good.claimed_sd)

    def test_white_only_filter_fails_the_nees_check(self) -> None:
        """Negative case: ignoring the bias drift makes the filter overconfident."""
        self.assertFalse(self.bad.consistent)
        self.assertGreater(self.bad.nees_mean, 5.0 * self.bad.upper)
        self.assertGreater(self.bad.rms_error, 1.5 * self.bad.claimed_sd)

    def test_filter_with_the_true_parameters_is_consistent(self) -> None:
        """Sanity check of the simulator: the exact model passes the same test."""
        study = lab.run_filter(
            "truth", self.truth, self.truth, RandomStream(5), runs=40
        )
        self.assertTrue(study.consistent)


if __name__ == "__main__":
    unittest.main()
