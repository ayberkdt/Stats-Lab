"""Tests for measurement-aware information gain and optimal designs.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo runs are independent checks within their standard error,
never expected values.

References:
    [REF-LINDLEY-1956], [REF-PUKELSHEIM-2006], [REF-KIEFER-WOLFOWITZ-1960].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement.design import (
    ApproximateDesign,
    MeasurementAwareDesignProblem,
    c_optimal_design,
    calibration_information_gain,
    d_optimal_design,
    gaussian_fisher_information,
    line_c_optimal_masses,
    line_prediction_variance,
    linear_gaussian_information_gain,
    polynomial_basis,
    readings_for_information_fraction,
    round_design_with_report,
    search_calibration_allocation,
    shared_offset_covariance,
    shared_offset_information_gain,
    shared_offset_information_limit,
)


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-PUKELSHEIM-2006]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def line_basis(point: tuple[float, ...]) -> tuple[float, float]:
    """Return the straight-line basis ``(1, x)``.

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007]. No equation is evaluated.

    """
    return (1.0, point[0])


class StoredValueMixin(unittest.TestCase):
    """Compare a value with a stored decimal within half a unit."""

    def assert_stored(self, actual: float, text: str) -> None:
        """Assert agreement with the stored decimal within half a unit.

        Args:
            actual: Computed value.
            text: Stored decimal as written.

        References:
            [REF-PUKELSHEIM-2006]. No equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


class InformationGainTests(StoredValueMixin):
    """Scalar Gaussian and shared-offset information gain."""

    def test_fx_12_eig_scalar(self) -> None:
        """FX-12-EIG-SCALAR: 0.5 log(1 + v / r) for v = 4, r = 1."""
        value = shared_offset_information_gain(4.0, 1.0, 0.0, 1)
        self.assertAlmostEqual(value, 0.5 * math.log(1.0 + 4.0 / 1.0), delta=1e-12)
        self.assert_stored(value, "0.8047189562")
        exact = linear_gaussian_information_gain(
            [[1.0]], [[4.0]], noise_variances=[1.0]
        )
        self.assertAlmostEqual(value, exact, delta=1e-12)

    def test_fx_12_eig_scalar_monte_carlo(self) -> None:
        """FX-12-EIG-SCALAR: simulation of the log density ratio, 4 MCSE."""
        rng = random.Random(20261202)
        v, r = 4.0, 1.0
        draws = []
        for _ in range(100_000):
            theta = rng.gauss(0.0, math.sqrt(v))
            z = theta + rng.gauss(0.0, math.sqrt(r))
            log_cond = -0.5 * math.log(2 * math.pi * r) - (z - theta) ** 2 / (2 * r)
            log_marg = -0.5 * math.log(2 * math.pi * (v + r)) - z * z / (2 * (v + r))
            draws.append(log_cond - log_marg)
        mean = math.fsum(draws) / len(draws)
        var = math.fsum((d - mean) ** 2 for d in draws) / (len(draws) - 1)
        mcse = math.sqrt(var / len(draws))
        exact = shared_offset_information_gain(v, r, 0.0, 1)
        self.assertLess(abs(mean - exact), 4.0 * mcse)

    def test_fx_12_eig_shared_offset(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: n = 1, 5, 20 and the limit."""
        v, r, s = 4.0, 1.0, 0.5
        stored = {1: "0.6496414921", 5: "0.9521187263", 20: "1.056482117"}
        for n, text in stored.items():
            value = shared_offset_information_gain(v, r, s, n)
            formula = 0.5 * math.log(1.0 + v / (r / n + s))
            self.assertAlmostEqual(value, formula, delta=1e-12 * formula)
            self.assert_stored(value, text)
        self.assert_stored(shared_offset_information_limit(v, s), "1.098612289")
        self.assertAlmostEqual(
            shared_offset_information_limit(v, s),
            0.5 * math.log(1.0 + v / s),
            delta=1e-12,
        )

    def test_fx_12_eig_shared_offset_joint_log_determinant(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: joint log-determinant for n = 1, 2, 5, 20."""
        v, r, s = 4.0, 1.0, 0.5
        for n in (1, 2, 5, 20):
            joint = linear_gaussian_information_gain(
                [[1.0]] * n, [[v]], noise_covariance=shared_offset_covariance(n, r, s)
            )
            closed = shared_offset_information_gain(v, r, s, n)
            self.assertAlmostEqual(joint, closed, delta=1e-10 * closed)

    def test_fx_12_eig_shared_offset_saturates(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: increasing, below the limit, no offset grows."""
        v, r, s = 4.0, 1.0, 0.5
        limit = shared_offset_information_limit(v, s)
        values = [shared_offset_information_gain(v, r, s, n) for n in range(1, 200)]
        self.assertTrue(all(b > a for a, b in zip(values, values[1:], strict=False)))
        self.assertTrue(all(x < limit for x in values))
        self.assertGreater(
            shared_offset_information_gain(v, r, 0.0, 10_000), limit + 1.0
        )

    def test_fx_12_eig_shared_offset_fraction(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: fewest readings for a fraction of the limit."""
        v, r, s = 4.0, 1.0, 0.5
        limit = shared_offset_information_limit(v, s)
        for fraction in (0.5, 0.9, 0.95):
            n = readings_for_information_fraction(v, r, s, fraction)
            assert n is not None
            self.assertGreaterEqual(
                shared_offset_information_gain(v, r, s, n), fraction * limit
            )
            if n > 1:
                self.assertLess(
                    shared_offset_information_gain(v, r, s, n - 1), fraction * limit
                )
        self.assertIsNone(readings_for_information_fraction(v, r, s, 1.0))


class FisherInformationTests(StoredValueMixin):
    """Fisher information with parameter-dependent variance."""

    def test_fx_12_fisher_hetero_terms(self) -> None:
        """FX-12-FISHER-HETERO: mean 1.0, variance 0.5, total 1.5 at theta = 2."""
        theta, c = 2.0, 0.25
        info = gaussian_fisher_information(
            [[1.0]], [[c * theta**2]], [[[2.0 * c * theta]]]
        )
        self.assertAlmostEqual(info.mean_term[0][0], 1.0, delta=1e-12)
        self.assertAlmostEqual(info.variance_term[0][0], 0.5, delta=1e-12)
        self.assertAlmostEqual(info.total[0][0], 1.5, delta=1e-12)
        self.assertAlmostEqual(info.mean_term[0][0], 1.0 / (c * theta**2), delta=1e-12)
        self.assertAlmostEqual(info.variance_term[0][0], 2.0 / theta**2, delta=1e-12)

    def test_fx_12_fisher_hetero_monte_carlo(self) -> None:
        """FX-12-FISHER-HETERO: E[score^2] within 4 MCSE of the total."""
        theta, c = 2.0, 0.25
        rng = random.Random(20261203)
        sigma = math.sqrt(c) * theta
        scores = []
        for _ in range(200_000):
            d = rng.gauss(0.0, sigma)
            scores.append(
                (-1.0 / theta + d / (c * theta**2) + d * d / (c * theta**3)) ** 2
            )
        mean = math.fsum(scores) / len(scores)
        var = math.fsum((x - mean) ** 2 for x in scores) / (len(scores) - 1)
        mcse = math.sqrt(var / len(scores))
        self.assertLess(abs(mean - 1.5), 4.0 * mcse)

    def test_fx_12_fisher_hetero_no_variance_dependence(self) -> None:
        """FX-12-FISHER-HETERO: without covariance derivatives the term is zero."""
        info = gaussian_fisher_information([[1.0]], [[1.0]])
        self.assertEqual(info.variance_term, ((0.0,),))
        self.assertEqual(info.total, info.mean_term)

    def test_fx_12_fisher_hetero_two_parameters(self) -> None:
        """FX-12-FISHER-HETERO: z ~ N(a, b^2) has diag(1/b^2, 2/b^2 + 0)."""
        a_slope = [1.0]
        b_slope = [0.0]
        b = 1.5
        info = gaussian_fisher_information(
            [a_slope, b_slope], [[b * b]], [[[0.0]], [[2.0 * b]]]
        )
        self.assertAlmostEqual(info.total[0][0], 1.0 / b**2, delta=1e-12)
        self.assertAlmostEqual(info.total[1][1], 2.0 / b**2, delta=1e-12)
        self.assertAlmostEqual(info.total[0][1], 0.0, delta=1e-12)
        self.assertAlmostEqual(info.total[1][0], 0.0, delta=1e-12)

    def test_fx_12_fisher_hetero_correlated_mean_term(self) -> None:
        """FX-12-FISHER-HETERO: mean term mu' R^-1 mu for correlated readings."""
        r = [[1.0, 0.5], [0.5, 2.0]]
        info = gaussian_fisher_information([[1.0, 1.0]], r)
        det = 1.0 * 2.0 - 0.25
        quad = (2.0 - 2.0 * 0.5 + 1.0) / det
        self.assertAlmostEqual(info.total[0][0], quad, delta=1e-12)

    def test_fx_12_fisher_hetero_shape_errors(self) -> None:
        """FX-12-FISHER-HETERO: mismatched shapes are refused."""
        with self.assertRaises(ValueError):
            gaussian_fisher_information([[1.0, 2.0]], [[1.0]])
        with self.assertRaises(ValueError):
            gaussian_fisher_information([[1.0]], [[1.0]], [[[1.0]], [[1.0]]])


class DOptimalTests(StoredValueMixin):
    """D-optimal designs and the equivalence-theorem certificate."""

    def setUp(self) -> None:
        """Build the quadratic problem on the 21-point and 201-point grids."""
        self.basis = polynomial_basis(2)
        self.coarse = MeasurementAwareDesignProblem(
            tuple(-1.0 + i / 10 for i in range(21)), self.basis
        )
        self.fine = MeasurementAwareDesignProblem(
            tuple(-1.0 + i / 100 for i in range(201)), self.basis
        )

    def test_fx_12_dopt_quadratic_certificate(self) -> None:
        """FX-12-DOPT-QUADRATIC: det M = 4/27 and maximum sensitivity 3."""
        design = ApproximateDesign(((-1.0,), (0.0,), (1.0,)), (1 / 3, 1 / 3, 1 / 3))
        m = self.fine.information(design)
        det = (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )
        self.assertAlmostEqual(det, 4.0 / 27.0, delta=1e-12 * det)
        self.assert_stored(det, "0.1481481481")
        check = self.fine.certificate(design)
        self.assertAlmostEqual(check.max_variance, 3.0, delta=1e-12)
        self.assertEqual(check.parameters, 3)
        for value in check.support_variances:
            self.assertAlmostEqual(value, 3.0, delta=1e-12)
        self.assertTrue(check.satisfied)

    def test_fx_12_dopt_quadratic_non_optimal_fails(self) -> None:
        """FX-12-DOPT-QUADRATIC: a non-optimal design has maximum above p."""
        design = ApproximateDesign.uniform([(-1.0,), (-0.5,), (0.0,), (0.5,), (1.0,)])
        check = self.fine.certificate(design)
        self.assertGreater(check.max_variance, 3.0 + 1e-3)
        self.assertFalse(check.satisfied)

    def test_fx_12_dopt_quadratic_multiplicative_algorithm(self) -> None:
        """FX-12-DOPT-QUADRATIC: mass 1/3 within 0.02 of each support point."""
        result = self.coarse.d_optimal(tolerance=1e-3)
        self.assertTrue(result.converged)
        masses = {-1.0: 0.0, 0.0: 0.0, 1.0: 0.0}
        for (x,), w in zip(result.design.points, result.design.weights, strict=True):
            nearest = min(masses, key=lambda c: abs(c - x))
            if abs(nearest - x) <= 0.2 + 1e-9:
                masses[nearest] += w
        for target, mass in masses.items():
            self.assertLess(abs(mass - 1.0 / 3.0), 0.02, msg=f"{target}: {mass}")
        self.assertTrue(result.equivalence.satisfied)

    def test_fx_12_dopt_quadratic_matches_classical(self) -> None:
        """FX-12-DOPT-QUADRATIC: unit noise reproduces the classical design."""
        mine = self.coarse.d_optimal(tolerance=1e-4)
        classical = d_optimal_design(self.coarse.candidates, self.basis, tolerance=1e-4)
        self.assertEqual(mine.design.points, classical.design.points)
        for a, b in zip(mine.design.weights, classical.design.weights, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_fx_12_dopt_line_equal_end_masses(self) -> None:
        """FX-12-DOPT-QUADRATIC: straight line, ends with mass 1/2, maximum 2 = p."""
        problem = MeasurementAwareDesignProblem(
            tuple(-1.0 + i / 20 for i in range(41)), line_basis
        )
        design = ApproximateDesign(((-1.0,), (1.0,)), (0.5, 0.5))
        check = problem.certificate(design)
        self.assertAlmostEqual(check.max_variance, 2.0, delta=1e-12)
        self.assertTrue(check.satisfied)

    def test_condition_dependent_noise_certificate(self) -> None:
        """Noise variance 1 + x^2: the computed design passes the certificate."""
        problem = MeasurementAwareDesignProblem(
            tuple(-1.0 + i / 10 for i in range(21)),
            self.basis,
            noise_variance=lambda x: 1.0 + 4.0 * x[0] ** 2,
        )
        result = problem.d_optimal(tolerance=1e-4)
        self.assertTrue(result.converged)
        check = problem.certificate(result.design, tolerance=1e-3)
        self.assertTrue(check.satisfied)
        self.assertAlmostEqual(check.max_variance, 3.0, delta=3e-3)
        # noisy ends carry less weight than the noise-free design gives them
        flat = self.coarse.d_optimal(tolerance=1e-4)
        end_noisy = sum(
            w
            for (x,), w in zip(result.design.points, result.design.weights, strict=True)
            if abs(x) > 0.95
        )
        end_flat = sum(
            w
            for (x,), w in zip(flat.design.points, flat.design.weights, strict=True)
            if abs(x) > 0.95
        )
        self.assertLess(end_noisy, end_flat)

    def test_noise_variance_must_be_positive(self) -> None:
        """A non-positive noise variance is refused when the problem is built."""
        with self.assertRaises(ValueError):
            MeasurementAwareDesignProblem(
                (-1.0, 0.0, 1.0), self.basis, noise_variance=lambda x: x[0]
            )
        with self.assertRaises(ValueError):
            MeasurementAwareDesignProblem((), self.basis)

    def test_rounding_report(self) -> None:
        """Rounding to 9 runs is exact; to 7 runs it loses D-efficiency."""
        design = ApproximateDesign(((-1.0,), (0.0,), (1.0,)), (1 / 3, 1 / 3, 1 / 3))
        nine = round_design_with_report(self.coarse, design, 9)
        self.assertEqual(nine.exact.counts, (3, 3, 3))
        self.assertAlmostEqual(nine.efficiency, 1.0, delta=1e-12)
        seven = round_design_with_report(self.coarse, design, 7)
        self.assertEqual(sum(seven.exact.counts), 7)
        self.assertLess(seven.efficiency, 1.0)
        self.assertGreater(seven.efficiency, 0.9)
        self.assertGreater(seven.max_weight_change, 0.0)
        with self.assertRaises(ValueError):
            round_design_with_report(self.coarse, design, 0)
        with self.assertRaises(ValueError):
            round_design_with_report(self.coarse, design, 9, min_weight=1.0)


class COptimalTests(StoredValueMixin):
    """c-optimal straight-line design for one prediction point."""

    x0 = 0.6

    def test_fx_12_copt_calibration_variance_factors(self) -> None:
        """FX-12-COPT-CALIBRATION: 1.36 for equal weights, 1.0 at masses 0.2/0.8."""
        self.assert_stored(line_prediction_variance(0.5, self.x0), "1.36")
        self.assertAlmostEqual(
            line_prediction_variance(0.5, self.x0), 1.0 + self.x0**2, delta=1e-12
        )
        minus, plus = line_c_optimal_masses(self.x0)
        self.assertAlmostEqual(plus, 0.8, delta=1e-12)
        self.assertAlmostEqual(minus, 0.2, delta=1e-12)
        self.assertAlmostEqual(
            line_prediction_variance(plus, self.x0), 1.0, delta=1e-12
        )

    def test_fx_12_copt_calibration_information_matrix(self) -> None:
        """FX-12-COPT-CALIBRATION: det M = 0.64 and the closed form agrees."""
        problem = MeasurementAwareDesignProblem((-1.0, 1.0), line_basis)
        design = ApproximateDesign(((-1.0,), (1.0,)), (0.2, 0.8))
        m = problem.information(design)
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        self.assertAlmostEqual(det, 1.0 - self.x0**2, delta=1e-12)
        self.assertAlmostEqual(det, 0.64, delta=1e-12)
        # (1, x0) M^-1 (1, x0)' from the explicit 2 x 2 inverse
        inverse = ((m[1][1] / det, -m[0][1] / det), (-m[1][0] / det, m[0][0] / det))
        c = (1.0, self.x0)
        variance = sum(c[i] * inverse[i][j] * c[j] for i in range(2) for j in range(2))
        self.assertAlmostEqual(variance, 1.0, delta=1e-12)

    def test_fx_12_copt_calibration_numerical_minimizer(self) -> None:
        """FX-12-COPT-CALIBRATION: minimization over w in (0.01, 0.99) gives 0.8."""
        lo, hi = 0.01, 0.99
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(200):
            a = hi - ratio * (hi - lo)
            b = lo + ratio * (hi - lo)
            if line_prediction_variance(a, self.x0) < line_prediction_variance(
                b, self.x0
            ):
                hi = b
            else:
                lo = a
        minimizer = 0.5 * (lo + hi)
        self.assertAlmostEqual(minimizer, 0.8, delta=1e-6)
        self.assertAlmostEqual(
            line_prediction_variance(minimizer, self.x0), 1.0, delta=1e-12
        )

    def test_fx_12_copt_calibration_lower_bound_every_design(self) -> None:
        """FX-12-COPT-CALIBRATION: no design on [-1, 1] has variance below 1."""
        rng = random.Random(7)
        problem = MeasurementAwareDesignProblem(
            tuple(-1.0 + i / 10 for i in range(21)), line_basis
        )
        for _ in range(200):
            raw = [rng.random() + 1e-3 for _ in range(21)]
            total = sum(raw)
            design = ApproximateDesign(
                problem.candidates, tuple(w / total for w in raw)
            )
            m = problem.information(design)
            det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
            variance = (m[1][1] - 2 * self.x0 * m[0][1] + self.x0**2 * m[0][0]) / det
            self.assertGreaterEqual(variance, 1.0 - 1e-12)

    def test_fx_12_copt_calibration_algorithm_on_end_points(self) -> None:
        """FX-12-COPT-CALIBRATION: the iteration finds masses 0.2 and 0.8."""
        result = c_optimal_design([-1.0, 1.0], line_basis, (1.0, self.x0))
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.design.weights[1], 0.8, delta=1e-6)
        self.assertAlmostEqual(result.variance, 1.0, delta=1e-6)
        self.assertLessEqual(result.max_ratio, 1.0 + 1e-6)

    def test_fx_12_copt_calibration_algorithm_on_grid(self) -> None:
        """FX-12-COPT-CALIBRATION: a grid design reaches the same bound 1."""
        problem = MeasurementAwareDesignProblem(
            tuple(-1.0 + i / 10 for i in range(21)), line_basis
        )
        result = problem.c_optimal((1.0, self.x0))
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.variance, 1.0, delta=1e-5)
        self.assertLessEqual(result.max_ratio, 1.0 + 1e-6)
        mean_x = sum(
            w * x
            for (x,), w in zip(result.design.points, result.design.weights, strict=True)
        )
        self.assertAlmostEqual(mean_x, self.x0, delta=1e-4)

    def test_c_optimal_validation(self) -> None:
        """A zero contrast or a wrong-length contrast is refused."""
        with self.assertRaises(ValueError):
            c_optimal_design([-1.0, 1.0], line_basis, (0.0, 0.0))
        with self.assertRaises(ValueError):
            c_optimal_design([-1.0, 1.0], line_basis, (1.0,))
        with self.assertRaises(ValueError):
            line_c_optimal_masses(1.0)
        with self.assertRaises(ValueError):
            line_prediction_variance(1.0, 0.0)


class CalibrationAllocationTests(StoredValueMixin):
    """Calibration readings versus repeated readings."""

    v, s, r, rc = 4.0, 0.5, 1.0, 1.0

    def test_fx_12_eig_shared_offset_without_calibration(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: k = 0 gives the shared-offset gain."""
        for n in (1, 5, 20):
            self.assertAlmostEqual(
                calibration_information_gain(self.v, self.s, self.r, n, self.rc, 0),
                shared_offset_information_gain(self.v, self.r, self.s, n),
                delta=1e-12,
            )
        self.assert_stored(
            calibration_information_gain(self.v, self.s, self.r, 5, self.rc, 0),
            "0.9521187263",
        )

    def test_gain_matches_joint_minus_conditional(self) -> None:
        """EIG on theta = joint EIG of (theta, b) minus EIG of b given theta."""
        for n, k in ((3, 0), (3, 2), (6, 5)):
            jac = [[1.0, 1.0]] * n + [[0.0, 1.0]] * k
            noise = [self.r] * n + [self.rc] * k
            joint = linear_gaussian_information_gain(
                jac, [[self.v, 0.0], [0.0, self.s]], noise_variances=noise
            )
            conditional = linear_gaussian_information_gain(
                [[1.0]] * (n + k), [[self.s]], noise_variances=noise
            )
            theta = calibration_information_gain(self.v, self.s, self.r, n, self.rc, k)
            self.assertAlmostEqual(theta, joint - conditional, delta=1e-10)

    def test_calibration_is_not_submodular(self) -> None:
        """Calibration alone gives 0 about theta but adds after one reading."""
        alone = calibration_information_gain(self.v, self.s, self.r, 0, self.rc, 3)
        self.assertEqual(alone, 0.0)
        base = calibration_information_gain(self.v, self.s, self.r, 1, self.rc, 0)
        after = calibration_information_gain(self.v, self.s, self.r, 1, self.rc, 3)
        self.assertGreater(after - base, alone + 1e-3)

    def test_calibration_raises_the_limit(self) -> None:
        """Enough calibration readings push the gain past the no-calibration limit."""
        limit = shared_offset_information_limit(self.v, self.s)
        value = calibration_information_gain(self.v, self.s, self.r, 200, self.rc, 200)
        self.assertGreater(value, limit)

    def test_search_matches_brute_force(self) -> None:
        """The search equals an independent enumeration and rejects before scoring."""
        search = search_calibration_allocation(
            12.0,
            1.0,
            2.0,
            prior_variance=self.v,
            offset_variance=self.s,
            noise_variance=self.r,
            calibration_variance=self.rc,
        )
        best_value = -1.0
        best_pair = (0, 0)
        feasible = 0
        for n in range(1, 13):
            for k in range(0, 7):
                if n * 1.0 + k * 2.0 <= 12.0:
                    feasible += 1
                    g = calibration_information_gain(
                        self.v, self.s, self.r, n, self.rc, k
                    )
                    if g > best_value + 1e-12:
                        best_value, best_pair = g, (n, k)
        self.assertEqual(len(search.scored), feasible)
        self.assertEqual((search.best.readings, search.best.calibrations), best_pair)
        self.assertAlmostEqual(search.best.information_gain, best_value, delta=1e-12)
        self.assertEqual(search.rejected, 12 * 7 - feasible)
        self.assertTrue(all(x.cost <= 12.0 for x in search.scored))
        self.assertGreater(search.best.calibrations, 0)
        gains = [x.information_gain for x in search.scored]
        self.assertEqual(gains, sorted(gains, reverse=True))

    def test_search_is_deterministic_and_reports_ties(self) -> None:
        """Repeated calls agree and ties are listed, the cheapest chosen."""
        kwargs = {
            "prior_variance": self.v,
            "offset_variance": self.s,
            "noise_variance": self.r,
            "calibration_variance": self.rc,
        }
        a = search_calibration_allocation(10.0, 1.0, 1.0, **kwargs)
        b = search_calibration_allocation(10.0, 1.0, 1.0, **kwargs)
        self.assertEqual(a, b)
        loose = search_calibration_allocation(
            10.0, 1.0, 1.0, tie_tolerance=10.0, **kwargs
        )
        self.assertEqual(len(loose.ties), len(loose.scored))
        self.assertEqual(loose.best.cost, min(x.cost for x in loose.scored))
        capped = search_calibration_allocation(
            10.0, 1.0, 1.0, max_calibrations=0, **kwargs
        )
        self.assertEqual(capped.best.calibrations, 0)
        self.assertEqual(capped.best.readings, 10)

    def test_search_refuses_unaffordable_budget(self) -> None:
        """A budget below one reading is an error."""
        with self.assertRaises(ValueError):
            search_calibration_allocation(
                0.5,
                1.0,
                1.0,
                prior_variance=self.v,
                offset_variance=self.s,
                noise_variance=self.r,
                calibration_variance=self.rc,
            )

    def test_argument_validation(self) -> None:
        """Non-positive variances and negative counts are refused."""
        with self.assertRaises(ValueError):
            shared_offset_information_gain(0.0, 1.0, 0.5, 1)
        with self.assertRaises(ValueError):
            shared_offset_information_gain(4.0, 1.0, -0.5, 1)
        with self.assertRaises(ValueError):
            shared_offset_information_gain(4.0, 1.0, 0.5, 0)
        with self.assertRaises(ValueError):
            shared_offset_information_limit(4.0, 0.0)
        with self.assertRaises(ValueError):
            calibration_information_gain(4.0, 0.5, 1.0, -1, 1.0, 0)


if __name__ == "__main__":
    unittest.main()
