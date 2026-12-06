"""Regression tests for defects found by an external certified-reference evaluation.

Oracles are independent of the code under test: exact rational arithmetic
(``fractions``), parameters that generated noise-free synthetic data, and a
fine-step Runge-Kutta integration written out in this file (ADR-0478).
"""

from __future__ import annotations

import math
import re
import unittest
import warnings
from decimal import Decimal
from fractions import Fraction

from uncertis.engineering.aerospace.entry import ExponentialAtmosphere
from uncertis.engineering.aerospace.entry_reconstruction import (
    EntryReconstructionSetup,
    reconstruct_entry_batch,
    reconstruct_entry_filter,
    simulate_entry_measurements,
    synthesize_entry_truth,
)
from uncertis.numerics.optimize import (
    central_jacobian,
    gauss_newton_covariance,
    least_squares,
)
from uncertis.numerics.optimize.results import LeastSquaresResult
from uncertis.stats.inference import InputRoundingWarning, one_way_anova

# Deterministic pseudo-noise in [-0.5, 0.5): fractional parts of k * golden ratio.
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def _noise(k: int) -> float:
    return (k * _GOLDEN) % 1.0 - 0.5


def _exact_anova(groups: list[list[Fraction]]) -> tuple[Fraction, Fraction]:
    n = sum(len(g) for g in groups)
    grand = sum(sum(g) for g in groups) / n
    means = [sum(g) / len(g) for g in groups]
    ssb = sum(len(g) * (m - grand) ** 2 for g, m in zip(groups, means, strict=True))
    ssw = sum((v - m) ** 2 for g, m in zip(groups, means, strict=True) for v in g)
    return ssb, ssw


class AnovaExactCentringTests(unittest.TestCase):
    """Decimal data with 13 constant leading digits keep full accuracy."""

    def setUp(self) -> None:
        """Build offset decimal groups and their exact sums of squares."""
        offset = Decimal("1000000000000")
        tails = [
            ["0.4", "0.3", "0.5", "0.3", "0.5", "0.3", "0.5"],
            ["0.3", "0.2", "0.4", "0.2", "0.4", "0.2", "0.4"],
            ["0.5", "0.4", "0.6", "0.4", "0.6", "0.4", "0.6"],
        ]
        self.decimal_groups = [[offset + Decimal(t) for t in g] for g in tails]
        self.ssb, self.ssw = _exact_anova(
            [[Fraction(v) for v in g] for g in self.decimal_groups]
        )

    def test_decimal_input_recovers_the_exact_sums_of_squares(self) -> None:
        """Decimal input recovers the exact sums of squares."""
        result = one_way_anova(*self.decimal_groups)
        self.assertAlmostEqual(result.ss_between / float(self.ssb), 1.0, delta=1e-14)
        self.assertAlmostEqual(result.ss_within / float(self.ssw), 1.0, delta=1e-14)
        f_exact = (self.ssb / 2) / (self.ssw / 18)
        self.assertAlmostEqual(result.statistic / float(f_exact), 1.0, delta=1e-13)

    def test_fraction_input_matches_decimal_input(self) -> None:
        """Fraction input matches decimal input."""
        fractions = [[Fraction(v) for v in g] for g in self.decimal_groups]
        a = one_way_anova(*fractions)
        b = one_way_anova(*self.decimal_groups)
        self.assertEqual((a.ss_between, a.ss_within), (b.ss_between, b.ss_within))

    def test_float_input_is_exact_for_the_rounded_data(self) -> None:
        """Float input is exact for the rounded data."""
        # Binary64 rounding of 1e12 + 0.x costs digits before the call; the
        # routine itself must match exact arithmetic on the doubles it got.
        floats = [[float(v) for v in g] for g in self.decimal_groups]
        ssb, ssw = _exact_anova([[Fraction(v) for v in g] for g in floats])
        with self.assertWarns(InputRoundingWarning):
            result = one_way_anova(*floats)
        self.assertAlmostEqual(result.ss_between / float(ssb), 1.0, delta=1e-12)
        self.assertAlmostEqual(result.ss_within / float(ssw), 1.0, delta=1e-12)

    def test_float_offset_warning_bounds_the_digits_kept(self) -> None:
        """The warning's digit count is a lower bound on the digits kept."""
        floats = [[float(v) for v in g] for g in self.decimal_groups]
        with self.assertWarns(InputRoundingWarning) as caught:
            result = one_way_anova(*floats)
        stated = float(
            re.search(r"keep only ([0-9.]+) correct", str(caught.warning))[1]
        )
        kept = min(
            -math.log10(abs(result.ss_between - float(self.ssb)) / float(self.ssb)),
            -math.log10(abs(result.ss_within - float(self.ssw)) / float(self.ssw)),
        )
        self.assertLessEqual(stated, kept)
        self.assertGreater(stated, kept - 3.0)

    def test_exact_integer_and_ordinary_data_do_not_warn(self) -> None:
        """No warning when rounding cannot cost six digits."""
        big = 10**12
        cases = {
            "decimal": self.decimal_groups,
            "python integers": [[big + 1, big + 2, big + 4], [big + 7, big + 9]],
            "integer floats": [[1e12 + 1, 1e12 + 2, 1e12 + 4], [1e12 + 7, 1e12 + 9]],
            "ordinary": [[0.4, 0.3, 0.5], [0.3, 0.2, 0.45]],
            "offset 1e6": [[1e6 + 0.4, 1e6 + 0.3, 1e6 + 0.5], [1e6 + 0.3, 1e6 + 0.2]],
        }
        for label, groups in cases.items():
            with self.subTest(label), warnings.catch_warnings():
                warnings.simplefilter("error", InputRoundingWarning)
                one_way_anova(*groups)

    def test_invalid_exact_values_are_refused(self) -> None:
        """Invalid exact values are refused."""
        with self.assertRaises(ValueError):
            one_way_anova([Decimal("1"), Decimal("NaN")], [Decimal("2"), Decimal("3")])
        with self.assertRaises(TypeError):
            one_way_anova([Decimal("1"), "2"], [Decimal("2"), Decimal("3")])
        with self.assertRaises(TypeError):
            one_way_anova([Decimal("1"), True], [Decimal("2"), Decimal("3")])
        # Beyond binary64, refused at once rather than overflowing or building
        # a Fraction with an enormous denominator.
        for extreme in (Decimal("1e400"), Decimal("1e-99999")):
            with self.assertRaisesRegex(ValueError, "binary64 range"):
                one_way_anova([extreme, Decimal("1")], [Decimal("2"), Decimal("3")])

    def test_only_the_centred_values_must_fit_binary64(self) -> None:
        """Offsets near 1e308 are accepted; differences below 1e-308 are refused."""
        # An offset of 1.7e308 with differences of 1e150, whose squares fit.
        base, unit = 17 * 10**307, 10**150
        large = one_way_anova(
            [Decimal(base), Decimal(base + unit)],
            [Decimal(base + 2 * unit), Decimal(base + 4 * unit)],
        )
        small = one_way_anova([Decimal(0), Decimal(1)], [Decimal(2), Decimal(4)])
        self.assertAlmostEqual(large.statistic, small.statistic, delta=1e-12)
        with self.assertRaisesRegex(ValueError, "binary64 range"):
            one_way_anova(
                [Decimal("1e-330"), Decimal("2e-330")],
                [Decimal("3e-330"), Decimal("5e-330")],
            )

    def test_wide_integers_stay_exact(self) -> None:
        """Integers wider than 2^53 next to a Decimal are centred exactly."""
        big = 2**60
        wide = one_way_anova([big, big + 2, Decimal(big + 4)], [big + 10, big + 12])
        small = one_way_anova([Decimal(0), 2, 4], [10, 12])
        self.assertEqual(wide.ss_between, small.ss_between)
        self.assertEqual(wide.ss_within, small.ss_within)


class LevenbergMarquardtTests(unittest.TestCase):
    """Far starts, out-of-domain trial points and convergence at rounding level."""

    def test_overflowing_trial_point_is_a_rejected_step(self) -> None:
        """Overflowing trial point is a rejected step."""

        def residual(x):
            if x[0] > 3.5:
                raise OverflowError("outside the model's domain")
            return (x[0] * x[0] - 9.0,)

        result = least_squares(residual, [0.5])
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0], 3.0, delta=1e-9)

    def test_far_start_of_a_rational_model_fits_the_default_budget(self) -> None:
        """The default trial budget reaches a minimum 300 trials away."""
        # y = b1 (x^2 + x b2) / (x^2 + x b3 + b4) on the Kowalik-Osborne
        # abscissae, with deterministic noise. From a start a hundred times
        # too large the trust region needs about 300 trials; 200 are not
        # enough, and the limit must then say how far the point is.
        xs = [4.0, 2.0, 1.0, 0.5, 0.25, 1 / 6, 0.125, 0.1, 1 / 12, 1 / 14, 0.0625]

        def model(b, x):
            return b[0] * (x * x + x * b[1]) / (x * x + x * b[2] + b[3])

        def gradient(b, x):
            top, bottom = x * x + x * b[1], x * x + x * b[2] + b[3]
            return (
                top / bottom,
                b[0] * x / bottom,
                -b[0] * top * x / bottom**2,
                -b[0] * top / bottom**2,
            )

        ys = [
            model((0.2, 0.3, 0.1, 0.1), x) + 0.005 * math.sin(2.3 * k + 0.4)
            for k, x in enumerate(xs)
        ]

        def residual(b):
            return [y - model(b, x) for x, y in zip(xs, ys, strict=True)]

        def jacobian(b):
            return [[-g for g in gradient(b, x)] for x in xs]

        far = least_squares(residual, [25.0, 39.0, 41.5, 39.0], jacobian=jacobian)
        near = least_squares(residual, [10.0, 10.0, 10.0, 10.0], jacobian=jacobian)
        self.assertTrue(far.converged, far.message)
        self.assertTrue(near.converged, near.message)
        self.assertGreater(far.iterations, 200)
        for a, b in zip(far.x, near.x, strict=True):
            self.assertAlmostEqual(a / b, 1.0, delta=1e-5)
        # First-order condition, computed here from the analytic gradient.
        r = residual(far.x)
        rnorm = math.hypot(*r)
        for i in range(4):
            column = [gradient(far.x, x)[i] for x in xs]
            cosine = abs(math.fsum(c * v for c, v in zip(column, r, strict=True)))
            self.assertLess(cosine / (math.hypot(*column) * rnorm), 1e-4)

        short = least_squares(
            residual, [25.0, 39.0, 41.5, 39.0], jacobian=jacobian, max_iterations=200
        )
        self.assertFalse(short.converged)
        self.assertEqual(short.iterations, 200)
        self.assertRegex(
            short.message,
            r"^iteration limit reached after 200 trial steps; the largest cosine "
            r"between r and a Jacobian column is \d\.\de[-+]\d\d, and a minimum "
            r"needs at most 1\.0e-04$",
        )

    @staticmethod
    def _peak(b, x):
        return b[0] / b[1] * math.exp(-0.5 * ((x - b[2]) / b[1]) ** 2)

    def _peak_residual(self, xs, amplitude):
        truth = (1.55, 4.09, 451.5)
        ys = [self._peak(truth, x) + amplitude * _noise(k) for k, x in enumerate(xs)]
        return lambda b: [y - self._peak(b, x) for x, y in zip(xs, ys, strict=True)]

    def test_gaussian_peak_from_a_far_start(self) -> None:
        """Gaussian peak from a far start."""
        # Peak model y = b1/b2 exp(-((x - b3)/b2)^2 / 2) on a grid dense only
        # near the peak (the x positions of a NIST StRD peak problem). From
        # (1, 10, 500) the width and centre columns fade; scaling by the
        # current diag(J'J) walked off to b3 ~ 8e3 until the iteration limit.
        xs = [400.0 + 5.0 * k for k in range(8)]
        xs += [436.5 + 1.5 * k for k in range(20)]
        xs += [465.0 + 5.0 * k for k in range(1, 8)]
        residual = self._peak_residual(xs, 1e-3)
        result = least_squares(
            residual, [1.0, 10.0, 500.0], tolerance=1e-15, max_iterations=1000
        )
        self.assertTrue(result.converged, result.message)
        for got, want in zip(result.x, (1.55, 4.09, 451.5), strict=True):
            self.assertAlmostEqual(got / want, 1.0, delta=1e-2)

    def test_minimum_at_rounding_level_is_reported_converged(self) -> None:
        """Minimum at rounding level is reported converged."""
        # From a near start the old loop found the minimum and then reported
        # "damping exceeded" because no step could lower the cost further.
        residual = self._peak_residual([400.0 + 5.0 * k for k in range(21)], 1e-3)
        result = least_squares(
            residual, [1.5, 5.0, 450.0], tolerance=1e-15, max_iterations=1000
        )
        self.assertTrue(result.converged, result.message)
        self.assertAlmostEqual(result.x[2], 451.5, delta=0.05)

    def test_plateau_is_a_declared_failure(self) -> None:
        """Plateau is a declared failure."""
        # y = b1 (1 - exp(-b2 x)) with b2 driven to ~100: the b2 column is
        # ~exp(-100) and the fit is the constant mean, not a minimum in b2.
        xs = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        ys = [
            213.8 * (1.0 - math.exp(-0.547 * x)) + _noise(k) for k, x in enumerate(xs)
        ]

        def residual(b):
            return [
                y - b[0] * (1.0 - math.exp(-b[1] * x))
                for x, y in zip(xs, ys, strict=True)
            ]

        result = least_squares(residual, [ys[-1] / 1.3, 120.0])
        self.assertFalse(result.converged)
        self.assertIn("no effect on the residual", result.message)

    def test_tiny_parameters_get_steps_of_their_own_size(self) -> None:
        """Tiny parameters need their typical scale; without it the solve fails."""
        # Rational model with a 1e-7 coefficient and no analytic Jacobian. With
        # the default typical scale of one the finite-difference column of the
        # 1e-7 coefficient is wrong, and the solve must not claim a minimum.
        truth = (2.0, -3e-3, 1.5e-7)
        xs = [10.0 * k for k in range(1, 60)]

        def model(b, x):
            return (b[0] + b[1] * x) / (1.0 + b[2] * x * x)

        ys = [model(truth, x) for x in xs]

        def residual(b):
            return [y - model(b, x) for x, y in zip(xs, ys, strict=True)]

        start = [1.8, -2.7e-3, 1.35e-7]
        blind = least_squares(residual, start, tolerance=1e-14)
        self.assertFalse(blind.converged, blind.message)
        result = least_squares(
            residual, start, tolerance=1e-14, typical_scale=[1.0, 1e-3, 1e-7]
        )
        self.assertTrue(result.converged, result.message)
        for got, want in zip(result.x, truth, strict=True):
            self.assertAlmostEqual(got / want, 1.0, delta=1e-6)

    def test_far_exponential_start_never_claims_a_false_minimum(self) -> None:
        """Far starts of ``a exp(b t)`` either reach the minimum or fail declared."""
        ts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [2.0 * math.exp(0.3 * t) for t in ts]

        def residual(b):
            return [y - b[0] * math.exp(b[1] * t) for t, y in zip(ts, ys, strict=True)]

        def jacobian(b):
            return [[-math.exp(b[1] * t), -b[0] * t * math.exp(b[1] * t)] for t in ts]

        for b0 in (4.0, 6.0, 10.0, 20.0):
            with self.subTest(b0=b0):
                result = least_squares(residual, [1.0, b0], jacobian=jacobian)
                if result.converged:
                    self.assertLess(result.cost, 1e-20)
                    self.assertAlmostEqual(result.x[1], 0.3, delta=1e-10)
                else:
                    self.assertGreater(result.cost, 1.0)
        # From b0 = 10 the minimum is reached although the Jacobian columns
        # shrink by twenty orders of magnitude on the way (no false plateau).
        self.assertTrue(
            least_squares(residual, [1.0, 10.0], jacobian=jacobian).converged
        )

    def test_parameters_estimated_near_zero_are_not_plateaus(self) -> None:
        """A slope whose estimate is near zero is identified, not flat."""
        t = [-2.0, -1.0, 0.0, 1.0, 2.0]
        y = [1.0, 2.0, 0.0, 2.0, 1.0]
        for b0 in (1e-30, 1e-20, 0.0):
            with self.subTest(b0=b0):
                result = least_squares(
                    lambda b: [
                        yi - b[0] - b[1] * ti for ti, yi in zip(t, y, strict=True)
                    ],
                    [0.3, b0],
                    jacobian=lambda b: [[-1.0, -ti] for ti in t],
                )
                self.assertTrue(result.converged, result.message)
                self.assertAlmostEqual(result.x[0], 1.2, delta=1e-12)
                self.assertLess(abs(result.x[1]), 1e-12)

    def test_zero_start_with_large_columns_takes_full_steps(self) -> None:
        """A zero start states no scale; the first radius must not freeze it."""
        ts = [1.0, 2.0, 3.0, 4.0]
        for scale in (1e8, 1e12, 1e30):
            with self.subTest(scale=scale):
                result = least_squares(
                    lambda b, s=scale: [s * (b[0] * t - 2.0 * t) for t in ts], [0.0]
                )
                self.assertTrue(result.converged, result.message)
                self.assertAlmostEqual(result.x[0], 2.0, delta=1e-12)

    def test_heavily_weighted_row_is_not_a_false_minimum(self) -> None:
        """A small cosine caused by one heavy residual row is not convergence."""
        for weight, tolerance in ((1e10, 1e-10), (1e6, 1e-6)):
            with self.subTest(weight=weight):
                result = least_squares(
                    lambda b, k=weight: [k * (b[1] - b[0] ** 2), 1.0 - b[0]],
                    [-1.2, 1.44],
                    jacobian=lambda b, k=weight: [[-2.0 * k * b[0], k], [-1.0, 0.0]],
                    tolerance=tolerance,
                )
                if result.converged:
                    self.assertLess(result.cost, 1e-12)

    def test_unidentified_parameter_stays_in_place(self) -> None:
        """A parameter the residual ignores does not drift along the null space."""
        ts = [1.0, 2.0, 3.0]
        result = least_squares(
            lambda b: [b[0] * t - 2.0 * t - 0.1 * (-1) ** k for k, t in enumerate(ts)],
            [1.0, 5.0],
            jacobian=lambda b: [[t, 0.0] for t in ts],
        )
        self.assertFalse(result.converged)
        self.assertIn("parameter 1", result.message)
        self.assertAlmostEqual(result.x[1], 5.0, delta=1e-8)

    def test_degenerate_minimum_is_declared_with_its_reason(self) -> None:
        """A minimum where the only column vanishes is not claimed, and says so."""
        ts = [1.0, 2.0, 3.0, 4.0]
        ys = [-1.0, -2.1, -2.9, -4.2]
        result = least_squares(
            lambda b: [y - b[0] ** 2 * t for t, y in zip(ts, ys, strict=True)], [1.0]
        )
        self.assertFalse(result.converged)
        self.assertIn("degenerate minimum", result.message)
        self.assertLess(abs(result.x[0]), 1e-3)

    def test_inaccurate_difference_jacobian_is_not_reported_as_a_minimum(
        self,
    ) -> None:
        """A difference Jacobian that moves the solution is not a convergence."""
        # A rational model with coefficients near 1e-3 and 2e-5 (the shape of
        # NIST Kirby2): the default step is many times the small coefficients,
        # and the point where the difference Jacobian is orthogonal to r lies
        # 1e-3 away from the minimum.
        b0 = (
            1.6745063063,
            -0.13927397867,
            2.5961181191e-3,
            -1.724181187e-3,
            2.1664802578e-5,
        )
        xs = [9.65 + (78.6 - 9.65) * k / 19 for k in range(20)]

        def model(b, x):
            return (b[0] + b[1] * x + b[2] * x * x) / (1.0 + b[3] * x + b[4] * x * x)

        ys = [model(b0, x) + 0.16 * math.sin(2.3 * k + 0.4) for k, x in enumerate(xs)]

        def residual(b):
            return [y - model(b, x) for x, y in zip(xs, ys, strict=True)]

        def jacobian(b):
            rows = []
            for x in xs:
                den = 1.0 + b[3] * x + b[4] * x * x
                num = b[0] + b[1] * x + b[2] * x * x
                rows.append(
                    [
                        -1 / den,
                        -x / den,
                        -x * x / den,
                        num * x / den**2,
                        num * x * x / den**2,
                    ]
                )
            return rows

        exact = least_squares(residual, b0, jacobian=jacobian, tolerance=1e-14)
        self.assertTrue(exact.converged)
        blind = least_squares(residual, b0)
        self.assertFalse(blind.converged, blind.message)
        self.assertIn("finite-difference Jacobian", blind.message)
        scaled = least_squares(residual, b0, typical_scale=[abs(v) for v in b0])
        self.assertTrue(scaled.converged, scaled.message)
        for got, want in zip(scaled.x, exact.x, strict=True):
            self.assertLess(abs(got - want), 1e-5 * abs(want))

    def test_central_jacobian_default_scale_is_documented_behaviour(self) -> None:
        """Central jacobian default scale is documented behaviour."""

        # Default typical scale 1: a 1e-7 coordinate gets an absolute step near
        # eps^(1/3) ~ 6e-6, far larger than itself; passing typical_scale fixes it.
        def f(b):
            return (1.0 / (1.0 + b[0] * 1e4),)

        b = (1e-7,)
        exact = -1e4 / (1.0 + 1e-7 * 1e4) ** 2
        default, _ = central_jacobian(f, b)
        scaled, _ = central_jacobian(f, b, typical_scale=(1e-7,))
        self.assertGreater(abs(default[0][0] / exact - 1.0), 1e-3)
        self.assertLess(abs(scaled[0][0] / exact - 1.0), 1e-8)


def _exact_inverse(matrix):
    """Invert a small matrix of Fractions by Gauss-Jordan elimination."""
    size = len(matrix)
    work = [
        [*row, *(Fraction(int(i == j)) for j in range(size))]
        for i, row in enumerate(matrix)
    ]
    for c in range(size):
        pivot = next(r for r in range(c, size) if work[r][c] != 0)
        work[c], work[pivot] = work[pivot], work[c]
        work[c] = [v / work[c][c] for v in work[c]]
        for r in range(size):
            if r != c:
                work[r] = [
                    a - work[r][c] * b for a, b in zip(work[r], work[c], strict=True)
                ]
    return [row[size:] for row in work]


class GaussNewtonCovarianceTests(unittest.TestCase):
    """The covariance comes from the QR factor of ``J``, not from ``J'J``."""

    @staticmethod
    def _result(jacobian):
        """Wrap a Jacobian in a least-squares result."""
        n, m = len(jacobian[0]), len(jacobian)
        return LeastSquaresResult(
            (0.0,) * n, (0.0,) * m, 0.0, jacobian, 0, 0, True, "test"
        )

    def test_ill_conditioned_jacobian_keeps_its_digits(self) -> None:
        """Badly scaled columns (condition 5.7e11) do not cost ``cond^2 eps``."""
        step = 1e-6
        jacobian = tuple((1.0, 1.0 + k * step, (k * step) ** 2) for k in range(6))
        exact = [[Fraction(v) for v in row] for row in jacobian]
        gram = [
            [sum(row[i] * row[j] for row in exact) for j in range(3)] for i in range(3)
        ]
        reference = _exact_inverse(gram)
        covariance = gauss_newton_covariance(self._result(jacobian), noise_variance=1.0)
        for i in range(3):
            for j in range(3):
                error = abs(Fraction(covariance[i][j]) - reference[i][j])
                self.assertLess(float(error / abs(reference[i][j])), 1e-8)

    def test_undefined_covariances_are_refused(self) -> None:
        """Too few rows, non-finite entries and out-of-range variances raise."""
        cases = {
            "at least as many residuals": ((1.0, 2.0),),
            "Jacobian must be finite": ((1.0, 0.0), (0.0, math.nan), (1.0, 1.0)),
            "binary64 range": ((1.0, 0.0), (0.0, 1e-200), (1.0, 0.0)),
        }
        for reason, jacobian in cases.items():
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                gauss_newton_covariance(self._result(jacobian), noise_variance=1.0)

    def test_rank_deficient_jacobian_is_refused(self) -> None:
        """Duplicate columns leave the covariance undefined."""
        jacobian = tuple((1.0, 2.0, 2.0) for _ in range(2)) + ((0.0, 1.0, 1.0),)
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            gauss_newton_covariance(self._result(jacobian), noise_variance=1.0)


class EntryPlanetTests(unittest.TestCase):
    """The reconstruction scenario accepts another planet's radius and ``mu``."""

    MARS = {"planet_radius": 3.3895e6, "gravitational_parameter": 4.2828e13}

    @staticmethod
    def _reference_altitudes(setup: EntryReconstructionSetup) -> list[float]:
        atmosphere = setup.base_atmosphere
        i2b = 0.5 / setup.ballistic_coefficient
        radius, mu = setup.planet_radius, setup.gravitational_parameter

        def rhs(s):
            h, v, g = s
            r = radius + h
            grav = mu / (r * r)
            drag = atmosphere.density(h) * v * v * i2b
            return (
                v * math.sin(g),
                -drag - grav * math.sin(g),
                (v / r - grav / v) * math.cos(g),
            )

        state = (setup.entry_altitude, setup.entry_speed, setup.flight_path_angle)
        out, steps, dt = [state[0]], 64, setup.sample_interval
        h = dt / steps
        for _ in range(setup.samples):
            for _ in range(steps):
                k1 = rhs(state)
                k2 = rhs(tuple(s + 0.5 * h * k for s, k in zip(state, k1, strict=True)))
                k3 = rhs(tuple(s + 0.5 * h * k for s, k in zip(state, k2, strict=True)))
                k4 = rhs(tuple(s + h * k for s, k in zip(state, k3, strict=True)))
                state = tuple(
                    s + h / 6.0 * (a + 2.0 * b + 2.0 * c + d)
                    for s, a, b, c, d in zip(state, k1, k2, k3, k4, strict=True)
                )
            out.append(state[0])
        return out

    def test_defaults_are_earth(self) -> None:
        """Defaults are earth."""
        from uncertis.engineering.aerospace.ascent import EARTH_MU, EARTH_RADIUS

        setup = EntryReconstructionSetup()
        self.assertEqual(setup.planet_radius, EARTH_RADIUS)
        self.assertEqual(setup.gravitational_parameter, EARTH_MU)

    def test_truth_follows_the_given_planet(self) -> None:
        """Truth follows the given planet."""
        setup = EntryReconstructionSetup(
            base_atmosphere=ExponentialAtmosphere(
                surface_density=0.02, scale_height=11_100.0
            ),
            entry_speed=5_500.0,
            duration=100.0,
            **self.MARS,
        )
        truth = synthesize_entry_truth(setup, seed=1, amplitude=1e-12)
        reference = self._reference_altitudes(setup)
        for got, want in zip(truth.altitude, reference, strict=True):
            self.assertAlmostEqual(got, want, delta=0.5)
        earth = synthesize_entry_truth(
            EntryReconstructionSetup(
                base_atmosphere=setup.base_atmosphere,
                entry_speed=setup.entry_speed,
                duration=setup.duration,
            ),
            seed=1,
            amplitude=1e-12,
        )
        self.assertGreater(abs(earth.altitude[-1] - truth.altitude[-1]), 1_000.0)

    def test_filter_and_batch_use_the_given_planet(self) -> None:
        """The filter and the batch inversion propagate with the setup's planet."""
        common = {
            "base_atmosphere": ExponentialAtmosphere(
                surface_density=0.02, scale_height=11_100.0
            ),
            "entry_speed": 5_500.0,
            "duration": 100.0,
        }
        mars = EntryReconstructionSetup(**common, **self.MARS)
        truth = synthesize_entry_truth(mars, seed=1, amplitude=1e-12)
        data = simulate_entry_measurements(mars, truth, seed=2, noise=False)
        smoothed = reconstruct_entry_filter(mars, data)
        error = max(
            abs(a - b) for a, b in zip(smoothed.altitude, truth.altitude, strict=True)
        )
        self.assertLess(error, 1.0)
        self.assertLess(reconstruct_entry_batch(mars, data).whitened_residual_rms, 1e-6)
        # The same data read with Earth's constants do not fit.
        earth = EntryReconstructionSetup(**common)
        wrong = reconstruct_entry_filter(earth, data)
        error = max(
            abs(a - b) for a, b in zip(wrong.altitude, truth.altitude, strict=True)
        )
        self.assertGreater(error, 1_000.0)
        self.assertGreater(
            reconstruct_entry_batch(earth, data).whitened_residual_rms, 0.1
        )

    def test_non_positive_planet_constants_are_refused(self) -> None:
        """Non positive planet constants are refused."""
        with self.assertRaises(ValueError):
            EntryReconstructionSetup(planet_radius=0.0)
        with self.assertRaises(ValueError):
            EntryReconstructionSetup(gravitational_parameter=-1.0)


if __name__ == "__main__":
    unittest.main()
