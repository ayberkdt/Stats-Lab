"""Guards of the quadratic-gain calibration away from the origin and at its limits.

The least-squares fit of ``y = G x + Q(x) + b`` must not depend on where the
reference standards sit: a design on ``off - 5 ... off + 5`` is the same
problem for every ``off`` and only its representation in the original
variable changes. The expected coefficients, the inverse ``(X'X)^-1`` and the
estimated error variance come from exact rational arithmetic
(:class:`fractions.Fraction`) applied to the very floating-point data that the
fit receives, so they do not pass through the code under test.

The inverse prediction is checked against the closed-form roots of the
parabola ``1 + 2 x + x^2 / 2 = y``, which are ``-2 +- sqrt(2 + 2 y)``; for a
reading below the minimum ``-1`` there is no root and the iteration must not
report one. The term indices are checked as plain integers.

The straight-line fit with errors in both variables is checked against the
closed form of Deming regression, which is its maximum-likelihood estimate
when every standard has the same independent error variances; the estimate
must follow the units of the readings and of the references.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.measurement.calibration.calibration_gain_quadratic import (
    joint_eiv_gain_fit,
    quadratic_gain_fit,
    quadratic_gain_inverse_prediction,
)

_WOBBLE = (
    0.013,
    -0.02,
    0.007,
    0.011,
    -0.015,
    0.004,
    -0.009,
    0.018,
    -0.006,
    0.01,
    -0.012,
)


def _features(
    row: Sequence[Fraction], terms: Sequence[tuple[int, int]]
) -> list[Fraction]:
    """Return the exact design row ``(x, x_k x_l, 1)``.

    Args:
        row: Exact reference vector.
        terms: Index pairs of the quadratic terms.

    Returns:
        The feature row.

    """
    return [*row, *(row[k] * row[level] for k, level in terms), Fraction(1)]


def _invert(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse by Gauss-Jordan elimination.

    Args:
        matrix: Square non-singular matrix of fractions.

    Returns:
        Its inverse.

    """
    n = len(matrix)
    aug = [
        [*row, *(Fraction(int(i == j)) for j in range(n))]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        pivot = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        lead = aug[col][col]
        aug[col] = [v / lead for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col], strict=True)]
    return [row[n:] for row in aug]


def _exact_fit(
    xs: Sequence[Sequence[float]],
    ys: Sequence[float],
    terms: Sequence[tuple[int, int]],
) -> tuple[list[Fraction], list[list[Fraction]], Fraction]:
    """Return the exact least-squares solution for one channel.

    Args:
        xs: Reference vectors as floats (taken exactly).
        ys: Readings as floats (taken exactly).
        terms: Index pairs of the quadratic terms.

    Returns:
        The coefficients ``(G, c, b)``, ``(X'X)^-1`` and the estimated error
        variance ``R'R / (n - width)``.

    """
    rows = [_features([Fraction(v) for v in x], terms) for x in xs]
    width = len(rows[0])
    gram = [
        [sum(r[a] * r[b] for r in rows) for b in range(width)] for a in range(width)
    ]
    inv = _invert(gram)
    rhs = [
        sum(r[a] * Fraction(y) for r, y in zip(rows, ys, strict=True))
        for a in range(width)
    ]
    theta = [sum(inv[a][b] * rhs[b] for b in range(width)) for a in range(width)]
    rss = sum(
        (Fraction(y) - sum(t * f for t, f in zip(theta, r, strict=True))) ** 2
        for r, y in zip(rows, ys, strict=True)
    )
    return theta, inv, rss / (len(rows) - width)


def _parabola_data(off: float) -> tuple[list[float], list[float]]:
    """Return noisy data of ``3 + 0.7 d + 0.01 d^2`` at ``d = x - off`` for 11 points.

    Args:
        off: Centre of the eleven reference standards.

    Returns:
        The reference values and the readings.

    """
    xs = [off + k for k in range(-5, 6)]
    ys = [
        3.0 + 0.7 * (x - off) + 0.01 * (x - off) ** 2 + w
        for x, w in zip(xs, _WOBBLE, strict=True)
    ]
    return xs, ys


class QuadraticFitAwayFromOriginTests(unittest.TestCase):
    """The fit equals the exact least-squares solve at every offset of the standards."""

    def assert_fit_matches(
        self,
        xs: Sequence[Sequence[float]] | Sequence[float],
        ys: Sequence[float],
        terms: Sequence[tuple[int, int]],
        *,
        coef_tol: float = 1e-9,
        cov_tol: float = 1e-8,
        coef_atol: float = 0.0,
    ) -> None:
        """Compare coefficients, ``(X'X)^-1`` and error variance with the exact solve.

        Args:
            xs: Reference vectors.
            ys: Readings of one channel.
            terms: Quadratic terms.
            coef_tol: Relative tolerance of every coefficient.
            cov_tol: Tolerance of ``(X'X)^-1`` relative to ``sqrt(C_ii C_jj)``.
            coef_atol: Absolute allowance added to the coefficient tolerance.

        """
        rows = [tuple(x) if isinstance(x, Sequence) else (x,) for x in xs]
        fit = quadratic_gain_fit(xs, ys, terms)
        theta, inv, var = _exact_fit(rows, ys, terms)
        q, m = len(rows[0]), len(terms)
        got = [*fit.gain[0], *fit.quadratic[0], fit.offset[0]]
        self.assertEqual(len(got), q + m + 1)
        for i, (g, t) in enumerate(zip(got, theta, strict=True)):
            self.assertLessEqual(
                abs(Fraction(g) - t), coef_tol * abs(t) + coef_atol, f"coefficient {i}"
            )
        width = q + m + 1
        for a in range(width):
            for b in range(width):
                scale = math.sqrt(float(inv[a][a]) * float(inv[b][b]))
                self.assertLessEqual(
                    abs(fit.design_inverse[a][b] - float(inv[a][b])),
                    cov_tol * scale,
                    f"design_inverse[{a}][{b}]",
                )
                self.assertLessEqual(
                    abs(fit.covariance[a][b] - float(var) * float(inv[a][b])),
                    cov_tol * float(var) * scale,
                    f"covariance[{a}][{b}]",
                )
        self.assertLessEqual(
            abs(fit.error_covariance[0][0] - float(var)), cov_tol * float(var)
        )

    def test_coefficients_and_covariance_over_offsets(self) -> None:
        """Offsets from the origin to 1e6 with a span of 10 give the exact solve."""
        for off in (0.0, 1e2, 1e3, 1e4, 1e5, 1e6, -1e4, -1e6):
            with self.subTest(off=off):
                xs, ys = _parabola_data(off)
                self.assert_fit_matches(xs, ys, [(0, 0)])

    def test_noise_free_quadratic_coefficient(self) -> None:
        """Noise-free data of ``0.01 d^2`` return the quadratic coefficient to 1e-8."""
        for off in (0.0, 1e3, 1e4, 1e5, 1e6):
            with self.subTest(off=off):
                xs = [off + k for k in range(-5, 6)]
                ys = [3.0 + 0.7 * (x - off) + 0.01 * (x - off) ** 2 for x in xs]
                fit = quadratic_gain_fit(xs, ys, [(0, 0)])
                self.assertAlmostEqual(fit.quadratic[0][0] / 0.01, 1.0, delta=1e-8)

    def test_offset_of_short_design(self) -> None:
        """``x = 1000 ... 1008`` gives the exact offset and a root of the parabola.

        The reading at ``x = 1004`` is also produced by ``x = 981`` (the
        parabola is symmetric about ``1000 - 0.3 / 0.04 = 992.5``), so the
        inverse is one of the two roots and the start selects the one found.
        """
        xs = [1000.0 + k for k in range(9)]
        ys = [5.0 + 0.3 * (x - 1000.0) + 0.02 * (x - 1000.0) ** 2 for x in xs]
        fit = quadratic_gain_fit(xs, ys, [(0, 0)])
        self.assertAlmostEqual(fit.offset[0] / 19705.0, 1.0, delta=1e-9)
        roots = (1004.0, 981.0)
        for start in (None, [1010.0]):
            with self.subTest(start=start):
                inv = quadratic_gain_inverse_prediction(
                    fit, [ys[4]], [[1e-4]], start=start
                )
                self.assertTrue(inv.converged)
                self.assertLess(min(abs(inv.x[0] - r) for r in roots), 1e-6)
        near = quadratic_gain_inverse_prediction(fit, [ys[4]], [[1e-4]], start=[1010.0])
        self.assertAlmostEqual(near.x[0], 1004.0, delta=1e-6)

    def test_two_quantities_with_cross_term(self) -> None:
        """Two quantities at different offsets and scales give the exact solve."""
        pts = []
        ys = []
        for i in range(-3, 4):
            for j in range(-2, 3):
                a, b = 1e4 + 0.5 * i, -2e5 + 20.0 * j
                pts.append((a, b))
                ys.append(
                    1.0
                    + 0.5 * (a - 1e4)
                    - 0.002 * (b + 2e5)
                    + 0.03 * (a - 1e4) * (b + 2e5) / 20.0
                    + 0.004 * (a - 1e4) ** 2
                    + _WOBBLE[(i + 3 + j + 2) % 11]
                )
        terms = [(0, 0), (0, 1)]
        self.assert_fit_matches(pts, ys, terms, coef_tol=1e-8, cov_tol=1e-7)

    def test_well_scaled_data_still_exact(self) -> None:
        """A design around the origin keeps the exact solve (the unchanged case)."""
        for scale in (1e-6, 1.0, 1e6):
            with self.subTest(scale=scale):
                xs = [scale * k for k in range(-5, 6)]
                ys = [
                    3.0 + 0.7 * x / scale + 0.01 * (x / scale) ** 2 + w
                    for x, w in zip(xs, _WOBBLE, strict=True)
                ]
                self.assert_fit_matches(xs, ys, [(0, 0)], coef_tol=1e-8, cov_tol=1e-7)

    def test_ill_conditioned_design_is_refused(self) -> None:
        """Two nearly coincident abscissae out of three distinct ones are refused.

        The condition number of the scaled normal matrix is about ``1.7e10``
        for a gap of ``1e-5`` and grows as ``gap^-2``; the smaller gaps also
        make the Cholesky factorisation fail.
        """
        for gap in (1e-5, 1e-6, 1e-9, 1e-12):
            with self.subTest(gap=gap):
                xs = [0.0, 0.0, 0.0, gap, gap, gap, 1.0, 1.0, 1.0]
                ys = [0.0, 0.1, -0.1, 1.0, 1.1, 0.9, 2.0, 2.1, 1.9]
                with self.assertRaisesRegex(ValueError, "ill-conditioned"):
                    quadratic_gain_fit(xs, ys, [(0, 0)])

    def test_moderately_close_abscissae_are_fitted(self) -> None:
        """Gaps of 1e-2 and 1e-4 are fitted and still match the exact solve."""
        for gap in (1e-2, 1e-4):
            with self.subTest(gap=gap):
                xs = [0.0, 0.0, 0.0, gap, gap, gap, 1.0, 1.0, 1.0]
                ys = [0.0, 0.1, -0.1, 1.0, 1.1, 0.9, 2.0, 2.1, 1.9]
                self.assert_fit_matches(
                    xs, ys, [(0, 0)], coef_tol=1e-6, cov_tol=1e-6, coef_atol=1e-8
                )

    def test_constant_reference_is_refused(self) -> None:
        """A quantity that never changes does not span the design."""
        with self.assertRaisesRegex(ValueError, "span"):
            quadratic_gain_fit([5.0] * 6, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [(0, 0)])


class QuadraticInverseNoRootTests(unittest.TestCase):
    """Convergence of the inverse prediction needs a reproduced reading."""

    @staticmethod
    def _fit():
        """Return the exact fit of ``1 + 2 x + x^2 / 2`` on ``-4 ... 4``."""
        xs = [-4.0 + 0.5 * k for k in range(17)]
        return quadratic_gain_fit(
            xs, [1.0 + 2.0 * x + 0.5 * x * x for x in xs], [(0, 0)]
        )

    def test_reading_below_the_minimum_does_not_converge(self) -> None:
        """For ``y < -1`` no ``x`` has ``f(x) = y``: not converged, with a reason."""
        fit = self._fit()
        for y in (-1.5, -2.0, -10.0, -50.0, -1e6):
            with self.subTest(y=y):
                inv = quadratic_gain_inverse_prediction(fit, [y], [[1e-4]])
                self.assertFalse(inv.converged)
                self.assertIn("not reproduced", inv.reason)

    def test_reading_with_a_root_converges_to_it(self) -> None:
        """For ``y > -1`` the estimate is one of the roots ``-2 +- sqrt(2 + 2 y)``."""
        fit = self._fit()
        for y in (-0.9, -0.5, 0.0, 1.0, 5.0, 40.0):
            with self.subTest(y=y):
                inv = quadratic_gain_inverse_prediction(fit, [y], [[1e-4]])
                roots = (
                    -2.0 - math.sqrt(2.0 + 2.0 * y),
                    -2.0 + math.sqrt(2.0 + 2.0 * y),
                )
                self.assertTrue(inv.converged)
                self.assertEqual(inv.reason, "")
                self.assertLess(min(abs(inv.x[0] - r) for r in roots), 1e-5)

    def test_start_on_the_far_side_still_finds_the_root(self) -> None:
        """A user start near the other root converges to that root."""
        fit = self._fit()
        inv = quadratic_gain_inverse_prediction(fit, [5.0], [[1e-4]], start=[3.0])
        self.assertTrue(inv.converged)
        self.assertAlmostEqual(inv.x[0], -2.0 + math.sqrt(12.0), delta=1e-6)


class QuadraticInverseUnitOfReferenceTests(unittest.TestCase):
    """The inverse prediction does not depend on the unit of the reference.

    The parabola ``y = 1 + 2 t + t^2 / 2`` is calibrated against references
    ``x = a t``. A capacitance in farads with standards of a few picofarads
    has ``a = 1e-12``; the estimate divided by ``a`` is one number for every
    ``a``, and so is the verdict on a reading that no reference gives.
    """

    SCALES = (1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9)

    @staticmethod
    def _fit(scale: float):
        """Return the exact fit of the parabola against ``x = scale * t``."""
        ts = [-4.0 + 0.5 * k for k in range(17)]
        return quadratic_gain_fit(
            [scale * t for t in ts], [1.0 + 2.0 * t + 0.5 * t * t for t in ts], [(0, 0)]
        )

    def test_reading_with_a_root_is_found_at_every_scale(self) -> None:
        """``x / a`` is a root ``-2 +- sqrt(2 + 2 y)`` and reproduces the reading."""
        for scale in self.SCALES:
            fit = self._fit(scale)
            for y in (-0.5, 0.0, 5.0, 40.0):
                with self.subTest(scale=scale, y=y):
                    inv = quadratic_gain_inverse_prediction(fit, [y], [[1e-4]])
                    t = inv.x[0] / scale
                    roots = (
                        -2.0 - math.sqrt(2.0 + 2.0 * y),
                        -2.0 + math.sqrt(2.0 + 2.0 * y),
                    )
                    self.assertTrue(inv.converged, inv.reason)
                    self.assertLess(min(abs(t - r) for r in roots), 1e-6)

    def test_estimate_far_below_the_calibrated_range(self) -> None:
        """A zero check: the reading ``1 + 2e-13`` has the root ``t = 1e-13``.

        The magnitude of such an estimate is no length to measure a step
        in: rounding moves it by a part in a thousand of itself. The
        calibrated range is.
        """
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                inv = quadratic_gain_inverse_prediction(
                    self._fit(scale), [1.0 + 2e-13], [[1e-4]], start=[0.3 * scale]
                )
                self.assertTrue(inv.converged, inv.reason)
                self.assertAlmostEqual(inv.x[0] / scale, 1e-13, delta=1e-14)

    def test_least_squares_estimate_far_below_the_calibrated_range(self) -> None:
        """Two channels that disagree, with their compromise next to zero.

        ``y_1 = 1 + 2 t + t^2 / 2`` and ``y_2 = 3 - t + t^2 / 4`` are read as
        ``(1.01, 3.08 + 1e-9)`` with variances ``1e-4`` and ``4e-4``. The
        weighted sum of squares is smallest near ``t = -6e-11``; the
        reference is the zero of its derivative by bisection. The residuals
        do not vanish there, so rounding moves the estimate by more than
        ``1e-11`` of itself, and only a step measured in the calibrated range
        meets the tolerance.
        """
        y0 = (1.01, 3.08 + 1e-9)
        weight = (1.0 / 1e-4, 1.0 / 4e-4)

        def slope(t: float) -> float:
            f = (1.0 + 2.0 * t + 0.5 * t * t, 3.0 - t + 0.25 * t * t)
            d = (2.0 + t, -1.0 + 0.5 * t)
            return math.fsum(
                w * (y - v) * g for w, y, v, g in zip(weight, y0, f, d, strict=True)
            )

        low, high = -1e-6, 1e-6
        self.assertGreater(slope(low), 0.0)
        self.assertLess(slope(high), 0.0)
        for _ in range(200):
            mid = 0.5 * (low + high)
            if slope(mid) > 0.0:
                low = mid
            else:
                high = mid
        reference = 0.5 * (low + high)
        self.assertLess(abs(reference), 1e-9)
        ts = [-4.0 + 0.5 * k for k in range(17)]
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                fit = quadratic_gain_fit(
                    [scale * t for t in ts],
                    [[1.0 + 2.0 * t + 0.5 * t * t, 3.0 - t + 0.25 * t * t] for t in ts],
                    [(0, 0)],
                    error_covariance=[[1e-4, 0.0], [0.0, 4e-4]],
                )
                inv = quadratic_gain_inverse_prediction(
                    fit, y0, [[1e-4, 0.0], [0.0, 4e-4]]
                )
                self.assertTrue(inv.converged, inv.reason)
                self.assertAlmostEqual(inv.x[0] / scale, reference, delta=1e-13)

    def test_variance_scales_with_the_square_of_the_unit(self) -> None:
        """``u(x) / a`` for the reading 5 is the value found at ``a = 1``."""
        unit = quadratic_gain_inverse_prediction(self._fit(1.0), [5.0], [[1e-4]])
        reference = math.sqrt(unit.covariance[0][0])
        # d t / d y = 1 / (2 + t) at the root t = -2 + sqrt(12).
        self.assertAlmostEqual(reference, 1e-2 / math.sqrt(12.0), delta=1e-6)
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                inv = quadratic_gain_inverse_prediction(
                    self._fit(scale), [5.0], [[1e-4]]
                )
                spread = math.sqrt(inv.covariance[0][0]) / scale
                self.assertAlmostEqual(spread, reference, delta=1e-6 * reference)

    def test_reading_without_a_root_is_refused_at_every_scale(self) -> None:
        """Below the minimum ``-1`` no reference gives the reading."""
        for scale in self.SCALES:
            fit = self._fit(scale)
            for y in (-1.5, -50.0):
                with self.subTest(scale=scale, y=y):
                    inv = quadratic_gain_inverse_prediction(fit, [y], [[1e-4]])
                    self.assertFalse(inv.converged)
                    self.assertIn("not reproduced", inv.reason)

    def test_two_indications_of_one_quantity(self) -> None:
        """Weighted least squares over two channels, against bisection.

        ``y_1 = 1 + 2 t + t^2 / 2`` and ``y_2 = 3 - t + t^2 / 4`` are read as
        ``(4.50, 2.10)`` with variances ``1e-4`` and ``4e-4``. The reference
        is the zero of the derivative of the weighted sum of squares, found
        here by bisection on ``[1, 2]``.
        """
        y0 = (4.50, 2.10)
        weight = (1.0 / 1e-4, 1.0 / 4e-4)

        def slope(t: float) -> float:
            f = (1.0 + 2.0 * t + 0.5 * t * t, 3.0 - t + 0.25 * t * t)
            d = (2.0 + t, -1.0 + 0.5 * t)
            return math.fsum(
                w * (y - v) * g for w, y, v, g in zip(weight, y0, f, d, strict=False)
            )

        low, high = 1.0, 2.0
        self.assertGreater(slope(low), 0.0)
        self.assertLess(slope(high), 0.0)
        for _ in range(200):
            mid = 0.5 * (low + high)
            if slope(mid) > 0.0:
                low = mid
            else:
                high = mid
        reference = 0.5 * (low + high)
        ts = [-4.0 + 0.5 * k for k in range(17)]
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                fit = quadratic_gain_fit(
                    [scale * t for t in ts],
                    [[1.0 + 2.0 * t + 0.5 * t * t, 3.0 - t + 0.25 * t * t] for t in ts],
                    [(0, 0)],
                    error_covariance=[[1e-4, 0.0], [0.0, 4e-4]],
                )
                inv = quadratic_gain_inverse_prediction(
                    fit, y0, [[1e-4, 0.0], [0.0, 4e-4]]
                )
                self.assertTrue(inv.converged, inv.reason)
                self.assertAlmostEqual(inv.x[0] / scale, reference, delta=1e-8)


class JointEivUnitTests(unittest.TestCase):
    """The errors-in-variables fit follows the units of ``y`` and of ``x``.

    Twelve standards on ``0, 0.5, ..., 5.5`` are read through
    ``y = 1 + 2 x`` with fixed deviations of standard deviation 0.4 in ``x``
    and 0.3 in ``y``. With equal independent variances the estimate is
    Deming's closed form with ``delta = 0.09 / 0.16``:
    ``G = (s_yy - delta s_xx + sqrt((s_yy - delta s_xx)^2 + 4 delta s_xy^2))
    / (2 s_xy)`` and ``b = mean(y) - G mean(x)``.
    """

    X_DEVIATION = (
        0.31,
        -1.12,
        0.74,
        0.05,
        -0.58,
        1.33,
        -0.21,
        0.92,
        -1.41,
        0.47,
        -0.09,
        0.66,
    )
    Y_DEVIATION = (
        -0.72,
        0.18,
        1.05,
        -0.33,
        0.61,
        -1.27,
        0.84,
        -0.15,
        0.39,
        -0.96,
        1.21,
        0.02,
    )
    SCALES = (1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e12)

    def setUp(self) -> None:
        """Build the data and the closed-form estimate."""
        truth = [0.5 * k for k in range(12)]
        self.xs = [t + 0.4 * w for t, w in zip(truth, self.X_DEVIATION, strict=False)]
        self.ys = [
            1.0 + 2.0 * t + 0.3 * v
            for t, v in zip(truth, self.Y_DEVIATION, strict=False)
        ]
        n = len(truth)
        mx = math.fsum(self.xs) / n
        my = math.fsum(self.ys) / n
        sxx = math.fsum((x - mx) ** 2 for x in self.xs)
        syy = math.fsum((y - my) ** 2 for y in self.ys)
        sxy = math.fsum(
            (x - mx) * (y - my) for x, y in zip(self.xs, self.ys, strict=False)
        )
        delta = 0.09 / 0.16
        d = syy - delta * sxx
        self.gain = (d + math.sqrt(d * d + 4.0 * delta * sxy * sxy)) / (2.0 * sxy)
        self.offset = my - self.gain * mx

    def test_unit_of_the_readings(self) -> None:
        """``G / b`` and ``offset / b`` for readings ``b y`` are Deming's values."""
        spreads = []
        for b in self.SCALES:
            with self.subTest(b=b):
                fit = joint_eiv_gain_fit(
                    self.xs, [b * y for y in self.ys], [[0.16]], [[0.09 * b * b]]
                )
                self.assertTrue(fit.converged)
                self.assertAlmostEqual(
                    fit.gain[0][0] / b, self.gain, delta=1e-9 * self.gain
                )
                self.assertAlmostEqual(
                    fit.offset[0] / b, self.offset, delta=1e-9 * abs(self.gain)
                )
                spreads.append(math.sqrt(fit.covariance[0][0]) / b)
        for spread in spreads:
            self.assertAlmostEqual(spread, spreads[0], delta=1e-8 * spreads[0])

    def test_unit_of_the_references(self) -> None:
        """``a G`` and the offset for references ``a x`` are Deming's values."""
        for a in self.SCALES:
            with self.subTest(a=a):
                fit = joint_eiv_gain_fit(
                    [a * x for x in self.xs], self.ys, [[0.16 * a * a]], [[0.09]]
                )
                self.assertTrue(fit.converged)
                self.assertAlmostEqual(
                    fit.gain[0][0] * a, self.gain, delta=1e-9 * self.gain
                )
                self.assertAlmostEqual(
                    fit.offset[0], self.offset, delta=1e-9 * abs(self.gain)
                )

    def test_offset_far_below_its_standard_error(self) -> None:
        """Data antisymmetric about the origin, raised by ``1e-13``.

        The offset is ``1e-13`` and the gain is Deming's. The magnitude of
        such a coefficient is no length to measure a step in; its standard
        error is.
        """
        half = [0.5 + k for k in range(6)]
        dx = (0.31, -1.12, 0.74, 0.05, -0.58, 1.33)
        dy = (-0.72, 0.18, 1.05, -0.33, 0.61, -1.27)
        xs = [t + 0.4 * w for t, w in zip(half, dx, strict=True)]
        ys = [2.0 * t + 0.3 * v for t, v in zip(half, dy, strict=True)]
        xs = [-x for x in reversed(xs)] + xs
        ys = [-y for y in reversed(ys)] + ys
        self.assertEqual(math.fsum(xs), 0.0)
        self.assertEqual(math.fsum(ys), 0.0)
        raised = [y + 1e-13 for y in ys]
        sxx = math.fsum(x * x for x in xs)
        syy = math.fsum(y * y for y in ys)
        sxy = math.fsum(x * y for x, y in zip(xs, ys, strict=True))
        delta = 0.09 / 0.16
        d = syy - delta * sxx
        gain = (d + math.sqrt(d * d + 4.0 * delta * sxy * sxy)) / (2.0 * sxy)
        for b in self.SCALES:
            with self.subTest(b=b):
                fit = joint_eiv_gain_fit(
                    xs, [b * y for y in raised], [[0.16]], [[0.09 * b * b]]
                )
                self.assertTrue(fit.converged)
                self.assertAlmostEqual(fit.gain[0][0] / b, gain, delta=1e-9 * gain)
                self.assertAlmostEqual(fit.offset[0] / b, 1e-13, delta=2e-14)

    def test_reported_step_is_in_units_of_the_estimate(self) -> None:
        """The reported step does not depend on the unit of the readings."""
        for b in self.SCALES:
            with self.subTest(b=b):
                fit = joint_eiv_gain_fit(
                    self.xs, [b * y for y in self.ys], [[0.16]], [[0.09 * b * b]]
                )
                self.assertLess(fit.step_size, 1e-12)
                self.assertGreaterEqual(fit.newton_iterations, 2)


class QuadraticTermIndexTests(unittest.TestCase):
    """Term indices must be integers; they are not truncated."""

    XS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    YS = (0.0, 1.0, 4.0, 9.0, 16.0, 25.0)

    def test_non_integer_indices_are_refused(self) -> None:
        """``0.5``, ``0.9``, ``1.0`` and a string are refused as indices."""
        for terms in (
            [(0.5, 0.5)],
            [(0.9, 0.9)],
            [(0.0, 0.0)],
            [(0, 0.5)],
            [("a", "b")],
        ):
            with self.subTest(terms=terms):
                with self.assertRaisesRegex(ValueError, "integers"):
                    quadratic_gain_fit(self.XS, self.YS, terms)

    def test_integer_indices_are_accepted(self) -> None:
        """Integer pairs in a list or a tuple give the same terms."""
        for terms in ([(0, 0)], [[0, 0]], ((0, 0),)):
            with self.subTest(terms=terms):
                self.assertEqual(
                    quadratic_gain_fit(self.XS, self.YS, terms).terms, ((0, 0),)
                )


if __name__ == "__main__":
    unittest.main()
