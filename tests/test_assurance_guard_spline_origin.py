"""Penalized and smoothing splines must not depend on the origin or unit of the data.

Both fits commute with a shift of ``y`` (the penalty annihilates constants and
the spline reproduces them) and with a shift of ``x`` (the basis moves with
the knots). For a fixed smoothing parameter the fit is a linear solve, so the
expected values here come from exact rational arithmetic
(:class:`fractions.Fraction`):

* P-spline: the Cox-de Boor recursion on the uniform knots, the second
  difference penalty ``D'D``, and ``beta = (B'B + lambda D'D)^-1 B'y``;
* smoothing spline: the matrices ``Q`` and ``R`` of Green and Silverman and
  ``g = (I + lambda Q R^-1 Q')^-1 y``.

The data are multiples of ``1/1024`` and every shift is a power of two, so the
shifted data are exact doubles and the exact answer is the same at every
offset. When ``lambda`` is selected by the criterion, the answer is compared
with the unshifted one: the search for ``log lambda`` stops at a bracket of
``1e-7``, so selected values are only reproducible to about ``1e-5`` however
the data are moved, which sets those tolerances.

References:
    [REF-EILERS-MARX-1996], [REF-GREEN-SILVERMAN-1994], [REF-DE-BOOR-1972].
    Each helper evaluates the closed form with rational numbers.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.smoothing.splines import (
    fit_pspline,
    fit_smoothing_spline,
)

SHIFTS = (
    (0.0, 0.0),
    (2.0**20, 0.0),
    (0.0, 2.0**20),
    (2.0**30, 2.0**30),
    (2.0**40, 2.0**40),
    (-(2.0**40), 2.0**40),
)


def sample(n: int, seed: int) -> tuple[list[float], list[float]]:
    """Return ``n`` increasing multiples of ``1/1024`` and noisy responses.

    References:
        [REF-EILERS-MARX-1996]. Test data only.

    """
    rng = random.Random(seed)
    x = [(40 * i + rng.randrange(0, 30)) / 1024.0 for i in range(n)]
    y = [math.sin(3.0 * v) + rng.randrange(-300, 301) / 1024.0 for v in x]
    return x, [round(v * 1024.0) / 1024.0 for v in y]


def solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a square system exactly by Gauss-Jordan elimination.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.2]. Exact arithmetic.

    """
    size = len(matrix)
    work = [row[:] + [value] for row, value in zip(matrix, rhs, strict=True)]
    for col in range(size):
        pivot = next(r for r in range(col, size) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        for r in range(size):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    a - factor * b for a, b in zip(work[r], work[col], strict=True)
                ]
    return [row[size] for row in work]


def inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse of a square rational matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.2]. Exact arithmetic.

    """
    size = len(matrix)
    columns = [
        solve(matrix, [Fraction(int(i == j)) for i in range(size)]) for j in range(size)
    ]
    return [[columns[j][i] for j in range(size)] for i in range(size)]


def exact_pspline(
    x: list[float], y: list[float], lam: Fraction, segments: int
) -> tuple[list[Fraction], list[Fraction], Fraction]:
    """Return coefficients, fitted values and edf of the cubic P-spline of order 2.

    Knots are ``a + k (b - a)/segments`` for ``k = -3 .. segments + 3`` with
    ``a = min x`` and ``b = max x``; the basis comes from the Cox-de Boor
    recursion with the right end of the domain closed.

    References:
        [REF-EILERS-MARX-1996], [REF-DE-BOOR-1972]. Closed forms.

    """
    degree = 3
    a, b = Fraction(min(x)), Fraction(max(x))
    width = (b - a) / segments
    knots = [a + width * k for k in range(-degree, segments + degree + 1)]
    count = segments + degree

    def basis(i: int, p: int, point: Fraction) -> Fraction:
        """Return ``B_{i,p}(point)`` by the Cox-de Boor recursion."""
        if p == 0:
            if point == b:
                return Fraction(int(knots[i] < knots[i + 1] == b))
            return Fraction(int(knots[i] <= point < knots[i + 1]))
        left = (point - knots[i]) / (knots[i + p] - knots[i]) * basis(i, p - 1, point)
        right = (
            (knots[i + p + 1] - point)
            / (knots[i + p + 1] - knots[i + 1])
            * basis(i + 1, p - 1, point)
        )
        return left + right

    design = [[basis(j, degree, Fraction(v)) for j in range(count)] for v in x]
    target = [Fraction(v) for v in y]
    gram = [
        [sum(row[i] * row[j] for row in design) for j in range(count)]
        for i in range(count)
    ]
    penalty = [[Fraction(0)] * count for _ in range(count)]
    for r in range(count - 2):
        pattern = {r: 1, r + 1: -2, r + 2: 1}
        for i, vi in pattern.items():
            for j, vj in pattern.items():
                penalty[i][j] += vi * vj
    system = [
        [gram[i][j] + lam * penalty[i][j] for j in range(count)] for i in range(count)
    ]
    moment = [
        sum(row[i] * t for row, t in zip(design, target, strict=True))
        for i in range(count)
    ]
    beta = solve(system, moment)
    fitted = [sum(c * v for c, v in zip(beta, row, strict=True)) for row in design]
    inv = inverse(system)
    edf = sum(inv[i][k] * gram[k][i] for i in range(count) for k in range(count))
    return beta, fitted, edf


def exact_smoothing_spline(
    x: list[float], y: list[float], lam: Fraction
) -> tuple[list[Fraction], Fraction]:
    """Return the fitted values and edf of the cubic smoothing spline at ``lam``.

    ``g = (I + lam Q R^-1 Q')^-1 y`` with the matrices of Green and Silverman.

    References:
        [REF-GREEN-SILVERMAN-1994, Chapter 2]. Closed form.

    """
    n = len(x)
    t = [Fraction(v) for v in x]
    h = [t[i + 1] - t[i] for i in range(n - 1)]
    m = n - 2
    q = [[Fraction(0)] * m for _ in range(n)]
    r = [[Fraction(0)] * m for _ in range(m)]
    for j in range(m):
        q[j][j] = 1 / h[j]
        q[j + 1][j] = -1 / h[j] - 1 / h[j + 1]
        q[j + 2][j] = 1 / h[j + 1]
        r[j][j] = (h[j] + h[j + 1]) / 3
        if j + 1 < m:
            r[j][j + 1] = r[j + 1][j] = h[j + 1] / 6
    r_inv = inverse(r)
    k = [
        [
            sum(q[i][a] * r_inv[a][b] * q[j][b] for a in range(m) for b in range(m))
            for j in range(n)
        ]
        for i in range(n)
    ]
    system = [
        [Fraction(int(i == j)) + lam * k[i][j] for j in range(n)] for i in range(n)
    ]
    values = solve(system, [Fraction(v) for v in y])
    inv = inverse(system)
    return values, sum(inv[i][i] for i in range(n))


class PenalizedSplineOriginTests(unittest.TestCase):
    """The P-spline follows the exact fit at every offset of ``x`` and ``y``."""

    def setUp(self) -> None:
        """Create 24 points, five knot segments, and the exact reference fit."""
        self.x, self.y = sample(24, 81)
        self.lam = Fraction(7, 4)
        self.segments = 5
        self.beta, self.fitted, self.edf = exact_pspline(
            self.x, self.y, self.lam, self.segments
        )

    def test_fixed_smoothing_matches_the_exact_fit(self) -> None:
        """Coefficients, fitted values and edf at ``lambda = 7/4``.

        A fitted value at offset ``s`` is a double of the size of ``s``, so it
        gets two units in the last place plus ``1e-11`` for the part that does
        not grow with the offset (the fit is a well-conditioned solve once
        centred). The edf is a trace of rational entries, ``1e-9`` relative.
        """
        for sx, sy in SHIFTS:
            with self.subTest(x_shift=sx, y_shift=sy):
                fit = fit_pspline(
                    [v + sx for v in self.x],
                    [v + sy for v in self.y],
                    segments=self.segments,
                    smoothing=float(self.lam),
                )
                for got, want in zip(fit.fitted, self.fitted, strict=True):
                    allowed = 2.0 * math.ulp(got) + 1e-11
                    self.assertLessEqual(abs(got - (float(want) + sy)), allowed)
                for got, want in zip(fit.coefficients, self.beta, strict=True):
                    allowed = 2.0 * math.ulp(got) + 1e-11
                    self.assertLessEqual(abs(got - (float(want) + sy)), allowed)
                self.assertAlmostEqual(fit.edf / float(self.edf), 1.0, delta=1e-9)
                for i, got in enumerate(fit.residuals):
                    want = float(Fraction(self.y[i]) - self.fitted[i])
                    self.assertLessEqual(abs(got - want), 1e-11, msg=f"residual {i}")

    def test_selected_smoothing_does_not_depend_on_the_offset(self) -> None:
        """``lambda``, edf and fitted values selected by REML and GCV.

        Compared with the unshifted selection to ``1e-5`` relative for
        ``lambda`` and edf, and ``1e-6`` (of the spread of the response) for
        the fitted values: the search for ``log lambda`` stops at a bracket of
        ``1e-7``, which is the reproducibility of the selected values.
        """
        spread = max(self.y) - min(self.y)
        for method in ("reml", "gcv"):
            base = fit_pspline(self.x, self.y, segments=self.segments, method=method)
            for sx, sy in SHIFTS[1:]:
                with self.subTest(method=method, x_shift=sx, y_shift=sy):
                    fit = fit_pspline(
                        [v + sx for v in self.x],
                        [v + sy for v in self.y],
                        segments=self.segments,
                        method=method,
                    )
                    self.assertAlmostEqual(
                        fit.smoothing / base.smoothing, 1.0, delta=1e-5
                    )
                    self.assertAlmostEqual(fit.edf / base.edf, 1.0, delta=1e-5)
                    for got, want in zip(fit.fitted, base.fitted, strict=True):
                        allowed = 1e-6 * spread + 2.0 * math.ulp(got)
                        self.assertLessEqual(abs(got - sy - want), allowed)

    def test_criterion_and_scale_do_not_depend_on_the_offset(self) -> None:
        """The criterion value and the residual variance are offset free."""
        base = fit_pspline(self.x, self.y, segments=self.segments)
        for sx, sy in SHIFTS[1:]:
            with self.subTest(x_shift=sx, y_shift=sy):
                fit = fit_pspline(
                    [v + sx for v in self.x],
                    [v + sy for v in self.y],
                    segments=self.segments,
                )
                self.assertAlmostEqual(fit.criterion, base.criterion, delta=1e-5)
                self.assertAlmostEqual(fit.scale / base.scale, 1.0, delta=1e-4)

    def test_points_outside_the_domain_are_still_reported(self) -> None:
        """A point beyond ``upper`` far from zero is refused with its own value.

        The message must carry the coordinate of the data, not a centred one.
        """
        x = [v + 2.0**30 for v in self.x]
        upper = x[-1] - 0.25
        bad = next(v for v in x if v > upper)
        with self.assertRaises(ValueError) as caught:
            fit_pspline(x, self.y, segments=self.segments, upper=upper)
        self.assertIn("outside", str(caught.exception))
        self.assertIn(repr(bad), str(caught.exception))


class PenalizedSplineScaleTests(unittest.TestCase):
    """The unit of ``y`` (and of ``x``) does not change the fit."""

    def setUp(self) -> None:
        """Create the exact reference fit at a fixed ``lambda``."""
        self.x, self.y = sample(24, 82)
        self.lam = Fraction(3, 2)
        self.segments = 5
        self.beta, self.fitted, self.edf = exact_pspline(
            self.x, self.y, self.lam, self.segments
        )

    def test_scales_inside_the_float_range(self) -> None:
        """``x`` and ``y`` times ``2^e`` give the exact fit times ``2^e``.

        ``lambda`` is unit free (the penalty and the residual are both in
        the unit of ``y`` squared), so it is not scaled. Relative ``1e-9`` of
        the peak fitted value.
        """
        peak = max(abs(float(v)) for v in self.fitted)
        for exponent in (-400, -200, 200, 400):
            with self.subTest(exponent=exponent):
                fit = fit_pspline(
                    [math.ldexp(v, exponent) for v in self.x],
                    [math.ldexp(v, exponent) for v in self.y],
                    segments=self.segments,
                    smoothing=float(self.lam),
                )
                self.assertAlmostEqual(fit.edf / float(self.edf), 1.0, delta=1e-9)
                for got, want in zip(fit.fitted, self.fitted, strict=True):
                    self.assertAlmostEqual(
                        (got - math.ldexp(float(want), exponent))
                        / math.ldexp(peak, exponent),
                        0.0,
                        delta=1e-9,
                    )

    def test_selected_smoothing_is_unit_free(self) -> None:
        """The selected ``lambda`` at ``y`` times ``2^-531`` equals the base one."""
        base = fit_pspline(self.x, self.y, segments=self.segments)
        for exponent in (-531, -400):
            with self.subTest(exponent=exponent):
                fit = fit_pspline(
                    self.x,
                    [math.ldexp(v, exponent) for v in self.y],
                    segments=self.segments,
                )
                self.assertAlmostEqual(fit.smoothing / base.smoothing, 1.0, delta=1e-5)
                self.assertAlmostEqual(fit.edf / base.edf, 1.0, delta=1e-5)

    def test_reml_criterion_shifts_by_the_log_unit(self) -> None:
        """The REML value at ``y`` times ``2^e`` is the base plus ``(n - 2) e ln 2``.

        The criterion contains ``((n - 2)/2) log(2 pi phi)`` with ``phi`` in
        the unit of ``y`` squared, so scaling ``y`` by ``2^e`` adds
        ``(n - 2) e ln 2`` (closed form); ``lambda`` is unit free. Absolute
        ``1e-4``, the reproducibility of the selected minimum.
        """
        base = fit_pspline(self.x, self.y, segments=self.segments)
        n = len(self.y)
        for exponent in (-400, 200):
            with self.subTest(exponent=exponent):
                fit = fit_pspline(
                    self.x,
                    [math.ldexp(v, exponent) for v in self.y],
                    segments=self.segments,
                )
                want = base.criterion + (n - 2) * exponent * math.log(2.0)
                self.assertAlmostEqual(fit.criterion, want, delta=1e-4)

    def test_unrepresentable_variance_is_refused_with_a_reason(self) -> None:
        """``y`` times ``2^531``: the residual variance has no double; refused."""
        with self.assertRaisesRegex(ValueError, "representable"):
            fit_pspline(
                self.x,
                [math.ldexp(v, 531) for v in self.y],
                segments=self.segments,
            )


class SmoothingSplineOriginTests(unittest.TestCase):
    """The smoothing spline follows the exact fit at every offset of ``y``."""

    def setUp(self) -> None:
        """Create 14 points and the exact fit at ``lambda = 1/8``."""
        self.x, self.y = sample(14, 83)
        self.lam = Fraction(1, 8)
        self.values, self.edf = exact_smoothing_spline(self.x, self.y, self.lam)

    def test_fixed_smoothing_matches_the_exact_fit(self) -> None:
        """Fitted values and edf at ``lambda = 1/8``, offsets up to ``2^40``.

        Two units in the last place of the fitted value plus ``1e-11`` (the
        centred solve is well conditioned); edf to ``1e-9`` relative.
        """
        for sx, sy in SHIFTS:
            with self.subTest(x_shift=sx, y_shift=sy):
                fit = fit_smoothing_spline(
                    [v + sx for v in self.x],
                    [v + sy for v in self.y],
                    smoothing=float(self.lam),
                )
                for got, want in zip(fit.values, self.values, strict=True):
                    allowed = 2.0 * math.ulp(got) + 1e-11
                    self.assertLessEqual(abs(got - (float(want) + sy)), allowed)
                self.assertAlmostEqual(fit.edf / float(self.edf), 1.0, delta=1e-9)

    def test_selected_smoothing_does_not_depend_on_the_offset(self) -> None:
        """``lambda``, edf and fitted values selected by REML and GCV.

        Same tolerances as for the P-spline: the search for ``log lambda``
        stops at a bracket of ``1e-7``.
        """
        spread = max(self.y) - min(self.y)
        for method in ("reml", "gcv"):
            base = fit_smoothing_spline(self.x, self.y, method=method)
            for sx, sy in SHIFTS[1:]:
                with self.subTest(method=method, x_shift=sx, y_shift=sy):
                    fit = fit_smoothing_spline(
                        [v + sx for v in self.x],
                        [v + sy for v in self.y],
                        method=method,
                    )
                    self.assertAlmostEqual(
                        fit.smoothing / base.smoothing, 1.0, delta=1e-5
                    )
                    self.assertAlmostEqual(fit.edf / base.edf, 1.0, delta=1e-5)
                    for got, want in zip(fit.values, base.values, strict=True):
                        allowed = 1e-6 * spread + 2.0 * math.ulp(got)
                        self.assertLessEqual(abs(got - sy - want), allowed)

    def test_exactly_linear_data_far_from_zero_still_give_the_line(self) -> None:
        """Neighbour: data on a line far from zero keep the straight-line fit."""
        x = [float(i) for i in range(8)]
        y = [2.0**30 + 0.5 * v for v in x]
        fit = fit_smoothing_spline(x, y)
        self.assertEqual(fit.smoothing, math.inf)
        self.assertEqual(fit.edf, 2.0)


if __name__ == "__main__":
    unittest.main()
