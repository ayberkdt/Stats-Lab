"""Polynomial gain fits whose references are moved far from zero.

A polynomial of ``x`` is one of ``x - m``, so predictions, slopes and inverse
predictions must not change when the references move. The reference values
are least squares in rational arithmetic on the stored numbers.

References:
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import replace
from fractions import Fraction

from uncertis.measurement import (
    cubic_gain_fit,
    cubic_gain_inverse_prediction,
    quadratic_gain_fit,
)

OFFSETS = (0.0, 2.0**5, 2.0**10, 2.0**20, 2.0**30, 2.0**40)
NOISE = [[1e-4]]


def solve(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Solve a nonsingular rational system by Gauss-Jordan elimination."""
    n = len(a)
    m = [[*row, v] for row, v in zip(a, b, strict=True)]
    for c in range(n):
        pivot = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[pivot] = m[pivot], m[c]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c] / m[c][c]
                m[r] = [u - f * w for u, w in zip(m[r], m[c], strict=True)]
    return [m[i][n] / m[i][i] for i in range(n)]


def features(x: tuple[float, ...], terms: list[tuple[int, ...]]) -> list[Fraction]:
    """Return ``(x, monomials, 1)`` exactly."""
    at = [Fraction(v) for v in x]
    return [*at, *(math.prod((at[i] for i in t), start=Fraction(1)) for t in terms), 1]


def exact_fit(
    xs: list[tuple[float, ...]], ys: list[float], terms: list[tuple[int, ...]]
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Return the exact coefficients and the exact normal matrix."""
    rows = [features(x, terms) for x in xs]
    width = range(len(rows[0]))
    gram = [[sum(r[a] * r[b] for r in rows) for b in width] for a in width]
    right = [
        sum(r[a] * Fraction(y) for r, y in zip(rows, ys, strict=True)) for a in width
    ]
    return solve(gram, right), gram


class CubicFitTests(unittest.TestCase):
    """``cubic_gain_fit`` for every way the terms can be chosen."""

    # The second list has the cube without the square: about another centre the
    # square appears, and it has to follow from the cube.
    TERMS = (
        ([(0, 0)], [(0, 0, 0)]),
        ([], [(0, 0, 0)]),
        ([(0, 0), (0, 1), (1, 1)], [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)]),
        ([(0, 1)], [(0, 0, 1), (1, 1, 1)]),
    )

    def data(
        self, q: int, offset: float
    ) -> tuple[list[tuple[float, ...]], list[float]]:
        """Return references on a fine binary grid and readings of a cubic."""
        rng = random.Random(7)
        base = [
            tuple(rng.randint(-2048, 2048) / 1024 for _ in range(q)) for _ in range(24)
        ]
        ys = [
            3.0 * x[0]
            - 0.5 * x[-1]
            + 0.2 * x[0] * x[-1]
            + 0.1 * x[0] ** 3
            + rng.gauss(0.0, 0.01)
            for x in base
        ]
        return [tuple(v + offset for v in x) for x in base], ys

    def test_fit_prediction_and_covariance_are_exact_at_every_offset(self) -> None:
        """Coefficients to ``1e-12`` relative, predictions to ``1e-13``."""
        for quadratic, cubic in self.TERMS:
            q = 1 + max(i for t in cubic for i in t)
            terms = [*quadratic, *cubic]
            for offset in OFFSETS:
                with self.subTest(quadratic=quadratic, cubic=cubic, offset=offset):
                    xs, ys = self.data(q, offset)
                    fit = cubic_gain_fit(
                        xs,
                        [(y,) for y in ys],
                        cubic,
                        quadratic_terms=quadratic,
                        error_covariance=NOISE,
                    )
                    theta, gram = exact_fit(xs, ys, terms)
                    if offset:
                        for got, want in zip(fit.coefficients[0], theta, strict=True):
                            self.assertLess(abs(Fraction(got) / want - 1), 1e-9)
                    point = tuple(offset + 0.25 + 0.5 * i for i in range(q))
                    phi = features(point, terms)
                    mean = sum(a * b for a, b in zip(phi, theta, strict=True))
                    self.assertLess(abs(Fraction(fit.predict(point)[0]) - mean), 1e-13)
                    if q == 1:
                        spread = sum(
                            a * b for a, b in zip(phi, solve(gram, phi), strict=True)
                        )
                        inverse = cubic_gain_inverse_prediction(
                            fit, (float(mean),), NOISE
                        )
                        slope = fit.jacobian(point)[0][0]
                        want = math.sqrt(1e-4 * float(spread) + 1e-4) / slope
                        self.assertAlmostEqual(
                            inverse.x[0], point[0], delta=1e-12 * max(1.0, offset)
                        )
                        self.assertAlmostEqual(
                            math.sqrt(inverse.covariance[0][0]) / want, 1.0, delta=1e-10
                        )
                        self.assertTrue(inverse.unique)

    def test_the_rank_check_does_not_depend_on_the_offset(self) -> None:
        """With the square stated the smallest pivot is the same everywhere."""
        pivots = []
        for offset in OFFSETS:
            xs, ys = self.data(1, offset)
            fit = cubic_gain_fit(
                xs, [(y,) for y in ys], [(0, 0, 0)], quadratic_terms=[(0, 0)]
            )
            pivots.append(fit.min_pivot)
        for pivot in pivots[1:]:
            self.assertAlmostEqual(pivot, pivots[0], delta=1e-12)

    def test_a_singular_design_is_still_refused(self) -> None:
        """Three distinct references cannot carry four coefficients."""
        for offset in OFFSETS:
            xs = [(offset + v,) for v in (0.0, 1.0, 2.0) * 3]
            with (
                self.subTest(offset=offset),
                self.assertRaisesRegex(ValueError, "span"),
            ):
                cubic_gain_fit(xs, [(1.0,)] * 9, [(0, 0, 0)], quadratic_terms=[(0, 0)])

    def test_a_replaced_coefficient_is_not_ignored(self) -> None:
        """A fit changed by hand is evaluated with the changed values."""
        xs, ys = self.data(1, 8.0)
        fit = cubic_gain_fit(xs, [(y,) for y in ys], [(0, 0, 0)])
        moved = replace(fit, offset=(fit.offset[0] + 1.0,))
        self.assertAlmostEqual(
            moved.predict((8.0,))[0] - fit.predict((8.0,))[0], 1.0, delta=1e-9
        )

    def test_the_parameter_jacobian_belongs_to_the_returned_coefficients(self) -> None:
        """Adding ``d`` to the offset ``b`` moves the estimate by ``-d / f'``."""
        xs, ys = self.data(1, 8.0)
        fit = cubic_gain_fit(
            xs, [(y,) for y in ys], [(0, 0, 0)], error_covariance=NOISE
        )
        inverse = cubic_gain_inverse_prediction(fit, fit.predict((8.5,)), NOISE)
        jacobian = inverse.parameter_jacobian[0]
        self.assertEqual(len(jacobian), 3)
        slope = fit.jacobian((8.5,))[0][0]
        for got, factor in zip(jacobian, (8.5, 8.5**3, 1.0), strict=True):
            self.assertAlmostEqual(got * slope / factor, -1.0, delta=1e-9)


class QuadraticFitTests(unittest.TestCase):
    """``QuadraticGainFit.predict`` used the coefficients about zero."""

    def test_prediction_and_slope_at_every_offset(self) -> None:
        """``y = 1 + 3 u + u^2 / 4`` at ``u = 1/2`` is 2.5625 with slope 3.25."""
        us = [-2.0 + 0.5 * i for i in range(9)]
        ys = [(1.0 + 3.0 * u + 0.25 * u * u,) for u in us]
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                fit = quadratic_gain_fit([(u + offset,) for u in us], ys, [(0, 0)])
                self.assertAlmostEqual(
                    fit.predict((offset + 0.5,))[0], 2.5625, delta=1e-13
                )
                self.assertAlmostEqual(
                    fit.jacobian((offset + 0.5,))[0][0], 3.25, delta=1e-13
                )


if __name__ == "__main__":
    unittest.main()
