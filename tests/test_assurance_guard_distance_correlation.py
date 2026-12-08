"""The distance correlation must not depend on the unit of the data.

The distance covariance of two scalar samples is
``dCov^2 = (1/n^2) sum_kl A_kl B_kl`` with ``A`` and ``B`` the double-centred
matrices of absolute differences. The expected values below are written out
from that definition with ``fractions.Fraction`` distances, so they involve no
rounding and no code of the library. Multiplying a sample by ``s`` multiplies
its distances, ``A`` and ``dVar`` by ``s``, and ``dCov`` by ``sqrt(s_x s_y)``;
``dCor`` does not change. Powers of two are used for ``s`` so that the scaled
data are exactly ``s`` times the unit-scale data.

References:
    [REF-SZEKELY-RIZZO-BAKIROV-2007], Definitions 1 to 4 and Theorem 3 (the
    scale invariance of the correlation).

"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.dependence import distance_correlation

X = [1.5, -0.25, 3.0, 2.25, -1.75, 0.5, 2.0, 3.5, -0.75, 1.0]
Y = [2.0, 0.5, 2.5, 3.75, -1.0, 1.25, 0.75, 4.0, 0.25, 1.5]
SCALES = (0, 66, -66, 200, -200, 332, -332, 500, -500, 531, -531, 664, -664, 997, -997)


def _centred(values: list[float]) -> list[list[Fraction]]:
    """Return the double-centred matrix of absolute differences, exactly.

    Args:
        values: Scalar observations.

    Returns:
        ``A_kl = a_kl - abar_k - abar_l + abar`` as ``Fraction`` entries.

    """
    n = len(values)
    exact = [Fraction(v) for v in values]
    a = [[abs(p - q) for q in exact] for p in exact]
    rows = [sum(row) / n for row in a]
    grand = sum(rows) / n
    return [[a[k][i] - rows[k] - rows[i] + grand for i in range(n)] for k in range(n)]


def _exact_squares(
    x: list[float], y: list[float]
) -> tuple[Fraction, Fraction, Fraction]:
    """Return ``dCov^2``, ``dVar^2(X)`` and ``dVar^2(Y)`` as exact fractions.

    Args:
        x: First scalar sample.
        y: Second scalar sample.

    Returns:
        The three squared quantities of the definition.

    """
    n = len(x)
    a = _centred(x)
    b = _centred(y)

    def mean_product(p: list[list[Fraction]], q: list[list[Fraction]]) -> Fraction:
        """Return ``(1/n^2) sum_kl p_kl q_kl``."""
        return sum(p[k][i] * q[k][i] for k in range(n) for i in range(n)) / (n * n)

    return mean_product(a, b), mean_product(a, a), mean_product(b, b)


def _relative(got: float, want: float) -> float:
    """Return ``|got - want| / |want|``, or ``|got|`` when ``want`` is zero."""
    return abs(got - want) / abs(want) if want else abs(got)


class DistanceCorrelationScaleTests(unittest.TestCase):
    """The correlation is the same number at every scale of either sample."""

    def test_unit_scale_matches_the_exact_definition(self) -> None:
        """At unit scale every field matches the Fraction computation."""
        dcov2, dvx2, dvy2 = _exact_squares(X, Y)
        result = distance_correlation(X, Y)
        self.assertLess(_relative(result.distance_covariance**2, float(dcov2)), 1e-13)
        self.assertLess(_relative(result.distance_variance_x**2, float(dvx2)), 1e-13)
        self.assertLess(_relative(result.distance_variance_y**2, float(dvy2)), 1e-13)
        want_fourth = float(dcov2 * dcov2 / (dvx2 * dvy2))
        self.assertLess(_relative(result.distance_correlation**4, want_fourth), 1e-12)

    def test_correlation_is_scale_free_for_both_samples(self) -> None:
        """Scaling x and y together by 2^k leaves the correlation unchanged."""
        dcov2, dvx2, dvy2 = _exact_squares(X, Y)
        want = math.sqrt(math.sqrt(float(dcov2 * dcov2 / (dvx2 * dvy2))))
        for k in SCALES:
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                result = distance_correlation([s * v for v in X], [s * v for v in Y])
                self.assertLess(_relative(result.distance_correlation, want), 1e-12)

    def test_correlation_is_scale_free_for_each_sample_alone(self) -> None:
        """Scaling only x, or only y, leaves the correlation unchanged."""
        dcov2, dvx2, dvy2 = _exact_squares(X, Y)
        want = math.sqrt(math.sqrt(float(dcov2 * dcov2 / (dvx2 * dvy2))))
        for k in SCALES:
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                only_x = distance_correlation([s * v for v in X], Y)
                only_y = distance_correlation(X, [s * v for v in Y])
                self.assertLess(_relative(only_x.distance_correlation, want), 1e-12)
                self.assertLess(_relative(only_y.distance_correlation, want), 1e-12)

    def test_covariance_and_variances_carry_their_scale(self) -> None:
        """The variances scale like s and the covariance like sqrt(s_x s_y)."""
        dcov2, dvx2, dvy2 = _exact_squares(X, Y)
        dcov, dvx, dvy = (
            math.sqrt(float(dcov2)),
            math.sqrt(float(dvx2)),
            math.sqrt(float(dvy2)),
        )
        for kx, ky in (
            (0, 0),
            (500, -500),
            (-531, 531),
            (-997, -997),
            (997, 997),
            (501, 0),
            (-300, 201),
            (-997, 996),
        ):
            with self.subTest(kx=kx, ky=ky):
                result = distance_correlation(
                    [math.ldexp(v, kx) for v in X], [math.ldexp(v, ky) for v in Y]
                )
                self.assertLess(
                    _relative(math.ldexp(result.distance_variance_x, -kx), dvx), 1e-12
                )
                self.assertLess(
                    _relative(math.ldexp(result.distance_variance_y, -ky), dvy), 1e-12
                )
                got = result.distance_covariance * 2.0 ** (-(kx + ky) / 2)
                self.assertLess(_relative(got, dcov), 1e-12)

    def test_permutation_test_is_unchanged_by_scale(self) -> None:
        """The permutation p-value is the same for data of any scale."""
        base = distance_correlation(X, Y, permutations=20, seed=3).p_value
        for k in (-700, 700):
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                scaled = distance_correlation(
                    [s * v for v in X], [s * v for v in Y], permutations=20, seed=3
                )
                self.assertEqual(scaled.p_value, base)

    def test_vector_observations_are_scaled_too(self) -> None:
        """Two-dimensional observations give the same correlation at any scale."""
        xv = [(v, 0.5 * v * v) for v in X]
        yv = [(w, -w) for w in Y]
        want = distance_correlation(xv, yv).distance_correlation
        for k in (-900, -400, 400, 900):
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                got = distance_correlation(
                    [(s * a, s * b) for a, b in xv], [(s * a, s * b) for a, b in yv]
                )
                self.assertLess(_relative(got.distance_correlation, want), 1e-12)

    def test_constant_sample_still_gives_zero(self) -> None:
        """A constant sample has no distance variance and correlation zero."""
        for k in (-900, 0, 900):
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                result = distance_correlation([s] * 5, [s * v for v in Y[:5]])
                self.assertEqual(result.distance_correlation, 0.0)
                self.assertEqual(result.distance_variance_x, 0.0)

    def test_result_beyond_the_largest_double_is_refused_by_name(self) -> None:
        """A distance variance above the largest double raises a named ValueError."""
        big = 0.95 * sys.float_info.max
        points = [(big, big), (-big, -big)]
        # dVar of two points is half their distance: sqrt(2) * big > max.
        with self.assertRaisesRegex(ValueError, "largest double"):
            distance_correlation(points, [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
