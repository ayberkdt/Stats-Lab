"""Agreement statistics must not depend on the origin or the unit of the readings.

Two methods read the same items. Moving both readings by one constant leaves
every difference unchanged, so the bias, the limits, the paired t statistic,
the trend slope and its error, the residual spread and Lin's concordance
coefficient must not change, and the trend intercept must move by ``-beta``
times the constant. Multiplying both readings by a power of two multiplies the
bias, the spread, the limits and the intercept by it and leaves the
dimensionless statistics alone.

The readings are multiples of 1/1024, so every shifted or scaled copy is an
exact double. The expected values are computed with ``fractions.Fraction``
from the definitions: the sums of centred products, the least-squares line
``d = alpha + beta (a + b) / 2``, and
``2 s_ab / (s_a^2 + s_b^2 + (mean_a - mean_b)^2)``. Only the square roots
(the spread, the residual spread, the standard error) are rounded.

References:
    [EQ-MEAS-AGR-001], [EQ-MEAS-AGR-002], [REF-BLAND-ALTMAN-1986],
    [REF-LIN-1989]. Exact rational evaluation of the definitions.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.comparison.agreement import (
    bland_altman,
    concordance_correlation,
)

UNITS_A = [1523, -2210, 3891, -402, 77, 2950, -3120, 1004, -1777, 3302, -655, 2418]
UNITS_B = [1388, -2105, 3601, -655, 210, 2766, -2891, 1213, -1602, 3012, -402, 2290]
SAMPLE_A = [v / 1024.0 for v in UNITS_A]
SAMPLE_B = [v / 1024.0 for v in UNITS_B]

TOLERANCE = 1e-13
"""Relative tolerance of a statistic against its exact value. The corrected
sums are accurate to a few units of 2**-53 of their own size; the residual sum
of squares of these data is half of the total, so the loss to cancellation
is a factor of about two and the square roots halve the relative error."""


def exact_statistics(first: list[float], second: list[float]) -> dict[str, Fraction]:
    """Return the exact agreement statistics of two paired samples.

    The values are ``Fraction`` objects (squares for the three spreads, whose
    square roots are irrational): ``mean``, ``sd2``, ``alpha``, ``beta``,
    ``res2`` (residual variance), ``se2`` (variance of the slope), ``mean_level``
    and ``ccc`` (Lin's coefficient).

    References:
        [EQ-MEAS-AGR-001], [EQ-MEAS-AGR-002].

    """
    n = len(first)
    xs = [Fraction(v) for v in first]
    ys = [Fraction(v) for v in second]
    d = [x - y for x, y in zip(xs, ys, strict=True)]
    u = [(x + y) / 2 for x, y in zip(xs, ys, strict=True)]
    md = sum(d) / n
    ma = sum(u) / n
    sdd = sum((v - md) ** 2 for v in d)
    saa = sum((v - ma) ** 2 for v in u)
    sad = sum((p - ma) * (q - md) for p, q in zip(u, d, strict=True))
    beta = sad / saa
    alpha = md - beta * ma
    rss = sum((q - alpha - beta * p) ** 2 for p, q in zip(u, d, strict=True))
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / n
    sxx = sum((x - mx) ** 2 for x in xs) / n
    syy = sum((y - my) ** 2 for y in ys) / n
    return {
        "mean": md,
        "sd2": sdd / (n - 1),
        "alpha": alpha,
        "beta": beta,
        "res2": rss / (n - 2),
        "se2": rss / (n - 2) / saa,
        "mean_level": ma,
        "ccc": 2 * sxy / (sxx + syy + (mx - my) ** 2),
    }


def shifted(sample: list[float], exponent: int, offset: float = 0.0) -> list[float]:
    """Return ``2**exponent * (offset + v)`` for each ``v``; exact here."""
    return [math.ldexp(offset + v, exponent) for v in sample]


class AgreementCase(unittest.TestCase):
    """Base class with the comparison helper."""

    def close(self, got: float, want: float, scale: float | None = None) -> None:
        """Assert ``got`` equals ``want`` to ``TOLERANCE`` times ``scale``."""
        size = abs(want) if scale is None else scale
        self.assertLessEqual(abs(got - want), TOLERANCE * size, (got, want))


class BlandAltmanOriginTests(AgreementCase):
    """``bland_altman`` under a common offset of both methods."""

    def check_offset(self, offset: float) -> None:
        """Compare against exact values of the offset readings themselves."""
        exact = exact_statistics(
            [offset + v for v in SAMPLE_A], [offset + v for v in SAMPLE_B]
        )
        base = exact_statistics(SAMPLE_A, SAMPLE_B)
        result = bland_altman(
            [offset + v for v in SAMPLE_A], [offset + v for v in SAMPLE_B]
        )
        sd = math.sqrt(float(exact["sd2"]))
        self.close(result.mean_difference, float(exact["mean"]))
        self.close(result.sd_difference, sd)
        self.close(result.trend_slope, float(exact["beta"]), abs(float(exact["beta"])))
        self.close(result.trend_residual_sd, math.sqrt(float(exact["res2"])))
        self.close(result.trend_slope_se, math.sqrt(float(exact["se2"])))
        self.assertEqual(float(exact["sd2"]), float(base["sd2"]))
        want_alpha = float(exact["alpha"])
        reach = abs(want_alpha) + abs(float(exact["beta"]) * float(exact["mean_level"]))
        self.close(result.trend_intercept, want_alpha, reach)

    def test_common_offset_of_either_sign(self) -> None:
        """Offsets of 2**20, 2**30 and +-2**40 leave the statistics invariant."""
        for shift in (0, 20, 30, 40):
            for sign in (1.0, -1.0):
                with self.subTest(shift=shift, sign=sign):
                    self.check_offset(sign * math.ldexp(1.0, shift))

    def test_offset_does_not_move_t_statistic_and_limits(self) -> None:
        """The paired t test, its p-value and the limits are origin free."""
        base = bland_altman(SAMPLE_A, SAMPLE_B)
        for offset in (2.0**20, 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                moved = bland_altman(
                    [offset + v for v in SAMPLE_A], [offset + v for v in SAMPLE_B]
                )
                self.close(moved.t_statistic, base.t_statistic)
                self.close(moved.p_value, base.p_value)
                self.close(moved.limits[0], base.limits[0], abs(base.limits[0]) + 1.0)
                self.close(moved.limits[1], base.limits[1], abs(base.limits[1]) + 1.0)
                self.close(
                    moved.bias_interval[0],
                    base.bias_interval[0],
                    abs(base.mean_difference) + 1.0,
                )

    def test_scale_of_the_unit(self) -> None:
        """Binary scales from 2**-1000 to 2**1000 give scaled and invariant values."""
        exact = exact_statistics(SAMPLE_A, SAMPLE_B)
        sd = math.sqrt(float(exact["sd2"]))
        res = math.sqrt(float(exact["res2"]))
        for exponent in (-1000, -531, -100, 100, 332, 1000):
            with self.subTest(exponent=exponent):
                result = bland_altman(
                    shifted(SAMPLE_A, exponent), shifted(SAMPLE_B, exponent)
                )
                self.close(
                    result.mean_difference, math.ldexp(float(exact["mean"]), exponent)
                )
                self.close(result.sd_difference, math.ldexp(sd, exponent))
                self.close(result.trend_residual_sd, math.ldexp(res, exponent))
                self.close(result.trend_slope, float(exact["beta"]))
                self.close(result.trend_slope_se, math.sqrt(float(exact["se2"])))
                self.close(
                    result.limits[1],
                    math.ldexp(float(exact["mean"]) + 1.96 * sd, exponent),
                    math.ldexp(abs(float(exact["mean"])) + 1.96 * sd, exponent),
                )
                self.close(
                    result.trend_intercept,
                    math.ldexp(float(exact["alpha"]), exponent),
                )

    def test_scale_does_not_move_dimensionless_statistics(self) -> None:
        """The t statistic and the p-value are the same at every scale."""
        base = bland_altman(SAMPLE_A, SAMPLE_B)
        for exponent in (-1000, -531, 500, 1000):
            with self.subTest(exponent=exponent):
                result = bland_altman(
                    shifted(SAMPLE_A, exponent), shifted(SAMPLE_B, exponent)
                )
                self.close(result.t_statistic, base.t_statistic)
                self.close(result.p_value, base.p_value)

    def test_conversion_slope_is_invariant(self) -> None:
        """The conversion slope does not depend on offset or unit."""
        base = bland_altman(SAMPLE_A, SAMPLE_B).conversion()
        moved = bland_altman(
            shifted(SAMPLE_A, -531, 2.0**40), shifted(SAMPLE_B, -531, 2.0**40)
        ).conversion()
        self.close(moved[1], base[1])
        self.close(moved[2], math.ldexp(base[2], -531))

    def test_constant_difference_at_a_large_offset(self) -> None:
        """A constant difference has zero spread and an exact zero trend."""
        offset = 2.0**40
        a = [offset + v + 0.5 for v in SAMPLE_A]
        b = [offset + v for v in SAMPLE_A]
        result = bland_altman(a, b)
        self.assertEqual(result.mean_difference, 0.5)
        self.assertEqual(result.sd_difference, 0.0)
        self.assertEqual(result.trend_slope, 0.0)
        self.assertEqual(result.trend_residual_sd, 0.0)
        self.assertEqual(result.t_statistic, math.inf)

    def test_overflowing_difference_is_refused_with_a_reason(self) -> None:
        """Readings of opposite sign near the largest float give a ``ValueError``."""
        a = [1.5e308, -1.5e308, 0.0, 1.0]
        b = [-1.5e308, 1.5e308, 0.0, 2.0]
        with self.assertRaisesRegex(ValueError, "difference"):
            bland_altman(a, b)
        with self.assertRaisesRegex(ValueError, "difference"):
            concordance_correlation(a, b)

    def test_equal_levels_are_still_refused(self) -> None:
        """Pairs that share one level have no trend, at any offset."""
        for offset in (0.0, 2.0**40):
            spread = [0.5, 1.5, -2.0, 0.25]
            a = [offset + v for v in spread]
            b = [offset - v for v in spread]
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    bland_altman(a, b)


class ConcordanceOriginTests(AgreementCase):
    """``concordance_correlation`` under offsets and units."""

    def test_common_offset(self) -> None:
        """A common offset of either sign leaves the coefficient unchanged."""
        want = float(exact_statistics(SAMPLE_A, SAMPLE_B)["ccc"])
        for offset in (2.0**20, 2.0**30, 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                got = concordance_correlation(
                    [offset + v for v in SAMPLE_A], [offset + v for v in SAMPLE_B]
                )
                self.close(got, want)

    def test_separate_offsets_match_the_exact_value(self) -> None:
        """Moving one method only gives the exact rational value of the data."""
        for shift in (0.0, 6.0, 2.0**20, 2.0**40, -(2.0**40)):
            first = [shift + v for v in SAMPLE_A]
            with self.subTest(shift=shift):
                want = float(exact_statistics(first, SAMPLE_B)["ccc"])
                self.close(concordance_correlation(first, SAMPLE_B), want)

    def test_scale_of_the_unit(self) -> None:
        """The coefficient has no unit: it is the same at every binary scale."""
        want = float(exact_statistics(SAMPLE_A, SAMPLE_B)["ccc"])
        for exponent in (-1000, -531, -100, 100, 332, 1000):
            with self.subTest(exponent=exponent):
                got = concordance_correlation(
                    shifted(SAMPLE_A, exponent), shifted(SAMPLE_B, exponent)
                )
                self.close(got, want)

    def test_bias_whose_square_overflows(self) -> None:
        """A bias of 2**520 beside data of order 2**500 gives the exact value.

        The square of the bias, 2**1040, exceeds the largest float while the
        coefficient, about 2**-39, is an ordinary number.
        """
        first = shifted(SAMPLE_A, 500)
        second = [v + 2.0**520 for v in shifted(SAMPLE_B, 500)]
        want = float(exact_statistics(first, second)["ccc"])
        self.assertGreater(want, 1e-13)
        self.close(concordance_correlation(first, second), want)

    def test_identical_readings_give_one(self) -> None:
        """Pairs that are all equal give exactly 1 at any offset or scale."""
        cases = ((-1000, 0.0), (0, 0.0), (1000, 0.0), (-900, 2.0**40), (900, 2.0**40))
        for exponent, offset in cases:
            values = shifted(SAMPLE_A, exponent, offset)
            with self.subTest(exponent=exponent, offset=offset):
                self.assertEqual(concordance_correlation(values, values), 1.0)

    def test_same_constant_is_still_refused(self) -> None:
        """Two equal constant samples have no concordance, at any scale."""
        for value in (2.0**-1000, 1.0, 2.0**1000):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    concordance_correlation([value] * 4, [value] * 4)


if __name__ == "__main__":
    unittest.main()
