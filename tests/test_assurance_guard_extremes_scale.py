"""Sample L-moments and the mean residual life at an offset or in another unit.

The expected values come from exact rational arithmetic. The L-moments use
the definition ``b_r = n^-1 sum_j [C(j, r) / C(n-1, r)] x_(j)`` (zero-based
``j``) and ``l1 = b0``, ``l2 = 2 b1 - b0``, ``l3 = 6 b2 - 6 b1 + b0``,
``l4 = 20 b3 - 30 b2 + 12 b1 - b0`` evaluated with ``fractions.Fraction`` on
the data as written, so an offset or a unit is part of the exact input. The
mean residual life uses the exact mean and variance of the excesses over each
given threshold, and the normal quantile of ``statistics.NormalDist``.

References:
    [REF-HOSKING-1990] for the L-moments, [REF-COLES-2001, Section 4.3] for
    the mean residual life plot.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from statistics import NormalDist

from uncertis.engineering.risk.hazard.extremes import (
    mean_residual_life,
    sample_l_moments,
)

BASE = [
    Fraction(k, 1024)
    for k in (3, 1700, 2980, 450, 5100, 1200, 3900, 760, 2211, 4400, 90, 2850)
]


def exact_l_moments(
    values: list[Fraction],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Return the first four sample L-moments in exact arithmetic.

    References:
        [REF-HOSKING-1990]. Definition through the unbiased weighted moments.

    """
    ordered = sorted(values)
    n = len(ordered)
    b = [
        sum(
            Fraction(math.comb(j, r), math.comb(n - 1, r)) * x
            for j, x in enumerate(ordered)
        )
        / n
        for r in range(4)
    ]
    return (
        b[0],
        2 * b[1] - b[0],
        6 * b[2] - 6 * b[1] + b[0],
        20 * b[3] - 30 * b[2] + 12 * b[1] - b[0],
    )


class LMomentsOffsetTest(unittest.TestCase):
    """Orders two and above do not depend on the origin, the first moves with it."""

    def check(self, offset: Fraction) -> None:
        """Compare the L-moments of the sample moved by ``offset`` with exact ones."""
        data = [float(v + offset) for v in BASE]
        want = exact_l_moments([Fraction(v) for v in data])
        got = sample_l_moments(data)
        self.assertAlmostEqual(got[0] / float(want[0]), 1.0, delta=4e-16)
        for order in (1, 2, 3):
            with self.subTest(order=order + 1):
                self.assertAlmostEqual(got[order], float(want[order]), delta=1e-13)

    def test_no_offset(self) -> None:
        """At data of size one the moments agree with the exact values."""
        self.check(Fraction(0))

    def test_offsets(self) -> None:
        """Offsets of 2**30, 2**40 and their negatives leave l2, l3, l4 unchanged."""
        for exponent in (30, 40, 50):
            for sign in (1, -1):
                with self.subTest(exponent=exponent, sign=sign):
                    self.check(sign * Fraction(2) ** exponent)

    def test_higher_orders_equal_the_unmoved_ones(self) -> None:
        """Moving the data by 2**40 changes only the first L-moment."""
        base = sample_l_moments([float(v) for v in BASE])
        moved = sample_l_moments([float(v) + 2.0**40 for v in BASE])
        for order in (1, 2, 3):
            with self.subTest(order=order + 1):
                self.assertAlmostEqual(moved[order], base[order], delta=1e-13)

    def test_exact_reference_at_ordinary_magnitude(self) -> None:
        """Without offset the four values agree with exact arithmetic to rounding."""
        want = exact_l_moments(BASE)
        got = sample_l_moments([float(v) for v in BASE])
        for order in range(4):
            with self.subTest(order=order + 1):
                self.assertAlmostEqual(got[order], float(want[order]), delta=1e-14)


THRESHOLDS = [Fraction(k, 1024) for k in (400, 1000, 1700, 2500)]


def exact_point(
    values: list[Fraction], threshold: Fraction, confidence: float
) -> tuple[float, float, float, int]:
    """Return mean excess, lower, upper limits and the count in exact arithmetic.

    References:
        [REF-COLES-2001, Section 4.3]. ``e(u) +/- z s_u / sqrt(n_u)``.

    """
    excess = [x - threshold for x in values if x > threshold]
    k = len(excess)
    mean = sum(excess) / k
    variance = sum((e - mean) ** 2 for e in excess) / (k - 1)
    z = NormalDist().inv_cdf(0.5 * (1.0 + confidence))
    half = z * math.sqrt(float(variance)) / math.sqrt(k)
    return float(mean), float(mean) - half, float(mean) + half, k


class MeanResidualLifeScaleTest(unittest.TestCase):
    """The plot data follow the unit of the observations and the thresholds."""

    def check(self, exponent: int) -> None:
        """Compare the points at unit ``2**exponent`` with the exact ones."""
        scale = Fraction(2) ** exponent
        values = [float(v * scale) for v in BASE]
        thresholds = [float(t * scale) for t in THRESHOLDS]
        points = mean_residual_life(values, thresholds, min_exceedances=3)
        self.assertEqual(len(points), len(THRESHOLDS))
        for point, threshold in zip(points, THRESHOLDS, strict=True):
            mean, lower, upper, k = exact_point(BASE, threshold, 0.95)
            with self.subTest(exponent=exponent, threshold=float(threshold)):
                self.assertEqual(point.exceedances, k)
                self.assertEqual(point.threshold, float(threshold * scale))
                self.assertAlmostEqual(
                    point.mean_excess / (mean * float(scale)), 1.0, delta=1e-13
                )
                self.assertAlmostEqual(
                    point.lower / (lower * float(scale)), 1.0, delta=1e-9
                )
                self.assertAlmostEqual(
                    point.upper / (upper * float(scale)), 1.0, delta=1e-9
                )

    def test_ordinary_magnitude(self) -> None:
        """Data of size one agree with the exact reference."""
        self.check(0)

    def test_large_units(self) -> None:
        """Data near 1e100, 1e160 and 1e300 give the scaled plot."""
        for exponent in (332, 531, 990):
            self.check(exponent)

    def test_small_units(self) -> None:
        """Data near 1e-100, 1e-160 and 1e-290 give the scaled plot."""
        for exponent in (-332, -531, -960):
            self.check(exponent)

    def test_limit_beyond_double_is_named(self) -> None:
        """An upper limit that is not a finite double is a ValueError naming it."""
        big = 1.7e308
        values = [0.0, 0.0, big, big, big, big / 2]
        with self.assertRaisesRegex(ValueError, "confidence limit"):
            mean_residual_life(values, [-1.0], min_exceedances=3, confidence=0.999999)

    def test_excess_beyond_double_is_named(self) -> None:
        """An excess ``x - u`` that is not a finite double is a ValueError naming it."""
        big = 1.7e308
        with self.assertRaisesRegex(ValueError, "excess"):
            mean_residual_life([big, big, big], [-big], min_exceedances=3)


if __name__ == "__main__":
    unittest.main()
