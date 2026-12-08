"""The Huber and biweight location fits must not depend on the origin of the data.

The sample is twelve multiples of 1/1024 in ``[-4, 4]`` moved by a constant
that is a power of two, so the moved values are exact doubles. The expected
values are formed in exact rational arithmetic with ``fractions.Fraction``:
the normalized MAD from the exact medians, the root of the Huber estimating
equation ``sum psi((x_i - mu) / s) = 0`` by bisection (the left side is
non-increasing in ``mu``), and the sandwich standard error and the weights at
that root. The estimate is compared with the root to two units in the last
place of the moved estimate plus ``1e-10 s``.

References:
    [REF-HUBER-1964], [REF-HUBER-1981]. The estimating equation and the
    sandwich variance ``s sqrt(n/(n-1) sum psi^2) / |sum psi'|``.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.regression.robust import robust_location

MAD_FACTOR = Fraction(1.482602218505602)
TUNING = Fraction(1.345)
SOURCE = random.Random("11/signed/values")
BASE = [Fraction(SOURCE.randrange(-4096, 4097), 1024) for _ in range(12)]
OFFSETS = (0, 2**10, 2**20, 2**26, 2**30, 2**40, -(2**40))


def exact_median(values: list[Fraction]) -> Fraction:
    """Return the median of a list of rationals."""
    ordered = sorted(values)
    n = len(ordered)
    return (ordered[(n - 1) // 2] + ordered[n // 2]) / 2


def psi(u: Fraction) -> Fraction:
    """Return Huber's ``psi`` with tuning 1.345."""
    return max(-TUNING, min(TUNING, u))


def exact_fit(values: list[Fraction]) -> tuple[Fraction, Fraction, float, list[float]]:
    """Return scale, root, standard error and weights of the Huber location fit.

    References:
        [REF-HUBER-1981]. Estimating equation and sandwich variance.

    """
    n = len(values)
    centre = exact_median(values)
    scale = exact_median([abs(x - centre) for x in values]) * MAD_FACTOR
    low, high = min(values), max(values)
    for _ in range(120):
        mid = (low + high) / 2
        if sum(psi((x - mid) / scale) for x in values) > 0:
            low = mid
        else:
            high = mid
    root = (low + high) / 2
    u = [(x - root) / scale for x in values]
    slope = sum(1 for v in u if abs(v) <= TUNING)
    spread = sum(psi(v) ** 2 for v in u)
    se = float(scale) * math.sqrt(n / (n - 1) * float(spread)) / slope
    weights = [1.0 if abs(v) <= TUNING else float(TUNING / abs(v)) for v in u]
    return scale, root, se, weights


class RobustLocationOffsetTest(unittest.TestCase):
    """Moving the data by a constant moves only the estimate."""

    def test_huber_matches_exact_fit_at_every_offset(self) -> None:
        """Estimate, scale, standard error, weights and flag agree with exact values."""
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                data = [float(x + offset) for x in BASE]
                moved = [Fraction(v) for v in data]
                scale, root, se, weights = exact_fit(moved)
                got = robust_location(data)
                self.assertTrue(got.converged)
                self.assertLess(got.iterations, 100)
                ulp = math.ulp(float(root)) if root else 0.0
                self.assertLessEqual(
                    abs(Fraction(got.estimate) - root),
                    2 * Fraction(ulp) + Fraction(1, 10**10) * scale,
                )
                self.assertAlmostEqual(got.scale / float(scale), 1.0, delta=1e-14)
                self.assertAlmostEqual(got.standard_error / se, 1.0, delta=1e-8)
                for g, w in zip(got.weights, weights, strict=True):
                    self.assertAlmostEqual(g, w, delta=1e-7)

    def test_interval_is_centred_on_the_estimate(self) -> None:
        """The interval half-width is t(0.975, 11) = 2.2009852 standard errors."""
        data = [float(x + 2**20) for x in BASE]
        got = robust_location(data)
        low, high = got.confidence_interval.lower, got.confidence_interval.upper
        self.assertAlmostEqual((low + high) / 2 / got.estimate, 1.0, delta=1e-15)
        self.assertAlmostEqual(
            (high - low) / (2 * got.standard_error), 2.2009851601, delta=1e-6
        )

    def test_biweight_converges_at_an_ordinary_offset(self) -> None:
        """The biweight fit at 2**20 converges to the unmoved estimate plus 2**20."""
        base = robust_location([float(x) for x in BASE], psi="bisquare")
        moved = robust_location([float(x + 2**20) for x in BASE], psi="bisquare")
        self.assertTrue(base.converged)
        self.assertTrue(moved.converged)
        self.assertAlmostEqual(moved.estimate - 2**20, base.estimate, delta=1e-9)

    def test_invalid_input_still_refused(self) -> None:
        """A constant sample at a large offset still has a zero scale."""
        with self.assertRaisesRegex(ValueError, "scale is zero"):
            robust_location([2.0**40] * 5)


if __name__ == "__main__":
    unittest.main()
