"""Quantile and inverse survival function at the ends of the double grid.

The generalized inverse on doubles is ``min{x : F(x) >= p}``. Near an end of
the support the cumulative function changes by a finite amount between two
adjacent doubles (the last double below one, the smallest subnormal, the
largest finite double), so a solver working on a smooth coordinate can stop one
double short of the grid answer. The references below are computed with
``mpmath`` at 60 digits from the exact double arguments and the exact
complement; they do not use the library's own cumulative functions.
"""

from __future__ import annotations

import math
import sys
import unittest

from uncertis.stats.distributions.bounded.beta import Beta
from uncertis.stats.distributions.positive.fisher_f import FisherF

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 60


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = _REFERENCE_DIGITS


mpmath.mp.dps = _REFERENCE_DIGITS

SMALLEST = 5e-324
TINY_NORMAL = sys.float_info.min
MAX_FLOAT = sys.float_info.max
TOLERANCE = 1e-8


def _reference_pair(dist, x):
    """Return ``(F(x), S(x))`` at 60 digits, each tail computed directly."""
    if x <= 0.0:
        return mpmath.mpf(0), mpmath.mpf(1)
    if x == math.inf:
        return mpmath.mpf(1), mpmath.mpf(0)
    if isinstance(dist, Beta):
        if x >= 1.0:
            return mpmath.mpf(1), mpmath.mpf(0)
        # The complement 1 - x must be exact: carry enough digits for tiny x.
        extra = int(max(0.0, -math.log10(x))) + 10 if x < 1e-10 else 0
        with mpmath.workdps(60 + extra):
            point = mpmath.mpf(x)
            a, b = mpmath.mpf(dist.alpha), mpmath.mpf(dist.beta)
            upper = mpmath.mpf(1) - point
            cdf = mpmath.betainc(a, b, 0, point, regularized=True)
            sf = mpmath.betainc(b, a, 0, upper, regularized=True)
        return +cdf, +sf
    # y and 1 - y must both be exact: carry the digits of the scaled ratio.
    ratio = math.log10(dist.nu1) + math.log10(x) - math.log10(dist.nu2)
    with mpmath.workdps(60 + int(abs(ratio)) + 10):
        point = mpmath.mpf(x)
        half1, half2 = mpmath.mpf(dist.nu1) / 2, mpmath.mpf(dist.nu2) / 2
        scaled = mpmath.mpf(dist.nu1) * point
        total = scaled + mpmath.mpf(dist.nu2)
        cdf = mpmath.betainc(half1, half2, 0, scaled / total, regularized=True)
        sf = mpmath.betainc(
            half2, half1, 0, mpmath.mpf(dist.nu2) / total, regularized=True
        )
    return +cdf, +sf


def _prev(x):
    """Return the double just below ``x`` (the largest double for ``inf``)."""
    return MAX_FLOAT if x == math.inf else math.nextafter(x, 0.0)


def _meets(dist, x, lower, upper, slack):
    """Tell whether ``x`` satisfies ``F(x) >= p`` (or ``S(x) <= q``).

    ``slack`` widens the comparison on the smaller tail by a relative amount;
    zero gives the exact test.
    """
    cdf, sf = _reference_pair(dist, x)
    if lower <= upper:
        return cdf >= mpmath.mpf(lower) * (1 - slack)
    return sf <= mpmath.mpf(upper) * (1 + slack)


def _generalized_inverse_defect(dist, x, lower, upper, *, exact):
    """Return a message when ``x`` is not the grid inverse, else ``None``.

    ``exact`` demands the strict generalized-inverse property; otherwise the
    result passes when the grid inverse lies within two doubles of it, or when
    the smaller tail probability meets the target within a relative slack that
    covers the solver tolerance away from the ends of the grid.
    """
    if math.isnan(x):
        return "nan"
    if not exact and 0.0 < x < math.inf and _within_two_doubles(dist, x, lower, upper):
        return None
    slack = 0.0 if exact else TOLERANCE
    if x == math.inf:
        if _meets(dist, MAX_FLOAT, lower, upper, -slack if not exact else 0.0):
            return "inf returned although the largest double reaches the target"
        return None
    if not _meets(dist, x, lower, upper, slack):
        return f"target not reached at x={x!r}"
    if x > SMALLEST:
        below = _prev(x)
        if _meets(dist, below, lower, upper, -slack if not exact else 0.0):
            return f"previous double {below!r} already reaches the target"
    elif x == 0.0:
        return "zero returned for a positive target"
    return None


def _within_two_doubles(dist, x, lower, upper):
    """Tell whether the grid inverse lies within two doubles of ``x``."""
    above = math.nextafter(math.nextafter(x, math.inf), math.inf)
    below = math.nextafter(math.nextafter(x, 0.0), 0.0)
    return _meets(dist, above, lower, upper, 0.0) and not _meets(
        dist, below, lower, upper, 0.0
    )


def _is_grid_end(dist, x):
    """Return True where the strict property is demanded."""
    if x == math.inf or x < TINY_NORMAL:
        return True
    return isinstance(dist, Beta) and x >= 1.0 - 2.0**-40


class BetaEndpointCases(unittest.TestCase):
    """Reported failures, with the grid answers derived at 60 digits."""

    def test_last_double_below_one_is_not_the_answer(self) -> None:
        """Check last double below one is not the answer."""
        dist = Beta(5.0, 0.001)
        for p in (0.05, 0.1, 0.3, 0.5, 0.9, 0.99, 0.999):
            with self.subTest(p=p):
                self.assertEqual(dist.quantile(p), 1.0)
                self.assertIsNone(
                    _generalized_inverse_defect(dist, 1.0, p, 1.0 - p, exact=True)
                )

    def test_negative_control_previous_result_violates_the_property(self) -> None:
        """Check negative control previous result violates the property."""
        dist = Beta(5.0, 0.001)
        stale = 0.9999999999999998
        self.assertIsNotNone(
            _generalized_inverse_defect(dist, stale, 0.9, 1.0 - 0.9, exact=True)
        )
        self.assertIsNone(
            _generalized_inverse_defect(dist, 1.0, 0.9, 1.0 - 0.9, exact=True)
        )

    def test_quantile_is_monotone_across_the_jump(self) -> None:
        """Check quantile is monotone across the jump."""
        dist = Beta(5.0, 0.001)
        grid = [1e-300, 1e-100, 1e-20, 1e-10, 1e-3, 0.01, 0.03, 0.034, 0.05]
        grid += [0.1, 0.3, 0.5, 0.9, 0.99, 0.999, 1.0 - 1e-12, 1.0 - 2.0**-53]
        values = [dist.quantile(p) for p in grid]
        self.assertEqual(values, sorted(values))

    def test_isf_follows_the_same_rule(self) -> None:
        """Check isf follows the same rule."""
        dist = Beta(5.0, 0.001)
        for q in (0.9, 0.5, 0.1, 0.01, 1e-5, 1e-100):
            with self.subTest(q=q):
                x = dist.isf(q)
                self.assertIsNone(
                    _generalized_inverse_defect(
                        dist, x, 1.0 - q, q, exact=_is_grid_end(dist, x)
                    )
                )
        self.assertEqual(dist.isf(0.01), 1.0)
        values = [dist.isf(q) for q in (1e-5, 0.01, 0.1, 0.5, 0.9)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_arcsine_isf_in_the_last_double(self) -> None:
        """Check arcsine isf in the last double."""
        dist = Beta(0.5, 0.5)
        for q in (1e-10, 1e-16, 1e-100, 1e-300):
            with self.subTest(q=q):
                self.assertEqual(dist.isf(q), 1.0)

    def test_large_first_shape_isf_far_tail(self) -> None:
        """Check large first shape isf far tail."""
        dist = Beta(1000.0, 2.0)
        self.assertEqual(dist.isf(1e-300), 1.0)
        self.assertIsNone(
            _generalized_inverse_defect(dist, 1.0, 1.0, 1e-300, exact=True)
        )

    def test_lower_end_gives_smallest_double_not_zero(self) -> None:
        """Check lower end gives smallest double not zero."""
        dist = Beta(0.001, 5.0)
        for p in (1e-300, 1e-10, 0.1, 0.3, 0.47):
            with self.subTest(p=p):
                self.assertEqual(dist.quantile(p), SMALLEST)
        self.assertEqual(dist.isf(0.9), SMALLEST)
        for p in (0.48, 0.6, 0.9, 0.99):
            with self.subTest(p=p):
                x = dist.quantile(p)
                self.assertGreater(x, 0.0)
                self.assertIsNone(
                    _generalized_inverse_defect(
                        dist, x, p, 1.0 - p, exact=_is_grid_end(dist, x)
                    )
                )


class FisherEndpointCases(unittest.TestCase):
    """The F law at the ends of the double range."""

    def test_quantile_below_the_smallest_double(self) -> None:
        """Check quantile below the smallest double."""
        dist = FisherF(0.5, 1e6)
        for p in (1e-300, 1e-200, 1e-100):
            with self.subTest(p=p):
                self.assertEqual(dist.quantile(p), SMALLEST)
                self.assertIsNone(
                    _generalized_inverse_defect(dist, SMALLEST, p, 1.0 - p, exact=True)
                )

    def test_isf_beyond_the_largest_double_is_infinite(self) -> None:
        """Check isf beyond the largest double is infinite."""
        dist = FisherF(1e6, 0.5)
        for q in (1e-300, 1e-200, 1e-100):
            with self.subTest(q=q):
                self.assertEqual(dist.isf(q), math.inf)
                self.assertIsNone(
                    _generalized_inverse_defect(dist, math.inf, 1.0 - q, q, exact=True)
                )

    def test_isf_monotone_through_the_overflow_of_the_scaled_point(self) -> None:
        """Check isf monotone through the overflow of the scaled point."""
        dist = FisherF(1e6, 0.5)
        qs = [1e-300, 1e-250, 1e-150, 1e-100, 1e-80, 1e-60, 1e-40, 1e-20, 1e-5]
        values = [dist.isf(q) for q in qs]
        self.assertEqual(values, sorted(values, reverse=True))
        for q, x in zip(qs, values, strict=True):
            with self.subTest(q=q):
                self.assertIsNone(
                    _generalized_inverse_defect(
                        dist, x, 1.0 - q, q, exact=_is_grid_end(dist, x)
                    )
                )

    def test_quantile_monotone_at_the_lower_end(self) -> None:
        """Check quantile monotone at the lower end."""
        dist = FisherF(0.5, 1e6)
        ps = [1e-300, 1e-200, 1e-100, 1e-80, 1e-60, 1e-40, 1e-20, 1e-5, 0.5]
        values = [dist.quantile(p) for p in ps]
        self.assertEqual(values, sorted(values))
        for p, x in zip(ps, values, strict=True):
            with self.subTest(p=p):
                self.assertIsNone(
                    _generalized_inverse_defect(
                        dist, x, p, 1.0 - p, exact=_is_grid_end(dist, x)
                    )
                )


class ShapeSweep(unittest.TestCase):
    """Shapes on a decade grid from 1e-3 to 1e3, probabilities to the limits."""

    SHAPES = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
    LOWER = (1e-300, 1e-100, 1e-20, 1e-5, 0.3, 0.7, 1.0 - 1e-5, 1.0 - 1e-12)
    UPPER = (1e-300, 1e-100, 1e-20, 1e-10, 1e-3, 0.5, 0.99)
    DENSE = [10.0 ** (-k / 4.0) for k in range(4 * 300, 0, -17)]

    def _sweep(self, make) -> None:
        for first in self.SHAPES:
            for second in self.SHAPES:
                dist = make(first, second)
                for p in self.LOWER:
                    x = dist.quantile(p)
                    defect = _generalized_inverse_defect(
                        dist, x, p, 1.0 - p, exact=_is_grid_end(dist, x)
                    )
                    self.assertIsNone(defect, (first, second, "quantile", p, x))
                for q in self.UPPER:
                    x = dist.isf(q)
                    defect = _generalized_inverse_defect(
                        dist, x, 1.0 - q, q, exact=_is_grid_end(dist, x)
                    )
                    self.assertIsNone(defect, (first, second, "isf", q, x))
                increasing = [
                    dist.quantile(p) for p in sorted(self.DENSE + [0.5, 0.9, 0.999])
                ]
                self.assertEqual(increasing, sorted(increasing), (first, second))
                decreasing = [
                    dist.isf(q) for q in sorted(self.DENSE + [0.5, 0.9, 0.999])
                ]
                self.assertEqual(
                    decreasing, sorted(decreasing, reverse=True), (first, second)
                )

    def test_beta(self) -> None:
        """Check beta."""
        self._sweep(Beta)

    def test_fisher_f(self) -> None:
        """Check fisher f."""
        self._sweep(FisherF)


class OrdinaryValuesStayPut(unittest.TestCase):
    """Interior results stay within 4 ulp of the values before the change."""

    CASES = (
        (Beta, (2, 3), "q", 0.3, 0.27238394207510536),
        (Beta, (0.5, 0.5), "q", 0.9, 0.9755282581475768),
        (Beta, (10, 20), "i", 0.01, 0.5422163632028141),
        (Beta, (1, 1), "q", 0.123, 0.12299999999999996),
        (Beta, (0.2, 0.7), "q", 1e-06, 1.7256168555278166e-30),
        (Beta, (5, 0.5), "i", 0.4, 0.9715102089032164),
        (Beta, (300, 7), "q", 0.999, 0.9949948263299148),
        (Beta, (2, 50), "i", 1e-08, 0.3472897641202178),
        (Beta, (0.01, 0.01), "q", 0.2, 1.5810953654476985e-40),
        (Beta, (1000, 1000), "q", 0.75, 0.5075415383505524),
        (Beta, (3, 0.05), "q", 0.4, 0.9999915905290441),
        (FisherF, (5, 7), "q", 0.95, 3.97152315061134),
        (FisherF, (3, 2), "q", 0.01, 0.032450127030142835),
        (FisherF, (10, 10), "i", 0.05, 2.9782370160823217),
        (FisherF, (1, 1), "i", 1e-06, 405284734568.6836),
        (FisherF, (0.5, 3), "q", 0.3, 0.028549938143909853),
        (FisherF, (200, 4), "i", 0.001, 44.26060471506138),
        (FisherF, (7, 300), "q", 0.5, 0.9085808308716901),
        (FisherF, (2, 2), "q", 0.999, 998.9999999999986),
    )

    def test_within_four_ulp(self) -> None:
        """Check within four ulp."""
        for cls, shapes, kind, level, previous in self.CASES:
            dist = cls(*shapes)
            value = dist.quantile(level) if kind == "q" else dist.isf(level)
            with self.subTest(cls=cls.__name__, shapes=shapes, kind=kind, level=level):
                ulps = abs(value - previous) / math.ulp(previous)
                self.assertLessEqual(ulps, 4.0, (value, previous))


if __name__ == "__main__":
    unittest.main()
