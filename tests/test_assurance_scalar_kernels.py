"""Accuracy tests for the shared scalar kernels.

Covers ``log_beta`` and ``sorted_quantile`` in ``uncertis.core._scalar`` and the
log-difference helper of ``uncertis.inverse.forward.non_gaussian_laws``.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.core._scalar import log_beta, sorted_quantile
from uncertis.inverse.forward.non_gaussian_laws import _log_diff_exp

# Tolerance fixed before the fix: relative error, or absolute error when the
# reference has magnitude below one.
TOLERANCE = 1e-13

# (a, b, ln B(a, b)). The values are the difference
# lgamma(a) + lgamma(b) - lgamma(a + b) evaluated with an arbitrary-precision
# library at a working precision of at least 60 decimal digits, raised with
# the size of the exponents so that the cancellation is covered, and printed
# with 20 significant digits.
LOG_BETA_TABLE = (
    (1e15, 1.0, -34.538776394910685),
    (1e300, 1.0, -690.77552789821371),
    (1e15, 1e-10, 23.025850926428858),
    (3.0, 1e8, -54.568895081297151),
    (1e-5, 1e5, 11.512804563691176),
    (1e308, 1e308, -1.3862943611198906e308),
    (1e300, 1e300, -1.3862943611198907e300),
    (1e-300, 1e20, 690.77552789821371),
    (1e-300, 1e300, 690.77552789821371),
    (50.0, 1e6, -546.21100893165682),
    (1e5, 1e5, -138633.92706134806),
    (12.5, 0.75, -1.6835669793338875),
    (11.0, 1e-3, 6.9048270852131273),
    (1e6, 2e6, -1909548.2909685330),
)


def _error(value: float, reference: float) -> float:
    """Return the relative error, or the absolute one for small references.

    Args:
        value: Computed number.
        reference: Reference number.

    Returns:
        The error measure used by every comparison in this module.

    References:
        [REF-JKB-1995, Chapter 25].

    """
    scale = max(1.0, abs(reference))
    return abs(value - reference) / scale


class LogBetaTests(unittest.TestCase):
    """The log beta function keeps its accuracy under cancellation."""

    def test_table_of_reference_values(self) -> None:
        """Hard-coded high-precision values are matched within TOLERANCE."""
        for a, b, expected in LOG_BETA_TABLE:
            with self.subTest(a=a, b=b):
                value = log_beta(a, b)
                self.assertTrue(math.isfinite(value))
                self.assertLessEqual(_error(value, expected), TOLERANCE)

    def test_unit_second_argument_is_minus_log_first(self) -> None:
        """B(a, 1) = 1 / a for first arguments across 600 decades."""
        for exponent in range(-300, 301, 20):
            a = 10.0**exponent
            with self.subTest(a=a):
                self.assertLessEqual(_error(log_beta(a, 1.0), -math.log(a)), TOLERANCE)
                self.assertLessEqual(_error(log_beta(1.0, a), -math.log(a)), TOLERANCE)

    def test_second_argument_two(self) -> None:
        """B(a, 2) = 1 / (a (a + 1)) for large and small a."""
        for exponent in range(-100, 201, 15):
            a = 10.0**exponent
            expected = -math.log(a) - math.log1p(a)
            with self.subTest(a=a):
                self.assertLessEqual(_error(log_beta(a, 2.0), expected), TOLERANCE)

    def test_small_integers_match_exact_rationals(self) -> None:
        """B(m, n) = (m - 1)! (n - 1)! / (m + n - 1)! with Fractions."""
        for m in range(1, 40, 3):
            for n in range(1, 60, 4):
                exact = Fraction(
                    math.factorial(m - 1) * math.factorial(n - 1),
                    math.factorial(m + n - 1),
                )
                expected = math.log(exact.numerator) - math.log(exact.denominator)
                with self.subTest(m=m, n=n):
                    self.assertLessEqual(
                        _error(log_beta(float(m), float(n)), expected), TOLERANCE
                    )

    def test_symmetry_is_exact(self) -> None:
        """log_beta(a, b) equals log_beta(b, a) bit for bit."""
        values = (1e-300, 1e-5, 0.3, 1.0, 7.0, 12.5, 1e4, 1e15, 1e300)
        for a in values:
            for b in values:
                with self.subTest(a=a, b=b):
                    self.assertEqual(log_beta(a, b), log_beta(b, a))

    def test_recurrence_in_second_argument(self) -> None:
        """The increment ln B(a, b + 1) - ln B(a, b) equals ln(b / (a + b))."""
        pairs = (
            (3.0, 5.0),
            (1e3, 2.5),
            (1e8, 3.0),
            (2.5, 1e8),
            (40.0, 30.0),
            (1e5, 1e5),
            (0.1, 1e6),
        )
        for a, b in pairs:
            expected = math.log(b) - math.log(a + b)
            increment = log_beta(a, b + 1.0) - log_beta(a, b)
            scale = max(1.0, abs(log_beta(a, b)))
            with self.subTest(a=a, b=b):
                self.assertLessEqual(abs(increment - expected) / scale, TOLERANCE)

    def test_no_overflow_for_huge_arguments(self) -> None:
        """Arguments near the float limit give a finite, negative result."""
        value = log_beta(1e308, 1e308)
        self.assertTrue(math.isfinite(value))
        self.assertLess(value, 0.0)
        self.assertTrue(math.isfinite(log_beta(1.7e308, 1.0)))

    def test_domain_errors_are_unchanged(self) -> None:
        """A zero argument still raises ValueError, as math.lgamma does."""
        with self.assertRaises(ValueError):
            log_beta(0.0, 1.0)
        with self.assertRaises(ValueError):
            log_beta(2.0, 0.0)


class LogDiffExpTests(unittest.TestCase):
    """The private log-difference helper is accurate for close arguments."""

    def test_close_arguments_do_not_raise(self) -> None:
        """A gap of one ulp returns the exact value instead of a domain error."""
        value = _log_diff_exp(-0.001, -0.0010000000000000002)
        self.assertLessEqual(_error(value, -42.976125194716609), TOLERANCE)

    def test_gap_below_log_two_is_accurate(self) -> None:
        """A gap of 1e-10 keeps all digits of log(1 - exp(-gap))."""
        value = _log_diff_exp(0.0, -1e-10)
        self.assertLessEqual(_error(value, -23.025850929990457), TOLERANCE)

    def test_documented_edge_cases(self) -> None:
        """Equal arguments give -inf and a -inf lower term returns the upper."""
        self.assertEqual(_log_diff_exp(-3.0, -3.0), -math.inf)
        self.assertEqual(_log_diff_exp(-5.0, -2.0), -math.inf)
        self.assertEqual(_log_diff_exp(-3.0, -math.inf), -3.0)
        self.assertEqual(_log_diff_exp(-math.inf, -math.inf), -math.inf)

    def test_wide_gap_matches_direct_formula(self) -> None:
        """For a gap above log 2 the value equals log(exp(u) - exp(l))."""
        for upper, lower in ((0.0, -3.0), (-1.0, -4.5), (2.0, -1.0)):
            expected = math.log(math.exp(upper) - math.exp(lower))
            with self.subTest(upper=upper, lower=lower):
                self.assertLessEqual(
                    _error(_log_diff_exp(upper, lower), expected), TOLERANCE
                )


class SortedQuantileTests(unittest.TestCase):
    """The type-7 quantile interpolates without overflow."""

    def test_endpoints_and_midpoint(self) -> None:
        """Probabilities 0, 1 and 1/2 on [1, 2] give 1, 2 and 1.5."""
        self.assertEqual(sorted_quantile([1.0, 2.0], 0.0), 1.0)
        self.assertEqual(sorted_quantile([1.0, 2.0], 1.0), 2.0)
        self.assertEqual(sorted_quantile([1.0, 2.0], 0.5), 1.5)

    def test_symmetric_extreme_interval_has_zero_median(self) -> None:
        """The median of [-1e308, 1e308] is 0, not infinity."""
        self.assertEqual(sorted_quantile([-1e308, 1e308], 0.5), 0.0)

    def test_extreme_interval_is_finite_and_monotone(self) -> None:
        """Quantiles of [-1e308, 1e308] are finite and nondecreasing."""
        values = [-1e308, 1e308]
        previous = -math.inf
        for index in range(0, 101):
            current = sorted_quantile(values, index / 100.0)
            self.assertTrue(math.isfinite(current))
            self.assertGreaterEqual(current, previous)
            previous = current
        self.assertEqual(sorted_quantile(values, 0.0), -1e308)
        self.assertEqual(sorted_quantile(values, 1.0), 1e308)


if __name__ == "__main__":
    unittest.main()
