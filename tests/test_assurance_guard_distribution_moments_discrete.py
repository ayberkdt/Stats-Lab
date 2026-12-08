"""Moments of integer-valued laws with a parameter far from one.

A geometric or negative binomial law with a success probability of ``1e-200``
has the mean ``1e200`` and the standard deviation ``1e200``, but the square
``p * p`` underflows to zero. A discrete uniform law on ``10**100`` points has
the standard deviation ``10**100 / sqrt(12)`` although the integer
``(n^2 - 1)`` does not convert to a double. The standard deviation is taken
from the parameters, and a variance beyond the largest double raises
``OverflowError`` naming the family.

Expected values are the textbook closed forms (Johnson, Kemp and Kotz): the
geometric failure-count variance ``(1-p)/p^2``, the negative binomial
``r(1-p)/p^2`` and the discrete uniform ``(n^2-1)/12``, evaluated with
``mpmath`` at 40 digits from exact copies of the parameters. The Poisson,
binomial and hypergeometric laws are included as checks that the already
correct values do not move.

References:
    [REF-JKB-2005, Chapters 5 and 6], [REF-ROSS-2019, Section 4.5].

"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction
from typing import Any

import mpmath

from uncertis.stats.distributions import (
    Binomial,
    DiscreteUniform,
    Geometric,
    Hypergeometric,
    NegativeBinomial,
    Poisson,
)

EPS = sys.float_info.epsilon
TINY = sys.float_info.min
LARGEST = mpmath.mpf(sys.float_info.max)
PROBABILITIES = (1e-300, 1e-200, 1e-100, 1e-10, 0.3, 0.999, 1.0)
_SAVED_PRECISION = mpmath.mp.dps


def setUpModule() -> None:
    """Evaluate the expected values with 40 significant digits."""
    mpmath.mp.dps = 40


def tearDownModule() -> None:
    """Restore the precision that was active before the module ran."""
    mpmath.mp.dps = _SAVED_PRECISION


def mp(value: float) -> Any:
    """Return an exact ``mpmath`` copy of a double."""
    fraction = Fraction(value)
    return mpmath.mpf(fraction.numerator) / fraction.denominator


def check_range(
    case: unittest.TestCase, law: Any, std: Any, variance: Any, family: str
) -> None:
    """Assert ``std`` and ``variance`` against exact values under the range rule."""
    if std > LARGEST:
        with case.assertRaises(OverflowError) as raised:
            _ = law.std
        case.assertIn(family, str(raised.exception))
    else:
        case.assertLessEqual(
            abs(mp(law.std) - std) / std if std else abs(mp(law.std)), 4 * EPS
        )
    if variance > LARGEST:
        with case.assertRaises(OverflowError) as raised:
            _ = law.variance
        case.assertIn(family, str(raised.exception))
        case.assertIn("variance", str(raised.exception))
    elif variance < mp(TINY):
        case.assertLessEqual(abs(mp(law.variance) - variance), mp(TINY))
    else:
        case.assertLessEqual(abs(mp(law.variance) - variance) / variance, 8 * EPS)


class GeometricFamilyTests(unittest.TestCase):
    """Geometric and negative binomial moments for small success probability."""

    def test_geometric_std_and_variance(self) -> None:
        """``std = sqrt(1-p)/p`` and ``variance = (1-p)/p^2`` at every ``p``."""
        for p in PROBABILITIES:
            with self.subTest(p=p):
                q = 1 - mp(p)
                check_range(
                    self,
                    Geometric(p),
                    mpmath.sqrt(q) / mp(p),
                    q / mp(p) ** 2,
                    "Geometric",
                )

    def test_negative_binomial_std_and_variance(self) -> None:
        """``std = sqrt(r(1-p))/p`` and ``variance = r(1-p)/p^2``."""
        for r in (1, 5, 40):
            for p in PROBABILITIES:
                with self.subTest(r=r, p=p):
                    q = r * (1 - mp(p))
                    check_range(
                        self,
                        NegativeBinomial(r, p),
                        mpmath.sqrt(q) / mp(p),
                        q / mp(p) ** 2,
                        "NegativeBinomial",
                    )

    def test_geometric_1e_200_reports_the_reason_not_zero_division(self) -> None:
        """``p = 1e-200``: std ``1e200``; the variance ``1e400`` is out of range."""
        law = Geometric(1e-200)
        self.assertAlmostEqual(law.std / 1e200, 1.0, delta=4 * EPS)
        with self.assertRaises(OverflowError) as raised:
            _ = law.variance
        self.assertEqual(
            str(raised.exception), "Geometric variance exceeds float range"
        )


class DiscreteUniformTests(unittest.TestCase):
    """Discrete uniform moments for counts whose square leaves the double range."""

    def test_std_and_variance_for_huge_counts(self) -> None:
        """``(n^2 - 1)/12`` exactly, for ``n`` up to ``10**400``."""
        for exponent in (0, 1, 3, 10, 100, 153, 154, 155, 160, 200, 300, 400):
            count = 10**exponent
            law = DiscreteUniform(0, count - 1)
            with self.subTest(exponent=exponent):
                variance = (mpmath.mpf(count) ** 2 - 1) / 12
                check_range(
                    self, law, mpmath.sqrt(variance), variance, "DiscreteUniform"
                )

    def test_small_counts_keep_their_exact_values(self) -> None:
        """A fair die has the variance ``35/12``; two points have the std ``1/2``."""
        self.assertEqual(DiscreteUniform(1, 6).variance, 35.0 / 12.0)
        self.assertAlmostEqual(
            DiscreteUniform(1, 6).std, math.sqrt(35.0 / 12.0), delta=1e-15
        )
        self.assertEqual(DiscreteUniform(0, 1).std, 0.5)
        self.assertEqual(DiscreteUniform(3, 3).std, 0.0)


class UnchangedFamiliesTests(unittest.TestCase):
    """Families whose standard deviation was already right at far scales."""

    def test_poisson_std_is_the_root_of_the_rate(self) -> None:
        """``std = sqrt(lambda)`` from 1e-300 to 1e300."""
        for rate in (1e-300, 1e-100, 1.0, 1e100, 1e300):
            with self.subTest(rate=rate):
                expected = mpmath.sqrt(mp(rate))
                self.assertLessEqual(
                    abs(mp(Poisson(rate).std) - expected) / expected, 2 * EPS
                )

    def test_binomial_and_hypergeometric_std(self) -> None:
        """``sqrt(n p q)`` and the hypergeometric variance with huge counts."""
        law = Binomial(10**300, 0.5)
        self.assertLessEqual(
            abs(mp(law.std) - mpmath.sqrt(mpmath.mpf(10) ** 300 / 4)) / mp(law.std),
            4 * EPS,
        )
        n, good, draws = 10**200, 10**100, 10**100
        hyper = Hypergeometric(n, good, draws)
        exact = mpmath.mpf(draws * good * (n - good) * (n - draws)) / (n * n * (n - 1))
        self.assertLessEqual(abs(mp(hyper.variance) - exact) / exact, 4 * EPS)


if __name__ == "__main__":
    unittest.main()
