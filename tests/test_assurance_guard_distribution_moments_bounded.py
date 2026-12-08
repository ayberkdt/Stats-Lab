"""Moments of bounded laws whose width is far from one.

The triangular, PERT, truncated normal and uniform laws carry a width, so
their variance (a width squared) leaves the double range long before their
standard deviation does. The standard deviation is therefore taken from the
widths, and a variance beyond the largest double raises ``OverflowError``
naming the family.

Expected values are exact: the triangular variance
``(a^2 + b^2 + c^2 - ab - ac - bc) / 18`` and skewness
``sqrt(2)(a+b-2c)(2a-b-c)(a-2b+c) / (5 (a^2+b^2+c^2-ab-ac-bc)^(3/2))`` are
evaluated in rational arithmetic on the double parameters; the PERT variance
``(m - low)(high - m)/(lam + 3)`` with ``m = (low + lam c + high)/(lam + 2)``
likewise; the truncated normal moments are the textbook formulas of Johnson,
Kotz and Balakrishnan evaluated with ``mpmath`` at 40 digits; the uniform
standard deviation is ``(b - a)/sqrt(12)``. Shape moments (skewness, excess
kurtosis) are compared with their unit-width values.

References:
    [REF-KOTZ-VANDORP-2004, Chapter 1], [REF-VOSE-2008],
    [REF-JKB-1994, Chapter 13].

"""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from typing import Any

import mpmath

from uncertis.stats.distributions import PERT, Triangular, TruncatedNormal, Uniform

EPS = sys.float_info.epsilon
TINY = sys.float_info.min
LARGEST = mpmath.mpf(sys.float_info.max)
SCALES = (1e-300, 1e-200, 1e-100, 1e-10, 1.0, 1e10, 1e100, 1e200, 1e300)
_SAVED_PRECISION = mpmath.mp.dps


def setUpModule() -> None:
    """Evaluate the expected values with 40 significant digits."""
    mpmath.mp.dps = 40


def tearDownModule() -> None:
    """Restore the precision that was active before the module ran."""
    mpmath.mp.dps = _SAVED_PRECISION


def mp(value: float) -> Any:
    """Return an exact ``mpmath`` copy of a double."""
    return mpmath.mpf(Fraction(value).numerator) / Fraction(value).denominator


def rel(actual: float, expected: Any) -> Any:
    """Return ``|actual - expected| / |expected|`` evaluated in ``mpmath``."""
    return abs(mp(actual) - expected) / abs(expected)


def triangular_spread(law: Triangular) -> Fraction:
    """Return ``a^2 + b^2 + c^2 - ab - ac - bc`` exactly (eighteen variances)."""
    a, c, b = Fraction(law.lower), Fraction(law.mode), Fraction(law.upper)
    return a * a + b * b + c * c - a * b - a * c - b * c


def pert_variance(law: PERT) -> Fraction:
    """Return ``(m - low)(high - m)/(lam + 3)`` exactly."""
    low, mode, high, lam = (Fraction(v) for v in (law.low, law.mode, law.high, law.lam))
    mean = (low + lam * mode + high) / (lam + 2)
    return (mean - low) * (high - mean) / (lam + 3)


def check_range(
    case: unittest.TestCase,
    law: Any,
    std: Any,
    variance: Any,
    tolerance: float,
    family: str,
) -> None:
    """Assert ``std`` and ``variance`` against exact values under the range rule."""
    if TINY < std < LARGEST:
        case.assertLessEqual(rel(law.std, std), tolerance)
    if variance > LARGEST:
        with case.assertRaises(OverflowError) as raised:
            _ = law.variance
        case.assertIn(family, str(raised.exception))
        case.assertIn("variance", str(raised.exception))
    elif variance < mp(TINY):
        case.assertLessEqual(abs(mp(law.variance) - variance), mp(TINY))
    else:
        case.assertLessEqual(rel(law.variance, variance), 2 * tolerance)


class TriangularMomentsTests(unittest.TestCase):
    """Triangular std, variance and skewness at widths from 1e-300 to 1e300."""

    def laws(self, scale: float) -> dict[str, Triangular]:
        """Return an interior, left-corner and right-corner law of one width."""
        return {
            "interior": Triangular(-scale, 0.5 * scale, 2.0 * scale),
            "asymmetric": Triangular(0.0, 0.3 * scale, scale),
            "mode at lower": Triangular(0.0, 0.0, scale),
            "mode at upper": Triangular(0.0, scale, scale),
        }

    def test_std_and_variance_match_the_exact_spread(self) -> None:
        """``std = sqrt(spread / 18)`` and ``variance = spread / 18``."""
        for scale in SCALES:
            for name, law in self.laws(scale).items():
                with self.subTest(scale=scale, law=name):
                    spread = triangular_spread(law)
                    variance = mpmath.mpf(spread.numerator) / (spread.denominator * 18)
                    check_range(
                        self,
                        law,
                        mpmath.sqrt(variance),
                        variance,
                        8 * EPS,
                        "Triangular",
                    )

    def test_skewness_does_not_depend_on_the_width(self) -> None:
        """The exact skewness of the unit-width law holds at every width."""
        for scale in SCALES:
            for name, law in self.laws(scale).items():
                a, c, b = (mp(v) for v in (law.lower, law.mode, law.upper))
                spread = a * a + b * b + c * c - a * b - a * c - b * c
                expected = (
                    mpmath.sqrt(2)
                    * (a + b - 2 * c)
                    * (2 * a - b - c)
                    * (a - 2 * b + c)
                    / (5 * spread ** mpmath.mpf("1.5"))
                )
                with self.subTest(scale=scale, law=name):
                    self.assertAlmostEqual(law.skewness, float(expected), delta=1e-13)
                    self.assertEqual(law.kurtosis, -0.6)

    def test_std_over_width_is_one_number_across_scales(self) -> None:
        """``std / width`` is the same at power-of-two widths (exact)."""
        reference = Triangular(0.0, 0.3, 1.0)
        for k in (-997, -500, -66, 66, 500, 997):
            scale = 2.0**k
            law = Triangular(0.0, 0.3 * scale, scale)
            with self.subTest(k=k):
                self.assertEqual(law.std, scale * reference.std)
                self.assertEqual(law.skewness, reference.skewness)


class PertMomentsTests(unittest.TestCase):
    """PERT std and variance at widths from 1e-300 to 1e300."""

    def test_std_and_variance_match_the_exact_beta_moments(self) -> None:
        """``variance = (m - low)(high - m)/(lam + 3)`` in rational arithmetic."""
        for scale in SCALES:
            for lam in (4.0, 2.0):
                law = PERT(-scale, 0.5 * scale, 2.0 * scale, lam)
                with self.subTest(scale=scale, lam=lam):
                    exact = pert_variance(law)
                    variance = mpmath.mpf(exact.numerator) / exact.denominator
                    check_range(
                        self, law, mpmath.sqrt(variance), variance, 8 * EPS, "PERT"
                    )

    def test_shape_moments_do_not_depend_on_the_width(self) -> None:
        """Skewness and excess kurtosis equal the unit-width values."""
        reference = PERT(-1.0, 0.5, 2.0)
        for scale in SCALES:
            law = PERT(-scale, 0.5 * scale, 2.0 * scale)
            with self.subTest(scale=scale):
                self.assertAlmostEqual(law.skewness, reference.skewness, delta=1e-12)
                self.assertAlmostEqual(law.kurtosis, reference.kurtosis, delta=1e-12)


class TruncatedNormalMomentsTests(unittest.TestCase):
    """Truncated normal std and variance with ``sigma`` far from one."""

    @staticmethod
    def exact_variance_in_sigma_squared(alpha: float, beta: float) -> Any:
        """Return ``1 + (a phi(a) - b phi(b))/Z - ((phi(a) - phi(b))/Z)^2``."""
        a, b = mpmath.mpf(alpha), mpmath.mpf(beta)

        def phi(x: Any) -> Any:
            return mpmath.exp(-x * x / 2) / mpmath.sqrt(2 * mpmath.pi)

        z = mpmath.ncdf(b) - mpmath.ncdf(a)
        shift = (phi(a) - phi(b)) / z
        return 1 + (a * phi(a) - b * phi(b)) / z - shift * shift

    def test_std_matches_the_textbook_formula_at_every_sigma(self) -> None:
        """Wide ``[-s, 2.5 s]`` and short ``[0, 0.3 s]`` truncations."""
        cases = ((-1.0, 2.5, 8 * EPS), (0.0, 0.3, 1e-12))
        for scale in SCALES:
            for alpha, beta, tolerance in cases:
                law = TruncatedNormal(0.0, scale, alpha * scale, beta * scale)
                with self.subTest(scale=scale, alpha=alpha, beta=beta):
                    ratio = self.exact_variance_in_sigma_squared(alpha, beta)
                    std = mp(scale) * mpmath.sqrt(ratio)
                    variance = mp(scale) ** 2 * ratio
                    check_range(self, law, std, variance, tolerance, "TruncatedNormal")

    def test_shape_moments_do_not_depend_on_sigma(self) -> None:
        """Skewness and excess kurtosis (default quadrature) are scale free."""
        reference = TruncatedNormal(0.0, 1.0, -1.0, 2.5)
        for scale in SCALES:
            law = TruncatedNormal(0.0, scale, -scale, 2.5 * scale)
            with self.subTest(scale=scale):
                self.assertAlmostEqual(law.skewness, reference.skewness, delta=1e-6)
                self.assertAlmostEqual(law.kurtosis, reference.kurtosis, delta=1e-6)


class UniformMomentsTests(unittest.TestCase):
    """Uniform std, variance, mean and shape moments at far scales."""

    def test_std_and_variance_match_the_exact_width(self) -> None:
        """``std = width / sqrt(12)``, ``variance = width^2 / 12``."""
        for scale in SCALES:
            for lower, upper in ((0.0, scale), (-scale, scale)):
                law = Uniform(lower, upper)
                width = mp(upper) - mp(lower)
                with self.subTest(scale=scale, lower=lower):
                    check_range(
                        self,
                        law,
                        width / mpmath.sqrt(12),
                        width * width / 12,
                        4 * EPS,
                        "Uniform",
                    )

    def test_shape_moments_do_not_depend_on_the_width(self) -> None:
        """Skewness 0 and excess kurtosis ``-6/5`` at every width."""
        for scale in SCALES:
            law = Uniform(-scale, scale)
            with self.subTest(scale=scale):
                self.assertAlmostEqual(law.skewness, 0.0, delta=1e-9)
                self.assertAlmostEqual(law.kurtosis, -1.2, delta=1e-9)

    def test_mean_of_endpoints_that_sum_beyond_the_range(self) -> None:
        """``(1e308 + 1.5e308)/2`` is ``1.25e308``, not ``inf``."""
        law = Uniform(1e308, 1.5e308)
        self.assertLessEqual(rel(law.mean, mpmath.mpf("1.25e308")), 2 * EPS)
        self.assertLessEqual(
            rel(law.std, (mp(1.5e308) - mp(1e308)) / mpmath.sqrt(12)), 4 * EPS
        )

    def test_std_when_the_width_itself_overflows(self) -> None:
        """``Uniform(-1.5e308, 1.5e308)`` has the std ``3e308/sqrt(12)``."""
        law = Uniform(-1.5e308, 1.5e308)
        self.assertLessEqual(rel(law.std, 2 * mp(1.5e308) / mpmath.sqrt(12)), 4 * EPS)


if __name__ == "__main__":
    unittest.main()
