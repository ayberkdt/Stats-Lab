"""The triangular law is equivariant under a positive scale and a shift.

``Triangular(a, c, b)`` has the density ``2 (x - a) / ((b - a)(c - a))`` left
of the mode and ``2 (b - x) / ((b - a)(b - c))`` right of it, the
distribution function ``(x - a)^2 / ((b - a)(c - a))`` left of the mode and
``1 - (b - x)^2 / ((b - a)(b - c))`` right of it, and the quantile
``a + sqrt(p (b - a)(c - a))`` for ``p <= (c - a)/(b - a)``, else
``b - sqrt((1 - p)(b - a)(b - c))``. Written with the product of two widths,
the formulas underflow or overflow although every value of the law is an
ordinary double; written with the ratios ``(x - a)/(b - a)`` first they stay
in range.

The expected values come from those formulas evaluated in exact rational
arithmetic (``fractions.Fraction``) on the double-precision parameters, and
the quantile from ``mpmath`` at 40 digits. The scale relation is checked
against the law at scale one with power-of-two scales, for which every step
of the ratio form is exact. ``PERT`` and ``Uniform`` are held to the same
relation so that they stay clean.

References:
    [REF-KOTZ-VANDORP-2004, Chapter 1], [REF-JKB-1995, Chapter 26].

"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

import mpmath

from uncertis.stats.distributions import PERT, Triangular, Uniform

EPS = sys.float_info.epsilon
POWERS = (-997, -830, -664, -531, -500, -332, -66, 0, 66, 332, 500, 531, 664, 830, 997)
DECIMAL_SCALES = (1e-300, 1e-200, 1e-100, 1e-10, 1.0, 1e10, 1e100, 1e200, 1e300)
FRACTIONS = (0.05, 0.25, 0.5, 0.75, 0.95)
PROBABILITIES = (0.01, 0.05, 0.3, 0.5, 0.8, 0.99)
_SAVED_PRECISION = mpmath.mp.dps


def setUpModule() -> None:
    """Evaluate the expected quantiles with 40 significant digits."""
    mpmath.mp.dps = 40


def tearDownModule() -> None:
    """Restore the precision that was active before the module ran."""
    mpmath.mp.dps = _SAVED_PRECISION


def exact_cdf(law: Triangular, x: float) -> Fraction:
    """Return the triangular distribution function in exact arithmetic."""
    a, c, b = Fraction(law.lower), Fraction(law.mode), Fraction(law.upper)
    point = Fraction(x)
    if point <= a:
        return Fraction(0)
    if point >= b:
        return Fraction(1)
    if point <= c:
        return (point - a) ** 2 / ((b - a) * (c - a))
    return 1 - (b - point) ** 2 / ((b - a) * (b - c))


def exact_sf(law: Triangular, x: float) -> Fraction:
    """Return the survival function ``1 - F`` in exact arithmetic."""
    return 1 - exact_cdf(law, x)


def exact_pdf(law: Triangular, x: float) -> Fraction:
    """Return the triangular density in exact arithmetic."""
    a, c, b = Fraction(law.lower), Fraction(law.mode), Fraction(law.upper)
    point = Fraction(x)
    if point < a or point > b:
        return Fraction(0)
    if point <= c and c > a:
        return 2 * (point - a) / ((b - a) * (c - a))
    return 2 * (b - point) / ((b - a) * (b - c))


def exact_quantile(law: Triangular, p: float) -> mpmath.mpf:
    """Return the triangular quantile from the closed form at 40 digits."""
    a, c, b = (
        mpmath.mpf(Fraction(v).numerator) / Fraction(v).denominator
        for v in (law.lower, law.mode, law.upper)
    )
    prob = mpmath.mpf(p)
    if prob <= (c - a) / (b - a):
        return a + mpmath.sqrt(prob * (b - a) * (c - a))
    return b - mpmath.sqrt((1 - prob) * (b - a) * (b - c))


def relative(actual: float, expected: Fraction) -> float:
    """Return ``|actual - expected| / |expected|`` for a nonzero expectation."""
    return float(abs(Fraction(actual) - expected) / abs(expected))


def corner_laws(scale: float) -> dict[str, Triangular]:
    """Return an interior, a left-corner and a right-corner law of one width."""
    return {
        "interior": Triangular(-scale, 0.5 * scale, 2.0 * scale),
        "mode at lower": Triangular(0.0, 0.0, scale),
        "mode at upper": Triangular(0.0, scale, scale),
        "mode interior asymmetric": Triangular(0.0, 0.3 * scale, scale),
    }


class TriangularAgainstExactFormulasTests(unittest.TestCase):
    """Every function equals its closed form at widths from 1e-300 to 1e300."""

    def test_cdf_sf_pdf_match_exact_rationals(self) -> None:
        """``cdf``, ``sf`` and ``pdf`` agree with the rational closed forms."""
        for scale in DECIMAL_SCALES:
            for name, law in corner_laws(scale).items():
                width = law.upper - law.lower
                for t in FRACTIONS:
                    x = law.lower + t * width
                    with self.subTest(scale=scale, law=name, t=t):
                        cdf, sf, pdf = (
                            exact_cdf(law, x),
                            exact_sf(law, x),
                            exact_pdf(law, x),
                        )
                        self.assertLessEqual(relative(law.cdf(x), cdf), 8 * EPS)
                        self.assertLessEqual(relative(law.sf(x), sf), 8 * EPS)
                        self.assertLessEqual(relative(law.pdf(x), pdf), 8 * EPS)

    def test_log_functions_match_exact_rationals(self) -> None:
        """``log_pdf``, ``log_cdf`` and ``log_sf`` are the logs of the exact values."""
        for scale in DECIMAL_SCALES:
            for name, law in corner_laws(scale).items():
                width = law.upper - law.lower
                for t in FRACTIONS:
                    x = law.lower + t * width
                    with self.subTest(scale=scale, law=name, t=t):
                        for actual, exact in (
                            (law.log_pdf(x), exact_pdf(law, x)),
                            (law.log_cdf(x), exact_cdf(law, x)),
                            (law.log_sf(x), exact_sf(law, x)),
                        ):
                            expected = float(
                                mpmath.log(
                                    mpmath.mpf(exact.numerator) / exact.denominator
                                )
                            )
                            self.assertAlmostEqual(
                                actual, expected, delta=1e-12 * max(1.0, abs(expected))
                            )

    def test_quantile_matches_the_closed_form_relative_to_the_width(self) -> None:
        """``quantile`` and ``isf`` stay inside the support and match the formula."""
        for scale in DECIMAL_SCALES:
            for name, law in corner_laws(scale).items():
                width = mpmath.mpf(law.upper) - mpmath.mpf(law.lower)
                for p in PROBABILITIES:
                    with self.subTest(scale=scale, law=name, p=p):
                        expected = exact_quantile(law, p)
                        actual = law.quantile(p)
                        self.assertGreaterEqual(actual, law.lower)
                        self.assertLessEqual(actual, law.upper)
                        self.assertLessEqual(
                            abs(mpmath.mpf(actual) - expected) / width, 8 * EPS
                        )
                        self.assertLessEqual(
                            abs(mpmath.mpf(law.isf(1.0 - p)) - exact_quantile(law, p))
                            / width,
                            1e-12,
                        )

    def test_median_mean_and_mode_are_in_scale(self) -> None:
        """Median, mean and mode are the exact values times the width."""
        for scale in DECIMAL_SCALES:
            law = Triangular(0.0, 0.3 * scale, scale)
            with self.subTest(scale=scale):
                self.assertEqual(law.mode, 0.3 * scale)
                self.assertLessEqual(
                    relative(
                        law.mean,
                        (Fraction(law.lower) + Fraction(law.mode) + Fraction(law.upper))
                        / 3,
                    ),
                    4 * EPS,
                )
                half = exact_quantile(law, 0.5)
                self.assertLessEqual(
                    abs(mpmath.mpf(law.median) - half) / mpmath.mpf(scale), 8 * EPS
                )


class TriangularScaleRelationTests(unittest.TestCase):
    """Doubling the scale 2^k times changes nothing but the unit."""

    POINTS = (-0.75, -0.5, 0.25, 0.5, 1.0, 1.25, 1.5, 1.75, 3.0)

    def test_power_of_two_scales_relate_exactly(self) -> None:
        """``F_s(s x) = F_1(x)``, ``Q_s(p) = s Q_1(p)``, ``s f_s(s x) = f_1(x)``."""
        reference = Triangular(-1.0, 0.5, 2.0)
        for k in POWERS:
            scale = 2.0**k
            law = Triangular(-scale, 0.5 * scale, 2.0 * scale)
            for x in self.POINTS:
                with self.subTest(k=k, x=x):
                    self.assertEqual(law.cdf(scale * x), reference.cdf(x))
                    self.assertEqual(law.sf(scale * x), reference.sf(x))
                    self.assertEqual(law.pdf(scale * x) * scale, reference.pdf(x))
            for p in PROBABILITIES:
                with self.subTest(k=k, p=p):
                    self.assertEqual(law.quantile(p), scale * reference.quantile(p))
                    self.assertEqual(law.isf(p), scale * reference.isf(p))
            with self.subTest(k=k, what="median and mean"):
                self.assertEqual(law.median, scale * reference.median)
                self.assertEqual(law.mean, scale * reference.mean)
                self.assertEqual(law.mode, scale * reference.mode)

    def test_logs_relate_at_power_of_two_scales(self) -> None:
        """``log f_s(s x) = log f_1(x) - log s``; cdf logs are unchanged."""
        reference = Triangular(-1.0, 0.5, 2.0)
        for k in POWERS:
            scale = 2.0**k
            law = Triangular(-scale, 0.5 * scale, 2.0 * scale)
            for x in (-0.5, 0.25, 1.5):
                with self.subTest(k=k, x=x):
                    self.assertAlmostEqual(
                        law.log_pdf(scale * x),
                        reference.log_pdf(x) - k * math.log(2.0),
                        delta=1e-12 * max(1.0, abs(k)),
                    )
                    self.assertAlmostEqual(
                        law.log_cdf(scale * x), reference.log_cdf(x), delta=1e-12
                    )
                    self.assertAlmostEqual(
                        law.log_sf(scale * x), reference.log_sf(x), delta=1e-12
                    )

    def test_a_shift_commutes_with_the_scale(self) -> None:
        """Shifting by seven widths of the law keeps the exact relation."""
        reference = Triangular(6.0, 7.5, 9.0)
        for k in POWERS:
            scale = 2.0**k
            law = Triangular(6.0 * scale, 7.5 * scale, 9.0 * scale)
            for x in (6.5, 7.5, 8.0, 8.75):
                with self.subTest(k=k, x=x):
                    self.assertEqual(law.cdf(scale * x), reference.cdf(x))
                    self.assertEqual(law.pdf(scale * x) * scale, reference.pdf(x))
            for p in PROBABILITIES:
                with self.subTest(k=k, p=p):
                    self.assertEqual(law.quantile(p), scale * reference.quantile(p))

    def test_ordinary_widths_give_the_textbook_values(self) -> None:
        """At unit scale ``Triangular(0, 1, 4)`` has the hand-derived values."""
        law = Triangular(0.0, 1.0, 4.0)
        self.assertAlmostEqual(law.cdf(1.0), 0.25, delta=4 * EPS)
        self.assertAlmostEqual(law.cdf(2.5), 1.0 - 2.25 / 12.0, delta=4 * EPS)
        self.assertAlmostEqual(law.pdf(0.5), 0.25, delta=4 * EPS)
        self.assertAlmostEqual(law.pdf(1.0), 0.5, delta=4 * EPS)
        self.assertAlmostEqual(law.quantile(0.25), 1.0, delta=8 * EPS)
        self.assertAlmostEqual(
            law.quantile(0.75), 4.0 - math.sqrt(0.25 * 4.0 * 3.0), delta=8 * EPS
        )


class NeighbourFamiliesStayCleanTests(unittest.TestCase):
    """PERT and Uniform keep the scale relation at the same scales."""

    def test_uniform_and_pert_relate_to_the_unit_scale(self) -> None:
        """``F_s(s x)``, ``Q_s(p)`` and ``s f_s(s x)`` equal the unit-scale values."""
        pairs = (
            (Uniform(-1.0, 2.0), lambda s: Uniform(-s, 2.0 * s)),
            (PERT(-1.0, 0.5, 2.0), lambda s: PERT(-s, 0.5 * s, 2.0 * s)),
        )
        for reference, make in pairs:
            for k in POWERS:
                scale = 2.0**k
                law = make(scale)
                for x in (-0.5, 0.25, 1.5):
                    with self.subTest(law=type(law).__name__, k=k, x=x):
                        self.assertAlmostEqual(
                            law.cdf(scale * x) / reference.cdf(x), 1.0, delta=1e-9
                        )
                        self.assertAlmostEqual(
                            law.pdf(scale * x) * scale / reference.pdf(x),
                            1.0,
                            delta=1e-9,
                        )
                for p in (0.05, 0.5, 0.99):
                    with self.subTest(law=type(law).__name__, k=k, p=p):
                        self.assertAlmostEqual(
                            law.quantile(p) / (scale * reference.quantile(p)),
                            1.0,
                            delta=1e-9,
                        )


if __name__ == "__main__":
    unittest.main()
