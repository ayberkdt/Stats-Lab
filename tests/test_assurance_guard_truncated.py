"""Truncated laws on tiny and deep-tail windows keep their mass and quantiles.

A window is refused only when its probability mass is zero (or below what the
base law can report in log space); otherwise the law is built from the log
mass. The reference values come from ``mpmath`` at several hundred digits, so
that the difference of two distribution values that agree in the first 300
digits is still formed exactly:

* the truncated distribution function is ``(F(x) - F(lo)) / (F(hi) - F(lo))``
  with the base ``F`` of the standard normal law (``mpmath.ncdf``) or of the
  unit exponential law (``1 - exp(-x)``);
* a quantile is checked by the round trip through that reference function:
  ``F_T(Q_T(p))`` must equal ``p``;
* the mean and variance of a window whose density is flat to first order are
  those of a uniform law: ``(lo + hi) / 2`` and ``(hi - lo)**2 / 12``.

Stated accuracy: the log-space mass of a window and the probabilities built
from it carry the rounding of logarithms of size up to 700, about ``1e-13``
relative, so every comparison uses ``1e-9`` relative to the probability and the
quantile to ``1e-9`` of the window; the moments of the flat windows ``1e-8``
relative. Where a window sits far from zero its location limits the quantile to
the spacing of the doubles there, which the tests keep out of their tolerance
by placing such windows wide enough.

References:
    [REF-JKB-1994, Chapter 13], [EQ-DIST-TRUNC-001], [EQ-DIST-BASE-006].

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import Exponential, Normal, Truncated, Uniform

try:
    import mpmath
except ImportError as error:  # the references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

TOLERANCE = 1e-9
_SAVED_PRECISION = mpmath.mp.dps


def setUpModule() -> None:
    """Use 450 digits so that windows of width ``1e-300`` are resolved."""
    mpmath.mp.dps = 450


def tearDownModule() -> None:
    """Restore the precision of ``mpmath``."""
    mpmath.mp.dps = _SAVED_PRECISION


def normal_cdf(x: float) -> object:
    """Return the standard normal distribution function at 450 digits."""
    if x == math.inf:
        return mpmath.mpf(1)
    if x == -math.inf:
        return mpmath.mpf(0)
    return mpmath.ncdf(mpmath.mpf(x))


def exponential_cdf(x: float) -> object:
    """Return the unit exponential distribution function at 450 digits."""
    if x == math.inf:
        return mpmath.mpf(1)
    if x <= 0.0:
        return mpmath.mpf(0)
    return 1 - mpmath.exp(-mpmath.mpf(x))


def reference_probability(base_cdf, lower: float, upper: float, x: float) -> object:
    """Return ``F_T(x)`` of the window ``[lower, upper]`` at 450 digits."""
    low = base_cdf(lower)
    return (base_cdf(x) - low) / (base_cdf(upper) - low)


NORMAL_WINDOWS = (
    (-1e-300, 1e-300),
    (0.0, 1e-17),
    (0.0, 1e-15),
    (-1e-15, 1e-15),
    (40.0, 41.0),
    (38.5, math.inf),
    (37.0, 38.0),
    (-5.0, 5.0),
)
"""Tiny, deep-tail and ordinary windows of the standard normal law."""


def inner_points(lower: float, upper: float) -> list[float]:
    """Return three points of the window, also for a half-infinite one."""
    if upper == math.inf:
        return [lower + step for step in (0.005, 0.02, 0.08)]
    return [lower + f * (upper - lower) for f in (0.1, 0.5, 0.9)]


class TinyAndDeepWindowTests(unittest.TestCase):
    """The windows named in the findings are built and agree with ``mpmath``."""

    def build(self, base, base_cdf, lower: float, upper: float) -> Truncated:
        """Build the law; a refusal here is the defect under test."""
        try:
            return Truncated(base, lower, upper)
        except ValueError as error:
            self.fail(f"window ({lower}, {upper}) refused: {error}")

    def check_window(self, base, base_cdf, base_pdf, lower, upper) -> None:
        """Compare cdf, sf, pdf, quantile and isf at three points."""
        law = self.build(base, base_cdf, lower, upper)
        for x in inner_points(lower, upper):
            reference = reference_probability(base_cdf, lower, upper, x)
            complement = 1 - reference
            expected_pdf = base_pdf(x) / (base_cdf(upper) - base_cdf(lower))
            with self.subTest(window=(lower, upper), x=x):
                self.assertAlmostEqual(
                    law.cdf(x) / float(reference), 1.0, delta=TOLERANCE
                )
                self.assertAlmostEqual(
                    law.sf(x) / float(complement), 1.0, delta=TOLERANCE
                )
                self.assertAlmostEqual(
                    law.pdf(x) / float(expected_pdf), 1.0, delta=TOLERANCE
                )
        for p in (1e-3, 0.1, 0.5, 0.9):
            point = law.quantile(p)
            round_trip = float(reference_probability(base_cdf, lower, upper, point))
            with self.subTest(window=(lower, upper), quantile=p):
                self.assertTrue(lower <= point <= upper)
                self.assertAlmostEqual(round_trip / p, 1.0, delta=TOLERANCE)
            point = law.isf(p)
            survival = float(1 - reference_probability(base_cdf, lower, upper, point))
            with self.subTest(window=(lower, upper), isf=p):
                self.assertTrue(lower <= point <= upper)
                self.assertAlmostEqual(survival / p, 1.0, delta=TOLERANCE)

    def test_normal_windows(self) -> None:
        """Every window of the sweep is accepted and matches the reference."""
        for lower, upper in NORMAL_WINDOWS:
            with self.subTest(window=(lower, upper)):
                self.check_window(
                    Normal(0.0, 1.0),
                    normal_cdf,
                    lambda x: mpmath.npdf(mpmath.mpf(x)),
                    lower,
                    upper,
                )

    def test_mirrored_deep_lower_tail(self) -> None:
        """The deep lower tail ``(-inf, -40)`` is the mirror of ``(40, inf)``."""
        law = Truncated(Normal(0.0, 1.0), -math.inf, -40.0)
        mirror = Truncated(Normal(0.0, 1.0), 40.0, math.inf)
        for x in (-40.005, -40.02, -40.08):
            with self.subTest(x=x):
                self.assertAlmostEqual(law.cdf(x) / mirror.sf(-x), 1.0, delta=TOLERANCE)
                self.assertAlmostEqual(
                    law.pdf(x) / mirror.pdf(-x), 1.0, delta=TOLERANCE
                )
        for p in (0.1, 0.5, 0.9):
            with self.subTest(p=p):
                self.assertAlmostEqual(
                    law.quantile(p) / -mirror.isf(p), 1.0, delta=TOLERANCE
                )

    def test_exponential_deep_window(self) -> None:
        """``Exponential(1)`` on ``[800, 810]`` has no representable tail."""
        self.check_window(
            Exponential(1.0),
            exponential_cdf,
            lambda x: mpmath.exp(-mpmath.mpf(x)),
            800.0,
            810.0,
        )

    def test_exponential_half_line_beyond_800(self) -> None:
        """The memoryless law: ``X - 800`` given ``X > 800`` is exponential."""
        law = Truncated(Exponential(1.0), 800.0, math.inf)
        for p in (0.1, 0.5, 0.9):
            with self.subTest(p=p):
                self.assertAlmostEqual(
                    (law.quantile(p) - 800.0) / -math.log1p(-p), 1.0, delta=1e-6
                )

    def test_zero_mass_windows_are_still_refused(self) -> None:
        """A window outside the support carries no probability at all."""
        with self.assertRaisesRegex(ValueError, "zero probability"):
            Truncated(Uniform(0.0, 1.0), 2.0, 3.0)
        with self.assertRaisesRegex(ValueError, "zero probability"):
            Truncated(Uniform(0.0, 1.0), -3.0, -2.0)

    def test_ordinary_windows_keep_their_values(self) -> None:
        """A window of ordinary mass is the textbook truncated normal law."""
        law = Truncated(Normal(0.0, 1.0), -1.0, 2.0)
        mass = float(normal_cdf(2.0) - normal_cdf(-1.0))
        self.assertAlmostEqual(
            law.cdf(0.0), float(normal_cdf(0.0) - normal_cdf(-1.0)) / mass, places=14
        )


class HalfLineDeepTailScaleTests(unittest.TestCase):
    """A deep-tail half line is inverted alike at every scale of the base law.

    ``Normal(0, s)`` beyond ``38.5 s`` is the same law for every ``s`` up to
    the unit of length, so its quantiles divided by ``s`` are one set of
    numbers. The references are the standard normal distribution function at
    450 digits and the inverse Mills ratio ``phi(a) / S(a)`` for the mean.
    """

    SCALES = (1e-200, 1e-100, 1e-40, 1e-20, 1e-10, 1e-5, 1.0, 1e5, 1e10, 1e100)
    PROBABILITIES = (0.1, 0.5, 0.9)
    CUT = 38.5

    def test_upper_half_line(self) -> None:
        """``F_T(Q_T(p)) = p`` and ``S_T(isf(q)) = q`` beyond ``38.5 s``."""
        tail = 1 - normal_cdf(self.CUT)
        for scale in self.SCALES:
            law = Truncated(Normal(0.0, scale), self.CUT * scale, math.inf)
            for p in self.PROBABILITIES:
                with self.subTest(scale=scale, probability=p):
                    bound = TOLERANCE * min(p, 1 - p)
                    x = law.quantile(p)
                    reference = 1 - (1 - normal_cdf(x / scale)) / tail
                    self.assertLess(abs(reference - p), bound)
                    y = law.isf(p)
                    reference = (1 - normal_cdf(y / scale)) / tail
                    self.assertLess(abs(reference - p), bound)

    def test_lower_half_line(self) -> None:
        """``F_T(Q_T(p)) = p`` and ``S_T(isf(q)) = q`` below ``-38.5 s``."""
        tail = normal_cdf(-self.CUT)
        for scale in self.SCALES:
            law = Truncated(Normal(0.0, scale), -math.inf, -self.CUT * scale)
            for p in self.PROBABILITIES:
                with self.subTest(scale=scale, probability=p):
                    bound = TOLERANCE * min(p, 1 - p)
                    x = law.quantile(p)
                    reference = normal_cdf(x / scale) / tail
                    self.assertLess(abs(reference - p), bound)
                    y = law.isf(p)
                    reference = 1 - normal_cdf(y / scale) / tail
                    self.assertLess(abs(reference - p), bound)

    def test_upper_half_line_that_starts_at_zero(self) -> None:
        """``Normal(-38.5 s, s)`` above 0: the bound itself gives no length."""
        tail = 1 - normal_cdf(self.CUT)
        for scale in self.SCALES:
            law = Truncated(Normal(-self.CUT * scale, scale), 0.0, math.inf)
            for p in self.PROBABILITIES:
                with self.subTest(scale=scale, probability=p):
                    bound = TOLERANCE * min(p, 1 - p)
                    x = law.quantile(p)
                    reference = 1 - (1 - normal_cdf(x / scale + self.CUT)) / tail
                    self.assertLess(abs(reference - p), bound)
                    y = law.isf(p)
                    reference = (1 - normal_cdf(y / scale + self.CUT)) / tail
                    self.assertLess(abs(reference - p), bound)

    def test_lower_half_line_that_ends_at_zero(self) -> None:
        """``Normal(38.5 s, s)`` below 0: the bound itself gives no length."""
        tail = normal_cdf(-self.CUT)
        for scale in self.SCALES:
            law = Truncated(Normal(self.CUT * scale, scale), -math.inf, 0.0)
            for p in self.PROBABILITIES:
                with self.subTest(scale=scale, probability=p):
                    bound = TOLERANCE * min(p, 1 - p)
                    x = law.quantile(p)
                    reference = normal_cdf(x / scale - self.CUT) / tail
                    self.assertLess(abs(reference - p), bound)
                    y = law.isf(p)
                    reference = 1 - normal_cdf(y / scale - self.CUT) / tail
                    self.assertLess(abs(reference - p), bound)

    def test_mean_of_both_half_lines(self) -> None:
        """The mean is ``-/+ s phi(38.5) / S(38.5)`` at every scale."""
        cut = mpmath.mpf(self.CUT)
        mills = float(mpmath.npdf(cut) / (1 - mpmath.ncdf(cut)))
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                upper = Truncated(Normal(0.0, scale), self.CUT * scale, math.inf)
                lower = Truncated(Normal(0.0, scale), -math.inf, -self.CUT * scale)
                self.assertAlmostEqual(upper.mean / scale, mills, delta=1e-7 * mills)
                self.assertAlmostEqual(lower.mean / scale, -mills, delta=1e-7 * mills)


class TinyWindowQuantileTests(unittest.TestCase):
    """The quantile and moments of a window with a flat density."""

    def test_quantile_median_of_a_flat_window(self) -> None:
        """``Normal(0, 1)`` on ``[0, 1e-15]``: the median is ``5e-16``."""
        law = Truncated(Normal(0.0, 1.0), 0.0, 1e-15)
        self.assertAlmostEqual(law.quantile(0.5) / 5e-16, 1.0, delta=TOLERANCE)

    def test_quantiles_across_the_window_and_scales(self) -> None:
        """Quantiles of flat windows of several widths and positions."""
        for lower, width in ((0.0, 1e-15), (0.0, 1e-100), (1.0, 1e-9), (-3.0, 1e-8)):
            law = Truncated(Normal(0.0, 1.0), lower, lower + width)
            for p in (0.1, 0.25, 0.5, 0.75, 0.9):
                with self.subTest(lower=lower, width=width, p=p):
                    expected = lower + p * width
                    self.assertAlmostEqual(
                        (law.quantile(p) - lower) / (expected - lower),
                        1.0,
                        delta=1e-6,
                    )

    def test_mean_and_variance_of_a_flat_window(self) -> None:
        """Mean ``5e-16`` and variance ``(1e-15)**2 / 12`` of ``[0, 1e-15]``."""
        law = Truncated(Normal(0.0, 1.0), 0.0, 1e-15)
        self.assertAlmostEqual(law.mean / 5e-16, 1.0, delta=1e-8)
        self.assertAlmostEqual(law.variance / (1e-30 / 12.0), 1.0, delta=1e-8)

    def test_moments_at_smaller_widths(self) -> None:
        """The mean and variance scale with the window down to ``1e-100``."""
        for width in (1e-9, 1e-30, 1e-100):
            law = Truncated(Normal(0.0, 1.0), 0.0, width)
            with self.subTest(width=width):
                self.assertAlmostEqual(law.mean / (0.5 * width), 1.0, delta=1e-8)
                self.assertAlmostEqual(
                    law.variance / (width * width / 12.0), 1.0, delta=1e-8
                )

    def test_small_probabilities_resolve_the_lower_end(self) -> None:
        """``Q(p)`` of ``[0, 1e-15]`` is ``p * 1e-15`` down to ``p = 1e-12``."""
        law = Truncated(Normal(0.0, 1.0), 0.0, 1e-15)
        for p in (1e-3, 1e-6, 1e-9, 1e-12):
            with self.subTest(p=p):
                self.assertAlmostEqual(law.quantile(p) / (p * 1e-15), 1.0, delta=1e-8)
                self.assertAlmostEqual(
                    (1e-15 - law.isf(p)) / (p * 1e-15), 1.0, delta=1e-3
                )

    def test_uniform_window_distribution_function(self) -> None:
        """``Uniform(0, 1)`` on ``[-1, 1e-300]`` is uniform on ``[0, 1e-300]``."""
        law = Truncated(Uniform(0.0, 1.0), -1.0, 1e-300)
        for fraction in (0.1, 0.5, 0.9):
            with self.subTest(fraction=fraction):
                self.assertAlmostEqual(
                    law.cdf(fraction * 1e-300), fraction, delta=1e-12
                )
                self.assertAlmostEqual(
                    law.quantile(fraction) / (fraction * 1e-300), 1.0, delta=1e-9
                )

    def test_ordinary_quantiles_are_unchanged(self) -> None:
        """A window of ordinary size still inverts the textbook formula."""
        law = Truncated(Normal(0.0, 1.0), -1.0, 2.0)
        low = normal_cdf(-1.0)
        mass = normal_cdf(2.0) - low
        for p in (0.1, 0.5, 0.9):
            with self.subTest(p=p):
                expected = float(
                    mpmath.erfinv(2 * (low + p * mass) - 1) * mpmath.sqrt(2)
                )
                self.assertAlmostEqual(law.quantile(p), expected, places=12)


if __name__ == "__main__":
    unittest.main()
