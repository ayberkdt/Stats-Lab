"""Guard branches of the truncated law and its log-scale helpers.

Three kinds of expected value are used. Deep-tail masses of a truncated
standard normal law come from ``mpmath`` at 60 digits (the library works in
double precision with logarithms of the tails, so the comparison tolerance is
the 1e-12 that a log of magnitude 60 can carry). The window ``[-1, 1e-300]``
of a uniform law on ``[0, 1]`` is the uniform law on ``[0, 1e-300]``, so its
density is ``1e300`` and its distribution function is linear. The log-density
integral helper is checked against ``int_0^1 exp(-x^2 / 2) dx =
sqrt(pi / 2) erf(1 / sqrt 2)`` and against stand-in laws whose log density is
built to be non-finite, flat at minus infinity, discontinuous, or steep enough
to overflow, for which the helper documents a ``None`` result.

References:
    [REF-JKB-1994, Chapter 13], [REF-PIESSENS-QUADPACK-1983].

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import Cauchy, Normal, Truncated, Uniform
from uncertis.stats.distributions.derived.truncated import (
    _log_cdf_of,
    _log_density_integral,
    _log_sf_of,
)

try:
    import mpmath
except ImportError as error:  # the deep-tail references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error


class LogDensityLaw:
    """Stand-in law that has only a log density, given as a function."""

    def __init__(self, log_density):
        """Store the log density."""
        self._log_density = log_density

    def log_pdf(self, x: float) -> float:
        """Return the stored log density at ``x``."""
        return self._log_density(x)


class CdfOnlyLaw:
    """Stand-in law with constant distribution and survival values."""

    def cdf(self, x: float) -> float:
        """Return 1/4 for every point."""
        return 0.25


class CdfAndSfLaw(CdfOnlyLaw):
    """Stand-in law whose survival function is not ``1 - cdf``."""

    def sf(self, x: float) -> float:
        """Return 1/8 for every point."""
        return 0.125


class TruncatedBoundTests(unittest.TestCase):
    """Bounds and the density outside them."""

    def test_bounds_must_be_ordered_numbers(self) -> None:
        """A reversed interval or a NaN bound is refused."""
        for low, high in ((1.0, 0.0), (math.nan, 1.0), (0.0, math.nan)):
            with self.subTest(low=low, high=high):
                with self.assertRaisesRegex(ValueError, "lower < upper"):
                    Truncated(Normal(0.0, 1.0), low, high)

    def test_density_is_zero_outside_the_interval(self) -> None:
        """The log density is -inf and the density 0 outside ``[-1, 1]``."""
        law = Truncated(Normal(0.0, 1.0), -1.0, 1.0)
        self.assertEqual(law.log_pdf(2.0), -math.inf)
        self.assertEqual(law.pdf(2.0), 0.0)


class DeepTailWindowTests(unittest.TestCase):
    """A window far in the tail, where the masses are below ``1e-290``."""

    LOWER, UPPER = -38.0, -37.0

    @classmethod
    def setUpClass(cls) -> None:
        """Build the law once."""
        cls.law = Truncated(Normal(0.0, 1.0), cls.LOWER, cls.UPPER)

    def reference(self, x: float):
        """Return the exact conditional density, cdf and survival at ``x``."""
        with mpmath.workdps(60):
            z = mpmath.ncdf(self.UPPER) - mpmath.ncdf(self.LOWER)
            part = mpmath.ncdf(x) - mpmath.ncdf(self.LOWER)
            return (
                float(mpmath.npdf(x) / z),
                float(part / z),
                float(mpmath.log(part / z)),
                float(mpmath.log((z - part) / z)),
            )

    def test_density_log_cdf_and_log_sf_inside(self) -> None:
        """Density, log cdf and log sf match the 60-digit values.

        The retained mass 5.7e-300 is below the linear floor, so every value is
        formed in log space; the logs have magnitude up to 60, which bounds the
        relative accuracy of the exponentials at about 1e-13.
        """
        for x in (-37.9999999999, -37.5, -37.2):
            density, cdf, log_cdf, log_sf = self.reference(x)
            with self.subTest(x=x):
                self.assertAlmostEqual(self.law.pdf(x) / density, 1.0, delta=1e-12)
                self.assertAlmostEqual(self.law.cdf(x) / cdf, 1.0, delta=1e-12)
                self.assertAlmostEqual(self.law.log_cdf(x), log_cdf, delta=1e-12)
                self.assertAlmostEqual(self.law.log_sf(x), log_sf, delta=1e-12)

    def test_log_tails_at_and_beyond_the_bounds(self) -> None:
        """No mass lies below the lower bound or above the upper bound."""
        self.assertEqual(self.law.log_cdf(-39.0), -math.inf)
        self.assertEqual(self.law.log_sf(self.UPPER), -math.inf)
        self.assertEqual(self.law.log_sf(self.UPPER + 1.0), -math.inf)

    def test_deep_helpers_at_the_bounds(self) -> None:
        """The deep log helpers return the limits at and outside the bounds.

        The public ``log_cdf`` calls them only for values below the log-tail
        switch inside the interval, so the bound cases are checked directly.
        """
        self.assertEqual(self.law._log_cdf_deep(self.LOWER - 1.0, 0.0), -math.inf)
        self.assertEqual(self.law._log_cdf_deep(self.UPPER + 1.0, 1.0), 0.0)
        self.assertEqual(self.law._log_sf_deep(self.UPPER + 1.0, 0.0), -math.inf)
        self.assertEqual(self.law._log_sf_deep(self.LOWER - 1.0, 1.0), 0.0)


class DeepInteriorTests(unittest.TestCase):
    """Points whose truncated tail probability is below the log-tail switch."""

    def test_log_cdf_near_a_far_lower_bound(self) -> None:
        """For the window [-40, 1] the point -38 has F_T of about 3.4e-316.

        The reference is ``log((Phi(-38) - Phi(-40)) / (Phi(1) - Phi(-40)))`` at
        60 digits; the log has magnitude 726, so 1e-12 absolute is about ten
        units in the last place.
        """
        law = Truncated(Normal(0.0, 1.0), -40.0, 1.0)
        with mpmath.workdps(60):
            expected = float(
                mpmath.log(
                    (mpmath.ncdf(-38) - mpmath.ncdf(-40))
                    / (mpmath.ncdf(1) - mpmath.ncdf(-40))
                )
            )
        self.assertAlmostEqual(law.log_cdf(-38.0), expected, delta=1e-12)

    def test_log_sf_near_a_far_upper_bound(self) -> None:
        """For the window [-1, 40] the point 38 has S_T of about 3.4e-316."""
        law = Truncated(Normal(0.0, 1.0), -1.0, 40.0)
        with mpmath.workdps(60):
            expected = float(
                mpmath.log(
                    (mpmath.ncdf(-38) - mpmath.ncdf(-40))
                    / (mpmath.ncdf(40) - mpmath.ncdf(-1))
                )
            )
        self.assertAlmostEqual(law.log_sf(38.0), expected, delta=1e-12)

    def test_open_lower_end_in_the_far_tail(self) -> None:
        """The window (-inf, -38] has mass Phi(-38) = 2.9e-316 and no linear form.

        The density at -38.5 is ``phi(-38.5) / Phi(-38)`` and the distribution
        function ``Phi(-38.5) / Phi(-38)``; both are compared at 60 digits.
        """
        law = Truncated(Normal(0.0, 1.0), -math.inf, -38.0)
        with mpmath.workdps(60):
            mass = mpmath.ncdf(-38)
            density = float(mpmath.npdf(-38.5) / mass)
            cdf = float(mpmath.ncdf(-38.5) / mass)
        self.assertAlmostEqual(law.pdf(-38.5) / density, 1.0, delta=1e-12)
        self.assertAlmostEqual(law.cdf(-38.5) / cdf, 1.0, delta=1e-12)


class HeavyTailMomentTests(unittest.TestCase):
    """Moments of a truncated law whose base tail has no mean."""

    def test_half_cauchy_has_no_finite_variance(self) -> None:
        """The half-Cauchy law has an infinite mean, so no finite variance is given."""
        law = Truncated(Cauchy(0.0, 1.0), 0.0, math.inf)
        self.assertFalse(math.isfinite(law.mean))
        self.assertFalse(math.isfinite(law.variance))


class TinyWindowTests(unittest.TestCase):
    """The window ``[-1, 1e-300]`` of a uniform law on ``[0, 1]``."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the law once."""
        cls.law = Truncated(Uniform(0.0, 1.0), -1.0, 1e-300)

    def test_density_and_cdf_are_those_of_the_uniform_law_on_the_window(self) -> None:
        """Density 1e300 and F(5e-301) = 1/2.

        The density is ``exp(log f - log Z)`` with ``log Z = -690.8``; the
        rounding of that argument (about 1.1e-13) bounds the relative accuracy,
        so 1e-12 is the tolerance.
        """
        self.assertAlmostEqual(self.law.pdf(5e-301) / 1e300, 1.0, delta=1e-12)
        self.assertAlmostEqual(self.law.cdf(5e-301), 0.5, delta=1e-12)

    def test_no_mass_below_the_support_of_the_base_law(self) -> None:
        """The part of the window below 0 carries no probability."""
        self.assertEqual(self.law.cdf(-0.5), 0.0)
        self.assertEqual(self.law.sf(-0.5), 1.0)


class LogTailHelperTests(unittest.TestCase):
    """``_log_cdf_of`` and ``_log_sf_of`` at infinite points and fallbacks."""

    def test_infinite_points(self) -> None:
        """F(-inf) = 0, F(inf) = 1, S(inf) = 0 and S(-inf) = 1 in log scale."""
        law = Normal(0.0, 1.0)
        self.assertEqual(_log_cdf_of(law, -math.inf), -math.inf)
        self.assertEqual(_log_cdf_of(law, math.inf), 0.0)
        self.assertEqual(_log_sf_of(law, math.inf), -math.inf)
        self.assertEqual(_log_sf_of(law, -math.inf), 0.0)

    def test_laws_without_log_methods_use_the_logarithm_of_the_value(self) -> None:
        """With F = 1/4 and S = 1/8 the logs are log(1/4) and log(1/8)."""
        self.assertAlmostEqual(
            _log_cdf_of(CdfOnlyLaw(), 1.0), math.log(0.25), delta=1e-15
        )
        self.assertAlmostEqual(
            _log_sf_of(CdfAndSfLaw(), 1.0), math.log(0.125), delta=1e-15
        )
        self.assertAlmostEqual(
            _log_sf_of(CdfOnlyLaw(), 1.0), math.log(0.75), delta=1e-15
        )


class LogDensityIntegralTests(unittest.TestCase):
    """``_log_density_integral`` returns the log mass or ``None``."""

    def test_smooth_density(self) -> None:
        """The integral of exp(-x^2/2) over [0, 1] is sqrt(pi/2) erf(1/sqrt 2)."""
        law = LogDensityLaw(lambda x: -0.5 * x * x)
        value = _log_density_integral(law, 0.0, 1.0)
        expected = math.log(math.sqrt(math.pi / 2.0) * math.erf(1.0 / math.sqrt(2.0)))
        self.assertAlmostEqual(value, expected, delta=1e-12)

    def test_values_that_are_not_finite_give_none(self) -> None:
        """A NaN or +inf log density, or a density that is 0 everywhere, gives None."""
        cases = {
            "nan": lambda x: math.nan,
            "plus infinity": lambda x: math.inf,
            "zero density": lambda x: -math.inf,
        }
        for name, log_density in cases.items():
            with self.subTest(case=name):
                self.assertIsNone(
                    _log_density_integral(LogDensityLaw(log_density), 0.0, 1.0)
                )

    def test_discontinuous_density_does_not_settle(self) -> None:
        """A jump at 0.3 keeps a panel above the tolerance down to the depth limit."""
        law = LogDensityLaw(lambda x: 0.0 if x < 0.3 else -1.0)
        self.assertIsNone(_log_density_integral(law, 0.0, 1.0))

    def test_non_finite_value_in_a_refined_half_gives_none(self) -> None:
        """Smooth but steep on the left, +inf on the right: the refinement fails.

        exp(30 x) is not integrated to 1e-13 by one panel, so the interval is
        halved; the right half contains the infinite density.
        """
        law = LogDensityLaw(lambda x: 30.0 * x if x < 0.8 else math.inf)
        self.assertIsNone(_log_density_integral(law, 0.0, 1.0))

    def test_needle_between_the_nodes_gives_none(self) -> None:
        """A density that is positive only at the first node has no resolvable mass.

        The first panel sees the needle at its centre 0.5 and is refined; the
        refined panels have no node inside the needle, find a zero density and
        accept it, so no positive total exists.
        """
        law = LogDensityLaw(lambda x: 0.0 if abs(x - 0.5) < 1e-6 else -1000.0)
        self.assertIsNone(_log_density_integral(law, 0.0, 1.0))

    def test_density_far_above_the_first_panel_overflows_to_none(self) -> None:
        """A bump 800 above the first panel's largest value cannot be scaled.

        On [0, 1] the first panel sees exp(30 x) only (the bump lies between its
        nodes), needs refinement, and a refined node inside (0.935, 0.97) is
        800 above the scale, where the exponential overflows.
        """

        def log_density(x: float) -> float:
            """Return 30 x, plus 800 inside the bump."""
            return 30.0 * x + (800.0 if 0.935 < x < 0.97 else 0.0)

        self.assertIsNone(_log_density_integral(LogDensityLaw(log_density), 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
