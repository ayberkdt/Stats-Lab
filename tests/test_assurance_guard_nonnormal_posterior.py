"""Non-normal location posteriors on narrow scale priors and at extreme scales.

The expected values do not come from the code under test:

* For a Student ``t`` error law the marginal density of the location is
  ``p(mu) = int pi(sigma) sigma^(1 - n) prod_i f((x_i - mu) / sigma) d log sigma``
  with ``f`` the ``t`` density; the tests integrate it by composite Simpson
  rules written here (in ``log sigma`` over the prior support and in
  ``mu = c + s sinh(w)`` over the line) and divide by the same integral over
  the line.
* For a rectangular error law with a uniform prior ``1 / (up - lo)`` on the
  half-width ``a`` and ``n = 2`` readings with half-range ``R``, the density is
  proportional to ``G(max(lo, R + |mu - c|))`` with
  ``G(r) = 1 / r - 1 / up``, whose integral over ``|mu - c|`` is elementary;
  the cumulative distribution function is written out in
  :func:`rectangular_uniform_cdf`.
* Scale invariance: readings and scale multiplied by ``s`` give the
  distribution function of the unit problem at the point divided by ``s``.

The Simpson rules are checked against the cases that already worked
(a prior support of width 1 and 10) before they are used for the narrow ones.

References:
    [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071], [EQ-MEAS-GUM-072].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence

from uncertis.uq.bayesian.nonnormal import (
    laplace_errors,
    location_posterior,
    rectangular_posterior,
    student_t_errors,
)
from uncertis.uq.bayesian.scale_priors import log_uniform_prior, uniform_prior

DF = 3.0


def t_density(z: float, df: float = DF) -> float:
    """Return the standard Student ``t`` density at ``z``.

    Args:
        z: Standardized error.
        df: Degrees of freedom.

    Returns:
        The density.

    References:
        [EQ-MEAS-GUM-070]. The ``t`` density written out.

    """
    constant = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df)
    constant -= 0.5 * math.log(df * math.pi)
    return math.exp(constant - 0.5 * (df + 1.0) * math.log1p(z * z / df))


def simpson(f: Callable[[float], float], a: float, b: float, cells: int) -> float:
    """Return the composite Simpson integral of ``f`` over ``[a, b]``.

    Args:
        f: Integrand.
        a: Lower end.
        b: Upper end.
        cells: Even number of cells.

    Returns:
        The integral.

    References:
        [EQ-MEAS-GUM-070]. Textbook rule, no library code involved.

    """
    h = (b - a) / cells
    total = f(a) + f(b)
    for k in range(1, cells):
        total += (4.0 if k % 2 else 2.0) * f(a + k * h)
    return total * h / 3.0


def reference_cdf(
    readings: Sequence[float],
    sigma_range: tuple[float, float],
    sigma_weight: Callable[[float], float],
    points: Sequence[float],
    width: float,
    sigma_cells: int = 120,
    mu_cells: int = 32,
) -> list[float]:
    """Integrate the marginal posterior of the location numerically.

    Args:
        readings: The readings.
        sigma_range: Range of ``sigma`` of the integral.
        sigma_weight: Prior density of ``sigma`` up to a constant.
        points: Locations at which the distribution function is wanted.
        width: Scale of the grid ``mu = median + width sinh(w)``.
        sigma_cells: Simpson cells in ``log sigma``.
        mu_cells: Simpson cells of each piece of the ``w`` range at least,
            the range being cut at the readings, at the points and at
            ``+-1, 2, 4, 8, 16``: the density has a cusp at every reading, so
            no cell may straddle one.

    Returns:
        The distribution function at each point.

    References:
        [EQ-MEAS-GUM-070]. Textbook rules, no library code involved.

    """
    n = len(readings)
    ordered = sorted(readings)
    centre = ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
    u0, u1 = math.log(sigma_range[0]), math.log(sigma_range[1])

    def density(mu: float) -> float:
        """Return the unnormalized marginal density at ``mu``."""

        def inner(u: float) -> float:
            """Return the integrand in ``log sigma``."""
            sigma = math.exp(u)
            value = sigma_weight(sigma) * sigma ** (1 - n)
            for x in readings:
                value *= t_density((x - mu) / sigma)
            return value

        return simpson(inner, u0, u1, sigma_cells)

    def mass(w_low: float, w_high: float) -> float:
        """Return the integral of the density over the ``w`` interval."""
        cells = max(mu_cells, 2 * math.ceil(mu_cells * (w_high - w_low) / 60.0))
        return simpson(
            lambda w: density(centre + width * math.sinh(w)) * width * math.cosh(w),
            w_low,
            w_high,
            cells,
        )

    extent = 30.0
    cuts = {math.asinh((x - centre) / width) for x in (*points, *readings)}
    cuts |= {sign * k for sign in (-1.0, 1.0) for k in (1.0, 2.0, 4.0, 8.0, 16.0)}
    knots = sorted(cuts)
    edges = [-extent, *[k for k in knots if -extent < k < extent], extent]
    parts = [mass(lo, hi) for lo, hi in zip(edges, edges[1:], strict=False)]
    total = math.fsum(parts)
    out = []
    for x in points:
        w = math.asinh((x - centre) / width)
        count = sum(1 for e in edges[1:] if e <= w)
        out.append(math.fsum(parts[:count]) / total)
    return out


def rectangular_uniform_cdf(lo: float, up: float, radius: float, d: float) -> float:
    """Return ``P(mu <= c + d)`` for two readings and a uniform half-width prior.

    The density of ``|mu - c|`` is proportional to ``G(max(lo, R + s))`` with
    ``G(r) = 1 / r - 1 / up`` for ``R + s < up``. Its integral from 0 to
    ``d`` is ``g0 d`` up to ``s = lo - R`` (``g0 = (up - lo) / (lo up)``) and
    then ``g0 (lo - R) + ln((R + d) / lo) - (d - (lo - R)) / up``.

    Args:
        lo: Lower end of the half-width support.
        up: Upper end.
        radius: Half-range ``R`` of the readings.
        d: Signed offset ``mu - c``.

    Returns:
        The distribution function.

    References:
        [EQ-MEAS-GUM-072]. Elementary integral, derived in the docstring.

    """
    g0 = (up - lo) / (lo * up)
    plateau = lo - radius

    def half(s: float) -> float:
        """Return the integral of the density of ``|mu - c|`` from 0 to ``s``."""
        if s <= plateau:
            return g0 * s
        return g0 * plateau + math.log1p((radius + s - lo) / lo) - (s - plateau) / up

    whole = half(up - radius)
    return 0.5 + math.copysign(half(min(abs(d), up - radius)), d) / (2.0 * whole)


class ReferenceIntegratorTests(unittest.TestCase):
    """The integrators of this module agree with the library where it worked."""

    def test_wide_supports_agree_with_the_library(self) -> None:
        """Supports of width 1 and 10, where the library already answered."""
        readings = [-1.0, 0.0, 1.0]
        points = [-1.5, -0.2, 0.4, 2.0]
        for width in (1.0, 10.0):
            with self.subTest(width=width):
                posterior = location_posterior(
                    readings, student_t_errors(DF), uniform_prior(1.0, 1.0 + width)
                )
                expected = reference_cdf(
                    readings, (1.0, 1.0 + width), lambda s: 1.0, points, 1.0
                )
                for x, value in zip(points, expected, strict=True):
                    self.assertAlmostEqual(posterior.cdf(x), value, delta=2e-6)


class NarrowScalePriorTests(unittest.TestCase):
    """A scale prior narrower than the scan step gives a posterior."""

    def test_location_posterior_matches_quadrature(self) -> None:
        """``t_3`` readings with a uniform prior on a narrow support of sigma."""
        readings = [-1.0, 0.0, 1.0]
        points = [-1.5, -0.2, 0.4, 2.0]
        for width in (1e-7, 0.01, 0.3, 0.5, 1.0, 10.0):
            with self.subTest(width=width):
                posterior = location_posterior(
                    readings, student_t_errors(DF), uniform_prior(1.0, 1.0 + width)
                )
                expected = reference_cdf(
                    readings, (1.0, 1.0 + width), lambda s: 1.0, points, 1.0
                )
                self.assertAlmostEqual(posterior.cdf(0.0), 0.5, delta=1e-9)
                for x, value in zip(points, expected, strict=True):
                    self.assertAlmostEqual(posterior.cdf(x), value, delta=2e-6)
                self.assertTrue(math.isfinite(posterior.total))
                self.assertGreater(posterior.total, 0.0)

    def test_narrow_window_away_from_one(self) -> None:
        """The window lies far from the scale of the readings and is narrow."""
        readings = [-1.0, 0.0, 1.0]
        points = [-0.7, 0.3]
        for lo, up in ((0.2, 0.25), (4.0, 4.4), (30.0, 30.0 + 1e-3)):
            with self.subTest(lo=lo, up=up):
                posterior = location_posterior(
                    readings, student_t_errors(DF), uniform_prior(lo, up)
                )
                expected = reference_cdf(readings, (lo, up), lambda s: 1.0, points, lo)
                for x, value in zip(points, expected, strict=True):
                    self.assertAlmostEqual(posterior.cdf(x), value, delta=2e-6)

    def test_rectangular_matches_the_closed_form(self) -> None:
        """Two readings 0 and 1 (``R = 1/2``, ``c = 1/2``), uniform half-width prior."""
        for width in (1e-7, 0.01, 0.3, 0.5, 1.0, 10.0):
            lo, up = 1.0, 1.0 + width
            with self.subTest(width=width):
                posterior = rectangular_posterior([0.0, 1.0], uniform_prior(lo, up))
                for d in (-0.45, -0.1, 0.0, 0.2, 0.5, 0.5 + 0.6 * (up - lo)):
                    expected = rectangular_uniform_cdf(lo, up, 0.5, d)
                    self.assertAlmostEqual(posterior.cdf(0.5 + d), expected, delta=1e-7)


class ExtremeScaleTests(unittest.TestCase):
    """Readings and a known scale near the ends of the double range."""

    def unit_cdf(self) -> float:
        """Return ``P(mu <= 0)`` of readings 0 and 1 with scale 1 by quadrature."""
        return reference_cdf([0.0, 1.0], (1.0, 1.0 + 1e-13), lambda s: 1.0, [0.0], 1.0)[
            0
        ]

    def test_unit_problem_matches_the_value_of_the_report(self) -> None:
        """The quadrature gives 0.2542635 for the unit problem to its accuracy."""
        self.assertAlmostEqual(self.unit_cdf(), 0.25426350901418854, delta=1e-7)

    def test_known_scale_sweep(self) -> None:
        """The distribution function at 0 does not depend on the scale.

        Readings ``0`` and ``s`` with scale ``s`` are the unit problem times
        ``s``. For a scale whose posterior cannot be represented the call
        refuses and says so; it never returns ``total = inf``.
        """
        target = 0.25426350901418854
        for scale in (1e-300, 1e-305, 1e-306, 1.0, 1e150, 1e300):
            with self.subTest(scale=scale):
                posterior = location_posterior(
                    [0.0, scale], student_t_errors(DF), scale
                )
                self.assertTrue(math.isfinite(posterior.total))
                self.assertGreater(posterior.total, 0.0)
                self.assertLess(posterior.truncated_mass, 1e-6)
                self.assertAlmostEqual(posterior.cdf(0.0), target, delta=1e-9)
                self.assertAlmostEqual(posterior.cdf(scale), 1.0 - target, delta=1e-9)

    def test_laplace_known_scale_sweep(self) -> None:
        """Laplace readings 0 and ``s``, scale ``s``: the cdf is 1/4, 1/2, 3/4.

        With a flat prior the density is proportional to
        ``exp(-(|mu| + |mu - 1|))``, whose pieces have the masses
        ``e^-1 / 2``, ``e^-1`` and ``e^-1 / 2`` on ``(-inf, 0]``, ``[0, 1]``
        and ``[1, inf)``, so the distribution function is exactly 1/4 at 0,
        1/2 at 1/2 and 3/4 at 1.
        """
        for scale in (1e-300, 1e-305, 1e-306, 1.0, 1e150, 1e300):
            with self.subTest(scale=scale):
                posterior = location_posterior([0.0, scale], laplace_errors(), scale)
                self.assertTrue(math.isfinite(posterior.total))
                for fraction, value in ((0.0, 0.25), (0.5, 0.5), (1.0, 0.75)):
                    self.assertAlmostEqual(
                        posterior.cdf(fraction * scale), value, delta=1e-9
                    )
        for scale in (1e-307, 1e-320):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "smallest normal"):
                    location_posterior([0.0, scale], laplace_errors(), scale)

    def test_readings_at_the_top_of_the_range_are_refused(self) -> None:
        """Readings ``+-1.7e308`` leave no room for a grid below the largest double."""
        with self.assertRaisesRegex(ValueError, "largest double"):
            location_posterior([-1.7e308, 1.7e308], student_t_errors(DF), 1.7e308)

    def test_scale_below_the_normal_range_is_refused(self) -> None:
        """Below the smallest normal double the density is not representable."""
        for scale in (1e-307, 1e-308, 1e-310, 1e-315, 1e-320):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "smallest normal"):
                    location_posterior([0.0, scale], student_t_errors(DF), scale)

    def test_scale_free_posterior_is_the_unit_problem(self) -> None:
        """Median and spread scale with the readings for the unit-free prior."""
        unit = location_posterior([0.0, 1.0], student_t_errors(DF), 1.0)
        for scale in (1e-300, 1e-100, 1e100, 1e300):
            with self.subTest(scale=scale):
                posterior = location_posterior(
                    [0.0, scale], student_t_errors(DF), scale
                )
                self.assertAlmostEqual(
                    posterior.cdf(0.3 * scale), unit.cdf(0.3), delta=1e-9
                )
                assert posterior.standard_deviation is not None
                assert unit.standard_deviation is not None
                self.assertAlmostEqual(
                    posterior.standard_deviation / scale,
                    unit.standard_deviation,
                    delta=1e-9 * unit.standard_deviation,
                )


class UnknownScaleExtremeTests(unittest.TestCase):
    """An unknown scale whose scan window reaches below ``exp(-745)``."""

    def test_log_uniform_prior_at_tiny_scale(self) -> None:
        """The scan window of ``log sigma`` starts 60 below the readings' scale.

        For readings ``0`` and ``s`` with ``s`` near ``1e-300`` it reaches
        values whose exponential is zero; those nodes carry no mass, and the
        result is the unit problem scaled by ``s``.
        """
        unit = location_posterior(
            [0.0, 1.0], student_t_errors(DF), log_uniform_prior(), cells_per_unit=2
        )
        for scale in (1e-300, 1e-305):
            with self.subTest(scale=scale):
                posterior = location_posterior(
                    [0.0, scale],
                    student_t_errors(DF),
                    log_uniform_prior(),
                    cells_per_unit=2,
                )
                self.assertTrue(math.isfinite(posterior.total))
                for fraction in (-0.5, 0.2, 1.4):
                    self.assertAlmostEqual(
                        posterior.cdf(fraction * scale), unit.cdf(fraction), delta=1e-9
                    )


class HugeReadingTests(unittest.TestCase):
    """A reading near the top of the double range is a scaled unit problem."""

    def test_log_uniform_scale_sweep(self) -> None:
        """Readings ``0`` and ``s``: the distribution function is that of 0 and 1.

        The reference is the integral of the marginal density of the unit
        problem over ``log sigma`` in ``[e^-20, e^25]`` where the log-uniform
        prior ``1 / sigma`` is proper enough for the integrand
        ``sigma^-2 f f`` to be negligible outside.
        """
        points = [-0.5, 0.2, 0.5, 1.4]
        expected = reference_cdf(
            [0.0, 1.0],
            (math.exp(-20.0), math.exp(25.0)),
            lambda s: 1.0 / s,
            points,
            1.0,
            sigma_cells=200,
            mu_cells=64,
        )
        for scale in (1.0, 1e150, 1e260, 1e300):
            with self.subTest(scale=scale):
                posterior = location_posterior(
                    [0.0, scale], student_t_errors(DF), log_uniform_prior()
                )
                self.assertTrue(math.isfinite(posterior.total))
                for x, value in zip(points, expected, strict=True):
                    self.assertAlmostEqual(posterior.cdf(x * scale), value, delta=2e-6)


if __name__ == "__main__":
    unittest.main()
