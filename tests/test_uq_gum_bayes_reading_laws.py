"""Tests for the triangular and arcsine reading laws and the Student t prior.

No roadmap fixture covers this package. Every expected number is recomputed
here by a route that does not use the module: exact rational integration of
the piecewise polynomial likelihood of the triangular law, a double-exponential
(tanh-sinh type) trapezoid sum for the arcsine law, dense Simpson and
trapezoid sums for the Student t prior, the closed forms of one reading, and
the existing exact posterior of rectangular readings. Seeded coverage is only
a check within a few Monte Carlo standard errors.

References:
    [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102],
    [EQ-MEAS-GUM-103], [EQ-MEAS-GUM-104].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from probstat.uq import (
    ErrorLaw,
    LocationPrior,
    flat_location_prior,
    laplace_errors,
    location_posterior,
    normal_location_prior,
    rectangular_posterior,
    student_t_errors,
)
from probstat.uq.gum_bayes_reading_laws import (
    ReadingLaw,
    arcsine_posterior,
    arcsine_reading_law,
    laplace_reading_law,
    reading_law,
    reading_posterior,
    rectangular_reading_law,
    student_t_location_prior,
    student_t_reading_law,
    triangular_posterior,
    triangular_reading_law,
)

XS = (0.2, 0.9, 1.4, 2.1, 1.7)


def rel(a: float, b: float) -> float:
    """Return the relative difference of two numbers.

    Args:
        a: First number.
        b: Reference number.

    Returns:
        ``|a - b| / max(|b|, 1e-300)``.

    References:
        [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

    """
    return abs(a - b) / max(abs(b), 1e-300)


def poly_mul(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    """Multiply two polynomials given by coefficient lists.

    Args:
        p: Coefficients, lowest degree first.
        q: Coefficients, lowest degree first.

    Returns:
        The product.

    References:
        [EQ-MEAS-GUM-100]. No mathematical equation is evaluated.

    """
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def poly_int(p: list[Fraction], a: Fraction, b: Fraction, power: int) -> Fraction:
    """Integrate ``mu^power p(mu)`` over ``[a, b]`` exactly.

    Args:
        p: Coefficients, lowest degree first.
        a: Lower end.
        b: Upper end.
        power: Power of ``mu`` in the integrand.

    Returns:
        The exact integral.

    References:
        [EQ-MEAS-GUM-100]. No mathematical equation is evaluated.

    """
    total = Fraction(0)
    for k, c in enumerate(p):
        e = k + power + 1
        total += c * (b**e - a**e) / e
    return total


class TriangularExact:
    """Exact rational integration of the triangular posterior.

    References:
        [EQ-MEAS-GUM-100].

    """

    def __init__(self, xs: tuple[str, ...], a: str) -> None:
        """Build the pieces of the piecewise polynomial likelihood.

        Args:
            xs: Readings as decimal strings.
            a: Half-width as a decimal string.

        References:
            [EQ-MEAS-GUM-100]. No mathematical equation is evaluated.

        """
        self.xs = [Fraction(x) for x in xs]
        self.a = Fraction(a)
        self.lo = max(self.xs) - self.a
        self.hi = min(self.xs) + self.a
        cuts = sorted(
            {self.lo, self.hi} | {x for x in self.xs if self.lo < x < self.hi}
        )
        self.pieces: list[tuple[Fraction, Fraction, list[Fraction]]] = []
        for left, right in zip(cuts[:-1], cuts[1:], strict=True):
            mid = (left + right) / 2
            poly = [Fraction(1)]
            for x in self.xs:
                if mid < x:
                    factor = [1 - x / self.a, 1 / self.a]
                else:
                    factor = [1 + x / self.a, -1 / self.a]
                poly = poly_mul(poly, factor)
            self.pieces.append((left, right, poly))

    def moment(self, power: int, upper: Fraction | None = None) -> Fraction:
        """Return ``int mu^power p dmu`` up to ``upper``.

        Args:
            power: Power of ``mu``.
            upper: Upper limit, the end of the support by default.

        Returns:
            The exact integral.

        References:
            [EQ-MEAS-GUM-100]. No mathematical equation is evaluated.

        """
        top = self.hi if upper is None else upper
        total = Fraction(0)
        for left, right, poly in self.pieces:
            if left >= top:
                break
            total += poly_int(poly, left, min(right, top), power)
        return total


def tanh_sinh_moments(
    xs: tuple[float, ...], a: float
) -> tuple[float, float, float, list[tuple[float, float]]]:
    """Return the arcsine posterior by a double-exponential trapezoid sum.

    The location is ``c + h tanh(pi sinh(t) / 2)``; the end-point factors of
    the arcsine likelihood are kept in the integrand and computed from the
    distances to the ends, so nothing is cancelled analytically.

    Args:
        xs: Readings.
        a: Half-width.

    Returns:
        Mass, mean, standard deviation and the table ``(mu, cumulative mass)``
        by the cumulative trapezoid rule.

    References:
        [EQ-MEAS-GUM-101]. No mathematical equation is evaluated.

    """
    xmin, xmax = min(xs), max(xs)
    lo, hi = xmax - a, xmin + a
    h = 0.5 * (hi - lo)
    c = 0.5 * (hi + lo)
    step = 1.0 / 128.0
    rows: list[tuple[float, float]] = []
    for k in range(-int(5.2 / step), int(5.2 / step) + 1):
        t = k * step
        u = 0.5 * math.pi * math.sinh(t)
        d_lo = h * 2.0 / (1.0 + math.exp(-2.0 * u))
        d_hi = h * 2.0 / (1.0 + math.exp(2.0 * u))
        if d_lo <= 0.0 or d_hi <= 0.0:
            continue
        jac = h * 2.0 / (math.cosh(u) ** 2) * 0.5 * math.pi * math.cosh(t)
        like = 1.0
        for x in xs:
            like /= math.sqrt((d_lo + (xmax - x)) * (d_hi + (x - xmin)))
        rows.append((c + h * math.tanh(u), like * jac * step))
    mass = math.fsum(w for _, w in rows)
    mean = math.fsum(m * w for m, w in rows) / mass
    var = math.fsum((m - mean) ** 2 * w for m, w in rows) / mass
    run = 0.0
    table = []
    for m, w in rows:
        table.append((m, (run + 0.5 * w) / mass))
        run += w
    return mass, mean, math.sqrt(var), table


def simpson(f, a: float, b: float, cells: int = 20000) -> float:  # type: ignore[no-untyped-def]
    """Integrate ``f`` over ``[a, b]`` by Simpson's rule.

    Args:
        f: Integrand.
        a: Lower end.
        b: Upper end.
        cells: Even number of cells.

    Returns:
        The integral.

    References:
        [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

    """
    h = (b - a) / cells
    total = f(a) + f(b)
    for k in range(1, cells):
        total += f(a + k * h) * (4 if k % 2 else 2)
    return total * h / 3.0


class TriangularTests(unittest.TestCase):
    """Triangular readings."""

    def test_triangular_exact_rational_moments(self) -> None:
        """Mean, standard deviation and cdf equal exact rational integrals."""
        ex = TriangularExact(("0.2", "0.9", "1.4", "2.1", "1.7"), "1.5")
        z = ex.moment(0)
        mean = ex.moment(1) / z
        var = ex.moment(2) / z - mean * mean
        post = triangular_posterior(XS, 1.5)
        self.assertLess(rel(post.mean, float(mean)), 1e-12)
        self.assertLess(rel(post.standard_deviation, math.sqrt(float(var))), 1e-12)
        self.assertEqual(post.support[0], 2.1 - 1.5)
        for x in ("0.8", "1.2", "1.5"):
            exact = float(ex.moment(0, Fraction(x)) / z)
            self.assertLess(rel(post.cdf(float(x)), exact), 1e-12)
        self.assertLess(rel(post.pdf(1.2), float(self._density(ex, "1.2") / z)), 1e-12)

    @staticmethod
    def _density(ex: TriangularExact, at: str) -> Fraction:
        """Return the unnormalized density at ``at`` by the exact pieces.

        Args:
            ex: The exact model.
            at: Decimal string.

        Returns:
            The value of the polynomial of the piece that contains ``at``.

        References:
            [EQ-MEAS-GUM-100]. No mathematical equation is evaluated.

        """
        x = Fraction(at)
        for left, right, poly in ex.pieces:
            if left <= x <= right:
                return sum((c * x**k for k, c in enumerate(poly)), Fraction(0))
        raise AssertionError("outside the support")

    def test_triangular_quantile_and_interval(self) -> None:
        """The quantile inverts the cdf and the interval is the shortest."""
        post = triangular_posterior(XS, 1.5)
        for p in (0.01, 0.3, 0.5, 0.97):
            self.assertLess(abs(post.cdf(post.quantile(p)) - p), 1e-13)
        lo, hi = post.interval(0.9)
        self.assertLess(abs(post.cdf(hi) - post.cdf(lo) - 0.9), 1e-12)
        self.assertLess(rel(post.pdf(lo), post.pdf(hi)), 1e-6)
        best = min(
            post.quantile(a + 0.9) - post.quantile(a)
            for a in [k / 400 * 0.1 for k in range(401)]
        )
        self.assertLessEqual(hi - lo, best + 1e-12)

    def test_one_triangular_reading_closed_form(self) -> None:
        """One reading: mean x, sd a / sqrt 6 and the symmetric interval."""
        post = triangular_posterior([1.0], 2.0)
        self.assertLess(abs(post.mean - 1.0), 1e-14)
        self.assertLess(rel(post.standard_deviation, 2.0 / math.sqrt(6.0)), 1e-13)
        lo, hi = post.interval(0.95)
        half = 2.0 * (1.0 - math.sqrt(0.05))
        self.assertLess(abs(lo - (1.0 - half)), 1e-9)
        self.assertLess(abs(hi - (1.0 + half)), 1e-9)
        # cdf of the triangular law at 1 + 2 e, e = 0.4: 1 - (1 - e)^2 / 2
        self.assertLess(abs(post.cdf(1.8) - (1.0 - 0.6**2 / 2.0)), 1e-14)


class ArcsineTests(unittest.TestCase):
    """Arcsine readings."""

    def test_arcsine_tanh_sinh_route(self) -> None:
        """Mean, sd and cdf agree with the double-exponential sum."""
        mass, mean, sd, table = tanh_sinh_moments(XS, 1.5)
        self.assertGreater(mass, 0.0)
        post = arcsine_posterior(XS, 1.5)
        self.assertLess(rel(post.mean, mean), 1e-11)
        self.assertLess(rel(post.standard_deviation, sd), 1e-11)
        for target in (0.8, 1.2, 1.6):
            index = min(range(len(table)), key=lambda k: abs(table[k][0] - target))
            node, value = table[index]
            self.assertLess(abs(post.cdf(node) - value), 1e-5)

    def test_arcsine_two_readings_and_three_readings(self) -> None:
        """Other designs agree with the double-exponential sum."""
        for xs, a in (((0.0, 1.0), 0.8), ((-0.4, 0.1, 0.35), 0.9)):
            _, mean, sd, _ = tanh_sinh_moments(xs, a)
            post = arcsine_posterior(xs, a)
            self.assertLess(abs(post.mean - mean), 1e-11)
            self.assertLess(rel(post.standard_deviation, sd), 1e-11)

    def test_one_arcsine_reading_closed_form(self) -> None:
        """One reading: the arcsine law, with its shortest interval at an end."""
        a, p = 2.0, 0.95
        post = arcsine_posterior([1.0], a)
        self.assertLess(abs(post.mean - 1.0), 1e-14)
        self.assertLess(rel(post.standard_deviation, a / math.sqrt(2.0)), 1e-13)
        for e in (-0.7, 0.0, 0.5):
            self.assertLess(
                abs(post.cdf(1.0 + a * e) - (0.5 + math.asin(e) / math.pi)), 1e-14
            )
        lo, hi = post.interval(p)
        # end interval [-1, sin(pi (p - 1/2))] is shorter than the central one
        end = a * (1.0 - math.cos(math.pi * p))
        central = 2.0 * a * math.sin(0.5 * math.pi * p)
        self.assertLess(end, central)
        self.assertLess(abs((hi - lo) - end), 1e-9)
        self.assertTrue(abs(lo - (1.0 - a)) < 1e-12 or abs(hi - (1.0 + a)) < 1e-12)

    def test_arcsine_density_has_end_singularities(self) -> None:
        """The density is infinite at the ends and has its minimum inside."""
        post = arcsine_posterior([0.0, 0.5], 1.0)
        self.assertEqual(post.pdf(post.support[0]), math.inf)
        self.assertGreater(post.pdf(post.support[0] + 1e-6), post.pdf(0.25))

    def test_arcsine_rejects_tied_extremes(self) -> None:
        """Two readings at the largest value make the posterior improper."""
        with self.assertRaises(ValueError):
            arcsine_posterior([0.0, 1.0, 1.0], 2.0)
        with self.assertRaises(ValueError):
            arcsine_posterior([0.5, 0.5], 1.0)
        arcsine_posterior([0.0, 0.5, 0.5, 1.0], 2.0)


class RectangularCoincidenceTests(unittest.TestCase):
    """Where the three bounded laws and the existing module coincide."""

    def test_common_support_with_rectangular(self) -> None:
        """All three bounded laws have the support of the rectangular one."""
        rect = rectangular_posterior(XS, 1.5)
        half = rect.standard_deviation * math.sqrt(3.0)
        for law in (
            triangular_reading_law(),
            arcsine_reading_law(),
            rectangular_reading_law(),
        ):
            post = reading_posterior(XS, law, 1.5)
            self.assertLess(abs(post.support[0] - (rect.mean - half)), 1e-14)
            self.assertLess(abs(post.support[1] - (rect.mean + half)), 1e-14)
            self.assertLess(abs(post.cdf(post.support[0] + 1e-14)), 1e-6)

    def test_two_readings_have_the_midrange_mean(self) -> None:
        """For two readings both laws have the rectangular mean, the midrange."""
        rect = rectangular_posterior([0.3, 1.9], 1.2)
        for post in (
            triangular_posterior([0.3, 1.9], 1.2),
            arcsine_posterior([0.3, 1.9], 1.2),
        ):
            self.assertLess(abs(post.mean - rect.mean), 1e-12)
        sym = rectangular_posterior([0.0, 0.5, 1.0, 1.5, 2.0], 1.3)
        for post in (
            triangular_posterior([0.0, 0.5, 1.0, 1.5, 2.0], 1.3),
            arcsine_posterior([0.0, 0.5, 1.0, 1.5, 2.0], 1.3),
        ):
            self.assertLess(abs(post.mean - sym.mean), 1e-12)

    def test_rectangular_law_equals_the_existing_posterior(self) -> None:
        """The rectangular law of this engine equals the exact module."""
        flat = reading_posterior(XS, rectangular_reading_law(), 1.5)
        ref = rectangular_posterior(XS, 1.5)
        self.assertLess(abs(flat.mean - ref.mean), 1e-13)
        self.assertLess(rel(flat.standard_deviation, ref.standard_deviation), 1e-13)
        lo, hi = flat.interval(0.8)
        # the uniform law has many shortest intervals: only the width is fixed
        self.assertLess(
            abs((hi - lo) - 0.8 * ref.standard_deviation * 2.0 * math.sqrt(3.0)), 1e-11
        )
        self.assertLess(abs(flat.cdf(hi) - flat.cdf(lo) - 0.8), 1e-12)
        pri = normal_location_prior(1.3, 0.25)
        norm = reading_posterior(XS, ErrorLaw("rectangular"), 1.5, pri)
        ref2 = rectangular_posterior(XS, 1.5, pri)
        self.assertLess(abs(norm.mean - ref2.mean), 1e-12)
        self.assertLess(rel(norm.standard_deviation, ref2.standard_deviation), 1e-12)

    def test_bounded_laws_do_not_tend_to_the_rectangular_law(self) -> None:
        """The shape in mu / a is fixed, so the ratio of the sd stays away from 1."""
        for a in (10.0, 1000.0):
            rect = rectangular_posterior(XS, a)
            tri = triangular_posterior(XS, a)
            arc = arcsine_posterior(XS, a)
            self.assertLess(tri.standard_deviation / rect.standard_deviation, 0.4)
            self.assertGreater(arc.standard_deviation / rect.standard_deviation, 1.5)


class CoverageTests(unittest.TestCase):
    """Seeded coverage of the shortest 95 percent interval."""

    def _coverage(self, post_fn, draw) -> tuple[float, float]:  # type: ignore[no-untyped-def]
        """Return the coverage and its Monte Carlo standard error.

        Args:
            post_fn: Posterior constructor.
            draw: Draw of one standardized error.

        Returns:
            Fraction of intervals that contain the true location, and the
            binomial standard error at 0.95.

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        rng = random.Random(5)
        reps, hits = 160, 0
        for _ in range(reps):
            xs = [0.3 + draw(rng) for _ in range(3)]
            lo, hi = post_fn(xs, 1.0).interval(0.95)
            hits += lo <= 0.3 <= hi
        return hits / reps, math.sqrt(0.95 * 0.05 / reps)

    def test_triangular_coverage(self) -> None:
        """A flat prior gives exact frequentist coverage for a location family."""
        cov, se = self._coverage(
            triangular_posterior, lambda r: r.random() - r.random()
        )
        self.assertLess(abs(cov - 0.95), 3.0 * se)

    def test_arcsine_coverage(self) -> None:
        """The arcsine interval, often one-sided, also covers at 95 percent."""
        cov, se = self._coverage(
            arcsine_posterior, lambda r: math.sin(2.0 * math.pi * r.random())
        )
        self.assertLess(abs(cov - 0.95), 3.0 * se)


class StudentPriorTests(unittest.TestCase):
    """Student t prior of the location."""

    def test_rectangular_readings_dense_simpson(self) -> None:
        """A bounded support with a t prior equals a dense Simpson sum."""
        pri = student_t_location_prior(1.4, 0.3, 2.5)
        post = reading_posterior(XS, rectangular_reading_law(), 1.5, pri)
        lo, hi = post.support
        z = simpson(lambda m: math.exp(pri.log_density(m)), lo, hi)
        mean = simpson(lambda m: m * math.exp(pri.log_density(m)), lo, hi) / z
        var = (
            simpson(lambda m: (m - mean) ** 2 * math.exp(pri.log_density(m)), lo, hi)
            / z
        )
        self.assertLess(rel(post.mean or math.nan, mean), 1e-11)
        self.assertLess(rel(post.standard_deviation or math.nan, math.sqrt(var)), 1e-11)
        self.assertLess(
            abs(
                post.cdf(1.2)
                - simpson(lambda m: math.exp(pri.log_density(m)), lo, 1.2) / z
            ),
            1e-11,
        )

    def test_triangular_with_t_prior_dense_simpson(self) -> None:
        """Triangular readings with a t prior equal a Simpson sum with kinks."""
        pri = student_t_location_prior(1.0, 0.5, 4.0)
        post = triangular_posterior(XS, 1.5, pri)
        cuts = [post.support[0], 0.9, 1.4, post.support[1]]

        def dens(m: float) -> float:
            """Return the unnormalized density."""
            like = 1.0
            for x in XS:
                like *= 1.0 - abs(x - m) / 1.5
            return like * math.exp(pri.log_density(m))

        def over(power: int, shift: float = 0.0) -> float:
            """Integrate ``(mu - shift)^power`` times the density over the pieces."""
            return math.fsum(
                simpson(lambda m: (m - shift) ** power * dens(m), a, b, 4000)
                for a, b in zip(cuts[:-1], cuts[1:], strict=True)
            )

        z = over(0)
        mean = over(1) / z
        sd = math.sqrt(over(2, mean) / z)
        self.assertLess(rel(post.mean or math.nan, mean), 1e-11)
        self.assertLess(rel(post.standard_deviation or math.nan, sd), 1e-11)

    def test_t_readings_with_t_prior_trapezoid_route(self) -> None:
        """Free law: a trapezoid sum in asinh variable written independently."""
        pri = student_t_location_prior(1.5, 0.7, 3.0)
        post = reading_posterior(XS, student_t_reading_law(4.0), 0.5, pri)
        c, s, step = 1.4, 0.5, 1.0 / 200.0
        rows = []
        for k in range(-int(60 / step), int(60 / step) + 1):
            w = k * step
            mu = c + s * math.sinh(w)
            like = math.exp(pri.log_density(mu))
            for x in XS:
                like *= (1.0 + ((x - mu) / 0.5) ** 2 / 4.0) ** (-2.5)
            rows.append((mu, like * s * math.cosh(w) * step))
        z = math.fsum(w for _, w in rows)
        mean = math.fsum(m * w for m, w in rows) / z
        sd = math.sqrt(math.fsum((m - mean) ** 2 * w for m, w in rows) / z)
        self.assertLess(rel(post.mean or math.nan, mean), 1e-9)
        self.assertLess(rel(post.standard_deviation or math.nan, sd), 1e-9)
        self.assertLess(post.truncated_mass, 1e-12)
        self.assertEqual(post.tail_exponent, 5.0 * 5.0 + 4.0)

    def test_existing_module_agrees_without_a_t_prior(self) -> None:
        """Flat and normal priors reproduce the existing Student t and Laplace."""
        ours = reading_posterior(XS, student_t_reading_law(4.0), 0.5)
        ref = location_posterior(XS, student_t_errors(4.0), 0.5)
        self.assertLess(abs(ours.mean - ref.mean), 1e-9)
        self.assertLess(rel(ours.standard_deviation, ref.standard_deviation), 1e-9)
        self.assertLess(abs(ours.cdf(1.2) - ref.cdf(1.2)), 1e-9)
        pri = normal_location_prior(1.0, 0.3)
        ours = reading_posterior(XS, reading_law(laplace_errors()), 0.4, pri)
        ref = location_posterior(XS, laplace_errors(), 0.4, pri)
        self.assertLess(abs(ours.mean - ref.mean), 1e-8)
        self.assertLess(rel(ours.standard_deviation, ref.standard_deviation), 1e-8)
        lo, hi = ours.interval(0.9)
        rlo, rhi = ref.interval(0.9)
        self.assertLess(abs(lo - rlo) + abs(hi - rhi), 1e-6)

    def test_moments_that_do_not_exist_are_none(self) -> None:
        """One Cauchy reading has no mean; a t prior with 1 df gives a variance."""
        cauchy = reading_posterior([0.0], student_t_reading_law(1.0), 1.0)
        self.assertEqual(cauchy.tail_exponent, 2.0)
        self.assertIsNone(cauchy.mean)
        self.assertIsNone(cauchy.standard_deviation)
        with_prior = reading_posterior(
            [0.0],
            student_t_reading_law(1.0),
            1.0,
            student_t_location_prior(0.0, 1.0, 1.0),
        )
        self.assertEqual(with_prior.tail_exponent, 4.0)
        self.assertIsNotNone(with_prior.mean)
        self.assertIsNotNone(with_prior.standard_deviation)
        self.assertLess(abs(with_prior.mean or 1.0), 1e-12)
        # the posterior is proportional to 1 / (1 + m^2)^2, whose sd is 1
        self.assertLess(abs((with_prior.standard_deviation or 0.0) - 1.0), 1e-6)

    def test_laplace_with_t_prior_has_a_heavy_tail(self) -> None:
        """Laplace readings with a t prior: tail exponent df + 1."""
        post = reading_posterior(
            XS, laplace_reading_law(), 0.4, student_t_location_prior(1.0, 0.5, 2.0)
        )
        self.assertEqual(post.tail_exponent, 3.0)
        self.assertIsNotNone(post.mean)
        self.assertIsNone(post.standard_deviation)

    def test_validation(self) -> None:
        """Invalid input is rejected with ValueError."""
        for bad in (
            lambda: student_t_location_prior(0.0, 0.0, 3.0),
            lambda: student_t_location_prior(0.0, 1.0, -1.0),
            lambda: ReadingLaw("cauchy"),
            lambda: student_t_reading_law(0.0),
            lambda: reading_posterior([], triangular_reading_law(), 1.0),
            lambda: reading_posterior([0.0, 3.0], triangular_reading_law(), 1.5),
            lambda: reading_posterior([0.0, 3.0], arcsine_reading_law(), 1.0),
            lambda: reading_posterior([0.0], laplace_reading_law(), -1.0),
            lambda: triangular_posterior([0.0], 1.0).interval(1.0),
            lambda: reading_posterior([0.0], student_t_reading_law(3.0), 1.0).quantile(
                1.0
            ),
        ):
            with self.assertRaises(ValueError):
                bad()
        # The df field is nan for a Laplace law; dataclass equality compares
        # fields one by one from Python 3.13 on, so nan != nan there.
        law = reading_law(laplace_errors())
        self.assertEqual(law.kind, laplace_reading_law().kind)
        self.assertTrue(math.isnan(law.df))


class LimitTests(unittest.TestCase):
    """Limits of the t prior and their rates."""

    @staticmethod
    def _slope(values: list[float], base: float) -> float:
        """Return the mean log10 ratio of successive differences.

        Args:
            values: Positive differences at parameters ``base^k``.
            base: Ratio of successive parameters.

        Returns:
            ``log(values[0] / values[-1]) / log(base^(len - 1))``.

        References:
            [EQ-MEAS-GUM-103]. No mathematical equation is evaluated.

        """
        return math.log(values[0] / values[-1]) / ((len(values) - 1) * math.log(base))

    def test_flat_limit_rate_is_scale_to_minus_two(self) -> None:
        """Mean and sd differ from the flat-prior result like scale^-2."""
        refs = {
            "rect": rectangular_posterior(XS, 1.5),
            "lap": location_posterior(XS, laplace_errors(), 0.4),
        }
        for name, law, sigma in (
            ("rect", rectangular_reading_law(), 1.5),
            ("lap", laplace_reading_law(), 0.4),
        ):
            dm, ds = [], []
            for s in (10.0, 100.0, 1000.0):
                post = reading_posterior(
                    XS, law, sigma, student_t_location_prior(1.0, s, 3.0)
                )
                ref = refs[name]
                dm.append(abs((post.mean or 0.0) - (ref.mean or 0.0)))
                ds.append(
                    abs(
                        (post.standard_deviation or 0.0)
                        - (ref.standard_deviation or 0.0)
                    )
                )
            self.assertLess(abs(self._slope(dm, 10.0) - 2.0), 0.02, msg=name)
            self.assertLess(abs(self._slope(ds, 10.0) - 2.0), 0.02, msg=name)
            self.assertLess(dm[-1], 1e-6)

    def test_normal_limit_rate_is_df_to_minus_one(self) -> None:
        """Mean and sd differ from the normal-prior result like 1 / df."""
        refs = {
            "rect": rectangular_posterior(XS, 1.5, normal_location_prior(1.0, 0.3)),
            "lap": location_posterior(
                XS, laplace_errors(), 0.4, normal_location_prior(1.0, 0.3)
            ),
        }
        for name, law, sigma in (
            ("rect", rectangular_reading_law(), 1.5),
            ("lap", laplace_reading_law(), 0.4),
        ):
            dm, ds = [], []
            for nu in (10.0, 100.0, 1000.0):
                post = reading_posterior(
                    XS, law, sigma, student_t_location_prior(1.0, 0.3, nu)
                )
                ref = refs[name]
                dm.append(abs((post.mean or 0.0) - (ref.mean or 0.0)))
                ds.append(
                    abs(
                        (post.standard_deviation or 0.0)
                        - (ref.standard_deviation or 0.0)
                    )
                )
            self.assertLess(abs(self._slope(dm, 10.0) - 1.0), 0.1, msg=name)
            self.assertLess(abs(self._slope(ds, 10.0) - 1.0), 0.1, msg=name)
            self.assertLess(dm[-1], 1e-3)

    def test_first_order_coefficients_of_the_two_limits(self) -> None:
        """The leading terms of both limits equal their first-order formulas."""
        # flat limit, rectangular readings: the flat posterior is uniform on
        # c +- t, so the shift of the mean is -(nu + 1) / (2 nu s^2) Cov(mu, (mu - m)^2)
        # with Cov = 2 (c - m) t^2 / 3
        nu, s, m = 3.0, 1000.0, 1.0
        flat = rectangular_posterior(XS, 1.5)
        half = flat.standard_deviation * math.sqrt(3.0)
        predicted = (
            -(nu + 1.0) / (2.0 * nu * s * s) * 2.0 * (flat.mean - m) * half * half / 3.0
        )
        post = reading_posterior(
            XS, rectangular_reading_law(), 1.5, student_t_location_prior(m, s, nu)
        )
        self.assertLess(rel(post.mean - flat.mean, predicted), 1e-4)
        # normal limit: log t - log normal = (z^4 / 4 - z^2 / 2) / nu, z = (mu - m) / s
        m, s, nu = 1.0, 0.3, 10000.0
        ref = rectangular_posterior(XS, 1.5, normal_location_prior(m, s))
        lo, hi = 2.1 - 1.5, 0.2 + 1.5

        def w(x: float) -> float:
            """Return the normal-prior posterior density up to a constant."""
            return math.exp(-0.5 * ((x - m) / s) ** 2)

        def h(x: float) -> float:
            """Return the first-order log ratio times ``nu``."""
            z = (x - m) / s
            return z**4 / 4.0 - z**2 / 2.0

        z0 = simpson(w, lo, hi)
        mu = simpson(lambda x: x * w(x), lo, hi) / z0
        var = simpson(lambda x: (x - mu) ** 2 * w(x), lo, hi) / z0
        eh = simpson(lambda x: h(x) * w(x), lo, hi) / z0
        d_mean = simpson(lambda x: (x - mu) * h(x) * w(x), lo, hi) / z0
        d_var = simpson(lambda x: (x - mu) ** 2 * h(x) * w(x), lo, hi) / z0 - var * eh
        post = reading_posterior(
            XS, rectangular_reading_law(), 1.5, student_t_location_prior(m, s, nu)
        )
        self.assertLess(rel((post.mean - ref.mean) * nu, d_mean), 1e-3)
        self.assertLess(
            rel(
                (post.standard_deviation - ref.standard_deviation) * nu,
                d_var / (2.0 * math.sqrt(var)),
            ),
            1e-3,
        )

    def test_flat_limit_for_triangular_readings(self) -> None:
        """The same rate holds for the triangular law against its flat posterior."""
        ref = triangular_posterior(XS, 1.5)
        dm = []
        for s in (10.0, 100.0, 1000.0):
            post = triangular_posterior(XS, 1.5, student_t_location_prior(1.0, s, 3.0))
            dm.append(abs((post.mean or 0.0) - (ref.mean or 0.0)))
        self.assertLess(abs(self._slope(dm, 10.0) - 2.0), 0.02)


class PriorKindTests(unittest.TestCase):
    """The flat and normal priors of the existing module are accepted."""

    def test_flat_prior_is_the_default(self) -> None:
        """An explicit flat prior equals the default."""
        a = triangular_posterior(XS, 1.5)
        b = triangular_posterior(XS, 1.5, flat_location_prior())
        self.assertEqual(a.mean, b.mean)
        self.assertIsInstance(b.prior, LocationPrior)


if __name__ == "__main__":
    unittest.main()
