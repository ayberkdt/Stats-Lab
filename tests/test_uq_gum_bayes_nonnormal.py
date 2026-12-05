"""Tests for the posterior of a location from non-normal readings.

No roadmap fixture exists for these laws, so no identifier starts with
``FX-``; every oracle is named by what it is: a closed form recomputed in the
test (one reading with a known scale gives a scaled Student ``t`` or Laplace
posterior, one Cauchy reading, a power prior on the half-width of the
rectangular law, a uniform and a truncated normal posterior), a dense grid
written independently of the module (two-dimensional Simpson rule with
breakpoints at the readings, or a brute-force grid over the location and the
half-width), the normal limit of the Student ``t`` law, or a seeded
Metropolis sampler compared within Monte Carlo standard errors. A simulation
is never an expected value.

References:
    [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071], [EQ-MEAS-GUM-072],
    [EQ-MEAS-GUM-073].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from statistics import NormalDist

from uncertis.stats.distributions import StudentT
from uncertis.uq import (
    ErrorLaw,
    ScalePrior,
    flat_location_prior,
    half_cauchy_prior,
    half_normal_prior,
    laplace_errors,
    location_posterior,
    log_uniform_prior,
    normal_location_prior,
    rectangular_posterior,
    scale_prior_posterior,
    student_t_errors,
    uniform_prior,
)

READINGS = (10.2, 9.8, 10.5, 9.9, 10.1, 10.4, 9.7, 10.0)
CENTRE = 10.1
HALF_RANGE = 0.4


def simpson(a: float, b: float, cells: int) -> list[tuple[float, float]]:
    """Return Simpson points and weights on ``[a, b]`` with ``cells`` cells.

    Args:
        a: Lower end.
        b: Upper end.
        cells: Even number of subintervals.

    Returns:
        Pairs ``(point, weight)``.

    References:
        [EQ-MEAS-GUM-071]. No mathematical equation is evaluated.

    """
    h = (b - a) / cells
    out = []
    for k in range(cells + 1):
        w = 1.0 if k in (0, cells) else (4.0 if k % 2 else 2.0)
        out.append((a + k * h, w * h / 3.0))
    return out


def tagged(a: float, b: float, cells: int) -> list[tuple[float, float, float]]:
    """Return Simpson points and weights tagged with the upper end of the segment.

    A node on a breakpoint then belongs to the segment it closes, so a
    distribution function counts it once.

    Args:
        a: Lower end.
        b: Upper end.
        cells: Even number of subintervals.

    Returns:
        Triples ``(point, weight, b)``.

    References:
        [EQ-MEAS-GUM-071]. No mathematical equation is evaluated.

    """
    return [(x, w, b) for x, w in simpson(a, b, cells)]


def t_kernel(nu: float) -> Callable[[float], float]:
    """Return the log kernel of the standardized Student ``t`` density.

    Args:
        nu: Degrees of freedom.

    Returns:
        A function of the standardized error.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    return lambda z: -0.5 * (nu + 1.0) * math.log1p(z * z / nu)


def laplace_kernel(z: float) -> float:
    """Return the log kernel of the Laplace density.

    Args:
        z: Standardized error.

    Returns:
        ``-|z|``.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    return -abs(z)


def dense(
    xs: Sequence[float],
    kernel: Callable[[float], float],
    sigma_weight: Callable[[float], float] | float,
    probes: Sequence[float],
    lo: float,
    hi: float,
    u_range: tuple[float, float] | None,
    cells: int = 40,
    u_cells: int = 160,
) -> dict[str, float]:
    """Return moments and distribution values from a dense two-dimensional grid.

    The location axis is a Simpson rule on every segment between consecutive
    breakpoints (the readings and the probes), so that no kink of a Laplace
    density lies inside a segment; the ``log sigma`` axis is a Simpson rule.
    With ``sigma_weight`` a number the scale is known and equal to that.

    Args:
        xs: Readings.
        kernel: Log kernel of the standardized error.
        sigma_weight: Function of ``u = log sigma`` giving ``log pi(e^u) + u``
            or, for a known scale, ``log sigma``.
        probes: Points at which the distribution function is wanted.
        lo: Lower end of the location grid.
        hi: Upper end of the location grid.
        u_range: Range of ``u`` or ``None`` for a known scale.
        cells: Simpson cells per segment.
        u_cells: Simpson cells of the scale axis.

    Returns:
        ``mean``, ``sd`` and ``cdf<i>`` for every probe.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    n = len(xs)
    breaks = sorted({lo, hi, *probes, *[x for x in xs if lo < x < hi]})
    nodes: list[tuple[float, float, float]] = []
    for a, b in zip(breaks, breaks[1:], strict=False):
        nodes += tagged(a, b, cells)
    if u_range is None:
        assert isinstance(sigma_weight, float)
        u_nodes = [(sigma_weight, 1.0)]
        weight: Callable[[float], float] = lambda u: 0.0  # noqa: E731
    else:
        assert callable(sigma_weight)
        u_nodes = simpson(u_range[0], u_range[1], u_cells)
        weight = sigma_weight
    mass = first = second = 0.0
    below = [0.0] * len(probes)
    shift = 0.0
    for u, wu in u_nodes:
        inv = math.exp(-u)
        base = weight(u) - n * u + shift
        for x, w, top in nodes:
            val = wu * w * math.exp(base + sum(kernel((xi - x) * inv) for xi in xs))
            mass += val
            first += val * x
            second += val * x * x
            for k, probe in enumerate(probes):
                if top <= probe:
                    below[k] += val
    mean = first / mass
    out = {"mean": mean, "sd": math.sqrt(second / mass - mean * mean)}
    for k in range(len(probes)):
        out[f"cdf{k}"] = below[k] / mass
    return out


class StoredDoubleCheck(unittest.TestCase):
    """Base class with a relative comparison helper."""

    def close(self, actual: float, expected: float, rel: float, msg: str = "") -> None:
        """Assert agreement relative to the expected value.

        Args:
            actual: Computed value.
            expected: Reference value.
            rel: Relative tolerance.
            msg: Message prefix.

        References:
            [EQ-MEAS-GUM-071]. No mathematical equation is evaluated.

        """
        scale = max(abs(expected), 1e-300)
        self.assertLessEqual(
            abs(actual - expected),
            rel * scale,
            msg=f"{msg} {actual!r} vs {expected!r}",
        )


class KnownScaleExactTests(StoredDoubleCheck):
    """One reading with a known scale has a closed-form posterior."""

    def test_single_t_reading_is_a_scaled_student_t(self) -> None:
        """Known scale 2, four degrees of freedom: ``t_4(3, 2^2)``."""
        post = location_posterior([3.0], student_t_errors(4.0), 2.0)
        law = StudentT(4.0)
        self.close(post.standard_deviation or 0.0, 2.0 * math.sqrt(2.0), 1e-12)
        self.assertEqual(post.mean is not None, True)
        self.close(post.mean or 0.0, 3.0, 1e-12)
        for x in (-4.0, 0.0, 2.5, 3.0, 5.0, 11.0):
            self.assertAlmostEqual(
                post.cdf(x), law.cdf((x - 3.0) / 2.0), delta=1e-11, msg=str(x)
            )
        for p in (0.01, 0.3, 0.5, 0.9):
            self.assertAlmostEqual(
                post.quantile(p), 3.0 + 2.0 * law.quantile(p), delta=1e-9, msg=str(p)
            )
        low, high = post.interval(0.95)
        half = 2.0 * law.quantile(0.975)
        self.assertAlmostEqual(low, 3.0 - half, delta=1e-8)
        self.assertAlmostEqual(high, 3.0 + half, delta=1e-8)
        self.assertAlmostEqual(post.pdf(3.0), law.pdf(0.0) / 2.0, delta=1e-12)

    def test_single_laplace_reading_is_a_laplace_posterior(self) -> None:
        """Known scale 0.7: Laplace(2, 0.7), interval ``2 +- b log(1/(1-p))``."""
        b = 0.7
        post = location_posterior([2.0], laplace_errors(), b)
        self.close(post.standard_deviation or 0.0, b * math.sqrt(2.0), 1e-12)
        for x in (0.0, 1.5, 2.0, 2.4, 6.0):
            z = (x - 2.0) / b
            exact = 0.5 * math.exp(z) if z < 0 else 1.0 - 0.5 * math.exp(-z)
            self.assertAlmostEqual(post.cdf(x), exact, delta=1e-11, msg=str(x))
        low, high = post.interval(0.9)
        half = -b * math.log(0.1)
        self.assertAlmostEqual(low, 2.0 - half, delta=1e-8)
        self.assertAlmostEqual(high, 2.0 + half, delta=1e-8)

    def test_single_cauchy_reading_has_no_moments(self) -> None:
        """One Cauchy reading, scale 1.5: the arctangent distribution function."""
        post = location_posterior([1.0], student_t_errors(1.0), 1.5)
        self.assertIsNone(post.mean)
        self.assertIsNone(post.standard_deviation)
        self.assertEqual(post.tail_exponent, 2.0)
        for x in (-3.0, 0.5, 1.0, 4.0):
            exact = 0.5 + math.atan((x - 1.0) / 1.5) / math.pi
            self.assertAlmostEqual(post.cdf(x), exact, delta=1e-11, msg=str(x))
        low, high = post.interval(0.8)
        half = 1.5 * math.tan(0.4 * math.pi)
        self.assertAlmostEqual(low, 1.0 - half, delta=1e-8)
        self.assertAlmostEqual(high, 1.0 + half, delta=1e-8)

    def test_normal_prior_single_reading_matches_numerical_integral(self) -> None:
        """Known scale, normal prior: the product with a ``t`` kernel on a grid."""
        prior = normal_location_prior(1.0, 0.8)
        post = location_posterior([2.0], student_t_errors(3.0), 0.9, prior)
        kernel = t_kernel(3.0)
        nodes = simpson(-12.0, 1.6, 10000) + simpson(1.6, 14.0, 10000)
        split = 10001

        def density(x: float) -> float:
            """Return the unnormalized posterior density at ``x``.

            Args:
                x: Location.

            Returns:
                Prior times kernel.

            References:
                [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

            """
            return math.exp(-0.5 * ((x - 1.0) / 0.8) ** 2 + kernel((2.0 - x) / 0.9))

        mass = sum(w * density(x) for x, w in nodes)
        mean = sum(w * density(x) * x for x, w in nodes) / mass
        var = sum(w * density(x) * (x - mean) ** 2 for x, w in nodes) / mass
        below = sum(w * density(x) for x, w in nodes[:split]) / mass
        self.close(post.mean or 0.0, mean, 1e-7)
        self.close(post.standard_deviation or 0.0, math.sqrt(var), 1e-7)
        self.assertAlmostEqual(post.cdf(1.6), below, delta=1e-6)


class DenseGridTests(StoredDoubleCheck):
    """The two-dimensional quadrature against a dense Simpson grid."""

    def check(
        self,
        post: object,
        grid: dict[str, float],
        probes: Sequence[float],
        rel: float,
    ) -> None:
        """Compare mean, standard deviation and distribution values.

        Args:
            post: A :class:`LocationPosterior`.
            grid: Result of :func:`dense`.
            probes: The probe points.
            rel: Relative tolerance for the moments.

        References:
            [EQ-MEAS-GUM-071]. No mathematical equation is evaluated.

        """
        assert hasattr(post, "mean")
        self.close(post.mean, grid["mean"], rel, "mean")  # type: ignore[attr-defined]
        self.close(post.standard_deviation, grid["sd"], 5 * rel, "sd")  # type: ignore[attr-defined]
        for k, probe in enumerate(probes):
            self.assertAlmostEqual(
                post.cdf(probe),  # type: ignore[attr-defined]
                grid[f"cdf{k}"],
                delta=2e-6,
                msg=f"cdf at {probe}",
            )

    def test_student_t_log_uniform_scale(self) -> None:
        """``t`` with four degrees of freedom, log-uniform scale, flat location."""
        probes = [9.9, 10.05, 10.3]
        post = location_posterior(READINGS, student_t_errors(4.0), log_uniform_prior())
        grid = dense(
            READINGS,
            t_kernel(4.0),
            lambda u: 0.0,
            probes,
            8.5,
            11.6,
            (math.log(0.27) - 7.0, math.log(0.27) + 5.0),
        )
        self.check(post, grid, probes, 4e-5)

    def test_student_t_half_cauchy_scale(self) -> None:
        """``t`` with three degrees of freedom, half-Cauchy scale of 1."""
        probes = [9.95, 10.1, 10.25]
        post = location_posterior(
            READINGS, student_t_errors(3.0), half_cauchy_prior(1.0)
        )
        grid = dense(
            READINGS,
            t_kernel(3.0),
            lambda u: -math.log1p(math.exp(2.0 * u)) + u,
            probes,
            8.5,
            11.6,
            (math.log(0.27) - 7.0, math.log(0.27) + 5.0),
        )
        self.check(post, grid, probes, 4e-5)

    def test_laplace_log_uniform_scale(self) -> None:
        """Laplace readings, log-uniform scale, kinks at every reading."""
        probes = [9.9, 10.05, 10.3]
        post = location_posterior(READINGS, laplace_errors(), log_uniform_prior())
        grid = dense(
            READINGS,
            laplace_kernel,
            lambda u: 0.0,
            probes,
            8.0,
            12.2,
            (math.log(0.2) - 7.0, math.log(0.2) + 5.0),
            cells=120,
            u_cells=80,
        )
        self.check(post, grid, probes, 4e-5)

    def test_laplace_known_scale_and_normal_prior(self) -> None:
        """Laplace readings, known scale 0.25 and a normal prior of sd 0.3."""
        prior = normal_location_prior(10.4, 0.3)
        post = location_posterior(READINGS, laplace_errors(), 0.25, prior)
        probes = [10.0, 10.2, 10.35]
        prior_grid = _dense_with_prior(probes, 0.25, prior.mean, prior.sd)
        self.close(post.mean or 0.0, prior_grid["mean"], 1e-8)
        self.close(post.standard_deviation or 0.0, prior_grid["sd"], 1e-7)
        for k, probe in enumerate(probes):
            self.assertAlmostEqual(post.cdf(probe), prior_grid[f"cdf{k}"], delta=2e-7)

    def test_half_normal_scale_and_normal_prior_t(self) -> None:
        """``t`` readings, half-normal scale prior of 0.5 and a normal location."""
        prior = normal_location_prior(10.0, 0.2)
        post = location_posterior(
            READINGS, student_t_errors(5.0), half_normal_prior(0.5), prior
        )
        probes = [9.95, 10.05]
        kernel = t_kernel(5.0)
        n = len(READINGS)
        mass = first = second = 0.0
        below = [0.0, 0.0]
        u_nodes = simpson(math.log(0.27) - 7.0, math.log(0.27) + 4.0, 160)
        mu_nodes: list[tuple[float, float, float]] = []
        for a, b in zip([9.0, *probes], [*probes, 11.0], strict=True):
            mu_nodes += tagged(a, b, 120)
        for u, wu in u_nodes:
            sigma = math.exp(u)
            inv = 1.0 / sigma
            base = -0.5 * (sigma / 0.5) ** 2 - n * u + u
            for x, w, top in mu_nodes:
                val = (
                    wu
                    * w
                    * math.exp(
                        base
                        - 0.5 * ((x - 10.0) / 0.2) ** 2
                        + sum(kernel((xi - x) * inv) for xi in READINGS)
                    )
                )
                mass += val
                first += val * x
                second += val * x * x
                for k, probe in enumerate(probes):
                    if top <= probe:
                        below[k] += val
        mean = first / mass
        sd = math.sqrt(second / mass - mean * mean)
        self.close(post.mean or 0.0, mean, 1e-6)
        self.close(post.standard_deviation or 0.0, sd, 1e-4)
        for k, probe in enumerate(probes):
            self.assertAlmostEqual(post.cdf(probe), below[k] / mass, delta=2e-6)


def _dense_with_prior(
    probes: Sequence[float], sigma: float, mean: float, sd: float
) -> dict[str, float]:
    """Return Laplace-reading moments with a normal prior by Simpson segments.

    Args:
        probes: Points for the distribution function.
        sigma: Known Laplace scale.
        mean: Prior mean.
        sd: Prior standard deviation.

    Returns:
        ``mean``, ``sd`` and ``cdf<i>``.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    breaks = sorted({8.6, 11.6, *probes, *READINGS})
    nodes: list[tuple[float, float, float]] = []
    for a, b in zip(breaks, breaks[1:], strict=False):
        nodes += tagged(a, b, 400)
    vals = [
        w
        * math.exp(
            -0.5 * ((x - mean) / sd) ** 2 - sum(abs(xi - x) for xi in READINGS) / sigma
        )
        for x, w, _ in nodes
    ]
    mass = sum(vals)
    m1 = sum(v * x for v, (x, _, _) in zip(vals, nodes, strict=True)) / mass
    m2 = sum(v * x * x for v, (x, _, _) in zip(vals, nodes, strict=True)) / mass
    out = {"mean": m1, "sd": math.sqrt(m2 - m1 * m1)}
    for k, probe in enumerate(probes):
        out[f"cdf{k}"] = (
            sum(v for v, (_, _, top) in zip(vals, nodes, strict=True) if top <= probe)
            / mass
        )
    return out


class NormalLimitTests(StoredDoubleCheck):
    """The ``t`` posterior tends to the normal-readings posterior as df grows."""

    def test_error_shrinks_like_one_over_df(self) -> None:
        """Half-Cauchy scale prior: differences from the normal result are O(1/df)."""
        normal = scale_prior_posterior(READINGS, half_cauchy_prior(1.0))
        errors = []
        for nu in (1e4, 1e6):
            post = location_posterior(
                READINGS, student_t_errors(nu), half_cauchy_prior(1.0)
            )
            err = abs(
                (post.standard_deviation or 0.0) - (normal.standard_deviation or 0.0)
            )
            errors.append(err)
            self.assertGreater(err * nu, 0.012, msg=f"df {nu}")
            self.assertLess(err * nu, 0.016, msg=f"df {nu}")
            self.assertAlmostEqual(
                post.mean or 0.0, normal.expectation or 0.0, delta=0.2 / nu
            )
            for x in (9.9, 10.2):
                self.assertAlmostEqual(
                    post.cdf(x), normal.cdf(x), delta=2e-6 + 0.2 / nu
                )
        self.assertGreater(errors[0] / errors[1], 50.0)
        self.assertLess(errors[0] / errors[1], 200.0)

    def test_log_uniform_limit_is_the_reference_t_law(self) -> None:
        """Large df and a log-uniform prior: the reference ``t_{n-1}`` posterior."""
        post = location_posterior(READINGS, student_t_errors(1e7), log_uniform_prior())
        n = len(READINGS)
        xbar = math.fsum(READINGS) / n
        ss = math.fsum((x - xbar) ** 2 for x in READINGS)
        scale = math.sqrt(ss / ((n - 1) * n))
        law = StudentT(float(n - 1))
        self.assertAlmostEqual(post.mean or 0.0, xbar, delta=1e-7)
        self.close(
            post.standard_deviation or 0.0, scale * math.sqrt((n - 1) / (n - 3)), 1e-6
        )
        low, high = post.interval(0.95)
        half = scale * law.quantile(0.975)
        self.assertAlmostEqual(low, xbar - half, delta=1e-7)
        self.assertAlmostEqual(high, xbar + half, delta=1e-7)


class RectangularTests(StoredDoubleCheck):
    """The exact posterior of the rectangular law."""

    def test_power_priors_have_a_closed_form(self) -> None:
        """Prior ``a^-k``: density ``(R + |mu - c|)^-m`` with ``m = n + k - 1``."""
        n = len(READINGS)
        for prior, k in ((uniform_prior(), 0), (log_uniform_prior(), 1)):
            m = n + k - 1
            post = rectangular_posterior(READINGS, prior)
            self.assertEqual(post.tail_exponent, float(m))
            self.close(post.mean or 0.0, CENTRE, 1e-12)
            sd = HALF_RANGE * math.sqrt(2.0 / ((m - 2) * (m - 3)))
            self.close(post.standard_deviation or 0.0, sd, 1e-11, f"k={k}")
            for d in (0.0, 0.05, 0.37, 1.4):
                pdf = (m - 1) / (2.0 * HALF_RANGE) * (1.0 + d / HALF_RANGE) ** (-m)
                self.close(post.pdf(CENTRE + d), pdf, 1e-11)
                self.close(post.pdf(CENTRE - d), pdf, 1e-11)
                tail = 0.5 * (HALF_RANGE / (HALF_RANGE + d)) ** (m - 1)
                self.close(1.0 - post.cdf(CENTRE + d), tail, 1e-10)
                self.close(post.cdf(CENTRE - d), tail, 1e-10)
            low, high = post.interval(0.95)
            half = HALF_RANGE * (0.05 ** (-1.0 / (m - 1)) - 1.0)
            self.close(low, CENTRE - half, 1e-10)
            self.close(high, CENTRE + half, 1e-10)
            self.close(
                post.quantile(0.9),
                CENTRE + HALF_RANGE * (0.2 ** (-1.0 / (m - 1)) - 1.0),
                1e-10,
            )

    def test_few_readings_lose_the_variance_first(self) -> None:
        """Three readings and a log-uniform prior: ``m = 3``, mean but no sd."""
        post = rectangular_posterior([9.0, 10.0, 11.0], log_uniform_prior())
        self.assertEqual(post.tail_exponent, 3.0)
        self.assertEqual(post.mean, 10.0)
        self.assertIsNone(post.standard_deviation)
        low, high = post.interval(0.9)
        self.close(high - 10.0, 10.0 - low, 1e-12)
        self.close(high, 10.0 + 1.0 * (0.1 ** (-0.5) - 1.0), 1e-10)
        two = rectangular_posterior([9.0, 11.0], log_uniform_prior())
        self.assertIsNone(two.mean)
        self.assertEqual(two.cdf(10.0), 0.5)

    def test_brute_force_grid_in_location_and_half_width(self) -> None:
        """A grid over ``(mu, a)`` with the indicator of the likelihood."""
        n = len(READINGS)
        for prior in (
            log_uniform_prior(),
            half_cauchy_prior(1.0),
            half_normal_prior(0.8),
        ):
            post = rectangular_posterior(READINGS, prior)
            na, nm = 700, 700
            a_lo, a_hi = HALF_RANGE, 6.0
            mu_lo, mu_hi = 7.0, 13.2
            mass = first = second = 0.0
            probes = (9.9, 10.1, 10.3)
            below = [0.0] * 3
            for i in range(na):
                a = a_lo + (a_hi - a_lo) * (i + 0.5) / na
                lp = prior.log_density(a)
                weight = math.exp(lp - n * math.log(a)) * (a_hi - a_lo) / na
                lo, hi = max(READINGS) - a, min(READINGS) + a
                for j in range(nm):
                    mu = mu_lo + (mu_hi - mu_lo) * (j + 0.5) / nm
                    if lo <= mu <= hi:
                        v = weight
                        mass += v
                        first += v * mu
                        second += v * mu * mu
                        for k, probe in enumerate(probes):
                            if mu <= probe:
                                below[k] += v
            mean = first / mass
            sd = math.sqrt(second / mass - mean * mean)
            self.assertAlmostEqual(post.mean or 0.0, mean, delta=1e-9, msg=prior.kind)
            self.assertLess(
                abs((post.standard_deviation or 0.0) / sd - 1.0), 2e-2, msg=prior.kind
            )
            for k, probe in enumerate(probes):
                self.assertAlmostEqual(
                    post.cdf(probe), below[k] / mass, delta=2e-3, msg=prior.kind
                )

    def test_grid_over_the_half_width_with_the_exact_conditional(self) -> None:
        """Midpoint grid in ``log t`` with the exact uniform law of ``mu`` given ``t``.

        The error of the brute-force grid above is first order in the cell
        size; here the conditional law (uniform on ``c +- t``) is integrated
        exactly and only the half-width is gridded.
        """
        n = len(READINGS)
        for prior in (
            log_uniform_prior(),
            half_cauchy_prior(1.0),
            half_normal_prior(0.8),
            uniform_prior(0.5, 1.5),
        ):
            post = rectangular_posterior(READINGS, prior)
            # a jump of the prior inside a cell limits the midpoint rule
            tol = 1e-3 if math.isfinite(prior.upper) else 1e-6
            steps = 30000
            v_lo, v_hi = math.log(1e-7), math.log(2000.0)
            mass = second = 0.0
            probes = (9.9, 10.1, 10.3)
            below = [0.0] * 3
            for i in range(steps):
                t = math.exp(v_lo + (v_hi - v_lo) * (i + 0.5) / steps)
                lp = prior.log_density(HALF_RANGE + t)
                if lp == -math.inf:
                    continue
                w = t * 2.0 * t * math.exp(lp - n * math.log(HALF_RANGE + t))
                mass += w
                second += w * t * t / 3.0
                for k, probe in enumerate(probes):
                    frac = (probe - CENTRE + t) / (2.0 * t)
                    below[k] += w * min(1.0, max(0.0, frac))
            sd = math.sqrt(second / mass)
            self.assertLess(
                abs((post.standard_deviation or 0.0) / sd - 1.0), tol, msg=prior.kind
            )
            for k, probe in enumerate(probes):
                self.assertAlmostEqual(
                    post.cdf(probe), below[k] / mass, delta=tol / 10.0, msg=prior.kind
                )

    def test_truncated_scale_prior_integrals_are_smooth(self) -> None:
        """A uniform prior on ``[0.5, 1.5]`` bounds the support of the location."""
        post = rectangular_posterior(READINGS, uniform_prior(0.5, 1.5))
        self.assertEqual(post.tail_exponent, math.inf)
        self.assertEqual(post.cdf(CENTRE - 1.1 - 1e-9), 0.0)
        self.assertEqual(post.cdf(CENTRE + 1.1 + 1e-9), 1.0)
        self.assertAlmostEqual(post.cdf(CENTRE), 0.5, delta=1e-12)
        # Simpson integration of the density equals the distribution function
        nodes = simpson(CENTRE, CENTRE + 0.8, 2000)
        self.assertAlmostEqual(
            sum(w * post.pdf(x) for x, w in nodes),
            post.cdf(CENTRE + 0.8) - 0.5,
            delta=1e-9,
        )
        # a flat density for |mu - c| below the smallest allowed t = 0.1
        self.assertAlmostEqual(post.pdf(CENTRE + 0.02), post.pdf(CENTRE), delta=1e-12)

    def test_known_half_width_flat_prior_is_uniform(self) -> None:
        """Known half-width 0.7: uniform on ``c +- 0.3``."""
        post = rectangular_posterior(READINGS, 0.7)
        self.close(post.mean or 0.0, CENTRE, 1e-12)
        self.close(post.standard_deviation or 0.0, 0.3 / math.sqrt(3.0), 1e-12)
        self.assertEqual(post.cdf(CENTRE - 0.3), 0.0)
        self.close(post.cdf(CENTRE + 0.15), 0.75, 1e-12)
        self.close(post.pdf(CENTRE), 1.0 / 0.6, 1e-12)
        self.assertEqual(post.pdf(CENTRE + 0.31), 0.0)
        low, high = post.interval(0.8)
        self.close(low, CENTRE - 0.8 * 0.3, 1e-12)
        self.close(high, CENTRE + 0.8 * 0.3, 1e-12)

    def test_known_half_width_normal_prior_is_truncated_normal(self) -> None:
        """Known half-width 0.7, normal prior ``N(10.3, 0.2^2)``."""
        prior = normal_location_prior(10.3, 0.2)
        post = rectangular_posterior(READINGS, 0.7, prior)
        lo, hi = CENTRE - 0.3, CENTRE + 0.3
        dist = NormalDist(10.3, 0.2)
        mass = dist.cdf(hi) - dist.cdf(lo)
        nodes = simpson(lo, hi, 20000)
        mean = sum(w * dist.pdf(x) * x for x, w in nodes) / mass
        var = sum(w * dist.pdf(x) * (x - mean) ** 2 for x, w in nodes) / mass
        self.close(post.mean or 0.0, mean, 1e-9)
        self.close(post.standard_deviation or 0.0, math.sqrt(var), 1e-8)
        for x in (9.85, 10.1, 10.3):
            self.close(post.cdf(x), (dist.cdf(x) - dist.cdf(lo)) / mass, 1e-10)
            self.close(post.pdf(x), dist.pdf(x) / mass, 1e-10)
        low, high = post.interval(0.9)
        self.assertAlmostEqual(post.cdf(high) - post.cdf(low), 0.9, delta=1e-9)
        self.assertAlmostEqual(high, hi, delta=1e-6)
        best = min(
            post.quantile(a + 0.9) - post.quantile(a)
            for a in (i * 0.1 / 400 for i in range(1, 400))
        )
        self.assertLessEqual(high - low, best + 1e-9)

    def test_invalid_inputs(self) -> None:
        """Half-width below the half-range, equal readings, wrong prior."""
        with self.assertRaises(ValueError):
            rectangular_posterior(READINGS, 0.4)
        with self.assertRaises(ValueError):
            rectangular_posterior([1.0, 1.0, 1.0], log_uniform_prior())
        with self.assertRaises(ValueError):
            rectangular_posterior(
                READINGS, log_uniform_prior(), normal_location_prior(10.0, 1.0)
            )
        with self.assertRaises(ValueError):
            rectangular_posterior([1.0, 2.0], uniform_prior())
        with self.assertRaises(ValueError):
            location_posterior(READINGS, ErrorLaw("rectangular"), 1.0)
        with self.assertRaises(ValueError):
            location_posterior([1.0], student_t_errors(3.0), log_uniform_prior())
        with self.assertRaises(ValueError):
            location_posterior([1.0, 1.0], laplace_errors(), log_uniform_prior())
        with self.assertRaises(ValueError):
            location_posterior([1.0, 2.0], laplace_errors(), -1.0)
        with self.assertRaises(ValueError):
            ErrorLaw("gamma")
        with self.assertRaises(ValueError):
            student_t_errors(-1.0)
        self.assertIsInstance(flat_location_prior().log_density(3.0), float)
        self.assertIsInstance(half_cauchy_prior(1.0), ScalePrior)


def metropolis(
    log_post: Callable[[float, float], float],
    start: tuple[float, float],
    steps: tuple[float, float],
    draws: int,
    seed: int,
) -> list[float]:
    """Run a random-walk Metropolis chain and return the ``mu`` coordinate.

    Args:
        log_post: Log posterior of ``(mu, u)``.
        start: Starting point.
        steps: Proposal standard deviations.
        draws: Number of stored states after 3000 burn-in steps.
        seed: Seed of the generator.

    Returns:
        The stored values of ``mu``.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    mu, u = start
    lp = log_post(mu, u)
    out: list[float] = []
    for step in range(3000 + draws):
        mu2 = mu + rng.gauss(0.0, steps[0])
        u2 = u + rng.gauss(0.0, steps[1])
        lp2 = log_post(mu2, u2)
        if math.log(rng.random()) < lp2 - lp:
            mu, u, lp = mu2, u2, lp2
        if step >= 3000:
            out.append(mu)
    return out


def batch_error(values: Sequence[float], batches: int = 20) -> float:
    """Return the batch-means standard error of the mean.

    Args:
        values: Chain values.
        batches: Number of batches.

    Returns:
        The standard error.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    per = len(values) // batches
    means = [math.fsum(values[b * per : (b + 1) * per]) / per for b in range(batches)]
    centre = math.fsum(means) / batches
    return math.sqrt(
        math.fsum((m - centre) ** 2 for m in means) / (batches - 1) / batches
    )


class SamplerTests(StoredDoubleCheck):
    """A seeded Metropolis chain agrees within Monte Carlo standard errors."""

    def test_metropolis_chain_for_t_readings(self) -> None:
        """``t_4`` readings with a log-uniform scale: mean and three probabilities."""
        nu = 4.0
        n = len(READINGS)
        const = (
            math.lgamma(0.5 * (nu + 1))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(nu * math.pi)
        )

        def log_post(mu: float, u: float) -> float:
            """Return the log posterior with full normalized ``t`` densities.

            Args:
                mu: Location.
                u: Logarithm of the scale.

            Returns:
                ``sum log (f(z_i) / sigma)`` (the log-uniform prior and the
                Jacobian cancel).

            References:
                [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

            """
            inv = math.exp(-u)
            return (
                sum(
                    const - 0.5 * (nu + 1) * math.log1p(((x - mu) * inv) ** 2 / nu)
                    for x in READINGS
                )
                - n * u
            )

        chain = metropolis(log_post, (10.05, math.log(0.25)), (0.12, 0.3), 90000, 11)
        post = location_posterior(READINGS, student_t_errors(nu), log_uniform_prior())
        err = batch_error(chain)
        self.assertLess(
            abs(math.fsum(chain) / len(chain) - (post.mean or 0.0)), 4.0 * err
        )
        for p in (0.025, 0.5, 0.975):
            point = post.quantile(p)
            indicator = [1.0 if v <= point else 0.0 for v in chain]
            freq = math.fsum(indicator) / len(indicator)
            self.assertLess(abs(freq - p), 4.0 * batch_error(indicator), msg=str(p))
        draws = post.sample(4000, 5)
        self.assertEqual(draws, post.sample(4000, 5))
        for p in (0.025, 0.5, 0.975):
            point = post.quantile(p)
            freq = sum(1 for d in draws if d <= point) / len(draws)
            self.assertLess(abs(freq - p), 4.0 * math.sqrt(p * (1 - p) / len(draws)))

    def test_rectangular_inverse_sampler(self) -> None:
        """Draws of the closed-form posterior reproduce its quantiles."""
        post = rectangular_posterior(READINGS, log_uniform_prior())
        draws = post.sample(3000, 8)
        for p in (0.1, 0.5, 0.9):
            point = post.quantile(p)
            freq = sum(1 for d in draws if d <= point) / len(draws)
            self.assertLess(abs(freq - p), 4.0 * math.sqrt(p * (1 - p) / len(draws)))
        with self.assertRaises(ValueError):
            post.sample(0, 1)


if __name__ == "__main__":
    unittest.main()
