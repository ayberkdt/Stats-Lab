"""Tests for scale priors other than the conjugate one and nonlinear propagation.

The only roadmap fixture used is FX-03-TYPEA-T (the five readings, the
reference posterior and its standard deviation 0.02306512519); every other
oracle is named without an ``FX-`` prefix: a closed form recomputed in the
test (the ``t`` laws of a power prior, the linear propagation of the
posterior moments, the Cauchy interval), a dense two-dimensional grid, an
exhaustive scan of the shortest interval, or a seeded simulation compared
within a few Monte Carlo standard errors. A simulation is never an expected
value.

References:
    [EQ-MEAS-GUM-060], [EQ-MEAS-GUM-061], [EQ-MEAS-GUM-062],
    [EQ-MEAS-GUM-063], [EQ-MEAS-GUM-064], [EQ-MEAS-GUM-065].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.stats.distributions import StudentT
from uncertis.uq import (
    PiecewiseLinearCdf,
    ScalePrior,
    bayesian_type_a,
    coverage_study,
    credible_interval,
    half_cauchy_prior,
    half_normal_prior,
    log_uniform_prior,
    mean_posterior,
    normal_inverse_gamma_update,
    power_prior_posterior,
    propagate_quadrature,
    propagate_sampling,
    reference_prior,
    scale_prior_posterior,
    shortest_interval,
    uniform_prior,
)

FX_03_TYPEA_T_READINGS = [10.03, 9.98, 10.05, 10.01, 9.96]
SECOND_READINGS = [2.1, 1.9, 2.05, 2.2, 1.95, 2.0, 2.12, 1.88]
FIRST_READINGS = [10.03, 9.98, 10.05, 10.01, 9.96, 10.02, 9.99, 10.04]
NINE = [4.1, 3.7, 4.4, 3.9, 4.2, 4.0, 3.6, 4.5, 3.8]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def relative(actual: float, expected: float) -> float:
    """Return ``|actual - expected| / |expected|``.

    Args:
        actual: Computed value.
        expected: Reference value, non-zero.

    Returns:
        The relative difference.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) / abs(expected)


def summary(readings: list[float]) -> tuple[int, float, float]:
    """Return the count, the mean and the sum of squares of readings.

    Args:
        readings: Readings.

    Returns:
        ``(n, xbar, S)``.

    References:
        [EQ-MEAS-GUM-060]. The sums are those of the Type A evaluation.

    """
    n = len(readings)
    xbar = math.fsum(readings) / n
    return n, xbar, math.fsum((v - xbar) ** 2 for v in readings)


class ClosedFormTests(unittest.TestCase):
    """The quadrature against the ``t`` laws of a power prior."""

    def test_uniform_prior_is_t_with_n_minus_2_degrees(self) -> None:
        """Uniform prior: ``t_{n-2}`` with scale ``sqrt(S / (n (n - 2)))``."""
        for readings in (FX_03_TYPEA_T_READINGS, NINE):
            n, xbar, ss = summary(readings)
            post = scale_prior_posterior(readings, uniform_prior())
            law = StudentT(n - 2, xbar, math.sqrt(ss / (n * (n - 2))))
            for x in (xbar - 0.2, xbar - 0.03, xbar, xbar + 0.01, xbar + 0.4):
                self.assertLess(abs(post.cdf(x) - law.cdf(x)), 1e-12)
            for p in (0.025, 0.2, 0.9, 0.995):
                self.assertLess(abs(post.quantile(p) - law.quantile(p)), 1e-10)
            dof = n - 2.0
            sd = math.sqrt(ss / (n * dof)) * math.sqrt(dof / (dof - 2.0))
            sd_post = post.standard_deviation
            assert sd_post is not None
            self.assertLess(relative(sd_post, sd), 1e-12)

    def test_power_prior_closed_form_matches_quadrature(self) -> None:
        """``power_prior_posterior`` with ``q = 0`` is the uniform quadrature."""
        closed = power_prior_posterior(NINE, 0.0)
        post = scale_prior_posterior(NINE, uniform_prior())
        assert closed.standard_deviation is not None
        assert post.standard_deviation is not None
        self.assertEqual(closed.dof, 7.0)
        self.assertLess(
            relative(post.standard_deviation, closed.standard_deviation), 1e-12
        )

    def test_fx_03_typea_t_log_uniform_is_the_reference_posterior(self) -> None:
        """FX-03-TYPEA-T: the log-uniform prior gives ``t_4`` and sd 0.0230651."""
        post = scale_prior_posterior(FX_03_TYPEA_T_READINGS, log_uniform_prior())
        assert post.standard_deviation is not None
        self.assertLessEqual(
            abs(post.standard_deviation - 0.02306512519), half_unit("0.02306512519")
        )
        reference = bayesian_type_a(FX_03_TYPEA_T_READINGS)
        assert reference.u_bayes is not None
        self.assertLess(relative(post.standard_deviation, reference.u_bayes), 1e-11)
        law = reference.posterior.law()
        for x in (9.9, 9.97, 10.006, 10.03, 10.2):
            self.assertLess(abs(post.cdf(x) - law.cdf(x)), 1e-12)
        low, high = post.interval(0.95)
        ref_low, ref_high = credible_interval(reference.posterior, 0.95)
        self.assertLess(abs(low - ref_low), 1e-11)
        self.assertLess(abs(high - ref_high), 1e-11)

    def test_reference_posterior_equals_power_prior_with_q_one(self) -> None:
        """``q = 1`` of EQ-MEAS-GUM-062 is the conjugate reference update."""
        closed = power_prior_posterior(FX_03_TYPEA_T_READINGS, 1.0)
        conjugate = mean_posterior(
            normal_inverse_gamma_update(reference_prior(), FX_03_TYPEA_T_READINGS)
        )
        self.assertEqual(closed.dof, conjugate.dof)
        self.assertLess(relative(closed.scale, conjugate.scale), 1e-14)

    def test_bounded_log_uniform_tends_to_the_reference_posterior(self) -> None:
        """Proper ``1 / sigma`` on ``[s e^-k, s e^k]`` tends to ``t_{n-1}``."""
        n, xbar, ss = summary(FX_03_TYPEA_T_READINGS)
        s = math.sqrt(ss / (n - 1))
        law = StudentT(n - 1, xbar, math.sqrt(ss / ((n - 1) * n)))
        errors = []
        for k in (2.0, 4.0, 8.0, 20.0):
            prior = log_uniform_prior(s * math.exp(-k), s * math.exp(k))
            post = scale_prior_posterior(FX_03_TYPEA_T_READINGS, prior)
            errors.append(
                max(abs(post.cdf(x) - law.cdf(x)) for x in (9.95, 10.0, 10.02, 10.1))
            )
        self.assertGreater(errors[0], 1e-4)
        self.assertTrue(all(a > b for a, b in zip(errors, errors[1:], strict=False)))
        self.assertLess(errors[-1], 1e-12)

    def test_moments_that_do_not_exist_are_none(self) -> None:
        """Uniform ``n = 3``: Cauchy law, no mean and no variance."""
        readings = [1.0, 2.0, 4.0]
        n, xbar, ss = summary(readings)
        post = scale_prior_posterior(readings, uniform_prior())
        self.assertIsNone(post.expectation)
        self.assertIsNone(post.standard_deviation)
        scale = math.sqrt(ss / n)
        for x in (-3.0, 0.5, xbar, 4.0, 10.0):
            cauchy = 0.5 + math.atan((x - xbar) / scale) / math.pi
            self.assertLess(abs(post.cdf(x) - cauchy), 1e-9)
        # half-Cauchy with n = 2: a mean but no variance
        two = scale_prior_posterior([1.0, 3.0], half_cauchy_prior(1.0))
        self.assertEqual(two.expectation, 2.0)
        self.assertIsNone(two.standard_deviation)
        # a half-normal prior has every moment
        self.assertIsNotNone(
            scale_prior_posterior([1.0, 3.0], half_normal_prior(1.0)).standard_deviation
        )

    def test_invalid_input_is_refused(self) -> None:
        """Improper posteriors and bad arguments raise ``ValueError``."""
        with self.assertRaises(ValueError):
            scale_prior_posterior([1.0, 3.0], uniform_prior())
        with self.assertRaises(ValueError):
            scale_prior_posterior([1.0, 1.0, 1.0], half_normal_prior(1.0))
        with self.assertRaises(ValueError):
            scale_prior_posterior([1.0], half_normal_prior(1.0))
        with self.assertRaises(ValueError):
            ScalePrior("gamma")
        with self.assertRaises(ValueError):
            half_normal_prior(-1.0)
        with self.assertRaises(ValueError):
            uniform_prior(2.0, 1.0)
        with self.assertRaises(ValueError):
            power_prior_posterior([1.0, 2.0], -1.0)
        post = scale_prior_posterior(FX_03_TYPEA_T_READINGS, half_normal_prior(0.05))
        with self.assertRaises(ValueError):
            post.quantile(1.0)
        with self.assertRaises(ValueError):
            post.sample(0, 1)


def dense_grid(
    readings: list[float], log_prior: object, rows: int = 300, cols: int = 1201
) -> tuple[list[float], list[float]]:
    """Return the ``mu`` grid and its marginal posterior mass on a 2-D grid.

    The joint posterior ``p(mu, u | x) ~ pi(e^u) e^u e^(-n u) exp(-(S + n
    (mu - xbar)^2) / (2 e^(2u)))`` is summed by the midpoint rule over
    ``u = log sigma`` and ``mu``; no mixture representation is used.

    Args:
        readings: Readings.
        log_prior: Callable returning ``log pi(sigma)``.
        rows: Number of ``u`` cells.
        cols: Number of ``mu`` cells.

    Returns:
        ``(mu, mass)`` with masses summing to one.

    References:
        [EQ-MEAS-GUM-060].

    """
    assert callable(log_prior)
    n, xbar, ss = summary(readings)
    scale = math.sqrt(ss / ((n - 1) * n))
    centre = 0.5 * math.log(ss / (n - 1))
    us = [centre - 4.0 + 8.5 * (i + 0.5) / rows for i in range(rows)]
    mus = [xbar + 60.0 * scale * (2.0 * (j + 0.5) / cols - 1.0) for j in range(cols)]
    mass = [0.0] * cols
    for u in us:
        base = log_prior(math.exp(u)) + u - n * u
        inv = math.exp(-2.0 * u)
        for j, mu in enumerate(mus):
            mass[j] += math.exp(base - 0.5 * inv * (ss + n * (mu - xbar) ** 2))
    total = math.fsum(mass)
    return mus, [m / total for m in mass]


class DenseGridTests(unittest.TestCase):
    """The quadrature against the joint posterior on a two-dimensional grid."""

    def check(
        self, readings: list[float], prior: ScalePrior, rows: int, cols: int
    ) -> None:
        """Compare cdf, standard deviation and interval with the grid.

        The cumulative grid mass at a cell edge is compared with the
        quadrature cdf there (the midpoint sums are corrected by the
        Euler-Maclaurin term ``h^2 p'(E) / 24``, the remainder being of order
        ``h^4``); the standard deviation of
        the grid is compared at 1e-6.

        Args:
            readings: Readings.
            prior: Scale prior.
            rows: Cells in ``log sigma``.
            cols: Cells in ``mu``.

        References:
            [EQ-MEAS-GUM-060].

        """
        post = scale_prior_posterior(readings, prior)
        mus, mass = dense_grid(readings, prior.log_density, rows, cols)
        xbar = post.mean
        grid_mean = math.fsum(m * mu for m, mu in zip(mass, mus, strict=True))
        grid_var = math.fsum(
            m * (mu - xbar) ** 2 for m, mu in zip(mass, mus, strict=True)
        )
        self.assertLess(abs(grid_mean - xbar), 1e-12)
        assert post.standard_deviation is not None
        self.assertLess(relative(math.sqrt(grid_var), post.standard_deviation), 1e-6)
        step = mus[1] - mus[0]
        running = 0.0
        worst = 0.0
        checked = 0
        d = 1e-3 * post.scale
        for j, m in enumerate(mass):
            running += m
            edge = mus[j] + 0.5 * step
            if j % 5 == 0 and abs(edge - xbar) < 10.0 * post.scale:
                slope = (post.pdf(edge + d) - post.pdf(edge - d)) / (2.0 * d)
                corrected = running + step * step / 24.0 * slope
                worst = max(worst, abs(corrected - post.cdf(edge)))
                checked += 1
        self.assertGreater(checked, 5)
        self.assertLess(worst, 1e-6)
        low, high = post.interval(0.95)
        self.assertLess(abs(post.cdf(low) - 0.025), 1e-12)
        self.assertLess(abs(post.cdf(high) - 0.975), 1e-12)

    def test_half_normal_against_dense_grid(self) -> None:
        """Half-normal prior (scale 0.05), five readings: grid and mixture agree."""
        self.check(FX_03_TYPEA_T_READINGS, half_normal_prior(0.05), 300, 1201)

    def test_half_cauchy_against_dense_grid(self) -> None:
        """Half-Cauchy prior (scale 0.5), nine readings: grid and mixture agree."""
        self.check(NINE, half_cauchy_prior(0.5), 300, 1201)


def importance_estimates(
    readings: list[float], prior: ScalePrior, draws: int, seed: int
) -> tuple[float, float, float, float, float, float]:
    """Self-normalised importance estimates of ``E[(mu - xbar)^2]`` and a cdf.

    The proposal draws ``u = log sigma`` as ``centre + 0.5 t_5`` and
    ``mu | u ~ N(xbar, (1.4 sigma)^2 / n)``; weights are the unnormalised
    joint posterior over the proposal density.

    Args:
        readings: Readings.
        prior: Scale prior.
        draws: Number of draws.
        seed: Seed of the generator.

    Returns:
        The estimate and the standard error of ``E[(mu - xbar)^2]`` and of
        ``P(mu <= xbar + scale)``, and of ``E[mu] - xbar``.

    References:
        [EQ-MEAS-GUM-060].

    """
    n, xbar, ss = summary(readings)
    scale = math.sqrt(ss / ((n - 1) * n))
    centre = 0.5 * math.log(ss / (n - 1))
    gen = random.Random(seed)
    weights = []
    squares = []
    below = []
    shifts = []
    for _ in range(draws):
        t = gen.gauss(0.0, 1.0) / math.sqrt(gen.gammavariate(2.5, 2.0) / 5.0)
        u = centre + 0.5 * t
        sigma = math.exp(u)
        spread = 1.4 * sigma / math.sqrt(n)
        mu = gen.gauss(xbar, spread)
        log_q = (
            -3.0 * math.log1p(t * t / 5.0)
            - math.log(spread)
            - 0.5 * ((mu - xbar) / spread) ** 2
        )
        log_p = (
            prior.log_density(sigma)
            + u
            - n * u
            - 0.5 * (ss + n * (mu - xbar) ** 2) / sigma**2
        )
        weights.append(math.exp(log_p - log_q))
        squares.append((mu - xbar) ** 2)
        below.append(1.0 if mu <= xbar + scale else 0.0)
        shifts.append(mu - xbar)
    total = math.fsum(weights)

    def estimate(values: list[float]) -> tuple[float, float]:
        """Return the self-normalised estimate and its standard error.

        Args:
            values: The function of the draws.

        References:
            [REF-ROBERT-CASELLA-2004] (general reference, not re-read).

        """
        est = math.fsum(w * v for w, v in zip(weights, values, strict=True)) / total
        var = math.fsum(
            (w * (v - est)) ** 2 for w, v in zip(weights, values, strict=True)
        )
        return est, math.sqrt(var) / total

    sq, sq_se = estimate(squares)
    bl, bl_se = estimate(below)
    sh, sh_se = estimate(shifts)
    return sq, sq_se, bl, bl_se, sh, sh_se


class SamplerTests(unittest.TestCase):
    """Seeded samplers within a few Monte Carlo standard errors."""

    def test_importance_sampler_agrees_with_quadrature(self) -> None:
        """Importance sampling (seed 5, 40000 draws) within 4 standard errors."""
        for prior in (
            half_normal_prior(0.05),
            half_cauchy_prior(0.05),
            uniform_prior(),
        ):
            post = scale_prior_posterior(FX_03_TYPEA_T_READINGS, prior)
            sq, sq_se, bl, bl_se, sh, sh_se = importance_estimates(
                FX_03_TYPEA_T_READINGS, prior, 40000, 5
            )
            assert post.standard_deviation is not None
            self.assertLess(
                abs(sq - post.standard_deviation**2), 4.0 * sq_se, msg=prior.kind
            )
            self.assertLess(
                abs(bl - post.cdf(post.mean + post.scale)), 4.0 * bl_se, msg=prior.kind
            )
            self.assertLess(abs(sh), 4.0 * sh_se, msg=prior.kind)

    def test_library_sampler_agrees_with_quadrature(self) -> None:
        """``sample`` (seed 7, 40000 draws): fractions and variance."""
        for prior in (half_normal_prior(0.05), half_cauchy_prior(0.05)):
            post = scale_prior_posterior(FX_03_TYPEA_T_READINGS, prior)
            draws = post.sample(40000, 7)
            self.assertEqual(draws, post.sample(40000, 7))
            for x in (9.97, 10.006, 10.03):
                p = post.cdf(x)
                fraction = sum(d <= x for d in draws) / len(draws)
                se = math.sqrt(p * (1.0 - p) / len(draws))
                self.assertLess(abs(fraction - p), 4.0 * se, msg=f"{prior.kind} {x}")
            assert post.standard_deviation is not None
            mean = math.fsum(draws) / len(draws)
            var = math.fsum((d - mean) ** 2 for d in draws) / (len(draws) - 1)
            self.assertLess(
                abs(var - post.standard_deviation**2) / post.standard_deviation**2, 0.05
            )


class DistributionTests(unittest.TestCase):
    """The piecewise-linear distribution function and the shortest interval."""

    def test_uniform_cell_and_point_mass(self) -> None:
        """A uniform cell with a point mass: closed-form cdf and quantile."""
        dist = PiecewiseLinearCdf([(0.0, 1.0, 0.5), (0.5, 0.5, 0.5)])
        self.assertEqual(dist.cdf(-1.0), 0.0)
        self.assertAlmostEqual(dist.cdf(0.25), 0.125, places=14)
        self.assertAlmostEqual(dist.cdf(0.5), 0.25 + 0.5, places=14)
        self.assertEqual(dist.cdf(2.0), 1.0)
        self.assertAlmostEqual(dist.quantile(0.1), 0.2, places=14)
        self.assertEqual(dist.quantile(0.5), 0.5)
        self.assertAlmostEqual(dist.quantile(0.9), 0.5 + 0.15 / 0.5, places=14)
        with self.assertRaises(ValueError):
            PiecewiseLinearCdf([(0.0, 1.0, 0.0)])

    def test_shortest_interval_of_exponential_and_normal(self) -> None:
        """Exp(1): ``[0, -ln 0.05]``; N(0,1): ``+-1.959964`` from many cells."""
        count = 20000
        exp_cells = []
        for k in range(count):
            lo, hi = 12.0 * k / count, 12.0 * (k + 1) / count
            exp_cells.append((lo, hi, math.exp(-lo) - math.exp(-hi)))
        low, high = shortest_interval(PiecewiseLinearCdf(exp_cells), 0.95)
        self.assertLess(abs(low), 1e-3)
        self.assertLess(abs(high + math.log(0.05)), 1e-3)
        normal = []
        for k in range(count):
            lo, hi = -8.0 + 16.0 * k / count, -8.0 + 16.0 * (k + 1) / count
            normal.append(
                (
                    lo,
                    hi,
                    0.5
                    * (math.erf(hi / math.sqrt(2.0)) - math.erf(lo / math.sqrt(2.0))),
                )
            )
        low, high = shortest_interval(PiecewiseLinearCdf(normal), 0.95)
        self.assertLess(abs(high - 1.959963985), 1e-3)
        self.assertLess(abs(low + 1.959963985), 1e-3)


def linear(a: float, b: float) -> float:
    """Return the linear model ``3 a - 2 b + 1``.

    Args:
        a: First input.
        b: Second input.

    References:
        [EQ-MEAS-GUM-063]. No mathematical equation is evaluated.

    """
    return 3.0 * a - 2.0 * b + 1.0


def product(a: float, b: float) -> float:
    """Return ``a b``.

    Args:
        a: First input.
        b: Second input.

    References:
        [EQ-MEAS-GUM-063]. No mathematical equation is evaluated.

    """
    return a * b


class PropagationTests(unittest.TestCase):
    """Quadrature of the output posterior against exact and sampled values."""

    def test_linear_model_equals_linear_propagation_of_moments(self) -> None:
        """Linear ``f`` of two inputs: mean and sd at 1e-12 for two priors."""
        for prior in (half_normal_prior(0.1), half_cauchy_prior(0.1)):
            p1 = scale_prior_posterior(FIRST_READINGS, prior)
            p2 = scale_prior_posterior(SECOND_READINGS, prior)
            out = propagate_quadrature(linear, [p1, p2])
            m2a = p1.sigma_moment(2.0)
            m2b = p2.sigma_moment(2.0)
            assert m2a is not None and m2b is not None
            mean = 3.0 * p1.mean - 2.0 * p2.mean + 1.0
            sd = math.sqrt(9.0 * m2a / 8.0 + 4.0 * m2b / 8.0)
            assert out.mean is not None and out.standard_deviation is not None
            self.assertLess(abs(out.mean - mean), 1e-12, msg=prior.kind)
            self.assertLess(relative(out.standard_deviation, sd), 1e-12, msg=prior.kind)
            self.assertLess(max(out.truncated_mass), 1e-12)
            low, high = out.interval
            self.assertLess(abs(0.5 * (low + high) - mean), 2e-2 * sd)

    def test_single_linear_input_interval_is_the_equal_tail_interval(self) -> None:
        """``f = 5 - 2 x`` of one input: ends ``5 - 2 x`` of the 2.5/97.5 %."""
        post = scale_prior_posterior(FIRST_READINGS, half_cauchy_prior(0.1))
        out = propagate_quadrature(lambda x: 5.0 - 2.0 * x, [post])
        lo, hi = post.interval(0.95)
        width = 2.0 * (hi - lo)
        self.assertLess(abs(out.interval[0] - (5.0 - 2.0 * hi)), 1e-4 * width)
        self.assertLess(abs(out.interval[1] - (5.0 - 2.0 * lo)), 1e-4 * width)

    def test_product_moments_are_exact_for_independent_inputs(self) -> None:
        """``E[X1 X2] = m1 m2`` and the variance of a product of independents."""
        p1 = scale_prior_posterior(FIRST_READINGS, half_normal_prior(0.1))
        p2 = scale_prior_posterior(SECOND_READINGS, half_normal_prior(0.1))
        out = propagate_quadrature(product, [p1, p2])
        v1 = p1.sigma_moment(2.0)
        v2 = p2.sigma_moment(2.0)
        assert v1 is not None and v2 is not None
        v1, v2 = v1 / 8.0, v2 / 8.0
        mean = p1.mean * p2.mean
        var = (v1 + p1.mean**2) * (v2 + p2.mean**2) - mean**2
        assert out.mean is not None and out.standard_deviation is not None
        self.assertLess(relative(out.mean, mean), 1e-12)
        self.assertLess(relative(out.standard_deviation, math.sqrt(var)), 1e-12)

    def test_monotone_model_interval_against_exhaustive_scan(self) -> None:
        """``exp(X)``: cdf of ``Y`` is ``cdf_X(log y)``; shortest interval scan."""
        post = scale_prior_posterior(FIRST_READINGS, half_normal_prior(0.1))
        out = propagate_quadrature(lambda x: math.exp(x - 10.0), [post])
        for y in (0.9, 0.99, 1.0, 1.02, 1.1):
            exact = post.cdf(10.0 + math.log(y))
            self.assertLess(abs(out.distribution.cdf(y) - exact), 1e-5)
        best = math.inf
        steps = 100
        for i in range(1, steps):
            a = 0.05 * i / steps
            ends = (
                math.exp(post.quantile(a) - 10.0),
                math.exp(post.quantile(a + 0.95) - 10.0),
            )
            if ends[1] - ends[0] < best:
                best = ends[1] - ends[0]
                scan = ends
        self.assertLess(abs((out.interval[1] - out.interval[0]) - best) / best, 2e-3)
        self.assertLess(abs(out.interval[0] - scan[0]), 2e-3 * best)

    def test_quadrature_against_sampling_nonlinear(self) -> None:
        """Product and square: moments and interval within 4.5 MCSE of draws."""
        for prior in (half_normal_prior(0.1), half_cauchy_prior(0.1)):
            p1 = scale_prior_posterior(FIRST_READINGS, prior)
            p2 = scale_prior_posterior(SECOND_READINGS, prior)
            cases = (
                (product, [p1, p2]),
                (lambda x: x * x, [p1]),
            )
            for model, inputs in cases:
                out = propagate_quadrature(model, inputs)
                drawn = propagate_sampling(model, inputs, 50000, 5)
                assert out.mean is not None and out.standard_deviation is not None
                self.assertLess(abs(out.mean - drawn.mean), 4.5 * drawn.mean_mcse)
                self.assertLess(
                    abs(out.standard_deviation - drawn.standard_deviation),
                    4.5 * drawn.sd_mcse,
                )
                self.assertLess(
                    abs(out.interval[0] - drawn.interval[0]),
                    4.5 * drawn.interval_mcse[0],
                )
                self.assertLess(
                    abs(out.interval[1] - drawn.interval[1]),
                    4.5 * drawn.interval_mcse[1],
                )

    def test_infinite_variance_input_has_no_moments(self) -> None:
        """Uniform ``n = 3``: moments are ``None``; the interval is the Cauchy one."""
        readings = [1.0, 2.0, 4.0]
        n, xbar, ss = summary(readings)
        post = scale_prior_posterior(readings, uniform_prior())
        out = propagate_quadrature(lambda x: 2.0 * x, [post])
        self.assertIsNone(out.mean)
        self.assertIsNone(out.standard_deviation)
        half = 2.0 * math.sqrt(ss / n) * math.tan(0.475 * math.pi)
        length = out.interval[1] - out.interval[0]
        self.assertLess(abs(length - 2.0 * half) / (2.0 * half), 3e-4)
        # the ends are ill-conditioned (the length is flat near its minimum),
        # so they are checked through the exact cdf instead
        self.assertLess(abs(post.cdf(0.5 * out.interval[0]) - 0.025), 1e-4)
        self.assertLess(abs(post.cdf(0.5 * out.interval[1]) - 0.975), 1e-4)

    def test_input_count_and_draw_count_are_checked(self) -> None:
        """Three inputs need sampling; short or invalid draws are refused."""
        post = scale_prior_posterior(FIRST_READINGS, half_normal_prior(0.1))
        with self.assertRaises(ValueError):
            propagate_quadrature(lambda a, b, c: a + b + c, [post, post, post])
        with self.assertRaises(ValueError):
            propagate_quadrature(lambda x: x, [])
        with self.assertRaises(ValueError):
            propagate_sampling(lambda x: x, [post], 100, 1)
        drawn = propagate_sampling(
            lambda a, b, c: a + b + c, [post, post, post], 2000, 1
        )
        self.assertLess(abs(drawn.mean - 3.0 * post.mean), 5.0 * drawn.mean_mcse)
        with self.assertRaises(ValueError):
            propagate_quadrature(lambda x: math.nan, [post])


class CoverageTests(unittest.TestCase):
    """Seeded simulation of the frequentist coverage of the interval."""

    def test_log_uniform_prior_with_linear_model_has_exact_coverage(self) -> None:
        """Reference prior, linear ``f``: coverage is 0.95 for any truth."""
        study = coverage_study(
            lambda x: 2.0 * x - 3.0,
            [10.0],
            [0.5],
            [8],
            [log_uniform_prior()],
            100,
            31,
        )
        self.assertEqual(study.truth, 17.0)
        self.assertLess(abs(study.coverage - 0.95), 4.0 * study.mcse + 1e-12)
        self.assertGreater(study.mean_width, 0.0)

    def test_half_cauchy_prior_with_square_model_coverage_is_reported(self) -> None:
        """Half-Cauchy prior, ``f = x^2``, one fixed truth: a bounded coverage."""
        study = coverage_study(
            lambda x: x * x,
            [10.0],
            [0.5],
            [8],
            [half_cauchy_prior(1.0)],
            100,
            32,
        )
        self.assertEqual(study.truth, 100.0)
        self.assertGreater(study.coverage, 0.85)
        self.assertGreater(study.mean_width, 0.0)

    def test_two_input_coverage_runs(self) -> None:
        """Two inputs, product model: the study returns a coverage in [0, 1]."""
        study = coverage_study(
            product,
            [10.0, 2.0],
            [0.5, 0.2],
            [6, 6],
            [half_normal_prior(1.0), half_normal_prior(1.0)],
            20,
            33,
            cells=60,
        )
        self.assertTrue(0.0 <= study.coverage <= 1.0)
        with self.assertRaises(ValueError):
            coverage_study(
                product, [1.0], [1.0, 1.0], [5], [half_normal_prior(1.0)], 10, 1
            )


if __name__ == "__main__":
    unittest.main()
