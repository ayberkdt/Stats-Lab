"""Tests for an inverse Gaussian shared frailty and a covariate-dependent variance.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a route
that does not use the code under test:

- the Laplace transform of the inverse Gaussian law and its moments
  ``E[Z^k exp(-s Z)]`` by numerical integration of a density written out in
  the test, the raw moments of the law (``1``, ``1 + theta``, ...), the
  polynomial recursion re-derived in the test, and the gamma closed form for
  a small variance;
- the marginal likelihood of a group by numerical integration of the product
  of the conditional record terms against the density of the frailty, the
  closed forms of a group of one record, the interval-censored likelihood of
  ``oot_interval_brownian`` for a vanishing variance, and central differences
  of the public log-likelihood for the scores;
- the fit against a Nelder-Mead maximization, second differences of the
  likelihood and the fit without frailty;
- the covariate model against the sum over groups of the public gamma
  likelihood of ``oot_frailty_imperfect`` and the common-variance gamma fit.

Simulations (a test-local sampler of the inverse Gaussian law and seeded
replications of the fit) are only compared within a stated number of Monte
Carlo standard errors and are never expected values.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-070],
    [EQ-MEAS-TRC-071], [EQ-MEAS-TRC-120], [EQ-MEAS-TRC-121],
    [EQ-MEAS-TRC-122], [EQ-MEAS-TRC-123], [EQ-MEAS-TRC-124].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    IntervalOotRecord,
    compare_frailty_laws,
    fit_frailty_weibull,
    fit_gamma_frailty_covariate,
    fit_interval_weibull,
    fit_inverse_gaussian_frailty,
    frailty_weibull_loglikelihood,
    gamma_frailty_covariate_loglikelihood,
    gamma_frailty_covariate_scores,
    interval_weibull_loglikelihood,
    inverse_gaussian_frailty_density,
    inverse_gaussian_frailty_loglikelihood,
    inverse_gaussian_frailty_moment,
    inverse_gaussian_frailty_scores,
)
from uncertis.measurement.traceability import oot_frailty_inverse_gaussian as ig_module
from uncertis.numerics import integrate
from uncertis.numerics.optimize import minimize_nelder_mead

CHECKS = [0.5 * k for k in range(1, 9)]
R = IntervalOotRecord

# a small data set with exact, interval, left-open and right-censored records
GROUPS = [
    [R(0.5, 1.0), R(1.5, 2.0), R(2.0, math.inf)],
    [R(1.0, 1.5), R(0.0, 0.5), R(0.5, 1.0)],
    [R(1.2, 1.2), R(0.5, 1.0), R(2.5, math.inf)],
    [R(0.8, 0.8), R(1.1, 1.1)],
]


def interval_of(t: float) -> IntervalOotRecord:
    """Return the check interval that contains a crossing time.

    Args:
        t: Crossing time.

    Returns:
        The interval record on the fixed checks.

    References:
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """
    prev = 0.0
    for c in CHECKS:
        if t <= c:
            return IntervalOotRecord(prev, c)
        prev = c
    return IntervalOotRecord(prev, math.inf)


def draw_ig(rng: random.Random, theta: float) -> float:
    """Draw an inverse Gaussian variate of mean one and variance ``theta``.

    Args:
        rng: Random source.
        theta: Variance.

    Returns:
        A variate by the classical transformation with multiple roots (not
        read here; its mean, variance and Laplace transform are checked by
        :meth:`InverseGaussianLawTests.test_sampler_moments_and_laplace`).

    References:
        [EQ-MEAS-TRC-120]. Simulation, not an expected value.

    """
    nu = rng.gauss(0.0, 1.0) ** 2
    x = 1.0 + theta * nu / 2.0 - theta / 2.0 * math.sqrt(4.0 * nu / theta + nu * nu)
    return x if rng.random() <= 1.0 / (1.0 + x) else 1.0 / x


def draw_groups(
    rng: random.Random,
    n_groups: int,
    size: int,
    eta: float,
    beta: float,
    theta: float,
) -> list[list[IntervalOotRecord]]:
    """Draw interval records of groups that share an inverse Gaussian frailty.

    Args:
        rng: Random source.
        n_groups: Number of groups.
        size: Records per group.
        eta: Conditional scale.
        beta: Conditional shape.
        theta: Variance of the frailty.

    Returns:
        The groups; a time is ``eta (E / Z)^(1 / beta)`` with ``E`` standard
        exponential and ``Z`` inverse Gaussian of mean one.

    References:
        [EQ-MEAS-TRC-121]. Simulation by the definition of the model.

    """
    out = []
    for _ in range(n_groups):
        z = draw_ig(rng, theta)
        group = []
        for _ in range(size):
            t = eta * (-math.log(1.0 - rng.random()) / z) ** (1.0 / beta)
            group.append(interval_of(t))
        out.append(group)
    return out


def density(z: float, theta: float) -> float:
    """Return the inverse Gaussian density of mean one, written out here.

    Args:
        z: Positive point.
        theta: Variance.

    Returns:
        ``(2 pi theta z^3)^(-1/2) exp(-(z - 1)^2 / (2 theta z))``.

    References:
        [EQ-MEAS-TRC-120].

    """
    if z <= 0.0:
        return 0.0
    return math.exp(-((z - 1.0) ** 2) / (2.0 * theta * z)) / math.sqrt(
        2.0 * math.pi * theta * z**3
    )


def cumulative_hazard(t: float, eta: float, beta: float) -> float:
    """Return the Weibull cumulative hazard.

    Args:
        t: Time.
        eta: Scale.
        beta: Shape.

    Returns:
        ``(t / eta)^beta``.

    References:
        [EQ-MEAS-TRC-030].

    """
    return (t / eta) ** beta


def group_by_quadrature(
    group: list[IntervalOotRecord], eta: float, beta: float, theta: float
) -> float:
    """Return the marginal likelihood of one group by integrating the frailty.

    Args:
        group: Records of one group.
        eta: Scale.
        beta: Shape.
        theta: Variance of the inverse Gaussian frailty.

    Returns:
        ``E[prod_i term_i(Z)]`` as the integral of the product of the
        conditional record terms against the density of ``Z``.

    References:
        [EQ-MEAS-TRC-121]. Quadrature of the definition.

    """

    def integrand(z: float) -> float:
        """Return the density times the conditional likelihood.

        Args:
            z: Frailty value.

        Returns:
            The integrand at ``z``.

        References:
            [EQ-MEAS-TRC-121].

        """
        prod = 1.0
        for r in group:
            if r.lower == r.upper:
                h = beta / eta * (r.lower / eta) ** (beta - 1.0)
                prod *= z * h * math.exp(-z * cumulative_hazard(r.lower, eta, beta))
            elif math.isinf(r.upper):
                prod *= math.exp(-z * cumulative_hazard(r.lower, eta, beta))
            else:
                prod *= math.exp(-z * cumulative_hazard(r.lower, eta, beta)) - math.exp(
                    -z * cumulative_hazard(r.upper, eta, beta)
                )
        return density(z, theta) * prod

    return integrate(integrand, 0.0, math.inf, rel_tol=1e-12).value


def loglik_by_quadrature(
    groups: list[list[IntervalOotRecord]], eta: float, beta: float, theta: float
) -> float:
    """Return the marginal log-likelihood by quadrature over the frailty.

    Args:
        groups: The groups.
        eta: Scale.
        beta: Shape.
        theta: Variance.

    Returns:
        The sum of the logs of the group likelihoods.

    References:
        [EQ-MEAS-TRC-121].

    """
    return sum(math.log(group_by_quadrature(g, eta, beta, theta)) for g in groups)


def rel(a: float, b: float) -> float:
    """Return the relative difference.

    Args:
        a: First value.
        b: Second value.

    Returns:
        ``|a - b| / max(|b|, 1e-300)``.

    References:
        [EQ-MEAS-TRC-121]. No mathematical equation is evaluated.

    """
    return abs(a - b) / max(abs(b), 1e-300)


def phi(s: float, theta: float) -> float:
    """Return the Laplace transform of the inverse Gaussian law.

    Args:
        s: Argument.
        theta: Variance.

    Returns:
        ``exp((1 - sqrt(1 + 2 theta s)) / theta)``.

    References:
        [EQ-MEAS-TRC-120].

    """
    return math.exp((1.0 - math.sqrt(1.0 + 2.0 * theta * s)) / theta)


def polynomial_moment(k: int, s: float, theta: float) -> float:
    """Return ``E[Z^k exp(-s Z)]`` by the recursion re-derived in the test.

    ``M_(k+1) = -dM_k/ds`` with ``M_k = phi p_k(u)``, ``u = (1 + 2 theta s)^
    (-1/2)``, ``d u / d s = -theta u^3`` and ``d phi / d s = -u phi`` give
    ``p_(k+1) = u p_k + theta u^3 p_k'``; the coefficients are tracked as a
    dictionary of powers of ``u``.

    Args:
        k: Order.
        s: Argument.
        theta: Variance.

    Returns:
        The moment.

    References:
        [EQ-MEAS-TRC-120].

    """
    poly = {0: 1.0}
    for _ in range(k):
        nxt: dict[int, float] = {}
        for power, coef in poly.items():
            nxt[power + 1] = nxt.get(power + 1, 0.0) + coef
            nxt[power + 2] = nxt.get(power + 2, 0.0) + theta * power * coef
        poly = nxt
    u = (1.0 + 2.0 * theta * s) ** -0.5
    return phi(s, theta) * sum(c * u**p for p, c in poly.items())


class InverseGaussianLawTests(unittest.TestCase):
    """The Laplace transform, its derivatives and the density."""

    def test_density_has_mean_one_and_variance_theta(self) -> None:
        """The written-out density integrates to one with mean 1, variance theta.

        This also pins the parameterization: the variance is ``theta``.

        References:
            [EQ-MEAS-TRC-120].

        """
        for theta in (0.05, 0.7, 3.0):
            total = integrate(
                lambda z, th=theta: density(z, th), 0.0, math.inf, rel_tol=1e-12
            )
            mean = integrate(
                lambda z, th=theta: z * density(z, th), 0.0, math.inf, rel_tol=1e-12
            )
            var = integrate(
                lambda z, th=theta: (z - 1.0) ** 2 * density(z, th),
                0.0,
                math.inf,
                rel_tol=1e-12,
            )
            self.assertLess(abs(total.value - 1.0), 1e-9)
            self.assertLess(abs(mean.value - 1.0), 1e-9)
            self.assertLess(abs(var.value - theta), 1e-9 * (1.0 + theta))
            for z in (0.3, 1.0, 2.2):
                self.assertLess(
                    rel(inverse_gaussian_frailty_density(z, theta), density(z, theta)),
                    1e-13,
                )
        self.assertEqual(inverse_gaussian_frailty_density(0.0, 0.5), 0.0)

    def test_laplace_transform_equals_the_integral_of_the_density(self) -> None:
        """``E exp(-s Z)`` equals the closed form ``exp((1 - w) / theta)``.

        References:
            [EQ-MEAS-TRC-120].

        """
        for theta in (0.05, 0.7, 3.0):
            for s in (0.0, 0.01, 0.3, 2.0, 25.0):
                want = integrate(
                    lambda z, s=s, th=theta: math.exp(-s * z) * density(z, th),
                    0.0,
                    math.inf,
                    rel_tol=1e-12,
                ).value
                got = inverse_gaussian_frailty_moment(s, theta)
                self.assertLess(rel(got, want), 1e-9)
                self.assertLess(rel(got, phi(s, theta)), 1e-13)

    def test_moments_equal_the_integrals_and_the_recursion(self) -> None:
        """``E[Z^k exp(-s Z)]`` for ``k`` up to 6 against quadrature and recursion.

        References:
            [EQ-MEAS-TRC-120].

        """
        for theta in (0.05, 0.7, 3.0):
            for s in (0.0, 0.3, 2.0):
                for k in range(7):
                    want = integrate(
                        lambda z, k=k, s=s, th=theta: (
                            z**k * math.exp(-s * z) * density(z, th)
                        ),
                        0.0,
                        math.inf,
                        rel_tol=1e-12,
                    ).value
                    got = inverse_gaussian_frailty_moment(s, theta, k)
                    self.assertLess(rel(got, want), 1e-8)
                    self.assertLess(rel(got, polynomial_moment(k, s, theta)), 1e-12)

    def test_raw_moments_at_zero(self) -> None:
        """At ``s = 0``: ``1``, ``1 + theta`` and ``1 + 3 theta + 3 theta^2``.

        The raw moments of the law (classical, not read) are written out
        here; the polynomial of the module must reproduce them.

        References:
            [EQ-MEAS-TRC-120].

        """
        for theta in (0.05, 0.7, 3.0):
            self.assertLess(
                abs(inverse_gaussian_frailty_moment(0.0, theta, 1) - 1), 1e-13
            )
            self.assertLess(
                rel(inverse_gaussian_frailty_moment(0.0, theta, 2), 1.0 + theta), 1e-13
            )
            self.assertLess(
                rel(
                    inverse_gaussian_frailty_moment(0.0, theta, 3),
                    1.0 + 3.0 * theta + 3.0 * theta**2,
                ),
                1e-13,
            )

    def test_derivative_in_s_is_minus_the_next_moment(self) -> None:
        """Central differences in ``s`` of ``M_k`` equal ``-M_(k+1)``.

        References:
            [EQ-MEAS-TRC-120].

        """
        theta = 0.9
        for k in range(5):
            for s in (0.2, 1.5):
                h = 1e-5 * s
                diff = (
                    inverse_gaussian_frailty_moment(s + h, theta, k)
                    - inverse_gaussian_frailty_moment(s - h, theta, k)
                ) / (2.0 * h)
                want = -inverse_gaussian_frailty_moment(s, theta, k + 1)
                self.assertLess(rel(diff, want), 1e-7)

    def test_many_orders_do_not_overflow(self) -> None:
        """An order of 150 stays finite and equals the recursion in log scale.

        References:
            [EQ-MEAS-TRC-120].

        """
        value = inverse_gaussian_frailty_moment(40.0, 0.4, 150)
        self.assertTrue(0.0 <= value < math.inf)
        self.assertLess(
            rel(
                inverse_gaussian_frailty_moment(3.0, 0.4, 40),
                polynomial_moment(40, 3.0, 0.4),
            ),
            1e-10,
        )

    def test_small_variance_differs_from_the_gamma_at_second_order(self) -> None:
        """``log phi - log S_gamma`` is ``-theta^2 H^3 / 6`` to leading order.

        Both laws have mean one and variance ``theta``, so their Laplace
        transforms ``exp(-H + theta H^2 / 2 - c theta^2 H^3)`` agree to first
        order in ``theta``; the second-order constant is ``1/2`` for the
        inverse Gaussian and ``1/3`` for the gamma law (series expansion
        carried out here).

        References:
            [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-120].

        """
        h = 1.3
        for theta in (1e-2, 1e-3):
            ig = math.log(inverse_gaussian_frailty_moment(h, theta))
            gamma = -math.log1p(theta * h) / theta
            self.assertLess(abs(ig - gamma + theta**2 * h**3 / 6.0), 5.0 * theta**3)
            self.assertLess(abs(ig - gamma), 0.2 * theta * h**2)

    def test_sampler_moments_and_laplace(self) -> None:
        """The test sampler has mean one, variance theta and the Laplace transform.

        Within four Monte Carlo standard errors (``n = 20000``, seed 9); this
        validates the sampler used for the simulated records, it is not an
        expected value of anything else.

        References:
            [EQ-MEAS-TRC-120].

        """
        rng = random.Random(9)
        theta = 0.8
        n = 20000
        z = [draw_ig(rng, theta) for _ in range(n)]
        mean = math.fsum(z) / n
        var = math.fsum((a - mean) ** 2 for a in z) / (n - 1)
        se_mean = math.sqrt(theta / n)
        # variance of the sample variance: (m4 - var^2) / n with the fourth
        # central moment of the sample
        m4 = math.fsum((a - mean) ** 4 for a in z) / n
        se_var = math.sqrt((m4 - var * var) / n)
        self.assertLess(abs(mean - 1.0), 4.0 * se_mean)
        self.assertLess(abs(var - theta), 4.0 * se_var)
        s = 0.7
        e = [math.exp(-s * a) for a in z]
        e_mean = math.fsum(e) / n
        e_se = math.sqrt(math.fsum((a - e_mean) ** 2 for a in e) / (n - 1) / n)
        self.assertLess(abs(e_mean - phi(s, theta)), 4.0 * e_se)


class InverseGaussianLikelihoodTests(unittest.TestCase):
    """Marginal likelihood of groups with a shared inverse Gaussian frailty."""

    def test_marginal_equals_quadrature_over_the_frailty(self) -> None:
        """The signed expansion equals the integral over the frailty.

        References:
            [EQ-MEAS-TRC-121].

        """
        for eta, beta, theta in [
            (1.8, 1.7, 0.3),
            (1.8, 1.7, 1.0),
            (2.5, 0.8, 2.5),
            (1.1, 3.2, 0.05),
        ]:
            got = inverse_gaussian_frailty_loglikelihood(GROUPS, eta, beta, theta)
            want = loglik_by_quadrature(GROUPS, eta, beta, theta)
            self.assertLess(rel(got, want), 1e-10)

    def test_group_with_many_exact_times_equals_quadrature(self) -> None:
        """Thirty exact times in one group (order 30) against the integral.

        References:
            [EQ-MEAS-TRC-121].

        """
        rng = random.Random(5)
        times = [2.0 * (-math.log(1.0 - rng.random())) ** (1 / 1.8) for _ in range(30)]
        group = [R(t, t) for t in times]
        got = inverse_gaussian_frailty_loglikelihood([group], 2.0, 1.8, 0.3)
        want = loglik_by_quadrature([group], 2.0, 1.8, 0.3)
        self.assertLess(rel(got, want), 1e-9)

    def test_group_of_one_record_has_closed_forms(self) -> None:
        """One record: ``phi(H)``, a difference of two ``phi`` and ``h phi / w``.

        Written out from the Laplace transform and the first moment
        ``E[Z exp(-s Z)] = phi(s) / sqrt(1 + 2 theta s)`` (checked by
        quadrature in the law tests).

        References:
            [EQ-MEAS-TRC-121].

        """
        eta, beta, theta = 1.6, 2.2, 0.7
        cens = inverse_gaussian_frailty_loglikelihood(
            [[R(1.3, math.inf)]], eta, beta, theta
        )
        self.assertLess(
            abs(cens - math.log(phi(cumulative_hazard(1.3, eta, beta), theta))), 1e-13
        )
        inter = inverse_gaussian_frailty_loglikelihood(
            [[R(0.7, 1.9)]], eta, beta, theta
        )
        want = phi(cumulative_hazard(0.7, eta, beta), theta) - phi(
            cumulative_hazard(1.9, eta, beta), theta
        )
        self.assertLess(abs(inter - math.log(want)), 1e-13)
        t = 1.4
        hh = cumulative_hazard(t, eta, beta)
        dens = (
            beta
            / eta
            * (t / eta) ** (beta - 1.0)
            * phi(hh, theta)
            / math.sqrt(1.0 + 2.0 * theta * hh)
        )
        exact = inverse_gaussian_frailty_loglikelihood([[R(t, t)]], eta, beta, theta)
        self.assertLess(abs(exact - math.log(dens)), 1e-13)

    def test_zero_variance_is_the_interval_likelihood(self) -> None:
        """At ``theta = 0`` and in the limit the likelihood is the ordinary one.

        The difference falls by ten with ``theta`` (a first-order limit), which
        a likelihood that did not tend to the Weibull one would not do.

        References:
            [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-121].

        """
        eta, beta = 1.8, 1.7
        flat = [r for g in GROUPS for r in g]
        want = interval_weibull_loglikelihood(flat, eta, beta)
        self.assertLess(
            rel(inverse_gaussian_frailty_loglikelihood(GROUPS, eta, beta, 0.0), want),
            1e-12,
        )
        diffs = []
        for theta in (1e-4, 1e-5, 1e-6):
            got = inverse_gaussian_frailty_loglikelihood(GROUPS, eta, beta, theta)
            diffs.append(got - want)
        self.assertGreater(abs(diffs[0]), 1e-4)
        self.assertLess(abs(diffs[0] / diffs[1] - 10.0), 0.01)
        self.assertLess(abs(diffs[1] / diffs[2] - 10.0), 0.01)
        tiny = inverse_gaussian_frailty_loglikelihood(GROUPS, eta, beta, 1e-9)
        self.assertLess(abs(tiny - want), 1e-6)
        # the first-order term does not depend on the law of the frailty: the
        # gamma likelihood has the same slope in theta
        gamma = [
            frailty_weibull_loglikelihood(GROUPS, eta, beta, th) - want
            for th in (1e-5, 1e-6)
        ]
        self.assertLess(abs(diffs[1] / gamma[0] - 1.0), 1e-3)
        self.assertLess(abs(diffs[2] / gamma[1] - 1.0), 1e-3)

    def test_scores_equal_central_differences(self) -> None:
        """The analytic scores equal central differences of the likelihood.

        The data hold exact, interval, left-open and right-censored records,
        so every branch of the score is exercised.

        References:
            [EQ-MEAS-TRC-121].

        """
        for eta, beta, theta in [(1.8, 1.7, 0.3), (2.4, 0.9, 1.5), (1.2, 2.6, 0.02)]:
            scores = inverse_gaussian_frailty_scores(GROUPS, eta, beta, theta)
            x = [math.log(eta), math.log(beta), math.log(theta)]
            h = 1e-6
            for i in range(3):
                up = list(x)
                dn = list(x)
                up[i] += h
                dn[i] -= h
                lu = inverse_gaussian_frailty_loglikelihood(
                    GROUPS, math.exp(up[0]), math.exp(up[1]), math.exp(up[2])
                )
                ld = inverse_gaussian_frailty_loglikelihood(
                    GROUPS, math.exp(dn[0]), math.exp(dn[1]), math.exp(dn[2])
                )
                diff = (lu - ld) / (2.0 * h)
                self.assertLess(abs(scores[i] - diff), 1e-6 * (1.0 + abs(diff)))

    def test_scores_with_a_large_exact_group(self) -> None:
        """The order-30 group has scores equal to central differences too.

        References:
            [EQ-MEAS-TRC-121].

        """
        rng = random.Random(5)
        times = [2.0 * (-math.log(1.0 - rng.random())) ** (1 / 1.8) for _ in range(30)]
        groups = [[R(t, t) for t in times], [R(1.0, 2.0), R(2.0, math.inf)]]
        point = (2.1, 1.7, 0.4)
        scores = inverse_gaussian_frailty_scores(groups, *point)
        x = [math.log(v) for v in point]
        for i in range(3):
            up = list(x)
            dn = list(x)
            up[i] += 1e-6
            dn[i] -= 1e-6
            lu = inverse_gaussian_frailty_loglikelihood(
                groups, *(math.exp(v) for v in up)
            )
            ld = inverse_gaussian_frailty_loglikelihood(
                groups, *(math.exp(v) for v in dn)
            )
            diff = (lu - ld) / 2e-6
            self.assertLess(abs(scores[i] - diff), 1e-6 * (1.0 + abs(diff)))

    def test_groups_of_eight_interval_records_are_evaluated(self) -> None:
        """Eight records on checks every 0.5 equal the integral over the frailty.

        Five seeded groups of eight (truth ``eta = 2``, ``beta = 1.8``,
        ``theta = 0.6``) were refused when the guard was ``1e-7``; at
        ``1e-9`` they are evaluated and agree with the quadrature to 1e-6
        absolute (the error at the guard is of the order of ``1e-8``).

        References:
            [EQ-MEAS-TRC-121].

        """
        rng = random.Random(8)
        for _ in range(5):
            groups = draw_groups(rng, 1, 8, 2.0, 1.8, 0.6)
            got = inverse_gaussian_frailty_loglikelihood(groups, 2.0, 1.8, 0.6)
            want = loglik_by_quadrature(groups, 2.0, 1.8, 0.6)
            self.assertLess(abs(got - want), 1e-6)

    def test_density_at_a_huge_argument_is_zero(self) -> None:
        """The density of a point beyond ``1e100`` is zero and does not overflow.

        References:
            [EQ-MEAS-TRC-120].

        """
        self.assertEqual(inverse_gaussian_frailty_density(1e103, 0.5), 0.0)
        self.assertEqual(inverse_gaussian_frailty_density(1e300, 0.5), 0.0)

    def test_refuses_what_it_cannot_evaluate(self) -> None:
        """Large groups, cancelling groups and bad input are refused.

        References:
            [EQ-MEAS-TRC-121].

        """
        big = [[R(1.0, 1.0001)] * 17]
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_loglikelihood(big, 1.0, 1.0, 0.5)
        narrow = [[R(1.0, 1.0 + 1e-4)] * 6]
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_loglikelihood(narrow, 1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_loglikelihood([], 1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_loglikelihood(GROUPS, -1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_loglikelihood(GROUPS, 1.0, 1.0, -0.5)
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_scores(GROUPS, 1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            fit_inverse_gaussian_frailty(GROUPS, theta=-1.0)
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_moment(-1.0, 0.5)
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_moment(1.0, 0.0)
        with self.assertRaises(ValueError):
            inverse_gaussian_frailty_moment(1.0, 0.5, -1)


class InverseGaussianFitTests(unittest.TestCase):
    """Maximum-likelihood fit with the frailty variance."""

    def test_fit_is_a_maximum_with_the_inverse_second_differences(self) -> None:
        """Zero scores, no better neighbour, Nelder-Mead and the covariance.

        References:
            [EQ-MEAS-TRC-122].

        """
        groups = draw_groups(random.Random(5), 40, 3, 2.0, 1.8, 0.6)
        fit = fit_inverse_gaussian_frailty(groups)
        self.assertFalse(fit.at_boundary)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.n_starts, 3)
        self.assertGreaterEqual(fit.n_agree, 1)
        self.assertLess(fit.gradient_norm, 1e-6)

        def value(x: list[float]) -> float:
            """Return the log-likelihood at ``(log eta, log beta, log theta)``.

            Args:
                x: The parameters on the log scale.

            Returns:
                The marginal log-likelihood.

            References:
                [EQ-MEAS-TRC-121].

            """
            return inverse_gaussian_frailty_loglikelihood(
                groups, math.exp(x[0]), math.exp(x[1]), math.exp(x[2])
            )

        x0 = [math.log(fit.eta), math.log(fit.beta), math.log(fit.theta)]
        self.assertLess(abs(value(x0) - fit.loglik), 1e-10)
        for i in range(3):
            for step in (1e-3, -1e-3):
                p = list(x0)
                p[i] += step
                self.assertLess(value(p), fit.loglik)
        res = minimize_nelder_mead(
            lambda v: -value(list(v)),
            [t + 0.1 for t in x0],
            tolerance=1e-14,
            max_evaluations=12000,
        )
        self.assertLess(abs(fit.loglik + res.value), 1e-7)
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        h = 1e-3
        hess = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                total = 0.0
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    p = list(x0)
                    p[i] += si * h
                    p[j] += sj * h
                    total += value(p) * si * sj
                hess[i][j] = total / (4.0 * h * h)
        info = [[-v for v in row] for row in hess]
        cov = fit.covariance
        assert cov is not None
        for i in range(3):
            for j in range(3):
                prod = sum(cov[i][k] * info[k][j] for k in range(3))
                self.assertLess(abs(prod - (1.0 if i == j else 0.0)), 2e-4)
        self.assertGreater(fit.lr_statistic, 3.84)

    def test_marginal_survival_equals_the_frailty_average(self) -> None:
        """``exp((1 - w) / theta)`` equals ``E exp(-Z H)`` by quadrature.

        References:
            [EQ-MEAS-TRC-120].

        """
        groups = draw_groups(random.Random(5), 40, 3, 2.0, 1.8, 0.6)
        fit = fit_inverse_gaussian_frailty(groups)
        for t in (0.3, 1.0, 2.7, 6.0):
            h = cumulative_hazard(t, fit.eta, fit.beta)
            want = group_by_quadrature([R(t, math.inf)], fit.eta, fit.beta, fit.theta)
            self.assertLess(rel(fit.survival(t), want), 1e-9)
            self.assertLess(
                abs(fit.conditional_survival(t, 1.3) - math.exp(-1.3 * h)), 1e-15
            )
        self.assertEqual(fit.survival(0.0), 1.0)

    def test_held_variance_tends_to_the_interval_fit(self) -> None:
        """With the variance held near zero the fit is the ordinary fit.

        References:
            [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-122].

        """
        groups = draw_groups(random.Random(5), 40, 3, 2.0, 1.8, 0.6)
        flat = [r for g in groups for r in g]
        base = fit_interval_weibull(flat)
        zero = fit_inverse_gaussian_frailty(groups, theta=0.0)
        self.assertTrue(zero.theta_held)
        self.assertLess(rel(zero.eta, base.eta), 1e-12)
        self.assertLess(rel(zero.beta, base.beta), 1e-12)
        self.assertLess(rel(zero.loglik, base.loglik), 1e-12)
        gaps = []
        for theta in (1e-3, 1e-4, 1e-5):
            fit = fit_inverse_gaussian_frailty(groups, theta=theta)
            self.assertTrue(fit.converged)
            self.assertLess(fit.gradient_norm, 1e-6)
            self.assertTrue(any("one start" in n for n in fit.notes))
            gaps.append(abs(math.log(fit.eta / base.eta)))
        self.assertLess(abs(gaps[0] / gaps[1] - 10.0), 0.2)
        self.assertLess(abs(gaps[1] / gaps[2] - 10.0), 0.2)

    def test_negative_dependence_gives_a_confirmed_boundary(self) -> None:
        """Antithetic pairs have no shared frailty: the fit is the interval fit.

        The boundary is reported as such, with a slope of the log-likelihood
        in ``theta`` at zero that is not positive; a window that a missed
        interior maximum would break.

        References:
            [EQ-MEAS-TRC-122].

        """
        rng = random.Random(1)
        groups = []
        for _ in range(30):
            u = rng.random()
            groups.append(
                [
                    interval_of(2.0 * (-math.log(1.0 - v)) ** (1.0 / 1.8))
                    for v in (u, 1.0 - u)
                ]
            )
        fit = fit_inverse_gaussian_frailty(groups)
        base = fit_interval_weibull([r for g in groups for r in g])
        self.assertTrue(fit.at_boundary)
        self.assertEqual(fit.theta, 0.0)
        self.assertLess(rel(fit.eta, base.eta), 1e-12)
        self.assertLess(rel(fit.beta, base.beta), 1e-12)
        self.assertEqual(fit.lr_statistic, 0.0)
        self.assertIsNotNone(fit.boundary_slope)
        assert fit.boundary_slope is not None
        self.assertLess(fit.boundary_slope, 0.0)
        self.assertTrue(fit.converged)
        self.assertTrue(any("boundary" in n for n in fit.notes))

    def test_boundary_slope_is_the_difference_quotient_at_zero(self) -> None:
        """The slope at the boundary equals a one-sided quotient of the likelihood.

        References:
            [EQ-MEAS-TRC-122].

        """
        rng = random.Random(1)
        groups = []
        for _ in range(30):
            u = rng.random()
            groups.append(
                [
                    interval_of(2.0 * (-math.log(1.0 - v)) ** (1.0 / 1.8))
                    for v in (u, 1.0 - u)
                ]
            )
        fit = fit_inverse_gaussian_frailty(groups)
        assert fit.boundary_slope is not None
        quotient = (
            inverse_gaussian_frailty_loglikelihood(groups, fit.eta, fit.beta, 1e-5)
            - fit.loglik
        ) / 1e-5
        # the slope is at 1e-5 and the quotient averages 0 to 1e-5: they agree
        # to the curvature times 1e-5
        self.assertLess(abs(fit.boundary_slope - quotient), 1e-3 * abs(quotient))

        # an oracle that does not use the likelihood of the module: for any
        # frailty of mean one and variance theta, E f(Z) = f(1) + theta f''(1)
        # / 2 + O(theta^2), so the slope at zero is the sum over groups of
        # f_g''(1) / (2 f_g(1)) for the product of the conditional terms,
        # here with f'' by a central second difference
        def product(group: list[IntervalOotRecord], z: float) -> float:
            """Return the product of the conditional record terms at ``z``.

            Args:
                group: Records of one group.
                z: Frailty value.

            Returns:
                The conditional likelihood of the group.

            References:
                [EQ-MEAS-TRC-121].

            """
            prod = 1.0
            for r in group:
                lo = z * cumulative_hazard(r.lower, fit.eta, fit.beta)
                if math.isinf(r.upper):
                    prod *= math.exp(-lo)
                else:
                    hi = z * cumulative_hazard(r.upper, fit.eta, fit.beta)
                    prod *= math.exp(-lo) - math.exp(-hi)
            return prod

        h = 1e-3
        direct = sum(
            (product(g, 1.0 + h) - 2.0 * product(g, 1.0) + product(g, 1.0 - h))
            / (2.0 * h * h * product(g, 1.0))
            for g in groups
        )
        self.assertLess(abs(fit.boundary_slope - direct), 2e-3 * abs(direct))

    def test_no_convergence_is_claimed_at_the_edge_of_the_range(self) -> None:
        """Two groups that differ completely push the variance to the range limit.

        All records of one group are in ``(0.5, 1]`` and all of the other
        are still in tolerance at 4: the likelihood keeps rising with the
        variance up to the edge ``1e3`` of the search range. The fit must put
        the variance at the edge, report ``converged = False`` (a score is not
        small there, because the step is cut by the range), say so in the
        notes and give no covariance; a fit that reported a clean interior
        maximum here would fail this test.

        References:
            [EQ-MEAS-TRC-122].

        """
        groups = [[R(0.5, 1.0)] * 4, [R(4.0, math.inf)] * 4]
        fit = fit_inverse_gaussian_frailty(groups)
        self.assertFalse(fit.at_boundary)
        self.assertGreater(fit.theta, 0.99e3)
        self.assertFalse(fit.converged)
        self.assertGreater(fit.gradient_norm, 1e-6)
        self.assertIsNone(fit.covariance)
        self.assertTrue(any("upper edge" in n for n in fit.notes))
        self.assertTrue(any("did not converge" in n for n in fit.notes))

    def test_identical_times_are_not_reported_as_converged(self) -> None:
        """Six groups of three identical exact times end at the edge, unconverged.

        The likelihood keeps rising with the variance. The inverse Gaussian
        fit reports the edge, no convergence and a note that some starts
        ended lower; the comparison also says that the gamma fit of the same
        records did not converge (its largest score is above 1).

        References:
            [EQ-MEAS-TRC-122], [EQ-MEAS-TRC-123].

        """
        groups = [[R(t, t)] * 3 for t in (0.3, 1.0, 2.0, 3.0, 0.7, 1.5)]
        fit = fit_inverse_gaussian_frailty(groups)
        self.assertGreater(fit.theta, 0.99e3)
        self.assertFalse(fit.converged)
        self.assertEqual(fit.n_starts, 3)
        self.assertLess(fit.n_agree, fit.n_starts)
        self.assertTrue(any("smaller log-likelihood" in n for n in fit.notes))
        cmp = compare_frailty_laws(groups, (1.0,))
        self.assertFalse(cmp.gamma.converged and cmp.gamma.gradient_norm < 1e-6)
        self.assertTrue(any("gamma fit did not converge" in n for n in cmp.notes))
        self.assertTrue(
            any("inverse Gaussian fit did not converge" in n for n in cmp.notes)
        )

    def test_boundary_with_an_unknown_slope_is_not_converged(self) -> None:
        """A boundary whose slope cannot be evaluated is reported as unconfirmed.

        References:
            [EQ-MEAS-TRC-122].

        """
        groups = [[R(0.5, 1.0), R(1.0, 1.5)], [R(1.5, 2.0), R(2.0, math.inf)]]
        base = fit_interval_weibull([r for g in groups for r in g])
        fit = ig_module._boundary_fit(
            base, ig_module._prepare(groups), False, None, 1, 1
        )
        self.assertTrue(fit.at_boundary)
        self.assertFalse(fit.converged)
        self.assertTrue(any("could not be evaluated" in n for n in fit.notes))

    def test_seeded_estimates_and_standard_errors(self) -> None:
        """Seeded records with a known inverse Gaussian frailty.

        In ``R = 10`` replications of 30 groups of 4 records (truth ``eta =
        2``, ``beta = 1.8``, ``theta = 0.6``) every estimate of ``log eta``
        and ``log beta`` lies within four standard errors of the truth, the
        mean errors are within four Monte Carlo standard errors of zero, and
        the ratio ``r`` of the standard deviation of the estimates to the mean
        standard error has ``|log r|`` below two Monte Carlo errors of a log
        standard deviation (``1 / sqrt(2 (R - 1))`` each, normal
        approximation), that is ``r`` in (0.62, 1.60). The window is
        symmetric on the log scale and narrower than a factor of two
        (asserted), so a standard error that is wrong by a factor of two
        in either direction is outside it when the true ratio is near one;
        a ten percent error is not detected with 10 replications.

        References:
            [EQ-MEAS-TRC-122].

        """
        rng = random.Random(2026)
        truth = (math.log(2.0), math.log(1.8), math.log(0.6))
        reps = 10
        est: list[list[float]] = [[], [], []]
        ses: list[list[float]] = [[], [], []]
        for _ in range(reps):
            groups = draw_groups(rng, 30, 4, 2.0, 1.8, 0.6)
            fit = fit_inverse_gaussian_frailty(groups)
            self.assertFalse(fit.at_boundary)
            self.assertTrue(fit.converged)
            cov = fit.covariance
            assert cov is not None
            point = (math.log(fit.eta), math.log(fit.beta), math.log(fit.theta))
            for k in range(3):
                est[k].append(point[k])
                ses[k].append(math.sqrt(cov[k][k]))
        for k in range(2):
            for e, s in zip(est[k], ses[k], strict=True):
                self.assertLess(abs(e - truth[k]), 4.0 * s)
        for k in range(3):
            errors = [e - truth[k] for e in est[k]]
            mean = math.fsum(errors) / reps
            sd = math.sqrt(math.fsum((e - mean) ** 2 for e in errors) / (reps - 1))
            self.assertLess(abs(mean), 4.0 * sd / math.sqrt(reps))
            ratio = sd / (math.fsum(ses[k]) / reps)
            bound = 2.0 / math.sqrt(2.0 * (reps - 1))
            self.assertLess(bound, math.log(2.0))
            self.assertLess(abs(math.log(ratio)), bound)


def gamma_average(h: float, theta: float) -> float:
    """Return ``E exp(-Z h)`` for a gamma ``Z`` of mean one by quadrature.

    The integral of the gamma density is taken in ``w = z^theta``, which
    removes the singularity of the density at zero.

    Args:
        h: Cumulative hazard.
        theta: Variance of the gamma frailty.

    Returns:
        The integral.

    References:
        [EQ-MEAS-TRC-070].

    """
    shape = 1.0 / theta

    def integrand(w: float) -> float:
        """Return the transformed integrand.

        Args:
            w: Transformed frailty, ``z = w^theta``.

        Returns:
            Density times ``exp(-z h)`` times the Jacobian.

        References:
            [EQ-MEAS-TRC-070].

        """
        z = w**theta
        dens = math.exp(-z / theta) / (math.gamma(shape) * theta**shape)
        return theta * dens * math.exp(-z * h)

    return integrate(integrand, 0.0, math.inf, rel_tol=1e-12).value


class FrailtyLawComparisonTests(unittest.TestCase):
    """The gamma and the inverse Gaussian frailty on the same records."""

    def test_comparison_reports_both_fits_and_the_survival(self) -> None:
        """Log-likelihoods, their difference and the survival of a new instrument.

        The survival under each law equals the quadrature of ``E exp(-Z H)``
        against that law's own density (a Burr integral for the gamma law,
        the inverse Gaussian density for the other), and both fits are those
        of the two public fitting functions.

        References:
            [EQ-MEAS-TRC-123].

        """
        groups = draw_groups(random.Random(5), 40, 3, 2.0, 1.8, 0.6)
        times = (0.5, 1.0, 2.0, 4.0)
        cmp = compare_frailty_laws(groups, times)
        ig = fit_inverse_gaussian_frailty(groups)
        gm = fit_frailty_weibull(groups)
        self.assertEqual(cmp.loglik_inverse_gaussian, ig.loglik)
        self.assertEqual(cmp.loglik_gamma, gm.loglik)
        self.assertEqual(
            cmp.loglik_difference, cmp.loglik_inverse_gaussian - cmp.loglik_gamma
        )
        base = fit_interval_weibull([r for g in groups for r in g])
        self.assertLess(abs(cmp.loglik_none - base.loglik), 1e-10)
        self.assertEqual(cmp.times, times)
        for i, t in enumerate(times):
            h_ig = cumulative_hazard(t, ig.eta, ig.beta)
            want_ig = integrate(
                lambda z, h=h_ig: math.exp(-z * h) * density(z, ig.theta),
                0.0,
                math.inf,
                rel_tol=1e-12,
            ).value
            self.assertLess(rel(cmp.survival_inverse_gaussian[i], want_ig), 1e-9)
            h_gm = cumulative_hazard(t, gm.eta, gm.beta)
            want_gm = gamma_average(h_gm, gm.theta)
            self.assertLess(rel(cmp.survival_gamma[i], want_gm), 1e-9)
            self.assertLess(
                abs(
                    cmp.survival_none[i]
                    - math.exp(-cumulative_hazard(t, base.eta, base.beta))
                ),
                1e-10,
            )
        self.assertTrue(any("not nested" in n for n in cmp.notes))

    def test_comparison_says_when_both_laws_are_at_the_boundary(self) -> None:
        """Antithetic pairs: both fits are the fit without frailty.

        References:
            [EQ-MEAS-TRC-123].

        """
        rng = random.Random(1)
        groups = []
        for _ in range(30):
            u = rng.random()
            groups.append(
                [
                    interval_of(2.0 * (-math.log(1.0 - v)) ** (1.0 / 1.8))
                    for v in (u, 1.0 - u)
                ]
            )
        cmp = compare_frailty_laws(groups, (1.0,))
        self.assertTrue(cmp.gamma.at_boundary)
        self.assertTrue(cmp.inverse_gaussian.at_boundary)
        self.assertEqual(cmp.loglik_difference, 0.0)
        self.assertEqual(cmp.survival_gamma, cmp.survival_inverse_gaussian)
        self.assertTrue(any("both laws" in n for n in cmp.notes))
        with self.assertRaises(ValueError):
            compare_frailty_laws(groups, (-1.0,))


def draw_covariate_groups(
    rng: random.Random,
    covariates: list[float],
    size: int,
    eta: float,
    beta: float,
    a: float,
    b: float,
) -> list[list[IntervalOotRecord]]:
    """Draw groups with a gamma frailty of variance ``exp(a + b x_g)``.

    Args:
        rng: Random source.
        covariates: Covariate of each group.
        size: Records per group.
        eta: Conditional scale.
        beta: Conditional shape.
        a: Intercept of the log variance.
        b: Slope of the log variance.

    Returns:
        The groups.

    References:
        [EQ-MEAS-TRC-124]. Simulation by the definition of the model.

    """
    out = []
    for x in covariates:
        theta = math.exp(a + b * x)
        z = rng.gammavariate(1.0 / theta, theta)
        out.append(
            [
                interval_of(eta * (-math.log(1.0 - rng.random()) / z) ** (1.0 / beta))
                for _ in range(size)
            ]
        )
    return out


class GammaCovariateTests(unittest.TestCase):
    """Gamma frailty whose log variance is ``a + b x_g``."""

    def setUp(self) -> None:
        """Build one seeded data set with a variance that rises with ``x``.

        References:
            [EQ-MEAS-TRC-124]. No mathematical equation is evaluated.

        """
        self.x = [(i % 5 - 2) * 0.5 for i in range(50)]
        self.groups = draw_covariate_groups(
            random.Random(31), self.x, 4, 2.0, 1.8, math.log(0.5), 0.9
        )

    def test_likelihood_is_the_sum_of_the_gamma_group_likelihoods(self) -> None:
        """The sum over groups of the public gamma likelihood at ``theta_g``.

        References:
            [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-124].

        """
        eta, beta, a, b = 2.1, 1.7, math.log(0.4), 0.6
        got = gamma_frailty_covariate_loglikelihood(
            self.groups, self.x, eta, beta, a, b
        )
        want = sum(
            frailty_weibull_loglikelihood([g], eta, beta, math.exp(a + b * x))
            for g, x in zip(self.groups, self.x, strict=True)
        )
        self.assertLess(rel(got, want), 1e-12)
        # a zero slope is the common-variance gamma likelihood
        common = gamma_frailty_covariate_loglikelihood(
            self.groups, self.x, eta, beta, a, 0.0
        )
        self.assertLess(
            rel(common, frailty_weibull_loglikelihood(self.groups, eta, beta, 0.4)),
            1e-12,
        )

    def test_scores_equal_central_differences(self) -> None:
        """The scores in ``(log eta, log beta, a, b)`` equal central differences.

        References:
            [EQ-MEAS-TRC-124].

        """
        point = [math.log(2.1), math.log(1.7), math.log(0.4), 0.6]
        scores = gamma_frailty_covariate_scores(
            self.groups,
            self.x,
            math.exp(point[0]),
            math.exp(point[1]),
            point[2],
            point[3],
        )

        def value(v: list[float]) -> float:
            """Return the log-likelihood at ``(log eta, log beta, a, b)``.

            Args:
                v: The parameters.

            Returns:
                The marginal log-likelihood.

            References:
                [EQ-MEAS-TRC-124].

            """
            return gamma_frailty_covariate_loglikelihood(
                self.groups, self.x, math.exp(v[0]), math.exp(v[1]), v[2], v[3]
            )

        # the signed sums of a group lose a few digits, so the difference
        # step is 1e-4 (the truncation error of the central quotient is then
        # of the order 1e-8)
        for i in range(4):
            up = list(point)
            dn = list(point)
            up[i] += 1e-4
            dn[i] -= 1e-4
            diff = (value(up) - value(dn)) / 2e-4
            self.assertLess(abs(scores[i] - diff), 2e-6 * (1.0 + abs(diff)))

    def test_fit_is_a_maximum_and_nests_the_common_variance(self) -> None:
        """Zero scores, Nelder-Mead, and ``b = 0`` equal to the gamma fit.

        References:
            [EQ-MEAS-TRC-124].

        """
        fit = fit_gamma_frailty_covariate(self.groups, self.x)
        self.assertFalse(fit.at_boundary)
        self.assertTrue(fit.converged)
        self.assertLess(fit.gradient_norm, 1e-6)
        self.assertEqual(fit.n_starts, 4)

        def value(v: list[float]) -> float:
            """Return the log-likelihood at ``(log eta, log beta, a, b)``.

            Args:
                v: The parameters.

            Returns:
                The marginal log-likelihood.

            References:
                [EQ-MEAS-TRC-124].

            """
            return gamma_frailty_covariate_loglikelihood(
                self.groups, self.x, math.exp(v[0]), math.exp(v[1]), v[2], v[3]
            )

        x0 = [math.log(fit.eta), math.log(fit.beta), fit.a, fit.b]
        self.assertLess(abs(value(x0) - fit.loglik), 1e-10)
        for i in range(4):
            for step in (1e-3, -1e-3):
                p = list(x0)
                p[i] += step
                self.assertLess(value(p), fit.loglik)
        res = minimize_nelder_mead(
            lambda v: -value(list(v)),
            [t + 0.02 for t in x0],
            tolerance=1e-12,
            max_evaluations=600,
        )
        # a short simplex search from a nearby point does not beat the fit
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        # the nested fit with a common variance is the gamma fit
        gamma = fit_frailty_weibull(self.groups)
        held = fit_gamma_frailty_covariate(self.groups, self.x, b=0.0)
        self.assertTrue(held.b_held)
        self.assertLess(abs(held.loglik - gamma.loglik), 1e-7)
        self.assertLess(abs(held.a - math.log(gamma.theta)), 1e-4)
        assert fit.loglik_b_zero is not None
        self.assertLess(abs(fit.loglik_b_zero - gamma.loglik), 1e-7)
        stat = fit.lr_statistic_slope
        assert stat is not None
        self.assertAlmostEqual(stat, 2.0 * (fit.loglik - gamma.loglik), places=6)
        self.assertGreaterEqual(fit.loglik, gamma.loglik - 1e-9)
        self.assertAlmostEqual(
            fit.variance(0.5), math.exp(fit.a + 0.5 * fit.b), places=14
        )

    def test_constant_covariate_is_the_gamma_fit(self) -> None:
        """With the same covariate in every group the slope is not identified.

        Only the sum ``a + b x`` enters the likelihood, so the fit with ``b``
        free reaches the log-likelihood of the gamma fit (to ``1e-6``) with
        ``a + b x = log theta`` whatever the split between ``a`` and ``b``.
        Whether the singular information is reported as ``None`` or as a
        huge variance depends on rounding and is not asserted.

        References:
            [EQ-MEAS-TRC-124].

        """
        const = [1.0] * len(self.groups)
        fit = fit_gamma_frailty_covariate(self.groups, const)
        gamma = fit_frailty_weibull(self.groups)
        self.assertLess(abs(fit.loglik - gamma.loglik), 1e-6)
        self.assertLess(abs(fit.a + fit.b - math.log(gamma.theta)), 1e-3)

    def test_seeded_recovery_of_the_slope(self) -> None:
        """The slope of 0.9 is recovered within four standard errors.

        With 50 groups of four records the estimate of ``b`` and its standard
        error are those of this seed (one data set). The window ``|b - 0.9| <
        4 SE`` is wide, about (-1.6, 3.4), so the sign is asserted separately;
        the test fails for a slope that is negative or for a standard error
        that is much too small, not for a moderate bias.

        References:
            [EQ-MEAS-TRC-124].

        """
        fit = fit_gamma_frailty_covariate(self.groups, self.x)
        assert fit.covariance is not None
        se_b = math.sqrt(fit.covariance[3][3])
        self.assertGreater(fit.b, 0.0)
        self.assertLess(abs(fit.b - 0.9), 4.0 * se_b)
        se_a = math.sqrt(fit.covariance[2][2])
        self.assertLess(abs(fit.a - math.log(0.5)), 4.0 * se_a)

    def test_boundary_of_the_covariate_model_has_a_zero_statistic(self) -> None:
        """Antithetic pairs: the nested fit is the fit without frailty.

        The slope statistic is then ``0`` and not ``None``.

        References:
            [EQ-MEAS-TRC-124].

        """
        rng = random.Random(1)
        groups = []
        for _ in range(30):
            u = rng.random()
            groups.append(
                [
                    interval_of(2.0 * (-math.log(1.0 - v)) ** (1.0 / 1.8))
                    for v in (u, 1.0 - u)
                ]
            )
        x = [(i % 5 - 2) * 0.5 for i in range(30)]
        fit = fit_gamma_frailty_covariate(groups, x)
        self.assertTrue(fit.at_boundary)
        self.assertEqual(fit.loglik_b_zero, fit.loglik_no_frailty)
        self.assertEqual(fit.lr_statistic_slope, 0.0)
        held = fit_gamma_frailty_covariate(groups, x, b=0.5)
        self.assertIsNone(held.lr_statistic_slope)

    def test_refuses_bad_covariates(self) -> None:
        """One covariate per group is required, and it must be finite.

        References:
            [EQ-MEAS-TRC-124].

        """
        with self.assertRaises(ValueError):
            fit_gamma_frailty_covariate(self.groups, self.x[:-1])
        with self.assertRaises(ValueError):
            fit_gamma_frailty_covariate(self.groups, [math.inf] * len(self.groups))
        with self.assertRaises(ValueError):
            gamma_frailty_covariate_loglikelihood(
                self.groups, self.x, 2.0, 1.8, 20.0, 0.0
            )


if __name__ == "__main__":
    unittest.main()
