"""Tests for a shared gamma frailty and an imperfect check with downtime.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a route
that does not use the code under test: the marginal likelihood of a group by
numerical integration of the product of the conditional record terms against
the gamma density of the frailty, the closed form of a group of one record,
central differences of the public log-likelihood, the interval-censored
likelihood and fit of ``oot_interval_brownian`` for a vanishing frailty
variance, a Nelder-Mead maximization and second differences of the
likelihood, the expected cycle of the imperfect-check policy by a double sum
over the interval of the failure and the check that finds it (with the
undetected time from the density by quadrature), the perfect-check policy of
``oot_cure_checked`` and the classical age replacement of
``oot_noisy_replacement`` for a vanishing interval, and an exhaustive scan of
the cost rate over the age. Simulations are only compared within a stated
number of Monte Carlo standard errors and are never expected values.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-043],
    [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-063], [EQ-MEAS-TRC-070],
    [EQ-MEAS-TRC-071], [EQ-MEAS-TRC-072], [EQ-MEAS-TRC-073].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    AgeReplacementCosts,
    CheckedReplacementCosts,
    ImperfectCheckCosts,
    IntervalOotRecord,
    age_replacement_cost_rate,
    checked_age_replacement_cost_rate,
    checked_expected_cycle,
    fit_frailty_weibull,
    fit_interval_weibull,
    frailty_weibull_loglikelihood,
    frailty_weibull_scores,
    imperfect_checked_cost_rate,
    imperfect_checked_cycle,
    interval_weibull_loglikelihood,
    optimal_checked_age,
    optimal_imperfect_checked_age,
    simulate_imperfect_checked_replacement,
)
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


def draw_groups(
    rng: random.Random,
    n_groups: int,
    size: int,
    eta: float,
    beta: float,
    theta: float,
) -> list[list[IntervalOotRecord]]:
    """Draw interval records of groups that share a gamma frailty.

    Args:
        rng: Random source.
        n_groups: Number of groups.
        size: Records per group.
        eta: Conditional scale.
        beta: Conditional shape.
        theta: Variance of the frailty.

    Returns:
        The groups; a time is ``eta (E / Z)^(1 / beta)`` with ``E`` standard
        exponential and ``Z`` gamma of mean one and variance ``theta``.

    References:
        [EQ-MEAS-TRC-070]. Simulation by the definition of the model.

    """
    out = []
    for _ in range(n_groups):
        z = rng.gammavariate(1.0 / theta, theta)
        group = []
        for _ in range(size):
            t = eta * (-math.log(1.0 - rng.random()) / z) ** (1.0 / beta)
            group.append(interval_of(t))
        out.append(group)
    return out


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

    The integral of the gamma density times the product of the conditional
    record terms is taken in ``w = z^(1/theta)``, which removes the
    singularity of the density at zero for every variance.

    Args:
        group: Records of one group.
        eta: Scale.
        beta: Shape.
        theta: Frailty variance.

    Returns:
        ``E[prod_i term_i(Z)]``.

    References:
        [EQ-MEAS-TRC-070]. Quadrature of the definition.

    """
    shape = 1.0 / theta

    def integrand(w: float) -> float:
        """Return the transformed integrand.

        Args:
            w: Transformed frailty, ``z = w^theta``.

        Returns:
            Density times conditional likelihood times the Jacobian.

        References:
            [EQ-MEAS-TRC-070].

        """
        z = w**theta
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
        dens = math.exp(-z / theta) / (math.gamma(shape) * theta**shape)
        return theta * dens * prod

    return integrate(integrand, 0.0, math.inf, rel_tol=1e-12).value


def loglik_by_quadrature(
    groups: list[list[IntervalOotRecord]], eta: float, beta: float, theta: float
) -> float:
    """Return the marginal log-likelihood by quadrature over the frailty.

    Args:
        groups: The groups.
        eta: Scale.
        beta: Shape.
        theta: Frailty variance.

    Returns:
        The sum of the logs of the group likelihoods.

    References:
        [EQ-MEAS-TRC-070].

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
        [EQ-MEAS-TRC-070]. No mathematical equation is evaluated.

    """
    return abs(a - b) / max(abs(b), 1e-300)


class FrailtyLikelihoodTests(unittest.TestCase):
    """Marginal likelihood of groups with a shared gamma frailty."""

    def test_marginal_equals_quadrature_over_the_frailty(self) -> None:
        """The Laplace-transform sum equals the integral over the frailty.

        References:
            [EQ-MEAS-TRC-070].

        """
        for eta, beta, theta in [
            (1.8, 1.7, 0.3),
            (1.8, 1.7, 1.0),
            (2.5, 0.8, 2.5),
            (1.1, 3.2, 0.05),
        ]:
            got = frailty_weibull_loglikelihood(GROUPS, eta, beta, theta)
            want = loglik_by_quadrature(GROUPS, eta, beta, theta)
            self.assertLess(rel(got, want), 1e-11)

    def test_group_of_one_record_is_the_burr_marginal(self) -> None:
        """A single record has the closed-form marginal ``(1 + theta H)^-1/theta``.

        References:
            [EQ-MEAS-TRC-070].

        """
        eta, beta, theta = 1.6, 2.2, 0.7

        def marginal(t: float) -> float:
            """Return the marginal survival function.

            Args:
                t: Time.

            Returns:
                ``(1 + theta H(t))^(-1/theta)``.

            References:
                [EQ-MEAS-TRC-070].

            """
            return (1.0 + theta * cumulative_hazard(t, eta, beta)) ** (-1.0 / theta)

        cens = frailty_weibull_loglikelihood([[R(1.3, math.inf)]], eta, beta, theta)
        self.assertLess(abs(cens - math.log(marginal(1.3))), 1e-13)
        inter = frailty_weibull_loglikelihood([[R(0.7, 1.9)]], eta, beta, theta)
        self.assertLess(abs(inter - math.log(marginal(0.7) - marginal(1.9))), 1e-13)
        t = 1.4
        dens = (
            beta
            / eta
            * (t / eta) ** (beta - 1.0)
            * (1.0 + theta * cumulative_hazard(t, eta, beta)) ** (-1.0 / theta - 1.0)
        )
        exact = frailty_weibull_loglikelihood([[R(t, t)]], eta, beta, theta)
        self.assertLess(abs(exact - math.log(dens)), 1e-13)

    def test_zero_variance_is_the_interval_likelihood(self) -> None:
        """At ``theta = 0`` and in the limit the likelihood is the ordinary one.

        References:
            [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-070].

        """
        eta, beta = 1.8, 1.7
        flat = [r for g in GROUPS for r in g]
        want = interval_weibull_loglikelihood(flat, eta, beta)
        self.assertLess(
            rel(frailty_weibull_loglikelihood(GROUPS, eta, beta, 0.0), want), 1e-12
        )
        diffs = []
        for theta in (1e-4, 1e-5, 1e-6):
            got = frailty_weibull_loglikelihood(GROUPS, eta, beta, theta)
            diffs.append(got - want)
        # first order in theta: the difference falls by ten with theta
        self.assertGreater(abs(diffs[0]), 1e-4)
        self.assertLess(abs(diffs[0] / diffs[1] - 10.0), 0.01)
        self.assertLess(abs(diffs[1] / diffs[2] - 10.0), 0.01)
        tiny = frailty_weibull_loglikelihood(GROUPS, eta, beta, 1e-9)
        self.assertLess(abs(tiny - want), 1e-6)
        # a positive variance lowers the likelihood of these (weakly
        # clustered) records
        self.assertLess(diffs[0], 0.0)

    def test_scores_equal_central_differences(self) -> None:
        """The analytic scores equal central differences of the likelihood.

        References:
            [EQ-MEAS-TRC-071].

        """
        for eta, beta, theta in [(1.8, 1.7, 0.3), (2.4, 0.9, 1.5), (1.2, 2.6, 0.02)]:
            scores = frailty_weibull_scores(GROUPS, eta, beta, theta)
            x = [math.log(eta), math.log(beta), math.log(theta)]
            h = 1e-6
            for i in range(3):
                up = list(x)
                dn = list(x)
                up[i] += h
                dn[i] -= h
                lu = frailty_weibull_loglikelihood(
                    GROUPS, math.exp(up[0]), math.exp(up[1]), math.exp(up[2])
                )
                ld = frailty_weibull_loglikelihood(
                    GROUPS, math.exp(dn[0]), math.exp(dn[1]), math.exp(dn[2])
                )
                diff = (lu - ld) / (2.0 * h)
                self.assertLess(abs(scores[i] - diff), 1e-6 * (1.0 + abs(diff)))

    def test_refuses_what_it_cannot_evaluate(self) -> None:
        """Large groups, cancelling groups and bad input are refused.

        References:
            [EQ-MEAS-TRC-070].

        """
        big = [[R(1.0, 1.0001)] * 17]
        with self.assertRaises(ValueError):
            frailty_weibull_loglikelihood(big, 1.0, 1.0, 0.5)
        narrow = [[R(1.0, 1.0 + 1e-4)] * 6]
        with self.assertRaises(ValueError):
            frailty_weibull_loglikelihood(narrow, 1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            frailty_weibull_loglikelihood([], 1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            frailty_weibull_loglikelihood([[]], 1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            frailty_weibull_loglikelihood(GROUPS, -1.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            frailty_weibull_loglikelihood(GROUPS, 1.0, 1.0, -0.5)
        with self.assertRaises(ValueError):
            frailty_weibull_scores(GROUPS, 1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            fit_frailty_weibull(GROUPS, theta=-1.0)

    def test_identical_times_do_not_claim_convergence_with_a_large_score(self) -> None:
        """Six groups of three identical exact times: no false convergence.

        The likelihood keeps rising with the variance and the evaluation is
        refused beyond about ``theta = 70`` (the terms of a group underflow).
        An earlier rule reported ``theta = 69.8862`` as converged with a
        largest score of 8.07697; the flag must now follow the score.

        References:
            [EQ-MEAS-TRC-071].

        """
        groups = [[R(t, t)] * 3 for t in (0.3, 1.0, 2.0, 3.0, 0.7, 1.5)]
        fit = fit_frailty_weibull(groups)
        self.assertGreater(fit.gradient_norm, 1.0)
        self.assertFalse(fit.converged)
        self.assertFalse(fit.at_boundary)


class FrailtyFitTests(unittest.TestCase):
    """Maximum-likelihood fit with the frailty variance."""

    def test_fit_is_a_maximum_with_the_inverse_second_differences(self) -> None:
        """Zero scores, no better neighbour, Nelder-Mead and the covariance.

        References:
            [EQ-MEAS-TRC-071].

        """
        groups = draw_groups(random.Random(5), 40, 3, 2.0, 1.8, 0.6)
        fit = fit_frailty_weibull(groups)
        self.assertFalse(fit.at_boundary)
        self.assertTrue(fit.converged)
        self.assertLess(fit.gradient_norm, 1e-7)

        def value(x: list[float]) -> float:
            """Return the log-likelihood at ``(log eta, log beta, log theta)``.

            Args:
                x: The parameters on the log scale.

            Returns:
                The marginal log-likelihood.

            References:
                [EQ-MEAS-TRC-070].

            """
            return frailty_weibull_loglikelihood(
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
        self.assertLess(abs(fit.loglik + res.value), 1e-8)
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        # covariance against second differences of the likelihood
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
        # cov times the information must be the identity
        for i in range(3):
            for j in range(3):
                prod = sum(cov[i][k] * info[k][j] for k in range(3))
                self.assertLess(abs(prod - (1.0 if i == j else 0.0)), 2e-4)
        self.assertGreater(fit.lr_statistic, 3.84)

    def test_marginal_survival_equals_the_frailty_average(self) -> None:
        """``(1 + theta H)^(-1/theta)`` equals ``E exp(-Z H)`` by quadrature.

        References:
            [EQ-MEAS-TRC-070].

        """
        groups = draw_groups(random.Random(5), 40, 3, 2.0, 1.8, 0.6)
        fit = fit_frailty_weibull(groups)
        for t in (0.3, 1.0, 2.7, 6.0):
            h = cumulative_hazard(t, fit.eta, fit.beta)
            # one record, right-censored at t, by the group quadrature
            want = group_by_quadrature([R(t, math.inf)], fit.eta, fit.beta, fit.theta)
            self.assertLess(rel(fit.survival(t), want), 1e-10)
            self.assertLess(
                abs(fit.conditional_survival(t, 1.3) - math.exp(-1.3 * h)), 1e-15
            )
        self.assertEqual(fit.survival(0.0), 1.0)

    def test_held_variance_tends_to_the_interval_fit(self) -> None:
        """With the variance held near zero the fit is the ordinary fit.

        References:
            [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-071].

        """
        groups = draw_groups(random.Random(5), 40, 3, 2.0, 1.8, 0.6)
        flat = [r for g in groups for r in g]
        base = fit_interval_weibull(flat)
        zero = fit_frailty_weibull(groups, theta=0.0)
        self.assertTrue(zero.theta_held)
        self.assertLess(rel(zero.eta, base.eta), 1e-12)
        self.assertLess(rel(zero.beta, base.beta), 1e-12)
        self.assertLess(rel(zero.loglik, base.loglik), 1e-12)
        gaps = []
        for theta in (1e-3, 1e-4, 1e-5):
            fit = fit_frailty_weibull(groups, theta=theta)
            self.assertTrue(fit.converged)
            self.assertLess(fit.gradient_norm, 1e-7)
            gaps.append(abs(math.log(fit.eta / base.eta)))
        # the parameters move linearly with the variance
        self.assertLess(abs(gaps[0] / gaps[1] - 10.0), 0.2)
        self.assertLess(abs(gaps[1] / gaps[2] - 10.0), 0.2)
        tiny = fit_frailty_weibull(groups, theta=1e-9)
        self.assertLess(rel(tiny.eta, base.eta), 1e-6)
        self.assertLess(rel(tiny.beta, base.beta), 1e-6)

    def test_negative_dependence_gives_the_boundary(self) -> None:
        """Antithetic pairs have no shared frailty: the fit is the interval fit.

        References:
            [EQ-MEAS-TRC-071].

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
        fit = fit_frailty_weibull(groups)
        base = fit_interval_weibull([r for g in groups for r in g])
        self.assertTrue(fit.at_boundary)
        self.assertEqual(fit.theta, 0.0)
        self.assertLess(rel(fit.eta, base.eta), 1e-12)
        self.assertLess(rel(fit.beta, base.beta), 1e-12)
        self.assertEqual(fit.lr_statistic, 0.0)

    def test_seeded_bias_and_coverage(self) -> None:
        """Seeded replications: no bias within errors, coverage, naive bias.

        References:
            [EQ-MEAS-TRC-071].

        """
        rng = random.Random(2026)
        truth = (math.log(2.0), math.log(1.8), math.log(0.6))
        errors: list[list[float]] = [[], [], []]
        naive: list[float] = []
        covered = [0, 0, 0]
        n = 36
        for _ in range(n):
            groups = draw_groups(rng, 60, 4, 2.0, 1.8, 0.6)
            fit = fit_frailty_weibull(groups)
            self.assertFalse(fit.at_boundary)
            cov = fit.covariance
            assert cov is not None
            est = (math.log(fit.eta), math.log(fit.beta), math.log(fit.theta))
            for k in range(3):
                errors[k].append(est[k] - truth[k])
                if abs(est[k] - truth[k]) <= 1.96 * math.sqrt(cov[k][k]):
                    covered[k] += 1
            ordinary = fit_interval_weibull([r for g in groups for r in g])
            naive.append(math.log(ordinary.beta) - truth[1])

        def z_value(values: list[float]) -> float:
            """Return the mean over its Monte Carlo standard error.

            Args:
                values: Replicated errors.

            Returns:
                The z-value of the mean.

            References:
                [EQ-MEAS-TRC-071]. No mathematical equation is evaluated.

            """
            m = sum(values) / len(values)
            var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
            return m / math.sqrt(var / len(values))

        for k in range(3):
            self.assertLess(abs(z_value(errors[k])), 4.0)
        # ignoring the frailty makes the shape far too small
        self.assertLess(z_value(naive), -10.0)
        se = math.sqrt(n * 0.95 * 0.05)
        for k in range(3):
            self.assertLess(abs(covered[k] - 0.95 * n), 4.0 * se)


# --------------------------------------------- imperfect check with downtime

COSTS = ImperfectCheckCosts(2.0, 10.0, 3.0, 0.2, 0.1, 4.0)


def cycle_by_enumeration(
    age: float,
    tau: float,
    p: float,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
) -> tuple[float, float, float, float, float]:
    """Return the expected cycle by a double sum over failure and check.

    For a failure in the ``i``-th check interval the cycle ends at the check
    ``j >= i`` with probability ``p (1 - p)^(j - i)`` and at the age
    otherwise; the undetected time is integrated from the density.

    Args:
        age: Age, ``inf`` for run until found.
        tau: Check interval.
        p: Detection probability.
        eta: Scale.
        beta: Shape.
        costs: The costs and downtimes.

    Returns:
        ``(operating length, undetected time, detected probability, expected
        cost, total length)``.

    References:
        [EQ-MEAS-TRC-072]. Direct enumeration of the definition.

    """

    def surv(x: float) -> float:
        """Return the Weibull survival function.

        Args:
            x: Time.

        Returns:
            ``exp(-(x / eta)^beta)``.

        References:
            [EQ-MEAS-TRC-072].

        """
        return math.exp(-((x / eta) ** beta))

    def dens(x: float) -> float:
        """Return the Weibull density.

        Args:
            x: Time.

        Returns:
            ``f(x)``.

        References:
            [EQ-MEAS-TRC-072].

        """
        return beta / eta * (x / eta) ** (beta - 1.0) * surv(x)

    r = 1.0 - p
    infinite = math.isinf(age)
    if infinite:
        m = int(eta * 60.0 ** (1.0 / beta) / tau) + 2
        reach = 400
    else:
        m = math.floor(age / tau)
        reach = m
    length = detected = undet = 0.0
    for i in range(1, m + 1):
        a, b = (i - 1) * tau, i * tau
        d_f = surv(a) - surv(b)
        first = integrate(lambda x: x * dens(x), a, b, rel_tol=1e-13).value
        last = i + reach - 1 if infinite else m
        ends = [(j * tau, p * r ** (j - i)) for j in range(i, last + 1)]
        found_prob = sum(w for _, w in ends)
        if not infinite:
            ends.append((age, r ** (m - i + 1)))
        mean_end = sum(e * w for e, w in ends)
        length += d_f * mean_end
        detected += d_f * found_prob
        undet += sum(w * (e * d_f - first) for e, w in ends)
    fail = 1.0
    if not infinite:
        length += surv(m * tau) * age
        if age > m * tau:
            undet += integrate(
                lambda x: (age - x) * dens(x), m * tau, age, rel_tol=1e-13
            ).value
        fail = 1.0 - surv(age)
    down = costs.downtime_detected * detected + costs.downtime_preventive * (
        1.0 - detected
    )
    cost = (
        costs.replacement_cost
        + costs.failure_cost * fail
        + costs.undetected_cost_rate * undet
        + costs.downtime_cost_rate * down
    )
    return length, undet, detected, cost, length + down


class ImperfectCheckCycleTests(unittest.TestCase):
    """Expected cycle and cost rate with an imperfect check and downtime."""

    CASES = (
        (1.5, 0.4, 0.7, 2.0, 2.5),
        (1.2, 0.3, 0.4, 2.0, 2.5),
        (0.3, 0.5, 0.9, 1.0, 1.8),
        (2.0, 0.25, 0.55, 1.4, 0.8),
        (3.7, 0.9, 0.8, 3.0, 3.2),
        (1.0, 0.5, 0.0, 1.5, 2.0),
    )

    def test_cycle_equals_the_double_sum(self) -> None:
        """Length, undetected time, detection and cost equal the enumeration.

        References:
            [EQ-MEAS-TRC-072].

        """
        for age, tau, p, eta, beta in self.CASES:
            cyc = imperfect_checked_cycle(age, tau, p, eta, beta, COSTS)
            length, undet, det, cost, total = cycle_by_enumeration(
                age, tau, p, eta, beta, COSTS
            )
            self.assertLess(rel(cyc.operating_length, length), 1e-11)
            self.assertLess(abs(cyc.undetected - undet), 1e-9 * (1.0 + undet))
            self.assertLess(abs(cyc.detected_probability - det), 1e-13)
            self.assertLess(rel(cyc.expected_cost, cost), 1e-9)
            self.assertLess(rel(cyc.length, total), 1e-11)
            fail = 1.0 - math.exp(-((age / eta) ** beta))
            self.assertLess(abs(cyc.failure_probability - fail), 1e-14)
            rate = imperfect_checked_cost_rate(age, tau, p, eta, beta, COSTS)
            self.assertLess(rel(rate, cost / total), 1e-9)

    def test_run_until_found_equals_the_enumeration(self) -> None:
        """Without an age the cycle ends at the check that finds the failure.

        References:
            [EQ-MEAS-TRC-072].

        """
        for tau, p, eta, beta in [(0.4, 0.6, 2.0, 2.2), (0.7, 0.3, 1.2, 1.5)]:
            cyc = imperfect_checked_cycle(math.inf, tau, p, eta, beta, COSTS)
            length, undet, det, cost, total = cycle_by_enumeration(
                math.inf, tau, p, eta, beta, COSTS
            )
            self.assertLess(rel(cyc.operating_length, length), 1e-9)
            self.assertLess(abs(cyc.undetected - undet), 1e-8 * (1.0 + undet))
            self.assertLess(abs(cyc.detected_probability - 1.0), 1e-12)
            self.assertLess(rel(cyc.expected_cost, cost), 1e-8)
            self.assertLess(rel(cyc.length, total), 1e-9)

    def test_perfect_check_without_downtime_is_the_checked_policy(self) -> None:
        """At ``p = 1`` and no downtime the policy is the perfect-check one.

        References:
            [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-063], [EQ-MEAS-TRC-072].

        """
        plain = ImperfectCheckCosts(2.0, 10.0, 3.0)
        perfect = CheckedReplacementCosts(2.0, 10.0, 3.0)
        worst = 0.0
        for age, tau, eta, beta in [
            (1.5, 0.4, 2.0, 2.5),
            (1.2, 0.3, 2.0, 2.5),
            (0.3, 0.5, 1.0, 1.8),
            (2.0, 0.25, 1.4, 0.8),
            (3.7, 0.9, 3.0, 3.2),
            (math.inf, 0.4, 2.0, 2.5),
        ]:
            ours = imperfect_checked_cycle(age, tau, 1.0, eta, beta, plain)
            theirs = checked_expected_cycle(age, tau, eta, beta)
            self.assertLess(rel(ours.operating_length, theirs.length), 1e-12)
            self.assertLess(rel(ours.length, theirs.length), 1e-12)
            self.assertLess(abs(ours.undetected - theirs.undetected), 1e-12)
            self.assertLess(
                abs(ours.failure_probability - theirs.failure_probability), 1e-14
            )
            self.assertLess(
                abs(ours.detected_probability - theirs.detected_probability), 1e-12
            )
            a = imperfect_checked_cost_rate(age, tau, 1.0, eta, beta, plain)
            b = checked_age_replacement_cost_rate(age, tau, eta, beta, perfect)
            worst = max(worst, rel(a, b))
        self.assertLess(worst, 1e-12)

    def test_vanishing_interval_is_the_classical_policy_with_downtime(self) -> None:
        """With ``p = 1`` and ``tau -> 0`` the rate tends to the classical one.

        References:
            [EQ-MEAS-TRC-043], [EQ-MEAS-TRC-073].

        """
        costs = ImperfectCheckCosts(2.0, 10.0, 0.0, 0.3, 0.1, 5.0)
        classical = AgeReplacementCosts(
            replacement_cost=2.0,
            failure_cost=10.0,
            downtime_preventive=0.1,
            downtime_failure=0.3,
            downtime_cost_rate=5.0,
        )
        age, eta, beta = 1.5, 2.0, 2.5
        want = age_replacement_cost_rate(age, eta, beta, classical)
        gaps = []
        for j in (4, 6, 8, 10):
            tau = age / 2.0**j
            got = imperfect_checked_cost_rate(age, tau, 1.0, eta, beta, costs)
            gaps.append(got - want)
        for earlier, later in zip(gaps, gaps[1:], strict=False):
            # the difference is first order in the interval (a quarter per two
            # halvings)
            self.assertLess(abs(earlier / later - 4.0), 0.2)
        self.assertLess(abs(gaps[-1]), 1e-3)

    def test_no_detection_is_replacement_at_the_age(self) -> None:
        """With ``p = 0`` every cycle lasts to the age and ends in replacement.

        References:
            [EQ-MEAS-TRC-072].

        """
        age, tau, eta, beta = 1.3, 0.4, 1.7, 2.1
        cyc = imperfect_checked_cycle(age, tau, 0.0, eta, beta, COSTS)
        mean_min = integrate(
            lambda x: math.exp(-((x / eta) ** beta)), 0.0, age, rel_tol=1e-13
        ).value
        fail = 1.0 - math.exp(-((age / eta) ** beta))
        self.assertLess(rel(cyc.operating_length, age), 1e-13)
        self.assertEqual(cyc.detected_probability, 0.0)
        self.assertLess(rel(cyc.undetected, age - mean_min), 1e-9)
        cost = 2.0 + 10.0 * fail + 3.0 * (age - mean_min) + 4.0 * 0.1
        self.assertLess(rel(cyc.expected_cost, cost), 1e-9)
        self.assertLess(rel(cyc.length, age + 0.1), 1e-13)
        with self.assertRaises(ValueError):
            imperfect_checked_cycle(math.inf, tau, 0.0, eta, beta, COSTS)

    def test_a_worse_check_leaves_failures_undetected_longer(self) -> None:
        """The undetected time and the cycle length fall as the check improves.

        References:
            [EQ-MEAS-TRC-072].

        """
        previous = None
        for p in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            cyc = imperfect_checked_cycle(1.8, 0.3, p, 2.0, 2.5, COSTS)
            now = (cyc.undetected, cyc.operating_length, cyc.detected_probability)
            if previous is not None:
                self.assertLess(now[0], previous[0])
                self.assertLess(now[1], previous[1])
                self.assertGreater(now[2], previous[2])
            previous = now

    def test_rate_jumps_at_a_check_only_when_the_downtimes_differ(self) -> None:
        """The check at the age counts as a detection, which moves the downtime.

        References:
            [EQ-MEAS-TRC-073].

        """
        age, tau, p, eta, beta = 1.2, 0.3, 0.4, 2.0, 2.5
        for costs, jumps in [
            (COSTS, True),
            (ImperfectCheckCosts(2.0, 10.0, 3.0, 0.15, 0.15, 4.0), False),
        ]:
            left_age = age * (1.0 - 1e-12)
            here = imperfect_checked_cost_rate(age, tau, p, eta, beta, costs)
            left = imperfect_checked_cost_rate(left_age, tau, p, eta, beta, costs)
            e_here = cycle_by_enumeration(age, tau, p, eta, beta, costs)
            e_left = cycle_by_enumeration(left_age, tau, p, eta, beta, costs)
            want_here = e_here[3] / e_here[4]
            want_left = e_left[3] / e_left[4]
            self.assertLess(abs(here - want_here), 1e-9)
            self.assertLess(abs(left - want_left), 1e-9)
            if jumps:
                self.assertGreater(here - left, 1e-4)
            else:
                self.assertLess(abs(here - left), 1e-9)

    def test_cost_rate_within_simulation_error(self) -> None:
        """Seeded renewal simulations agree with the formula within 4 errors.

        References:
            [EQ-MEAS-TRC-073].

        """
        cases = [
            (1.5, 0.4, 0.7, 2.0, 2.5, 3),
            (1.2, 0.3, 0.4, 2.0, 2.5, 4),
            (0.9, 1.5, 0.8, 1.0, 1.8, 5),
            (2.4, 0.6, 0.55, 1.4, 0.9, 6),
        ]
        for age, tau, p, eta, beta, seed in cases:
            sim = simulate_imperfect_checked_replacement(
                age, tau, p, eta, beta, COSTS, n_cycles=150_000, seed=seed
            )
            want = imperfect_checked_cost_rate(age, tau, p, eta, beta, COSTS)
            self.assertLess(abs(sim.cost_rate - want), 4.0 * sim.standard_error)
            fail = 1.0 - math.exp(-((age / eta) ** beta))
            self.assertLess(
                abs(sim.failure_fraction - fail),
                4.0 * math.sqrt(fail * (1.0 - fail) / sim.n_cycles),
            )

    def test_optimum_equals_brute_force(self) -> None:
        """The optimal age is not beaten by an exhaustive scan of the age.

        References:
            [EQ-MEAS-TRC-073].

        """
        cases = [
            (1.0, 0.8, 2.0, 2.5, COSTS),
            (0.1, 0.6, 2.0, 2.5, COSTS),
            (0.5, 0.7, 1.5, 1.8, ImperfectCheckCosts(1.0, 4.0, 1.0, 0.0, 0.3, 2.0)),
            (0.3, 0.9, 3.0, 3.5, ImperfectCheckCosts(5.0, 0.0, 6.0, 0.4, 0.4, 3.0)),
        ]
        for tau, p, eta, beta, costs in cases:
            best = optimal_imperfect_checked_age(tau, p, eta, beta, costs)
            self.assertTrue(best.finite_minimum)
            lows = [eta * 3.0 * (i + 1) / 6000.0 for i in range(6000)]
            lows += [j * tau for j in range(1, int(3.0 * eta / tau) + 1)]
            # left limits at the checks (the rate can jump there)
            lows += [
                j * tau * (1.0 - 1e-12) for j in range(1, int(3.0 * eta / tau) + 1)
            ]
            scan = min(
                imperfect_checked_cost_rate(a, tau, p, eta, beta, costs) for a in lows
            )
            self.assertLessEqual(best.cost_rate, scan + 1e-9)
            self.assertLess(scan - best.cost_rate, 1e-5)
            for shift in (-1e-4 * eta, 1e-4 * eta):
                other = imperfect_checked_cost_rate(
                    best.age + shift, tau, p, eta, beta, costs
                )
                self.assertLessEqual(best.cost_rate, other + 1e-12)
            self.assertLess(
                rel(
                    best.cost_rate,
                    imperfect_checked_cost_rate(best.age, tau, p, eta, beta, costs),
                ),
                1e-14,
            )

    def test_optimum_of_the_perfect_check_is_the_existing_one(self) -> None:
        """At ``p = 1`` and no downtime the optimum is that of the checked policy.

        References:
            [EQ-MEAS-TRC-063], [EQ-MEAS-TRC-073].

        """
        plain = ImperfectCheckCosts(2.0, 10.0, 3.0)
        perfect = CheckedReplacementCosts(2.0, 10.0, 3.0)
        for tau, eta, beta in [(1.0, 2.0, 2.5), (0.1, 2.0, 2.5), (0.4, 1.5, 1.8)]:
            ours = optimal_imperfect_checked_age(tau, 1.0, eta, beta, plain)
            theirs = optimal_checked_age(tau, eta, beta, perfect)
            self.assertLess(rel(ours.cost_rate, theirs.cost_rate), 1e-11)
            self.assertLess(rel(ours.age, theirs.age), 1e-7)
            self.assertEqual(ours.at_check, theirs.at_check)
            self.assertLess(
                rel(ours.run_to_detection_rate, theirs.run_to_detection_rate), 1e-12
            )

    def test_cap_and_no_detection_in_the_search(self) -> None:
        """The policy maximum caps the age and ``p = 0`` has no run-to-found rate.

        References:
            [EQ-MEAS-TRC-073].

        """
        free = optimal_imperfect_checked_age(0.5, 0.8, 2.0, 2.5, COSTS)
        capped = optimal_imperfect_checked_age(0.5, 0.8, 2.0, 2.5, COSTS, max_age=0.4)
        self.assertTrue(capped.capped)
        self.assertEqual(capped.age, 0.4)
        self.assertGreaterEqual(capped.cost_rate, free.cost_rate)
        # with no detection nothing is gained by replacing early, so the rate
        # only falls towards the undetected cost rate and there is no minimum
        cheap = ImperfectCheckCosts(2.0, 10.0, 0.1, 0.0, 0.1, 1.0)
        for costs in (COSTS, cheap):
            with self.assertRaises(ValueError):
                optimal_imperfect_checked_age(0.5, 0.0, 2.0, 2.5, costs)
        weak = optimal_imperfect_checked_age(0.5, 0.2, 2.0, 2.5, COSTS)
        self.assertTrue(weak.finite_minimum)

    def test_invalid_input(self) -> None:
        """Invalid arguments are refused.

        References:
            [EQ-MEAS-TRC-072].

        """
        with self.assertRaises(ValueError):
            ImperfectCheckCosts(0.0)
        with self.assertRaises(ValueError):
            ImperfectCheckCosts(1.0, downtime_preventive=-0.1)
        with self.assertRaises(ValueError):
            imperfect_checked_cycle(1.0, 0.0, 0.5, 1.0, 1.0, COSTS)
        with self.assertRaises(ValueError):
            imperfect_checked_cycle(1.0, 0.5, 1.5, 1.0, 1.0, COSTS)
        with self.assertRaises(ValueError):
            imperfect_checked_cycle(-1.0, 0.5, 0.5, 1.0, 1.0, COSTS)
        with self.assertRaises(ValueError):
            imperfect_checked_cycle(1.0e6, 1e-3, 0.5, 1.0, 1.0, COSTS)
        with self.assertRaises(ValueError):
            simulate_imperfect_checked_replacement(
                1.0, 0.5, 0.5, 1.0, 1.0, COSTS, n_cycles=1, seed=1
            )
        with self.assertRaises(ValueError):
            optimal_imperfect_checked_age(0.5, 0.5, 1.0, 1.0, COSTS, max_age=-1.0)


if __name__ == "__main__":
    unittest.main()
