"""Tests for assurance under posterior-probability, width and loss criteria.

The roadmap catalogue has no fixture for these criteria, so every expected
number is a formula recomputed here from the definitions (relative 1e-12 for
analytic values, a different route to the same probability where one
exists); simulations are independent checks within four Monte Carlo
standard errors with a fixed seed, never expected values.

References:
    [REF-OHAGAN-STEVENS-CAMPBELL-2005], [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.measurement.design import (
    NormalMeanPriors,
    assurance_sample_size,
    decision_loss_assurance,
    decision_loss_sample_size,
    monte_carlo_decision_loss_assurance,
    monte_carlo_posterior_probability_assurance,
    monte_carlo_unknown_variance_width_assurance,
    normal_assurance,
    posterior_probability_assurance,
    posterior_probability_sample_size,
    unknown_variance_width_assurance,
    unknown_variance_width_sample_size,
    width_assurance,
    width_sample_size,
)
from uncertis.measurement.design.power.assurance import _loss_g
from uncertis.stats.distributions import ChiSquare, StudentT

N01 = NormalDist()
PRIORS = NormalMeanPriors(0.5, 0.3, 1.0, 0.0, 2.0)


def integrate_posterior_mean(
    priors: NormalMeanPriors,
    n: int,
    indicator: Callable[[float], float],
    points: int = 8_000,
) -> float:
    """Integrate an indicator over the normal law of the posterior mean.

    Args:
        priors: Priors under test.
        n: Readings.
        indicator: Callable returning 0 or 1 for a posterior mean.
        points: Midpoint panels over ``M +- 12 sqrt(V)``.

    Returns:
        The probability by the midpoint rule.

    References:
        [EQ-MEAS-PLAN-018]. Midpoint rule.

    """
    mean, variance = priors.posterior_mean_law(n)
    sd = math.sqrt(variance)
    lo, hi = mean - 12.0 * sd, mean + 12.0 * sd
    h = (hi - lo) / points
    total = 0.0
    for i in range(points):
        x = lo + (i + 0.5) * h
        total += indicator(x) * N01.pdf((x - mean) / sd) / sd
    return total * h


def bayes_loss(mu: float, tau: float, c_go: float, c_stop: float) -> float:
    """Return the Bayes-action loss written out from the definition.

    Args:
        mu: Posterior mean (threshold at zero).
        tau: Posterior sd.
        c_go: Loss rate of acting wrongly.
        c_stop: Loss rate of stopping wrongly.

    Returns:
        The smaller expected loss of the two actions.

    References:
        [EQ-MEAS-PLAN-020].

    """
    d = mu / tau
    g_pos = d * N01.cdf(d) + N01.pdf(d)
    g_neg = -d * N01.cdf(-d) + N01.pdf(d)
    return tau * min(c_go * g_neg, c_stop * g_pos)


class PosteriorProbabilityTests(unittest.TestCase):
    """Posterior-probability criterion [EQ-MEAS-PLAN-018]."""

    def test_formula_recomputed(self) -> None:
        """The closed form equals the formula written out from the definition.

        References:
            [EQ-MEAS-PLAN-018].

        """
        n, g, th0 = 12, 0.9, 0.1
        pa = 1.0 / 2.0**2
        p = pa + n / 1.0
        mean = (pa * 0.0 + n * 0.5) / p
        var = (n / p) ** 2 * (0.3**2 + 1.0 / n)
        cut = th0 + N01.inv_cdf(g) / math.sqrt(p)
        expected = N01.cdf((mean - cut) / math.sqrt(var))
        got = posterior_probability_assurance(PRIORS, n, null_value=th0, gamma=g)
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)

    def test_flat_analysis_prior_is_normal_assurance(self) -> None:
        """With a flat analysis prior the criterion is a shifted z test.

        References:
            [EQ-MEAS-PLAN-018], [EQ-MEAS-PLAN-007].

        """
        flat = NormalMeanPriors(0.5, 0.3, 1.0)
        for n in (3, 20, 100):
            got = posterior_probability_assurance(flat, n, null_value=0.1, gamma=0.95)
            ref = normal_assurance(0.5 - 0.1, 0.3, 1.0, n, alpha=0.05)
            self.assertAlmostEqual(got / ref, 1.0, delta=1e-12)

    def test_quadrature_over_posterior_mean(self) -> None:
        """Integrating the success set over the law of the posterior mean agrees.

        References:
            [EQ-MEAS-PLAN-018].

        """
        n, g = 20, 0.9
        tau = PRIORS.posterior_sd(n)
        quad = integrate_posterior_mean(
            PRIORS, n, lambda mu: 1.0 if N01.cdf(mu / tau) > g else 0.0
        )
        got = posterior_probability_assurance(PRIORS, n, gamma=g)
        self.assertAlmostEqual(got, quad, delta=1e-3)

    def test_monte_carlo_within_mcse(self) -> None:
        """Simulating studies agrees within four standard errors.

        References:
            [EQ-MEAS-PLAN-018].

        """
        for n in (5, 20, 50):
            sim = monte_carlo_posterior_probability_assurance(
                PRIORS, n, gamma=0.9, replications=30_000, seed=11
            )
            exact = posterior_probability_assurance(PRIORS, n, gamma=0.9)
            self.assertLess(abs(sim.assurance - exact), 4.0 * sim.mcse)

    def test_not_equal_to_power(self) -> None:
        """Assurance differs from the success probability at the design mean.

        References:
            [EQ-MEAS-PLAN-018], [REF-OHAGAN-STEVENS-CAMPBELL-2005].

        """
        point = NormalMeanPriors(0.5, 0.0, 1.0)
        spread = NormalMeanPriors(0.5, 0.5, 1.0)
        a = posterior_probability_assurance(point, 30, gamma=0.95)
        b = posterior_probability_assurance(spread, 30, gamma=0.95)
        self.assertGreater(abs(a - b), 0.05)

    def test_domain_errors(self) -> None:
        """Bad arguments are refused.

        References:
            [EQ-MEAS-PLAN-018].

        """
        with self.assertRaises(ValueError):
            posterior_probability_assurance(PRIORS, 0)
        with self.assertRaises(ValueError):
            posterior_probability_assurance(PRIORS, 5, gamma=1.0)
        with self.assertRaises(ValueError):
            NormalMeanPriors(0.0, -1.0, 1.0)
        with self.assertRaises(ValueError):
            NormalMeanPriors(0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            NormalMeanPriors(0.0, 1.0, 1.0, 0.0, 0.0)


class WidthTests(unittest.TestCase):
    """Width criterion [EQ-MEAS-PLAN-019]."""

    def test_known_variance_is_deterministic(self) -> None:
        """The credible width is a step in n at ``2 z sigma / sqrt(n) = w``.

        References:
            [EQ-MEAS-PLAN-019].

        """
        flat = NormalMeanPriors(0.5, 0.3, 2.0)
        z = N01.inv_cdf(0.975)
        w = 1.0
        x = (2.0 * z * 2.0 / w) ** 2
        n_first = math.floor(x) + 1
        self.assertEqual(width_assurance(flat, n_first, w), 1.0)
        self.assertEqual(width_assurance(flat, n_first - 1, w), 0.0)
        found = width_sample_size(flat, w, 0.8)
        self.assertEqual(found.n, n_first)
        self.assertTrue(found.monotone)

    def test_informative_prior_shrinks_width(self) -> None:
        """An informative analysis prior needs fewer readings.

        References:
            [EQ-MEAS-PLAN-019].

        """
        flat = NormalMeanPriors(0.0, 0.0, 2.0)
        informed = NormalMeanPriors(0.0, 0.0, 2.0, 0.0, 0.5)
        a = width_sample_size(flat, 1.0, 1.0)
        b = width_sample_size(informed, 1.0, 1.0)
        assert a.n is not None and b.n is not None
        self.assertLess(b.n, a.n)

    def test_unknown_variance_chi_square_law(self) -> None:
        """The probability equals the chi-square cdf at the stated argument.

        References:
            [EQ-MEAS-PLAN-019].

        """
        sigma, n, w, alpha = 1.3, 25, 1.0, 0.05
        df = n - 1
        t = StudentT(df).quantile(1.0 - alpha / 2.0)
        arg = df * (w * math.sqrt(n) / (2.0 * t * sigma)) ** 2
        expected = ChiSquare(df).cdf(arg)
        got = unknown_variance_width_assurance(sigma, n, w, alpha=alpha)
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-9)

    def test_unknown_variance_needs_more_than_z_width(self) -> None:
        """A 0.9 probability needs more readings than the known-variance width.

        References:
            [EQ-MEAS-PLAN-019].

        """
        res = unknown_variance_width_sample_size(1.0, 0.8, 0.9, n_max=200)
        assert res.n is not None
        z = N01.inv_cdf(0.975)
        self.assertGreater(res.n, (2.0 * z / 0.8) ** 2)
        self.assertTrue(res.stays_above)
        # For a handful of readings the probability itself falls with n
        # (the t quantile is large), which the scan reports; from six on it
        # rises.
        self.assertFalse(res.monotone)
        later = unknown_variance_width_sample_size(1.0, 0.8, 0.9, n_min=6, n_max=200)
        self.assertTrue(later.monotone)
        self.assertEqual(later.n, res.n)

    def test_unknown_variance_monte_carlo(self) -> None:
        """Simulated sample variances agree within four standard errors.

        References:
            [EQ-MEAS-PLAN-019].

        """
        sim = monte_carlo_unknown_variance_width_assurance(
            1.0, 30, 0.8, replications=30_000, seed=5
        )
        exact = unknown_variance_width_assurance(1.0, 30, 0.8)
        self.assertLess(abs(sim.assurance - exact), 4.0 * sim.mcse)

    def test_domain_errors(self) -> None:
        """Bad arguments are refused.

        References:
            [EQ-MEAS-PLAN-019].

        """
        with self.assertRaises(ValueError):
            unknown_variance_width_assurance(1.0, 1, 0.5)
        with self.assertRaises(ValueError):
            width_assurance(PRIORS, 5, 0.0)
        with self.assertRaises(ValueError):
            width_assurance(PRIORS, 5, 1.0, alpha=0.0)


class DecisionLossTests(unittest.TestCase):
    """Decision-loss criterion [EQ-MEAS-PLAN-020]."""

    def test_quadrature_over_posterior_mean(self) -> None:
        """The root-based closed form equals quadrature of the loss indicator.

        References:
            [EQ-MEAS-PLAN-020].

        """
        for n, c_go, c_stop, limit in (
            (20, 2.0, 1.0, 0.02),
            (50, 1.0, 1.0, 0.01),
            (10, 1.0, 3.0, 0.05),
        ):
            tau = PRIORS.posterior_sd(n)
            quad = integrate_posterior_mean(
                PRIORS,
                n,
                lambda mu, t=tau, a=c_go, b=c_stop, m=limit: (
                    1.0 if bayes_loss(mu, t, a, b) < m else 0.0
                ),
            )
            got = decision_loss_assurance(
                PRIORS,
                n,
                max_loss=limit,
                cost_false_go=c_go,
                cost_false_stop=c_stop,
            )
            self.assertAlmostEqual(got, quad, delta=2e-3)

    def test_monte_carlo_within_mcse(self) -> None:
        """Simulated studies agree within four standard errors.

        References:
            [EQ-MEAS-PLAN-020].

        """
        for n in (5, 20, 50):
            sim = monte_carlo_decision_loss_assurance(
                PRIORS,
                n,
                max_loss=0.02,
                cost_false_go=2.0,
                replications=30_000,
                seed=3,
            )
            exact = decision_loss_assurance(PRIORS, n, max_loss=0.02, cost_false_go=2.0)
            self.assertLess(abs(sim.assurance - exact), 4.0 * sim.mcse)

    def test_large_threshold_is_certain(self) -> None:
        """A threshold above the worst possible loss gives assurance one.

        References:
            [EQ-MEAS-PLAN-020].

        """
        self.assertEqual(decision_loss_assurance(PRIORS, 10, max_loss=10.0), 1.0)

    def test_symmetric_case_two_sided_tail(self) -> None:
        """Equal rates and a centred law give a two-sided tail probability.

        With equal rates the loss peaks at ``mu = theta_0`` and success is
        ``|mu - theta_0| > b``; ``b`` is found here by an independent
        bisection of the loss written out from the definition.

        References:
            [EQ-MEAS-PLAN-020].

        """
        flat = NormalMeanPriors(0.0, 0.4, 1.0)
        n, limit = 16, 0.03
        tau = flat.posterior_sd(n)
        lo, hi = 0.0, 20.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if tau * (-mid * N01.cdf(-mid) + N01.pdf(mid)) > limit:
                lo = mid
            else:
                hi = mid
        b = tau * 0.5 * (lo + hi)
        mean, var = flat.posterior_mean_law(n)
        expected = 2.0 * N01.cdf(-b / math.sqrt(var))
        self.assertAlmostEqual(mean, 0.0, delta=1e-15)
        got = decision_loss_assurance(flat, n, max_loss=limit)
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-9)

    def test_tail_series_joins_direct_form(self) -> None:
        """The far-tail series of the first-order loss joins the direct form.

        References:
            [EQ-MEAS-PLAN-020].

        """
        self.assertAlmostEqual(
            _loss_g(-10.000001) / _loss_g(-9.999999), 1.0, delta=1e-4
        )
        direct = -6.0 * 0.5 * math.erfc(6.0 / math.sqrt(2.0)) + N01.pdf(-6.0)
        self.assertAlmostEqual(_loss_g(-6.0) / direct, 1.0, delta=1e-12)

    def test_domain_errors(self) -> None:
        """Bad arguments are refused.

        References:
            [EQ-MEAS-PLAN-020].

        """
        with self.assertRaises(ValueError):
            decision_loss_assurance(PRIORS, 5, max_loss=0.0)
        with self.assertRaises(ValueError):
            decision_loss_assurance(PRIORS, 5, max_loss=1.0, cost_false_go=-1.0)


class SampleSizeTests(unittest.TestCase):
    """Sample-size search [EQ-MEAS-PLAN-021]."""

    def test_posterior_probability_search(self) -> None:
        """The smallest reaching n is the first with assurance above target.

        References:
            [EQ-MEAS-PLAN-021].

        """
        res = posterior_probability_sample_size(PRIORS, 0.8, gamma=0.9)
        assert res.n is not None
        self.assertGreaterEqual(
            posterior_probability_assurance(PRIORS, res.n, gamma=0.9), 0.8
        )
        self.assertLess(
            posterior_probability_assurance(PRIORS, res.n - 1, gamma=0.9), 0.8
        )
        self.assertTrue(res.monotone)
        self.assertTrue(res.stays_above)

    def test_decision_loss_search_monotone(self) -> None:
        """The decision-loss curve is checked and the first reaching n found.

        References:
            [EQ-MEAS-PLAN-021].

        """
        res = decision_loss_sample_size(PRIORS, 0.85, max_loss=0.02, cost_false_go=2.0)
        assert res.n is not None
        self.assertGreaterEqual(res.assurance, 0.85)
        prev = decision_loss_assurance(
            PRIORS, res.n - 1, max_loss=0.02, cost_false_go=2.0
        )
        self.assertLess(prev, 0.85)
        self.assertTrue(res.monotone)

    def test_non_monotone_curve_is_reported(self) -> None:
        """An informative analysis prior at odds with the data makes it fall.

        References:
            [EQ-MEAS-PLAN-021].

        """
        odd = NormalMeanPriors(-0.2, 0.1, 1.0, 0.0, 0.3)
        res = posterior_probability_sample_size(odd, 0.0095, gamma=0.9, n_max=300)
        self.assertIsNotNone(res.n)
        self.assertFalse(res.monotone)
        self.assertFalse(res.stays_above)

    def test_unreachable_target(self) -> None:
        """A target above every scanned assurance returns no size.

        References:
            [EQ-MEAS-PLAN-021].

        """
        res = posterior_probability_sample_size(PRIORS, 1.0, gamma=0.9, n_max=30)
        self.assertIsNone(res.n)
        self.assertFalse(res.stays_above)

    def test_generic_search_and_errors(self) -> None:
        """A custom curve is scanned; bad arguments are refused.

        References:
            [EQ-MEAS-PLAN-021].

        """
        res = assurance_sample_size(lambda k: min(1.0, k / 10.0), 0.5, n_max=20)
        self.assertEqual(res.n, 5)
        with self.assertRaises(ValueError):
            assurance_sample_size(lambda k: 1.0, 0.0)
        with self.assertRaises(ValueError):
            assurance_sample_size(lambda k: 1.0, 0.5, n_min=5, n_max=2)


if __name__ == "__main__":
    unittest.main()
