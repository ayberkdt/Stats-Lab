"""Tests for the power of cluster-level tests of binary and count readings.

The roadmap has no fixture that states numbers for this area, so every oracle
is named without the ``FX-`` prefix: the log-normal closed forms of the
count case, a fine trapezoid sum over the cluster effect (independent of
Gauss-Hermite), exact enumeration of the outcome vectors of small binary
clusters, the law of total variance recomputed from the distribution of the
cluster total, the Gaussian random-intercept power of
``design.cluster_treatment_power`` in its limit, and seeded simulation within
the Monte Carlo standard error. Analytic values are compared at relative
1e-12 against the formula recomputed here; simulated values are never used
as expected numbers.

References:
    [EQ-MEAS-PLAN-100], [EQ-MEAS-PLAN-101], [EQ-MEAS-PLAN-102],
    [EQ-MEAS-PLAN-103], [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement.design import (
    ClusterResponsePowerRun,
    ClusterSummaryMoments,
    cluster_summary_distribution,
    cluster_summary_moments,
    cluster_summary_power,
    cluster_treatment_power,
    gaussian_limit_power,
    simulate_cluster_response_power,
)
from uncertis.measurement.design.power.mixed_cluster_response import (
    _draw_binomial,
    _draw_poisson,
)
from uncertis.stats.inference import t_test_power


def expit(z: float) -> float:
    """Return the logistic function.

    Args:
        z: Argument.

    Returns:
        ``1 / (1 + exp(-z))``.

    References:
        [EQ-MEAS-PLAN-100].

    """
    return 1.0 / (1.0 + math.exp(-z))


def trapezoid_expectation(f, tau: float, half_width: float = 10.0, n: int = 4000):
    """Return ``E f(u)`` for ``u ~ N(0, tau^2)`` by a fine trapezoid sum.

    Args:
        f: Function of ``u``.
        tau: Standard deviation, positive.
        half_width: Half-width of the grid in standard deviations.
        n: Number of intervals.

    Returns:
        The sum, independent of Gauss-Hermite quadrature.

    References:
        [EQ-MEAS-PLAN-100].

    """
    lo = -half_width * tau
    h = 2.0 * half_width * tau / n
    total = 0.0
    for i in range(n + 1):
        u = lo + i * h
        dens = math.exp(-0.5 * (u / tau) ** 2) / (tau * math.sqrt(2.0 * math.pi))
        total += f(u) * dens * (0.5 if i in (0, n) else 1.0)
    return total * h


class MomentTests(unittest.TestCase):
    """Marginal mean and variance of a cluster summary."""

    def test_count_closed_form_equals_quadrature(self) -> None:
        """Log-normal closed forms against Gauss-Hermite for counts."""
        for eta, tau, m in ((0.2, 0.6, 8), (-1.0, 0.3, 1), (0.5, 1.0, 25)):
            q = cluster_summary_moments("count", eta, tau, m)
            c = cluster_summary_moments("count", eta, tau, m, method="closed")
            mean = math.exp(eta + 0.5 * tau * tau)
            var_b = (math.exp(tau * tau) - 1.0) * math.exp(2 * eta + tau * tau)
            self.assertAlmostEqual(c.mean / mean, 1.0, delta=1e-12)
            self.assertAlmostEqual(c.between / var_b, 1.0, delta=1e-12)
            self.assertAlmostEqual(c.within / (mean / m), 1.0, delta=1e-12)
            for name in ("mean", "between", "within", "variance"):
                self.assertAlmostEqual(
                    getattr(q, name) / getattr(c, name), 1.0, delta=1e-9
                )

    def test_binary_quadrature_equals_trapezoid(self) -> None:
        """Binary moments against a fine trapezoid sum over the effect."""
        for eta, tau, m in ((-0.5, 0.7, 12), (1.2, 1.5, 3), (0.0, 0.2, 40)):
            q = cluster_summary_moments("binary", eta, tau, m)
            mean = trapezoid_expectation(lambda u, eta=eta: expit(eta + u), tau)
            second = trapezoid_expectation(lambda u, eta=eta: expit(eta + u) ** 2, tau)
            noise = trapezoid_expectation(
                lambda u, eta=eta: expit(eta + u) * (1 - expit(eta + u)), tau
            )
            self.assertAlmostEqual(q.mean / mean, 1.0, delta=1e-10)
            self.assertAlmostEqual(q.between / (second - mean**2), 1.0, delta=1e-8)
            self.assertAlmostEqual(q.within / (noise / m), 1.0, delta=1e-8)
            self.assertAlmostEqual(q.variance, q.between + q.within, delta=1e-15)

    def test_no_cluster_effect_is_binomial(self) -> None:
        """With tau = 0 the summary is a plain binomial or Poisson rate."""
        b = cluster_summary_moments("binary", 0.4, 0.0, 9)
        p = expit(0.4)
        self.assertAlmostEqual(b.mean, p, delta=1e-15)
        self.assertEqual(b.between, 0.0)
        self.assertAlmostEqual(b.variance / (p * (1 - p) / 9), 1.0, delta=1e-12)
        c = cluster_summary_moments("count", 0.4, 0.0, 9)
        self.assertAlmostEqual(c.variance / (math.exp(0.4) / 9), 1.0, delta=1e-12)

    def test_exact_enumeration_of_small_binary_clusters(self) -> None:
        """All 2^m outcome vectors of m = 5 readings, summed exactly."""
        eta, tau, m = -0.3, 0.8, 5

        def vector_probability(bits: tuple[int, ...]) -> float:
            s = sum(bits)
            return trapezoid_expectation(
                lambda u, eta=eta: (
                    expit(eta + u) ** s * (1 - expit(eta + u)) ** (m - s)
                ),
                tau,
            )

        probs = {
            bits: vector_probability(bits)
            for bits in itertools.product((0, 1), repeat=m)
        }
        self.assertAlmostEqual(math.fsum(probs.values()), 1.0, delta=1e-10)
        mean = math.fsum(p * sum(b) / m for b, p in probs.items())
        var = math.fsum(p * (sum(b) / m - mean) ** 2 for b, p in probs.items())
        q = cluster_summary_moments("binary", eta, tau, m)
        self.assertAlmostEqual(q.mean / mean, 1.0, delta=1e-9)
        self.assertAlmostEqual(q.variance / var, 1.0, delta=1e-9)
        dist = cluster_summary_distribution("binary", eta, tau, m)
        for k in range(m + 1):
            exact = math.fsum(p for b, p in probs.items() if sum(b) == k)
            self.assertAlmostEqual(dist[k] / exact, 1.0, delta=1e-9)

    def test_total_variance_from_the_distribution(self) -> None:
        """The law of total variance against the pmf of the cluster total."""
        for kind, eta, tau, m, top in (
            ("binary", 0.3, 1.0, 6, None),
            ("count", 0.0, 0.5, 3, 120),
        ):
            pmf = cluster_summary_distribution(kind, eta, tau, m, max_total=top)
            self.assertAlmostEqual(math.fsum(pmf), 1.0, delta=1e-9)
            mean = math.fsum(k * p for k, p in enumerate(pmf)) / m
            var = math.fsum(p * (k / m - mean) ** 2 for k, p in enumerate(pmf))
            q = cluster_summary_moments(kind, eta, tau, m)
            self.assertAlmostEqual(q.mean / mean, 1.0, delta=1e-9)
            self.assertAlmostEqual(q.variance / var, 1.0, delta=1e-8)

    def test_moments_converge_in_the_order(self) -> None:
        """A 16-node and an 80-node rule agree for a moderate effect."""
        lo = cluster_summary_moments("binary", 0.2, 0.9, 10, order=16)
        hi = cluster_summary_moments("binary", 0.2, 0.9, 10, order=80)
        self.assertAlmostEqual(lo.variance / hi.variance, 1.0, delta=1e-6)

    def test_validation(self) -> None:
        """Arguments outside their domain are refused."""
        with self.assertRaises(ValueError):
            cluster_summary_moments("ordinal", 0.0, 0.5, 5)
        with self.assertRaises(ValueError):
            cluster_summary_moments("binary", 0.0, -0.1, 5)
        with self.assertRaises(ValueError):
            cluster_summary_moments("binary", 0.0, 0.5, 0)
        with self.assertRaises(ValueError):
            cluster_summary_moments("binary", 0.0, 0.5, 5, method="closed")
        with self.assertRaises(ValueError):
            cluster_summary_moments("binary", 0.0, 0.5, 5, order=81)
        with self.assertRaises(ValueError):
            cluster_summary_distribution("count", 0.0, 0.5, 5)
        with self.assertRaises(ValueError):
            cluster_summary_power("binary", 0.0, 0.5, 0.5, 5, 1)
        with self.assertRaises(ValueError):
            simulate_cluster_response_power("binary", 0.0, 0.5, 0.5, 5, 5, test="z")
        with self.assertRaises(ValueError):
            simulate_cluster_response_power(
                "binary", 0.0, 0.5, 0.5, 5, 5, replications=3
            )


class SamplerTests(unittest.TestCase):
    """The inversion samplers of the cluster totals."""

    def test_binomial_frequencies(self) -> None:
        """Cell frequencies of 40000 draws against the binomial pmf."""
        rng = random.Random(4)
        n, p, reps = 7, 0.3, 40000
        counts = [0] * (n + 1)
        for _ in range(reps):
            counts[_draw_binomial(rng, n, p)] += 1
        for k in range(n + 1):
            pk = math.comb(n, k) * p**k * (1 - p) ** (n - k)
            se = math.sqrt(pk * (1 - pk) / reps)
            self.assertLess(abs(counts[k] / reps - pk), 4.0 * se, msg=f"k={k}")

    def test_binomial_and_poisson_moments_for_large_means(self) -> None:
        """Mean and variance of 20000 draws with means in the hundreds."""
        rng = random.Random(9)
        reps = 20000
        bn = [_draw_binomial(rng, 900, 0.37) for _ in range(reps)]
        mean = math.fsum(bn) / reps
        var = math.fsum((x - mean) ** 2 for x in bn) / (reps - 1)
        self.assertLess(
            abs(mean - 900 * 0.37), 4.0 * math.sqrt(900 * 0.37 * 0.63 / reps)
        )
        self.assertLess(
            abs(var / (900 * 0.37 * 0.63) - 1.0), 4.0 * math.sqrt(2.0 / reps)
        )
        pn = [_draw_poisson(rng, 250.0) for _ in range(reps)]
        mean = math.fsum(pn) / reps
        var = math.fsum((x - mean) ** 2 for x in pn) / (reps - 1)
        self.assertLess(abs(mean - 250.0), 4.0 * math.sqrt(250.0 / reps))
        self.assertLess(abs(var / 250.0 - 1.0), 4.0 * math.sqrt(2.0 / reps))

    def test_poisson_frequencies(self) -> None:
        """Cell frequencies for a mean of 3.5 against the Poisson pmf."""
        rng = random.Random(5)
        lam, reps = 3.5, 40000
        counts: dict[int, int] = {}
        for _ in range(reps):
            k = _draw_poisson(rng, lam)
            counts[k] = counts.get(k, 0) + 1
        for k in range(10):
            pk = math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1.0))
            se = math.sqrt(pk * (1 - pk) / reps)
            self.assertLess(abs(counts.get(k, 0) / reps - pk), 4.0 * se, msg=f"k={k}")


class PowerFormulaTests(unittest.TestCase):
    """The normal-theory power and the Gaussian reference."""

    def test_wald_power_equals_the_formula(self) -> None:
        """The Wald power from the moments, recomputed with NormalDist."""
        kind, b0, b1, tau, m, a = "binary", -0.5, 0.8, 0.7, 12, 15
        c = cluster_summary_moments(kind, b0, tau, m)
        t = cluster_summary_moments(kind, b0 + b1, tau, m)
        s = math.sqrt((c.variance + t.variance) / a)
        d = t.mean - c.mean
        z = NormalDist().inv_cdf(0.975)
        expected = NormalDist().cdf(d / s - z) + NormalDist().cdf(-d / s - z)
        got = cluster_summary_power(kind, b0, b1, tau, m, a, test="wald")
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)

    def test_t_power_equals_the_noncentral_t(self) -> None:
        """The t power from the moments, recomputed with t_test_power."""
        kind, b0, b1, tau, m, a = "count", 0.2, 0.5, 0.6, 8, 12
        c = cluster_summary_moments(kind, b0, tau, m)
        t = cluster_summary_moments(kind, b0 + b1, tau, m)
        d = (t.mean - c.mean) / math.sqrt(0.5 * (c.variance + t.variance))
        expected = t_test_power(d, a, design="two-sample")
        got = cluster_summary_power(kind, b0, b1, tau, m, a, test="t")
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)

    def test_zero_effect_and_symmetry(self) -> None:
        """Power is the level at no effect and the effect sign is immaterial."""
        for test in ("t", "wald"):
            self.assertAlmostEqual(
                cluster_summary_power("binary", 0.0, 0.0, 0.5, 10, 10, test=test),
                0.05,
                delta=1e-12,
            )
        # moving the control to the treated side swaps the arms
        up = cluster_summary_power("binary", 0.0, 0.6, 0.5, 10, 10, test="wald")
        down = cluster_summary_power("binary", 0.6, -0.6, 0.5, 10, 10, test="wald")
        self.assertAlmostEqual(up, down, delta=1e-12)

    def test_gaussian_reference_is_cluster_treatment_power(self) -> None:
        """The limit power is cluster_treatment_power at the delta-method inputs."""
        kind, b0, b1, tau, m, a = "binary", -0.5, 0.4, 0.2, 50, 15
        g0, g1 = expit(b0), expit(b0 + b1)
        between = math.sqrt(
            0.5 * ((g0 * (1 - g0) * tau) ** 2 + (g1 * (1 - g1) * tau) ** 2)
        )
        within = math.sqrt(0.5 * (g0 * (1 - g0) + g1 * (1 - g1)))
        expected = cluster_treatment_power(a, m, between, within, g1 - g0)
        got = gaussian_limit_power(kind, b0, b1, tau, m, a)
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)
        e0, e1 = math.exp(0.2), math.exp(0.2 + 0.3)
        between = math.sqrt(0.5 * ((e0 * 0.3) ** 2 + (e1 * 0.3) ** 2))
        within = math.sqrt(0.5 * (e0 + e1))
        expected = cluster_treatment_power(10, 30, between, within, e1 - e0)
        got = gaussian_limit_power("count", 0.2, 0.3, 0.3, 30, 10)
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)

    def test_gaussian_limit_gap_falls_like_tau_squared(self) -> None:
        """The moment-based power tends to the Gaussian one as tau falls."""
        for kind, b0 in (("binary", -0.5), ("count", 0.2)):
            gaps = []
            for tau in (0.2, 0.1, 0.05, 0.025):
                m = int(4 / tau**2)
                b1 = 0.7 * tau
                exact = cluster_summary_power(kind, b0, b1, tau, m, 15)
                gaps.append(abs(exact - gaussian_limit_power(kind, b0, b1, tau, m, 15)))
            for earlier, later in zip(gaps, gaps[1:], strict=False):
                self.assertGreater(earlier / later, 3.0, msg=f"{kind} {gaps}")
                self.assertLess(earlier / later, 5.5, msg=f"{kind} {gaps}")
            self.assertLess(gaps[-1], 1e-4)


class SimulationTests(unittest.TestCase):
    """Seeded simulation against the quadrature moments and powers."""

    def test_summary_moments_match_the_quadrature(self) -> None:
        """Simulated means and variances within four standard errors."""
        for kind, b0, b1, tau, m in (
            ("binary", -0.5, 0.8, 0.7, 12),
            ("count", 0.2, 0.5, 0.6, 8),
        ):
            run = simulate_cluster_response_power(
                kind, b0, b1, tau, m, 15, replications=1500, seed=11
            )
            arms = (
                cluster_summary_moments(kind, b0, tau, m),
                cluster_summary_moments(kind, b0 + b1, tau, m),
            )
            n = 1500 * 15
            for i, arm in enumerate(arms):
                se_mean = math.sqrt(arm.variance / n)
                self.assertLess(abs(run.summary_means[i] - arm.mean), 4.0 * se_mean)
                self.assertLess(
                    abs(run.summary_variances[i] - arm.variance),
                    4.0 * run.variance_mcse[i],
                    msg=f"{kind} arm {i}",
                )
            self.assertAlmostEqual(
                run.marginal_difference, arms[1].mean - arms[0].mean, delta=1e-15
            )
            self.assertLess(
                abs(run.mean_difference - run.marginal_difference),
                4.0 * run.difference_mcse,
            )

    def test_power_matches_the_normal_theory_value(self) -> None:
        """Simulated power of both tests against the quadrature-based power."""
        cases = (
            ("binary", -0.5, 0.8, 0.7, 12, 15),
            ("count", 0.2, 0.25, 0.6, 8, 40),
            ("binary", 0.0, 0.5, 0.4, 30, 20),
        )
        for i, (kind, b0, b1, tau, m, a) in enumerate(cases):
            for test in ("t", "wald") if i < 2 else ("t",):
                run = simulate_cluster_response_power(
                    kind, b0, b1, tau, m, a, test=test, replications=1500, seed=30 + i
                )
                approx = cluster_summary_power(kind, b0, b1, tau, m, a, test=test)
                gap = abs(run.power.power - approx)
                self.assertLess(gap, 4.0 * run.power.mcse, msg=f"{kind} {test}")
                self.assertIsInstance(run, ClusterResponsePowerRun)
                self.assertEqual(run.power.failures, 0)

    def test_size_within_monte_carlo_error(self) -> None:
        """At no effect the t test holds its level in a regular setting."""
        for kind, b0, tau, m in (("binary", 0.0, 0.5, 60), ("count", 1.0, 0.4, 20)):
            run = simulate_cluster_response_power(
                kind, b0, 0.0, tau, m, 20, test="t", replications=3000, seed=2
            )
            self.assertLess(abs(run.power.power - 0.05), 3.5 * run.power.mcse)
            self.assertLess(abs(run.mean_difference), 4.0 * run.difference_mcse)

    def test_wald_size_exceeds_the_t_size_with_few_clusters(self) -> None:
        """A normal reference with 8 clusters per arm rejects more than 5 percent."""
        run = simulate_cluster_response_power(
            "binary", 0.0, 0.0, 0.5, 40, 8, test="wald", replications=3000, seed=8
        )
        self.assertGreater(run.power.power - 0.05, 3.0 * run.power.mcse)
        self.assertLess(run.power.power, 0.12)

    def test_gaussian_limit_in_the_simulation(self) -> None:
        """Small tau, large m: the simulated power equals the Gaussian one."""
        for kind, b0, seed in (("binary", -0.5, 21), ("count", 0.2, 22)):
            run = simulate_cluster_response_power(
                kind, b0, 0.035, 0.05, 1600, 15, replications=1500, seed=seed
            )
            gauss = gaussian_limit_power(kind, b0, 0.035, 0.05, 1600, 15)
            self.assertLess(abs(run.power.power - gauss), 3.5 * run.power.mcse)

    def test_reproducible_and_failures_counted(self) -> None:
        """The same seed repeats; a data set without variance is a failure."""
        one = simulate_cluster_response_power(
            "count", 0.0, 0.3, 0.5, 5, 6, replications=50, seed=3
        )
        two = simulate_cluster_response_power(
            "count", 0.0, 0.3, 0.5, 5, 6, replications=50, seed=3
        )
        self.assertEqual(one, two)
        flat = simulate_cluster_response_power(
            "binary", -40.0, 0.0, 0.0, 2, 3, replications=20, seed=1
        )
        self.assertEqual(flat.power.failures, 20)
        self.assertEqual(flat.power.rejections, 0)
        self.assertIsInstance(
            cluster_summary_moments("binary", 0.0, 0.5, 4), ClusterSummaryMoments
        )


if __name__ == "__main__":
    unittest.main()
