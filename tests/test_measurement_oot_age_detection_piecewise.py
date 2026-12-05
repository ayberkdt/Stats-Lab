"""Tests for age-dependent detection at checks and a Brownian drift in pieces.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a route
that does not use the code under test: the expected cycle of the
age-dependent policy by a double sum over a fine partition of the time of the
failure and the checks that follow it, the constant-probability policy of
``oot_frailty_imperfect`` when the detection function is constant, an
exhaustive scan of the cost rate over the age, the dense Gaussian likelihood
of the readings of a history by a Cholesky factorization, the constant-drift
likelihood and fit of ``oot_interval_brownian`` for one piece, the fits of
the separate pieces when no increment straddles a break, central differences
of the log-likelihood and the closed-form stay probability of
``oot_interval_brownian`` for pieces with equal parameters. Simulations are
only compared within a stated number of Monte Carlo standard errors and are
never expected values.

References:
    [EQ-MEAS-TRC-031], [EQ-MEAS-TRC-032], [EQ-MEAS-TRC-072],
    [EQ-MEAS-TRC-073], [EQ-MEAS-TRC-090], [EQ-MEAS-TRC-091],
    [EQ-MEAS-TRC-092], [EQ-MEAS-TRC-093], [EQ-MEAS-TRC-094].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    AgeDetection,
    DriftHistory,
    ImperfectCheckCosts,
    aged_checked_cost_rate,
    aged_checked_cycle,
    brownian_loglikelihood,
    brownian_stay_probability,
    fit_brownian_drift,
    fit_piecewise_brownian,
    imperfect_checked_cost_rate,
    imperfect_checked_cycle,
    optimal_aged_checked_age,
    optimal_imperfect_checked_age,
    piecewise_brownian_loglikelihood,
    piecewise_brownian_stay_probability,
    simulate_aged_checked_replacement,
)
from uncertis.measurement.traceability.oot_age_detection_piecewise import _legendre_rule

COSTS = ImperfectCheckCosts(
    replacement_cost=1.0,
    failure_cost=5.0,
    undetected_cost_rate=2.0,
    downtime_detected=0.2,
    downtime_preventive=0.1,
    downtime_cost_rate=3.0,
)


def weibull_survival(x: float, eta: float, beta: float) -> float:
    """Return the Weibull survival function written out.

    Args:
        x: Time.
        eta: Scale.
        beta: Shape.

    Returns:
        ``exp(-(x / eta)^beta)``.

    References:
        [EQ-MEAS-TRC-090].

    """
    return math.exp(-((x / eta) ** beta))


def double_sum_cycle(
    age: float,
    tau: float,
    det: AgeDetection,
    eta: float,
    beta: float,
    parts: int,
) -> tuple[float, float]:
    """Return ``(L, P_detected)`` by a double sum over failure and checks.

    Every check cell is cut into ``parts`` equal pieces, the failure sits at
    the midpoint of a piece with the exact Weibull probability of the piece,
    and the checks after it are walked one by one with explicit products.

    Args:
        age: Replacement age.
        tau: Check interval.
        det: Detection function.
        eta: Weibull scale.
        beta: Weibull shape.
        parts: Pieces per cell.

    Returns:
        The expected operating length and the detection probability.

    References:
        [EQ-MEAS-TRC-090].

    """
    m = int(age / tau)
    length = age * weibull_survival(m * tau, eta, beta)
    detected = 0.0
    for i in range(1, m + 1):
        for r in range(parts):
            a = (i - 1) * tau + tau * r / parts
            b = (i - 1) * tau + tau * (r + 1) / parts
            w = weibull_survival(a, eta, beta) - weibull_survival(b, eta, beta)
            x = 0.5 * (a + b)
            none = 1.0
            for j in range(i, m + 1):
                p = det.probability(j * tau - x)
                length += w * none * p * j * tau
                detected += w * none * p
                none *= 1.0 - p
            length += w * none * age
    return length, detected


class TestDetectionFunction(unittest.TestCase):
    """The stated detection function and the quadrature rule."""

    def test_rule_integrates_polynomials(self) -> None:
        """The Gauss-Legendre rule is exact for degree ``2 n - 1``."""
        for order in (8, 10, 12):
            nodes, weights = _legendre_rule(order)
            for k in range(2 * order):
                got = sum(w * x**k for x, w in zip(nodes, weights, strict=True))
                want = 0.0 if k % 2 else 2.0 / (k + 1)
                self.assertAlmostEqual(got, want, delta=1e-13)

    def test_increasing_between_the_limits(self) -> None:
        """``p(0)`` is the initial value, it rises and tends to the limit."""
        det = AgeDetection(0.2, 0.9, 0.5)
        self.assertAlmostEqual(det.probability(0.0), 0.2, delta=1e-15)
        ages = [0.0, 0.1, 0.5, 1.0, 3.0, 20.0]
        vals = [det.probability(a) for a in ages]
        self.assertEqual(vals, sorted(vals))
        want = 0.9 - 0.7 * math.exp(-1.0 / 0.5)
        self.assertAlmostEqual(det.probability(1.0), want, delta=1e-15)
        self.assertAlmostEqual(vals[-1], 0.9, delta=1e-15)

    def test_validation(self) -> None:
        """Out-of-range detection functions and policies are refused."""
        with self.assertRaises(ValueError):
            AgeDetection(0.8, 0.5)
        with self.assertRaises(ValueError):
            AgeDetection(-0.1, 0.5)
        with self.assertRaises(ValueError):
            AgeDetection(0.1, 1.5)
        with self.assertRaises(ValueError):
            AgeDetection(0.1, 0.5, 0.0)
        det = AgeDetection(0.2, 0.5)
        with self.assertRaises(ValueError):
            aged_checked_cycle(math.inf, 0.2, det, 1.0, 2.0, COSTS)
        with self.assertRaises(ValueError):
            aged_checked_cycle(100.0, 0.2, det, 1.0, 2.0, COSTS)
        with self.assertRaises(ValueError):
            simulate_aged_checked_replacement(
                1.0, 0.2, det, 1.0, 2.0, COSTS, n_cycles=1, seed=1
            )


class TestAgedPolicy(unittest.TestCase):
    """The expected cycle, cost rate and optimal age."""

    def test_constant_function_is_the_imperfect_check(self) -> None:
        """A constant function gives the policy of ``oot_frailty_imperfect``."""
        for beta in (0.7, 1.7, 3.0):
            for p in (0.3, 1.0):
                for age in (0.9, 2.3):
                    det = AgeDetection(p, p, 0.5)
                    new = aged_checked_cycle(age, 0.25, det, 1.5, beta, COSTS)
                    old = imperfect_checked_cycle(age, 0.25, p, 1.5, beta, COSTS)
                    for a, b in (
                        (new.operating_length, old.operating_length),
                        (new.length, old.length),
                        (new.undetected, old.undetected),
                        (new.expected_cost, old.expected_cost),
                        (new.detected_probability, old.detected_probability),
                        (new.failure_probability, old.failure_probability),
                    ):
                        self.assertAlmostEqual(a / b, 1.0, delta=1e-12)
                    rate = aged_checked_cost_rate(age, 0.25, det, 1.5, beta, COSTS)
                    base = imperfect_checked_cost_rate(age, 0.25, p, 1.5, beta, COSTS)
                    self.assertAlmostEqual(rate / base, 1.0, delta=1e-12)

    def test_double_sum(self) -> None:
        """The cycle equals a double sum over the failure and the checks."""
        det = AgeDetection(0.15, 0.85, 0.4)
        for age, beta in ((1.7, 1.8), (2.45, 1.3)):
            cyc = aged_checked_cycle(age, 0.35, det, 1.6, beta, COSTS)
            length, detected = double_sum_cycle(age, 0.35, det, 1.6, beta, 2500)
            self.assertAlmostEqual(cyc.operating_length / length, 1.0, delta=2e-7)
            self.assertAlmostEqual(cyc.detected_probability, detected, delta=2e-7)
            # the undetected time from E[min(X, T)] by Simpson's rule
            n = 4000
            h = age / n
            vals = [weibull_survival(k * h, 1.6, beta) for k in range(n + 1)]
            mean_min = (h / 3.0) * (
                vals[0] + vals[-1] + 4.0 * sum(vals[1:-1:2]) + 2.0 * sum(vals[2:-1:2])
            )
            self.assertAlmostEqual(cyc.undetected, length - mean_min, delta=1e-6)
            self.assertAlmostEqual(
                cyc.expected_cost,
                COSTS.replacement_cost
                + COSTS.failure_cost * cyc.failure_probability
                + COSTS.undetected_cost_rate * cyc.undetected
                + COSTS.downtime_cost_rate
                * (
                    COSTS.downtime_detected * cyc.detected_probability
                    + COSTS.downtime_preventive * (1.0 - cyc.detected_probability)
                ),
                delta=1e-12,
            )

    def test_between_the_constant_policies(self) -> None:
        """Detection lies between the constant ``p_0`` and ``p_inf`` policies."""
        det = AgeDetection(0.2, 0.9, 0.5)
        low = imperfect_checked_cycle(2.0, 0.3, 0.2, 1.5, 2.0, COSTS)
        high = imperfect_checked_cycle(2.0, 0.3, 0.9, 1.5, 2.0, COSTS)
        mid = aged_checked_cycle(2.0, 0.3, det, 1.5, 2.0, COSTS)
        self.assertLess(low.detected_probability, mid.detected_probability)
        self.assertLess(mid.detected_probability, high.detected_probability)
        self.assertLess(high.undetected, mid.undetected)
        self.assertLess(mid.undetected, low.undetected)

    def test_age_below_the_first_check(self) -> None:
        """Before the first check nothing is found and the cycle ends at T."""
        det = AgeDetection(0.2, 0.9, 0.5)
        cyc = aged_checked_cycle(0.4, 0.5, det, 1.5, 2.0, COSTS)
        self.assertEqual(cyc.detected_probability, 0.0)
        self.assertAlmostEqual(cyc.operating_length, 0.4, delta=1e-15)

    def test_simulation_within_mcse(self) -> None:
        """Seeded renewal simulations agree within four standard errors."""
        det = AgeDetection(0.2, 0.9, 0.4)
        for age, tau, eta, beta, seed in (
            (1.4, 0.3, 1.5, 2.0, 11),
            (2.2, 0.45, 1.2, 1.4, 12),
        ):
            sim = simulate_aged_checked_replacement(
                age, tau, det, eta, beta, COSTS, n_cycles=60000, seed=seed
            )
            rate = aged_checked_cost_rate(age, tau, det, eta, beta, COSTS)
            self.assertLess(abs(sim.cost_rate - rate), 4.0 * sim.standard_error)
            cyc = aged_checked_cycle(age, tau, det, eta, beta, COSTS)
            self.assertAlmostEqual(
                sim.failure_fraction, cyc.failure_probability, delta=0.01
            )

    def test_optimal_age_against_a_scan(self) -> None:
        """The optimal age is not worse than an exhaustive scan of the rate."""
        det = AgeDetection(0.2, 0.9, 0.4)
        tau, eta, beta = 0.3, 1.5, 2.2
        best = optimal_aged_checked_age(tau, det, eta, beta, COSTS)
        ages = {0.01 + 0.0035 * k for k in range(620)}
        ages.update(j * tau for j in range(1, 8))
        scan = min(
            (aged_checked_cost_rate(a, tau, det, eta, beta, COSTS), a)
            for a in sorted(ages)
            if a <= 2.17
        )
        self.assertLessEqual(best.cost_rate, scan[0] + 1e-12)
        self.assertLess(abs(best.age - scan[1]), 0.0036)
        self.assertTrue(best.finite_minimum)
        self.assertAlmostEqual(
            aged_checked_cost_rate(best.age, tau, det, eta, beta, COSTS),
            best.cost_rate,
            delta=1e-15,
        )

    def test_optimal_age_with_a_constant_function(self) -> None:
        """A constant function has the optimal age of the imperfect check."""
        det = AgeDetection(0.6, 0.6, 1.0)
        new = optimal_aged_checked_age(0.3, det, 1.5, 2.2, COSTS)
        old = optimal_imperfect_checked_age(0.3, 0.6, 1.5, 2.2, COSTS)
        self.assertAlmostEqual(new.cost_rate / old.cost_rate, 1.0, delta=1e-9)
        self.assertAlmostEqual(new.age, old.age, delta=1e-5)

    def test_cap_is_reported(self) -> None:
        """A policy maximum below the minimizer is used and reported."""
        det = AgeDetection(0.2, 0.9, 0.4)
        free = optimal_aged_checked_age(0.3, det, 1.5, 2.2, COSTS)
        capped = optimal_aged_checked_age(0.3, det, 1.5, 2.2, COSTS, max_age=0.3)
        self.assertLessEqual(capped.age, 0.3 + 1e-12)
        self.assertGreaterEqual(capped.cost_rate, free.cost_rate - 1e-12)


# ---------------------------------------------------------- Brownian pieces


def make_histories(
    seed: int,
    n: int,
    breaks: tuple[float, ...],
    drifts: tuple[float, ...],
    sigmas: tuple[float, ...],
    n_read: int = 5,
    horizon: float = 6.0,
) -> list[DriftHistory]:
    """Simulate histories of a Brownian drift in pieces at random times.

    Args:
        seed: Seed of the random source.
        n: Number of histories.
        breaks: Break times.
        drifts: Drift of every piece.
        sigmas: Diffusion of every piece.
        n_read: Readings after the first.
        horizon: Largest reading time.

    Returns:
        The histories, with a first reading at time zero.

    References:
        [EQ-MEAS-TRC-092].

    """
    rng = random.Random(seed)
    edges = (0.0, *breaks, math.inf)
    out = []
    for _ in range(n):
        times = [0.0, *sorted(rng.uniform(0.1, horizon) for _ in range(n_read))]
        y = [0.0]
        for k in range(1, len(times)):
            mean = var = 0.0
            for j in range(len(drifts)):
                o = max(0.0, min(times[k], edges[j + 1]) - max(times[k - 1], edges[j]))
                mean += o * drifts[j]
                var += o * sigmas[j] ** 2
            y.append(y[-1] + rng.gauss(mean, math.sqrt(var)))
        out.append(DriftHistory(tuple(times), tuple(y)))
    return out


def dense_loglik(
    history: DriftHistory,
    breaks: tuple[float, ...],
    drifts: tuple[float, ...],
    sigmas: tuple[float, ...],
) -> float:
    """Return the Gaussian log-density of a history given its first reading.

    The later readings have the mean ``M(t_k) - M(t_1)`` and the covariance
    ``V(min(t_a, t_b)) - V(t_1)``, with ``M`` and ``V`` the integrated drift
    and variance rate; the density is evaluated by a Cholesky factorization.

    Args:
        history: One history.
        breaks: Break times.
        drifts: Drift of every piece.
        sigmas: Diffusion of every piece.

    Returns:
        The log-density.

    References:
        [EQ-MEAS-TRC-092].

    """
    edges = (0.0, *breaks, math.inf)

    def integrated(t: float, values: tuple[float, ...]) -> float:
        """Return ``int_0^t value(s) ds`` for a piecewise-constant value.

        Args:
            t: Time.
            values: Value of every piece.

        Returns:
            The integral.

        References:
            [EQ-MEAS-TRC-092].

        """
        return sum(
            max(0.0, min(t, edges[j + 1]) - edges[j]) * v for j, v in enumerate(values)
        )

    var_rate = tuple(s * s for s in sigmas)
    t0 = history.times[0]
    ts = history.times[1:]
    n = len(ts)
    mean = [integrated(t, drifts) - integrated(t0, drifts) for t in ts]
    resid = [
        history.deviations[k + 1] - history.deviations[0] - mean[k] for k in range(n)
    ]
    cov = [
        [
            integrated(min(ts[a], ts[b]), var_rate) - integrated(t0, var_rate)
            for b in range(n)
        ]
        for a in range(n)
    ]
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = cov[i][j] - sum(chol[i][k] * chol[j][k] for k in range(j))
            chol[i][j] = math.sqrt(s) if i == j else s / chol[j][j]
    z = [0.0] * n
    for i in range(n):
        z[i] = (resid[i] - sum(chol[i][k] * z[k] for k in range(i))) / chol[i][i]
    logdet = 2.0 * sum(math.log(chol[i][i]) for i in range(n))
    return -0.5 * (n * math.log(2.0 * math.pi) + logdet + sum(v * v for v in z))


BREAKS = (2.0, 4.0)
DRIFTS = (0.5, -0.2, 0.3)
SIGMAS = (0.6, 1.1, 0.8)


class TestPiecewiseLikelihood(unittest.TestCase):
    """The log-likelihood of readings in pieces."""

    def test_dense_gaussian_likelihood(self) -> None:
        """The increment likelihood equals the dense Gaussian density."""
        hists = make_histories(3, 6, BREAKS, DRIFTS, SIGMAS)
        hists.append(DriftHistory((0.5, 1.7, 2.6, 4.4, 5.0), (0.1, 0.4, 0.2, 0.9, 0.3)))
        got = piecewise_brownian_loglikelihood(hists, BREAKS, DRIFTS, SIGMAS)
        want = sum(dense_loglik(h, BREAKS, DRIFTS, SIGMAS) for h in hists)
        self.assertAlmostEqual(got / want, 1.0, delta=1e-12)

    def test_one_piece_is_the_constant_drift(self) -> None:
        """With one piece the likelihood is that of ``oot_interval_brownian``."""
        hists = make_histories(4, 8, (), (0.4,), (0.7,))
        got = piecewise_brownian_loglikelihood(hists, [], [0.31], [0.77])
        want = brownian_loglikelihood(hists, 0.31, 0.77)
        self.assertAlmostEqual(got / want, 1.0, delta=1e-12)

    def test_equal_pieces_are_one_piece(self) -> None:
        """Pieces with equal parameters give the one-piece likelihood."""
        hists = make_histories(5, 8, BREAKS, DRIFTS, SIGMAS)
        got = piecewise_brownian_loglikelihood(hists, BREAKS, [0.31] * 3, [0.77] * 3)
        want = brownian_loglikelihood(hists, 0.31, 0.77)
        self.assertAlmostEqual(got / want, 1.0, delta=1e-12)

    def test_validation(self) -> None:
        """Wrong numbers of parameters and bad breaks are refused."""
        hists = make_histories(6, 3, BREAKS, DRIFTS, SIGMAS)
        with self.assertRaises(ValueError):
            piecewise_brownian_loglikelihood(hists, BREAKS, DRIFTS[:2], SIGMAS)
        with self.assertRaises(ValueError):
            piecewise_brownian_loglikelihood(hists, [4.0, 2.0], DRIFTS, SIGMAS)
        with self.assertRaises(ValueError):
            piecewise_brownian_loglikelihood(hists, BREAKS, DRIFTS, (0.6, 0.0, 0.8))
        with self.assertRaises(ValueError):
            piecewise_brownian_loglikelihood([], BREAKS, DRIFTS, SIGMAS)


class TestPiecewiseFit(unittest.TestCase):
    """The maximum-likelihood fit in pieces."""

    def test_one_piece_is_the_constant_fit(self) -> None:
        """With one piece the fit is ``fit_brownian_drift`` at 1e-12."""
        hists = make_histories(7, 12, (), (0.4,), (0.7,))
        fit = fit_piecewise_brownian(hists, [])
        ref = fit_brownian_drift(hists)
        self.assertAlmostEqual(fit.drifts[0], ref.drift, delta=1e-12)
        self.assertAlmostEqual(fit.sigmas[0], ref.sigma, delta=1e-12)
        self.assertAlmostEqual(fit.loglik / ref.loglik, 1.0, delta=1e-12)
        self.assertAlmostEqual(fit.se_drifts[0], ref.se_drift, delta=1e-12)
        se_sigma = ref.sigma * math.sqrt(ref.covariance[1][1])
        self.assertAlmostEqual(fit.se_sigmas[0], se_sigma, delta=1e-12)

    def test_separate_pieces_without_straddling(self) -> None:
        """Increments that do not straddle the break give the separate fits."""
        h1, h2 = [], []
        rng = random.Random(8)
        for _ in range(10):
            ta = [0.0, *sorted(rng.uniform(0.1, 1.9) for _ in range(3)), 2.0]
            tb = [2.0, *sorted(rng.uniform(2.1, 5.9) for _ in range(4)), 6.0]
            ya = [0.0]
            for k in range(1, len(ta)):
                dt = ta[k] - ta[k - 1]
                ya.append(ya[-1] + rng.gauss(0.5 * dt, 0.6 * math.sqrt(dt)))
            yb = [ya[-1]]
            for k in range(1, len(tb)):
                dt = tb[k] - tb[k - 1]
                yb.append(yb[-1] + rng.gauss(-0.2 * dt, 1.1 * math.sqrt(dt)))
            h1.append(DriftHistory(tuple(ta), tuple(ya)))
            h2.append(DriftHistory(tuple(tb), tuple(yb)))
        joint = [
            DriftHistory(a.times + b.times[1:], a.deviations + b.deviations[1:])
            for a, b in zip(h1, h2, strict=True)
        ]
        fit = fit_piecewise_brownian(joint, [2.0])
        ref1, ref2 = fit_brownian_drift(h1), fit_brownian_drift(h2)
        self.assertAlmostEqual(fit.drifts[0], ref1.drift, delta=1e-11)
        self.assertAlmostEqual(fit.drifts[1], ref2.drift, delta=1e-11)
        self.assertAlmostEqual(fit.sigmas[0], ref1.sigma, delta=1e-11)
        self.assertAlmostEqual(fit.sigmas[1], ref2.sigma, delta=1e-11)
        self.assertAlmostEqual(fit.loglik, ref1.loglik + ref2.loglik, delta=1e-9)
        self.assertEqual(fit.iterations, 1)

    def test_maximum_by_differences(self) -> None:
        """With straddling increments the scores vanish and the maximum holds."""
        hists = make_histories(9, 25, BREAKS, DRIFTS, SIGMAS)
        fit = fit_piecewise_brownian(hists, BREAKS)
        self.assertLess(fit.gradient_norm, 1e-12)
        self.assertAlmostEqual(
            piecewise_brownian_loglikelihood(hists, BREAKS, fit.drifts, fit.sigmas),
            fit.loglik,
            delta=1e-9,
        )

        def ell(mu: tuple[float, ...], sig: tuple[float, ...]) -> float:
            """Return the log-likelihood of the data at parameters.

            Args:
                mu: Drifts.
                sig: Diffusions.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-092].

            """
            return piecewise_brownian_loglikelihood(hists, BREAKS, mu, sig)

        eps = 1e-5
        for k in range(3):
            up = tuple(m + (eps if j == k else 0.0) for j, m in enumerate(fit.drifts))
            dn = tuple(m - (eps if j == k else 0.0) for j, m in enumerate(fit.drifts))
            grad = (ell(up, fit.sigmas) - ell(dn, fit.sigmas)) / (2 * eps)
            self.assertLess(abs(grad), 1e-6)
            su = tuple(
                s * (1 + (eps if j == k else 0.0)) for j, s in enumerate(fit.sigmas)
            )
            sd = tuple(
                s * (1 - (eps if j == k else 0.0)) for j, s in enumerate(fit.sigmas)
            )
            grad = (ell(fit.drifts, su) - ell(fit.drifts, sd)) / (2 * eps)
            self.assertLess(abs(grad), 1e-5)
            # not improved by a perturbation of either parameter
            for step in (-0.02, 0.02):
                mu = tuple(
                    m + (step if j == k else 0.0) for j, m in enumerate(fit.drifts)
                )
                sg = tuple(
                    s * (1 + (step if j == k else 0.0))
                    for j, s in enumerate(fit.sigmas)
                )
                self.assertLess(ell(mu, fit.sigmas), fit.loglik)
                self.assertLess(ell(fit.drifts, sg), fit.loglik)

    def test_standard_errors_by_second_differences(self) -> None:
        """The drift errors equal the inverse Hessian of the likelihood."""
        hists = make_histories(10, 25, BREAKS, DRIFTS, SIGMAS)
        fit = fit_piecewise_brownian(hists, BREAKS)
        h = 1e-3

        def ell(shift: tuple[float, ...]) -> float:
            """Return the log-likelihood with the drifts shifted.

            Args:
                shift: Shift of every drift.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-092].

            """
            mu = tuple(m + d for m, d in zip(fit.drifts, shift, strict=True))
            return piecewise_brownian_loglikelihood(hists, BREAKS, mu, fit.sigmas)

        def unit(i: int, a: float) -> list[float]:
            """Return a vector with ``a`` at position ``i``.

            Args:
                i: Position.
                a: Value.

            Returns:
                The vector of three entries.

            References:
                [EQ-MEAS-TRC-092].

            """
            return [a if j == i else 0.0 for j in range(3)]

        hess = [[0.0] * 3 for _ in range(3)]
        for a in range(3):
            for b in range(3):
                pts = []
                for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    v = [
                        x + y
                        for x, y in zip(unit(a, sa * h), unit(b, sb * h), strict=True)
                    ]
                    pts.append(sa * sb * ell(tuple(v)))
                hess[a][b] = -sum(pts) / (4.0 * h * h)
        # invert the 3 x 3 information by solving against unit vectors
        inv_diag = []
        for k in range(3):
            aug = [row[:] + [1.0 if i == k else 0.0] for i, row in enumerate(hess)]
            for c in range(3):
                piv = max(range(c, 3), key=lambda r: abs(aug[r][c]))
                aug[c], aug[piv] = aug[piv], aug[c]
                for r in range(3):
                    if r != c:
                        f = aug[r][c] / aug[c][c]
                        aug[r] = [
                            x - f * y for x, y in zip(aug[r], aug[c], strict=True)
                        ]
            inv_diag.append(aug[k][3] / aug[k][k])
        for k in range(3):
            self.assertAlmostEqual(fit.se_drifts[k] ** 2 / inv_diag[k], 1.0, delta=1e-5)
        # the expected information of a variance rate: the variance of the
        # score is checked through the single-piece formula sigma / sqrt(2 N)
        one = fit_piecewise_brownian(hists, [])
        n_inc = sum(len(h_.times) - 1 for h_ in hists)
        self.assertAlmostEqual(
            one.se_sigmas[0], one.sigmas[0] / math.sqrt(2.0 * n_inc), delta=1e-12
        )

    def test_seeded_recovery_and_coverage(self) -> None:
        """Seeded refits recover the pieces and their intervals cover."""
        reps = 120
        cover_mu = [0, 0, 0]
        cover_sg = [0, 0, 0]
        mean_mu = [0.0, 0.0, 0.0]
        for r in range(reps):
            hists = make_histories(1000 + r, 30, BREAKS, DRIFTS, SIGMAS)
            fit = fit_piecewise_brownian(hists, BREAKS)
            for k in range(3):
                mean_mu[k] += fit.drifts[k] / reps
                if abs(fit.drifts[k] - DRIFTS[k]) < 1.96 * fit.se_drifts[k]:
                    cover_mu[k] += 1
                if abs(fit.sigmas[k] - SIGMAS[k]) < 1.96 * fit.se_sigmas[k]:
                    cover_sg[k] += 1
        for k in range(3):
            self.assertGreater(cover_mu[k] / reps, 0.85)
            self.assertLess(cover_mu[k] / reps, 0.995)
            self.assertGreater(cover_sg[k] / reps, 0.80)
            self.assertAlmostEqual(mean_mu[k], DRIFTS[k], delta=0.04)

    def test_unidentified_pieces_are_refused(self) -> None:
        """A piece without enough overlapping increments is refused."""
        hists = make_histories(11, 5, (), (0.4,), (0.7,), horizon=1.5)
        with self.assertRaises(ValueError):
            fit_piecewise_brownian(hists, [3.0])
        with self.assertRaises(ValueError):
            fit_piecewise_brownian(hists[:0], [])


def band_simulation(
    time: float,
    breaks: tuple[float, ...],
    drifts: tuple[float, ...],
    sigmas: tuple[float, ...],
    lower: float,
    upper: float,
    start: float,
    n: int,
    seed: int,
) -> tuple[float, float]:
    """Return the simulated stay probability and its standard error.

    The path is generated on a grid of 0.02 that contains the breaks, with
    the bridge probability of crossing a limit between two grid points
    ``exp(-2 (u - a)(u - b) / (sigma^2 dt))``.

    Args:
        time: End time.
        breaks: Break times.
        drifts: Drift of every piece.
        sigmas: Diffusion of every piece.
        lower: Lower limit.
        upper: Upper limit.
        start: Start.
        n: Number of paths.
        seed: Seed.

    Returns:
        ``(estimate, standard error)``.

    References:
        [EQ-MEAS-TRC-094] (a check, never an expected value).

    """
    rng = random.Random(seed)
    edges = (0.0, *breaks, math.inf)
    grid = sorted({0.02 * k for k in range(int(time / 0.02) + 1)} | {time, *breaks})
    grid = [g for g in grid if g <= time + 1e-12]
    steps = []
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        if b - a < 1e-12:
            continue
        k = max(j for j in range(len(drifts)) if edges[j] <= a + 1e-12)
        steps.append((b - a, drifts[k], sigmas[k]))
    total = 0.0
    total2 = 0.0
    for _ in range(n):
        x = start
        alive = 1.0
        for dt, mu, sg in steps:
            y = x + rng.gauss(mu * dt, sg * math.sqrt(dt))
            if not lower < y < upper:
                alive = 0.0
                break
            c = 2.0 / (sg * sg * dt)
            alive *= (1.0 - math.exp(-c * (upper - x) * (upper - y))) * (
                1.0 - math.exp(-c * (x - lower) * (y - lower))
            )
            x = y
        total += alive
        total2 += alive * alive
    mean = total / n
    var = max(total2 / n - mean * mean, 0.0) / (n - 1)
    return mean, math.sqrt(var)


class TestPiecewiseStay(unittest.TestCase):
    """The stay probability by a recursion over the pieces."""

    def test_one_piece_is_the_closed_form(self) -> None:
        """With one piece (or breaks beyond the time) it is the known series."""
        want = brownian_stay_probability(1.5, 0.3, 0.8, -2.0, 2.5, 0.2)
        got = piecewise_brownian_stay_probability(1.5, [], [0.3], [0.8], -2.0, 2.5, 0.2)
        self.assertAlmostEqual(got, want, delta=1e-12)
        got = piecewise_brownian_stay_probability(
            1.5, [3.0, 5.0], [0.3, -1.0, 2.0], [0.8, 2.0, 0.1], -2.0, 2.5, 0.2
        )
        self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertEqual(
            piecewise_brownian_stay_probability(0.0, [1.0], [0.3, 0.1], [1, 2], -1, 1),
            1.0,
        )

    def test_equal_pieces_are_one_piece(self) -> None:
        """Pieces with equal parameters give the one-piece probability."""
        for time in (1.0, 3.0, 6.0):
            want = brownian_stay_probability(time, 0.3, 0.8, -2.0, 2.5, 0.2)
            got = piecewise_brownian_stay_probability(
                time, [0.7, 2.0], [0.3] * 3, [0.8] * 3, -2.0, 2.5, 0.2
            )
            self.assertAlmostEqual(got, want, delta=1e-9)
        want = brownian_stay_probability(2.5, -0.4, 1.3, -1.0, 3.0, 1.0)
        got = piecewise_brownian_stay_probability(
            2.5, [0.3, 0.9, 1.4, 2.0], [-0.4] * 5, [1.3] * 5, -1.0, 3.0, 1.0
        )
        self.assertAlmostEqual(got, want, delta=1e-9)

    def test_against_simulation(self) -> None:
        """Seeded bridge simulations agree within four standard errors."""
        cases = (
            (2.4, (1.0,), (0.6, -0.9), (0.7, 1.2), -2.0, 2.0, 0.0, 21),
            (3.0, (1.0, 2.2), (0.5, -0.4, 0.8), (0.9, 0.6, 1.0), -1.5, 2.5, 0.3, 22),
        )
        for time, br, mu, sg, lo, hi, x0, seed in cases:
            got = piecewise_brownian_stay_probability(time, br, mu, sg, lo, hi, x0)
            est, se = band_simulation(time, br, mu, sg, lo, hi, x0, 10000, seed)
            self.assertLess(abs(got - est), 4.0 * se)
            self.assertGreater(got, 0.0)
            self.assertLess(got, 1.0)

    def test_decreasing_in_time_and_fit_method(self) -> None:
        """The probability falls with time and the fit method agrees."""
        args = ([1.0, 2.0], [0.5, -0.5, 0.2], [0.8, 1.0, 0.7], -2.0, 2.0)
        vals = [
            piecewise_brownian_stay_probability(t, *args) for t in (0.5, 1.5, 2.5, 4.0)
        ]
        self.assertEqual(vals, sorted(vals, reverse=True))
        hists = make_histories(12, 20, BREAKS, DRIFTS, SIGMAS)
        fit = fit_piecewise_brownian(hists, BREAKS)
        direct = piecewise_brownian_stay_probability(
            3.0, BREAKS, fit.drifts, fit.sigmas, -2.5, 2.5, 0.0
        )
        self.assertAlmostEqual(
            fit.stay_probability(3.0, -2.5, 2.5), direct, delta=1e-15
        )

    def test_validation(self) -> None:
        """Bad arguments and pieces too short for the grid are refused."""
        with self.assertRaises(ValueError):
            piecewise_brownian_stay_probability(1.0, [0.5], [0.1], [1.0, 1.0], -1, 1)
        with self.assertRaises(ValueError):
            piecewise_brownian_stay_probability(
                1.0, [0.5], [0.1, 0.2], [1.0, 1.0], -1, 1, 2.0
            )
        with self.assertRaises(ValueError):
            piecewise_brownian_stay_probability(
                1.0, [1e-6], [0.1, 0.2], [0.01, 1.0], -1, 1
            )


if __name__ == "__main__":
    unittest.main()
