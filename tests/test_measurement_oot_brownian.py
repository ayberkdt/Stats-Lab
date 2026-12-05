"""Tests for interval-censored out-of-tolerance times and Brownian drift.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is an analytic value recomputed in
the test by a route that does not use the code under test (the right-censored
fit of ``oot_survival`` when the intervals shrink to points, second
differences of the public log-likelihood, a zoomed likelihood grid, a
Nelder-Mead maximization, the one-barrier closed form, the second of two
series representations, a Brownian-bridge simulation); a simulation is only
compared within a stated number of Monte Carlo standard errors and is never
an expected value.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-022], [EQ-MEAS-TRC-023],
    [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-031], [EQ-MEAS-TRC-032],
    [EQ-MEAS-TRC-033].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    BrownianDriftFit,
    DriftHistory,
    IntervalOotRecord,
    OotRecord,
    brownian_interval,
    brownian_loglikelihood,
    brownian_stay_probability,
    fit_brownian_drift,
    fit_interval_weibull,
    fit_weibull_oot,
    interval_record_from_checks,
    interval_weibull_loglikelihood,
    weibull_interval,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    _group,
    _loglik_grad,
    _stay_eigen,
    _stay_images,
)
from uncertis.numerics.optimize import minimize_nelder_mead

N01 = NormalDist()
CHECKS = [0.5 * k for k in range(1, 7)]


def weibull_draw(rng: random.Random, eta: float, beta: float) -> float:
    """Return one Weibull variate by inversion.

    Args:
        rng: Random source.
        eta: Scale.
        beta: Shape.

    Returns:
        ``eta (-log U)^(1/beta)``.

    References:
        [EQ-MEAS-TRC-030]. Inversion of ``S(t) = exp(-(t/eta)^beta)``.

    """
    return eta * (-math.log(1.0 - rng.random())) ** (1.0 / beta)


def checked_records(seed: int, n: int) -> list[IntervalOotRecord]:
    """Return ``n`` interval records of Weibull(2, 1.8) times on fixed checks.

    Args:
        seed: Seed of the random source.
        n: Number of instruments.

    Returns:
        Records from checks every 0.5 time units up to 3.

    References:
        [EQ-MEAS-TRC-030].

    """
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        x = weibull_draw(rng, 2.0, 1.8)
        out.append(interval_record_from_checks(CHECKS, [x <= t for t in CHECKS]))
    return out


def mixed_records() -> list[IntervalOotRecord]:
    """Return a small record set with every kind of record.

    Returns:
        Exact, interval, left-censored and right-censored records.

    References:
        [EQ-MEAS-TRC-030].

    """
    return [
        IntervalOotRecord(1.2, 1.2),
        IntervalOotRecord(0.7, 0.7),
        IntervalOotRecord(2.1, 2.1),
        IntervalOotRecord(0.5, 1.0),
        IntervalOotRecord(1.0, 1.5),
        IntervalOotRecord(1.0, 1.5),
        IntervalOotRecord(2.0, 3.0),
        IntervalOotRecord(0.0, 0.5),
        IntervalOotRecord(3.0, math.inf),
        IntervalOotRecord(3.0, math.inf),
        IntervalOotRecord(1.5, math.inf),
    ]


class IntervalRecordTests(unittest.TestCase):
    """Records from checks and their validation."""

    def test_record_from_checks(self) -> None:
        """First out-of-tolerance check gives (previous, check]."""
        r = interval_record_from_checks([1.0, 2.0, 3.0], [False, True, True])
        self.assertEqual((r.lower, r.upper), (1.0, 2.0))
        r = interval_record_from_checks([1.0, 2.0], [True, False])
        self.assertEqual((r.lower, r.upper), (0.0, 1.0))
        r = interval_record_from_checks([1.0, 2.0], [False, False])
        self.assertEqual((r.lower, r.upper), (2.0, math.inf))

    def test_invalid_records(self) -> None:
        """Ill-posed records and check lists are refused."""
        for lo, hi in [(-1.0, 1.0), (2.0, 1.0), (0.0, 0.0), (0.0, math.inf)]:
            with self.assertRaises(ValueError):
                IntervalOotRecord(lo, hi)
        with self.assertRaises(ValueError):
            interval_record_from_checks([2.0, 1.0], [False, False])
        with self.assertRaises(ValueError):
            interval_record_from_checks([1.0], [False, True])
        with self.assertRaises(ValueError):
            fit_interval_weibull([])
        with self.assertRaises(ValueError):
            fit_interval_weibull([IntervalOotRecord(1.0, math.inf)])
        with self.assertRaises(ValueError):
            interval_weibull_loglikelihood(mixed_records(), -1.0, 1.0)


class IntervalWeibullTests(unittest.TestCase):
    """Maximum likelihood with interval-censored records."""

    def test_scores_equal_differences(self) -> None:
        """Analytic scores equal central differences of the log-likelihood."""
        recs = mixed_records()
        groups = _group(recs)
        for eta, beta in [(1.7, 1.3), (0.9, 2.4), (3.0, 0.8)]:
            mu, rho = math.log(eta), math.log(beta)
            h = 1e-6

            def ll(m: float, r: float) -> float:
                """Return the public log-likelihood in ``(mu, rho)``."""
                return interval_weibull_loglikelihood(recs, math.exp(m), math.exp(r))

            d_mu = (ll(mu + h, rho) - ll(mu - h, rho)) / (2 * h)
            d_rho = (ll(mu, rho + h) - ll(mu, rho - h)) / (2 * h)
            _, g_mu, g_rho = _loglik_grad(groups, mu, beta)
            self.assertAlmostEqual(g_mu, d_mu, delta=1e-6 * (1 + abs(d_mu)))
            self.assertAlmostEqual(g_rho, d_rho, delta=1e-6 * (1 + abs(d_rho)))

    def test_likelihood_is_probability_of_intervals(self) -> None:
        """Log-likelihood equals the sum of logs of survival differences."""
        recs = [IntervalOotRecord(0.5, 1.0), IntervalOotRecord(2.0, math.inf)]
        eta, beta = 1.7, 1.3

        def surv(t: float) -> float:
            """Return ``exp(-(t/eta)^beta)``."""
            return math.exp(-((t / eta) ** beta))

        expected = math.log(surv(0.5) - surv(1.0)) + math.log(surv(2.0))
        got = interval_weibull_loglikelihood(recs, eta, beta)
        self.assertAlmostEqual(got, expected, delta=1e-12 * abs(expected))

    def test_grid_does_not_beat_fit(self) -> None:
        """Zoomed likelihood grid: no point exceeds the fit and it agrees."""
        recs = checked_records(11, 120) + mixed_records()
        fit = fit_interval_weibull(recs)
        self.assertTrue(fit.converged)
        c_eta, c_beta = 3.0, 2.0
        w_eta, w_beta = 2.8, 1.8
        best = (-math.inf, c_eta, c_beta)
        for _ in range(5):
            n = 41
            for i in range(n):
                for j in range(n):
                    e = c_eta + w_eta * (2 * i / (n - 1) - 1)
                    b = c_beta + w_beta * (2 * j / (n - 1) - 1)
                    if e <= 0 or b <= 0:
                        continue
                    v = interval_weibull_loglikelihood(recs, e, b)
                    if v > best[0]:
                        best = (v, e, b)
            c_eta, c_beta = best[1], best[2]
            w_eta *= 0.12
            w_beta *= 0.12
        self.assertLessEqual(best[0], fit.loglik + 1e-12)
        self.assertAlmostEqual(best[1], fit.eta, delta=2e-4 * fit.eta)
        self.assertAlmostEqual(best[2], fit.beta, delta=2e-4 * fit.beta)
        self.assertLess(fit.gradient_norm, 1e-8)

    def test_information_equals_second_differences(self) -> None:
        """Covariance is the inverse of second differences of the loglik."""
        recs = checked_records(12, 150)
        fit = fit_interval_weibull(recs)
        assert fit.covariance is not None
        mu, rho = math.log(fit.eta), math.log(fit.beta)
        h = 2e-3

        def ll(m: float, r: float) -> float:
            """Return the public log-likelihood in ``(mu, rho)``."""
            return interval_weibull_loglikelihood(recs, math.exp(m), math.exp(r))

        f0 = ll(mu, rho)
        h_mm = (ll(mu + h, rho) - 2 * f0 + ll(mu - h, rho)) / h**2
        h_rr = (ll(mu, rho + h) - 2 * f0 + ll(mu, rho - h)) / h**2
        h_mr = (
            ll(mu + h, rho + h)
            - ll(mu + h, rho - h)
            - ll(mu - h, rho + h)
            + ll(mu - h, rho - h)
        ) / (4 * h * h)
        det = h_mm * h_rr - h_mr**2
        inv = ((-h_rr / det, h_mr / det), (h_mr / det, -h_mm / det))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    fit.covariance[i][j],
                    inv[i][j],
                    delta=2e-4 * math.sqrt(abs(inv[i][i] * inv[j][j])),
                )

    def test_exact_records_equal_right_censored_fit(self) -> None:
        """Exact times and right censoring reproduce ``fit_weibull_oot``."""
        rng = random.Random(5)
        old = []
        for _ in range(60):
            x = weibull_draw(rng, 2.0, 1.8)
            old.append(OotRecord(x, True) if x < 3.0 else OotRecord(3.0, False))
        ref = fit_weibull_oot(old)
        new = [
            IntervalOotRecord(r.time, r.time)
            if r.out_of_tolerance
            else IntervalOotRecord(r.time, math.inf)
            for r in old
        ]
        fit = fit_interval_weibull(new)
        self.assertAlmostEqual(fit.eta, ref.eta, delta=1e-9 * ref.eta)
        self.assertAlmostEqual(fit.beta, ref.beta, delta=1e-9 * ref.beta)
        self.assertAlmostEqual(fit.loglik, ref.loglik, delta=1e-9 * abs(ref.loglik))
        assert fit.covariance is not None and ref.covariance is not None
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    fit.covariance[i][j],
                    ref.covariance[i][j],
                    delta=1e-5 * math.sqrt(ref.covariance[i][i] * ref.covariance[j][j]),
                )
        self.assertEqual(
            (fit.n_exact, fit.n_interval, fit.n_censored),
            (ref.n_events, 0, ref.n_censored),
        )

    def test_shrinking_intervals_tend_to_exact_fit(self) -> None:
        """Intervals (t(1-eps), t] give the exact fit up to O(eps)."""
        rng = random.Random(5)
        old = []
        for _ in range(60):
            x = weibull_draw(rng, 2.0, 1.8)
            old.append(OotRecord(x, True) if x < 3.0 else OotRecord(3.0, False))
        ref = fit_weibull_oot(old)
        errors = []
        for eps in (1e-2, 1e-3, 1e-4, 1e-6):
            recs = [
                IntervalOotRecord(r.time * (1.0 - eps), r.time)
                if r.out_of_tolerance
                else IntervalOotRecord(r.time, math.inf)
                for r in old
            ]
            fit = fit_interval_weibull(recs)
            self.assertTrue(fit.converged)
            errors.append(abs(fit.eta - ref.eta) / ref.eta)
            self.assertLess(errors[-1], 0.5 * eps)
            self.assertLess(abs(fit.beta - ref.beta) / ref.beta, 0.5 * eps)
        for big, small in zip(errors, errors[1:], strict=False):
            self.assertLess(small, 0.2 * big)

    def test_interval_fit_beats_check_time_as_event_time(self) -> None:
        """Using the check time as the event time lengthens the fitted law."""
        recs = checked_records(21, 400)
        fit = fit_interval_weibull(recs)
        naive = fit_weibull_oot(
            [
                OotRecord(r.upper, True)
                if not math.isinf(r.upper)
                else OotRecord(r.lower, False)
                for r in recs
            ]
        )
        self.assertGreater(naive.eta, fit.eta)
        self.assertLess(abs(fit.eta - 2.0), abs(naive.eta - 2.0))

    def test_converted_fit_gives_plug_in_interval(self) -> None:
        """``to_oot_fit`` feeds ``weibull_interval`` with the same law."""
        fit = fit_interval_weibull(checked_records(13, 200))
        rec = weibull_interval(fit.to_oot_fit(), 0.9, confidence=0.95)
        expected = fit.eta * (-math.log(0.9)) ** (1.0 / fit.beta)
        self.assertAlmostEqual(rec.point_interval, expected, delta=1e-12 * expected)
        self.assertLess(rec.interval, rec.point_interval)
        self.assertAlmostEqual(fit.survival(rec.point_interval), 0.9, delta=1e-12)

    def test_seeded_bias_and_coverage(self) -> None:
        """Bias is small against the spread and Wald coverage is near 95 %."""
        reps = 400
        truth = (math.log(2.0), math.log(1.8))
        values: list[list[float]] = [[], []]
        hits = [0, 0]
        z = N01.inv_cdf(0.975)
        for r in range(reps):
            fit = fit_interval_weibull(checked_records(1000 + r, 150))
            assert fit.covariance is not None
            est = (math.log(fit.eta), math.log(fit.beta))
            for j in range(2):
                values[j].append(est[j])
                hits[j] += abs(est[j] - truth[j]) <= z * math.sqrt(fit.covariance[j][j])
        mcse_cov = math.sqrt(0.95 * 0.05 / reps)
        for j in range(2):
            sd = statistics.stdev(values[j])
            bias = statistics.fmean(values[j]) - truth[j]
            self.assertLess(abs(bias), 0.25 * sd)
            self.assertLess(abs(hits[j] / reps - 0.95), 3.0 * mcse_cov)


def brownian_history(
    rng: random.Random, mu: float, sigma: float, m: int = 6, dt: float = 0.5
) -> DriftHistory:
    """Simulate a history of readings of a Brownian error with drift.

    Args:
        rng: Random source.
        mu: Drift rate.
        sigma: Diffusion.
        m: Number of increments.
        dt: Time between readings.

    Returns:
        A history starting at time 0 and error 0.

    References:
        [EQ-MEAS-TRC-031]. Independent Gaussian increments.

    """
    times = [0.0]
    values = [0.0]
    for _ in range(m):
        times.append(times[-1] + dt)
        values.append(values[-1] + mu * dt + sigma * math.sqrt(dt) * rng.gauss(0, 1))
    return DriftHistory(tuple(times), tuple(values))


class BrownianFitTests(unittest.TestCase):
    """Maximum likelihood of the drift and the diffusion."""

    def histories(self) -> list[DriftHistory]:
        """Return irregular histories of three instruments."""
        rng = random.Random(3)
        out = []
        for k, ts in enumerate(
            [(0.0, 0.4, 1.1, 1.6, 2.8), (0.0, 0.9, 1.3, 2.5), (0.0, 0.3, 0.8, 1.9, 2.2)]
        ):
            ys = [0.0]
            for a, b in zip(ts, ts[1:], strict=False):
                ys.append(
                    ys[-1] + 0.1 * (b - a) + 0.3 * math.sqrt(b - a) * rng.gauss(0, 1)
                )
            out.append(DriftHistory(ts, tuple(ys), label=str(k)))
        return out

    def test_closed_form_equals_numerical_maximum(self) -> None:
        """Closed-form estimates equal a Nelder-Mead maximization."""
        hs = self.histories()
        fit = fit_brownian_drift(hs)
        result = minimize_nelder_mead(
            lambda p: -brownian_loglikelihood(hs, p[0], math.exp(p[1])),
            [0.0, math.log(0.5)],
            tolerance=1e-14,
            max_evaluations=5000,
        )
        self.assertAlmostEqual(result.x[0], fit.drift, delta=1e-5)
        self.assertAlmostEqual(math.exp(result.x[1]), fit.sigma, delta=1e-5)
        self.assertAlmostEqual(
            brownian_loglikelihood(hs, fit.drift, fit.sigma),
            fit.loglik,
            delta=1e-12 * abs(fit.loglik),
        )
        self.assertAlmostEqual(-result.value, fit.loglik, delta=1e-9)

    def test_scores_vanish_and_total_change_over_total_time(self) -> None:
        """Scores are zero at the fit; drift is the total change over time."""
        hs = self.histories()
        fit = fit_brownian_drift(hs)
        change = sum(h.deviations[-1] - h.deviations[0] for h in hs)
        span = sum(h.times[-1] - h.times[0] for h in hs)
        self.assertAlmostEqual(fit.drift, change / span, delta=1e-14)
        self.assertAlmostEqual(fit.total_time, span, delta=1e-14)
        h = 1e-6
        d_mu = (
            brownian_loglikelihood(hs, fit.drift + h, fit.sigma)
            - brownian_loglikelihood(hs, fit.drift - h, fit.sigma)
        ) / (2 * h)
        d_sg = (
            brownian_loglikelihood(hs, fit.drift, fit.sigma + h)
            - brownian_loglikelihood(hs, fit.drift, fit.sigma - h)
        ) / (2 * h)
        self.assertLess(abs(d_mu), 1e-5)
        self.assertLess(abs(d_sg), 1e-5)
        n = fit.n_increments
        self.assertEqual(n, 4 + 3 + 4)
        self.assertAlmostEqual(
            fit.sigma2_unbiased, fit.sigma2 * n / (n - 1), delta=1e-15
        )
        self.assertAlmostEqual(fit.se_drift, math.sqrt(fit.sigma2 / span), delta=1e-15)

    def test_invalid_histories(self) -> None:
        """Too little or ill-ordered data is refused."""
        with self.assertRaises(ValueError):
            fit_brownian_drift([])
        with self.assertRaises(ValueError):
            fit_brownian_drift([DriftHistory((0.0, 1.0), (0.0, 1.0))])
        with self.assertRaises(ValueError):
            fit_brownian_drift([DriftHistory((0.0, 1.0, 2.0), (0.0, 1.0, 2.0))])
        with self.assertRaises(ValueError):
            fit_brownian_drift([DriftHistory((0.0, 1.0, 1.0), (0.0, 1.0, 2.0))])

    def test_seeded_estimator_moments(self) -> None:
        """Drift is unbiased with variance sigma^2/T; E sigma2 = s2 (N-1)/N."""
        mu, sg = 0.1, 0.3
        reps = 400
        drifts, s2s = [], []
        for r in range(reps):
            rng = random.Random(77 + r)
            fit = fit_brownian_drift([brownian_history(rng, mu, sg) for _ in range(5)])
            drifts.append(fit.drift)
            s2s.append(fit.sigma2)
        n, total = 30, 15.0
        mcse_mu = math.sqrt(sg**2 / total / reps)
        self.assertLess(abs(statistics.fmean(drifts) - mu), 4 * mcse_mu)
        self.assertAlmostEqual(
            statistics.variance(drifts), sg**2 / total, delta=0.25 * sg**2 / total
        )
        mean_s2 = sg**2 * (n - 1) / n
        mcse_s2 = sg**2 * math.sqrt(2 * (n - 1)) / n / math.sqrt(reps)
        self.assertLess(abs(statistics.fmean(s2s) - mean_s2), 4 * mcse_s2)
        # the biased estimate is visibly different from the true value in
        # units of the standard error only when it is not corrected
        self.assertLess(abs(statistics.fmean(s2s) * n / (n - 1) - sg**2), 4 * mcse_s2)


def one_barrier(t: float, mu: float, sigma: float, d: float) -> float:
    """Return ``P(max_{s<=t} (mu s + sigma W_s) < d)``.

    Args:
        t: Time.
        mu: Drift.
        sigma: Diffusion.
        d: Distance to the upper barrier.

    Returns:
        ``Phi((d - mu t)/s) - exp(2 mu d / sigma^2) Phi((-d - mu t)/s)`` with
        ``s = sigma sqrt(t)``.

    References:
        [EQ-MEAS-TRC-032]. The one-barrier limit, a classical result that
        was not read.

    """
    s = sigma * math.sqrt(t)
    return N01.cdf((d - mu * t) / s) - math.exp(2 * mu * d / sigma**2) * N01.cdf(
        (-d - mu * t) / s
    )


class StayProbabilityTests(unittest.TestCase):
    """The two-barrier first-passage law."""

    def test_two_series_agree_where_both_converge(self) -> None:
        """Image and eigenfunction series equal each other to 1e-12."""
        cases = [
            (0.5, 0.3, 1.0, 0.4, 1.0),
            (0.2, -0.5, 1.0, 0.7, 1.0),
            (1.0, 0.0, 0.8, 0.5, 2.0),
            (0.3, 1.2, 0.6, 0.2, 1.0),
            (0.6, 0.05, 0.5, 0.9, 1.5),
            (0.25, 0.0, 1.0, 0.5, 1.0),
            (0.4, -2.0, 0.7, 0.3, 1.0),
            (0.15, 0.7, 0.4, 0.5, 1.0),
        ]
        for t, mu, s, x, w in cases:
            a = _stay_images(t, mu, s, x, w)
            b = _stay_eigen(t, mu, s, x, w)
            self.assertAlmostEqual(a, b, delta=1e-12)
            self.assertTrue(0.0 <= a <= 1.0)

    def test_one_barrier_limit(self) -> None:
        """A far lower barrier leaves the one-barrier closed form."""
        for t, mu, s, d in [
            (1.3, 0.4, 0.5, 0.7),
            (0.4, -0.2, 0.6, 0.3),
            (2.0, 0.0, 1.0, 1.5),
            (0.8, 1.0, 0.7, 0.5),
        ]:
            got = brownian_stay_probability(t, mu, s, -1000.0, d)
            self.assertAlmostEqual(got, one_barrier(t, mu, s, d), delta=1e-12)
            # reflection: a far upper barrier, drift of opposite sign
            got2 = brownian_stay_probability(t, -mu, s, -d, 1000.0)
            self.assertAlmostEqual(got2, one_barrier(t, mu, s, d), delta=1e-12)

    def test_start_off_centre_and_reflection(self) -> None:
        """Mirroring drift, limits and start leaves the probability."""
        a = brownian_stay_probability(1.1, 0.3, 0.6, -0.4, 0.9, 0.2)
        b = brownian_stay_probability(1.1, -0.3, 0.6, -0.9, 0.4, -0.2)
        self.assertAlmostEqual(a, b, delta=1e-13)
        # shifting everything leaves it too
        c = brownian_stay_probability(1.1, 0.3, 0.6, 9.6, 10.9, 10.2)
        self.assertAlmostEqual(a, c, delta=1e-13)

    def test_monotone_and_limits(self) -> None:
        """S is one at zero, decreasing in time, and tends to zero."""
        values = [
            brownian_stay_probability(t, 0.1, 0.3, -0.5, 0.5)
            for t in (0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
        ]
        self.assertEqual(values[0], 1.0)
        for a, b in zip(values, values[1:], strict=False):
            self.assertGreaterEqual(a, b)
        self.assertLess(values[-1], 1e-6)
        # a wider band keeps the probability higher
        self.assertGreater(
            brownian_stay_probability(2.0, 0.1, 0.3, -0.6, 0.6),
            brownian_stay_probability(2.0, 0.1, 0.3, -0.5, 0.5),
        )

    def test_strong_drift_is_finite(self) -> None:
        """A drift of many diffusion units gives finite values in [0, 1]."""
        for t in (0.01, 0.1, 0.19, 0.2, 1.0, 5.0):
            v = brownian_stay_probability(t, 5.0, 0.3, -0.5, 0.5)
            self.assertTrue(0.0 <= v <= 1.0)
        # essentially deterministic crossing at distance / drift = 0.1
        self.assertGreater(brownian_stay_probability(0.05, 5.0, 0.3, -0.5, 0.5), 0.99)
        self.assertLess(brownian_stay_probability(0.2, 5.0, 0.3, -0.5, 0.5), 1e-3)

    def test_invalid_arguments(self) -> None:
        """Bad arguments are refused."""
        with self.assertRaises(ValueError):
            brownian_stay_probability(-1.0, 0.0, 1.0, -1.0, 1.0)
        with self.assertRaises(ValueError):
            brownian_stay_probability(1.0, 0.0, 0.0, -1.0, 1.0)
        with self.assertRaises(ValueError):
            brownian_stay_probability(1.0, 0.0, 1.0, -1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            brownian_stay_probability(1.0, 0.0, 1.0, 1.0, -1.0)

    def test_bridge_simulation(self) -> None:
        """Seeded simulation of the killed process, within 4 MCSE."""
        mu, sg, lo, hi, x0 = 0.1, 0.3, -0.5, 0.5, 0.0
        reps, dt, steps = 20000, 0.1, 40
        rng = random.Random(2026)
        alive = [0] * (steps + 1)
        for _ in range(reps):
            x = x0
            k = 0
            while k < steps:
                y = x + mu * dt + sg * math.sqrt(dt) * rng.gauss(0, 1)
                if not lo < y < hi:
                    break
                # exact crossing probability of the bridge between x and y
                p_up = math.exp(-2.0 * (hi - x) * (hi - y) / (sg * sg * dt))
                p_dn = math.exp(-2.0 * (x - lo) * (y - lo) / (sg * sg * dt))
                if rng.random() < p_up + p_dn - p_up * p_dn:
                    break
                x = y
                k += 1
                alive[k] += 1
        for k in (5, 10, 20, 40):
            t = k * dt
            p = brownian_stay_probability(t, mu, sg, lo, hi, x0)
            phat = alive[k] / reps
            mcse = math.sqrt(p * (1 - p) / reps)
            self.assertLess(abs(phat - p), 4.0 * mcse, msg=f"t={t}")


class BrownianIntervalTests(unittest.TestCase):
    """The interval that keeps the stay probability above a target."""

    def make_fit(
        self, mu: float, sg: float, n: int = 30, total: float = 15.0
    ) -> BrownianDriftFit:
        """Return a fit object with the given estimates."""
        return BrownianDriftFit(
            drift=mu,
            sigma=sg,
            sigma2=sg * sg,
            sigma2_unbiased=sg * sg * n / (n - 1),
            loglik=0.0,
            n_increments=n,
            total_time=total,
            se_drift=sg / math.sqrt(total),
            covariance=((sg * sg / total, 0.0), (0.0, 1.0 / (2 * n))),
        )

    def test_root_property(self) -> None:
        """The plug-in interval has stay probability equal to the target."""
        fit = self.make_fit(0.1, 0.3)
        for p in (0.5, 0.8, 0.9, 0.95, 0.99):
            rec = brownian_interval(fit, p, -0.5, 0.5)
            s = brownian_stay_probability(rec.point_interval, 0.1, 0.3, -0.5, 0.5)
            self.assertAlmostEqual(s, p, delta=1e-10)
            self.assertEqual(rec.interval, rec.point_interval)
        short = brownian_interval(fit, 0.99, -0.5, 0.5).interval
        long = brownian_interval(fit, 0.5, -0.5, 0.5).interval
        self.assertLess(short, long)

    def test_one_barrier_interval(self) -> None:
        """With a far lower limit the root solves the one-barrier equation."""
        fit = self.make_fit(0.2, 0.4)
        rec = brownian_interval(fit, 0.9, -1000.0, 0.6)
        self.assertAlmostEqual(
            one_barrier(rec.point_interval, 0.2, 0.4, 0.6), 0.9, delta=1e-10
        )

    def test_cap_confidence_and_delta_variance(self) -> None:
        """Cap, lower limit and the delta-method variance by differences."""
        fit = self.make_fit(0.1, 0.3)
        rec = brownian_interval(fit, 0.9, -0.5, 0.5, confidence=0.95, max_interval=0.3)
        self.assertTrue(rec.capped)
        self.assertEqual(rec.interval, 0.3)
        free = brownian_interval(fit, 0.9, -0.5, 0.5, confidence=0.95)
        self.assertFalse(free.capped)
        assert free.lower_limit is not None
        self.assertLess(free.lower_limit, free.point_interval)
        self.assertEqual(free.interval, free.lower_limit)

        def log_t(mu: float, sg: float) -> float:
            """Return ``log T`` at other parameters by bisection on S."""
            a, b = 1e-6, 100.0
            for _ in range(200):
                m = 0.5 * (a + b)
                if brownian_stay_probability(m, mu, sg, -0.5, 0.5) > 0.9:
                    a = m
                else:
                    b = m
            return math.log(0.5 * (a + b))

        h = 1e-3
        d_mu = (log_t(0.1 + h, 0.3) - log_t(0.1 - h, 0.3)) / (2 * h)
        d_ls = (log_t(0.1, 0.3 * math.exp(h)) - log_t(0.1, 0.3 * math.exp(-h))) / (
            2 * h
        )
        var = d_mu**2 * fit.covariance[0][0] + d_ls**2 * fit.covariance[1][1]
        z = N01.inv_cdf(0.95)
        expected = math.exp(math.log(free.point_interval) - z * math.sqrt(var))
        self.assertAlmostEqual(free.lower_limit, expected, delta=1e-6 * expected)

    def test_invalid_arguments(self) -> None:
        """Bad targets are refused."""
        fit = self.make_fit(0.1, 0.3)
        for p in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                brownian_interval(fit, p, -0.5, 0.5)
        with self.assertRaises(ValueError):
            brownian_interval(fit, 0.9, -0.5, 0.5, confidence=1.0)
        with self.assertRaises(ValueError):
            brownian_interval(fit, 0.9, -0.5, 0.5, max_interval=-1.0)

    def test_seeded_coverage_of_lower_limit(self) -> None:
        """The 95 % lower limit is below the true interval in about 95 %."""
        mu, sg, p = 0.1, 0.3, 0.9
        truth = brownian_interval(self.make_fit(mu, sg), p, -0.5, 0.5).point_interval
        reps = 400
        hits = 0
        for r in range(reps):
            rng = random.Random(77 + r)
            fit = fit_brownian_drift([brownian_history(rng, mu, sg) for _ in range(5)])
            lower = brownian_interval(fit, p, -0.5, 0.5, confidence=0.95).lower_limit
            assert lower is not None
            hits += lower <= truth
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(hits / reps - 0.95), 3.0 * mcse)

    def test_fitted_stay_probability_method(self) -> None:
        """The fit method equals the function with the fitted values."""
        rng = random.Random(8)
        fit = fit_brownian_drift([brownian_history(rng, 0.1, 0.3) for _ in range(4)])
        self.assertEqual(
            fit.stay_probability(1.5, -0.5, 0.5),
            brownian_stay_probability(1.5, fit.drift, fit.sigma, -0.5, 0.5),
        )


if __name__ == "__main__":
    unittest.main()
