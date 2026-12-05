"""Tests for noisy Brownian drift and age replacement of a Weibull time.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a route
that does not use the code under test: the dense Gaussian likelihood of the
increments by a Cholesky factorization, a Nelder-Mead maximization of that
likelihood, the dense Gaussian conditioning for the filtered state, a Simpson
quadrature and a half-normal integral for the averaged stay probability, a
Simpson quadrature of the survival function and a fine grid for the cost
rate and its minimizer; simulations are compared within a stated number of
Monte Carlo standard errors and are never expected values.

References:
    [EQ-MEAS-TRC-024], [EQ-MEAS-TRC-031], [EQ-MEAS-TRC-032],
    [EQ-MEAS-TRC-040], [EQ-MEAS-TRC-041], [EQ-MEAS-TRC-042],
    [EQ-MEAS-TRC-043], [EQ-MEAS-TRC-044].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.measurement import (
    AgeReplacementCosts,
    DriftHistory,
    age_replacement_cost_rate,
    brownian_loglikelihood,
    brownian_stay_probability,
    filtered_stay_probability,
    fit_brownian_drift,
    fit_noisy_brownian,
    noisy_brownian_filter,
    noisy_brownian_loglikelihood,
    optimal_replacement_age,
    simulate_age_replacement,
)
from uncertis.numerics.optimize import minimize_nelder_mead

N01 = NormalDist()


def simulate_history(
    rng: random.Random,
    times: list[float],
    drift: float,
    s2: float,
    noise: float,
) -> tuple[DriftHistory, float]:
    """Simulate one history of a Brownian error read with noise.

    Args:
        rng: Random source.
        times: Reading times, the first one is the start.
        drift: Drift rate.
        s2: Variance rate.
        noise: Variance of the reading noise.

    Returns:
        The history and the true error at the last time.

    References:
        [EQ-MEAS-TRC-040]. Gaussian increments plus white noise.

    """
    e = 0.0
    errs = [0.0]
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        e += drift * dt + math.sqrt(s2 * dt) * rng.gauss(0.0, 1.0)
        errs.append(e)
    y = tuple(x + math.sqrt(noise) * rng.gauss(0.0, 1.0) for x in errs)
    return DriftHistory(tuple(times), y), e


def fixed_histories() -> list[DriftHistory]:
    """Return four seeded histories with irregular times.

    Returns:
        Histories of 9, 4, 8 and 6 readings from ``mu = 0.1``, ``s2 = 0.09``
        and noise variance 0.03.

    References:
        [EQ-MEAS-TRC-040].

    """
    rng = random.Random(5)
    grids = [
        [0.0, 0.4, 1.1, 1.5, 2.4, 3.0, 3.6, 4.1, 4.9],
        [0.0, 0.9, 2.0, 2.6],
        [0.0, 0.5, 1.0, 1.7, 2.2, 3.1, 3.5, 4.4],
        [0.0, 0.6, 1.3, 2.1, 2.5, 3.3],
    ]
    return [simulate_history(rng, g, 0.1, 0.09, 0.03)[0] for g in grids]


def cholesky_logdet_solve(
    mat: list[list[float]], vec: list[float]
) -> tuple[float, float]:
    """Return ``log det`` and ``v' M^-1 v`` for a positive definite matrix.

    Args:
        mat: Symmetric positive definite matrix.
        vec: Vector.

    Returns:
        The log-determinant and the quadratic form from a Cholesky factor.

    References:
        [EQ-MEAS-TRC-040]. Dense linear algebra oracle.

    """
    n = len(vec)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = mat[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    z = [0.0] * n
    for i in range(n):
        z[i] = (vec[i] - sum(low[i][k] * z[k] for k in range(i))) / low[i][i]
    return 2.0 * sum(math.log(low[i][i]) for i in range(n)), sum(x * x for x in z)


def dense_loglik(
    histories: list[DriftHistory], mu: float, s2: float, noise: float
) -> float:
    """Return the dense Gaussian log-likelihood of the increments.

    The increments of a history are Gaussian with mean ``mu dt_k``, variance
    ``s2 dt_k + 2 r`` and covariance ``-r`` between neighbours.

    Args:
        histories: Histories.
        mu: Drift.
        s2: Variance rate.
        noise: Noise variance.

    Returns:
        The log-likelihood.

    References:
        [EQ-MEAS-TRC-040]. Dense oracle.

    """
    total = 0.0
    for h in histories:
        n = len(h.times) - 1
        dt = [h.times[k + 1] - h.times[k] for k in range(n)]
        d = [h.deviations[k + 1] - h.deviations[k] - mu * dt[k] for k in range(n)]
        mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            mat[i][i] = s2 * dt[i] + 2.0 * noise
            if i + 1 < n:
                mat[i][i + 1] = mat[i + 1][i] = -noise
        logdet, quad = cholesky_logdet_solve(mat, d)
        total -= 0.5 * (n * math.log(2.0 * math.pi) + logdet + quad)
    return total


def simpson(func: Callable[[float], float], a: float, b: float, n: int) -> float:
    """Return the composite Simpson integral of ``func`` on ``[a, b]``.

    Args:
        func: Function of one float.
        a: Lower limit.
        b: Upper limit.
        n: Even number of panels.

    Returns:
        The integral.

    References:
        [EQ-MEAS-TRC-042]. Simpson's rule (oracle only).

    """
    h = (b - a) / n
    s = func(a) + func(b)
    for i in range(1, n):
        s += (4.0 if i % 2 else 2.0) * func(a + i * h)
    return s * h / 3.0


class NoisyLikelihoodTests(unittest.TestCase):
    """The Kalman likelihood, the fit and the filtered state."""

    def test_equals_dense_gaussian_likelihood(self) -> None:
        """The innovations likelihood equals the dense one at 1e-10."""
        hs = fixed_histories()
        worst = 0.0
        for mu, s2, r in [
            (0.1, 0.09, 0.03),
            (-0.3, 0.5, 0.2),
            (0.0, 0.02, 0.0),
            (1.2, 1.5, 0.01),
            (0.05, 0.001, 0.5),
        ]:
            a = noisy_brownian_loglikelihood(hs, mu, s2, r)
            b = dense_loglik(hs, mu, s2, r)
            worst = max(worst, abs(a - b) / max(1.0, abs(b)))
        self.assertLess(worst, 1e-10)

    def test_zero_noise_equals_noise_free_fit(self) -> None:
        """Zero noise variance gives the noise-free likelihood and fit."""
        hs = fixed_histories()
        for mu, sigma in [(0.1, 0.3), (0.4, 0.2)]:
            self.assertAlmostEqual(
                noisy_brownian_loglikelihood(hs, mu, sigma * sigma, 0.0),
                brownian_loglikelihood(hs, mu, sigma),
                delta=1e-11,
            )
        ref = fit_brownian_drift(hs)
        fit = fit_noisy_brownian(hs, noise_variance=0.0)
        self.assertAlmostEqual(fit.drift, ref.drift, delta=1e-14)
        self.assertAlmostEqual(fit.sigma2, ref.sigma2, delta=1e-14)
        self.assertAlmostEqual(fit.loglik, ref.loglik, delta=1e-11)
        self.assertAlmostEqual(fit.se_drift, ref.se_drift, delta=1e-14)
        self.assertEqual(fit.boundary, "fixed")

    def test_fit_equals_numerical_maximum(self) -> None:
        """The profile fit is a maximum of the dense likelihood."""
        hs = fixed_histories()
        fit = fit_noisy_brownian(hs)
        self.assertEqual(fit.boundary, "")
        self.assertGreater(fit.noise_variance, 0.0)
        self.assertAlmostEqual(
            fit.loglik,
            dense_loglik(hs, fit.drift, fit.sigma2, fit.noise_variance),
            delta=1e-10,
        )
        best = -math.inf
        arg = (0.0, 0.0, 0.0)
        for start in [(0.0, -1.0, -3.0), (0.3, -3.0, -1.0)]:
            res = minimize_nelder_mead(
                lambda p: -dense_loglik(hs, p[0], math.exp(p[1]), math.exp(p[2])),
                list(start),
                tolerance=1e-14,
                max_evaluations=20000,
            )
            if -res.value > best:
                best, arg = (
                    -res.value,
                    (res.x[0], math.exp(res.x[1]), math.exp(res.x[2])),
                )
        self.assertLess(best, fit.loglik + 1e-9)
        self.assertLess(fit.loglik - best, 1e-6)
        self.assertAlmostEqual(arg[0], fit.drift, delta=2e-4)
        self.assertAlmostEqual(arg[1] / fit.sigma2, 1.0, delta=2e-3)
        self.assertAlmostEqual(arg[2] / fit.noise_variance, 1.0, delta=2e-3)

    def test_scores_vanish_at_interior_fit(self) -> None:
        """Central differences of the dense log-likelihood vanish at the fit."""
        hs = fixed_histories()
        fit = fit_noisy_brownian(hs)
        base = (fit.drift, math.log(fit.sigma2), math.log(fit.noise_variance))

        def ell(p: tuple[float, float, float]) -> float:
            """Return the dense log-likelihood in ``(mu, log s2, log r)``.

            Args:
                p: Parameters.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-040].

            """
            return dense_loglik(hs, p[0], math.exp(p[1]), math.exp(p[2]))

        for i in range(3):
            h = 1e-5
            up = list(base)
            dn = list(base)
            up[i] += h
            dn[i] -= h
            score = (ell((up[0], up[1], up[2])) - ell((dn[0], dn[1], dn[2]))) / (2 * h)
            self.assertLess(abs(score), 2e-5)

    def test_drift_is_weighted_least_squares_and_se(self) -> None:
        """The standard error of the drift is the curvature one."""
        hs = fixed_histories()
        fit = fit_noisy_brownian(hs)
        h = 1e-4
        f0 = dense_loglik(hs, fit.drift, fit.sigma2, fit.noise_variance)
        fp = dense_loglik(hs, fit.drift + h, fit.sigma2, fit.noise_variance)
        fm = dense_loglik(hs, fit.drift - h, fit.sigma2, fit.noise_variance)
        curvature = -(fp - 2.0 * f0 + fm) / (h * h)
        self.assertAlmostEqual(fit.se_drift, 1.0 / math.sqrt(curvature), delta=1e-6)

    def test_filter_equals_dense_conditioning(self) -> None:
        """The filtered state equals the dense posterior under a flat prior."""
        hs = fixed_histories()
        mu, s2, r = 0.1, 0.09, 0.03
        states = noisy_brownian_filter(hs, mu, s2, r)
        v0 = 1e7
        for h, st in zip(hs, states, strict=True):
            n = len(h.times)
            # joint of (e_0..e_{n-1}); prior e_0 ~ N(0, v0), mean mu t.
            cov_e = [
                [v0 + s2 * (h.times[min(i, j)] - h.times[0]) for j in range(n)]
                for i in range(n)
            ]
            mean_e = [mu * (t - h.times[0]) for t in h.times]
            cov_y = [
                [cov_e[i][j] + (r if i == j else 0.0) for j in range(n)]
                for i in range(n)
            ]
            resid = [h.deviations[i] - mean_e[i] for i in range(n)]
            # solve cov_y z = resid by Gaussian elimination
            aug = [row[:] + [resid[i]] for i, row in enumerate(cov_y)]
            for c in range(n):
                piv = max(range(c, n), key=lambda i: abs(aug[i][c]))
                aug[c], aug[piv] = aug[piv], aug[c]
                for i in range(c + 1, n):
                    f = aug[i][c] / aug[c][c]
                    aug[i] = [a - f * b for a, b in zip(aug[i], aug[c], strict=True)]
            z = [0.0] * n
            for i in reversed(range(n)):
                z[i] = (
                    aug[i][n] - sum(aug[i][k] * z[k] for k in range(i + 1, n))
                ) / aug[i][i]
            post_mean = mean_e[-1] + sum(cov_e[-1][k] * z[k] for k in range(n))
            # variance: cov_e[-1][-1] - c' cov_y^-1 c, c = cov_e[-1][:]
            aug2 = [row[:] + [cov_e[-1][i]] for i, row in enumerate(cov_y)]
            for c in range(n):
                piv = max(range(c, n), key=lambda i: abs(aug2[i][c]))
                aug2[c], aug2[piv] = aug2[piv], aug2[c]
                for i in range(c + 1, n):
                    f = aug2[i][c] / aug2[c][c]
                    aug2[i] = [a - f * b for a, b in zip(aug2[i], aug2[c], strict=True)]
            w = [0.0] * n
            for i in reversed(range(n)):
                w[i] = (
                    aug2[i][n] - sum(aug2[i][k] * w[k] for k in range(i + 1, n))
                ) / aug2[i][i]
            post_var = cov_e[-1][-1] - sum(cov_e[-1][k] * w[k] for k in range(n))
            self.assertAlmostEqual(st.mean, post_mean, delta=1e-5)
            self.assertAlmostEqual(st.variance / post_var, 1.0, delta=1e-5)
            self.assertEqual(st.time, h.times[-1])

    def test_noise_free_filter_is_last_reading(self) -> None:
        """With zero noise the state is the last reading with zero variance."""
        hs = fixed_histories()
        for h, st in zip(hs, noisy_brownian_filter(hs, 0.1, 0.09, 0.0), strict=True):
            self.assertAlmostEqual(st.mean, h.deviations[-1], delta=1e-14)
            self.assertEqual(st.variance, 0.0)

    def test_fixed_noise_fit_is_conditional_maximum(self) -> None:
        """With a given noise variance the fit maximizes over drift and s2."""
        hs = fixed_histories()
        fit = fit_noisy_brownian(hs, noise_variance=0.03)
        self.assertEqual(fit.noise_variance, 0.03)
        res = minimize_nelder_mead(
            lambda p: -dense_loglik(hs, p[0], math.exp(p[1]), 0.03),
            [0.0, -2.0],
            tolerance=1e-14,
        )
        self.assertLess(-res.value, fit.loglik + 1e-9)
        self.assertLess(fit.loglik + res.value, 1e-7)

    def test_boundary_estimates(self) -> None:
        """Random-walk data give a zero noise estimate, alternating noise a limit."""
        rng = random.Random(7)
        hs = [
            simulate_history(rng, [0.5 * k for k in range(9)], 0.1, 0.09, 0.0)[0]
            for _ in range(3)
        ]
        fit = fit_noisy_brownian(hs)
        self.assertEqual(fit.boundary, "noise_zero")
        ref = fit_brownian_drift(hs)
        self.assertAlmostEqual(fit.sigma2, ref.sigma2, delta=1e-14)
        t = tuple(0.5 * k for k in range(9))
        line = [0.1 * x + (0.05 if k % 2 else -0.05) for k, x in enumerate(t)]
        alt = fit_noisy_brownian([DriftHistory(t, tuple(line))])
        self.assertEqual(alt.boundary, "search_limit")

    def test_invalid_arguments(self) -> None:
        """Ill-posed inputs are refused."""
        hs = fixed_histories()
        with self.assertRaises(ValueError):
            noisy_brownian_loglikelihood(hs, 0.1, 0.0, 0.1)
        with self.assertRaises(ValueError):
            noisy_brownian_loglikelihood(hs, 0.1, 0.1, -0.1)
        with self.assertRaises(ValueError):
            noisy_brownian_loglikelihood([], 0.1, 0.1, 0.1)
        with self.assertRaises(ValueError):
            noisy_brownian_filter([DriftHistory((0.0,), (0.0,))], 0.1, 0.1, 0.1)
        with self.assertRaises(ValueError):
            fit_noisy_brownian([DriftHistory((0.0, 1.0), (0.0, 1.0))])
        with self.assertRaises(ValueError):
            fit_noisy_brownian(hs, noise_variance=-1.0)

    def test_seeded_study_noise_free_fit_overstates_diffusion(self) -> None:
        """In 120 seeded sets the noise-free fit overstates the diffusion."""
        rng = random.Random(2026)
        times = [0.5 * k for k in range(13)]
        mu, s2, r = 0.1, 0.09, 0.04
        d_mu: list[float] = []
        s2_noisy: list[float] = []
        s2_free: list[float] = []
        r_hat: list[float] = []
        for _ in range(120):
            hs = [simulate_history(rng, times, mu, s2, r)[0] for _ in range(4)]
            fit = fit_noisy_brownian(hs)
            d_mu.append(fit.drift - mu)
            s2_noisy.append(fit.sigma2)
            s2_free.append(fit_brownian_drift(hs).sigma2)
            r_hat.append(fit.noise_variance)

        def mean_se(x: list[float]) -> tuple[float, float]:
            """Return the mean and its standard error.

            Args:
                x: Sample.

            Returns:
                The mean and the standard error of the mean.

            References:
                [EQ-MEAS-TRC-041].

            """
            m = sum(x) / len(x)
            v = sum((a - m) ** 2 for a in x) / (len(x) - 1)
            return m, math.sqrt(v / len(x))

        m, se = mean_se(d_mu)
        self.assertLess(abs(m), 3.5 * se)
        m2, se2 = mean_se(s2_noisy)
        self.assertLess(abs(m2 - s2), 3.5 * se2 + 0.01)
        m3, _ = mean_se(s2_free)
        self.assertGreater(m3, s2 + 2.0 * r * 0.8)
        m4, se4 = mean_se(r_hat)
        self.assertLess(abs(m4 - r), 3.5 * se4 + 0.01)


def bridge_stay(
    rng: random.Random,
    x0: float,
    mu: float,
    sigma: float,
    lo: float,
    hi: float,
    horizon: float,
    step: float,
) -> bool:
    """Return whether one path stays inside the band (bridge-corrected).

    Args:
        rng: Random source.
        x0: Start.
        mu: Drift.
        sigma: Diffusion.
        lo: Lower limit.
        hi: Upper limit.
        horizon: Time horizon.
        step: Step of the simulation.

    Returns:
        ``False`` as soon as the path or the Brownian bridge of a step
        crosses a limit.

    References:
        [EQ-MEAS-TRC-042]. The crossing probability of a Brownian bridge
        between ``a`` and ``b`` over ``dt`` is ``exp(-2 (L - a)(L - b) /
        (sigma^2 dt))`` for a limit ``L`` on the far side of both.

    """
    if not lo < x0 < hi:
        return False
    x = x0
    n = int(round(horizon / step))
    dt = horizon / n
    for _ in range(n):
        y = x + mu * dt + sigma * math.sqrt(dt) * rng.gauss(0.0, 1.0)
        if not lo < y < hi:
            return False
        p_hi = math.exp(-2.0 * (hi - x) * (hi - y) / (sigma * sigma * dt))
        p_lo = math.exp(-2.0 * (x - lo) * (y - lo) / (sigma * sigma * dt))
        if rng.random() < p_hi + p_lo - p_hi * p_lo:
            return False
        x = y
    return True


class FilteredStayTests(unittest.TestCase):
    """Two-barrier stay probability averaged over a Gaussian state."""

    def test_degenerate_cases(self) -> None:
        """Zero variance is the plain probability; zero horizon is the mass."""
        a = filtered_stay_probability(1.5, 0.1, 0.3, -0.5, 0.5, 0.1, 0.0)
        self.assertAlmostEqual(
            a, brownian_stay_probability(1.5, 0.1, 0.3, -0.5, 0.5, 0.1), delta=1e-15
        )
        self.assertEqual(
            filtered_stay_probability(1.5, 0.1, 0.3, -0.5, 0.5, 0.7, 0.0), 0.0
        )
        b = filtered_stay_probability(0.0, 0.1, 0.3, -0.5, 0.5, 0.2, 0.04)
        self.assertAlmostEqual(
            b, N01.cdf((0.5 - 0.2) / 0.2) - N01.cdf((-0.5 - 0.2) / 0.2), delta=1e-13
        )
        c = filtered_stay_probability(1.0, 0.1, 0.3, -0.5, 0.5, 0.2, 1e-14)
        d = brownian_stay_probability(1.0, 0.1, 0.3, -0.5, 0.5, 0.2)
        self.assertAlmostEqual(c, d, delta=1e-6)

    def test_quadrature_converges(self) -> None:
        """More nodes change the value by under 1e-12; Simpson agrees."""
        for h, mu, m, var in [
            (2.0, 0.1, 0.0, 0.01),
            (0.3, -0.2, 0.3, 0.05),
            (6.0, 0.05, -0.2, 0.0025),
        ]:
            a = filtered_stay_probability(h, mu, 0.3, -0.5, 0.5, m, var, order=16)
            b = filtered_stay_probability(h, mu, 0.3, -0.5, 0.5, m, var, order=40)
            self.assertAlmostEqual(a, b, delta=1e-12)
            sd = math.sqrt(var)

            def integrand(
                x: float, h: float = h, mu: float = mu, m: float = m, sd: float = sd
            ) -> float:
                """Return ``S(h; x)`` times the state density.

                Args:
                    x: Error value.
                    h: Horizon.
                    mu: Drift.
                    m: State mean.
                    sd: State standard deviation.

                Returns:
                    The integrand.

                References:
                    [EQ-MEAS-TRC-042].

                """
                if not -0.5 < x < 0.5:
                    return 0.0
                s = brownian_stay_probability(h, mu, 0.3, -0.5, 0.5, x)
                return s * N01.pdf((x - m) / sd) / sd

            ref = simpson(integrand, -0.5, 0.5, 4000)
            self.assertAlmostEqual(a, ref, delta=1e-8)

    def test_one_barrier_half_normal_oracle(self) -> None:
        """Drift zero and a far lower limit give a half-normal integral."""
        for h, m, var in [(0.8, 0.0, 0.04), (2.5, -0.3, 0.09), (0.1, 0.2, 0.01)]:
            sigma = 0.3
            sd = math.sqrt(var)
            hi = 0.5

            def inner(
                z: float,
                h: float = h,
                m: float = m,
                sd: float = sd,
                sigma: float = sigma,
                hi: float = hi,
            ) -> float:
                """Return ``2 phi(z) Phi((hi - m - sigma sqrt(h) z) / sd)``.

                Args:
                    z: Half-normal argument.
                    h: Horizon.
                    m: State mean.
                    sd: State standard deviation.
                    sigma: Diffusion.
                    hi: Upper limit.

                Returns:
                    The integrand.

                References:
                    [EQ-MEAS-TRC-042].

                """
                return (
                    2.0 * N01.pdf(z) * N01.cdf((hi - m - sigma * math.sqrt(h) * z) / sd)
                )

            ref = simpson(inner, 0.0, 10.0, 4000)
            got = filtered_stay_probability(h, 0.0, sigma, -40.0, hi, m, var)
            self.assertAlmostEqual(got, ref, delta=1e-8)

    def test_monotone_in_horizon_and_bounds(self) -> None:
        """The probability falls with the horizon and stays in [0, 1]."""
        prev = 1.0
        for h in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
            p = filtered_stay_probability(h, 0.1, 0.3, -0.5, 0.5, 0.0, 0.02)
            self.assertLessEqual(p, prev + 1e-12)
            self.assertGreaterEqual(p, 0.0)
            prev = p

    def test_bridge_simulation(self) -> None:
        """A seeded bridge simulation agrees within 3.5 standard errors."""
        rng = random.Random(12)
        m, var, mu, sigma = 0.1, 0.03, 0.08, 0.3
        for h in (0.7, 2.0):
            n = 12000
            hits = sum(
                bridge_stay(
                    rng,
                    m + math.sqrt(var) * rng.gauss(0.0, 1.0),
                    mu,
                    sigma,
                    -0.5,
                    0.5,
                    h,
                    0.04,
                )
                for _ in range(n)
            )
            p = hits / n
            ref = filtered_stay_probability(h, mu, sigma, -0.5, 0.5, m, var)
            se = math.sqrt(ref * (1 - ref) / n)
            self.assertLess(abs(p - ref), 3.5 * se)

    def test_end_to_end_calibration(self) -> None:
        """Predicted probabilities from the true parameters match frequencies."""
        rng = random.Random(77)
        mu, s2, r = 0.05, 0.09, 0.01
        times = [0.5 * k for k in range(9)]
        horizon = 1.5
        n = 300
        preds: list[float] = []
        hits = 0
        for _ in range(n):
            h, e_true = simulate_history(rng, times, mu, s2, r)
            st = noisy_brownian_filter([h], mu, s2, r)[0]
            preds.append(
                filtered_stay_probability(
                    horizon, mu, math.sqrt(s2), -0.8, 0.8, st.mean, st.variance, order=8
                )
            )
            hits += bridge_stay(
                rng, e_true, mu, math.sqrt(s2), -0.8, 0.8, horizon, 0.03
            )
        mean_pred = sum(preds) / n
        se = math.sqrt(sum(p * (1 - p) for p in preds)) / n
        self.assertLess(abs(hits / n - mean_pred), 3.5 * se)
        self.assertGreater(mean_pred, 0.2)
        self.assertLess(mean_pred, 0.9)

    def test_invalid_arguments(self) -> None:
        """Ill-posed inputs are refused."""
        for bad in [
            dict(horizon=-1.0),
            dict(sigma=0.0),
            dict(upper=-0.5),
            dict(state_variance=-1.0),
            dict(order=2),
        ]:
            args = dict(
                horizon=1.0,
                drift=0.1,
                sigma=0.3,
                lower=-0.5,
                upper=0.5,
                state_mean=0.0,
                state_variance=0.01,
            )
            args.update(bad)
            with self.assertRaises(ValueError):
                filtered_stay_probability(**args)  # type: ignore[arg-type]


def simpson_min(age: float, eta: float, beta: float, n: int = 2000) -> float:
    """Return ``E[min(X, age)]`` by Simpson quadrature of the survival function.

    Args:
        age: Upper limit.
        eta: Weibull scale.
        beta: Weibull shape.
        n: Number of Simpson panels.

    Returns:
        ``integral_0^age exp(-(t / eta)^beta) dt`` (substituting ``t = u^k``
        to tame the singular derivative at zero for small shapes).

    References:
        [EQ-MEAS-TRC-043]. Quadrature oracle.

    """
    k = 4.0

    def f(u: float) -> float:
        """Return the transformed integrand.

        Args:
            u: Integration variable, ``t = u^k``.

        Returns:
            ``S(u^k) k u^(k-1)``.

        References:
            [EQ-MEAS-TRC-043].

        """
        return math.exp(-((u**k / eta) ** beta)) * k * u ** (k - 1.0) if u > 0 else 0.0

    return simpson(f, 0.0, age ** (1.0 / k), n)


def oracle_rate(
    age: float, eta: float, beta: float, c: AgeReplacementCosts, n: int = 2000
) -> float:
    """Return the cost rate from the definition with a quadrature of ``S``.

    Args:
        age: Replacement age.
        eta: Weibull scale.
        beta: Weibull shape.
        c: Costs and downtimes.
        n: Number of Simpson panels.

    Returns:
        ``A / L`` with ``A`` and ``L`` written out from the definition.

    References:
        [EQ-MEAS-TRC-043]. Oracle.

    """
    s = math.exp(-((age / eta) ** beta))
    f = 1.0 - s
    cost = c.replacement_cost + c.failure_cost * f
    cost += c.downtime_cost_rate * (c.downtime_preventive * s + c.downtime_failure * f)
    length = simpson_min(age, eta, beta, n) + c.downtime_preventive * s
    length += c.downtime_failure * f
    return cost / length


CASES = [
    (2.0, 1.8, AgeReplacementCosts(1.0, 3.0)),
    (5.0, 3.0, AgeReplacementCosts(2.0, 10.0, 0.2, 0.8, 1.5)),
    (1.0, 2.5, AgeReplacementCosts(0.5, 4.0, 0.1, 0.3)),
    (10.0, 1.3, AgeReplacementCosts(1.0, 20.0, 0.0, 0.5, 4.0)),
]


class ReplacementTests(unittest.TestCase):
    """Age replacement of a Weibull time to out-of-tolerance."""

    def test_cost_rate_equals_quadrature_definition(self) -> None:
        """The closed form equals the definition with Simpson to 1e-9."""
        worst = 0.0
        for eta, beta, c in CASES:
            for frac in (0.05, 0.3, 0.8, 1.5, 3.0):
                age = frac * eta
                a = age_replacement_cost_rate(age, eta, beta, c)
                b = oracle_rate(age, eta, beta, c)
                worst = max(worst, abs(a - b) / b)
        self.assertLess(worst, 1e-9)

    def test_exponential_closed_form_and_run_to_failure(self) -> None:
        """Shape one has a closed form; infinite age is the large-age limit."""
        c = AgeReplacementCosts(2.0)
        for age in (0.3, 1.0, 4.0):
            got = age_replacement_cost_rate(age, 3.0, 1.0, c)
            ref = 2.0 / (3.0 * (1.0 - math.exp(-age / 3.0)))
            self.assertAlmostEqual(got / ref, 1.0, delta=1e-12)
        for eta, beta, cc in CASES:
            inf = age_replacement_cost_rate(math.inf, eta, beta, cc)
            big = age_replacement_cost_rate(eta * 60.0 ** (1.0 / beta), eta, beta, cc)
            self.assertAlmostEqual(inf / big, 1.0, delta=1e-9)
            mean = eta * math.gamma(1.0 + 1.0 / beta)
            ref = (
                cc.replacement_cost
                + cc.failure_cost
                + cc.downtime_cost_rate * cc.downtime_failure
            ) / (mean + cc.downtime_failure)
            self.assertAlmostEqual(inf / ref, 1.0, delta=1e-13)

    def test_optimum_against_fine_grid(self) -> None:
        """The minimizer is stationary and no grid point beats it."""
        for eta, beta, c in CASES:
            opt = optimal_replacement_age(eta, beta, c)
            self.assertTrue(opt.finite_minimum)
            grid = [eta * (0.01 + 0.01 * i) for i in range(500)]
            vals = [oracle_rate(a, eta, beta, c, 300) for a in grid]
            best = min(vals)
            at = grid[vals.index(best)]
            self.assertLessEqual(opt.cost_rate, best + 1e-8)
            self.assertLess(abs(opt.age - at), 0.011 * eta)
            local = [opt.age * (0.97 + 0.0003 * i) for i in range(201)]
            lvals = [oracle_rate(a, eta, beta, c, 400) for a in local]
            at2 = local[lvals.index(min(lvals))]
            self.assertAlmostEqual(opt.age / at2, 1.0, delta=1e-3)
            h = 1e-5 * opt.age
            slope = (
                age_replacement_cost_rate(opt.age + h, eta, beta, c)
                - age_replacement_cost_rate(opt.age - h, eta, beta, c)
            ) / (2.0 * h)
            self.assertLess(abs(slope), 1e-7)
            self.assertLess(opt.cost_rate, opt.run_to_failure_rate)
            self.assertAlmostEqual(
                opt.failure_probability,
                1.0 - math.exp(-((opt.age / eta) ** beta)),
                delta=1e-14,
            )

    def test_classical_stationarity_condition(self) -> None:
        """Without downtime ``h(T) E[min(X, T)] - F(T) = c_r / c_o`` holds."""
        for eta, beta, cr, co in [(2.0, 1.8, 1.0, 3.0), (7.0, 2.4, 0.4, 5.0)]:
            c = AgeReplacementCosts(cr, co)
            opt = optimal_replacement_age(eta, beta, c)
            t = opt.age
            hazard = beta / eta * (t / eta) ** (beta - 1.0)
            lhs = hazard * simpson_min(t, eta, beta) - (
                1.0 - math.exp(-((t / eta) ** beta))
            )
            self.assertAlmostEqual(lhs, cr / co, delta=1e-8)

    def test_no_finite_optimum(self) -> None:
        """A non-increasing hazard gives run to failure; the cap applies."""
        c = AgeReplacementCosts(1.0, 3.0, 0.1, 0.3, 1.0)
        for beta in (0.7, 1.0):
            opt = optimal_replacement_age(2.0, beta, c)
            self.assertFalse(opt.finite_minimum)
            self.assertEqual(opt.age, math.inf)
            self.assertAlmostEqual(opt.cost_rate, opt.run_to_failure_rate, delta=1e-14)
            self.assertEqual(opt.failure_probability, 1.0)
            capped = optimal_replacement_age(2.0, beta, c, max_age=1.5)
            self.assertTrue(capped.capped)
            self.assertEqual(capped.age, 1.5)
        # no failure cost: replacement never pays even for an increasing hazard
        opt = optimal_replacement_age(2.0, 2.5, AgeReplacementCosts(1.0))
        self.assertFalse(opt.finite_minimum)
        cap = optimal_replacement_age(
            2.0, 1.8, AgeReplacementCosts(1.0, 3.0), max_age=0.5
        )
        self.assertTrue(cap.capped)
        self.assertEqual(cap.age, 0.5)

    def test_scaling_laws(self) -> None:
        """Scaling the costs or the times scales the rate or the age."""
        eta, beta = 5.0, 3.0
        c = AgeReplacementCosts(2.0, 10.0, 0.2, 0.8, 1.5)
        base = optimal_replacement_age(eta, beta, c)
        k = 3.0
        c2 = AgeReplacementCosts(2 * k, 10 * k, 0.2, 0.8, 1.5 * k)
        o2 = optimal_replacement_age(eta, beta, c2)
        self.assertAlmostEqual(o2.age / base.age, 1.0, delta=1e-9)
        self.assertAlmostEqual(o2.cost_rate / base.cost_rate, k, delta=1e-9)
        c3 = AgeReplacementCosts(2.0, 10.0, 0.2 * k, 0.8 * k, 1.5 / k)
        o3 = optimal_replacement_age(eta * k, beta, c3)
        self.assertAlmostEqual(o3.age / base.age, k, delta=1e-9)
        self.assertAlmostEqual(o3.cost_rate / base.cost_rate, 1.0 / k, delta=1e-9)

    def test_dearer_failures_shorten_the_age(self) -> None:
        """A larger failure cost moves the optimal age down."""
        ages = [
            optimal_replacement_age(2.0, 2.0, AgeReplacementCosts(1.0, co)).age
            for co in (2.0, 5.0, 20.0)
        ]
        self.assertGreater(ages[0], ages[1])
        self.assertGreater(ages[1], ages[2])

    def test_renewal_simulation(self) -> None:
        """Seeded renewal simulations agree within 3.5 standard errors."""
        for i, (eta, beta, c) in enumerate(CASES):
            opt = optimal_replacement_age(eta, beta, c)
            for age in (opt.age, 0.5 * opt.age):
                sim = simulate_age_replacement(
                    age, eta, beta, c, n_cycles=150000, seed=100 + i
                )
                ref = age_replacement_cost_rate(age, eta, beta, c)
                self.assertLess(abs(sim.cost_rate - ref), 3.5 * sim.standard_error)
                f = 1.0 - math.exp(-((age / eta) ** beta))
                se_f = math.sqrt(f * (1 - f) / sim.n_cycles)
                self.assertLess(abs(sim.failure_fraction - f), 3.5 * se_f)

    def test_invalid_arguments(self) -> None:
        """Ill-posed inputs are refused."""
        with self.assertRaises(ValueError):
            AgeReplacementCosts(0.0)
        with self.assertRaises(ValueError):
            AgeReplacementCosts(1.0, -1.0)
        with self.assertRaises(ValueError):
            AgeReplacementCosts(1.0, 1.0, downtime_cost_rate=-1.0)
        c = AgeReplacementCosts(1.0, 1.0)
        with self.assertRaises(ValueError):
            age_replacement_cost_rate(0.0, 1.0, 2.0, c)
        with self.assertRaises(ValueError):
            age_replacement_cost_rate(1.0, -1.0, 2.0, c)
        with self.assertRaises(ValueError):
            optimal_replacement_age(1.0, 0.0, c)
        with self.assertRaises(ValueError):
            optimal_replacement_age(1.0, 2.0, c, max_age=-1.0)
        with self.assertRaises(ValueError):
            simulate_age_replacement(1.0, 1.0, 2.0, c, n_cycles=1, seed=1)


if __name__ == "__main__":
    unittest.main()
