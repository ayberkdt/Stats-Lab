"""Tests for variance-function fitting and the stochastic aging filter.

No roadmap fixture carries these numbers (work package 04 asks for the
features without values), so no test name has an ``FX-`` prefix. The oracles
are recomputed in the tests by routes that are independent of the code under
test:

- exact recovery: readings built as symmetric pairs ``m +- sqrt(v)`` have a
  mean square equal to the variance exactly, so the maximum-likelihood fit
  must return the generating ``(a, b)``;
- the log-likelihood is recomputed from the raw readings with the normal
  density and compared with a pattern search over ``(a, b)`` and, for the
  profile interval, with a golden-section profile over ``a``;
- the expected information is compared with a finite-difference Hessian of
  the raw-data log-likelihood at exact moments (where observed and expected
  information coincide);
- the Kalman filter is compared with the dense Gaussian conditioning of the
  stacked states (prior covariance from explicit sums of transition
  products, solved by Gaussian elimination), with the closed-form Bayesian
  linear regression when the process variance is zero, and with seeded
  simulation whose summaries are judged against their Monte Carlo standard
  errors.

References:
    [EQ-MEAS-INST-020], [EQ-MEAS-INST-021], [EQ-MEAS-INST-022],
    [EQ-MEAS-INST-023].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from statistics import NormalDist

from probstat.measurement import (
    AgingModel,
    HeteroscedasticFit,
    LevelStatistics,
    StateProcess,
    aging_filter,
    fit_variance_function,
    level_statistics,
    predict_aging,
    profile_slope_interval,
    simulate_aging_record,
    simulate_level_readings,
    slope_interval_coverage,
    variance_log_likelihood,
    wald_interval,
)

Matrix = list[list[float]]


def raw_log_likelihood(
    levels: Sequence[float],
    readings: Sequence[Sequence[float]],
    a: float,
    b: float,
) -> float:
    """Return the normal log-likelihood of raw readings about their means.

    Args:
        levels: Levels ``x_i``.
        readings: Readings per level.
        a: Offset of the variance.
        b: Slope of the variance.

    Returns:
        ``sum log N(y_ij; ybar_i, a + b x_i^2)``, ``-inf`` for a
        non-positive variance.

    References:
        [EQ-MEAS-INST-020].

    """
    total = 0.0
    for x, ys in zip(levels, readings, strict=True):
        v = a + b * x * x
        if v <= 0.0:
            return -math.inf
        m = sum(ys) / len(ys)
        for y in ys:
            total += -0.5 * math.log(2.0 * math.pi * v) - (y - m) ** 2 / (2.0 * v)
    return total


def pattern_search(
    f: Callable[[float, float], float], a: float, b: float, rounds: int = 400
) -> tuple[float, float, float]:
    """Maximize ``f(a, b)`` by compass search with a shrinking step.

    Args:
        f: Callable ``(a, b) -> float``.
        a: Start value of ``a``.
        b: Start value of ``b``.
        rounds: Maximum number of iterations.

    Returns:
        The maximizer and the value.

    References:
        [EQ-MEAS-INST-020].

    """
    best = f(a, b)
    step = 0.25 * max(a, b)
    for _ in range(rounds * 20):
        improved = False
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
            na, nb = a + da * step, b + db * step
            if na < 0.0 or nb < 0.0:
                continue
            val = f(na, nb)
            if val > best:
                a, b, best, improved = na, nb, val, True
        if not improved:
            step *= 0.5
        if step < 1e-13 * min(a, b):
            break
    return a, b, best


def golden_max(f: Callable[[float], float], lo: float, hi: float) -> float:
    """Return the maximum of a unimodal ``f`` on ``[lo, hi]``.

    Args:
        f: Callable of one variable.
        lo: Left end.
        hi: Right end.

    Returns:
        The maximal value found by golden-section search.

    References:
        [EQ-MEAS-INST-021].

    """
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(120):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = f(d)
    return max(fc, fd)


def pair_readings(
    levels: Sequence[float], a: float, b: float, n_pairs: int
) -> list[list[float]]:
    """Build readings whose mean square is exactly the variance.

    Args:
        levels: Levels.
        a: Offset.
        b: Slope.
        n_pairs: Pairs ``x +- sd`` per level.

    Returns:
        The readings, symmetric about the level.

    References:
        [EQ-MEAS-INST-020].

    """
    data: list[list[float]] = []
    for x in levels:
        sd = math.sqrt(a + b * x * x)
        data.append([x + s * sd for _ in range(n_pairs) for s in (1.0, -1.0)])
    return data


class VarianceFitTests(unittest.TestCase):
    """Maximum likelihood of ``v(x) = a + b x^2``."""

    levels = (1.0, 2.0, 3.0, 4.0, 5.0)

    def test_exact_recovery_on_noise_free_moments(self) -> None:
        """Pairs ``m +- sd`` give S_i = v_i, so the fit is the generator."""
        data = pair_readings(self.levels, 0.4, 0.07, 6)
        for means in (None, list(self.levels)):
            fit = fit_variance_function(
                level_statistics(self.levels, data, means=means)
            )
            self.assertAlmostEqual(fit.offset / 0.4, 1.0, delta=1e-12)
            self.assertAlmostEqual(fit.slope / 0.07, 1.0, delta=1e-12)
            self.assertEqual(fit.boundary, "none")

    def test_log_likelihood_matches_raw_normal_density(self) -> None:
        """The reduced form equals the sum of normal log densities."""
        rng = random.Random(11)
        data = simulate_level_readings(self.levels, [9] * 5, 0.3, 0.05, rng)
        stats = level_statistics(self.levels, data)
        for a, b in ((0.3, 0.05), (1.0, 0.2), (0.01, 0.5)):
            ref = raw_log_likelihood(self.levels, data, a, b)
            got = variance_log_likelihood(stats, a, b)
            self.assertAlmostEqual(got / ref, 1.0, delta=1e-12)

    def test_fit_against_pattern_search_on_raw_likelihood(self) -> None:
        """The maximizer equals a likelihood-grid search on the raw data."""
        for seed in (3, 8, 21):
            rng = random.Random(seed)
            data = simulate_level_readings(self.levels, [12] * 5, 0.5, 0.06, rng)
            fit = fit_variance_function(level_statistics(self.levels, data))
            self.assertEqual(fit.boundary, "none")
            a, b, best = pattern_search(
                lambda p, q, d=data: raw_log_likelihood(self.levels, d, p, q),
                fit.offset * 1.3,
                fit.slope * 0.7,
            )
            self.assertAlmostEqual(fit.log_likelihood, best, delta=1e-9)
            self.assertAlmostEqual(fit.offset / a, 1.0, delta=1e-4)
            self.assertAlmostEqual(fit.slope / b, 1.0, delta=1e-4)
            # no point of a coarse grid beats the fit
            for ia in range(1, 12):
                for ib in range(1, 12):
                    val = raw_log_likelihood(
                        self.levels, data, fit.offset * ia / 6, fit.slope * ib / 6
                    )
                    self.assertLessEqual(val, fit.log_likelihood + 1e-12)

    def test_boundary_slope_zero(self) -> None:
        """Mean squares falling with the level give b = 0, a = weighted mean."""
        s = (2.0, 1.5, 1.2, 1.0, 0.8)
        stats = LevelStatistics(self.levels, (5, 5, 5, 5, 5), s, True)
        fit = fit_variance_function(stats)
        self.assertEqual(fit.boundary, "slope")
        self.assertEqual(fit.slope, 0.0)
        self.assertAlmostEqual(fit.offset / (sum(s) / 5), 1.0, delta=1e-12)
        with self.assertRaises(ValueError):
            wald_interval(fit, "slope")

    def test_boundary_offset_zero(self) -> None:
        """Mean squares proportional to x^2 give a = 0 and b = the constant."""
        s = tuple(0.3 * x * x for x in self.levels)
        fit = fit_variance_function(
            LevelStatistics(self.levels, (4, 6, 8, 5, 7), s, False)
        )
        self.assertEqual(fit.boundary, "offset")
        self.assertEqual(fit.offset, 0.0)
        self.assertAlmostEqual(fit.slope / 0.3, 1.0, delta=1e-12)

    def test_information_against_finite_difference_hessian(self) -> None:
        """At exact moments observed and expected information coincide."""
        data = pair_readings(self.levels, 0.4, 0.07, 6)
        fit = fit_variance_function(level_statistics(self.levels, data))

        def ll(a: float, b: float) -> float:
            return raw_log_likelihood(self.levels, data, a, b)

        a, b = fit.offset, fit.slope
        ha, hb = 1e-3 * a, 1e-3 * b
        f0 = ll(a, b)
        iaa = -(ll(a + ha, b) - 2 * f0 + ll(a - ha, b)) / ha**2
        ibb = -(ll(a, b + hb) - 2 * f0 + ll(a, b - hb)) / hb**2
        iab = -(
            ll(a + ha, b + hb)
            - ll(a + ha, b - hb)
            - ll(a - ha, b + hb)
            + ll(a - ha, b - hb)
        ) / (4 * ha * hb)
        e_aa, e_ab, e_bb = fit.information
        self.assertAlmostEqual(e_aa / iaa, 1.0, delta=1e-5)
        self.assertAlmostEqual(e_ab / iab, 1.0, delta=1e-5)
        self.assertAlmostEqual(e_bb / ibb, 1.0, delta=1e-5)

    def test_wald_interval_is_estimate_plus_minus_z_sd(self) -> None:
        """Endpoints equal b +- z sqrt((I^-1)_bb) recomputed in the test."""
        rng = random.Random(5)
        data = simulate_level_readings(self.levels, [20] * 5, 0.3, 0.05, rng)
        fit = fit_variance_function(level_statistics(self.levels, data))
        a, b = fit.offset, fit.slope
        iaa = iab = ibb = 0.0
        for x in self.levels:
            w = 0.5 * 20 / (a + b * x * x) ** 2
            iaa, iab, ibb = iaa + w, iab + w * x * x, ibb + w * x**4
        sd = math.sqrt(iaa / (iaa * ibb - iab**2))
        z = NormalDist().inv_cdf(0.975)
        w_int = wald_interval(fit, "slope", 0.95)
        self.assertAlmostEqual(w_int.lower, b - z * sd, delta=1e-12 * b)
        self.assertAlmostEqual(w_int.upper, b + z * sd, delta=1e-12 * b)
        sd_a = math.sqrt(ibb / (iaa * ibb - iab**2))
        o_int = wald_interval(fit, "offset", 0.95)
        self.assertAlmostEqual(o_int.upper - a, z * sd_a, delta=1e-12 * a)

    def test_profile_interval_against_independent_profile(self) -> None:
        """Endpoints satisfy 2 (l_hat - l_p) = z^2 with an independent l_p."""
        rng = random.Random(17)
        data = simulate_level_readings(self.levels, [10] * 5, 0.4, 0.05, rng)
        stats = level_statistics(self.levels, data)
        fit = fit_variance_function(stats)
        cut = NormalDist().inv_cdf(0.95) ** 2
        top = max(stats.mean_squares)

        def profile(b: float) -> float:
            return golden_max(
                lambda a: raw_log_likelihood(self.levels, data, a, b), 1e-9, 3 * top
            )

        lv = profile_slope_interval(fit, 0.9)
        self.assertGreater(lv.lower, 0.0)
        self.assertLess(lv.lower, fit.slope)
        self.assertGreater(lv.upper, fit.slope)
        for end in (lv.lower, lv.upper):
            d = 2.0 * (fit.log_likelihood - profile(end))
            self.assertAlmostEqual(d, cut, delta=1e-6)
        pairs = (
            (0.5 * (lv.lower + fit.slope), 0.9 * lv.lower),
            (0.5 * (lv.upper + fit.slope), 1.1 * lv.upper),
        )
        for inside, outside in pairs:
            self.assertLess(2.0 * (fit.log_likelihood - profile(inside)), cut)
            self.assertGreater(2.0 * (fit.log_likelihood - profile(outside)), cut)

    def test_profile_and_wald_agree_for_large_counts(self) -> None:
        """With many readings the two intervals nearly coincide."""
        data = pair_readings(self.levels, 0.4, 0.07, 2000)
        fit = fit_variance_function(level_statistics(self.levels, data))
        w = wald_interval(fit, "slope", 0.9)
        p = profile_slope_interval(fit, 0.9)
        self.assertAlmostEqual(p.lower / w.lower, 1.0, delta=2e-3)
        self.assertAlmostEqual(p.upper / w.upper, 1.0, delta=2e-3)

    def test_profile_interval_clipped_at_zero(self) -> None:
        """A small slope with few readings gives a lower limit of exactly 0."""
        s = (1.0, 1.1, 0.9, 1.2, 1.15)
        fit = fit_variance_function(LevelStatistics(self.levels, (3,) * 5, s, True))
        self.assertEqual(profile_slope_interval(fit, 0.95).lower, 0.0)

    def test_seeded_coverage_within_monte_carlo_error(self) -> None:
        """Coverage of both intervals is nominal within a few MCSE."""
        res = slope_interval_coverage(
            self.levels, [25] * 5, 0.3, 0.05, level=0.9, replications=250, seed=2026
        )
        self.assertEqual(res.boundary, 0)
        for share, mcse in ((res.wald, res.wald_mcse), (res.profile, res.profile_mcse)):
            self.assertLess(abs(share - 0.9), 3.0 * mcse)
        self.assertAlmostEqual(
            res.profile_mcse, math.sqrt(res.profile * (1 - res.profile) / 250)
        )

    def test_refusals(self) -> None:
        """Bad shapes, one level and zero variance are refused."""
        with self.assertRaises(ValueError):
            level_statistics([1.0], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            level_statistics([1.0, 2.0], [[1.0], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            fit_variance_function(
                LevelStatistics((1.0, -1.0), (3, 3), (1.0, 2.0), True)
            )
        with self.assertRaises(ValueError):
            fit_variance_function(LevelStatistics((1.0, 2.0), (3, 3), (0.0, 0.0), True))
        data = pair_readings(self.levels, 0.4, 0.07, 3)
        fit = fit_variance_function(level_statistics(self.levels, data))
        with self.assertRaises(ValueError):
            wald_interval(fit, "scale")
        with self.assertRaises(ValueError):
            profile_slope_interval(fit, 1.0)
        self.assertIsInstance(fit, HeteroscedasticFit)


# ------------------------------------------------------------ aging filter


def matmul(a: Matrix, b: Matrix) -> Matrix:
    """Return the matrix product.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-INST-023].

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def transpose(a: Matrix) -> Matrix:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        ``a'``.

    References:
        [EQ-MEAS-INST-023].

    """
    return [list(r) for r in zip(*a, strict=True)]


def solve(a: Matrix, b: Matrix) -> Matrix:
    """Solve ``a x = b`` by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand sides.

    Returns:
        ``x``.

    References:
        [EQ-MEAS-INST-023].

    """
    n = len(a)
    m = [list(a[i]) + list(b[i]) for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r, c=c: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [u - f * v for u, v in zip(m[r], m[c], strict=True)]
    return [[v / m[i][i] for v in m[i][n:]] for i in range(n)]


def logdet(a: Matrix) -> float:
    """Return ``log det`` of a positive definite matrix by elimination.

    Args:
        a: Matrix.

    Returns:
        The log-determinant.

    References:
        [EQ-MEAS-INST-023].

    """
    n = len(a)
    m = [list(r) for r in a]
    out = 0.0
    for c in range(n):
        out += math.log(m[c][c])
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [u - f * v for u, v in zip(m[r], m[c], strict=True)]
    return out


def transitions(
    model: AgingModel, times: Sequence[float]
) -> list[tuple[Matrix, list[float], Matrix]]:
    """Return ``(F_k, c_k, Q_k)`` for k >= 1 from the stated model equations.

    The Ornstein-Uhlenbeck step is written out here with ``math.exp``.

    Args:
        model: Aging model.
        times: Times.

    Returns:
        One triple per step.

    References:
        [EQ-MEAS-INST-022].

    """
    out = []
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        parts = []
        for proc in (model.sensitivity, model.rate):
            if proc.tau is None:
                parts.append((1.0, 0.0, proc.variance * dt))
            else:
                phi = math.exp(-dt / proc.tau)
                parts.append(
                    (phi, (1 - phi) * proc.mean, proc.variance * (1 - phi * phi))
                )
        (psi, cs, qs), (phi, cr, qr) = parts
        out.append(([[psi, dt], [0.0, phi]], [cs, cr], [[qs, 0.0], [0.0, qr]]))
    return out


def dense_prior(
    model: AgingModel,
    times: Sequence[float],
    m0: tuple[float, float],
    p0: Matrix,
) -> tuple[list[float], Matrix]:
    """Return the prior mean and covariance of all stacked states.

    Built from explicit sums of products of transition matrices, not from
    the filter recursion: ``z_k = Phi_k0 z_0 + sum_j Phi_kj (c_j + w_j)``.

    Args:
        model: Aging model.
        times: Times.
        m0: Prior mean at the first time.
        p0: Prior covariance at the first time.

    Returns:
        Mean of length ``2 n`` and covariance ``2 n x 2 n``.

    References:
        [EQ-MEAS-INST-022].

    """
    n = len(times)
    tr = transitions(model, times)
    eye = [[1.0, 0.0], [0.0, 1.0]]

    def phi(k: int, j: int) -> Matrix:
        out = eye
        for i in range(j + 1, k + 1):
            out = matmul(tr[i - 1][0], out)
        return out

    means: list[list[float]] = []
    marg: list[Matrix] = []
    for k in range(n):
        f0 = phi(k, 0)
        mean = [sum(f0[r][c] * m0[c] for c in range(2)) for r in range(2)]
        cov = matmul(matmul(f0, p0), transpose(f0))
        for j in range(1, k + 1):
            fj = phi(k, j)
            cj = tr[j - 1][1]
            mean = [mean[r] + sum(fj[r][c] * cj[c] for c in range(2)) for r in range(2)]
            add = matmul(matmul(fj, tr[j - 1][2]), transpose(fj))
            cov = [[cov[r][c] + add[r][c] for c in range(2)] for r in range(2)]
        means.append(mean)
        marg.append(cov)
    big = [[0.0] * (2 * n) for _ in range(2 * n)]
    for k in range(n):
        for ell in range(k + 1):
            blk = marg[ell] if k == ell else matmul(phi(k, ell), marg[ell])
            for r in range(2):
                for c in range(2):
                    big[2 * k + r][2 * ell + c] = blk[r][c]
                    big[2 * ell + c][2 * k + r] = blk[r][c]
    return [v for m in means for v in m], big


def dense_posterior(
    model: AgingModel,
    times: Sequence[float],
    xs: Sequence[float],
    ys: Sequence[float],
    m0: tuple[float, float],
    p0: Matrix,
) -> tuple[list[float], Matrix, float]:
    """Condition the stacked Gaussian states on the readings.

    Args:
        model: Aging model.
        times: Times.
        xs: Inputs.
        ys: Readings.
        m0: Prior mean.
        p0: Prior covariance.

    Returns:
        Posterior mean, posterior covariance of all states and the log
        marginal likelihood of the readings.

    References:
        [EQ-MEAS-INST-023].

    """
    n = len(times)
    mu, sig = dense_prior(model, times, m0, p0)
    h = [[0.0] * (2 * n) for _ in range(n)]
    for k in range(n):
        h[k][2 * k] = xs[k]
    sh = matmul(sig, transpose(h))
    s = matmul(h, sh)
    for k in range(n):
        s[k][k] += model.noise_sd**2
    resid = [[ys[k] - sum(h[k][i] * mu[i] for i in range(2 * n))] for k in range(n)]
    w = solve(s, resid)
    post_mean = [
        mu[i] + sum(sh[i][k] * w[k][0] for k in range(n)) for i in range(2 * n)
    ]
    gain = solve(s, transpose(sh))
    corr = matmul(sh, gain)
    post_cov = [[sig[i][j] - corr[i][j] for j in range(2 * n)] for i in range(2 * n)]
    quad = sum(resid[k][0] * w[k][0] for k in range(n))
    ll = -0.5 * (n * math.log(2 * math.pi) + logdet(s) + quad)
    return post_mean, post_cov, ll


class AgingFilterTests(unittest.TestCase):
    """Kalman filter of a stochastic aging rate."""

    times = (0.0, 0.7, 1.5, 2.0, 3.2, 4.1, 5.0)
    xs = (1.0, 0.5, 2.0, 1.5, 0.8, 1.2, 1.0)
    ys = (1.02, 0.55, 2.1, 1.49, 0.9, 1.31, 1.18)
    m0 = (1.0, 0.02)
    p0 = ((0.04, 0.003), (0.003, 0.01))
    cov0 = (0.04, 0.003, 0.01)

    def p0_matrix(self) -> Matrix:
        """Return the prior covariance as a list matrix."""
        return [list(r) for r in self.p0]

    def models(self) -> list[AgingModel]:
        """Return random-walk and mean-reverting aging models."""
        return [
            AgingModel(StateProcess(0.002), StateProcess(0.0005), 0.05),
            AgingModel(
                StateProcess(0.01, tau=3.0, mean=1.0),
                StateProcess(0.0004, tau=2.0, mean=0.0),
                0.08,
            ),
            AgingModel(
                StateProcess(0.0), StateProcess(0.0004, tau=6.0, mean=0.01), 0.05
            ),
        ]

    def test_filter_equals_dense_gaussian_conditioning(self) -> None:
        """Every filtered state equals the dense solution to 1e-10."""
        for model in self.models():
            for n in (1, 3, 7):
                t, x, y = self.times[:n], self.xs[:n], self.ys[:n]
                res = aging_filter(t, x, y, model, self.m0, self.cov0)
                pm, pc, ll = dense_posterior(model, t, x, y, self.m0, self.p0_matrix())
                k = n - 1
                for got, ref in zip(res.means[k], pm[2 * k : 2 * k + 2], strict=True):
                    self.assertAlmostEqual(got, ref, delta=1e-10 * (1 + abs(ref)))
                blk = (pc[2 * k][2 * k], pc[2 * k][2 * k + 1], pc[2 * k + 1][2 * k + 1])
                for got, ref in zip(res.covariances[k], blk, strict=True):
                    self.assertAlmostEqual(got, ref, delta=1e-10 * (1e-3 + abs(ref)))
                self.assertAlmostEqual(
                    res.log_likelihood, ll, delta=1e-10 * (1 + abs(ll))
                )

    def test_zero_process_variance_is_deterministic_linear_aging(self) -> None:
        """With q = 0 the filter is Bayesian regression on (s_0, r)."""
        model = AgingModel(StateProcess(0.0), StateProcess(0.0), 0.05)
        res = aging_filter(self.times, self.xs, self.ys, model, self.m0, self.cov0)
        t0 = self.times[0]
        p0 = self.p0
        det0 = p0[0][0] * p0[1][1] - p0[0][1] ** 2
        prec = [
            [p0[1][1] / det0, -p0[0][1] / det0],
            [-p0[0][1] / det0, p0[0][0] / det0],
        ]
        rhs = [sum(prec[i][j] * self.m0[j] for j in range(2)) for i in range(2)]
        for t, x, y in zip(self.times, self.xs, self.ys, strict=True):
            row = (x, x * (t - t0))
            for i in range(2):
                rhs[i] += row[i] * y / model.noise_sd**2
                for j in range(2):
                    prec[i][j] += row[i] * row[j] / model.noise_sd**2
        cov = solve(prec, [[1.0, 0.0], [0.0, 1.0]])
        theta = [sum(cov[i][j] * rhs[j] for j in range(2)) for i in range(2)]
        tau = self.times[-1] - t0
        s_n = theta[0] + theta[1] * tau
        var_n = cov[0][0] + 2 * tau * cov[0][1] + tau * tau * cov[1][1]
        self.assertAlmostEqual(res.sensitivity, s_n, delta=1e-12 * abs(s_n))
        self.assertAlmostEqual(res.sensitivity_sd**2, var_n, delta=1e-11 * var_n)
        self.assertAlmostEqual(res.means[-1][1], theta[1], delta=1e-12)

    def test_prediction_equals_filter_with_a_blind_reading(self) -> None:
        """A reading at input 0 carries no information: same as predict."""
        model = self.models()[0]
        res = aging_filter(self.times, self.xs, self.ys, model, self.m0, self.cov0)
        later = self.times[-1] + 2.5
        pred = predict_aging(res, later)
        blind = aging_filter(
            (*self.times, later),
            (*self.xs, 0.0),
            (*self.ys, 0.0),
            model,
            self.m0,
            self.cov0,
        )
        self.assertAlmostEqual(pred.sensitivity, blind.means[-1][0], delta=1e-12)
        self.assertAlmostEqual(pred.rate, blind.means[-1][1], delta=1e-12)
        for got, ref in zip(pred.covariance, blind.covariances[-1], strict=True):
            self.assertAlmostEqual(got, ref, delta=1e-12)
        with self.assertRaises(ValueError):
            predict_aging(res, self.times[-1])

    def test_process_noise_widens_the_prediction(self) -> None:
        """More process variance gives a wider predicted sensitivity."""
        sds = []
        for q in (0.0, 0.001, 0.01):
            model = AgingModel(StateProcess(q), StateProcess(0.0), 0.05)
            res = aging_filter(self.times, self.xs, self.ys, model, self.m0, self.cov0)
            sds.append(predict_aging(res, 8.0).sensitivity_sd)
        self.assertLess(sds[0], sds[1])
        self.assertLess(sds[1], sds[2])

    def test_seeded_simulation_standardized_errors(self) -> None:
        """Standardized errors of the final state are N(0, 1) within MCSE."""
        times = tuple(0.5 * k for k in range(1, 13))
        xs = tuple(1.0 + 0.2 * (k % 3) for k in range(12))
        zq = NormalDist().inv_cdf(0.95)
        for model in self.models():
            rng = random.Random(77)
            reps = 1500
            zs: list[float] = []
            hits = 0
            for _ in range(reps):
                states, ys = simulate_aging_record(
                    times, xs, model, self.m0, self.cov0, rng
                )
                res = aging_filter(times, xs, ys, model, self.m0, self.cov0)
                z = (states[-1][0] - res.sensitivity) / res.sensitivity_sd
                zs.append(z)
                hits += abs(z) <= zq
            mean = sum(zs) / reps
            var = sum((z - mean) ** 2 for z in zs) / (reps - 1)
            self.assertLess(abs(mean), 4.0 / math.sqrt(reps))
            self.assertLess(abs(var - 1.0), 4.0 * math.sqrt(2.0 / reps))
            self.assertLess(abs(hits / reps - 0.9), 4.0 * math.sqrt(0.09 / reps))

    def test_ornstein_uhlenbeck_step_keeps_stationary_variance(self) -> None:
        """phi^2 v + q = v for the mean-reverting step, any dt."""
        proc = StateProcess(0.7, tau=2.5, mean=3.0)
        for dt in (0.01, 0.4, 3.0, 40.0):
            phi, off, q = proc.step(dt)
            self.assertAlmostEqual(phi, math.exp(-dt / 2.5), delta=1e-15)
            self.assertAlmostEqual(phi * phi * 0.7 + q, 0.7, delta=1e-14)
            self.assertAlmostEqual(off, (1 - math.exp(-dt / 2.5)) * 3.0, delta=1e-14)

    def test_refusals(self) -> None:
        """Bad inputs are refused."""
        model = self.models()[0]
        one = (1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            aging_filter((0.0, 0.0), (1.0, 1.0), (1.0, 1.0), model, (1.0, 0.0), one)
        with self.assertRaises(ValueError):
            aging_filter((0.0, 1.0), (1.0,), (1.0, 1.0), model, (1.0, 0.0), one)
        with self.assertRaises(ValueError):
            aging_filter((0.0,), (1.0,), (1.0,), model, (1.0, 0.0), (1.0, 2.0, 1.0))
        with self.assertRaises(ValueError):
            AgingModel(StateProcess(0.1), StateProcess(0.1), 0.0)
        with self.assertRaises(ValueError):
            StateProcess(-1.0)
        with self.assertRaises(ValueError):
            StateProcess(1.0, tau=0.0)


if __name__ == "__main__":
    unittest.main()
