"""Tests for non-linear and hierarchical drift, survival and cost intervals.

The roadmap catalogue has no fixture for these models (work package 15
names the families without equations), so no test carries an ``FX-``
identifier. Every expected number is an analytic value recomputed in the
test by a route that does not use the code under test (a dense generalized
least-squares solution, a brute-force likelihood grid, a composite Simpson
quadrature of the failure probability), an identity of the model, or a
seeded simulation compared within a stated number of standard errors; a
simulation is never an expected value.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [REF-LAIRD-WARE-1982],
    [REF-HENDERSON-1975], [EQ-MEAS-TRC-020], [EQ-MEAS-TRC-021],
    [EQ-MEAS-TRC-022], [EQ-MEAS-TRC-023], [EQ-MEAS-TRC-024].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    CostModel,
    DriftHistory,
    OotRecord,
    cost_optimal_interval,
    fit_exponential_drift,
    fit_exponential_oot,
    fit_hierarchical_drift,
    fit_weibull_oot,
    weibull_cost_rate,
    weibull_interval,
    weibull_loglikelihood,
)
from uncertis.stats.distributions import StudentT

N01 = NormalDist()


def solve_dense(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``A x = b`` by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution.

    References:
        [REF-HENDERSON-1975]. No mathematical equation is evaluated beyond
        elimination.

    """
    n = len(a)
    m = [[*a[i], b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for row in range(col + 1, n):
            f = m[row][col] / m[col][col]
            for k in range(col, n + 1):
                m[row][k] -= f * m[col][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def invert_dense(a: list[list[float]]) -> list[list[float]]:
    """Invert a matrix by Gauss-Jordan elimination with partial pivoting.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    References:
        [REF-HENDERSON-1975]. No mathematical equation is evaluated beyond
        elimination.

    """
    n = len(a)
    m = [[*a[i], *[1.0 if i == j else 0.0 for j in range(n)]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        scale = m[col][col]
        m[col] = [v / scale for v in m[col]]
        for row in range(n):
            if row != col and m[row][col] != 0.0:
                f = m[row][col]
                m[row] = [v - f * w for v, w in zip(m[row], m[col], strict=True)]
    return [row[n:] for row in m]


def mcse_share(hits: int, reps: int) -> tuple[float, float]:
    """Return a share and its Monte Carlo standard error.

    Args:
        hits: Number of successes.
        reps: Number of replications.

    Returns:
        ``(p, sqrt(p (1 - p) / reps))``.

    References:
        [REF-KLEIN-MOESCHBERGER-2003]. No mathematical equation is evaluated
        beyond the binomial standard error.

    """
    p = hits / reps
    return p, math.sqrt(max(p * (1.0 - p), 1e-12) / reps)


# ------------------------------------------------------------ exponential

TRUE_EXP = (0.02, 0.35, 0.25)
EXP_TIMES = tuple(0.5 * i for i in range(1, 25))


def exp_curve(theta: tuple[float, float, float], t: float) -> float:
    """Return ``a + b (1 - exp(-k t))``.

    Args:
        theta: ``(a, b, k)``.
        t: Time.

    Returns:
        The curve value.

    References:
        [EQ-MEAS-TRC-020].

    """
    return theta[0] + theta[1] * (1.0 - math.exp(-theta[2] * t))


class ExponentialDriftTests(unittest.TestCase):
    """Gauss-Newton fit of the exponential-approach curve."""

    def test_exact_recovery_without_noise(self) -> None:
        """A noise-free curve is recovered to 1e-9 with zero residual."""
        y = [exp_curve(TRUE_EXP, t) for t in EXP_TIMES]
        fit = fit_exponential_drift(EXP_TIMES, y)
        self.assertTrue(fit.converged)
        for got, want in zip(
            (fit.intercept, fit.amplitude, fit.rate), TRUE_EXP, strict=True
        ):
            self.assertAlmostEqual(got / want, 1.0, delta=1e-9)
        self.assertLess(fit.rss, 1e-20)
        self.assertLess(fit.sigma, 1e-10)
        self.assertAlmostEqual(fit.asymptote, 0.37, delta=1e-9)
        interval = fit.predict(30.0)
        self.assertLess(interval.upper - interval.lower, 1e-8)

    def test_gradient_equals_central_difference(self) -> None:
        """The delta-method gradient equals a central difference at 1e-7."""
        y = [exp_curve(TRUE_EXP, t) for t in EXP_TIMES]
        fit = fit_exponential_drift(EXP_TIMES, y)
        theta = [fit.intercept, fit.amplitude, fit.rate]
        for t in (0.0, 1.0, 6.0, 20.0):
            grad = fit.gradient(t)
            for i in range(3):
                h = 1e-6
                up = list(theta)
                dn = list(theta)
                up[i] += h
                dn[i] -= h
                num = (
                    exp_curve((up[0], up[1], up[2]), t)
                    - exp_curve((dn[0], dn[1], dn[2]), t)
                ) / (2 * h)
                self.assertAlmostEqual(grad[i], num, delta=1e-7)

    def test_noisy_fit_is_a_stationary_minimum(self) -> None:
        """The noisy fit has a vanishing score and beats nearby parameters."""
        rng = random.Random(15001)
        y = [exp_curve(TRUE_EXP, t) + rng.gauss(0.0, 0.01) for t in EXP_TIMES]
        fit = fit_exponential_drift(EXP_TIMES, y)
        self.assertTrue(fit.converged)
        theta = (fit.intercept, fit.amplitude, fit.rate)

        def rss(par: tuple[float, float, float]) -> float:
            """Return the residual sum of squares at ``par``.

            Args:
                par: ``(a, b, k)``.

            Returns:
                The sum of squared residuals.

            References:
                [EQ-MEAS-TRC-020].

            """
            return sum(
                (v - exp_curve(par, t)) ** 2 for t, v in zip(EXP_TIMES, y, strict=True)
            )

        self.assertAlmostEqual(rss(theta), fit.rss, delta=1e-14)
        for i in range(3):
            h = 1e-6 * (1.0 + abs(theta[i]))
            up = list(theta)
            dn = list(theta)
            up[i] += h
            dn[i] -= h
            score = (rss((up[0], up[1], up[2])) - rss((dn[0], dn[1], dn[2]))) / (2 * h)
            self.assertLess(abs(score), 1e-7)
        for da in (-0.01, 0.0, 0.01):
            for db in (-0.01, 0.0, 0.01):
                for dk in (-0.02, 0.0, 0.02):
                    if da or db or dk:
                        other = (theta[0] + da, theta[1] + db, theta[2] + dk)
                        self.assertGreater(rss(other), fit.rss)

    def test_covariance_is_sigma2_times_inverse_normal_matrix(self) -> None:
        """The covariance equals ``s^2 (J'J)^{-1}`` by a dense inverse (1e-9)."""
        rng = random.Random(15002)
        y = [exp_curve(TRUE_EXP, t) + rng.gauss(0.0, 0.02) for t in EXP_TIMES]
        fit = fit_exponential_drift(EXP_TIMES, y)
        jac = [list(fit.gradient(t)) for t in EXP_TIMES]
        normal = [[sum(r[i] * r[j] for r in jac) for j in range(3)] for i in range(3)]
        inv = invert_dense(normal)
        s2 = fit.rss / (len(EXP_TIMES) - 3)
        self.assertAlmostEqual(fit.sigma**2, s2, delta=1e-15)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(
                    fit.covariance[i][j] / (s2 * inv[i][j]), 1.0, delta=1e-9
                )

    def test_prediction_interval_composition(self) -> None:
        """The interval is ``mean +- t se`` with ``se^2 = s^2 + g'Cg``."""
        rng = random.Random(15003)
        y = [exp_curve(TRUE_EXP, t) + rng.gauss(0.0, 0.02) for t in EXP_TIMES]
        fit = fit_exponential_drift(EXP_TIMES, y)
        t0 = 9.0
        g = fit.gradient(t0)
        var = sum(
            g[i] * fit.covariance[i][j] * g[j] for i in range(3) for j in range(3)
        )
        q = StudentT(float(len(EXP_TIMES) - 3)).quantile(0.975)
        new = fit.predict(t0)
        curve = fit.predict(t0, new_reading=False)
        self.assertAlmostEqual(
            new.mean,
            exp_curve((fit.intercept, fit.amplitude, fit.rate), t0),
            delta=1e-14,
        )
        self.assertAlmostEqual(new.se_mean**2, var, delta=1e-15)
        self.assertAlmostEqual(new.se_prediction**2, var + fit.sigma**2, delta=1e-15)
        self.assertAlmostEqual(new.upper - new.mean, q * new.se_prediction, delta=1e-12)
        self.assertAlmostEqual(curve.upper - curve.mean, q * curve.se_mean, delta=1e-12)
        self.assertGreater(new.upper - new.lower, curve.upper - curve.lower)

    def test_coverage_simulation(self) -> None:
        """Seeded coverage of the curve and of a new reading is near 95 %."""
        rng = random.Random(20261203)
        reps = 1000
        t_new = 12.0
        truth = exp_curve(TRUE_EXP, t_new)
        hit_curve = hit_new = 0
        for _ in range(reps):
            y = [exp_curve(TRUE_EXP, t) + rng.gauss(0.0, 0.02) for t in EXP_TIMES]
            fit = fit_exponential_drift(EXP_TIMES, y)
            c = fit.predict(t_new, new_reading=False)
            n = fit.predict(t_new)
            hit_curve += c.lower <= truth <= c.upper
            future = truth + rng.gauss(0.0, 0.02)
            hit_new += n.lower <= future <= n.upper
        for hits in (hit_curve, hit_new):
            share, se = mcse_share(hits, reps)
            self.assertLess(abs(share - 0.95), 4.0 * se + 0.01, msg=f"{share} {se}")

    def test_refusals(self) -> None:
        """Too few readings, a flat history and bad input are refused."""
        with self.assertRaises(ValueError):
            fit_exponential_drift([1.0, 2.0, 3.0], [0.1, 0.2, 0.25])
        with self.assertRaises(ValueError):
            fit_exponential_drift([1.0, 1.0, 1.0, 1.0], [0.1, 0.2, 0.25, 0.3])
        with self.assertRaises(ValueError):
            fit_exponential_drift(EXP_TIMES, [0.1] * len(EXP_TIMES))
        with self.assertRaises(ValueError):
            fit_exponential_drift([-1.0, 1.0, 2.0, 3.0], [0.0, 0.1, 0.2, 0.3])
        with self.assertRaises(ValueError):
            fit_exponential_drift([1.0, 2.0], [0.1, 0.2, 0.3])
        y = [exp_curve(TRUE_EXP, t) for t in EXP_TIMES]
        fit = fit_exponential_drift(EXP_TIMES, y)
        with self.assertRaises(ValueError):
            fit.predict(5.0, level=1.0)
        with self.assertRaises(ValueError):
            fit.predict(-1.0)


# ----------------------------------------------------------- hierarchical

TRUE_BETA = (0.05, 0.03)
TRUE_G = ((0.05**2, 0.3 * 0.05 * 0.02), (0.3 * 0.05 * 0.02, 0.02**2))
TRUE_SIGMA = 0.04


def make_histories(
    rng: random.Random, m: int, noise: float = TRUE_SIGMA
) -> tuple[list[DriftHistory], list[tuple[float, float]]]:
    """Simulate instruments with random intercept and slope.

    Args:
        rng: Random generator.
        m: Number of instruments.
        noise: Within-instrument standard deviation.

    Returns:
        The histories (unbalanced: 4 to 7 of the nine months 0, 1.5, ..., 12) and
        the true ``(a_i, b_i)`` of each instrument.

    References:
        [EQ-MEAS-TRC-021].

    """
    l11 = math.sqrt(TRUE_G[0][0])
    l21 = TRUE_G[1][0] / l11
    l22 = math.sqrt(TRUE_G[1][1] - l21 * l21)
    histories = []
    truths = []
    for i in range(m):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        a = TRUE_BETA[0] + l11 * z1
        b = TRUE_BETA[1] + l21 * z1 + l22 * z2
        n = rng.randint(4, 7)
        ts = sorted(rng.sample([1.5 * k for k in range(9)], n))
        ys = [a + b * t + rng.gauss(0.0, noise) for t in ts]
        histories.append(DriftHistory(tuple(ts), tuple(ys), f"inst{i}"))
        truths.append((a, b))
    return histories, truths


def dense_reference(
    histories: list[DriftHistory], sigma2: float, g: tuple[tuple[float, float], ...]
) -> tuple[list[float], list[list[float]]]:
    """Solve the mixed model with dense matrices.

    Args:
        histories: The instruments.
        sigma2: Within-instrument variance.
        g: Between-instrument covariance (positive definite).

    Returns:
        The fixed effects and best linear unbiased predictions
        ``[alpha, beta, u_0a, u_0b, ...]``, the inverse of the Henderson
        coefficient matrix.

    References:
        [REF-HENDERSON-1975]; the mixed-model equations.

    """
    m = len(histories)
    rows = [
        (i, t, y)
        for i, h in enumerate(histories)
        for t, y in zip(h.times, h.deviations, strict=True)
    ]
    p = 2 + 2 * m
    det = g[0][0] * g[1][1] - g[0][1] * g[1][0]
    ginv = ((g[1][1] / det, -g[0][1] / det), (-g[1][0] / det, g[0][0] / det))
    coef = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for i, t, y in rows:
        idx = [0, 1, 2 + 2 * i, 3 + 2 * i]
        vec = [1.0, t, 1.0, t]
        for a_, va in zip(idx, vec, strict=True):
            rhs[a_] += va * y / sigma2
            for b_, vb in zip(idx, vec, strict=True):
                coef[a_][b_] += va * vb / sigma2
    for i in range(m):
        for r in range(2):
            for c in range(2):
                coef[2 + 2 * i + r][2 + 2 * i + c] += ginv[r][c]
    solution = solve_dense(coef, rhs)
    return solution, invert_dense(coef)


def marginal_reference(
    histories: list[DriftHistory], sigma2: float, g: tuple[tuple[float, float], ...]
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Solve the mixed model through the marginal covariance ``V``.

    This route needs no inverse of ``G``, so it also covers a singular ``G``.

    Args:
        histories: The instruments.
        sigma2: Within-instrument variance.
        g: Between-instrument covariance (semidefinite).

    Returns:
        The fixed effects ``[alpha, beta]``, their covariance
        ``(X' V^{-1} X)^{-1}`` and the shrunk lines
        ``[[a_0, b_0], ...]``.

    References:
        [REF-LAIRD-WARE-1982]; ``V = Z (I (x) G) Z' + sigma^2 I``.

    """
    rows = [
        (i, t, y)
        for i, h in enumerate(histories)
        for t, y in zip(h.times, h.deviations, strict=True)
    ]
    n = len(rows)
    v = [[0.0] * n for _ in range(n)]
    for p, (i, tp, _) in enumerate(rows):
        for q, (j, tq, _) in enumerate(rows):
            if i == j:
                v[p][q] = (
                    g[0][0]
                    + g[0][1] * (tp + tq)
                    + g[1][1] * tp * tq
                    + (sigma2 if p == q else 0.0)
                )
    vinv = invert_dense(v)
    x = [[1.0, t] for _, t, _ in rows]
    y = [yy for _, _, yy in rows]
    vx = [
        [sum(vinv[p][q] * x[q][c] for q in range(n)) for c in range(2)]
        for p in range(n)
    ]
    vy = [sum(vinv[p][q] * y[q] for q in range(n)) for p in range(n)]
    info = [
        [sum(x[p][r] * vx[p][c] for p in range(n)) for c in range(2)] for r in range(2)
    ]
    cov = invert_dense(info)
    rhs = [sum(x[p][r] * vy[p] for p in range(n)) for r in range(2)]
    beta = [cov[r][0] * rhs[0] + cov[r][1] * rhs[1] for r in range(2)]
    resid = [y[p] - x[p][0] * beta[0] - x[p][1] * beta[1] for p in range(n)]
    wres = [sum(vinv[p][q] * resid[q] for q in range(n)) for p in range(n)]
    shrunk = []
    for i in range(len(histories)):
        zt = [0.0, 0.0]
        for p, (j, t, _) in enumerate(rows):
            if j == i:
                zt[0] += wres[p]
                zt[1] += t * wres[p]
        u = [g[0][0] * zt[0] + g[0][1] * zt[1], g[1][0] * zt[0] + g[1][1] * zt[1]]
        shrunk.append([beta[0] + u[0], beta[1] + u[1]])
    return beta, cov, shrunk


class HierarchicalDriftTests(unittest.TestCase):
    """Random-coefficient drift model with shrinkage."""

    def assert_matches_dense(
        self,
        fit_args: dict[str, object],
        histories: list[DriftHistory],
        sigma2: float,
        g: tuple[tuple[float, float], ...],
    ) -> float:
        """Compare a fit with the dense mixed-model solution.

        Args:
            fit_args: Keyword arguments of the fit.
            histories: The instruments.
            sigma2: Variance used.
            g: Covariance used.

        Returns:
            The largest relative difference found (reported, below 1e-10).

        References:
            [REF-HENDERSON-1975].

        """
        fit = fit_hierarchical_drift(histories, **fit_args)  # type: ignore[arg-type]
        solution, inverse = dense_reference(histories, sigma2, g)
        worst = 0.0

        def check(got: float, want: float) -> None:
            """Record the relative difference of two numbers.

            Args:
                got: Library value.
                want: Dense value.

            References:
                [REF-HENDERSON-1975]. No mathematical equation is evaluated.

            """
            nonlocal worst
            diff = abs(got - want) / (1e-3 + abs(want))
            worst = max(worst, diff)
            self.assertLess(diff, 1e-10, msg=f"{got} vs {want}")

        check(fit.fixed_effects[0], solution[0])
        check(fit.fixed_effects[1], solution[1])
        for r in range(2):
            for c in range(2):
                check(fit.fixed_covariance[r][c], inverse[r][c])
        for i in range(len(histories)):
            theta = (
                solution[0] + solution[2 + 2 * i],
                solution[1] + solution[3 + 2 * i],
            )
            check(fit.shrunk[i][0], theta[0])
            check(fit.shrunk[i][1], theta[1])
            for r in range(2):
                for c in range(2):
                    want = (
                        inverse[r][c]
                        + inverse[2 + 2 * i + r][2 + 2 * i + c]
                        + inverse[r][2 + 2 * i + c]
                        + inverse[2 + 2 * i + r][c]
                    )
                    check(fit.error_covariance[i][r][c], want)
        return worst

    def test_equals_dense_generalized_least_squares_known_components(self) -> None:
        """With supplied ``sigma^2`` and ``G`` the fit equals the dense solution."""
        rng = random.Random(15011)
        histories, _ = make_histories(rng, 7)
        worst = self.assert_matches_dense(
            {"sigma2": TRUE_SIGMA**2, "g": TRUE_G}, histories, TRUE_SIGMA**2, TRUE_G
        )
        self.assertLess(worst, 1e-10)

    def test_equals_marginal_generalized_least_squares_estimated_components(
        self,
    ) -> None:
        """With estimated components the fit equals the dense ``V`` solution."""
        for seed in (15012, 15013, 15014):
            rng = random.Random(seed)
            histories, _ = make_histories(rng, 9)
            fit = fit_hierarchical_drift(histories)
            self.assertTrue(fit.estimated)
            beta, cov, shrunk = marginal_reference(histories, fit.sigma2, fit.g)
            for r in range(2):
                self.assertAlmostEqual(
                    fit.fixed_effects[r], beta[r], delta=1e-10 * (1e-3 + abs(beta[r]))
                )
                for c in range(2):
                    self.assertAlmostEqual(
                        fit.fixed_covariance[r][c] / cov[r][c], 1.0, delta=1e-9
                    )
            for i in range(9):
                for r in range(2):
                    self.assertAlmostEqual(
                        fit.shrunk[i][r],
                        shrunk[i][r],
                        delta=1e-10 * (1e-3 + abs(shrunk[i][r])),
                    )

    def test_equal_designs_fixed_effects_are_the_plain_mean(self) -> None:
        """With one common design the type line is the mean of the own lines."""
        rng = random.Random(15013)
        ts = (0.0, 2.0, 5.0, 9.0)
        histories = []
        for i in range(6):
            a, b = rng.gauss(0.0, 0.1), rng.gauss(0.03, 0.02)
            ys = tuple(a + b * t + rng.gauss(0.0, 0.03) for t in ts)
            histories.append(DriftHistory(ts, ys, str(i)))
        fit = fit_hierarchical_drift(histories)
        mean_a = sum(o[0] for o in fit.ols) / 6
        mean_b = sum(o[1] for o in fit.ols) / 6
        self.assertAlmostEqual(fit.fixed_effects[0], mean_a, delta=1e-12)
        self.assertAlmostEqual(fit.fixed_effects[1], mean_b, delta=1e-12)
        # the moment estimate: sample covariance of the lines minus the mean
        # of the common sampling covariance
        s_aa = sum((o[0] - mean_a) ** 2 for o in fit.ols) / 5
        self.assertAlmostEqual(
            fit.g_raw[0][0], s_aa - fit.ols_covariance[0][0][0], delta=1e-12
        )

    def test_limits_of_the_shrinkage(self) -> None:
        """``G = 0`` gives the pooled line, a huge ``G`` the own fits."""
        rng = random.Random(15014)
        histories, _ = make_histories(rng, 6)
        zero = fit_hierarchical_drift(
            histories, sigma2=TRUE_SIGMA**2, g=((0.0, 0.0), (0.0, 0.0))
        )
        ts = [t for h in histories for t in h.times]
        ys = [y for h in histories for y in h.deviations]
        tbar, ybar = sum(ts) / len(ts), sum(ys) / len(ys)
        slope = sum((t - tbar) * (y - ybar) for t, y in zip(ts, ys, strict=True)) / sum(
            (t - tbar) ** 2 for t in ts
        )
        self.assertAlmostEqual(zero.fixed_effects[1], slope, delta=1e-12)
        self.assertAlmostEqual(zero.fixed_effects[0], ybar - slope * tbar, delta=1e-12)
        for shrunk in zero.shrunk:
            self.assertAlmostEqual(shrunk[1], slope, delta=1e-12)
        big = fit_hierarchical_drift(
            histories, sigma2=TRUE_SIGMA**2, g=((1e8, 0.0), (0.0, 1e8))
        )
        for own, shrunk in zip(big.ols, big.shrunk, strict=True):
            self.assertAlmostEqual(shrunk[0], own[0], delta=1e-6)
            self.assertAlmostEqual(shrunk[1], own[1], delta=1e-6)

    def test_truncation_of_an_indefinite_moment_estimate(self) -> None:
        """Identical slopes give a negative raw slope variance that is projected."""
        # the pattern (1, -1, -1, 1) is orthogonal to (1, 1, 1, 1) and
        # (0, 1, 2, 3), so each own line is exactly a_i + 0.03 t and the
        # residual variance is 2 c^2
        ts = (0.0, 1.0, 2.0, 3.0)
        pattern = (1.0, -1.0, -1.0, 1.0)
        c = 0.1
        histories = [
            DriftHistory(
                ts,
                tuple(
                    0.1 * i + 0.03 * t + c * (-1) ** i * e
                    for t, e in zip(ts, pattern, strict=True)
                ),
            )
            for i in range(6)
        ]
        fit = fit_hierarchical_drift(histories)
        self.assertAlmostEqual(fit.sigma2, 2 * c * c, delta=1e-12)
        for own in fit.ols:
            self.assertAlmostEqual(own[1], 0.03, delta=1e-12)
        self.assertTrue(fit.truncated)
        # raw slope variance: 0 - sigma^2 / sum (t - tbar)^2 = -2c^2 / 5
        self.assertAlmostEqual(fit.g_raw[1][1], -2 * c * c / 5.0, delta=1e-12)
        det = fit.g[0][0] * fit.g[1][1] - fit.g[0][1] ** 2
        self.assertGreaterEqual(fit.g[0][0], 0.0)
        self.assertGreaterEqual(fit.g[1][1], 0.0)
        self.assertLess(
            abs(det), 1e-12 * fit.g[0][0] * max(fit.g[1][1], 1e-300) + 1e-18
        )
        # nearest semidefinite matrix: no random semidefinite matrix is closer
        raw = fit.g_raw

        def dist(h: tuple[tuple[float, float], tuple[float, float]]) -> float:
            """Return the squared Frobenius distance of ``h`` from the raw estimate.

            Args:
                h: A 2 by 2 matrix.

            Returns:
                ``sum (h - raw)^2``.

            References:
                [EQ-MEAS-TRC-021].

            """
            return sum((h[r][q] - raw[r][q]) ** 2 for r in range(2) for q in range(2))

        best = dist(fit.g)
        rng = random.Random(15015)
        for _ in range(4000):
            u, v = rng.gauss(0, 0.2), rng.gauss(0, 0.2)
            w, z = rng.gauss(0, 0.2), rng.gauss(0, 0.2)
            other = ((u * u + w * w, u * v + w * z), (u * v + w * z, v * v + z * z))
            self.assertGreaterEqual(dist(other), best - 1e-15)
        # the singular G is still handled by the dense marginal solution
        beta, _, shrunk = marginal_reference(histories, fit.sigma2, fit.g)
        self.assertAlmostEqual(fit.fixed_effects[1], beta[1], delta=1e-10)
        for i in range(6):
            self.assertAlmostEqual(fit.shrunk[i][0], shrunk[i][0], delta=1e-10)
            self.assertAlmostEqual(fit.shrunk[i][1], shrunk[i][1], delta=1e-10)

    def test_prediction_variances(self) -> None:
        """Predictive standard deviations follow the stated quadratic forms."""
        rng = random.Random(15016)
        histories, _ = make_histories(rng, 8)
        fit = fit_hierarchical_drift(histories)
        t0 = 10.0
        pred = fit.predict(2, t0)
        e = fit.error_covariance[2]
        var_line = e[0][0] + 2 * t0 * e[0][1] + t0 * t0 * e[1][1]
        self.assertAlmostEqual(pred.sd_line**2, var_line, delta=1e-15)
        self.assertAlmostEqual(pred.sd_reading**2, var_line + fit.sigma2, delta=1e-15)
        z = N01.inv_cdf(0.975)
        self.assertAlmostEqual(pred.upper - pred.mean, z * pred.sd_reading, delta=1e-12)
        new = fit.predict_new_instrument(t0)
        tot = [
            [fit.g[r][c] + fit.fixed_covariance[r][c] for c in range(2)]
            for r in range(2)
        ]
        var_new = tot[0][0] + 2 * t0 * tot[0][1] + t0 * t0 * tot[1][1]
        self.assertAlmostEqual(new.sd_line**2, var_new, delta=1e-14)
        self.assertGreater(new.sd_line, pred.sd_line)
        with self.assertRaises(ValueError):
            fit.predict(8, 1.0)

    def test_simulation_moment_estimates_and_shrinkage(self) -> None:
        """Seeded: the moments are unbiased and shrinkage lowers the error."""
        rng = random.Random(20261204)
        reps = 800
        m = 10
        sums = {"s2": 0.0, "g00": 0.0, "g01": 0.0, "g11": 0.0}
        sq = {"s2": 0.0, "g00": 0.0, "g01": 0.0, "g11": 0.0}
        gain = []
        cover = 0
        total = 0
        for _ in range(reps):
            histories, truths = make_histories(rng, m)
            fit = fit_hierarchical_drift(histories)
            vals = {
                "s2": fit.sigma2,
                "g00": fit.g_raw[0][0],
                "g01": fit.g_raw[0][1],
                "g11": fit.g_raw[1][1],
            }
            for key, v in vals.items():
                sums[key] += v
                sq[key] += v * v
            err_shrunk = err_own = 0.0
            for i, (a, b) in enumerate(truths):
                for t in (6.0, 12.0):
                    truth = a + b * t
                    err_shrunk += (fit.shrunk[i][0] + fit.shrunk[i][1] * t - truth) ** 2
                    err_own += (fit.ols[i][0] + fit.ols[i][1] * t - truth) ** 2
                pr = fit.predict(i, 12.0)
                future = a + b * 12.0 + rng.gauss(0.0, TRUE_SIGMA)
                cover += pr.lower <= future <= pr.upper
                total += 1
            gain.append(err_own - err_shrunk)
        want = {
            "s2": TRUE_SIGMA**2,
            "g00": TRUE_G[0][0],
            "g01": TRUE_G[0][1],
            "g11": TRUE_G[1][1],
        }
        for key, target in want.items():
            mean = sums[key] / reps
            var = sq[key] / reps - mean * mean
            se = math.sqrt(var / reps)
            self.assertLess(abs(mean - target), 4.0 * se, msg=f"{key} {mean} {se}")
        mean_gain = sum(gain) / reps
        se_gain = math.sqrt(sum((g - mean_gain) ** 2 for g in gain) / (reps - 1) / reps)
        self.assertGreater(mean_gain, 4.0 * se_gain, msg=f"{mean_gain} {se_gain}")
        share, se = mcse_share(cover, total)
        # plug-in components: coverage is near, not at, the nominal level
        self.assertGreater(share, 0.92, msg=f"{share} {se}")
        self.assertLess(share, 0.97, msg=f"{share} {se}")

    def test_refusals(self) -> None:
        """Too few instruments, one time per instrument and bad G are refused."""
        rng = random.Random(15017)
        histories, _ = make_histories(rng, 4)
        with self.assertRaises(ValueError):
            fit_hierarchical_drift(histories[:2])
        bad = [*histories[:3], DriftHistory((1.0, 1.0, 1.0), (0.1, 0.2, 0.3))]
        with self.assertRaises(ValueError):
            fit_hierarchical_drift(bad)
        with self.assertRaises(ValueError):
            fit_hierarchical_drift(histories, g=((1.0, 2.0), (2.0, 1.0)))
        with self.assertRaises(ValueError):
            fit_hierarchical_drift(histories, sigma2=-1.0)
        with self.assertRaises(ValueError):
            DriftHistory((1.0, 2.0), (0.1,))


# ---------------------------------------------------------------- Weibull


def weibull_sample(
    rng: random.Random, n: int, eta: float, beta: float, c_hi: float
) -> list[OotRecord]:
    """Simulate right-censored times to out-of-tolerance.

    Args:
        rng: Random generator.
        n: Number of instruments.
        eta: Scale.
        beta: Shape.
        c_hi: Largest censoring time (uniform on ``(0.2 c_hi, c_hi)``).

    Returns:
        The records.

    References:
        [EQ-MEAS-TRC-022].

    """
    records = []
    for _ in range(n):
        x = eta * (-math.log(1.0 - rng.random())) ** (1.0 / beta)
        c = rng.uniform(0.2 * c_hi, c_hi)
        records.append(OotRecord(min(x, c), x <= c))
    return records


class WeibullOotTests(unittest.TestCase):
    """Maximum-likelihood Weibull fit with right-censored records."""

    def setUp(self) -> None:
        """Create the common seeded data set.

        References:
            [EQ-MEAS-TRC-022]. No mathematical equation is evaluated.

        """
        self.records = weibull_sample(random.Random(15021), 120, 2.0, 1.8, 3.5)
        self.fit = fit_weibull_oot(self.records)

    def test_converged_and_counts(self) -> None:
        """The fit converges and counts events and censored records."""
        self.assertTrue(self.fit.converged)
        self.assertEqual(self.fit.n_events + self.fit.n_censored, len(self.records))
        self.assertEqual(
            self.fit.n_events, sum(1 for r in self.records if r.out_of_tolerance)
        )

    def test_score_vanishes_and_hessian_matches_differences(self) -> None:
        """Numerical score is 0 and the information equals second differences."""
        f = self.fit
        mu, rho = math.log(f.eta), math.log(f.beta)

        def ll(m: float, r: float) -> float:
            """Return the log-likelihood in ``(log eta, log beta)``.

            Args:
                m: ``log eta``.
                r: ``log beta``.

            Returns:
                The log-likelihood of the data set.

            References:
                [EQ-MEAS-TRC-022].

            """
            return weibull_loglikelihood(self.records, math.exp(m), math.exp(r))

        self.assertAlmostEqual(ll(mu, rho), f.loglik, delta=1e-10)
        h = 1e-4
        g_mu = (ll(mu + h, rho) - ll(mu - h, rho)) / (2 * h)
        g_rho = (ll(mu, rho + h) - ll(mu, rho - h)) / (2 * h)
        self.assertLess(abs(g_mu), 1e-6)
        self.assertLess(abs(g_rho), 1e-6)
        h2 = 1e-3
        h_mm = (ll(mu + h2, rho) - 2 * ll(mu, rho) + ll(mu - h2, rho)) / h2**2
        h_rr = (ll(mu, rho + h2) - 2 * ll(mu, rho) + ll(mu, rho - h2)) / h2**2
        h_mr = (
            ll(mu + h2, rho + h2)
            - ll(mu + h2, rho - h2)
            - ll(mu - h2, rho + h2)
            + ll(mu - h2, rho - h2)
        ) / (4 * h2 * h2)
        info = [[-h_mm, -h_mr], [-h_mr, -h_rr]]
        det = info[0][0] * info[1][1] - info[0][1] ** 2
        inv = [
            [info[1][1] / det, -info[0][1] / det],
            [-info[1][0] / det, info[0][0] / det],
        ]
        assert f.covariance is not None
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(f.covariance[i][j] / inv[i][j], 1.0, delta=2e-5)

    def test_brute_force_likelihood_grid(self) -> None:
        """No grid point beats the fit and a zoomed grid lands on it."""
        f = self.fit
        center = (f.eta, f.beta)
        half = (0.3, 0.3)
        best = (-math.inf, 0.0, 0.0)
        for _ in range(4):
            n = 41
            for i in range(n):
                for j in range(n):
                    eta = center[0] * math.exp(half[0] * (2 * i / (n - 1) - 1))
                    beta = center[1] * math.exp(half[1] * (2 * j / (n - 1) - 1))
                    val = weibull_loglikelihood(self.records, eta, beta)
                    self.assertLessEqual(val, f.loglik + 1e-12)
                    if val > best[0]:
                        best = (val, eta, beta)
            center = (best[1], best[2])
            half = (half[0] / 5.0, half[1] / 5.0)
        self.assertAlmostEqual(best[1] / f.eta, 1.0, delta=2e-4)
        self.assertAlmostEqual(best[2] / f.beta, 1.0, delta=2e-4)
        self.assertAlmostEqual(best[0], f.loglik, delta=1e-7)

    def test_profile_equations_without_and_with_censoring(self) -> None:
        """The scale satisfies ``eta^beta = sum t^beta / d`` and the shape equation."""
        f = self.fit
        ts = [r.time for r in self.records]
        d = f.n_events
        self.assertAlmostEqual(
            f.eta**f.beta / (sum(t**f.beta for t in ts) / d), 1.0, delta=1e-12
        )
        mean_ev = sum(math.log(r.time) for r in self.records if r.out_of_tolerance) / d
        weighted = sum(t**f.beta * math.log(t) for t in ts) / sum(t**f.beta for t in ts)
        self.assertAlmostEqual(1.0 / f.beta + mean_ev - weighted, 0.0, delta=1e-10)

    def test_exponential_special_case_closed_form(self) -> None:
        """Shape one: ``eta = total time / events`` maximizes the likelihood."""
        exp_fit = fit_exponential_oot(self.records)
        total = sum(r.time for r in self.records)
        self.assertAlmostEqual(exp_fit.eta, total / exp_fit.n_events, delta=1e-12)
        self.assertAlmostEqual(
            exp_fit.loglik,
            weibull_loglikelihood(self.records, exp_fit.eta, 1.0),
            delta=1e-10,
        )
        self.assertAlmostEqual(
            exp_fit.loglik,
            -exp_fit.n_events * math.log(exp_fit.eta) - exp_fit.n_events,
            delta=1e-10,
        )
        for scale in (0.9, 0.99, 1.01, 1.1):
            self.assertLess(
                weibull_loglikelihood(self.records, exp_fit.eta * scale, 1.0),
                exp_fit.loglik,
            )
        self.assertAlmostEqual(
            exp_fit.se_eta, exp_fit.eta / math.sqrt(exp_fit.n_events), delta=1e-12
        )
        self.assertLessEqual(exp_fit.loglik, self.fit.loglik)

    def test_all_events_closed_form(self) -> None:
        """Without censoring the fit solves the complete-sample equations."""
        rng = random.Random(15022)
        recs = [
            OotRecord(2.5 * (-math.log(1.0 - rng.random())) ** (1 / 2.2), True)
            for _ in range(60)
        ]
        f = fit_weibull_oot(recs)
        ts = [r.time for r in recs]
        self.assertAlmostEqual(
            f.eta**f.beta / (sum(t**f.beta for t in ts) / 60), 1.0, delta=1e-12
        )
        lm = sum(math.log(t) for t in ts) / 60
        w = sum(t**f.beta * math.log(t) for t in ts) / sum(t**f.beta for t in ts)
        self.assertAlmostEqual(1.0 / f.beta + lm - w, 0.0, delta=1e-10)

    def test_ignoring_the_censored_records_shortens_the_scale(self) -> None:
        """Dropping censored records biases the scale down (this data set)."""
        events_only = [r for r in self.records if r.out_of_tolerance]
        biased = fit_weibull_oot(events_only)
        self.assertLess(biased.eta, self.fit.eta)

    def test_interval_for_target_probability(self) -> None:
        """``S(T) = target`` at 1e-12, the cap, and the confidence limit."""
        f = self.fit
        for target in (0.5, 0.9, 0.95, 0.99):
            rec = weibull_interval(f, target)
            self.assertAlmostEqual(f.survival(rec.interval), target, delta=1e-12)
            self.assertFalse(rec.capped)
        point = weibull_interval(f, 0.9)
        lower = weibull_interval(f, 0.9, confidence=0.95)
        self.assertLess(lower.interval, point.interval)
        self.assertEqual(lower.lower_limit, lower.interval)
        self.assertGreater(f.survival(lower.interval), 0.9)
        looser = weibull_interval(f, 0.9, confidence=0.6)
        self.assertGreater(looser.interval, lower.interval)
        cap = 0.5 * point.interval
        capped = weibull_interval(f, 0.9, max_interval=cap)
        self.assertTrue(capped.capped)
        self.assertEqual(capped.interval, cap)
        # delta-method variance against a numerical gradient of log T
        assert f.covariance is not None
        mu, rho = math.log(f.eta), math.log(f.beta)

        def log_t(m: float, r: float) -> float:
            """Return ``log T`` for ``(log eta, log beta)``.

            Args:
                m: ``log eta``.
                r: ``log beta``.

            Returns:
                ``m + exp(-r) log(-log 0.9)``.

            References:
                [EQ-MEAS-TRC-023].

            """
            return m + math.exp(-r) * math.log(-math.log(0.9))

        h = 1e-6
        grad = (
            (log_t(mu + h, rho) - log_t(mu - h, rho)) / (2 * h),
            (log_t(mu, rho + h) - log_t(mu, rho - h)) / (2 * h),
        )
        var = sum(
            grad[i] * f.covariance[i][j] * grad[j] for i in range(2) for j in range(2)
        )
        want = math.exp(math.log(point.interval) - N01.inv_cdf(0.95) * math.sqrt(var))
        self.assertAlmostEqual(lower.interval / want, 1.0, delta=1e-8)

    def test_lower_limit_coverage_simulation(self) -> None:
        """Seeded: the lower limit of ``T_0.9`` covers its truth ~95 % of the time."""
        rng = random.Random(20261205)
        eta, beta, target = 2.0, 1.8, 0.9
        truth = eta * (-math.log(target)) ** (1.0 / beta)
        reps = 500
        hits = 0
        beta_hits = 0
        for _ in range(reps):
            fit = fit_weibull_oot(weibull_sample(rng, 250, eta, beta, 3.5))
            rec = weibull_interval(fit, target, confidence=0.95)
            hits += rec.interval <= truth
            assert fit.covariance is not None
            se = math.sqrt(fit.covariance[1][1])
            beta_hits += abs(math.log(fit.beta / beta)) <= 1.959964 * se
        for n_hit in (hits, beta_hits):
            share, se_share = mcse_share(n_hit, reps)
            nominal = 0.95
            self.assertLess(
                abs(share - nominal), 4.0 * se_share + 0.015, msg=f"{share} {se_share}"
            )

    def test_refusals(self) -> None:
        """Too few events, all events at the largest time and bad input fail."""
        with self.assertRaises(ValueError):
            fit_weibull_oot([OotRecord(1.0, True), OotRecord(2.0, False)])
        with self.assertRaises(ValueError):
            fit_weibull_oot([OotRecord(1.0, False)] * 3)
        with self.assertRaises(ValueError):
            fit_weibull_oot(
                [OotRecord(2.0, True), OotRecord(2.0, True), OotRecord(1.0, False)]
            )
        with self.assertRaises(ValueError):
            fit_weibull_oot([])
        with self.assertRaises(ValueError):
            OotRecord(0.0, True)
        with self.assertRaises(ValueError):
            fit_exponential_oot([OotRecord(1.0, False)])
        with self.assertRaises(ValueError):
            weibull_interval(self.fit, 1.0)
        with self.assertRaises(ValueError):
            weibull_interval(self.fit, 0.9, confidence=1.0)
        with self.assertRaises(ValueError):
            weibull_interval(self.fit, 0.9, max_interval=-1.0)


# --------------------------------------------------------------- cost rate


def simpson(f: object, a: float, b: float, n: int = 400) -> float:
    """Integrate with the composite Simpson rule.

    Args:
        f: Callable ``float -> float``.
        a: Lower limit.
        b: Upper limit.
        n: Even number of panels.

    Returns:
        The integral estimate.

    References:
        [EQ-NUM-SIMP-001]. Composite Simpson rule.

    """
    fn = f  # type: ignore[assignment]
    h = (b - a) / n
    total = fn(a) + fn(b)  # type: ignore[operator]
    for i in range(1, n):
        total += (4 if i % 2 else 2) * fn(a + i * h)  # type: ignore[operator]
    return total * h / 3.0


def brute_cost_rate(t: float, eta: float, beta: float, cost: CostModel) -> float:
    """Return ``C(T)`` from a numerical integral of the failure probability.

    Args:
        t: Interval.
        eta: Scale.
        beta: Shape.
        cost: Cost model.

    Returns:
        ``(c_cal + c_oot int_0^T F(s) ds) / T`` with Simpson quadrature.

    References:
        [EQ-MEAS-TRC-024].

    """
    # s = t v^3 removes the non-smooth start of F(s) ~ s^beta for beta < 1
    integral = simpson(
        lambda v: (1.0 - math.exp(-((t * v**3 / eta) ** beta))) * 3.0 * t * v * v,
        0.0,
        1.0,
    )
    return (cost.calibration_cost + cost.oot_cost_rate * integral) / t


class CostIntervalTests(unittest.TestCase):
    """Cost-based interval from the renewal-reward model."""

    CASES = (
        (2.0, 1.8, CostModel(1.0, 3.0)),
        (5.0, 0.8, CostModel(2.0, 1.0)),
        (1.0, 1.0, CostModel(0.3, 2.0)),
        (12.0, 3.5, CostModel(10.0, 4.0)),
    )

    def test_cost_rate_matches_numerical_integral(self) -> None:
        """The incomplete-gamma cost rate equals Simpson quadrature (1e-8)."""
        for eta, beta, cost in self.CASES:
            for frac in (0.1, 0.5, 1.0, 2.0):
                t = frac * eta
                got = weibull_cost_rate(t, eta, beta, cost)
                want = brute_cost_rate(t, eta, beta, cost)
                self.assertAlmostEqual(got / want, 1.0, delta=1e-8)

    def test_minimum_against_brute_force_search(self) -> None:
        """The exact minimizer equals a fine-grid and golden-section search."""
        for eta, beta, cost in self.CASES:
            res = cost_optimal_interval(eta, beta, cost)
            if not res.finite_minimum:
                continue
            lo, hi = 1e-3 * eta, 20.0 * eta
            grid = [lo * (hi / lo) ** (i / 600) for i in range(601)]
            costs = [brute_cost_rate(t, eta, beta, cost) for t in grid]
            k = min(range(len(grid)), key=costs.__getitem__)
            a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
            phi = (math.sqrt(5.0) - 1.0) / 2.0
            c, d = b - phi * (b - a), a + phi * (b - a)
            fc, fd = (
                brute_cost_rate(c, eta, beta, cost),
                brute_cost_rate(d, eta, beta, cost),
            )
            for _ in range(60):
                if fc < fd:
                    b, d, fd = d, c, fc
                    c = b - phi * (b - a)
                    fc = brute_cost_rate(c, eta, beta, cost)
                else:
                    a, c, fc = c, d, fd
                    d = a + phi * (b - a)
                    fd = brute_cost_rate(d, eta, beta, cost)
            found = 0.5 * (a + b)
            self.assertAlmostEqual(res.interval / found, 1.0, delta=1e-5)
            self.assertAlmostEqual(
                res.cost_rate,
                brute_cost_rate(res.interval, eta, beta, cost),
                delta=1e-8,
            )
            self.assertLessEqual(res.cost_rate, min(costs) + 1e-12)

    def test_minimum_cost_equals_oot_rate_times_failure_probability(self) -> None:
        """At ``T*`` the cost rate is ``c_oot F(T*)`` and the slope vanishes."""
        for eta, beta, cost in self.CASES:
            res = cost_optimal_interval(eta, beta, cost)
            if not res.finite_minimum:
                continue
            f_t = 1.0 - math.exp(-((res.interval / eta) ** beta))
            self.assertAlmostEqual(res.cost_rate, cost.oot_cost_rate * f_t, delta=1e-11)
            self.assertAlmostEqual(res.oot_probability, f_t, delta=1e-14)
            h = 1e-5 * res.interval
            slope = (
                weibull_cost_rate(res.interval + h, eta, beta, cost)
                - weibull_cost_rate(res.interval - h, eta, beta, cost)
            ) / (2 * h)
            self.assertLess(abs(slope), 1e-8)

    def test_exponential_case_equation(self) -> None:
        """Shape one: ``1 - exp(-x)(1 + x) = c_cal / (c_oot eta)``, ``x = T / eta``."""
        eta, cost = 4.0, CostModel(0.5, 2.0)
        res = cost_optimal_interval(eta, 1.0, cost)
        x = res.interval / eta
        r = cost.calibration_cost / (cost.oot_cost_rate * eta)
        self.assertAlmostEqual(1.0 - math.exp(-x) * (1.0 + x), r, delta=1e-12)
        lo, hi = 0.0, 50.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if 1.0 - math.exp(-mid) * (1.0 + mid) < r:
                lo = mid
            else:
                hi = mid
        self.assertAlmostEqual(x, 0.5 * (lo + hi), delta=1e-12)

    def test_no_finite_minimizer_and_policy_cap(self) -> None:
        """A dear calibration never pays; the cap binds when ``T*`` is longer."""
        eta, beta = 2.0, 1.8
        mean = eta * math.gamma(1.0 + 1.0 / beta)
        dear = CostModel(1.2 * mean, 1.0)
        res = cost_optimal_interval(eta, beta, dear)
        self.assertFalse(res.finite_minimum)
        self.assertTrue(math.isinf(res.interval))
        self.assertEqual(res.cost_rate, 1.0)
        previous = math.inf
        for t in (1.0, 2.0, 5.0, 20.0, 100.0):
            rate = weibull_cost_rate(t, eta, beta, dear)
            self.assertLess(rate, previous)
            previous = rate
        capped = cost_optimal_interval(eta, beta, dear, max_interval=7.0)
        self.assertEqual(capped.interval, 7.0)
        self.assertTrue(capped.capped)
        base = cost_optimal_interval(eta, beta, CostModel(1.0, 3.0))
        again = cost_optimal_interval(
            eta, beta, CostModel(1.0, 3.0), max_interval=0.5 * base.interval
        )
        self.assertEqual(again.interval, 0.5 * base.interval)
        self.assertTrue(again.capped)
        self.assertEqual(again.unconstrained, base.interval)
        self.assertGreater(again.cost_rate, base.cost_rate)

    def test_scale_invariance_and_monotonicity(self) -> None:
        """Scaling both costs keeps ``T*``; dearer calibration lengthens it."""
        eta, beta = 2.0, 1.8
        base = cost_optimal_interval(eta, beta, CostModel(1.0, 3.0))
        scaled = cost_optimal_interval(eta, beta, CostModel(7.0, 21.0))
        self.assertAlmostEqual(scaled.interval / base.interval, 1.0, delta=1e-12)
        self.assertAlmostEqual(scaled.cost_rate / base.cost_rate, 7.0, delta=1e-11)
        longer = cost_optimal_interval(eta, beta, CostModel(2.0, 3.0))
        self.assertGreater(longer.interval, base.interval)
        shorter = cost_optimal_interval(eta, beta, CostModel(1.0, 6.0))
        self.assertLess(shorter.interval, base.interval)

    def test_validation(self) -> None:
        """Non-positive inputs are refused."""
        with self.assertRaises(ValueError):
            CostModel(0.0, 1.0)
        with self.assertRaises(ValueError):
            CostModel(1.0, -1.0)
        with self.assertRaises(ValueError):
            cost_optimal_interval(-1.0, 1.0, CostModel(1.0, 1.0))
        with self.assertRaises(ValueError):
            cost_optimal_interval(1.0, 1.0, CostModel(1.0, 1.0), max_interval=0.0)
        with self.assertRaises(ValueError):
            weibull_cost_rate(0.0, 1.0, 1.0, CostModel(1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
