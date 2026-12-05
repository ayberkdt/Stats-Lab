"""Three-level and multivariate random-effects meta-analysis.

The roadmap catalogue has no fixture for this package and no source read
prints a value, so every oracle is an independent route named without the
``FX-`` prefix: the dense ``n x n`` (or ``kp x kp``) Gaussian likelihood and
generalized least squares solution computed here by Gaussian elimination,
central finite differences of that dense likelihood for the analytic scores,
dense grids and random perturbations around the fitted maxima, the closed
reduction to the two-level model of
:mod:`uncertis.measurement.comparison.meta_heterogeneity`, the exact expectation of the
moment statistic by dense matrices, and seeded simulation judged by its Monte
Carlo standard error.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    multivariate_between_moment,
    multivariate_gls,
    multivariate_log_likelihood,
    multivariate_meta,
    random_effects_log_likelihood,
    tau2_estimate,
    three_level_fit,
    three_level_gls,
    three_level_log_likelihood,
    three_level_score,
)
from uncertis.measurement.comparison.meta_multilevel import _moment_system

LOG2PI = math.log(2.0 * math.pi)


# ------------------------------------------------------------ dense reference


def gauss_solve(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Solve ``A X = B`` by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix as nested lists.
        b: Right-hand sides as nested lists (columns of ``B``).

    Returns:
        ``X`` as nested lists.

    References:
        [REF-GOLUB-VANLOAN-2013]. Plain elimination, written for this test.

    """
    n = len(a)
    m = [row[:] + rhs[:] for row, rhs in zip(a, b, strict=True)]
    width = len(m[0])
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for j in range(c, width):
                    m[r][j] -= f * m[c][j]
    return [[m[r][j] / m[r][r] for j in range(n, width)] for r in range(n)]


def log_det(a: list[list[float]]) -> float:
    """Return ``log det A`` of a positive-definite matrix by elimination.

    Args:
        a: Positive-definite matrix as nested lists.

    Returns:
        The sum of the logarithms of the pivots.

    References:
        [REF-GOLUB-VANLOAN-2013]. Plain elimination, written for this test.

    """
    n = len(a)
    m = [row[:] for row in a]
    total = 0.0
    for c in range(n):
        total += math.log(m[c][c])
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for j in range(c, n):
                m[r][j] -= f * m[c][j]
    return total


def dense_gaussian(
    y: list[float],
    v: dict[tuple[int, int], float],
    x: list[list[float]],
    restricted: bool,
) -> tuple[float, list[float], list[list[float]]]:
    """Return the dense log-likelihood, GLS mean and its covariance.

    Args:
        y: Stacked observations.
        v: Dense covariance given by entries ``(r, c) -> value``.
        x: Design matrix with one column per mean component.
        restricted: Whether the restricted criterion is returned.

    Returns:
        ``(criterion, beta, cov)``; the criterion has ``n log 2 pi`` for ML
        and none for the restricted form.

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the likelihoods).

    """
    n = len(y)
    p = len(x[0])
    vm = [[v.get((r, c), 0.0) for c in range(n)] for r in range(n)]
    vinv_x = gauss_solve(vm, x)
    vinv_y = gauss_solve(vm, [[a] for a in y])
    info = [
        [sum(x[r][i] * vinv_x[r][j] for r in range(n)) for j in range(p)]
        for i in range(p)
    ]
    rhs = [[sum(x[r][i] * vinv_y[r][0] for r in range(n))] for i in range(p)]
    beta = [row[0] for row in gauss_solve(info, rhs)]
    res = [y[r] - sum(x[r][j] * beta[j] for j in range(p)) for r in range(n)]
    vinv_res = gauss_solve(vm, [[a] for a in res])
    quad = sum(res[r] * vinv_res[r][0] for r in range(n))
    value = log_det(vm) + quad
    if restricted:
        value += log_det(info)
    else:
        value += n * LOG2PI
    cov = gauss_solve(
        info, [[1.0 if i == j else 0.0 for j in range(p)] for i in range(p)]
    )
    return -0.5 * value, beta, cov


def three_level_data(
    seed: int, k: int, tau_w: float, tau_b: float, mu: float = 0.3
) -> tuple[list[float], list[float], list[int]]:
    """Return one seeded three-level data set.

    Args:
        seed: Random seed.
        k: Number of studies.
        tau_w: Standard deviation of the estimate-level effect.
        tau_b: Standard deviation of the study-level effect.
        mu: True mean.

    Returns:
        ``(y, v, groups)``; studies have one to four estimates.

    References:
        [EQ-MEAS-INT-050]. Generation of test inputs, no expected value.

    """
    rng = random.Random(seed)
    y: list[float] = []
    v: list[float] = []
    g: list[int] = []
    for i in range(k):
        u = rng.gauss(0.0, tau_b)
        for _ in range(rng.randint(1, 4)):
            var = rng.uniform(0.02, 0.2)
            y.append(mu + u + rng.gauss(0.0, tau_w) + rng.gauss(0.0, math.sqrt(var)))
            v.append(var)
            g.append(i)
    if all(g.count(i) == 1 for i in range(k)):
        y.append(y[0])
        v.append(v[0])
        g.append(0)
    return y, v, g


def dense_three_level(
    y: list[float],
    v: list[float],
    g: list[int],
    tw: float,
    tb: float,
    restricted: bool,
) -> tuple[float, float, float]:
    """Return the dense criterion, mean and standard error of the model.

    Args:
        y: Estimates.
        v: Sampling variances.
        g: Study labels.
        tw: Within-study component.
        tb: Between-study component.
        restricted: Whether the restricted criterion is returned.

    Returns:
        ``(criterion, mu, se)`` from the full ``n x n`` covariance
        ``diag(v + tw) + tb [same study]``.

    References:
        [EQ-MEAS-INT-050]. Dense route for the check.

    """
    n = len(y)
    cov = {}
    for r in range(n):
        for c in range(n):
            val = (v[r] + tw if r == c else 0.0) + (tb if g[r] == g[c] else 0.0)
            cov[(r, c)] = val
    value, beta, c = dense_gaussian(y, cov, [[1.0] for _ in y], restricted)
    return value, beta[0], math.sqrt(c[0][0])


def close(a: float, b: float, rel: float = 1e-12, absolute: float = 0.0) -> bool:
    """Return whether two numbers agree to a relative tolerance.

    Args:
        a: First value.
        b: Second value.
        rel: Relative tolerance.
        absolute: Absolute floor.

    Returns:
        ``|a - b| <= rel max(|a|, |b|) + absolute``.

    References:
        No mathematical equation is evaluated.

    """
    return abs(a - b) <= rel * max(abs(a), abs(b)) + absolute


class ThreeLevelDense(unittest.TestCase):
    """The closed-form likelihood and scores against dense matrices."""

    def test_dense_likelihood_mean_and_se(self) -> None:
        """The O(n) criterion, mean and SE equal the dense n x n route (1e-12)."""
        y, v, g = three_level_data(11, 9, 0.3, 0.5)
        for tw, tb in [(0.0, 0.0), (0.0, 0.4), (0.15, 0.0), (0.2, 0.7), (1.5, 0.05)]:
            for restricted in (False, True):
                ref, mu, se = dense_three_level(y, v, g, tw, tb, restricted)
                got = three_level_log_likelihood(y, v, g, tw, tb, restricted=restricted)
                self.assertTrue(close(got, ref, 1e-12, 1e-13), (tw, tb, got, ref))
                m, s = three_level_gls(y, v, g, tw, tb)
                self.assertTrue(close(m, mu, 1e-12), (m, mu))
                self.assertTrue(close(s, se, 1e-12), (s, se))

    def test_score_against_finite_differences(self) -> None:
        """The analytic scores equal central differences of the dense value."""
        y, v, g = three_level_data(12, 8, 0.3, 0.5)
        h = 1e-5
        for restricted in (False, True):
            for tw, tb in [(0.1, 0.3), (0.4, 0.05), (0.02, 0.9)]:

                def dense(a: float, b: float, r: bool = restricted) -> float:
                    """Return the dense criterion.

                    References:
                        [EQ-MEAS-INT-050].

                    """
                    return dense_three_level(y, v, g, a, b, r)[0]

                fw = (dense(tw + h, tb) - dense(tw - h, tb)) / (2 * h)
                fb = (dense(tw, tb + h) - dense(tw, tb - h)) / (2 * h)
                sw, sb = three_level_score(y, v, g, tw, tb, restricted=restricted)
                self.assertTrue(close(sw, fw, 1e-6, 1e-8), (sw, fw))
                self.assertTrue(close(sb, fb, 1e-6, 1e-8), (sb, fb))


class ThreeLevelFit(unittest.TestCase):
    """Estimation by maximization, checked on grids and perturbations."""

    def check_maximum(self, seed: int, method: str) -> tuple[float, float]:
        """Compare a fit with a dense grid and with random perturbations.

        Args:
            seed: Data seed.
            method: ``"ML"`` or ``"REML"``.

        Returns:
            The fitted ``(tau_w^2, tau_b^2)``.

        References:
            [EQ-MEAS-INT-050].

        """
        y, v, g = three_level_data(seed, 8, 0.3, 0.5)
        restricted = method == "REML"
        fit = three_level_fit(y, v, g, method=method)  # type: ignore[arg-type]
        ref = dense_three_level(y, v, g, fit.tau_within2, fit.tau_between2, restricted)[
            0
        ]
        self.assertTrue(close(fit.log_likelihood, ref, 1e-12, 1e-12))
        top = 2.0 * max(fit.tau_within2, fit.tau_between2, 0.3)
        grid = [top * i / 13.0 for i in range(14)]
        best = max(
            dense_three_level(y, v, g, a, b, restricted)[0] for a in grid for b in grid
        )
        self.assertGreaterEqual(ref, best - 1e-12)
        rng = random.Random(seed)
        for _ in range(60):
            a = max(0.0, fit.tau_within2 + rng.gauss(0.0, 0.02))
            b = max(0.0, fit.tau_between2 + rng.gauss(0.0, 0.02))
            self.assertGreaterEqual(
                ref, dense_three_level(y, v, g, a, b, restricted)[0] - 1e-11
            )
        # stationarity: score zero, or negative on a boundary component
        sw, sb = three_level_score(
            y, v, g, fit.tau_within2, fit.tau_between2, restricted=restricted
        )
        for comp, score in ((fit.tau_within2, sw), (fit.tau_between2, sb)):
            if comp > 1e-9:
                self.assertLess(abs(score), 1e-7)
            else:
                self.assertLessEqual(score, 1e-9)
        return fit.tau_within2, fit.tau_between2

    def test_ml_and_reml_maxima_against_dense_grid(self) -> None:
        """ML and REML fits are dense-grid maxima on two seeded data sets."""
        for seed in (21, 22):
            for method in ("ML", "REML"):
                self.check_maximum(seed, method)

    def test_boundary_within_component(self) -> None:
        """Equal estimates in a study give tau_w^2 = 0, the fixed-zero fit."""
        rng = random.Random(5)
        y, v, g = [], [], []
        for i in range(8):
            u = rng.gauss(0.0, 0.6)
            for _ in range(3):
                var = rng.uniform(0.05, 0.1)
                y.append(u + rng.gauss(0.0, math.sqrt(var)) * 0.01)
                v.append(var)
                g.append(i)
        fit = three_level_fit(y, v, g, method="REML")
        self.assertEqual(fit.tau_within2, 0.0)
        fixed = three_level_fit(y, v, g, method="REML", fix_within2=0.0)
        self.assertTrue(close(fit.mean, fixed.mean, 1e-12))
        self.assertTrue(close(fit.tau_between2, fixed.tau_between2, 1e-12))

    def test_two_level_when_within_component_is_zero(self) -> None:
        """tau_w^2 = 0 is the two-level model of the study summaries (1e-12).

        With ``s_i = sum 1/v_ij`` and ``ybar_i`` the precision-weighted study
        mean, the three-level criterion differs from the two-level one of
        ``(ybar_i, 1/s_i)`` by a constant that does not depend on ``mu`` or
        ``tau_b^2``; the estimates of ``tau_b^2`` and ``mu`` coincide.
        """
        y, v, g = three_level_data(31, 9, 0.3, 0.5)
        studies = sorted(set(g))
        ybar, vbar, const = [], [], 0.0
        for i in studies:
            ys = [a for a, s in zip(y, g, strict=True) if s == i]
            vs = [a for a, s in zip(v, g, strict=True) if s == i]
            s_i = sum(1.0 / a for a in vs)
            m_i = sum(a / b for a, b in zip(ys, vs, strict=True)) / s_i
            ybar.append(m_i)
            vbar.append(1.0 / s_i)
            r_i = sum((a - m_i) ** 2 / b for a, b in zip(ys, vs, strict=True))
            const += -0.5 * (
                (len(ys) - 1) * LOG2PI
                + sum(math.log(b) for b in vs)
                + math.log(s_i)
                + r_i
            )
        for tb in (0.0, 0.2, 0.9):
            three = three_level_log_likelihood(y, v, g, 0.0, tb)
            two = random_effects_log_likelihood(ybar, vbar, tb)
            self.assertTrue(close(three - two, const, 1e-12), (tb, three - two))
        for method in ("ML", "REML"):
            fit = three_level_fit(y, v, g, method=method, fix_within2=0.0)  # type: ignore[arg-type]
            ref = tau2_estimate(ybar, vbar, method=method)  # type: ignore[arg-type]
            self.assertTrue(close(fit.tau_between2, ref.tau2, 1e-9, 1e-12))
            self.assertTrue(close(fit.mean, ref.mean, 1e-9))

    def test_one_estimate_per_study_depends_on_the_sum(self) -> None:
        """With one estimate per study only tau_w^2 + tau_b^2 matters."""
        rng = random.Random(41)
        y = [rng.gauss(0.2, 0.7) for _ in range(9)]
        v = [rng.uniform(0.05, 0.3) for _ in range(9)]
        g = list(range(9))
        for method in (False, True):
            ref = random_effects_log_likelihood(y, v, 0.5, restricted=method)
            for tw, tb in ((0.5, 0.0), (0.2, 0.3), (0.0, 0.5)):
                got = three_level_log_likelihood(y, v, g, tw, tb, restricted=method)
                self.assertTrue(close(got, ref, 1e-12), (tw, tb))
        with self.assertRaises(ValueError):
            three_level_fit(y, v, g)

    def test_invalid_inputs(self) -> None:
        """Bad shapes, variances, components and options are refused."""
        y, v, g = three_level_data(51, 5, 0.3, 0.5)
        with self.assertRaises(ValueError):
            three_level_fit(y, v[:-1], g)
        with self.assertRaises(ValueError):
            three_level_fit(y, [0.0] + v[1:], g)
        with self.assertRaises(ValueError):
            three_level_fit(y, v, [0] * len(y))
        with self.assertRaises(ValueError):
            three_level_fit(y, v, g, method="HE")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            three_level_fit(y, v, g, fix_within2=-1.0)
        with self.assertRaises(ValueError):
            three_level_fit(y, v, g, level=1.0)
        with self.assertRaises(ValueError):
            three_level_log_likelihood(y, v, g, -0.1, 0.1)
        self.assertEqual(three_level_fit(y, v, g, level=0.9).level, 0.9)

    def test_simulated_bias_and_coverage(self) -> None:
        """Seeded bias and coverage of the pooled mean, judged by the MCSE.

        With the true components the Wald pivot is exact, so bias is zero and
        coverage 0.95 within a few MCSE (2000 replications). With estimated
        REML components 60 replications are run and the coverage is only
        required to be plausible, not nominal; the numbers are the evidence.
        """
        z = 1.959963984540054
        mu0, tw0, tb0 = 0.3, 0.3, 0.5
        reps = 2000
        err, hits = [], 0
        for r in range(reps):
            y, v, g = three_level_data(1000 + r, 12, tw0, tb0, mu0)
            m, s = three_level_gls(y, v, g, tw0**2, tb0**2)
            err.append(m - mu0)
            hits += abs(m - mu0) <= z * s
        mean = sum(err) / reps
        mcse = math.sqrt(sum((e - mean) ** 2 for e in err) / (reps - 1) / reps)
        self.assertLess(abs(mean), 4.0 * mcse)
        cover = hits / reps
        cmcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(cover - 0.95), 4.0 * cmcse)
        reps2 = 60
        err2, hits2 = [], 0
        for r in range(reps2):
            y, v, g = three_level_data(5000 + r, 12, tw0, tb0, mu0)
            fit = three_level_fit(y, v, g, method="REML")
            err2.append(fit.mean - mu0)
            hits2 += fit.interval[0] <= mu0 <= fit.interval[1]
        mean2 = sum(err2) / reps2
        mcse2 = math.sqrt(sum((e - mean2) ** 2 for e in err2) / (reps2 - 1) / reps2)
        self.assertLess(abs(mean2), 4.0 * mcse2)
        cover2 = hits2 / reps2
        self.assertGreater(cover2, 0.8)
        self.assertLessEqual(cover2, 1.0)


# ------------------------------------------------------------- several outcomes


def mv_data(
    seed: int, k: int, p: int, t: list[list[float]]
) -> tuple[list[list[float]], list[list[list[float]]]]:
    """Return seeded effect vectors and within-study matrices.

    Args:
        seed: Random seed.
        k: Number of studies.
        p: Number of effects.
        t: True between-study covariance (positive semidefinite).

    Returns:
        ``(y, S)``; the within matrices have correlations about 0.3.

    References:
        [EQ-MEAS-INT-051]. Generation of test inputs, no expected value.

    """
    rng = random.Random(seed)
    low = chol(t)
    ys, ss = [], []
    for _ in range(k):
        sd = [rng.uniform(0.2, 0.45) for _ in range(p)]
        s = [
            [(sd[a] ** 2 if a == b else 0.3 * sd[a] * sd[b]) for b in range(p)]
            for a in range(p)
        ]
        ls = chol(s)
        zb = [rng.gauss(0.0, 1.0) for _ in range(p)]
        zw = [rng.gauss(0.0, 1.0) for _ in range(p)]
        y = [
            (a + 1.0)
            + sum(low[a][b] * zb[b] for b in range(p))
            + sum(ls[a][b] * zw[b] for b in range(p))
            for a in range(p)
        ]
        ys.append(y)
        ss.append(s)
    return ys, ss


def chol(a: list[list[float]]) -> list[list[float]]:
    """Return a lower factor of a positive semidefinite matrix.

    Args:
        a: Symmetric positive-semidefinite matrix.

    Returns:
        ``L`` with ``L L' = A`` (zero pivots give zero columns).

    References:
        [REF-GOLUB-VANLOAN-2013]. Plain Cholesky, written for this test.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][m] * low[j][m] for m in range(j))
            if i == j:
                low[i][j] = math.sqrt(max(s, 0.0))
            else:
                low[i][j] = s / low[j][j] if low[j][j] > 0.0 else 0.0
    return low


def dense_mv(
    y: list[list[float]],
    s: list[list[list[float]]],
    t: list[list[float]],
    restricted: bool,
) -> tuple[float, list[float], list[list[float]]]:
    """Return the dense ``kp x kp`` criterion, GLS mean and covariance.

    Args:
        y: Effect vectors.
        s: Within-study matrices.
        t: Between-study matrix.
        restricted: Whether the restricted criterion is returned.

    Returns:
        ``(criterion, mu, cov)`` from the block-diagonal covariance and the
        stacked identity design.

    References:
        [EQ-MEAS-INT-051]. Dense route for the check.

    """
    k, p = len(y), len(y[0])
    flat = [a for row in y for a in row]
    cov = {}
    for i in range(k):
        for a in range(p):
            for b in range(p):
                cov[(i * p + a, i * p + b)] = s[i][a][b] + t[a][b]
    x = [[1.0 if a == c else 0.0 for c in range(p)] for _ in range(k) for a in range(p)]
    return dense_gaussian(flat, cov, x, restricted)


T_TRUE = [[0.3, 0.12, 0.05], [0.12, 0.2, -0.04], [0.05, -0.04, 0.15]]


class MultivariateDense(unittest.TestCase):
    """GLS, likelihood and the moment map against dense matrices."""

    def test_gls_and_likelihood_against_dense(self) -> None:
        """Block GLS and likelihood equal the dense kp x kp route (1e-10)."""
        y, s = mv_data(61, 6, 3, T_TRUE)
        for t in (
            T_TRUE,
            [[0.0] * 3 for _ in range(3)],
            [[0.2, 0, 0], [0, 0, 0], [0, 0, 0.1]],
        ):
            mu, cov = multivariate_gls(y, s, t)
            _v, beta, dcov = dense_mv(y, s, t, False)
            for a in range(3):
                self.assertTrue(close(mu[a], beta[a], 1e-10), (a, mu[a], beta[a]))
                for b in range(3):
                    self.assertTrue(close(cov[a][b], dcov[a][b], 1e-10, 1e-13))
            for restricted in (False, True):
                got = multivariate_log_likelihood(y, s, t, restricted=restricted)
                ref = dense_mv(y, s, t, restricted)[0]
                self.assertTrue(close(got, ref, 1e-10, 1e-12), (restricted, got, ref))

    def test_zero_correlations_equal_univariate_analyses(self) -> None:
        """Diagonal S_i and T: GLS and likelihood separate by outcome (1e-12)."""
        rng = random.Random(71)
        k, p = 8, 3
        y = [[rng.gauss(a, 0.6) for a in range(p)] for _ in range(k)]
        var = [[rng.uniform(0.05, 0.3) for _ in range(p)] for _ in range(k)]
        s = [
            [[var[i][a] if a == b else 0.0 for b in range(p)] for a in range(p)]
            for i in range(k)
        ]
        tau = [0.2, 0.0, 0.5]
        t = [[tau[a] if a == b else 0.0 for b in range(p)] for a in range(p)]
        mu, cov = multivariate_gls(y, s, t)
        for restricted in (False, True):
            total = 0.0
            for a in range(p):
                ya = [row[a] for row in y]
                va = [row[a] for row in var]
                w = [1.0 / (x + tau[a]) for x in va]
                ref_mu = sum(wi * yi for wi, yi in zip(w, ya, strict=True)) / sum(w)
                if not restricted:
                    self.assertTrue(close(mu[a], ref_mu, 1e-12))
                    self.assertTrue(close(cov[a][a], 1.0 / sum(w), 1e-12))
                total += random_effects_log_likelihood(
                    ya, va, tau[a], restricted=restricted
                )
            got = multivariate_log_likelihood(y, s, t, restricted=restricted)
            self.assertTrue(close(got, total, 1e-11), (restricted, got, total))
        # diagonal structure: the ML and REML fits are the univariate fits
        for method in ("ML", "REML"):
            fit = multivariate_meta(y, s, method=method, structure="diagonal")  # type: ignore[arg-type]
            for a in range(p):
                ya = [row[a] for row in y]
                va = [row[a] for row in var]
                ref = tau2_estimate(ya, va, method=method)  # type: ignore[arg-type]
                self.assertTrue(
                    close(fit.between[a][a], ref.tau2, 1e-5, 1e-8), (a, method)
                )
                self.assertTrue(close(fit.mean[a], ref.mean, 1e-6))

    def test_single_outcome_equals_random_effects_model(self) -> None:
        """One outcome: ML, REML and the moment estimate equal the scalar fit."""
        rng = random.Random(72)
        y = [[rng.gauss(0.0, 0.7)] for _ in range(11)]
        var = [rng.uniform(0.05, 0.4) for _ in range(11)]
        s = [[[x]] for x in var]
        ya = [r[0] for r in y]
        for method in ("ML", "REML"):
            fit = multivariate_meta(y, s, method=method)  # type: ignore[arg-type]
            ref = tau2_estimate(ya, var, method=method)  # type: ignore[arg-type]
            self.assertTrue(close(fit.between[0][0], ref.tau2, 1e-5, 1e-8))
            self.assertTrue(close(fit.mean[0], ref.mean, 1e-6))
            self.assertTrue(close(fit.standard_errors[0], ref.mean_se, 1e-5))
        # moment equation, p = 1, closed form recomputed here
        w = [1.0 / x for x in var]
        sw = sum(w)
        mu = sum(a * b for a, b in zip(w, ya, strict=True)) / sw
        z = sum((a - mu) ** 2 for a in ya)
        k = len(ya)
        coef = k - 2.0 + k * sum(a * a for a in w) / sw**2
        # sum_ij P_ij^2 v_j written out term by term
        e0 = sum(
            ((1.0 if i == j else 0.0) - w[j] / sw) ** 2 * var[j]
            for i in range(k)
            for j in range(k)
        )
        raw = multivariate_between_moment(y, s, truncate=False)
        self.assertTrue(
            close(raw[0][0], (z - e0) / coef, 1e-12), (raw, (z - e0) / coef)
        )

    def test_moment_map_recovers_t_from_exact_expectation(self) -> None:
        """Feeding E[Z] (dense P C P') to the linear map returns T (1e-10)."""
        k, p = 7, 3
        y, s = mv_data(81, k, p, T_TRUE)
        big, w, e0 = _moment_system([tuple(tuple(r) for r in m) for m in s], p)
        # dense expectation of Z = sum r_i r_i' for covariance blockdiag(S + T)
        a = [[sum(w[i][r][c] for i in range(k)) for c in range(p)] for r in range(p)]
        ainv = gauss_solve(
            a, [[1.0 if i == j else 0.0 for j in range(p)] for i in range(p)]
        )
        n = k * p
        pm = [[0.0] * n for _ in range(n)]
        for i in range(k):
            for j in range(k):
                for r in range(p):
                    for c in range(p):
                        h = sum(ainv[r][m] * w[j][m][c] for m in range(p))
                        pm[i * p + r][j * p + c] = (
                            1.0 if i == j and r == c else 0.0
                        ) - h
        cm = [[0.0] * n for _ in range(n)]
        for i in range(k):
            for r in range(p):
                for c in range(p):
                    cm[i * p + r][i * p + c] = s[i][r][c] + T_TRUE[r][c]
        pc = [
            [sum(pm[r][m] * cm[m][c] for m in range(n)) for c in range(n)]
            for r in range(n)
        ]
        pcp = [
            [sum(pc[r][m] * pm[c][m] for m in range(n)) for c in range(n)]
            for r in range(n)
        ]
        ez = [
            [sum(pcp[i * p + r][i * p + c] for i in range(k)) for c in range(p)]
            for r in range(p)
        ]
        rhs = [ez[r][c] - e0[r][c] for r in range(p) for c in range(p)]
        sol = gauss_solve([list(r) for r in big], [[x] for x in rhs])
        for r in range(p):
            for c in range(p):
                self.assertAlmostEqual(sol[r * p + c][0], T_TRUE[r][c], delta=1e-10)

    def test_moment_estimate_is_unbiased_before_truncation(self) -> None:
        """Mean of the untruncated estimate over 1000 draws is T within 4 MCSE."""
        reps, k, p = 1000, 8, 2
        t = [[0.3, 0.12], [0.12, 0.2]]
        acc = [[[] for _ in range(p)] for _ in range(p)]
        for r in range(reps):
            y, s = mv_data(9000 + r, k, p, t)
            est = multivariate_between_moment(y, s, truncate=False)
            for a in range(p):
                for b in range(p):
                    acc[a][b].append(est[a][b])
        for a in range(p):
            for b in range(p):
                xs = acc[a][b]
                m = sum(xs) / reps
                mcse = math.sqrt(sum((x - m) ** 2 for x in xs) / (reps - 1) / reps)
                self.assertLess(abs(m - t[a][b]), 4.0 * mcse, (a, b, m, mcse))

    def test_truncation_gives_semidefinite_matrix(self) -> None:
        """The truncated estimate is positive semidefinite and keeps PSD input."""
        y, s = mv_data(82, 5, 3, [[0.0] * 3 for _ in range(3)])
        est = multivariate_between_moment(y, s)
        low = chol([list(r) for r in est])
        back = [
            [sum(low[a][m] * low[b][m] for m in range(3)) for b in range(3)]
            for a in range(3)
        ]
        for a in range(3):
            for b in range(3):
                self.assertAlmostEqual(back[a][b], est[a][b], delta=1e-9)

    def test_ml_reml_maxima_against_grid_and_perturbations(self) -> None:
        """Fitted ML and REML (p = 2) are maxima of the dense criterion."""
        y, s = mv_data(91, 9, 2, [[0.3, 0.12], [0.12, 0.2]])
        for restricted in (False, True):
            method = "REML" if restricted else "ML"
            fit = multivariate_meta(y, s, method=method)  # type: ignore[arg-type]
            ref = dense_mv(y, s, [list(r) for r in fit.between], restricted)[0]
            self.assertTrue(close(fit.log_likelihood, ref, 1e-10, 1e-10))
            best = -math.inf
            for a in range(8):
                for b in range(8):
                    for c in range(-3, 4):
                        t11, t22 = 0.1 * a, 0.1 * b
                        t12 = c / 3.5 * math.sqrt(t11 * t22)
                        v = dense_mv(y, s, [[t11, t12], [t12, t22]], restricted)[0]
                        best = max(best, v)
            self.assertGreaterEqual(ref, best - 1e-12)
            rng = random.Random(3)
            low = chol([list(r) for r in fit.between])
            for _ in range(60):
                l2 = [
                    [
                        x + rng.gauss(0.0, 0.01) if x or i == j else x
                        for j, x in enumerate(r)
                    ]
                    for i, r in enumerate(low)
                ]
                t = [
                    [sum(l2[a][m] * l2[b][m] for m in range(2)) for b in range(2)]
                    for a in range(2)
                ]
                self.assertGreaterEqual(ref, dense_mv(y, s, t, restricted)[0] - 1e-9)

    def test_invalid_inputs(self) -> None:
        """Bad shapes, indefinite matrices and options are refused."""
        y, s = mv_data(92, 5, 2, [[0.3, 0.1], [0.1, 0.2]])
        with self.assertRaises(ValueError):
            multivariate_meta(y[:1], s[:1])
        with self.assertRaises(ValueError):
            multivariate_meta(y, s[:-1])
        with self.assertRaises(ValueError):
            multivariate_meta(y, [[[1.0, 2.0], [2.0, 1.0]]] * 5)
        with self.assertRaises(ValueError):
            multivariate_meta(y, s, method="DL")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            multivariate_meta(y, s, structure="ar1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            multivariate_gls(y, s, [[1.0, 2.0], [2.0, 1.0]])
        with self.assertRaises(ValueError):
            multivariate_gls(y, s, [[1.0, 0.0]])
        self.assertEqual(multivariate_meta(y, s, method="MM").method, "MM")

    def test_simulated_bias_and_coverage(self) -> None:
        """Seeded bias and coverage of the pooled mean, judged by the MCSE.

        With the true ``T`` the Wald pivot is exact (1200 replications, both
        components); with REML-estimated ``T`` (12 replications) coverage is
        only required to be plausible.
        """
        z = 1.959963984540054
        t = [[0.3, 0.12], [0.12, 0.2]]
        reps, k, p = 1200, 8, 2
        err = [[] for _ in range(p)]
        hits = [0] * p
        for r in range(reps):
            y, s = mv_data(20000 + r, k, p, t)
            mu, cov = multivariate_gls(y, s, t)
            for a in range(p):
                err[a].append(mu[a] - (a + 1.0))
                hits[a] += abs(mu[a] - (a + 1.0)) <= z * math.sqrt(cov[a][a])
        for a in range(p):
            m = sum(err[a]) / reps
            mcse = math.sqrt(sum((e - m) ** 2 for e in err[a]) / (reps - 1) / reps)
            self.assertLess(abs(m), 4.0 * mcse)
            self.assertLess(
                abs(hits[a] / reps - 0.95), 4.0 * math.sqrt(0.95 * 0.05 / reps)
            )
        reps2 = 12
        hits2 = [0] * p
        err2 = [[] for _ in range(p)]
        for r in range(reps2):
            y, s = mv_data(40000 + r, k, p, t)
            fit = multivariate_meta(y, s, method="REML")
            for a in range(p):
                err2[a].append(fit.mean[a] - (a + 1.0))
                lo, hi = fit.intervals[a]
                hits2[a] += lo <= a + 1.0 <= hi
        for a in range(p):
            m = sum(err2[a]) / reps2
            mcse = math.sqrt(sum((e - m) ** 2 for e in err2[a]) / (reps2 - 1) / reps2)
            self.assertLess(abs(m), 4.0 * mcse)
            self.assertGreater(hits2[a] / reps2, 0.6)


if __name__ == "__main__":
    unittest.main()
