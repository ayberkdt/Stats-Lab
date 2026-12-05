"""Tests for functional principal components and concurrent regression bands.

No roadmap fixture covers this package and no source read prints either
procedure, so the oracles are independent routes written in this file, named
without the ``FX-`` prefix:

- PCA-DENSE: the eigen equation ``C W phi = lambda phi``, the weighted
  orthonormality, the dual ``n x n`` Gram matrix whose nonzero eigenvalues
  are the same, the scores and the total variance by dense loops;
- PCA-SIGN: invariance to the order of the curves and to the sign of the
  data, and the stated sign convention;
- PCA-RANK: curves of known rank are reconstructed exactly and the
  eigenvalues equal those of the sample covariance of the known scores;
- PCA-TRUNC: the mean squared truncation error equals the discarded
  eigenvalues;
- PCA-KL: seeded convergence of the estimated eigenvalue and eigenfunction
  for a cosine Karhunen-Loeve process;
- CONC-DENSE: coefficient curves and standard errors against an exact
  rational solution of the normal equations;
- CONC-ONE: an intercept-only model equals ``simultaneous_mean_band``;
- CONC-REPLAY: the constants recomputed by refitting every bootstrap draw
  with dense loops from the same seeded draws;
- CONC-ONEPOINT and CONC-ORTHO: the Gaussian maximum against the normal
  quantile for one grid point and against ``Phi^-1((1 + sqrt(level)) / 2)``
  for two coefficients with zero correlation;
- CONC-INVARIANCE: invariance to duplicated grid points, to an affine map of
  the response and to a rescaling of a covariate;
- CONC-COVER: seeded whole-curve coverage within MCSE.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement import (
    concurrent_functional_band,
    functional_pca,
    simultaneous_mean_band,
)
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.stats.distributions import Normal

_NORMAL = Normal(0.0, 1.0)


def _close(a: float, b: float, rel: float = 1e-12, floor: float = 0.0) -> bool:
    """Return whether two numbers agree to a relative tolerance."""
    return abs(a - b) <= rel * max(abs(a), abs(b), floor)


def _weights(grid: list[float]) -> list[float]:
    """Return trapezoid weights written independently of the module."""
    m = len(grid)
    w = [0.0] * m
    for j in range(m - 1):
        h = grid[j + 1] - grid[j]
        w[j] += 0.5 * h
        w[j + 1] += 0.5 * h
    return w


def _rational_solve(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Solve a linear system exactly by Gauss-Jordan elimination."""
    n = len(a)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = next(r for r in range(c, n) if aug[r][c] != 0)
        aug[c], aug[piv] = aug[piv], aug[c]
        aug[c] = [v / aug[c][c] for v in aug[c]]
        for r in range(n):
            if r != c and aug[r][c] != 0:
                f = aug[r][c]
                aug[r] = [v - f * u for v, u in zip(aug[r], aug[c], strict=True)]
    return [aug[i][n] for i in range(n)]


def _smooth_curves(
    rng: random.Random, n: int, m: int, scale: float = 1.0
) -> list[list[float]]:
    """Return correlated curves: a random walk plus a random level."""
    out = []
    for _ in range(n):
        level = rng.gauss(0.0, scale)
        walk = 0.0
        row = []
        for _ in range(m):
            walk += rng.gauss(0.0, 0.5 * scale)
            row.append(level + walk)
        out.append(row)
    return out


class TestFunctionalPCA(unittest.TestCase):
    """PCA-DENSE, PCA-SIGN, PCA-RANK, PCA-TRUNC and PCA-KL."""

    def setUp(self) -> None:
        """Build a data set with an unequally spaced grid."""
        rng = random.Random(11)
        self.grid = [0.0, 0.1, 0.25, 0.4, 0.5, 0.7, 0.8, 1.0]
        self.curves = _smooth_curves(rng, 14, len(self.grid))
        self.fit = functional_pca(self.curves, grid=self.grid)

    def test_pca_dense_eigen_equation_and_orthonormality(self) -> None:
        """PCA-DENSE: C W phi = lambda phi, <phi_k, phi_l> = delta_kl."""
        n, m = len(self.curves), len(self.grid)
        w = _weights(self.grid)
        mean = [sum(r[j] for r in self.curves) / n for j in range(m)]
        cov = [
            [
                sum((r[j] - mean[j]) * (r[k] - mean[k]) for r in self.curves) / (n - 1)
                for k in range(m)
            ]
            for j in range(m)
        ]
        self.assertTrue(
            all(_close(a, b) for a, b in zip(w, self.fit.weights, strict=True))
        )
        for lam, phi in zip(self.fit.eigenvalues, self.fit.components, strict=True):
            for j in range(m):
                lhs = sum(cov[j][k] * w[k] * phi[k] for k in range(m))
                self.assertAlmostEqual(
                    lhs, lam * phi[j], delta=1e-9 * self.fit.eigenvalues[0]
                )
        for a, pa in enumerate(self.fit.components):
            for b, pb in enumerate(self.fit.components):
                inner = sum(w[j] * pa[j] * pb[j] for j in range(m))
                self.assertAlmostEqual(inner, 1.0 if a == b else 0.0, delta=1e-10)
        total = sum(w[j] * cov[j][j] for j in range(m))
        self.assertTrue(_close(total, self.fit.total_variance, 1e-12))
        self.assertTrue(_close(sum(self.fit.eigenvalues), total, 1e-10))
        self.assertTrue(_close(sum(self.fit.fractions), 1.0, 1e-10))

    def test_pca_dense_dual_gram_eigenvalues_and_scores(self) -> None:
        """PCA-DENSE: the n x n dual matrix has the same nonzero eigenvalues."""
        n, m = len(self.curves), len(self.grid)
        w = _weights(self.grid)
        mean = [sum(r[j] for r in self.curves) / n for j in range(m)]
        cen = [[r[j] - mean[j] for j in range(m)] for r in self.curves]
        gram = tuple(
            tuple(
                sum(w[j] * cen[a][j] * cen[b][j] for j in range(m)) / (n - 1)
                for b in range(n)
            )
            for a in range(n)
        )
        dual, _ = symmetric_eigen(gram)
        top = sorted(dual, reverse=True)[: len(self.fit.eigenvalues)]
        for a, b in zip(top, self.fit.eigenvalues, strict=True):
            self.assertTrue(_close(a, b, 1e-9))
        for i in range(n):
            for k, phi in enumerate(self.fit.components):
                direct = sum(w[j] * cen[i][j] * phi[j] for j in range(m))
                self.assertAlmostEqual(direct, self.fit.scores[i][k], delta=1e-10)
        for k, lam in enumerate(self.fit.eigenvalues):
            col = [self.fit.scores[i][k] for i in range(n)]
            self.assertAlmostEqual(sum(col) / n, 0.0, delta=1e-10)
            self.assertTrue(_close(sum(v * v for v in col) / (n - 1), lam, 1e-9))
        again = self.fit.transform(self.curves)
        for r1, r2 in zip(again, self.fit.scores, strict=True):
            for a, b in zip(r1, r2, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)

    def test_pca_sign_convention_and_invariance(self) -> None:
        """PCA-SIGN: order of curves and sign of the data do not matter."""
        for phi in self.fit.components:
            peak = max(abs(v) for v in phi)
            first = next(v for v in phi if abs(v) >= peak * (1 - 1e-9))
            self.assertGreater(first, 0.0)
        rev = functional_pca(self.curves[::-1], grid=self.grid)
        neg = functional_pca([[-v for v in r] for r in self.curves], grid=self.grid)
        for other in (rev, neg):
            for a, b in zip(self.fit.eigenvalues, other.eigenvalues, strict=True):
                self.assertTrue(_close(a, b, 1e-9))
            for pa, pb in zip(self.fit.components, other.components, strict=True):
                for u, v in zip(pa, pb, strict=True):
                    self.assertAlmostEqual(u, v, delta=1e-8)
        for r1, r2 in zip(self.fit.scores, neg.scores, strict=True):
            for a, b in zip(r1, r2, strict=True):
                self.assertAlmostEqual(a, -b, delta=1e-9)

    def test_pca_rank_reconstruction_is_exact(self) -> None:
        """PCA-RANK: curves of known rank 3 are reconstructed exactly."""
        rng = random.Random(5)
        m, n, r = 15, 20, 3
        grid = [0.0]
        for _ in range(m - 1):
            grid.append(grid[-1] + 0.05 + rng.random() * 0.1)
        w = _weights(grid)
        basis: list[list[float]] = []
        for _ in range(r):
            f = [rng.gauss(0.0, 1.0) for _ in range(m)]
            for g in basis:
                c = sum(w[j] * f[j] * g[j] for j in range(m))
                f = [f[j] - c * g[j] for j in range(m)]
            nrm = math.sqrt(sum(w[j] * f[j] ** 2 for j in range(m)))
            basis.append([v / nrm for v in f])
        mu = [math.sin(g) for g in grid]
        sd = [3.0, 1.5, 0.7]
        xi = [[rng.gauss(0.0, sd[k]) for k in range(r)] for _ in range(n)]
        curves = [
            [mu[j] + sum(xi[i][k] * basis[k][j] for k in range(r)) for j in range(m)]
            for i in range(n)
        ]
        fit = functional_pca(curves, grid=grid)
        self.assertEqual(len(fit.components), 3)
        self.assertTrue(any("numerical rank 3 of 15" in s for s in fit.notes))
        self.assertTrue(_close(sum(fit.fractions), 1.0, 1e-10))
        back = fit.reconstruct()
        for a, b in zip(back, curves, strict=True):
            for u, v in zip(a, b, strict=True):
                self.assertAlmostEqual(u, v, delta=1e-10)
        # eigenvalues of the sample covariance of the known scores
        xm = [sum(xi[i][k] for i in range(n)) / n for k in range(r)]
        sc = tuple(
            tuple(
                sum((xi[i][a] - xm[a]) * (xi[i][b] - xm[b]) for i in range(n)) / (n - 1)
                for b in range(r)
            )
            for a in range(r)
        )
        known, _ = symmetric_eigen(sc)
        for a, b in zip(sorted(known, reverse=True), fit.eigenvalues, strict=True):
            self.assertTrue(_close(a, b, 1e-9))
        with self.assertRaises(ValueError):
            functional_pca(curves, grid=grid, n_components=4)
        short = functional_pca(curves, grid=grid, n_components=2)
        self.assertEqual(len(short.eigenvalues), 2)
        self.assertEqual(short.reconstruct(0)[0], short.mean)

    def test_pca_truncation_error_is_discarded_variance(self) -> None:
        """PCA-TRUNC: mean squared error of K components = discarded sum."""
        n = len(self.curves)
        w = _weights(self.grid)
        full = self.fit
        for k in range(len(full.eigenvalues) + 1):
            rec = full.reconstruct(k)
            err = sum(
                sum(w[j] * (y[j] - z[j]) ** 2 for j in range(len(w)))
                for y, z in zip(self.curves, rec, strict=True)
            ) / (n - 1)
            self.assertTrue(_close(err, sum(full.eigenvalues[k:]), 1e-8, 1e-12))

    def test_pca_kl_convergence(self) -> None:
        """PCA-KL: seeded convergence of the first eigenpair."""
        m = 41
        grid = [j / (m - 1) for j in range(m)]
        w = _weights(grid)
        phi1 = [math.sqrt(2.0) * math.cos(math.pi * g) for g in grid]
        nrm = math.sqrt(sum(w[j] * phi1[j] ** 2 for j in range(m)))
        phi1 = [v / nrm for v in phi1]
        lam = [1.0 / k**2 for k in range(1, 5)]
        errs: dict[int, list[float]] = {50: [], 1600: []}
        lam_rel: list[tuple[int, float]] = []
        for n in errs:
            for seed in range(3):
                rng = random.Random(1000 * seed + n)
                curves = []
                for _ in range(n):
                    row = [0.0] * m
                    for k in range(4):
                        s = rng.gauss(0.0, math.sqrt(lam[k]))
                        for j in range(m):
                            row[j] += (
                                s
                                * math.sqrt(2.0)
                                * math.cos((k + 1) * math.pi * grid[j])
                            )
                    curves.append(row)
                fit = functional_pca(curves, grid=grid, n_components=2)
                phi = fit.components[0]
                sgn = (
                    1.0 if sum(w[j] * phi[j] * phi1[j] for j in range(m)) >= 0 else -1.0
                )
                errs[n].append(
                    math.sqrt(
                        sum(w[j] * (sgn * phi[j] - phi1[j]) ** 2 for j in range(m))
                    )
                )
                lam_rel.append((n, fit.eigenvalues[0] / lam[0] - 1.0))
        mean_small = sum(errs[50]) / 3
        mean_big = sum(errs[1600]) / 3
        self.assertLess(mean_big, mean_small / 3.0)
        self.assertLess(mean_big, 0.1)
        for n, rel in lam_rel:
            self.assertLess(abs(rel), 4.0 * math.sqrt(2.0 / n) + 0.02)

    def test_pca_input_validation(self) -> None:
        """Invalid input is rejected."""
        with self.assertRaises(ValueError):
            functional_pca([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            functional_pca([[1.0, 2.0], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            functional_pca([[1.0, 2.0], [2.0, 5.0]], grid=[1.0, 1.0])
        with self.assertRaises(ValueError):
            functional_pca([[1.0, 2.0], [2.0, 5.0]], tolerance=1.0)
        with self.assertRaises(ValueError):
            self.fit.reconstruct(99)
        one = functional_pca([[1.0], [3.0], [5.0]])
        self.assertTrue(_close(one.eigenvalues[0], 4.0))
        self.assertTrue(_close(one.fractions[0], 1.0))


class TestConcurrentBand(unittest.TestCase):
    """CONC-DENSE, CONC-ONE, CONC-REPLAY, CONC-ONEPOINT, CONC-ORTHO ..."""

    def setUp(self) -> None:
        """Build a two-covariate data set."""
        rng = random.Random(21)
        self.n, self.m = 16, 5
        self.design = [[1.0, rng.random(), rng.gauss(0.0, 1.0)] for _ in range(self.n)]
        base = _smooth_curves(rng, self.n, self.m)
        self.curves = [
            [
                base[i][j]
                + math.sin(j) * 1.0
                + 0.5 * j * self.design[i][1]
                - 2.0 * self.design[i][2]
                for j in range(self.m)
            ]
            for i in range(self.n)
        ]

    def test_conc_dense_rational_normal_equations(self) -> None:
        """CONC-DENSE: coefficients and standard errors in exact arithmetic."""
        band = concurrent_functional_band(self.curves, self.design, draws=100, seed=1)
        p, n = 3, self.n
        xf = [[Fraction(v) for v in row] for row in self.design]
        gram = [
            [sum(xf[i][a] * xf[i][b] for i in range(n)) for b in range(p)]
            for a in range(p)
        ]
        ginv_cols = [
            _rational_solve(gram, [Fraction(int(a == b)) for a in range(p)])
            for b in range(p)
        ]
        for j in range(self.m):
            yf = [Fraction(self.curves[i][j]) for i in range(n)]
            rhs = [sum(xf[i][a] * yf[i] for i in range(n)) for a in range(p)]
            beta = _rational_solve(gram, rhs)
            rss = sum(
                (yf[i] - sum(xf[i][k] * beta[k] for k in range(p))) ** 2
                for i in range(n)
            )
            s2 = rss / (n - p)
            self.assertTrue(_close(band.residual_variance[j], float(s2), 1e-11))
            for k in range(p):
                self.assertTrue(
                    _close(band.coefficients[k][j], float(beta[k]), 1e-11, 1e-12)
                )
                se = math.sqrt(float(ginv_cols[k][k] * s2))
                self.assertTrue(_close(band.standard_error[k][j], se, 1e-11))
                c = band.critical_values[k]
                self.assertTrue(
                    _close(
                        band.upper[k][j], band.coefficients[k][j] + c * se, 1e-11, 1e-12
                    )
                )
                self.assertTrue(
                    _close(
                        band.lower[k][j], band.coefficients[k][j] - c * se, 1e-11, 1e-12
                    )
                )
        self.assertEqual(band.degrees_of_freedom, n - p)
        for k in range(p):
            self.assertGreaterEqual(band.joint_value, band.critical_values[k])
        gm = concurrent_functional_band(
            self.curves, self.design, method="gaussian_max", draws=300, seed=1
        )
        for k in range(p):
            self.assertGreater(gm.critical_values[k], gm.pointwise_value)
            self.assertLess(gm.critical_values[k], gm.bonferroni_values[k])
            self.assertGreaterEqual(gm.joint_value, gm.critical_values[k])

    def test_conc_one_intercept_only_equals_one_sample_band(self) -> None:
        """CONC-ONE: a column of ones gives the one-sample band at 1e-12."""
        rng = random.Random(8)
        cur = _smooth_curves(rng, 12, 6)
        for row in cur:
            row[2] = 4.0  # a constant grid point
        ones = [[1.0] for _ in cur]
        for method in ("wild", "gaussian_max"):
            for mult in ("rademacher", "gaussian"):
                one = simultaneous_mean_band(
                    cur, method=method, multiplier=mult, draws=400, seed=3
                )
                reg = concurrent_functional_band(
                    cur, ones, method=method, multiplier=mult, draws=400, seed=3
                )
                self.assertTrue(_close(one.critical_value, reg.critical_values[0]))
                self.assertTrue(_close(one.critical_value, reg.joint_value))
                self.assertTrue(_close(one.pointwise_value, reg.pointwise_value))
                self.assertTrue(_close(one.bonferroni_value, reg.bonferroni_values[0]))
                self.assertEqual(one.varying_points, reg.varying_points)
                self.assertEqual(one.notes, reg.notes)
                for j in range(6):
                    for a, b in (
                        (one.mean[j], reg.coefficients[0][j]),
                        (one.standard_error[j], reg.standard_error[0][j]),
                        (one.lower[j], reg.lower[0][j]),
                        (one.upper[j], reg.upper[0][j]),
                    ):
                        self.assertTrue(_close(a, b, 1e-12, 1e-12))

    def _replay(
        self, method: str, multiplier: str, draws: int, seed: int
    ) -> tuple[list[float], float]:
        """Recompute the constants by refitting every draw with dense loops."""
        n, p = self.n, 3
        x = self.design
        gram = [
            [sum(x[i][a] * x[i][b] for i in range(n)) for b in range(p)]
            for a in range(p)
        ]
        gf = [[Fraction(v) for v in row] for row in gram]
        ginv = [
            _rational_solve(gf, [Fraction(int(a == b)) for a in range(p)])
            for b in range(p)
        ]
        ginv_f = [[float(v) for v in row] for row in ginv]

        def fit(y: list[float]) -> tuple[list[float], list[float]]:
            """Least squares by exact normal equations; returns beta, resid."""
            rhs = [Fraction(sum(x[i][a] * y[i] for i in range(n))) for a in range(p)]
            beta = [float(v) for v in _rational_solve(gf, rhs)]
            res = [y[i] - sum(x[i][k] * beta[k] for k in range(p)) for i in range(n)]
            return beta, res

        resid = []
        for j in range(self.m):
            resid.append(fit([self.curves[i][j] for i in range(n)])[1])
        rng = random.Random(seed)
        per: list[list[float]] = [[] for _ in range(p)]
        joint = []
        for _ in range(draws):
            if method == "wild" and multiplier == "rademacher":
                xi = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
            else:
                xi = [rng.gauss(0.0, 1.0) for _ in range(n)]
            tops = [0.0] * p
            for j in range(self.m):
                z = [xi[i] * resid[j][i] for i in range(n)]
                beta, res = fit(z)
                s2 = sum(v * v for v in res) / (n - p)
                for k in range(p):
                    if method == "wild":
                        t = abs(beta[k]) / math.sqrt(ginv_f[k][k] * s2)
                    else:
                        # conditional sd of sum_i hat_ki xi_i r_ij
                        hat = [
                            sum(ginv_f[k][a] * x[i][a] for a in range(p))
                            for i in range(n)
                        ]
                        sd = math.sqrt(
                            sum(hat[i] ** 2 * resid[j][i] ** 2 for i in range(n))
                        )
                        t = abs(beta[k]) / sd
                    tops[k] = max(tops[k], t)
            for k in range(p):
                per[k].append(tops[k])
            joint.append(max(tops))
        rank = min(draws, math.ceil(0.95 * (draws + 1)))
        return [sorted(v)[rank - 1] for v in per], sorted(joint)[rank - 1]

    def test_conc_replay_constants_with_dense_refits(self) -> None:
        """CONC-REPLAY: constants from seeded draws refitted by dense loops."""
        for method, mult in (
            ("wild", "rademacher"),
            ("wild", "gaussian"),
            ("gaussian_max", "gaussian"),
        ):
            band = concurrent_functional_band(
                self.curves,
                self.design,
                method=method,
                multiplier=mult,
                draws=150,
                seed=9,
            )
            per, joint = self._replay(method, mult, 150, 9)
            for a, b in zip(band.critical_values, per, strict=True):
                self.assertTrue(_close(a, b, 1e-8), (method, mult, a, b))
            self.assertTrue(_close(band.joint_value, joint, 1e-8))

    def test_conc_onepoint_gaussian_maximum_is_normal_quantile(self) -> None:
        """CONC-ONEPOINT: one grid point, every coefficient gives z."""
        rng = random.Random(4)
        n = 10
        design = [[1.0, rng.gauss(0.0, 1.0)] for _ in range(n)]
        cur = [[1.0 + 2.0 * d[1] + rng.gauss(0.0, 1.0)] for d in design]
        draws = 40000
        band = concurrent_functional_band(
            cur, design, method="gaussian_max", draws=draws, seed=17
        )
        z = _NORMAL.quantile(0.975)
        q = 0.95
        se_q = math.sqrt(q * (1 - q) / draws) / (2.0 * float(_NORMAL.pdf(z)))
        for c in band.critical_values:
            self.assertLess(abs(c - float(z)), 4.0 * se_q)
        self.assertGreaterEqual(band.joint_value, max(band.critical_values))

    def test_conc_ortho_two_orthogonal_coefficients(self) -> None:
        """CONC-ORTHO: zero correlation gives Phi^-1((1 + sqrt(level)) / 2)."""
        w1 = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
        w2 = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]
        design = [[1.0, a] for a in w1]
        cur = [[2.0 + 3.0 * a + b] for a, b in zip(w1, w2, strict=True)]
        draws = 40000
        band = concurrent_functional_band(
            cur, design, method="gaussian_max", level=0.9, draws=draws, seed=5
        )
        target = float(_NORMAL.quantile((1.0 + math.sqrt(0.9)) / 2.0))
        dens = float(_NORMAL.pdf(target))
        # the maximum of two independent |Z| has cdf (2 Phi - 1)^2
        se_q = math.sqrt(0.9 * 0.1 / draws) / (dens * 4.0 * math.sqrt(0.9))
        self.assertLess(abs(band.joint_value - target), 4.0 * se_q)

    def test_conc_invariance(self) -> None:
        """CONC-INVARIANCE: duplicated points, affine response, covariate scale."""
        for method in ("wild", "gaussian_max"):
            base = concurrent_functional_band(
                self.curves, self.design, method=method, draws=300, seed=2
            )
            dup = [row + [row[1], row[1]] for row in self.curves]
            more = concurrent_functional_band(
                dup, self.design, method=method, draws=300, seed=2
            )
            for a, b in zip(base.critical_values, more.critical_values, strict=True):
                self.assertTrue(_close(a, b, 1e-12))
            self.assertTrue(_close(base.joint_value, more.joint_value, 1e-12))
            aff = [[3.0 * v - 7.0 for v in row] for row in self.curves]
            fa = concurrent_functional_band(
                aff, self.design, method=method, draws=300, seed=2
            )
            for a, b in zip(base.critical_values, fa.critical_values, strict=True):
                self.assertTrue(_close(a, b, 1e-9))
            for k in range(3):
                for j in range(self.m):
                    shift = -7.0 if k == 0 else 0.0
                    self.assertAlmostEqual(
                        fa.upper[k][j], 3.0 * base.upper[k][j] + shift, delta=1e-9
                    )
                    self.assertAlmostEqual(
                        fa.lower[k][j], 3.0 * base.lower[k][j] + shift, delta=1e-9
                    )
            scaled = [[r[0], 5.0 * r[1], r[2]] for r in self.design]
            fs = concurrent_functional_band(
                self.curves, scaled, method=method, draws=300, seed=2
            )
            self.assertTrue(
                _close(fs.critical_values[1], base.critical_values[1], 1e-9)
            )
            for j in range(self.m):
                self.assertAlmostEqual(
                    fs.upper[1][j] * 5.0, base.upper[1][j], delta=1e-9
                )

    def test_conc_coverage_of_whole_coefficient_curves(self) -> None:
        """CONC-COVER: seeded whole-curve coverage within MCSE."""
        n, m, sets = 20, 5, 150
        rng = random.Random(2026)
        b0 = [math.sin(0.7 * j) for j in range(m)]
        b1 = [0.5 * j - 1.0 for j in range(m)]
        cover = [0, 0]
        point = [0, 0]
        joint_cov = 0
        for s in range(sets):
            design = [[1.0, rng.random()] for _ in range(n)]
            err = _smooth_curves(rng, n, m)
            cur = [
                [b0[j] + b1[j] * design[i][1] + err[i][j] for j in range(m)]
                for i in range(n)
            ]
            band = concurrent_functional_band(cur, design, draws=300, seed=s)
            truth = (b0, b1)
            inside = []
            for k in range(2):
                ok = all(
                    band.lower[k][j] <= truth[k][j] <= band.upper[k][j]
                    for j in range(m)
                )
                cover[k] += ok
                pw = all(
                    abs(band.coefficients[k][j] - truth[k][j])
                    <= band.pointwise_value * band.standard_error[k][j]
                    for j in range(m)
                )
                point[k] += pw
                inside.append(
                    all(
                        abs(band.coefficients[k][j] - truth[k][j])
                        <= band.joint_value * band.standard_error[k][j]
                        for j in range(m)
                    )
                )
            joint_cov += all(inside)
        mcse = math.sqrt(0.95 * 0.05 / sets)
        for k in range(2):
            self.assertLess(abs(cover[k] / sets - 0.95), 4.0 * mcse)
            self.assertLess(point[k], cover[k])
        self.assertLess(abs(joint_cov / sets - 0.95), 4.0 * mcse)

    def test_conc_input_validation(self) -> None:
        """Invalid input is rejected."""
        good = self.design
        with self.assertRaises(ValueError):
            concurrent_functional_band(self.curves, good[:-1])
        with self.assertRaises(ValueError):
            concurrent_functional_band(self.curves, [[1.0, 2.0]] * self.n)
        with self.assertRaises(ValueError):
            concurrent_functional_band(
                self.curves[:3], [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
            )
        with self.assertRaises(ValueError):
            concurrent_functional_band(self.curves, good, draws=10)
        with self.assertRaises(ValueError):
            concurrent_functional_band(self.curves, good, level=1.0)
        with self.assertRaises(ValueError):
            concurrent_functional_band(self.curves, good, method="x")  # type: ignore[arg-type]
        # exact fit at every point: no residual spread
        exact = [[2.0 * d[1] + 1.0 for _ in range(3)] for d in good]
        with self.assertRaises(ValueError):
            concurrent_functional_band(exact, good)


if __name__ == "__main__":
    unittest.main()
