"""Tests for the cubic term per channel in the matrix-gain calibration.

The cubic-term formulas are derived here and no roadmap fixture exists for
them, so every expected number comes from an independent route written in
this file: the mean function written out term by term, the normal equations
solved by a Gaussian elimination, central differences of the fit and of the
solution of the stationarity condition by a Newton iteration on explicit
features written here, the existing quadratic fit and its inverse prediction (equal
when no cubic term is present), closed-form roots of the scalar cubic
``x^3 - 3 x = y``, and seeded simulations compared with the predicted
covariances within a few Monte Carlo standard errors. Monte Carlo is never an
expected value.

References:
    [EQ-MEAS-CAL-100], [EQ-MEAS-CAL-101], [EQ-MEAS-CAL-102],
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from dataclasses import replace
from unittest import mock

import uncertis.measurement.calibration.calibration_gain_cubic as cubic_module
from uncertis.measurement import (
    CubicGainFit,
    CubicGainInverse,
    cube_terms,
    cubic_gain_fit,
    cubic_gain_inverse_prediction,
    full_cubic_terms,
    full_quadratic_terms,
    matrix_gain_fit,
    quadratic_gain_fit,
    quadratic_gain_inverse_prediction,
)
from uncertis.numerics.linalg import cholesky_semidefinite

QTERMS = full_quadratic_terms(2)
CTERMS = full_cubic_terms(2)
GAIN = ((1.0, 0.3), (-0.2, 0.8), (0.5, -0.4))
QUAD = ((0.15, -0.1, 0.08), (0.05, 0.12, -0.09), (-0.07, 0.06, 0.1))
CUBIC = (
    (0.06, -0.04, 0.03, 0.05),
    (-0.05, 0.04, 0.06, -0.03),
    (0.03, 0.05, -0.04, 0.02),
)
OFFSET = (0.2, -0.1, 0.05)
SIGMA = ((4e-4, 1e-4, 0.0), (1e-4, 9e-4, 2e-4), (0.0, 2e-4, 6.25e-4))
X_TRUE = (0.6, -0.9)


def sub(matrix: tuple[tuple[float, ...], ...], p: int) -> list[list[float]]:
    """Return the leading ``p`` by ``p`` block of a matrix.

    Args:
        matrix: Square matrix.
        p: Order of the block.

    Returns:
        The block as lists.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return [list(r[:p]) for r in matrix[:p]]


def true_mean(x: tuple[float, ...], p: int) -> list[float]:
    """Return ``G x + Q(x) + C(x) + b`` written out term by term.

    Args:
        x: Reference vector of two values.
        p: Number of channels (two or three).

    Returns:
        The mean indications.

    References:
        [EQ-MEAS-CAL-100]. No other equation is evaluated.

    """
    out = []
    for j in range(p):
        v = OFFSET[j] + sum(GAIN[j][k] * x[k] for k in range(2))
        for t, (k, level) in enumerate(QTERMS):
            v += QUAD[j][t] * x[k] * x[level]
        for t, (a, b, c) in enumerate(CTERMS):
            v += CUBIC[j][t] * x[a] * x[b] * x[c]
        out.append(v)
    return out


def design_points(n: int, seed: int) -> list[tuple[float, float]]:
    """Return seeded reference vectors in the square ``[-1.5, 1.5]^2``.

    Args:
        n: Number of standards.
        seed: Seed of the draw.

    Returns:
        The vectors.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    return [(rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)) for _ in range(n)]


DESIGN = design_points(30, 5)


def noisy(
    rng: random.Random, mean: list[float], factor: list[list[float]]
) -> tuple[float, ...]:
    """Return a mean plus a Gaussian error with covariance ``L L'``.

    Args:
        rng: Random generator.
        mean: Mean vector.
        factor: Lower triangular factor.

    Returns:
        The draw.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    z = [rng.gauss(0.0, 1.0) for _ in mean]
    return tuple(
        m + sum(factor[a][k] * z[k] for k in range(a + 1)) for a, m in enumerate(mean)
    )


def readings(p: int, noise: bool, seed: int = 0) -> list[tuple[float, ...]]:
    """Return the readings of ``DESIGN`` with or without noise.

    Args:
        p: Number of channels.
        noise: Whether to add the error of covariance ``SIGMA``.
        seed: Seed of the noise.

    Returns:
        One reading per standard.

    References:
        [EQ-MEAS-CAL-100]. No other equation is evaluated.

    """
    rng = random.Random(seed)
    lf = [list(r) for r in cholesky_semidefinite(sub(SIGMA, p))]
    zero = [[0.0] * p for _ in range(p)]
    return [
        noisy(rng, true_mean(x, p), lf if noise else zero)  # type: ignore[arg-type]
        for x in DESIGN
    ]


def fit_for(
    p: int, noise: bool = False, seed: int = 0, stated: bool = True
) -> CubicGainFit:
    """Return the full quadratic and cubic fit of the test instrument.

    Args:
        p: Number of channels.
        noise: Whether the readings are noisy.
        seed: Seed of the noise.
        stated: Whether the error covariance is stated.

    Returns:
        The fit.

    References:
        [EQ-MEAS-CAL-100]. No other equation is evaluated.

    """
    return cubic_gain_fit(
        DESIGN,
        readings(p, noise, seed),
        CTERMS,
        quadratic_terms=QTERMS,
        error_covariance=sub(SIGMA, p) if stated else None,
    )


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a dense system by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))) / m[i][i]
    return x


def inv(a: list[list[float]]) -> list[list[float]]:
    """Return the inverse of a dense matrix by Gaussian elimination.

    Args:
        a: Square matrix.

    Returns:
        Its inverse.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    n = len(a)
    cols = [solve(a, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def mm(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply two dense matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def tr(a: list[list[float]]) -> list[list[float]]:
    """Return the transpose of a dense matrix.

    Args:
        a: Matrix.

    Returns:
        Its transpose.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return [list(r) for r in zip(*a, strict=True)]


def lists(a: object) -> list[list[float]]:
    """Return a nested sequence as a list of lists.

    Args:
        a: Nested sequence of numbers.

    Returns:
        The matrix as lists.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return [list(r) for r in a]  # type: ignore[attr-defined]


def scaled_gap(a: object, b: object) -> float:
    """Return the largest absolute gap of two matrices over the largest entry.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        ``max |a - b| / max |b|``.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    ra, rb = lists(a), lists(b)
    top = max(abs(v) for r in rb for v in r)
    return max(
        abs(x - y)
        for r, s in zip(ra, rb, strict=True)
        for x, y in zip(r, s, strict=True)
    ) / max(top, 1e-300)


def bump(fit: CubicGainFit, j: int, t: int, delta: float) -> CubicGainFit:
    """Return the fit with coefficient ``t`` of channel ``j`` moved by ``delta``.

    Args:
        fit: The fit.
        j: Channel.
        t: Feature index in the order gain, quadratic, cubic, offset.
        delta: The change.

    Returns:
        The changed fit.

    References:
        [EQ-MEAS-CAL-101]. No other equation is evaluated.

    """
    q, m, r = fit.n_inputs, fit.n_quadratic, fit.n_cubic
    gain = [list(g) for g in fit.gain]
    quad = [list(g) for g in fit.quadratic]
    cub = [list(g) for g in fit.cubic]
    off = list(fit.offset)
    if t < q:
        gain[j][t] += delta
    elif t < q + m:
        quad[j][t - q] += delta
    elif t < q + m + r:
        cub[j][t - q - m] += delta
    else:
        off[j] += delta
    return replace(
        fit,
        gain=tuple(tuple(g) for g in gain),
        quadratic=tuple(tuple(g) for g in quad),
        cubic=tuple(tuple(g) for g in cub),
        offset=tuple(off),
    )


def feats(x: list[float]) -> list[float]:
    """Return the ten features of two quantities written out by hand.

    Args:
        x: Reference vector of two values.

    Returns:
        ``(a, b, a^2, a b, b^2, a^3, a^2 b, a b^2, b^3, 1)``, the order of
        ``QTERMS`` and ``CTERMS``.

    References:
        [EQ-MEAS-CAL-101]. No other equation is evaluated.

    """
    a, b = x
    return [a, b, a * a, a * b, b * b, a**3, a * a * b, a * b * b, b**3, 1.0]


def dfeats(x: list[float]) -> tuple[list[float], list[float]]:
    """Return the derivatives of the ten features written out by hand.

    Args:
        x: Reference vector of two values.

    Returns:
        The derivatives with respect to the first and the second quantity.

    References:
        [EQ-MEAS-CAL-101]. No other equation is evaluated.

    """
    a, b = x
    return (
        [1, 0, 2 * a, b, 0, 3 * a * a, 2 * a * b, b * b, 0, 0],
        [0, 1, 0, a, 2 * b, 0, a * a, 2 * a * b, 3 * b * b, 0],
    )


def newton_x(
    fit: CubicGainFit, y0: tuple[float, ...], sigma0: list[list[float]]
) -> list[float]:
    """Return the minimiser of ``r' W r`` found by a solver written here.

    The stationarity condition ``J' W r = 0`` is written with the hand-made
    features, its Jacobian is taken by central differences and the iteration
    starts at ``X_TRUE``; nothing of the module under test is used.

    Args:
        fit: The fit (only its coefficients are read).
        y0: The reading.
        sigma0: Covariance of the reading; ``W`` is the identity for two
            channels and its inverse otherwise.

    Returns:
        The estimate.

    References:
        [EQ-MEAS-CAL-101]. No other equation is evaluated.

    """
    theta = [list(r) for r in fit.coefficients]
    p = len(theta)
    w = [[1.0, 0.0], [0.0, 1.0]] if p == 2 else inv([list(r) for r in sigma0])

    def score(x: list[float]) -> list[float]:
        """Return ``J' W r`` at a point.

        Args:
            x: Reference vector.

        Returns:
            The two components.

        References:
            [EQ-MEAS-CAL-101].

        """
        f, d0, d1 = feats(x), *dfeats(x)
        r = [
            y - sum(c * v for c, v in zip(row, f, strict=True))
            for y, row in zip(y0, theta, strict=True)
        ]
        wr = [sum(w[i][k] * r[k] for k in range(p)) for i in range(p)]
        jac = [
            [sum(c * v for c, v in zip(row, d, strict=True)) for d in (d0, d1)]
            for row in theta
        ]
        return [sum(jac[j][a] * wr[j] for j in range(p)) for a in range(2)]

    x = list(X_TRUE)
    for _ in range(100):
        g = score(x)
        h = 1e-6
        cols = []
        for a in range(2):
            up, dn = list(x), list(x)
            up[a] += h
            dn[a] -= h
            gu, gd = score(up), score(dn)
            cols.append([(u - d) / (2 * h) for u, d in zip(gu, gd, strict=True)])
        det = cols[0][0] * cols[1][1] - cols[1][0] * cols[0][1]
        step = [
            (cols[1][1] * g[0] - cols[1][0] * g[1]) / det,
            (cols[0][0] * g[1] - cols[0][1] * g[0]) / det,
        ]
        x = [x[0] - step[0], x[1] - step[1]]
        if max(abs(v) for v in step) < 1e-15:
            break
    return x


class TermListTests(unittest.TestCase):
    """Index lists and their refusals."""

    def test_term_lists(self) -> None:
        """The full list has ``q (q + 1) (q + 2) / 6`` ordered triples."""
        self.assertEqual(CTERMS, ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)))
        for q in (1, 2, 3, 4):
            self.assertEqual(len(full_cubic_terms(q)), q * (q + 1) * (q + 2) // 6)
        self.assertEqual(cube_terms(3), ((0, 0, 0), (1, 1, 1), (2, 2, 2)))
        for bad in (0, -1, True, 2.0):
            with self.assertRaises(ValueError):
                full_cubic_terms(bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                cube_terms(bad)  # type: ignore[arg-type]

    def test_triples_out_of_range_are_refused(self) -> None:
        """A triple outside ``0 <= a <= b <= c < q`` is refused."""
        xs = DESIGN
        ys = readings(2, False)
        for bad in (
            [(0, 0, 2)],
            [(0, 0, -1)],
            [(1, 0, 0)],
            [(0, 1, 0)],
            [(0, 0)],
            [(0, 0, 0, 0)],
            [(0, 0, 0), (0, 0, 0)],
            [(0.0, 0, 0)],
            [(True, 0, 0)],
            [5],
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                cubic_gain_fit(xs, ys, bad, error_covariance=sub(SIGMA, 2))
        with self.assertRaises(ValueError):
            cubic_gain_fit(
                xs,
                ys,
                CTERMS,
                quadratic_terms=[(0, 2)],
                error_covariance=sub(SIGMA, 2),
            )


class CubicFitTests(unittest.TestCase):
    """The least-squares fit."""

    def test_noise_free_cubic_data_are_recovered_exactly(self) -> None:
        """Noise-free readings return every coefficient (two and three channels)."""
        for p in (2, 3):
            fit = fit_for(p)
            for j in range(p):
                for k in range(2):
                    self.assertAlmostEqual(fit.gain[j][k], GAIN[j][k], delta=1e-12)
                for t in range(3):
                    self.assertAlmostEqual(fit.quadratic[j][t], QUAD[j][t], delta=1e-12)
                for t in range(4):
                    self.assertAlmostEqual(fit.cubic[j][t], CUBIC[j][t], delta=1e-12)
                self.assertAlmostEqual(fit.offset[j], OFFSET[j], delta=1e-12)
            self.assertEqual(fit.n, 30)
            self.assertEqual(fit.dof, 30 - 10)
            self.assertGreater(fit.min_pivot, 1e-12)

    def test_normal_equations_by_elimination(self) -> None:
        """Coefficients and covariance equal the normal equations solved densely."""
        p = 2
        fit = fit_for(p, noise=True, seed=3)
        ys = readings(p, True, 3)
        rows = [
            [
                *x,
                *(x[k] * x[level] for k, level in QTERMS),
                *(x[a] * x[b] * x[c] for a, b, c in CTERMS),
                1.0,
            ]
            for x in DESIGN
        ]
        xtx = mm(tr(rows), rows)
        xtx_inv = inv(xtx)
        width = len(rows[0])
        stacked = []
        for j in range(p):
            rhs = [sum(rows[i][t] * ys[i][j] for i in range(30)) for t in range(width)]
            stacked.append(solve(xtx, rhs))
        self.assertLess(scaled_gap(fit.coefficients, stacked), 1e-12)
        self.assertLess(scaled_gap(fit.design_inverse, xtx_inv), 1e-12)
        dense = [
            [SIGMA[j][m] * xtx_inv[k][s] for m in range(p) for s in range(width)]
            for j in range(p)
            for k in range(width)
        ]
        self.assertLess(scaled_gap(fit.covariance, dense), 1e-12)
        resid = [
            [
                ys[i][j] - sum(c * f for c, f in zip(stacked[j], rows[i], strict=True))
                for i in range(30)
            ]
            for j in range(p)
        ]
        est = fit_for(p, noise=True, seed=3, stated=False)
        for j in range(p):
            for m in range(p):
                self.assertAlmostEqual(
                    est.error_covariance[j][m],
                    sum(resid[j][i] * resid[m][i] for i in range(30)) / 20,
                    delta=1e-12,
                )
        self.assertFalse(est.error_known)
        self.assertTrue(fit.error_known)

    def test_no_cubic_terms_equals_the_quadratic_fit(self) -> None:
        """Without a cubic term the fit equals ``quadratic_gain_fit`` to 1e-12."""
        ys = readings(3, True, 4)
        for stated in (sub(SIGMA, 3), None):
            ours = cubic_gain_fit(
                DESIGN, ys, [], quadratic_terms=QTERMS, error_covariance=stated
            )
            ref = quadratic_gain_fit(DESIGN, ys, QTERMS, error_covariance=stated)
            self.assertLess(scaled_gap(ours.gain, ref.gain), 1e-12)
            self.assertLess(scaled_gap(ours.quadratic, ref.quadratic), 1e-12)
            self.assertEqual(ours.cubic, ((), (), ()))
            for a, b in zip(ours.offset, ref.offset, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)
            self.assertLess(scaled_gap(ours.covariance, ref.covariance), 1e-12)
            self.assertLess(scaled_gap(ours.design_inverse, ref.design_inverse), 1e-12)
            self.assertLess(
                scaled_gap(ours.error_covariance, ref.error_covariance), 1e-12
            )
            self.assertEqual(ours.dof, ref.dof)
            back = ours.as_quadratic_fit()
            self.assertEqual(back.terms, QTERMS)
            self.assertEqual(back.gain, ours.gain)
        with self.assertRaises(ValueError):
            fit_for(2).as_quadratic_fit()

    def test_no_terms_at_all_equals_the_linear_fit(self) -> None:
        """Without any term the fit equals ``matrix_gain_fit`` to 1e-12."""
        ys = readings(2, True, 6)
        ours = cubic_gain_fit(DESIGN, ys, [], error_covariance=sub(SIGMA, 2))
        ref = matrix_gain_fit(DESIGN, ys, error_covariance=sub(SIGMA, 2))
        self.assertLess(scaled_gap(ours.gain, ref.gain), 1e-12)
        self.assertLess(scaled_gap(ours.covariance, ref.covariance), 1e-12)

    def test_predict_and_jacobian(self) -> None:
        """``predict`` equals the written-out mean and ``jacobian`` the differences."""
        fit = fit_for(3)
        for x in ((0.6, -0.9), (-1.2, 0.4), (0.0, 1.1)):
            for a, b in zip(fit.predict(x), true_mean(x, 3), strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)
            jac = fit.jacobian(x)
            h = 1e-5
            for a in range(2):
                up = list(x)
                dn = list(x)
                up[a] += h
                dn[a] -= h
                fu, fd = fit.predict(up), fit.predict(dn)
                for j in range(3):
                    self.assertAlmostEqual(
                        jac[j][a], (fu[j] - fd[j]) / (2 * h), delta=1e-8
                    )
        with self.assertRaises(ValueError):
            fit.predict((1.0,))
        with self.assertRaises(ValueError):
            fit.jacobian((1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            fit.predict((1.0, math.nan))

    def test_coefficient_covariance_against_simulation(self) -> None:
        """The stacked covariance matches a seeded simulation within 4.5 errors."""
        p, reps = 2, 500
        truth = [(*GAIN[j], *QUAD[j], *CUBIC[j], OFFSET[j]) for j in range(p)]
        flat_truth = [v for row in truth for v in row]
        rng = random.Random(21)
        lf = [list(r) for r in cholesky_semidefinite(sub(SIGMA, p))]
        means = [true_mean(x, p) for x in DESIGN]
        base = fit_for(p)
        size = len(flat_truth)
        sums = [0.0] * size
        outer = [[0.0] * size for _ in range(size)]
        for _ in range(reps):
            ys = [noisy(rng, m, lf) for m in means]
            fit = cubic_gain_fit(
                DESIGN,
                ys,
                CTERMS,
                quadratic_terms=QTERMS,
                error_covariance=sub(SIGMA, p),
            )
            theta = [v for row in fit.coefficients for v in row]
            d = [a - b for a, b in zip(theta, flat_truth, strict=True)]
            for a in range(size):
                sums[a] += d[a]
                for b in range(size):
                    outer[a][b] += d[a] * d[b]
        cov = base.covariance
        worst_mean = 0.0
        worst_var = 0.0
        for a in range(size):
            se_mean = math.sqrt(cov[a][a] / reps)
            worst_mean = max(worst_mean, abs(sums[a] / reps) / se_mean)
            sample = outer[a][a] / reps - (sums[a] / reps) ** 2
            se_var = cov[a][a] * math.sqrt(2.0 / (reps - 1))
            worst_var = max(worst_var, abs(sample - cov[a][a]) / se_var)
        worst_cov = 0.0
        for a in range(size):
            for b in range(a):
                sample = outer[a][b] / reps - sums[a] * sums[b] / reps**2
                se = math.sqrt((cov[a][a] * cov[b][b] + cov[a][b] ** 2) / (reps - 1))
                worst_cov = max(worst_cov, abs(sample - cov[a][b]) / se)
        self.assertLess(worst_mean, 4.5)
        self.assertLess(worst_var, 4.5)
        self.assertLess(worst_cov, 4.5)

    def test_refusals_of_the_design(self) -> None:
        """Too few standards, a singular design and non-finite data are refused."""
        ys = readings(2, False)
        sig = sub(SIGMA, 2)
        with self.assertRaises(ValueError) as ctx:
            cubic_gain_fit(
                DESIGN[:9], ys[:9], CTERMS, quadratic_terms=QTERMS, error_covariance=sig
            )
        self.assertIn("at least 10", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            cubic_gain_fit(DESIGN[:10], ys[:10], CTERMS, quadratic_terms=QTERMS)
        self.assertIn("at least 11", str(ctx.exception))
        # Two distinct values of one quantity: x^3 lies in the span of 1 and x.
        xs = [(-1.0,), (1.0,), (-1.0,), (1.0,), (1.0,)]
        yy = [(0.1,), (0.2,), (0.1,), (0.2,), (0.2,)]
        with self.assertRaises(ValueError) as ctx:
            cubic_gain_fit(xs, yy, [(0, 0, 0)], error_covariance=[[1.0]])
        self.assertIn("rank threshold", str(ctx.exception))
        # A column of zeros.
        zero = [(float(i), 0.0) for i in range(12)]
        with self.assertRaises(ValueError):
            cubic_gain_fit(
                zero,
                [(float(i),) for i in range(12)],
                [(0, 0, 0)],
                error_covariance=[[1.0]],
            )
        for field in ("x", "y"):
            xs2 = [list(r) for r in DESIGN]
            ys2 = [list(r) for r in ys]
            (xs2 if field == "x" else ys2)[3][0] = math.nan
            with self.assertRaises(ValueError):
                cubic_gain_fit(
                    xs2, ys2, CTERMS, quadratic_terms=QTERMS, error_covariance=sig
                )
        xs3 = [list(r) for r in DESIGN]
        xs3[0][1] = math.inf
        with self.assertRaises(ValueError):
            cubic_gain_fit(xs3, ys, CTERMS, quadratic_terms=QTERMS)
        bad = [[math.nan, 0.0], [0.0, 1.0]]
        with self.assertRaises(ValueError):
            cubic_gain_fit(
                DESIGN, ys, CTERMS, quadratic_terms=QTERMS, error_covariance=bad
            )
        for tol in (math.nan, math.inf, 0.0, 1.0, -1e-3):
            with self.assertRaises(ValueError):
                cubic_gain_fit(
                    DESIGN,
                    ys,
                    CTERMS,
                    quadratic_terms=QTERMS,
                    error_covariance=sig,
                    rank_tolerance=tol,
                )
        with self.assertRaises(ValueError):
            cubic_gain_fit(DESIGN[:5], ys, CTERMS, error_covariance=sig)

    def test_rank_threshold_is_the_stated_pivot(self) -> None:
        """The smallest pivot equals a dense recomputation; the threshold acts on it."""

        def build(eps: float) -> list[tuple[float]]:
            return [(0.0,), (1.0,), (1.0 + eps,), (2.0,), (2.0 + eps,), (3.0,)]

        def pivot_of(xs: list[tuple[float]]) -> float:
            # columns in the order of the design about the mid-range m, with
            # u = x - m: u, x^3 without its linear and constant part, that is
            # u^3 + 3 m u^2, and 1, scaled to unit norm; the pivot of a column is
            # the squared norm of its residual after regression on the earlier
            # columns, found with the elimination above.
            m = 0.5 * (min(x[0] for x in xs) + max(x[0] for x in xs))
            us = [x[0] - m for x in xs]
            cols = [us, [u**3 + 3.0 * m * u * u for u in us], [1.0] * len(xs)]
            unit = [[v / math.sqrt(sum(w * w for w in c)) for v in c] for c in cols]
            smallest = math.inf
            for t in range(3):
                res = list(unit[t])
                if t > 0:
                    a = [
                        [
                            sum(u * v for u, v in zip(unit[i], unit[j], strict=True))
                            for j in range(t)
                        ]
                        for i in range(t)
                    ]
                    b = [
                        sum(u * v for u, v in zip(unit[i], unit[t], strict=True))
                        for i in range(t)
                    ]
                    coef = solve(a, b)
                    res = [
                        unit[t][k] - sum(coef[i] * unit[i][k] for i in range(t))
                        for k in range(len(xs))
                    ]
                smallest = min(smallest, sum(r * r for r in res))
            return smallest

        xs = build(0.0)
        yy = [(0.5 * x[0] ** 3 + x[0],) for x in xs]
        fit = cubic_gain_fit(xs, yy, [(0, 0, 0)], error_covariance=[[1.0]])
        self.assertAlmostEqual(fit.min_pivot, pivot_of(xs), delta=1e-12)
        self.assertGreater(fit.min_pivot, 1e-3)
        with self.assertRaises(ValueError):
            cubic_gain_fit(
                xs,
                yy,
                [(0, 0, 0)],
                error_covariance=[[1.0]],
                rank_tolerance=fit.min_pivot * 1.001,
            )
        again = cubic_gain_fit(
            xs,
            yy,
            [(0, 0, 0)],
            error_covariance=[[1.0]],
            rank_tolerance=fit.min_pivot * 0.999,
        )
        self.assertEqual(again.min_pivot, fit.min_pivot)


class CubicInverseTests(unittest.TestCase):
    """The Newton inverse and its covariance."""

    def test_no_cubic_terms_equals_the_quadratic_inverse(self) -> None:
        """Without a cubic term the inverse equals the quadratic one to 1e-10."""
        p = 3
        ys = readings(p, True, 8)
        sig = sub(SIGMA, p)
        ours_fit = cubic_gain_fit(
            DESIGN, ys, [], quadratic_terms=QTERMS, error_covariance=sig
        )
        ref_fit = quadratic_gain_fit(DESIGN, ys, QTERMS, error_covariance=sig)
        y0 = tuple(true_mean(X_TRUE, p))
        ref = quadratic_gain_inverse_prediction(ref_fit, y0, sig)
        for scan in (False, True):
            ours = cubic_gain_inverse_prediction(ours_fit, y0, sig, scan=scan)
            for a, b in zip(ours.x, ref.x, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)
            self.assertLess(scaled_gap(ours.covariance, ref.covariance), 1e-10)
            self.assertLess(
                scaled_gap(ours.parameter_jacobian, ref.parameter_jacobian), 1e-10
            )
            self.assertLess(
                scaled_gap(ours.reading_jacobian, ref.reading_jacobian), 1e-10
            )
            self.assertTrue(ours.converged)
        self.assertTrue(ours.unique)

    def test_noise_free_reading_returns_the_true_vector(self) -> None:
        """A noise-free fit and reading give back ``x`` with zero residual."""
        for p in (2, 3):
            est = cubic_gain_inverse_prediction(
                fit_for(p), tuple(true_mean(X_TRUE, p)), sub(SIGMA, p)
            )
            for a, b in zip(est.x, X_TRUE, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-8)
            for r in est.residual:
                self.assertAlmostEqual(r, 0.0, delta=1e-9)
            self.assertTrue(est.converged)
            self.assertTrue(est.in_range)
            self.assertTrue(est.unique)
            self.assertEqual(est.alternatives, ())
            self.assertEqual(est.worse_minima, ())
            self.assertEqual(est.grid_points, 41)
            self.assertGreaterEqual(est.scan_starts, 1)

    def test_jacobians_equal_central_differences_of_the_solution(self) -> None:
        """Both Jacobians and the covariance equal central differences of Newton."""
        for p in (2, 3):
            sig0 = sub(SIGMA, p)
            fit = fit_for(p, noise=True, seed=9)
            # a reading off the fitted surface so the residual is not zero for p = 3
            y0 = tuple(
                v + d
                for v, d in zip(
                    true_mean(X_TRUE, p), (0.011, -0.017, 0.013)[:p], strict=True
                )
            )
            est = cubic_gain_inverse_prediction(fit, y0, sig0, scan=False)
            for a, b in zip(est.x, newton_x(fit, y0, sig0), strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)
            width = 2 + 3 + 4 + 1
            h = 1e-5
            cols = []
            for j in range(p):
                for t in range(width):
                    up = newton_x(bump(fit, j, t, h), y0, sig0)
                    dn = newton_x(bump(fit, j, t, -h), y0, sig0)
                    cols.append(
                        [(a - b) / (2 * h) for a, b in zip(up, dn, strict=True)]
                    )
            fd_param = tr(cols)
            self.assertLess(scaled_gap(est.parameter_jacobian, fd_param), 1e-6)
            fd_read = []
            for j in range(p):
                yu, yd = list(y0), list(y0)
                yu[j] += h
                yd[j] -= h
                up = newton_x(fit, tuple(yu), sig0)
                dn = newton_x(fit, tuple(yd), sig0)
                fd_read.append([(a - b) / (2 * h) for a, b in zip(up, dn, strict=True)])
            fd_read_m = tr(fd_read)
            self.assertLess(scaled_gap(est.reading_jacobian, fd_read_m), 1e-6)
            theta = mm(mm(fd_param, lists(fit.covariance)), tr(fd_param))
            rd = mm(mm(fd_read_m, sig0), tr(fd_read_m))
            dense = [[theta[i][k] + rd[i][k] for k in range(2)] for i in range(2)]
            self.assertLess(scaled_gap(est.covariance, dense), 1e-6)
            if p == 3:
                self.assertGreater(max(abs(r) for r in est.residual), 0.003)

    def test_inverse_covariance_against_simulation(self) -> None:
        """Predicted covariance matches the sample covariance within 4.5 errors."""
        p, reps = 2, 500
        sig = sub(SIGMA, p)
        lf = [list(r) for r in cholesky_semidefinite(sig)]
        rng = random.Random(33)
        means = [true_mean(x, p) for x in DESIGN]
        mean_new = true_mean(X_TRUE, p)
        sums = [0.0, 0.0]
        outer = [[0.0, 0.0], [0.0, 0.0]]
        pred = [[0.0, 0.0], [0.0, 0.0]]
        for _ in range(reps):
            ys = [noisy(rng, m, lf) for m in means]
            y0 = noisy(rng, mean_new, lf)
            fit = cubic_gain_fit(
                DESIGN, ys, CTERMS, quadratic_terms=QTERMS, error_covariance=sig
            )
            est = cubic_gain_inverse_prediction(fit, y0, sig, scan=False)
            self.assertTrue(est.converged)
            d = [a - b for a, b in zip(est.x, X_TRUE, strict=True)]
            for a in range(2):
                sums[a] += d[a]
                for b in range(2):
                    outer[a][b] += d[a] * d[b]
                    pred[a][b] += est.covariance[a][b] / reps
        sample = [
            [outer[a][b] / reps - sums[a] * sums[b] / reps**2 for b in range(2)]
            for a in range(2)
        ]
        for a in range(2):
            se_mean = math.sqrt(pred[a][a] / reps)
            self.assertLess(abs(sums[a] / reps) / se_mean, 4.5)
            se_var = pred[a][a] * math.sqrt(2.0 / (reps - 1))
            self.assertLess(abs(sample[a][a] - pred[a][a]) / se_var, 4.5)
        rho = pred[0][1] / math.sqrt(pred[0][0] * pred[1][1])
        rho_s = sample[0][1] / math.sqrt(sample[0][0] * sample[1][1])
        self.assertLess(abs(rho_s - rho) / ((1 - rho**2) / math.sqrt(reps)), 4.5)

    def test_validation_of_the_inverse(self) -> None:
        """Shapes, non-finite values and settings are refused."""
        fit = fit_for(2)
        sig = sub(SIGMA, 2)
        y0 = tuple(true_mean(X_TRUE, 2))
        cubic_gain_inverse_prediction(fit, y0, sig)
        for kwargs in (
            {"tolerance": math.nan},
            {"tolerance": 0.0},
            {"tolerance": -1.0},
            {"start": (math.nan, 0.0)},
            {"start": (0.0,)},
            {"grid_points": 2},
            {"n_starts": 0},
            {"weights": [[1.0, 0.0], [0.0, -1.0]]},
            {"weights": [[1.0, 0.5], [0.0, 1.0]]},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                cubic_gain_inverse_prediction(fit, y0, sig, **kwargs)  # type: ignore[arg-type]
        for kwargs in ({"grid_points": 4.5}, {"n_starts": True}):
            with self.assertRaises(TypeError):
                cubic_gain_inverse_prediction(fit, y0, sig, **kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cubic_gain_inverse_prediction(fit, (y0[0], math.nan), sig)
        with self.assertRaises(ValueError):
            cubic_gain_inverse_prediction(fit, (y0[0],), sig)
        with self.assertRaises(ValueError):
            cubic_gain_inverse_prediction(fit, y0, [[math.nan, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            cubic_gain_inverse_prediction(fit, y0, [[1.0, 0.0]])
        three = fit_for(3)
        with self.assertRaises(ValueError):
            cubic_gain_inverse_prediction(
                three, tuple(true_mean(X_TRUE, 3)), [[0.0] * 3 for _ in range(3)]
            )


def cubic_roots(y: float) -> list[float]:
    """Return the three real roots of ``x^3 - 3 x = y`` for ``|y| < 2``.

    The substitution ``x = 2 cos(theta)`` gives ``2 cos(3 theta) = y``.

    Args:
        y: Right-hand side.

    Returns:
        The roots in increasing order.

    References:
        [EQ-MEAS-CAL-102]. No other equation is evaluated.

    """
    base = math.acos(y / 2.0)
    return sorted(2.0 * math.cos((base + 2.0 * math.pi * k) / 3.0) for k in range(3))


def scalar_fit(lo: float, hi: float, count: int) -> CubicGainFit:
    """Return the noise-free fit of ``f(x) = x^3 - 3 x`` on a grid of standards.

    Args:
        lo: Smallest standard.
        hi: Largest standard.
        count: Number of standards.

    Returns:
        The one-channel fit with the cube as its only term.

    References:
        [EQ-MEAS-CAL-100]. No other equation is evaluated.

    """
    xs = [lo + (hi - lo) * i / (count - 1) for i in range(count)]
    return cubic_gain_fit(
        xs, [x**3 - 3 * x for x in xs], cube_terms(1), error_covariance=[[1e-4]]
    )


def bisect_minima(
    slope: Callable[[float], float], lo: float, hi: float, cells: int
) -> list[float]:
    """Return the minima of a function from the sign changes of its slope.

    Args:
        slope: Derivative of the function.
        lo: Left end.
        hi: Right end.
        cells: Number of cells of the bracketing grid.

    Returns:
        The points where the slope goes from negative to non-negative, refined
        by bisection.

    References:
        [EQ-MEAS-CAL-102]. No other equation is evaluated.

    """
    grid = [lo + (hi - lo) * i / cells for i in range(cells + 1)]
    out = []
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        if slope(a) < 0.0 <= slope(b):
            left, right = a, b
            for _ in range(80):
                mid = 0.5 * (left + right)
                if slope(mid) < 0.0:
                    left = mid
                else:
                    right = mid
            out.append(0.5 * (left + right))
    return out


class RootTests(unittest.TestCase):
    """Several roots of a non-monotone cubic."""

    def test_two_roots_in_the_range(self) -> None:
        """A reading with two roots in the range reports both and the rule."""
        fit = scalar_fit(-2.0, 1.2, 13)
        roots = cubic_roots(1.9)
        inside = [r for r in roots if -2.0 <= r <= 1.2]
        self.assertEqual(len(inside), 2)
        self.assertGreater(roots[2], 1.2)
        est = cubic_gain_inverse_prediction(fit, (1.9,), [[1e-4]])
        self.assertIsInstance(est, CubicGainInverse)
        start = (1.9 - 0.0) / -3.0
        near = min(inside, key=lambda r: abs(r - start))
        far = max(inside, key=lambda r: abs(r - start))
        self.assertAlmostEqual(est.x[0], near, delta=1e-9)
        self.assertEqual(len(est.alternatives), 1)
        self.assertAlmostEqual(est.alternatives[0][0], far, delta=1e-9)
        self.assertFalse(est.unique)
        self.assertTrue(est.scanned and est.in_range and est.converged)
        self.assertEqual(est.worse_minima, ())
        self.assertIn("2 roots", est.note)
        for r in (est.x[0], est.alternatives[0][0]):
            self.assertAlmostEqual(r**3 - 3 * r, 1.9, delta=1e-9)
        # first-order covariance at the returned root, written for one channel:
        # var = (phi' cov(theta) phi + s0^2) / f'(x)^2 because the residual is 0.
        x = est.x[0]
        phi = (x, x**3, 1.0)
        cov = fit.covariance
        quad = sum(phi[a] * cov[a][b] * phi[b] for a in range(3) for b in range(3))
        slope = 3 * x**2 - 3
        self.assertAlmostEqual(
            est.covariance[0][0], (quad + 1e-4) / slope**2, delta=1e-12
        )
        # a start near the other root selects it; the first one is then the alternative
        other = cubic_gain_inverse_prediction(fit, (1.9,), [[1e-4]], start=(far,))
        self.assertAlmostEqual(other.x[0], far, delta=1e-9)
        self.assertAlmostEqual(other.alternatives[0][0], near, delta=1e-9)
        # the covariance at the other root differs, as it must
        self.assertNotAlmostEqual(
            other.covariance[0][0], est.covariance[0][0], delta=1e-6
        )

    def test_three_roots_in_the_range(self) -> None:
        """A reading with three roots in the range reports all of them."""
        fit = scalar_fit(-2.0, 2.0, 15)
        roots = cubic_roots(0.5)
        est = cubic_gain_inverse_prediction(fit, (0.5,), [[1e-4]])
        found = sorted([est.x[0], *(a[0] for a in est.alternatives)])
        self.assertEqual(len(found), 3)
        for a, b in zip(found, roots, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-9)
        self.assertAlmostEqual(est.x[0], roots[1], delta=1e-9)
        self.assertFalse(est.unique)
        self.assertIn("3 roots", est.note)

    def test_one_root_is_unique(self) -> None:
        """A monotone cubic has one root, and the scan finds no other."""
        xs = [-2.0 + 4.0 * i / 14 for i in range(15)]
        fit = cubic_gain_fit(
            xs,
            [x**3 + x for x in xs],
            cube_terms(1),
            error_covariance=[[1e-4]],
        )
        est = cubic_gain_inverse_prediction(fit, (1.5**3 + 1.5,), [[1e-4]])
        self.assertAlmostEqual(est.x[0], 1.5, delta=1e-9)
        self.assertTrue(est.unique)
        self.assertEqual(est.alternatives, ())
        self.assertIn("one root", est.note)
        # a reading above the calibrated range: the root is outside it
        out = cubic_gain_inverse_prediction(fit, (3.0**3 + 3.0,), [[1e-4]])
        self.assertAlmostEqual(out.x[0], 3.0, delta=1e-8)
        self.assertFalse(out.in_range)
        self.assertFalse(out.unique)
        self.assertEqual(out.alternatives, ())
        self.assertIn("outside the range", out.note)

    def test_scan_off_reports_that_no_scan_was_run(self) -> None:
        """Without the scan the Newton solution is returned and not called unique."""
        fit = scalar_fit(-2.0, 1.2, 13)
        est = cubic_gain_inverse_prediction(fit, (1.9,), [[1e-4]], scan=False)
        self.assertFalse(est.scanned)
        self.assertFalse(est.unique)
        self.assertEqual(est.grid_points, 0)
        self.assertEqual(est.scan_starts, 0)
        self.assertEqual(est.alternatives, ())
        self.assertIn("no scan", est.note)
        self.assertAlmostEqual(est.x[0] ** 3 - 3 * est.x[0], 1.9, delta=1e-9)

    def test_a_worse_local_minimum_is_not_an_alternative(self) -> None:
        """With two channels a second minimum of larger objective is reported apart."""
        xs = [-2.0 + 4.0 * i / 14 for i in range(15)]
        fit = cubic_gain_fit(
            xs,
            [(x**3 - 3 * x, 0.5 * x) for x in xs],
            cube_terms(1),
            error_covariance=[[1e-4, 0.0], [0.0, 1e-4]],
        )
        y0 = (1.9, -0.3)

        def objective(x: float) -> float:
            return (y0[0] - (x**3 - 3 * x)) ** 2 + (y0[1] - 0.5 * x) ** 2

        def slope(x: float) -> float:
            return -2 * (y0[0] - (x**3 - 3 * x)) * (3 * x**2 - 3) - (y0[1] - 0.5 * x)

        grid = [-2.0 + 4.0 * i / 4000 for i in range(4001)]
        minima = []
        for a, b in zip(grid[:-1], grid[1:], strict=True):
            if slope(a) < 0.0 <= slope(b):
                lo, hi = a, b
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    if slope(mid) < 0.0:
                        lo = mid
                    else:
                        hi = mid
                minima.append(0.5 * (lo + hi))
        self.assertEqual(len(minima), 2)
        minima.sort(key=objective)
        est = cubic_gain_inverse_prediction(
            fit, y0, [[1e-4, 0.0], [0.0, 1e-4]], weights=[[1.0, 0.0], [0.0, 1.0]]
        )
        self.assertAlmostEqual(est.x[0], minima[0], delta=1e-8)
        self.assertEqual(est.alternatives, ())
        self.assertEqual(len(est.worse_minima), 1)
        self.assertAlmostEqual(est.worse_minima[0][0], minima[1], delta=1e-8)
        self.assertAlmostEqual(est.objective, objective(minima[0]), delta=1e-12)
        self.assertGreater(objective(minima[1]), 10 * objective(minima[0]))
        self.assertTrue(est.unique)

    def test_equal_fit_is_judged_by_the_objective_not_by_the_readings(self) -> None:
        """A root worse by chi-square 15.7 is not equal, whatever the offset."""
        xs = [-2.0 + 3.2 * i / 12 for i in range(13)]
        k, s1, s2 = 0.0109, 1e-2, 1e-3
        sig = [[s1**2, 0.0], [0.0, s2**2]]
        x_true = cubic_roots(1.9)[0]
        for offset in (100.0, 0.0):
            fit = cubic_gain_fit(
                xs,
                [(x**3 - 3 * x, offset + k * x) for x in xs],
                cube_terms(1),
                error_covariance=sig,
            )
            y0 = (1.9, offset + k * x_true)

            def chi(
                x: float, y0: tuple[float, float] = y0, off: float = offset
            ) -> float:
                return ((y0[0] - (x**3 - 3 * x)) / s1) ** 2 + (
                    (y0[1] - off - k * x) / s2
                ) ** 2

            def slope(
                x: float, y0: tuple[float, float] = y0, off: float = offset
            ) -> float:
                return (
                    -(y0[0] - (x**3 - 3 * x)) * (3 * x * x - 3) / s1**2
                    - (y0[1] - off - k * x) * k / s2**2
                )

            minima = bisect_minima(slope, -2.0, 1.2, 3200)
            self.assertEqual(len(minima), 2)
            minima.sort(key=chi)
            est = cubic_gain_inverse_prediction(fit, y0, sig)
            self.assertAlmostEqual(est.x[0], x_true, delta=1e-8)
            self.assertAlmostEqual(minima[0], x_true, delta=1e-8)
            self.assertEqual(est.alternatives, ())
            self.assertEqual(len(est.worse_minima), 1)
            self.assertAlmostEqual(est.worse_minima[0][0], minima[1], delta=1e-8)
            self.assertGreater(chi(minima[1]), 15.0)
            self.assertLess(est.objective, 1e-15)
            self.assertTrue(est.reproduces_reading)
            self.assertTrue(est.unique)

    def test_rounding_level_ties_are_equal_and_small_gaps_are_not(self) -> None:
        """Mirror minima of equal objective are equal; a gap of 1e-5 is not."""
        xs = [-2.0 + 4.0 * i / 14 for i in range(15)]
        sig = [[1e-4, 0.0], [0.0, 1e-4]]
        fit = cubic_gain_fit(
            xs,
            [(x**3 - 3 * x, x * x) for x in xs],
            cube_terms(1),
            quadratic_terms=[(0, 0)],
            error_covariance=sig,
        )

        def chi(x: float, y0: tuple[float, float]) -> float:
            return ((y0[0] - (x**3 - 3 * x)) ** 2 + (y0[1] - x * x) ** 2) / 1e-4

        def slope_for(y0: tuple[float, float]) -> Callable[[float], float]:
            def slope(x: float) -> float:
                return (
                    -(y0[0] - (x**3 - 3 * x)) * (3 * x * x - 3)
                    - (y0[1] - x * x) * 2 * x
                )

            return slope

        tie = (0.0, 2.2)
        minima = [m for m in bisect_minima(slope_for(tie), -2.0, 2.0, 4000) if m < -1]
        est = cubic_gain_inverse_prediction(fit, tie, sig)
        self.assertEqual(len(est.alternatives), 1)
        self.assertAlmostEqual(abs(est.x[0]), abs(minima[0]), delta=1e-8)
        self.assertAlmostEqual(est.x[0], -est.alternatives[0][0], delta=1e-8)
        self.assertEqual(len(est.worse_minima), 1)
        self.assertFalse(est.unique)
        self.assertIn("2 local minima with equal fit", est.note)
        gap = (1e-9, 2.2)
        pair = sorted(
            m for m in bisect_minima(slope_for(gap), -2.0, 2.0, 4000) if abs(m) > 1
        )
        pair.sort(key=lambda m: chi(m, gap))
        self.assertGreater(chi(pair[1], gap) - chi(pair[0], gap), 1e-6)
        self.assertLess(chi(pair[1], gap) - chi(pair[0], gap), 1e-3)
        est2 = cubic_gain_inverse_prediction(fit, gap, sig)
        self.assertAlmostEqual(est2.x[0], pair[0], delta=1e-8)
        self.assertEqual(est2.alternatives, ())
        self.assertEqual(len(est2.worse_minima), 2)
        self.assertTrue(any(abs(m[0] - pair[1]) < 1e-8 for m in est2.worse_minima))

    def test_close_roots_are_kept_apart(self) -> None:
        """Roots 0.005 of the range apart are both reported on a fine grid."""
        xs = [-2.0 + 4.0 * i / 14 for i in range(15)]
        fit = cubic_gain_fit(
            xs, [x**3 - 3 * x for x in xs], cube_terms(1), error_covariance=[[1e-4]]
        )
        y = 2.0 - 3e-4
        est = cubic_gain_inverse_prediction(fit, (y,), [[1e-4]], grid_points=1001)
        found = sorted([est.x[0], *(a[0] for a in est.alternatives)])
        roots = cubic_roots(y)
        self.assertEqual(len(found), 3)
        self.assertAlmostEqual(roots[1] - roots[0], 0.02, delta=1e-3)
        for a, b in zip(found, roots, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-8)
        self.assertEqual(est.grid_points, 1001)

    def test_root_just_outside_the_range_is_outside(self) -> None:
        """A root 0.01 of the range beyond the end is not in the range."""
        xs = [-2.0 + 3.2 * i / 12 for i in range(13)]
        fit = cubic_gain_fit(
            xs, [x**3 + x for x in xs], cube_terms(1), error_covariance=[[1e-4]]
        )
        beyond = 1.2 + 0.01 * 3.2
        est = cubic_gain_inverse_prediction(fit, (beyond**3 + beyond,), [[1e-4]])
        self.assertAlmostEqual(est.x[0], beyond, delta=1e-8)
        self.assertFalse(est.in_range)
        self.assertFalse(est.unique)
        inside = 1.2 - 0.01 * 3.2
        est2 = cubic_gain_inverse_prediction(fit, (inside**3 + inside,), [[1e-4]])
        self.assertAlmostEqual(est2.x[0], inside, delta=1e-8)
        self.assertTrue(est2.in_range)
        self.assertTrue(est2.unique)

    def test_results_do_not_depend_on_the_units_of_x(self) -> None:
        """The curve in units of 1e-8, 1 and 1e4 gives the same roots and spread."""
        reference = None
        for unit in (1e-8, 1.0, 1e4):
            xs = [unit * (-2.0 + 3.2 * i / 12) for i in range(13)]
            fit = cubic_gain_fit(
                xs,
                [(x / unit) ** 3 - 3 * (x / unit) for x in xs],
                cube_terms(1),
                error_covariance=[[1e-4]],
            )
            est = cubic_gain_inverse_prediction(fit, (1.9,), [[1e-4]])
            near, far = (cubic_roots(1.9)[1], cubic_roots(1.9)[0])
            self.assertAlmostEqual(est.x[0] / unit, near, delta=1e-9)
            self.assertEqual(len(est.alternatives), 1)
            self.assertAlmostEqual(est.alternatives[0][0] / unit, far, delta=1e-9)
            self.assertEqual(est.worse_minima, ())
            self.assertTrue(est.converged and not est.unique)
            r = est.x[0] / unit
            self.assertAlmostEqual(r**3 - 3 * r, 1.9, delta=1e-9)
            spread = est.u_x[0] / unit
            if reference is None:
                reference = spread
            self.assertAlmostEqual(spread, reference, delta=1e-9 * reference)

    def test_unique_needs_a_complete_search(self) -> None:
        """No root in range, a truncated start list and an unconverged run."""
        mono = [-2.0 + 4.0 * i / 14 for i in range(15)]
        mfit = cubic_gain_fit(
            mono, [x**3 + x for x in mono], cube_terms(1), error_covariance=[[1e-4]]
        )
        out = cubic_gain_inverse_prediction(mfit, (30.0,), [[1e-4]])
        self.assertFalse(out.in_range)
        self.assertFalse(out.unique)
        self.assertIn("outside the range", out.note)
        fit = scalar_fit(-2.0, 1.2, 13)
        one = cubic_gain_inverse_prediction(fit, (1.9,), [[1e-4]], n_starts=1)
        self.assertEqual((one.grid_basins, one.scan_starts), (3, 1))
        self.assertEqual(one.alternatives, ())
        self.assertFalse(one.unique)
        self.assertIn("the grid has 3 basins and Newton was started from 1", one.note)
        two = cubic_gain_inverse_prediction(fit, (1.9,), [[1e-4]], n_starts=3)
        self.assertEqual(len(two.alternatives), 1)
        self.assertFalse(two.unique)
        good = cubic_gain_inverse_prediction(mfit, (1.5**3 + 1.5,), [[1e-4]])
        self.assertTrue(good.unique)
        self.assertEqual((good.grid_basins, good.unconverged_runs), (1, 0))
        with mock.patch.object(cubic_module, "_MAX_INVERSE_ITERATIONS", 1):
            slow = cubic_gain_inverse_prediction(mfit, (1.5**3 + 1.5,), [[1e-4]])
        self.assertGreaterEqual(slow.unconverged_runs, 1)
        self.assertFalse(slow.unique)
        self.assertIn("did not converge", slow.note)

    def test_a_minimum_with_a_residual_is_not_called_a_root(self) -> None:
        """A reading above the local maximum has no root for ``p = q``."""
        fit = scalar_fit(-2.0, 1.2, 13)
        est = cubic_gain_inverse_prediction(fit, (2.001,), [[1e-4]])
        self.assertAlmostEqual(est.x[0], -1.0, delta=1e-6)
        self.assertAlmostEqual(est.residual[0], 0.001, delta=1e-9)
        self.assertFalse(est.reproduces_reading)
        self.assertFalse(est.unique)
        self.assertNotIn("one root", est.note)
        self.assertIn("non-zero residual", est.note)
        exact = cubic_gain_inverse_prediction(fit, (1.999,), [[1e-4]])
        self.assertTrue(exact.reproduces_reading)

    def test_a_loose_tolerance_does_not_return_a_non_root(self) -> None:
        """The step term of the bound is second order: tolerance 1e-6 is safe."""
        fit = scalar_fit(-2.0, 2.2, 15)
        delta = 1e-6
        est = cubic_gain_inverse_prediction(
            fit, (2.0 + delta,), [[1e-16]], tolerance=1e-6
        )
        self.assertAlmostEqual(est.x[0], 2.0 + delta / 9.0, delta=1e-8)
        self.assertEqual(est.alternatives, ())
        self.assertEqual(len(est.worse_minima), 1)
        self.assertAlmostEqual(est.worse_minima[0][0], -1.0, delta=1e-6)
        self.assertTrue(est.reproduces_reading)

    def test_a_loose_tolerance_with_two_channels_keeps_the_better_root(self) -> None:
        """Two channels, tolerance 1e-5: the root of chi-square 0 beats the one of 1."""
        xs = [-2.0 + 3.2 * i / 12 for i in range(13)]
        roots = sorted(cubic_roots(1.9))
        u_low, u_high = roots[0], roots[1]
        s1, s2 = 1e-6, 1e-3
        k = s2 / abs(u_high - u_low)
        sig = [[s1**2, 0.0], [0.0, s2**2]]
        fit = cubic_gain_fit(
            xs,
            [(x**3 - 3 * x, 100.0 + k * x) for x in xs],
            cube_terms(1),
            error_covariance=sig,
        )
        y0 = (1.9, 100.0 + k * u_low)
        for tol in (1e-11, 1e-5):
            est = cubic_gain_inverse_prediction(fit, y0, sig, tolerance=tol)
            self.assertAlmostEqual(est.x[0], u_low, delta=1e-6)
            self.assertEqual(est.alternatives, ())
            self.assertEqual(len(est.worse_minima), 1)
            self.assertAlmostEqual(est.worse_minima[0][0], u_high, delta=1e-6)

    def test_runs_that_reproduce_the_reading_are_preferred(self) -> None:
        """Among equal-fit runs the one that reproduces the reading is chosen."""
        fit = scalar_fit(-2.0, 2.2, 15)
        # with the rounding bound inflated, the minimum at -1 (residual 1.3e-8,
        # nearer the start) is within the equal window of the root near 2,
        # but it does not reproduce the reading
        with mock.patch.object(cubic_module, "_ROUNDING_TERMS", 8e5):
            est = cubic_gain_inverse_prediction(
                fit, (2.0 + 1.3e-8,), [[1e-16]], start=(-0.9,)
            )
        self.assertAlmostEqual(est.x[0], 2.0 + 1.3e-8 / 9.0, delta=1e-9)
        self.assertEqual(est.alternatives, ())
        self.assertEqual(len(est.worse_minima), 1)
        self.assertAlmostEqual(est.worse_minima[0][0], -1.0, delta=1e-6)
        self.assertTrue(est.reproduces_reading)

    def test_an_unconverged_run_does_not_reproduce_the_reading(self) -> None:
        """A run stopped by the iteration cap is not an exact solution."""
        fit = scalar_fit(-2.0, 1.2, 13)
        with mock.patch.object(cubic_module, "_MAX_INVERSE_ITERATIONS", 1):
            for reading in (5.0, 1.9):
                est = cubic_gain_inverse_prediction(
                    fit, (reading,), [[1e-4]], scan=False
                )
                self.assertFalse(est.converged)
                self.assertFalse(est.reproduces_reading)
                self.assertFalse(est.unique)

    def test_coarse_grids_do_not_give_unique(self) -> None:
        """Seven quantities leave four grid points each, below the minimum of five."""
        rng = random.Random(4)
        q = 7
        xs = [tuple(rng.uniform(-1.0, 1.0) for _ in range(q)) for _ in range(24)]

        def mean(x: tuple[float, ...]) -> tuple[float, ...]:
            return tuple(x[j] + 0.1 * x[j] ** 3 for j in range(q))

        ident = [[1e-4 * (i == j) for j in range(q)] for i in range(q)]
        fit = cubic_gain_fit(
            xs, [mean(x) for x in xs], cube_terms(q), error_covariance=ident
        )
        x_true = tuple(rng.uniform(-0.8, 0.8) for _ in range(q))
        est = cubic_gain_inverse_prediction(fit, mean(x_true), ident)
        self.assertEqual(est.grid_points, 4)
        self.assertTrue(est.scanned and est.in_range and est.converged)
        self.assertEqual(est.alternatives, ())
        self.assertFalse(est.unique)
        self.assertIn("4 points per quantity, fewer than 5", est.note)
        for a, b in zip(est.x, x_true, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-8)

    def test_grid_is_capped_and_skipped_for_many_quantities(self) -> None:
        """The grid has at most 20000 points and is skipped above nine quantities."""
        rng = random.Random(2)
        xs3 = [tuple(rng.uniform(-1.0, 1.0) for _ in range(3)) for _ in range(20)]
        gain3 = ((1.0, 0.2, 0.0), (0.1, 0.9, 0.1), (0.0, 0.2, 1.1))
        ys3 = [
            tuple(
                sum(gain3[j][k] * x[k] for k in range(3)) + 0.05 * x[j] ** 3
                for j in range(3)
            )
            for x in xs3
        ]
        fit3 = cubic_gain_fit(
            xs3,
            ys3,
            cube_terms(3),
            error_covariance=[[1e-4 * (i == j) for j in range(3)] for i in range(3)],
        )
        x_true = (0.4, -0.5, 0.3)
        y3 = tuple(
            sum(gain3[j][k] * x_true[k] for k in range(3)) + 0.05 * x_true[j] ** 3
            for j in range(3)
        )
        est3 = cubic_gain_inverse_prediction(
            fit3, y3, [[1e-4 * (i == j) for j in range(3)] for i in range(3)]
        )
        self.assertEqual(est3.grid_points, 27)
        self.assertLessEqual(27**3, 20000)
        self.assertGreater(28**3, 20000)
        for a, b in zip(est3.x, x_true, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-8)
        # ten quantities: even three points per quantity exceed the cap
        q = 10
        xs = [tuple(rng.uniform(-1.0, 1.0) for _ in range(q)) for _ in range(30)]
        coupling = [
            [(1.0 if j == k else 0.05 / (1 + abs(j - k))) for k in range(q)]
            for j in range(q)
        ]

        def mean(x: tuple[float, ...]) -> tuple[float, ...]:
            return tuple(
                sum(coupling[j][k] * x[k] for k in range(q)) + 0.1 * x[j] ** 3
                for j in range(q)
            )

        ident = [[1e-4 * (i == j) for j in range(q)] for i in range(q)]
        fit10 = cubic_gain_fit(
            xs, [mean(x) for x in xs], cube_terms(q), error_covariance=ident
        )
        x10 = tuple(rng.uniform(-0.8, 0.8) for _ in range(q))
        est10 = cubic_gain_inverse_prediction(fit10, mean(x10), ident)
        self.assertFalse(est10.scanned)
        self.assertEqual(est10.grid_points, 0)
        self.assertIn("no scan", est10.note)
        self.assertTrue(est10.converged)
        for a, b in zip(est10.x, x10, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-8)


if __name__ == "__main__":
    unittest.main()
