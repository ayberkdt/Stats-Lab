"""Tests for matrix-gain multichannel calibration and a functional line prior.

No roadmap fixture covers these packages, so no ``FX-`` identifier is used; each
oracle is named in the test. Both formulas are derived here and therefore
checked by independent routes: the scalar calibration of
``uncertis.measurement.calibration.calibration`` for one channel (relative 1e-12), the
normal equations and the stacked linear map solved by a Gaussian elimination
written in this module, a dense central-difference Jacobian of the inversion,
exact dense Gaussian conditioning of the joint law of the line, the deviation
and the data, and seeded simulations compared with the nominal values within
their Monte Carlo standard errors.

References:
    [EQ-MEAS-CAL-060], [EQ-MEAS-CAL-061], [EQ-MEAS-CAL-062],
    [EQ-MEAS-CAL-063], [EQ-MEAS-CAL-064], [EQ-MEAS-CAL-065],
    [EQ-MEAS-CAL-066].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    functional_calibration_posterior,
    functional_prior_study,
    inverse_prediction,
    matrix_gain_coverage_study,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
    ols_line,
)

LINE_X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
LINE_Z = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8]

GAIN = ((2.0, 0.5), (-0.4, 1.5), (0.7, 0.9))
OFFSET = (0.3, -0.2, 0.1)
SIGMA_E = ((0.04, 0.01, 0.0), (0.01, 0.09, 0.02), (0.0, 0.02, 0.0625))
DESIGN = tuple((float(i % 4) - 1.5, float((i * 3) % 5) - 2.0) for i in range(12))


def rel(a: float, b: float) -> float:
    """Return the relative difference of two numbers.

    Args:
        a: First number.
        b: Second number.

    Returns:
        ``|a - b| / max(|b|, tiny)``.

    """
    return abs(a - b) / max(abs(b), 1e-300)


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a dense system by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution.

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


def mm(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply two dense matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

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

    """
    return [list(r) for r in zip(*a, strict=True)]


def draw_data(
    seed: int, n_rows: int = 12
) -> tuple[list[list[float]], list[list[float]]]:
    """Return standards and noisy readings of the three-channel instrument.

    Args:
        seed: Seed of the noise.
        n_rows: Number of standards.

    Returns:
        The references and the readings.

    """
    rng = random.Random(seed)
    xs = [list(DESIGN[i % len(DESIGN)]) for i in range(n_rows)]
    ys = []
    for x in xs:
        mean = [sum(GAIN[j][k] * x[k] for k in range(2)) + OFFSET[j] for j in range(3)]
        ys.append([m + 0.15 * rng.gauss(0.0, 1.0) for m in mean])
    return xs, ys


def weighted_inverse(
    gain: list[list[float]],
    offset: list[float],
    y0: list[float],
    w: list[list[float]],
) -> list[float]:
    """Return ``(G'WG)^-1 G'W (y0 - b)`` by dense elimination.

    Args:
        gain: Gain matrix.
        offset: Offsets.
        y0: Reading.
        w: Weights.

    Returns:
        The estimate of ``x``.

    """
    gt = tr(gain)
    gw = mm(gt, w)
    a = mm(gw, gain)
    s = [y0[i] - offset[i] for i in range(len(y0))]
    rhs = [sum(gw[i][j] * s[j] for j in range(len(s))) for i in range(len(gw))]
    return solve(a, rhs)


class MatrixGainTests(unittest.TestCase):
    """Matrix-gain calibration and inverse prediction."""

    def test_one_channel_equals_scalar_calibration(self) -> None:
        """ONE-CHANNEL: one channel equals the scalar line and its inversion."""
        scalar = ols_line(LINE_X, LINE_Z)
        fit = matrix_gain_fit(LINE_X, LINE_Z)
        self.assertLess(rel(fit.gain[0][0], scalar.slope), 1e-12)
        self.assertLess(rel(fit.offset[0], scalar.intercept), 1e-12)
        for i in range(2):
            for k in range(2):
                self.assertLess(
                    rel(fit.covariance[i][k], scalar.covariance[i][k]), 1e-12
                )
        ref = inverse_prediction(
            scalar.slope, scalar.intercept, scalar.covariance, 8.0, 0.3
        )
        got = matrix_gain_inverse_prediction(fit, [8.0], [[0.09]])
        self.assertLess(rel(got.x[0], ref.x), 1e-12)
        self.assertLess(rel(got.u_x[0], ref.u_first_order), 1e-12)
        self.assertLess(rel(got.reading_jacobian[0][0], ref.gradient[0]), 1e-12)
        self.assertLess(rel(got.parameter_jacobian[0][0], ref.gradient[2]), 1e-12)
        self.assertLess(rel(got.parameter_jacobian[0][1], ref.gradient[1]), 1e-12)

    def test_fit_equals_normal_equations_and_stacked_map(self) -> None:
        """NORMAL-EQUATIONS: coefficients and Sigma kron (X'X)^-1 by dense algebra."""
        xs, ys = draw_data(11)
        fit = matrix_gain_fit(xs, ys, error_covariance=SIGMA_E)
        n = len(xs)
        design = [row + [1.0] for row in xs]
        gram = mm(tr(design), design)
        # coefficients by eliminating the normal equations column by column
        coef = []
        for j in range(3):
            rhs = [sum(design[i][k] * ys[i][j] for i in range(n)) for k in range(3)]
            coef.append(solve(gram, rhs))
        for j in range(3):
            for k in range(2):
                self.assertLess(abs(fit.gain[j][k] - coef[j][k]), 1e-12)
            self.assertLess(abs(fit.offset[j] - coef[j][2]), 1e-12)
        # the stacked linear map T (theta = T vec(Y)) and cov = T (Sigma kron I) T'
        gram_inv = [
            solve(gram, [1.0 if i == k else 0.0 for i in range(3)]) for k in range(3)
        ]
        proj = mm(gram_inv, tr(design))  # 3 by n
        tmap = [[0.0] * (3 * n) for _ in range(9)]
        for j in range(3):
            for k in range(3):
                for i in range(n):
                    tmap[3 * j + k][j * n + i] = proj[k][i]
        big = [[0.0] * (3 * n) for _ in range(3 * n)]
        for j in range(3):
            for m in range(3):
                for i in range(n):
                    big[j * n + i][m * n + i] = SIGMA_E[j][m]
        dense = mm(mm(tmap, big), tr(tmap))
        worst = max(
            abs(dense[i][k] - fit.covariance[i][k]) / max(abs(dense[i][k]), 1e-3)
            for i in range(9)
            for k in range(9)
        )
        self.assertLess(worst, 1e-12)

    def test_jacobian_matches_dense_central_differences(self) -> None:
        """FD-JACOBIAN: the first-order Jacobians against central differences."""
        xs, ys = draw_data(5)
        fit = matrix_gain_fit(xs, ys)
        y0 = [0.9, 1.2, 1.6]
        sig0 = [[0.01, 0.0, 0.0], [0.0, 0.02, 0.003], [0.0, 0.003, 0.015]]
        w = [[1.0 / 0.01, 0.0, 0.0], [0.0, 60.0, -9.0], [0.0, -9.0, 70.0]]
        inv = matrix_gain_inverse_prediction(fit, y0, sig0, weights=w)
        self.assertGreater(max(abs(r) for r in inv.residual), 1e-3)
        gain = [list(r) for r in fit.gain]
        off = list(fit.offset)
        h = 1e-6
        worst = 0.0
        for j in range(3):
            for k in range(3):
                plus_g = [r[:] for r in gain]
                minus_g = [r[:] for r in gain]
                plus_o, minus_o = off[:], off[:]
                if k < 2:
                    plus_g[j][k] += h
                    minus_g[j][k] -= h
                else:
                    plus_o[j] += h
                    minus_o[j] -= h
                xp = weighted_inverse(plus_g, plus_o, y0, w)
                xm = weighted_inverse(minus_g, minus_o, y0, w)
                for i in range(2):
                    fd = (xp[i] - xm[i]) / (2 * h)
                    got = inv.parameter_jacobian[i][3 * j + k]
                    worst = max(worst, abs(fd - got) / max(abs(got), 1e-2))
        for j in range(3):
            yp, ym = y0[:], y0[:]
            yp[j] += h
            ym[j] -= h
            xp = weighted_inverse(gain, off, yp, w)
            xm = weighted_inverse(gain, off, ym, w)
            for i in range(2):
                fd = (xp[i] - xm[i]) / (2 * h)
                worst = max(
                    worst, abs(fd - inv.reading_jacobian[i][j]) / max(abs(fd), 1e-2)
                )
        self.assertLess(worst, 1e-6)
        # covariance is J C J' + M S M' computed densely
        jac = [list(r) for r in inv.parameter_jacobian]
        mred = [list(r) for r in inv.reading_jacobian]
        cov = mm(mm(jac, [list(r) for r in fit.covariance]), tr(jac))
        cy = mm(mm(mred, sig0), tr(mred))
        for i in range(2):
            for k in range(2):
                self.assertLess(abs(inv.covariance[i][k] - cov[i][k] - cy[i][k]), 1e-12)

    def test_weights_do_not_matter_for_square_gain(self) -> None:
        """SQUARE-GAIN: for p = q any weights give the same estimate and covariance."""
        rng = random.Random(3)
        xs = [[rng.uniform(-2, 2), rng.uniform(-2, 2)] for _ in range(10)]
        g = ((1.5, 0.4), (-0.3, 1.1))
        ys = [
            [
                sum(g[j][k] * x[k] for k in range(2)) + 0.2 + 0.1 * rng.gauss(0, 1)
                for j in range(2)
            ]
            for x in xs
        ]
        fit = matrix_gain_fit(xs, ys)
        sig0 = [[0.02, 0.004], [0.004, 0.03]]
        base = matrix_gain_inverse_prediction(fit, [1.1, 0.4], sig0)
        other = matrix_gain_inverse_prediction(
            fit, [1.1, 0.4], sig0, weights=[[3.0, 1.0], [1.0, 2.0]]
        )
        for i in range(2):
            self.assertLess(abs(base.x[i] - other.x[i]), 1e-12)
            for k in range(2):
                self.assertLess(
                    abs(base.covariance[i][k] - other.covariance[i][k]), 1e-12
                )

    def test_joint_region_coverage_known_error(self) -> None:
        """COVERAGE-KNOWN: simulated coverage of the joint region, three channels."""
        study = matrix_gain_coverage_study(
            GAIN,
            OFFSET,
            DESIGN,
            (0.4, -0.7),
            SIGMA_E,
            SIGMA_E,
            level=0.95,
            replications=1000,
            seed=20261203,
        )
        self.assertLess(abs(study.coverage - 0.95), 3.0 * study.mcse + 0.01)
        for i in range(2):
            ratio = (
                study.empirical_covariance[i][i] / study.mean_predicted_covariance[i][i]
            )
            self.assertLess(abs(ratio - 1.0), 0.16)

    def test_joint_region_coverage_estimated_error(self) -> None:
        """COVERAGE-ESTIMATED: error covariance estimated, conservative F radius."""
        study = matrix_gain_coverage_study(
            GAIN,
            OFFSET,
            DESIGN,
            (0.4, -0.7),
            SIGMA_E,
            SIGMA_E,
            level=0.95,
            replications=1000,
            estimate_error=True,
            seed=20261204,
        )
        # the F rule is conservative: at least nominal, not exact
        self.assertGreater(study.coverage, 0.95 - 3.0 * study.mcse)
        self.assertLess(study.coverage, 0.999)

    def test_invalid_inputs_are_rejected(self) -> None:
        """VALIDATION: shapes, singular designs and weights are rejected."""
        with self.assertRaises(ValueError):
            matrix_gain_fit([1.0, 2.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            matrix_gain_fit([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0])
        fit = matrix_gain_fit(LINE_X, LINE_Z)
        with self.assertRaises(ValueError):
            matrix_gain_inverse_prediction(fit, [1.0, 2.0], [[0.1]])
        with self.assertRaises(ValueError):
            matrix_gain_inverse_prediction(fit, [1.0], [[0.1]], weights=[[-1.0]])


def line_data() -> tuple[list[float], list[float]]:
    """Return a curved calibration set with a smooth deviation from a line.

    Returns:
        References and indications.

    """
    xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    zs = [
        1.0 + 1.5 * x + 0.6 * math.sin(0.9 * x) + 0.05 * ((-1) ** i)
        for i, x in enumerate(xs)
    ]
    return xs, zs


class FunctionalPriorTests(unittest.TestCase):
    """Line plus Gaussian-process deviation."""

    def test_zero_deviation_equals_bayesian_line(self) -> None:
        """ZERO-DEVIATION: tau^2 = 0 gives the line with known error scale."""
        sd = 0.2
        scalar = ols_line(LINE_X, LINE_Z)
        post = functional_calibration_posterior(LINE_X, LINE_Z, sd, 0.0, 2.0)
        k = sd**2 / (scalar.objective / scalar.dof)
        self.assertLess(rel(post.coefficients[0], scalar.slope), 1e-12)
        self.assertLess(rel(post.coefficients[1], scalar.intercept), 1e-12)
        cov = [[scalar.covariance[i][j] * k for j in range(2)] for i in range(2)]
        for i in range(2):
            for j in range(2):
                self.assertLess(
                    rel(post.coefficient_covariance[i][j], cov[i][j]), 1e-12
                )
        for point in (0.5, 3.3, 8.0):
            var_line = cov[0][0] * point**2 + 2 * cov[0][1] * point + cov[1][1]
            self.assertLess(rel(post.mean(point), scalar.predict(point)), 1e-12)
            self.assertLess(rel(post.variance(point), var_line), 1e-12)
        ref = inverse_prediction(scalar.slope, scalar.intercept, cov, 8.0, 0.3)
        got = post.inverse_prediction(8.0, 0.3)
        self.assertLess(rel(got.x, ref.x), 1e-12)
        self.assertLess(rel(got.u, ref.u_first_order), 1e-12)

    def test_posterior_equals_dense_gaussian_conditioning(self) -> None:
        """DENSE-CONDITIONING: mean, variance and covariance of the curve."""
        xs, zs = line_data()
        sds = [0.15, 0.2, 0.15, 0.25, 0.2, 0.15, 0.2, 0.3]
        tau2, ell = 0.5, 1.8
        m0 = (1.4, 0.7)
        pcov = ((4.0, 0.5), (0.5, 9.0))
        post = functional_calibration_posterior(
            xs, zs, sds, tau2, ell, prior_mean=m0, prior_covariance=pcov
        )
        pts = [0.4, 2.5, 3.1, 5.8, 8.5]
        n = len(xs)

        def kern(s: float, t: float) -> float:
            return tau2 * math.exp(-0.5 * ((s - t) / ell) ** 2)

        # Cov(f(s), f(t)) prior = s' P t' + k(s, t); Cov(f(s), z_i) likewise
        def hpt(s: float, t: float) -> float:
            h1, h2 = (s, 1.0), (t, 1.0)
            return sum(h1[a] * pcov[a][b] * h2[b] for a in range(2) for b in range(2))

        scov = [
            [
                hpt(xs[i], xs[j])
                + kern(xs[i], xs[j])
                + (sds[i] ** 2 if i == j else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        resid = [zs[i] - (m0[0] * xs[i] + m0[1]) for i in range(n)]
        w_resid = solve(scov, resid)
        cross = [[hpt(p, xs[i]) + kern(p, xs[i]) for i in range(n)] for p in pts]
        mean_dense = [
            m0[0] * p + m0[1] + sum(cross[a][i] * w_resid[i] for i in range(n))
            for a, p in enumerate(pts)
        ]
        solved = [solve(scov, [cross[a][i] for i in range(n)]) for a in range(len(pts))]
        cov_dense = [
            [
                hpt(pts[a], pts[b])
                + kern(pts[a], pts[b])
                - sum(cross[a][i] * solved[b][i] for i in range(n))
                for b in range(len(pts))
            ]
            for a in range(len(pts))
        ]
        cov_post = post.covariance(pts)
        for a, p in enumerate(pts):
            self.assertLess(rel(post.mean(p), mean_dense[a]), 1e-10)
            for b in range(len(pts)):
                self.assertLess(rel(cov_post[a][b], cov_dense[a][b]), 1e-9)

    def test_flat_prior_is_the_wide_prior_limit_and_gls(self) -> None:
        """FLAT-PRIOR: the flat posterior equals GLS and a very wide Gaussian prior."""
        xs, zs = line_data()
        sd, tau2, ell = 0.2, 0.4, 1.5
        flat = functional_calibration_posterior(xs, zs, sd, tau2, ell)
        wide = functional_calibration_posterior(
            xs,
            zs,
            sd,
            tau2,
            ell,
            prior_mean=(0.0, 0.0),
            prior_covariance=((1e10, 0.0), (0.0, 1e10)),
        )
        n = len(xs)
        sigma = [
            [
                tau2 * math.exp(-0.5 * ((xs[i] - xs[j]) / ell) ** 2)
                + (sd**2 if i == j else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        h = [[x, 1.0] for x in xs]
        sh = [solve(sigma, [h[i][c] for i in range(n)]) for c in range(2)]
        a_mat = [
            [sum(h[i][r] * sh[c][i] for i in range(n)) for c in range(2)]
            for r in range(2)
        ]
        sz = solve(sigma, zs)
        beta = solve(a_mat, [sum(h[i][r] * sz[i] for i in range(n)) for r in range(2)])
        self.assertLess(rel(flat.coefficients[0], beta[0]), 1e-10)
        self.assertLess(rel(flat.coefficients[1], beta[1]), 1e-10)
        self.assertLess(rel(wide.coefficients[0], flat.coefficients[0]), 1e-6)
        self.assertLess(rel(wide.variance(3.3), flat.variance(3.3)), 1e-6)

    def test_slope_is_the_derivative_of_the_mean(self) -> None:
        """DERIVATIVE: the analytic slope against central differences."""
        xs, zs = line_data()
        post = functional_calibration_posterior(xs, zs, 0.2, 0.5, 1.8)
        h = 1e-5
        for p in (0.3, 2.2, 4.9, 6.8):
            fd = (post.mean(p + h) - post.mean(p - h)) / (2 * h)
            self.assertLess(rel(post.slope(p), fd), 1e-8)

    def test_inverse_prediction_solves_the_mean_curve(self) -> None:
        """ROOT: m(x_hat) equals the new indication and u is the delta-method value."""
        xs, zs = line_data()
        post = functional_calibration_posterior(xs, zs, 0.2, 0.5, 1.8)
        got = post.inverse_prediction(7.5, 0.25)
        self.assertLess(abs(post.mean(got.x) - 7.5), 1e-12)
        expected = math.sqrt((post.variance(got.x) + 0.25**2) / post.slope(got.x) ** 2)
        self.assertLess(rel(got.u, expected), 1e-12)
        with self.assertRaises(ValueError):
            post.inverse_prediction(500.0, 0.25)

    def test_inverse_uncertainty_against_posterior_curve_sampling(self) -> None:
        """POSTERIOR-SAMPLING: the first-order u against root sd of sampled curves."""
        xs, zs = line_data()
        post = functional_calibration_posterior(xs, zs, 0.2, 0.5, 1.8)
        z0, uz = 7.5, 0.25
        got = post.inverse_prediction(z0, uz)
        grid = [got.x - 2.0 + 4.0 * i / 40 for i in range(41)]
        mean = [post.mean(g) for g in grid]
        chol = _chol_psd(post.covariance(grid))
        rng = random.Random(77)
        roots = []
        for _ in range(2500):
            w = [rng.gauss(0.0, 1.0) for _ in grid]
            path = [
                mean[i] + sum(chol[i][k] * w[k] for k in range(i + 1))
                for i in range(len(grid))
            ]
            target = z0 + rng.gauss(0.0, uz)
            root = None
            for i in range(len(grid) - 1):
                a, b = path[i] - target, path[i + 1] - target
                if a == 0.0 or a * b < 0.0:
                    root = grid[i] + (grid[i + 1] - grid[i]) * a / (a - b)
                    break
            if root is not None:
                roots.append(root)
        self.assertGreater(len(roots), 2400)
        m = sum(roots) / len(roots)
        sd = math.sqrt(sum((r - m) ** 2 for r in roots) / (len(roots) - 1))
        mcse = sd / math.sqrt(2.0 * (len(roots) - 1))
        self.assertLess(abs(sd - got.u), 4.0 * mcse + 0.02 * got.u)

    def test_simulation_from_the_prior(self) -> None:
        """PRIOR-DRAWS: standardised curve error and inverse coverage from the prior."""
        study = functional_prior_study(
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            3.5,
            0.2,
            0.3,
            1.8,
            (1.5, 1.0),
            ((0.01, 0.0), (0.0, 0.25)),
            replications=800,
            seed=20261205,
        )
        self.assertLess(abs(study.curve_z_mean), 3.5 / math.sqrt(study.replications))
        self.assertLess(
            abs(study.curve_z_variance - 1.0),
            3.5 * math.sqrt(2.0 / study.replications),
        )
        self.assertLess(
            abs(study.curve_coverage - 0.95), 3.0 * study.mcse_curve + 0.005
        )
        self.assertLess(
            abs(study.inverse_coverage - 0.95), 3.0 * study.mcse_inverse + 0.02
        )


def _chol_psd(a: tuple[tuple[float, ...], ...]) -> list[list[float]]:
    """Return a lower factor of a positive-semidefinite matrix.

    Args:
        a: Symmetric matrix.

    Returns:
        ``L`` with ``L L' = A`` up to rounding, tiny pivots set to zero.

    """
    n = len(a)
    lo = [[0.0] * n for _ in range(n)]
    for j in range(n):
        d = a[j][j] - sum(lo[j][k] ** 2 for k in range(j))
        lo[j][j] = math.sqrt(d) if d > 1e-12 else 0.0
        for i in range(j + 1, n):
            s = a[i][j] - sum(lo[i][k] * lo[j][k] for k in range(j))
            lo[i][j] = s / lo[j][j] if lo[j][j] > 0.0 else 0.0
    return lo


if __name__ == "__main__":
    unittest.main()
