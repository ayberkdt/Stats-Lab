"""Tests for errors in the reference vectors of the multichannel gain model.

The package also covers estimated deviation scales of the functional prior.

Expected numbers come from the roadmap fixture ``FX-05-DEMING`` (stored
digits compared within half a unit of the last digit) or from independent
routes written in this module: the existing least-squares matrix-gain fit and
the existing scalar Deming and York lines for the reductions, a dense joint
likelihood of the coefficients and the true reference vectors with a
finite-difference Hessian and its Schur complement, a dense Gauss-Newton
information, a dense central-difference Jacobian of the inversion, a dense
Gaussian marginal density of the indications written with an elimination of
this module, finite differences of the marginal likelihood, a grid of the
marginal likelihood and the score identity by simulation. Monte Carlo is an
independent check within a few standard errors with fixed seeds, never an
expected value. The roadmap has no fixture for either formula, so no other
``FX-`` identifier is used.

References:
    [EQ-MEAS-CAL-070], [EQ-MEAS-CAL-071], [EQ-MEAS-CAL-072],
    [EQ-MEAS-CAL-073], [EQ-MEAS-CAL-074], [EQ-MEAS-CAL-075],
    [EQ-MEAS-CAL-076], [EQ-MEAS-CAL-077], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    EivGainFit,
    deming_line,
    eiv_gain_coverage_study,
    eiv_gain_expected_information,
    eiv_gain_fit,
    eiv_gain_gradient,
    eiv_gain_inverse_prediction,
    eiv_gain_negative_log_likelihood,
    eiv_gain_observed_information,
    estimate_functional_scales,
    functional_calibration_posterior,
    functional_inverse_with_estimated_scales,
    functional_log_marginal_gradient,
    functional_log_marginal_likelihood,
    functional_scale_study,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
    york_line,
)

DEMING_X = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
DEMING_Y = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]

GAIN = ((2.0, 0.5), (-0.4, 1.5), (0.7, 0.9))
OFFSET = (0.3, -0.2, 0.1)
SIGMA_E = ((0.04, 0.01, 0.0), (0.01, 0.09, 0.02), (0.0, 0.02, 0.0625))
SIGMA_X = ((0.08, 0.02), (0.02, 0.10))
SIGMA_0 = ((0.04, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.04))
DESIGN = tuple(
    (((i * 7) % 12) / 4.0 - 1.4, ((i * 5) % 11) / 4.0 - 1.2) for i in range(12)
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a dense system by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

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
    """Return the inverse of a dense matrix by column solves.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    n = len(a)
    cols = [solve(a, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def logdet(a: list[list[float]]) -> float:
    """Return ``log det`` of a positive-definite matrix by elimination.

    Args:
        a: Square positive-definite matrix.

    Returns:
        The sum of the logarithms of the pivots.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    n = len(a)
    m = [list(r) for r in a]
    out = 0.0
    for c in range(n):
        out += math.log(m[c][c])
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n):
                m[r][k] -= f * m[c][k]
    return out


def mm(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply two dense matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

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
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return [list(r) for r in zip(*a, strict=True)]


def lower(c: tuple[tuple[float, ...], ...]) -> list[list[float]]:
    """Return the lower Cholesky factor of a small positive-definite matrix.

    Args:
        c: Positive-definite matrix.

    Returns:
        The factor ``L`` with ``L L' = C``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    n = len(c)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = c[i][j] - sum(out[i][k] * out[j][k] for k in range(j))
            out[i][j] = math.sqrt(s) if i == j else s / out[j][j]
    return out


def draw_standards(
    seed: int, n: int = 12
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Return true vectors, measured vectors and readings of a 3 by 2 instrument.

    Args:
        seed: Seed of the errors.
        n: Number of standards.

    Returns:
        The true reference vectors, the measured ones and the readings.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    lx, le = lower(SIGMA_X), lower(SIGMA_E)
    true_x = [list(DESIGN[i % len(DESIGN)]) for i in range(n)]
    xm, ys = [], []
    for xi in true_x:
        zx = [rng.gauss(0.0, 1.0) for _ in range(2)]
        ze = [rng.gauss(0.0, 1.0) for _ in range(3)]
        xm.append(
            [xi[a] + sum(lx[a][k] * zx[k] for k in range(a + 1)) for a in range(2)]
        )
        mean = [sum(GAIN[j][k] * xi[k] for k in range(2)) + OFFSET[j] for j in range(3)]
        ys.append(
            [mean[j] + sum(le[j][k] * ze[k] for k in range(j + 1)) for j in range(3)]
        )
    return true_x, xm, ys


def joint_nll(
    gain: list[list[float]],
    offset: list[float],
    xi: list[list[float]],
    x: list[list[float]],
    y: list[list[float]],
    sx: tuple[tuple[float, ...], ...],
    se: tuple[tuple[float, ...], ...],
) -> float:
    """Return the joint negative log-likelihood of coefficients and true vectors.

    ``(1/2) sum [(y - G xi - b)' Se^-1 (y - G xi - b) + (x - xi)' Sx^-1 (x - xi)]``
    written with dense inverses of this module, constants omitted.

    Args:
        gain: Gain matrix.
        offset: Offsets.
        xi: True reference vectors.
        x: Measured reference vectors.
        y: Readings.
        sx: Reference covariance.
        se: Error covariance.

    Returns:
        The value.

    References:
        [EQ-MEAS-CAL-070].

    """
    se_inv = inv([list(r) for r in se])
    sx_inv = inv([list(r) for r in sx])
    total = 0.0
    for i, yi in enumerate(y):
        u = [
            yi[j] - sum(gain[j][k] * xi[i][k] for k in range(len(xi[i]))) - offset[j]
            for j in range(len(yi))
        ]
        d = [x[i][k] - xi[i][k] for k in range(len(xi[i]))]
        total += sum(
            u[a] * se_inv[a][b] * u[b] for a in range(len(u)) for b in range(len(u))
        )
        total += sum(
            d[a] * sx_inv[a][b] * d[b] for a in range(len(d)) for b in range(len(d))
        )
    return 0.5 * total


def stack_theta(
    gain: tuple[tuple[float, ...], ...], offset: tuple[float, ...]
) -> list[float]:
    """Return the stacked coefficients channel by channel.

    Args:
        gain: Gain matrix.
        offset: Offsets.

    Returns:
        ``(G[0], b[0], G[1], b[1], ...)``.

    References:
        [EQ-MEAS-CAL-071]. No mathematical equation is evaluated.

    """
    out: list[float] = []
    for row, b in zip(gain, offset, strict=True):
        out.extend(row)
        out.append(b)
    return out


def split_theta(
    theta: list[float], p: int, q: int
) -> tuple[list[list[float]], list[float]]:
    """Return the gain and the offsets of stacked coefficients.

    Args:
        theta: Stacked coefficients.
        p: Number of channels.
        q: Number of quantities.

    Returns:
        The gain and the offsets.

    References:
        [EQ-MEAS-CAL-071]. No mathematical equation is evaluated.

    """
    w = q + 1
    return (
        [[theta[j * w + k] for k in range(q)] for j in range(p)],
        [theta[j * w + q] for j in range(p)],
    )


def fd_hessian(f: object, v: list[float], h: float) -> list[list[float]]:
    """Return the central-difference Hessian of a scalar function.

    Args:
        f: Function of a list of floats.
        v: Point.
        h: Step.

    Returns:
        The symmetric matrix of second differences.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    func = f  # type: ignore[assignment]
    n = len(v)

    def at(i: int, si: float, j: int, sj: float) -> float:
        """Return ``f`` at ``v`` shifted in two coordinates.

        Args:
            i: First coordinate.
            si: Shift in units of ``h``.
            j: Second coordinate.
            sj: Shift in units of ``h``.

        Returns:
            The function value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        w = list(v)
        w[i] += si * h
        w[j] += sj * h
        return func(w)  # type: ignore[operator, no-any-return]

    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            if i == j:
                val = (at(i, 1, i, 0) - 2.0 * func(list(v)) + at(i, -1, i, 0)) / h**2  # type: ignore[operator]
            else:
                val = (
                    at(i, 1, j, 1)
                    - at(i, 1, j, -1)
                    - at(i, -1, j, 1)
                    + at(i, -1, j, -1)
                ) / (4.0 * h * h)
            out[i][j] = out[j][i] = val
    return out


def max_rel(a: list[list[float]], b: list[list[float]]) -> float:
    """Return the largest entry difference relative to the largest entry.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        ``max |a - b| / max |b|``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    scale = max(abs(v) for row in b for v in row)
    return (
        max(
            abs(x - y)
            for ra, rb in zip(a, b, strict=True)
            for x, y in zip(ra, rb, strict=True)
        )
        / scale
    )


class EivGainTests(unittest.TestCase):
    """Errors in the reference vectors of the matrix-gain model."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, rel: float) -> None:
        """Assert a relative difference with a tiny absolute floor.

        Args:
            actual: Computed value.
            expected: Recomputed value.
            rel: Relative tolerance.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * max(abs(expected), 1e-300) + 1e-300,
            msg=f"{actual} vs {expected}",
        )

    def test_fx_05_deming_scalar_line(self) -> None:
        """FX-05-DEMING: equal error variances give the first principal axis."""
        fit = eiv_gain_fit(DEMING_X, DEMING_Y, 1.0, [[1.0]])
        self.assertTrue(fit.converged)
        self.assertStored(fit.gain[0][0], "0.9730548324")
        self.assertStored(fit.offset[0], "0.1594268835")

    def test_fx_05_deming_exact_references_is_ols(self) -> None:
        """FX-05-DEMING: no error in the references gives the OLS slope."""
        fit = eiv_gain_fit(DEMING_X, DEMING_Y, 0.0, [[1.0]])
        self.assertStored(fit.gain[0][0], "0.967332451")
        tiny = eiv_gain_fit(DEMING_X, DEMING_Y, 1e-10, [[1.0]])
        self.assertLessEqual(abs(tiny.gain[0][0] - 0.967332451), 1e-8)

    def test_scalar_line_equals_deming_and_york(self) -> None:
        """One channel: the Deming slope for a ratio and the York line."""
        ratio = 0.25 / 0.09
        fit = eiv_gain_fit(DEMING_X, DEMING_Y, 0.09, [[0.25]])
        ref = deming_line(DEMING_X, DEMING_Y, ratio)
        self.assertRel(fit.gain[0][0], ref.slope, 1e-12)
        self.assertRel(fit.offset[0], ref.intercept, 1e-11)
        ux = [0.3, 0.2, 0.4, 0.3, 0.25, 0.35, 0.3, 0.2]
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        z = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.5]
        fit2 = eiv_gain_fit(x, z, [u * u for u in ux], [[0.25]])
        york = york_line(x, z, ux, [0.5] * 8)
        self.assertRel(fit2.gain[0][0], york.slope, 1e-12)
        self.assertRel(fit2.offset[0], york.intercept, 1e-11)
        assert york.covariance is not None
        self.assertRel(fit2.covariance[0][0], york.covariance[0][0], 1e-10)
        self.assertRel(fit2.covariance[0][1], york.covariance[0][1], 1e-10)
        self.assertRel(fit2.covariance[1][1], york.covariance[1][1], 1e-10)

    def test_zero_reference_covariance_equals_matrix_gain(self) -> None:
        """Zero reference covariance equals the stated-covariance matrix-gain fit."""
        _, xm, ys = draw_standards(3)
        fit = eiv_gain_fit(xm, ys, ((0.0, 0.0), (0.0, 0.0)), SIGMA_E)
        ref = matrix_gain_fit(xm, ys, error_covariance=SIGMA_E)
        for j in range(3):
            self.assertRel(fit.offset[j], ref.offset[j], 1e-12)
            for k in range(2):
                self.assertRel(fit.gain[j][k], ref.gain[j][k], 1e-12)
        for i in range(9):
            for k in range(9):
                self.assertLessEqual(
                    abs(fit.covariance[i][k] - ref.covariance[i][k]),
                    1e-12
                    * abs(ref.covariance[i][i]) ** 0.5
                    * abs(ref.covariance[k][k]) ** 0.5,
                )
        a = eiv_gain_inverse_prediction(fit, (0.5, 0.2, 0.4), SIGMA_0)
        b = matrix_gain_inverse_prediction(ref, (0.5, 0.2, 0.4), SIGMA_0)
        for k in range(2):
            self.assertRel(a.x[k], b.x[k], 1e-12)
            for m in range(2):
                self.assertRel(a.covariance[k][m], b.covariance[k][m], 1e-11)
        for row, measured in zip(fit.true_x, xm, strict=True):
            for k in range(2):
                self.assertRel(row[k], measured[k], 1e-12)

    def test_reference_covariance_forms_agree(self) -> None:
        """A common matrix, a list of equal matrices and a scalar give one fit."""
        _, xm, ys = draw_standards(4, n=10)
        one = eiv_gain_fit(xm, ys, SIGMA_X, SIGMA_E)
        many = eiv_gain_fit(xm, ys, [SIGMA_X] * 10, SIGMA_E)
        self.assertEqual(one.gain, many.gain)
        scalar = eiv_gain_fit([r[0] for r in xm], [r[0] for r in ys], 0.08, [[0.04]])
        flat = eiv_gain_fit(
            [r[0] for r in xm], [r[0] for r in ys], [0.08] * 10, [[0.04]]
        )
        self.assertEqual(scalar.gain, flat.gain)
        with self.assertRaises(ValueError):
            eiv_gain_fit(xm, ys, [SIGMA_X] * 9, SIGMA_E)
        with self.assertRaises(ValueError):
            eiv_gain_fit(xm, ys, 0.08, SIGMA_E)
        with self.assertRaises(ValueError):
            eiv_gain_fit(xm, ys, ((0.08, 0.02), (0.03, 0.1)), SIGMA_E)
        with self.assertRaises(ValueError):
            eiv_gain_fit(
                xm, ys, SIGMA_X, ((0.04, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.1))
            )

    def test_joint_likelihood_minimum_and_schur_complement(self) -> None:
        """Dense joint Hessian: Schur complement equals the observed information."""
        _, xm, ys = draw_standards(5, n=8)
        sx = ((0.09, 0.02), (0.02, 0.12))
        se = ((0.05, 0.01), (0.01, 0.06))
        y2 = [r[:2] for r in ys]
        fit = eiv_gain_fit(xm, y2, sx, se)
        self.assertTrue(fit.converged)
        theta = stack_theta(fit.gain, fit.offset)
        m, n, q, p = 6, 8, 2, 2
        v0 = theta + [c for row in fit.true_x for c in row]

        def joint(v: list[float]) -> float:
            """Return the joint objective at a stacked vector.

            Args:
                v: Coefficients followed by the true vectors.

            Returns:
                The joint negative log-likelihood.

            References:
                [EQ-MEAS-CAL-070].

            """
            g, b = split_theta(v[:m], p, q)
            xi = [v[m + i * q : m + (i + 1) * q] for i in range(n)]
            return joint_nll(g, b, xi, xm, y2, sx, se)

        self.assertRel(joint(v0), fit.negative_log_likelihood, 1e-12)
        h = fd_hessian(joint, v0, 1e-3)
        a = [row[:m] for row in h[:m]]
        bmat = [row[m:] for row in h[:m]]
        d = [row[m:] for row in h[m:]]
        schur = [
            [
                a[i][j]
                - sum(
                    bmat[i][s] * w
                    for s, w in enumerate(solve(d, [bmat[j][t] for t in range(len(d))]))
                )
                for j in range(m)
            ]
            for i in range(m)
        ]
        err = max_rel(schur, [list(r) for r in fit.observed_information])
        self.assertLess(err, 1e-5, msg=f"{err}")
        # the joint gradient vanishes: central differences of the joint objective
        for i in range(len(v0)):
            up, dn = list(v0), list(v0)
            up[i] += 1e-6
            dn[i] -= 1e-6
            self.assertLess(abs(joint(up) - joint(dn)) / 2e-6, 1e-6)

    def test_profile_hessian_and_gradient_at_arbitrary_coefficients(self) -> None:
        """Closed-form gradient and Hessian equal finite differences off the optimum."""
        _, xm, ys = draw_standards(6, n=9)
        theta = [2.1, 0.4, 0.25, -0.5, 1.4, -0.15, 0.6, 1.0, 0.05]

        def nll(v: list[float]) -> float:
            """Return the profile objective at stacked coefficients.

            Args:
                v: Stacked coefficients.

            Returns:
                The objective.

            References:
                [EQ-MEAS-CAL-070].

            """
            g, b = split_theta(v, 3, 2)
            return eiv_gain_negative_log_likelihood(g, b, xm, ys, SIGMA_X, SIGMA_E)

        g, b = split_theta(theta, 3, 2)
        grad = eiv_gain_gradient(g, b, xm, ys, SIGMA_X, SIGMA_E)
        for i in range(9):
            up, dn = list(theta), list(theta)
            up[i] += 1e-6
            dn[i] -= 1e-6
            fd = (nll(up) - nll(dn)) / 2e-6
            self.assertLessEqual(abs(fd - grad[i]), 1e-6 * max(1.0, abs(fd)))
        hess = eiv_gain_observed_information(g, b, xm, ys, SIGMA_X, SIGMA_E)
        fdh = fd_hessian(nll, theta, 1e-3)
        err = max_rel([list(r) for r in hess], fdh)
        self.assertLess(err, 1e-5, msg=f"{err}")

    def test_expected_information_is_schur_complement_of_gauss_newton(self) -> None:
        """Dense Gauss-Newton information of coefficients and true vectors."""
        _, xm, ys = draw_standards(7, n=8)
        sx = ((0.09, 0.02), (0.02, 0.12))
        se3 = SIGMA_E
        fit = eiv_gain_fit(xm, ys, sx, se3)
        n, q, p = 8, 2, 3
        m = p * (q + 1)
        size = m + n * q
        info = [[0.0] * size for _ in range(size)]
        se_inv = inv([list(r) for r in se3])
        sx_inv = inv([list(r) for r in sx])
        for i in range(n):
            xi = fit.true_x[i]
            jac = [[0.0] * size for _ in range(p)]
            for j in range(p):
                for k in range(q):
                    jac[j][j * (q + 1) + k] = xi[k]
                jac[j][j * (q + 1) + q] = 1.0
                for k in range(q):
                    jac[j][m + i * q + k] = fit.gain[j][k]
            quad = mm(mm(tr(jac), se_inv), jac)
            for a in range(size):
                for b in range(size):
                    info[a][b] += quad[a][b]
            for a in range(q):
                for b in range(q):
                    info[m + i * q + a][m + i * q + b] += sx_inv[a][b]
        a = [row[:m] for row in info[:m]]
        bmat = [row[m:] for row in info[:m]]
        d = [row[m:] for row in info[m:]]
        schur = [
            [
                a[i][j]
                - sum(
                    bmat[i][s] * w
                    for s, w in enumerate(solve(d, [bmat[j][t] for t in range(len(d))]))
                )
                for j in range(m)
            ]
            for i in range(m)
        ]
        expected = [list(r) for r in fit.expected_information]
        self.assertLess(max_rel(schur, expected), 1e-10)
        free = eiv_gain_expected_information(fit.gain, fit.offset, xm, ys, sx, se3)
        self.assertEqual(free, fit.expected_information)
        cov = inv(expected)
        self.assertLess(max_rel([list(r) for r in fit.covariance], cov), 1e-9)

    def test_inverse_prediction_against_dense_jacobian(self) -> None:
        """First-order covariance equals a central-difference Jacobian sandwich."""
        _, xm, ys = draw_standards(8)
        fit = eiv_gain_fit(xm, ys, SIGMA_X, SIGMA_E)
        y0 = [0.9, -0.3, 0.7]
        inverse = eiv_gain_inverse_prediction(fit, y0, SIGMA_0)
        w = [[1.0 / 0.04 if i == j else 0.0 for j in range(3)] for i in range(3)]

        def estimate(theta: list[float], yy: list[float]) -> list[float]:
            """Return the weighted least-squares inverse for given inputs.

            Args:
                theta: Stacked coefficients.
                yy: New reading.

            Returns:
                ``(G'WG)^-1 G'W (y0 - b)``.

            References:
                [EQ-MEAS-CAL-072].

            """
            g, b = split_theta(theta, 3, 2)
            gw = mm(tr(g), w)
            s = [yy[j] - b[j] for j in range(3)]
            return solve(
                mm(gw, g), [sum(gw[i][j] * s[j] for j in range(3)) for i in range(2)]
            )

        theta = stack_theta(fit.gain, fit.offset)
        x0 = estimate(theta, y0)
        for k in range(2):
            self.assertRel(inverse.x[k], x0[k], 1e-12)
        jt = []
        for i in range(9):
            up, dn = list(theta), list(theta)
            up[i] += 1e-6
            dn[i] -= 1e-6
            jt.append(
                [
                    (a - c) / 2e-6
                    for a, c in zip(estimate(up, y0), estimate(dn, y0), strict=True)
                ]
            )
        jy = []
        for i in range(3):
            up, dn = list(y0), list(y0)
            up[i] += 1e-6
            dn[i] -= 1e-6
            jy.append(
                [
                    (a - c) / 2e-6
                    for a, c in zip(
                        estimate(theta, up), estimate(theta, dn), strict=True
                    )
                ]
            )
        cov_t = [list(r) for r in fit.covariance]
        jtt = tr(jt)
        part1 = mm(mm(jtt, cov_t), jt)
        jyt = tr(jy)
        part2 = mm(mm(jyt, [list(r) for r in SIGMA_0]), jy)
        dense = [[part1[a][b] + part2[a][b] for b in range(2)] for a in range(2)]
        self.assertLess(max_rel([list(r) for r in inverse.covariance], dense), 1e-8)
        self.assertGreater(inverse.covariance[0][0], 0.0)

    def test_one_channel_inverse_equals_scalar_budget(self) -> None:
        """One channel: ``(u_z^2 + var b + 2 x cov + x^2 var a) / a^2``."""
        fit = eiv_gain_fit(DEMING_X, DEMING_Y, 0.09, [[0.25]])
        z0, uz = 4.0, 0.3
        inverse = eiv_gain_inverse_prediction(fit, [z0], [[uz * uz]])
        a, b = fit.gain[0][0], fit.offset[0]
        x = (z0 - b) / a
        c = fit.covariance
        var = (uz * uz + c[1][1] + 2.0 * x * c[0][1] + x * x * c[0][0]) / (a * a)
        self.assertRel(inverse.x[0], x, 1e-12)
        self.assertRel(inverse.covariance[0][0], var, 1e-11)

    def test_seeded_coverage_and_naive_bias(self) -> None:
        """Coverage of the joint region against the fit that ignores the errors."""
        sx = ((0.15, 0.03), (0.03, 0.18))
        study = eiv_gain_coverage_study(
            GAIN[:2],
            OFFSET[:2],
            DESIGN[:10],
            sx,
            ((0.04, 0.01), (0.01, 0.09)),
            (0.4, -0.6),
            ((0.04, 0.0), (0.0, 0.04)),
            replications=100,
            seed=21,
        )
        self.assertEqual(study.not_converged, 0)
        nominal_se = math.sqrt(0.95 * 0.05 / study.replications)
        self.assertLessEqual(abs(study.coverage - 0.95), 3.5 * nominal_se)
        self.assertGreater(study.coverage - study.naive_coverage, 0.10)
        self.assertLess(study.naive_coverage, 0.95 - 3.0 * study.naive_mcse)
        for k in range(2):
            ratio = (
                study.mean_predicted_covariance[k][k] / study.empirical_covariance[k][k]
            )
            self.assertTrue(0.6 < ratio < 1.5, msg=f"{ratio}")
        self.assertGreater(
            max(
                abs(b) / s
                for b, s in zip(study.naive_bias, study.naive_bias_mcse, strict=True)
            ),
            max(abs(b) / s for b, s in zip(study.bias, study.bias_mcse, strict=True)),
        )

    def test_invalid_inputs(self) -> None:
        """Too few standards and invalid shapes are refused."""
        with self.assertRaises(ValueError):
            eiv_gain_fit([1.0, 2.0, 3.0], [1.0, 2.0, 3.1], 0.1, [[0.1]], tolerance=0.0)
        with self.assertRaises(ValueError):
            eiv_gain_fit([1.0, 2.0], [1.0, 2.0], 0.1, [[0.1]])
        with self.assertRaises(ValueError):
            eiv_gain_fit([1.0, 2.0, 3.0], [1.0, 2.0], 0.1, [[0.1]])
        with self.assertRaises(ValueError):
            eiv_gain_gradient(
                [[1.0, 2.0]], [0.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.1, [[0.1]]
            )
        fit: EivGainFit = eiv_gain_fit(DEMING_X, DEMING_Y, 0.09, [[0.25]])
        with self.assertRaises(ValueError):
            fit.predict([1.0, 2.0])
        self.assertAlmostEqual(
            fit.predict([2.0])[0], 2.0 * fit.gain[0][0] + fit.offset[0], places=14
        )


def mean_dataset(
    seed: int,
    tau2: float,
    ell: float,
    n: int = 10,
    sd: float = 0.1,
) -> tuple[list[float], list[float]]:
    """Return a line plus a Gaussian-process deviation plus noise.

    Args:
        seed: Seed.
        tau2: Variance of the deviation.
        ell: Length scale.
        n: Number of standards.
        sd: Noise standard deviation.

    Returns:
        The reference values and the indications.

    References:
        [EQ-MEAS-CAL-074]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    x = [float(i) for i in range(n)]
    k = tuple(
        tuple(
            tau2 * math.exp(-0.5 * ((a - b) / ell) ** 2) + (1e-10 if i == j else 0.0)
            for j, b in enumerate(x)
        )
        for i, a in enumerate(x)
    )
    lf = lower(k)
    w = [rng.gauss(0.0, 1.0) for _ in x]
    g = [sum(lf[i][c] * w[c] for c in range(i + 1)) for i in range(n)]
    z = [1.0 + 0.8 * xi + gi + rng.gauss(0.0, sd) for xi, gi in zip(x, g, strict=True)]
    return x, z


def dense_marginal(
    x: list[float],
    z: list[float],
    sd: float,
    tau2: float,
    ell: float,
    m0: tuple[float, float],
    pc: list[list[float]],
) -> float:
    """Return the Gaussian log density of the indications by dense algebra.

    ``z ~ N(H m0, K + sd^2 I + H P H')``.

    Args:
        x: Reference values.
        z: Indications.
        sd: Error standard deviation.
        tau2: Variance of the deviation.
        ell: Length scale.
        m0: Prior mean of the line.
        pc: Prior covariance of the line.

    Returns:
        The log density.

    References:
        [EQ-MEAS-CAL-074].

    """
    n = len(x)
    c = [
        [
            tau2 * math.exp(-0.5 * ((x[i] - x[j]) / ell) ** 2)
            + (sd * sd if i == j else 0.0)
            + sum(
                [x[i], 1.0][a] * pc[a][b] * [x[j], 1.0][b]
                for a in range(2)
                for b in range(2)
            )
            for j in range(n)
        ]
        for i in range(n)
    ]
    r = [z[i] - m0[0] * x[i] - m0[1] for i in range(n)]
    s = solve(c, r)
    quad = sum(a * b for a, b in zip(r, s, strict=True))
    return -0.5 * (quad + logdet(c) + n * math.log(2.0 * math.pi))


class FunctionalScaleTests(unittest.TestCase):
    """Estimated deviation scales of the functional prior."""

    PRIOR = {"prior_mean": (0.5, 0.0), "prior_covariance": ((1.0, 0.0), (0.0, 4.0))}

    def test_gaussian_prior_marginal_equals_dense_density(self) -> None:
        """Marginal likelihood with a line prior equals the dense Gaussian density."""
        x, z = mean_dataset(11, 0.09, 2.5)
        value = functional_log_marginal_likelihood(x, z, 0.1, 0.12, 2.0, **self.PRIOR)
        dense = dense_marginal(
            x, z, 0.1, 0.12, 2.0, (0.5, 0.0), [[1.0, 0.0], [0.0, 4.0]]
        )
        self.assertLessEqual(abs(value - dense), 1e-10 * max(1.0, abs(dense)))

    def test_flat_prior_is_limit_of_wide_prior(self) -> None:
        """Flat-prior likelihood is the wide-prior one plus log kappa."""
        x, z = mean_dataset(12, 0.09, 2.5)
        flat = functional_log_marginal_likelihood(x, z, 0.1, 0.12, 2.0)
        for kappa, tol in ((1e4, 2e-3), (1e6, 2e-5)):
            wide = dense_marginal(
                x, z, 0.1, 0.12, 2.0, (0.0, 0.0), [[kappa, 0.0], [0.0, kappa]]
            )
            self.assertLess(abs(flat - (wide + math.log(kappa))), tol, msg=f"{kappa}")

    def test_gradient_equals_central_differences(self) -> None:
        """Analytic gradient in the log scales, both prior types."""
        x, z = mean_dataset(13, 0.09, 2.5)
        for opts in ({}, self.PRIOR):
            for tau2, ell in ((0.12, 2.0), (0.9, 1.1), (0.02, 6.0)):
                grad = functional_log_marginal_gradient(x, z, 0.1, tau2, ell, **opts)  # type: ignore[arg-type]
                h = 1e-5
                a = functional_log_marginal_likelihood(
                    x,
                    z,
                    0.1,
                    tau2 * math.exp(h),
                    ell,
                    **opts,  # type: ignore[arg-type]
                ) - functional_log_marginal_likelihood(
                    x,
                    z,
                    0.1,
                    tau2 * math.exp(-h),
                    ell,
                    **opts,  # type: ignore[arg-type]
                )
                b = functional_log_marginal_likelihood(
                    x,
                    z,
                    0.1,
                    tau2,
                    ell * math.exp(h),
                    **opts,  # type: ignore[arg-type]
                ) - functional_log_marginal_likelihood(
                    x,
                    z,
                    0.1,
                    tau2,
                    ell * math.exp(-h),
                    **opts,  # type: ignore[arg-type]
                )
                for g, fd in ((grad[0], a / (2 * h)), (grad[1], b / (2 * h))):
                    self.assertLessEqual(abs(g - fd), 1e-6 * max(1.0, abs(fd)))

    def test_score_has_mean_zero_at_the_true_scales(self) -> None:
        """Score identity: draws from the prior give a mean score of zero."""
        tau2, ell = 0.09, 2.5
        rng = random.Random(5)
        x = [float(i) for i in range(8)]
        k = tuple(
            tuple(
                tau2 * math.exp(-0.5 * ((a - b) / ell) ** 2)
                + (1e-10 if i == j else 0.0)
                for j, b in enumerate(x)
            )
            for i, a in enumerate(x)
        )
        lf = lower(k)
        scores: list[list[float]] = [[], []]
        for _ in range(400):
            a0 = 0.5 + rng.gauss(0.0, 1.0)
            b0 = 2.0 * rng.gauss(0.0, 1.0)
            w = [rng.gauss(0.0, 1.0) for _ in x]
            z = [
                a0 * x[i]
                + b0
                + sum(lf[i][c] * w[c] for c in range(i + 1))
                + 0.1 * rng.gauss(0.0, 1.0)
                for i in range(8)
            ]
            g = functional_log_marginal_gradient(x, z, 0.1, tau2, ell, **self.PRIOR)  # type: ignore[arg-type]
            scores[0].append(g[0])
            scores[1].append(g[1])
        for s in scores:
            mean = sum(s) / len(s)
            sd = math.sqrt(sum((v - mean) ** 2 for v in s) / (len(s) - 1))
            self.assertLess(abs(mean), 4.0 * sd / math.sqrt(len(s)), msg=f"{mean} {sd}")

    def test_optimum_against_a_grid(self) -> None:
        """The estimate is at least as good as every point of a log grid."""
        x, z = mean_dataset(14, 0.09, 2.5)
        t_lo, t_hi, l_lo, l_hi = 1e-3, 1e1, 0.5, 20.0
        for opts in ({}, self.PRIOR):
            fit = estimate_functional_scales(
                x,
                z,
                0.1,
                tau2_bounds=(t_lo, t_hi),
                length_bounds=(l_lo, l_hi),
                **opts,  # type: ignore[arg-type]
            )
            self.assertEqual(fit.at_bound, ())
            best = -math.inf
            argbest = (0.0, 0.0)
            steps = 17
            for i in range(steps):
                for j in range(steps):
                    t = math.exp(
                        math.log(t_lo) + math.log(t_hi / t_lo) * i / (steps - 1)
                    )
                    ell = math.exp(
                        math.log(l_lo) + math.log(l_hi / l_lo) * j / (steps - 1)
                    )
                    v = functional_log_marginal_likelihood(x, z, 0.1, t, ell, **opts)  # type: ignore[arg-type]
                    if v > best:
                        best, argbest = v, (t, ell)
            self.assertGreaterEqual(fit.log_likelihood, best - 1e-12)
            cell_t = math.log(t_hi / t_lo) / (steps - 1)
            cell_l = math.log(l_hi / l_lo) / (steps - 1)
            self.assertLessEqual(
                abs(math.log(fit.deviation_variance / argbest[0])), cell_t
            )
            self.assertLessEqual(abs(math.log(fit.length_scale / argbest[1])), cell_l)
            self.assertLess(abs(fit.gradient[0]), 1e-6)
            self.assertLess(abs(fit.gradient[1]), 1e-6)
            self.assertTrue(all(s > 0.0 for s in fit.standard_errors))
            self.assertGreaterEqual(fit.log_likelihood, fit.grid_best[2] - 1e-12)

    def test_pure_line_puts_the_variance_at_its_lower_bound(self) -> None:
        """A noisy exact line gives a deviation variance on the lower bound."""
        rng = random.Random(2)
        x = [float(i) for i in range(10)]
        z = [1.0 + 0.8 * xi + rng.gauss(0.0, 0.1) for xi in x]
        fit = estimate_functional_scales(x, z, 0.1)
        self.assertIn("tau2_low", fit.at_bound)

    def test_plug_in_equals_known_scale_result(self) -> None:
        """Stated scales reproduce the known-scale inverse prediction exactly."""
        x, z = mean_dataset(15, 0.09, 2.5)
        post = functional_calibration_posterior(x, z, 0.1, 0.09, 2.5, **self.PRIOR)  # type: ignore[arg-type]
        ref = post.inverse_prediction(4.2, 0.1)
        got = functional_inverse_with_estimated_scales(
            x,
            z,
            0.1,
            4.2,
            0.1,
            known_scales=(0.09, 2.5),
            **self.PRIOR,  # type: ignore[arg-type]
        )
        self.assertFalse(got.estimated)
        self.assertEqual(got.inverse.x, ref.x)
        self.assertEqual(got.inverse.u, ref.u)
        est = functional_inverse_with_estimated_scales(
            x, z, 0.1, 4.2, 0.1, **self.PRIOR
        )  # type: ignore[arg-type]
        assert est.fit is not None
        again = functional_inverse_with_estimated_scales(
            x,
            z,
            0.1,
            4.2,
            0.1,
            known_scales=(est.fit.deviation_variance, est.fit.length_scale),
            **self.PRIOR,  # type: ignore[arg-type]
        )
        self.assertTrue(est.estimated)
        self.assertEqual(again.inverse.x, est.inverse.x)
        self.assertEqual(again.inverse.u, est.inverse.u)

    def test_seeded_coverage_loss_from_plugging_in_the_estimate(self) -> None:
        """Coverage with the true scales is nominal and with estimates it is lower."""
        study = functional_scale_study(
            [float(i) for i in range(8)],
            4.3,
            0.1,
            0.09,
            2.5,
            (0.8, 1.0),
            ((0.04, 0.0), (0.0, 0.25)),
            replications=250,
            seed=3,
        )
        nominal_se = math.sqrt(0.95 * 0.05 / study.replications)
        self.assertLessEqual(abs(study.known_curve_coverage - 0.95), 3.5 * nominal_se)
        loss = study.known_curve_coverage - study.estimated_curve_coverage
        only_known, only_estimated = study.curve_discordant
        self.assertAlmostEqual(
            loss * study.replications, only_known - only_estimated, places=9
        )
        # sign test of the paired difference: the estimate covers less often
        z_sign = (only_known - only_estimated) / math.sqrt(only_known + only_estimated)
        self.assertGreater(z_sign, 2.5, msg=f"{study}")
        self.assertGreater(study.estimated_curve_coverage, 0.75)
        self.assertLessEqual(study.skipped, 3)
        self.assertGreater(study.at_bound, 0)

    def test_invalid_inputs(self) -> None:
        """Shape and positivity errors."""
        x, z = mean_dataset(16, 0.09, 2.5)
        with self.assertRaises(ValueError):
            functional_log_marginal_likelihood(x[:3], z[:3], 0.1, 0.1, 1.0)
        with self.assertRaises(ValueError):
            functional_log_marginal_likelihood(x, z, 0.1, 0.0, 1.0)
        with self.assertRaises(ValueError):
            functional_log_marginal_likelihood(
                x, z, 0.1, 0.1, 1.0, prior_mean=(0.0, 0.0)
            )
        with self.assertRaises(ValueError):
            estimate_functional_scales(x, z, 0.1, tau2_bounds=(1.0, 0.5))
        with self.assertRaises(ValueError):
            estimate_functional_scales(x, z, 0.1, grid=(1, 5))


if __name__ == "__main__":
    unittest.main()
