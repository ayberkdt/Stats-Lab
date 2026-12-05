"""Tests for correlated reference errors and a quadratic term in the gain model.

Expected numbers come from roadmap fixtures (``FX-05-DEMING`` read from the
fixture file, stored digits compared within half a unit, and
``FX-05-STRD-PONTIUS``, certified values compared by the log relative error the
fixture requires) or from independent routes written in this file: the dense
joint likelihood of the coefficients and the true vectors with an explicit
inverse of the joint covariance and its dense central-difference Hessian and
Gauss-Newton matrix, the existing common-covariance fit and the existing
matrix-gain fit, normal equations solved by a Gaussian elimination written
here, the closed root of a scalar quadratic, and dense central-difference
Jacobians of the inversion. Monte Carlo is an independent check within a few
Monte Carlo standard errors with fixed seeds, never an expected value. The
quadratic-term and correlated-error formulas are derived here, so no other
roadmap fixture exists for them.

References:
    [EQ-MEAS-CAL-080], [EQ-MEAS-CAL-081], [EQ-MEAS-CAL-082],
    [EQ-MEAS-CAL-083], [EQ-MEAS-CAL-084], [EQ-MEAS-CAL-085],
    [REF-NIST-STRD-LLS].

"""

from __future__ import annotations

import json
import math
import random
import unittest
from dataclasses import replace
from pathlib import Path

from uncertis.measurement import (
    eiv_gain_fit,
    eiv_gain_inverse_prediction,
    full_quadratic_terms,
    joint_eiv_coverage_study,
    joint_eiv_expected_information,
    joint_eiv_gain_fit,
    joint_eiv_gradient,
    joint_eiv_inverse_prediction,
    joint_eiv_negative_log_likelihood,
    joint_eiv_observed_information,
    joint_reference_covariance,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
    quadratic_gain_coverage_study,
    quadratic_gain_fit,
    quadratic_gain_inverse_prediction,
    square_terms,
)
from uncertis.numerics.linalg import cholesky_semidefinite

ROADMAP = (
    Path(__file__).resolve().parents[1] / "docs" / "research" / "measurement-roadmap"
)
STRD = ROADMAP / "data" / "external" / "strd"


def fixture(identifier: str) -> dict[str, object]:
    """Return one record of the roadmap fixture catalogue.

    Args:
        identifier: Fixture identifier such as ``FX-05-DEMING``.

    Returns:
        The record.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    data = json.loads((ROADMAP / "data" / "fixtures.json").read_text(encoding="utf-8"))
    records = data["fixtures"] if isinstance(data, dict) else data
    for record in records:
        if record["id"] == identifier:
            return dict(record)
    raise KeyError(identifier)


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


def log_relative_error(actual: float, certified: float) -> float:
    """Return ``-log10(|actual - certified| / |certified|)``, capped at 15.

    Args:
        actual: Computed value.
        certified: Certified value.

    Returns:
        The number of correct significant digits.

    References:
        [REF-NIST-STRD-LLS]. No mathematical equation is evaluated.

    """
    if actual == certified:
        return 15.0
    return min(15.0, -math.log10(abs(actual - certified) / abs(certified)))


def read_strd(name: str) -> tuple[list[float], list[float]]:
    """Read the ``(x, y)`` data block of a StRD linear least-squares file.

    Args:
        name: File name in the roadmap's ``data/external/strd`` folder.

    Returns:
        ``(x, y)``.

    References:
        [REF-NIST-STRD-LLS]. No mathematical equation is evaluated.

    """
    lines = (STRD / name).read_text(encoding="ascii").splitlines()
    start = max(i for i, line in enumerate(lines) if line.strip().startswith("Data:"))
    rows = [
        list(map(float, line.split())) for line in lines[start + 1 :] if line.strip()
    ]
    return [r[1] for r in rows], [r[0] for r in rows]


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
    """Return the inverse of a dense matrix by Gaussian elimination.

    Args:
        a: Square matrix.

    Returns:
        Its inverse.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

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


def lists(a: object) -> list[list[float]]:
    """Return a nested sequence as a list of lists.

    Args:
        a: Nested sequence of numbers.

    Returns:
        The matrix as lists.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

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
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    ra, rb = lists(a), lists(b)
    top = max(abs(v) for r in rb for v in r)
    return max(
        abs(x - y)
        for r, s in zip(ra, rb, strict=True)
        for x, y in zip(r, s, strict=True)
    ) / max(top, 1e-300)


def schur(h: list[list[float]], keep: int) -> list[list[float]]:
    """Return the Schur complement of the trailing block of a matrix.

    Args:
        h: Symmetric matrix with the kept variables first.
        keep: Number of kept variables.

    Returns:
        ``H_kk - H_ke H_ee^-1 H_ek``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    hkk = [r[:keep] for r in h[:keep]]
    hke = [r[keep:] for r in h[:keep]]
    hee = [r[keep:] for r in h[keep:]]
    corr = mm(mm(hke, inv(hee)), tr(hke))
    return [[hkk[i][j] - corr[i][j] for j in range(keep)] for i in range(keep)]


# ------------------------------------------------------------------ joint data

JG = ((1.5, 0.4), (-0.3, 1.1))
JB = (0.2, -0.1)
JSE = ((0.03, 0.01), (0.01, 0.05))
JTRUE = tuple((0.7 * i - 1.6, math.sin(1.3 * i) * 1.7) for i in range(6))


def joint_covariance(n: int, q: int = 2) -> list[list[float]]:
    """Return a joint reference covariance with all three kinds of structure.

    A different block for each standard, a component shared by all standards
    and a first-order autoregressive coupling of neighbouring standards.

    Args:
        n: Number of standards.
        q: Number of quantities (two).

    Returns:
        The ``n q`` by ``n q`` matrix.

    References:
        [EQ-MEAS-CAL-080]. No other equation is evaluated.

    """
    shared = ((0.05, 0.01), (0.01, 0.04))
    band = ((0.03, -0.01), (-0.01, 0.02))
    out = [[0.0] * (n * q) for _ in range(n * q)]
    for i in range(n):
        for k in range(n):
            for a in range(q):
                for c in range(q):
                    v = shared[a][c] + 0.4 ** abs(i - k) * band[a][c]
                    if i == k:
                        v += (0.02 + 0.01 * i) * (1.0 if a == c else 0.3)
                    out[i * q + a][k * q + c] = v
    return out


def draw_joint(
    seed: int, sigma_x: list[list[float]]
) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    """Draw measured references and readings of the two-channel instrument.

    Args:
        seed: Seed of the draw.
        sigma_x: Joint reference covariance.

    Returns:
        ``(x, y)``.

    References:
        [EQ-MEAS-CAL-080]. No other equation is evaluated.

    """
    rng = random.Random(seed)
    n, q = len(JTRUE), 2
    lx = cholesky_semidefinite(tuple(tuple(r) for r in sigma_x))
    le = cholesky_semidefinite(JSE)
    z = [rng.gauss(0.0, 1.0) for _ in range(n * q)]
    dx = [sum(lx[i][k] * z[k] for k in range(i + 1)) for i in range(n * q)]
    xm = [tuple(JTRUE[i][k] + dx[i * q + k] for k in range(q)) for i in range(n)]
    ys = []
    for i in range(n):
        e = [rng.gauss(0.0, 1.0) for _ in range(2)]
        ee = [sum(le[a][k] * e[k] for k in range(a + 1)) for a in range(2)]
        ys.append(
            tuple(
                sum(JG[a][k] * JTRUE[i][k] for k in range(q)) + JB[a] + ee[a]
                for a in range(2)
            )
        )
    return xm, ys


class DenseJoint:
    """Dense joint likelihood of the coefficients and the true vectors.

    ``J = (1/2) [(y - f)' E^-1 (y - f) + (x - xi)' Sx^-1 (x - xi)]`` with the
    inverse of the joint covariance formed explicitly, the route that does not
    eliminate the true vectors by the closed form of the library.

    References:
        [EQ-MEAS-CAL-080].

    """

    def __init__(
        self,
        xs: list[tuple[float, ...]],
        ys: list[tuple[float, ...]],
        sigma_x: list[list[float]],
        sigma_e: tuple[tuple[float, ...], ...],
    ) -> None:
        """Store the data and the inverses of the covariances.

        Args:
            xs: Measured references.
            ys: Readings.
            sigma_x: Joint reference covariance, positive definite.
            sigma_e: Reading error covariance.

        References:
            [EQ-MEAS-CAL-080]. No other equation is evaluated.

        """
        self.xs, self.ys = xs, ys
        self.n, self.q, self.p = len(xs), len(xs[0]), len(ys[0])
        self.sx_inv = inv(sigma_x)
        self.se_inv = inv(lists(sigma_e))

    def mean(self, theta: list[float], xi: list[float]) -> list[float]:
        """Return the stacked mean ``f`` at coefficients and true vectors.

        Args:
            theta: Coefficients channel by channel (gains then offset).
            xi: Stacked true vectors.

        Returns:
            The stacked mean of the readings.

        References:
            [EQ-MEAS-CAL-080].

        """
        w = self.q + 1
        out = []
        for i in range(self.n):
            for a in range(self.p):
                out.append(
                    sum(theta[a * w + k] * xi[i * self.q + k] for k in range(self.q))
                    + theta[a * w + self.q]
                )
        return out

    def value(self, theta: list[float], xi: list[float]) -> float:
        """Return the joint negative log-likelihood without constants.

        Args:
            theta: Coefficients.
            xi: Stacked true vectors.

        Returns:
            ``J``.

        References:
            [EQ-MEAS-CAL-080].

        """
        f = self.mean(theta, xi)
        total = 0.0
        for i in range(self.n):
            r = [self.ys[i][a] - f[i * self.p + a] for a in range(self.p)]
            total += sum(
                r[a] * self.se_inv[a][c] * r[c]
                for a in range(self.p)
                for c in range(self.p)
            )
        d = [
            self.xs[i][k] - xi[i * self.q + k]
            for i in range(self.n)
            for k in range(self.q)
        ]
        total += sum(
            d[a] * self.sx_inv[a][c] * d[c]
            for a in range(len(d))
            for c in range(len(d))
        )
        return 0.5 * total

    def minimise_true(self, theta: list[float]) -> list[float]:
        """Return the true vectors minimising ``J`` at fixed coefficients.

        ``J`` is quadratic in the true vectors, so the minimiser solves the
        normal equations ``(A' E^-1 A + Sx^-1) xi = A' E^-1 (y - c) + Sx^-1 x``.

        Args:
            theta: Coefficients.

        Returns:
            The stacked minimiser.

        References:
            [EQ-MEAS-CAL-080].

        """
        w, nq = self.q + 1, self.n * self.q
        g = [[theta[a * w + k] for k in range(self.q)] for a in range(self.p)]
        b = [theta[a * w + self.q] for a in range(self.p)]
        lhs = [row[:] for row in self.sx_inv]
        rhs = [
            sum(self.sx_inv[r][c] * self.xs[c // self.q][c % self.q] for c in range(nq))
            for r in range(nq)
        ]
        for i in range(self.n):
            ymc = [self.ys[i][a] - b[a] for a in range(self.p)]
            for k in range(self.q):
                rhs[i * self.q + k] += sum(
                    g[a][k] * self.se_inv[a][c] * ymc[c]
                    for a in range(self.p)
                    for c in range(self.p)
                )
                for k2 in range(self.q):
                    lhs[i * self.q + k][i * self.q + k2] += sum(
                        g[a][k] * self.se_inv[a][c] * g[c][k2]
                        for a in range(self.p)
                        for c in range(self.p)
                    )
        return solve(lhs, rhs)


def hessian(f: object, v: list[float], h: float) -> list[list[float]]:
    """Return the central-difference Hessian of a scalar function.

    Args:
        f: Function of a list of floats.
        v: Point.
        h: Step.

    Returns:
        The dense Hessian.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    fn = f  # type: ignore[assignment]
    n = len(v)
    out = [[0.0] * n for _ in range(n)]

    def shifted(i: int, si: float, j: int, sj: float) -> float:
        """Return ``f`` at the point shifted in two coordinates.

        Args:
            i: First coordinate.
            si: Shift of the first coordinate.
            j: Second coordinate.
            sj: Shift of the second coordinate.

        Returns:
            The value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        w = list(v)
        w[i] += si
        w[j] += sj
        return float(fn(w))  # type: ignore[operator]

    for i in range(n):
        for j in range(i, n):
            val = (
                shifted(i, h, j, h)
                - shifted(i, h, j, -h)
                - shifted(i, -h, j, h)
                + shifted(i, -h, j, -h)
            ) / (4.0 * h * h)
            out[i][j] = out[j][i] = val
    return out


class JointCovarianceTests(unittest.TestCase):
    """The builder of the joint covariance of the reference errors."""

    def test_forms_equal_written_out_matrices(self) -> None:
        """Every specification gives the matrix written out by hand."""
        n, q = 3, 2
        common = ((0.5, 0.1), (0.1, 0.4))
        per = (
            ((0.5, 0.1), (0.1, 0.4)),
            ((0.2, 0.0), (0.0, 0.3)),
            ((0.1, 0.05), (0.05, 0.6)),
        )
        zero = [[0.0] * 6 for _ in range(6)]

        def block(rows: list[list[float]], i: int, m: object) -> list[list[float]]:
            """Place a block on the diagonal of a joint matrix.

            Args:
                rows: Matrix to copy.
                i: Standard index.
                m: The ``q`` by ``q`` block.

            Returns:
                The new matrix.

            References:
                [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

            """
            out = [r[:] for r in rows]
            for a in range(q):
                for c in range(q):
                    out[i * q + a][i * q + c] = m[a][c]  # type: ignore[index]
            return out

        want_common = zero
        for i in range(n):
            want_common = block(want_common, i, common)
        self.assertEqual(lists(joint_reference_covariance(common, n, q)), want_common)
        want_per = zero
        for i in range(n):
            want_per = block(want_per, i, per[i])
        self.assertEqual(lists(joint_reference_covariance(per, n, q)), want_per)
        self.assertEqual(lists(joint_reference_covariance(want_per, n, q)), want_per)
        self.assertEqual(
            lists(joint_reference_covariance(0.25, 4, 1)),
            [[0.25 if i == j else 0.0 for j in range(4)] for i in range(4)],
        )
        self.assertEqual(
            lists(joint_reference_covariance((0.1, 0.2, 0.3), 3, 1)),
            [
                [(0.1, 0.2, 0.3)[i] if i == j else 0.0 for j in range(3)]
                for i in range(3)
            ],
        )
        shared = ((0.07, 0.02), (0.02, 0.05))
        got = lists(joint_reference_covariance(per, n, q, shared=shared))
        for i in range(n * q):
            for j in range(n * q):
                self.assertAlmostEqual(
                    got[i][j], want_per[i][j] + shared[i % q][j % q], places=15
                )

    def test_rejections(self) -> None:
        """A wrong shape, an asymmetric or an indefinite matrix is refused."""
        with self.assertRaises(ValueError):
            joint_reference_covariance(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), 3, 2)
        with self.assertRaises(ValueError):
            joint_reference_covariance(((1.0, 0.3), (0.0, 1.0)), 3, 2)
        with self.assertRaises(ValueError):
            joint_reference_covariance(((1.0, 2.0), (2.0, 1.0)), 3, 2)
        with self.assertRaises(ValueError):
            joint_reference_covariance(0.1, 3, 2)
        with self.assertRaises(ValueError):
            joint_reference_covariance((0.1, 0.2), 3, 1)
        with self.assertRaises(ValueError):
            joint_reference_covariance(((0.1,),), 3, 1, shared=((-1.0,),))


class JointFitTests(unittest.TestCase):
    """Profile likelihood, information and fit of the joint model."""

    def setUp(self) -> None:
        """Draw one record with a joint reference covariance."""
        self.sigma_x = joint_covariance(6)
        self.xm, self.ys = draw_joint(11, self.sigma_x)
        self.fit = joint_eiv_gain_fit(self.xm, self.ys, self.sigma_x, JSE)

    def test_converged_with_vanishing_gradient(self) -> None:
        """The fit converged and the gradient vanishes at the estimate."""
        fit = self.fit
        self.assertTrue(fit.converged)
        grad = joint_eiv_gradient(
            fit.gain, fit.offset, self.xm, self.ys, self.sigma_x, JSE
        )
        self.assertLess(max(abs(g) for g in grad), 1e-9)
        self.assertEqual(
            tuple(len(r) for r in fit.covariance), (6,) * 6, "covariance is 6 by 6"
        )

    def test_profile_equals_dense_joint_minimum(self) -> None:
        """The profile equals the minimum of the dense joint likelihood.

        Checked at the estimate and at three other coefficient vectors, with
        the explicit inverse of the joint covariance and a dense solve for the
        true vectors; the adjusted vectors of the fit are the minimiser.
        """
        dense = DenseJoint(self.xm, self.ys, self.sigma_x, JSE)
        theta_hat = [
            self.fit.gain[0][0],
            self.fit.gain[0][1],
            self.fit.offset[0],
            self.fit.gain[1][0],
            self.fit.gain[1][1],
            self.fit.offset[1],
        ]
        points = [theta_hat]
        for shift in (
            (0.1, -0.2, 0.05, 0.3, 0.1, -0.1),
            (-0.3, 0.1, 0.2, -0.1, 0.2, 0.3),
            (0.5, 0.5, -0.4, 0.2, -0.3, 0.1),
        ):
            points.append([a + s for a, s in zip(theta_hat, shift, strict=True)])
        for theta in points:
            xi = dense.minimise_true(theta)
            gain = ((theta[0], theta[1]), (theta[3], theta[4]))
            off = (theta[2], theta[5])
            prof = joint_eiv_negative_log_likelihood(
                gain, off, self.xm, self.ys, self.sigma_x, JSE
            )
            joint = dense.value(theta, xi)
            self.assertLess(abs(prof - joint) / joint, 1e-12)
            for _ in range(2):
                bump = [v + 1e-3 * ((-1) ** i) for i, v in enumerate(xi)]
                self.assertGreater(dense.value(theta, bump), joint)
        xi_hat = dense.minimise_true(theta_hat)
        flat = [v for row in self.fit.true_x for v in row]
        self.assertLess(
            max(abs(a - b) for a, b in zip(xi_hat, flat, strict=True)), 1e-10
        )

    def test_gradient_and_observed_information_by_differences(self) -> None:
        """The score and the Hessian equal central differences of the profile."""
        theta = [1.4, 0.5, 0.15, -0.35, 1.0, -0.05]
        gain = ((theta[0], theta[1]), (theta[3], theta[4]))
        off = (theta[2], theta[5])

        def nll(v: list[float]) -> float:
            """Return the profile objective at stacked coefficients.

            Args:
                v: Stacked coefficients.

            Returns:
                The profile negative log-likelihood.

            References:
                [EQ-MEAS-CAL-080].

            """
            return joint_eiv_negative_log_likelihood(
                ((v[0], v[1]), (v[3], v[4])),
                (v[2], v[5]),
                self.xm,
                self.ys,
                self.sigma_x,
                JSE,
            )

        grad = joint_eiv_gradient(gain, off, self.xm, self.ys, self.sigma_x, JSE)
        h = 1e-6
        for i in range(6):
            up, dn = list(theta), list(theta)
            up[i] += h
            dn[i] -= h
            fd = (nll(up) - nll(dn)) / (2.0 * h)
            self.assertLess(abs(fd - grad[i]) / max(1.0, abs(fd)), 1e-7)
        obs = joint_eiv_observed_information(
            gain, off, self.xm, self.ys, self.sigma_x, JSE
        )
        fd_h = hessian(nll, theta, 1e-4)
        self.assertLess(scaled_gap(obs, fd_h), 1e-6)

    def test_information_matches_dense_joint_schur_complements(self) -> None:
        """Both informations equal Schur complements of dense joint matrices.

        The observed information is the Schur complement over the true vectors
        of the central-difference Hessian of the dense joint likelihood; the
        expected information is that of the dense Gauss-Newton matrix built
        from a central-difference Jacobian of the mean and the explicit
        inverses of both covariances.
        """
        fit = self.fit
        dense = DenseJoint(self.xm, self.ys, self.sigma_x, JSE)
        theta = [
            fit.gain[0][0],
            fit.gain[0][1],
            fit.offset[0],
            fit.gain[1][0],
            fit.gain[1][1],
            fit.offset[1],
        ]
        xi = [v for row in fit.true_x for v in row]
        k = len(theta)

        def joint(v: list[float]) -> float:
            """Return the joint objective at coefficients and true vectors.

            Args:
                v: Coefficients followed by the true vectors.

            Returns:
                ``J``.

            References:
                [EQ-MEAS-CAL-080].

            """
            return dense.value(v[:k], v[k:])

        h_dense = hessian(joint, theta + xi, 1e-3)
        observed = schur(h_dense, k)
        self.assertLess(scaled_gap(fit.observed_information, observed), 1e-5)

        # dense Gauss-Newton: mean Jacobian by central differences
        v0 = theta + xi
        m = len(v0)
        cols = []
        step = 1e-6
        for i in range(m):
            up, dn = list(v0), list(v0)
            up[i] += step
            dn[i] -= step
            fu, fd = dense.mean(up[:k], up[k:]), dense.mean(dn[:k], dn[k:])
            cols.append([(a - b) / (2.0 * step) for a, b in zip(fu, fd, strict=True)])
        jf = tr(cols)
        n, p = dense.n, dense.p
        e_inv = [[0.0] * (n * p) for _ in range(n * p)]
        for i in range(n):
            for a in range(p):
                for c in range(p):
                    e_inv[i * p + a][i * p + c] = dense.se_inv[a][c]
        gn = mm(tr(jf), mm(e_inv, jf))
        nq = n * dense.q
        for i in range(nq):
            for j in range(nq):
                gn[k + i][k + j] += dense.sx_inv[i][j]
        expected = schur(gn, k)
        self.assertLess(scaled_gap(fit.expected_information, expected), 1e-8)
        self.assertLess(
            scaled_gap(inv(lists(fit.covariance)), fit.expected_information), 1e-10
        )
        stated = joint_eiv_expected_information(
            fit.gain, fit.offset, self.xm, self.ys, self.sigma_x, JSE
        )
        self.assertLess(scaled_gap(stated, fit.expected_information), 1e-10)

    def test_reduction_to_common_covariance_fit(self) -> None:
        """Equal uncorrelated blocks give the existing common-covariance fit.

        Fit, true vectors, covariance, both informations and the objective
        agree at 1e-12 relative to their size; the inverse prediction agrees
        too.
        """
        common = ((0.12, 0.03), (0.03, 0.09))
        xm, ys = draw_joint(5, joint_covariance(6))
        ref = eiv_gain_fit(xm, ys, common, JSE)
        got = joint_eiv_gain_fit(xm, ys, common, JSE)
        self.assertLess(scaled_gap(got.gain, ref.gain), 1e-12)
        self.assertLess(
            max(abs(a - b) for a, b in zip(got.offset, ref.offset, strict=True)), 1e-12
        )
        self.assertLess(scaled_gap(got.true_x, ref.true_x), 1e-12)
        self.assertLess(scaled_gap(got.covariance, ref.covariance), 1e-12)
        self.assertLess(
            scaled_gap(got.expected_information, ref.expected_information), 1e-12
        )
        self.assertLess(
            scaled_gap(got.observed_information, ref.observed_information), 1e-12
        )
        self.assertLess(
            abs(got.negative_log_likelihood - ref.negative_log_likelihood)
            / ref.negative_log_likelihood,
            1e-12,
        )
        s0 = ((0.02, 0.0), (0.0, 0.03))
        ia = joint_eiv_inverse_prediction(got, (1.1, 0.4), s0)
        ib = eiv_gain_inverse_prediction(ref, (1.1, 0.4), s0)
        self.assertLess(scaled_gap([ia.x], [ib.x]), 1e-12)
        self.assertLess(scaled_gap(ia.covariance, ib.covariance), 1e-12)

    def test_reduction_with_a_different_block_for_each_standard(self) -> None:
        """Per-standard blocks given as one joint matrix equal the block fit."""
        blocks = tuple(
            ((0.05 + 0.03 * i, 0.01 * i), (0.01 * i, 0.12 - 0.01 * i)) for i in range(6)
        )
        xm, ys = draw_joint(8, joint_covariance(6))
        ref = eiv_gain_fit(xm, ys, blocks, JSE)
        joint = joint_reference_covariance(blocks, 6, 2)
        got = joint_eiv_gain_fit(xm, ys, joint, JSE)
        self.assertLess(scaled_gap(got.gain, ref.gain), 1e-12)
        self.assertLess(scaled_gap(got.covariance, ref.covariance), 1e-12)
        self.assertLess(
            scaled_gap(got.expected_information, ref.expected_information), 1e-12
        )
        got_spec = joint_eiv_gain_fit(xm, ys, blocks, JSE)
        self.assertLess(scaled_gap(got_spec.gain, got.gain), 1e-13)

    def test_fx_05_deming_with_a_full_diagonal_matrix(self) -> None:
        """FX-05-DEMING: equal variances and a full diagonal matrix.

        One quantity and one channel with variance 1 for both errors give the
        Deming line with ratio one; the stored slope and intercept are matched
        within half a unit of the last stored digit.
        """
        record = fixture("FX-05-DEMING")
        inputs, outputs = record["inputs"], record["outputs"]
        x, y = inputs["x"], inputs["y"]  # type: ignore[index]
        n = len(x)  # type: ignore[arg-type]
        full = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        fit = joint_eiv_gain_fit(x, y, full, ((1.0,),))  # type: ignore[arg-type]
        self.assertTrue(fit.converged)
        for value, key in ((fit.gain[0][0], "slope"), (fit.offset[0], "intercept")):
            text = repr(outputs[key])  # type: ignore[index]
            self.assertLessEqual(abs(value - float(text)), half_unit(text), msg=key)

    def test_permuting_the_standards_changes_nothing(self) -> None:
        """Reordering standards with the joint matrix gives the same fit."""
        order = [3, 0, 5, 1, 4, 2]
        sx = self.sigma_x
        q = 2
        idx = [i * q + a for i in order for a in range(q)]
        sx_p = [[sx[r][c] for c in idx] for r in idx]
        fit = joint_eiv_gain_fit(
            [self.xm[i] for i in order], [self.ys[i] for i in order], sx_p, JSE
        )
        self.assertLess(scaled_gap(fit.gain, self.fit.gain), 1e-9)
        self.assertLess(scaled_gap(fit.covariance, self.fit.covariance), 1e-9)

    def test_correlation_changes_the_covariance(self) -> None:
        """Ignoring the shared component understates the offset covariance."""
        shared = ((0.3, 0.0), (0.0, 0.3))
        own = tuple(((0.05, 0.0), (0.0, 0.05)) for _ in range(6))
        joint = joint_reference_covariance(own, 6, 2, shared=shared)
        blocks = tuple(
            tuple(
                tuple(joint[i * 2 + a][i * 2 + c] for c in range(2)) for a in range(2)
            )
            for i in range(6)
        )
        xm, ys = draw_joint(3, [list(r) for r in joint])
        corr = joint_eiv_gain_fit(xm, ys, joint, JSE)
        block = eiv_gain_fit(xm, ys, blocks, JSE)
        # the offsets of both channels are more uncertain with the shared error
        for ch in (0, 1):
            pos = ch * 3 + 2
            self.assertGreater(
                corr.covariance[pos][pos], 1.2 * block.covariance[pos][pos]
            )


class JointCoverageTests(unittest.TestCase):
    """Seeded coverage of the inverse prediction with correlated errors."""

    def test_shared_reference_error_coverage(self) -> None:
        """A shared reference error: the joint fit covers, the others do not.

        Two channels, one quantity, nine standards, a shared reference
        variance 0.09 beside 0.04 of their own. The region of the joint fit
        covers at the nominal level within three Monte Carlo standard errors,
        the fit that keeps each standard's variance but drops the correlation
        and the naive fit under-cover by many standard errors, and the mean
        predicted variance of the joint fit matches the sample variance within
        three times the relative standard error of a variance.
        """
        gain = ((2.0,), (-0.7,))
        offset = (0.3, -0.2)
        design = [-2.0 + 0.5 * i for i in range(9)]
        se = ((0.04, 0.01), (0.01, 0.05))
        s0 = ((0.04, 0.0), (0.0, 0.05))
        study = joint_eiv_coverage_study(
            gain,
            offset,
            design,
            0.04,
            se,
            (0.7,),
            s0,
            shared_covariance=((0.09,),),
            replications=120,
            seed=7,
        )
        self.assertEqual(study.not_converged, 0)
        self.assertLess(abs(study.coverage - 0.95), 3.0 * max(study.mcse, 0.01))
        self.assertLess(study.ignored_coverage, 0.95 - 4.0 * study.ignored_mcse)
        self.assertLess(study.naive_coverage, 0.95 - 4.0 * study.naive_mcse)
        ratio = study.mean_predicted_covariance[0][0] / study.empirical_covariance[0][0]
        self.assertLess(
            abs(ratio - 1.0), 3.0 * math.sqrt(2.0 / (study.replications - 1))
        )
        self.assertLess(
            study.ignored_mean_predicted_covariance[0][0],
            0.6 * study.mean_predicted_covariance[0][0],
        )

    def test_different_block_for_each_standard_coverage(self) -> None:
        """One channel, one quantity, a different variance for each standard."""
        variances = tuple(0.02 + 0.02 * i for i in range(8))
        study = joint_eiv_coverage_study(
            ((1.3,),),
            (0.4,),
            [-2.0 + 0.6 * i for i in range(8)],
            variances,
            ((0.05,),),
            (0.5,),
            ((0.05,),),
            replications=150,
            seed=4,
        )
        self.assertEqual(study.not_converged, 0)
        self.assertLess(abs(study.coverage - 0.95), 3.0 * max(study.mcse, 0.0178))
        self.assertLess(study.naive_coverage, study.coverage)


# ------------------------------------------------------------- quadratic model

QG = ((2.0, 0.5), (-0.4, 1.5), (0.7, 0.9))
QQ = ((0.15, 0.05, -0.08), (-0.1, 0.07, 0.04), (0.06, -0.05, 0.09))
QB = (0.3, -0.2, 0.1)
QSE = ((0.04, 0.01, 0.0), (0.01, 0.09, 0.02), (0.0, 0.02, 0.0625))
QDESIGN = tuple((float(i % 4) - 1.5, float((i * 3) % 5) - 2.0) for i in range(14))
QTERMS = full_quadratic_terms(2)


def quad_mean(
    x: tuple[float, ...],
    gain: tuple[tuple[float, ...], ...],
    quad: tuple[tuple[float, ...], ...],
    off: tuple[float, ...],
    terms: tuple[tuple[int, int], ...],
) -> list[float]:
    """Return ``G x + Q(x) + b`` written out term by term.

    Args:
        x: Reference vector.
        gain: Gain matrix.
        quad: Quadratic coefficients.
        off: Offsets.
        terms: Index pairs.

    Returns:
        The mean indications.

    References:
        [EQ-MEAS-CAL-083]. No other equation is evaluated.

    """
    out = []
    for j in range(len(gain)):
        v = off[j] + sum(gain[j][k] * x[k] for k in range(len(x)))
        for t, (k, level) in enumerate(terms):
            v += quad[j][t] * x[k] * x[level]
        out.append(v)
    return out


def draw_quadratic(
    seed: int, quad: tuple[tuple[float, ...], ...] = QQ
) -> list[tuple[float, ...]]:
    """Return noisy readings of the three-channel quadratic instrument.

    Args:
        seed: Seed of the draw.
        quad: Quadratic coefficients.

    Returns:
        One reading per standard of ``QDESIGN``.

    References:
        [EQ-MEAS-CAL-083]. No other equation is evaluated.

    """
    rng = random.Random(seed)
    le = cholesky_semidefinite(QSE)
    out = []
    for x in QDESIGN:
        z = [rng.gauss(0.0, 1.0) for _ in range(3)]
        e = [sum(le[a][k] * z[k] for k in range(a + 1)) for a in range(3)]
        mean = quad_mean(x, QG, quad, QB, QTERMS)
        out.append(tuple(m + d for m, d in zip(mean, e, strict=True)))
    return out


class QuadraticFitTests(unittest.TestCase):
    """The least-squares fit with a quadratic term per channel."""

    def test_terms_helpers(self) -> None:
        """The helpers list the pairs and invalid pairs are refused."""
        self.assertEqual(
            full_quadratic_terms(3), ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
        )
        self.assertEqual(square_terms(3), ((0, 0), (1, 1), (2, 2)))
        ys = draw_quadratic(1)
        for bad in (((1, 0),), ((0, 2),), ((0, 0), (0, 0)), ((0,),)):
            with self.assertRaises(ValueError):
                quadratic_gain_fit(QDESIGN, ys, bad)
        with self.assertRaises(ValueError):
            quadratic_gain_fit(QDESIGN[:6], ys[:6], QTERMS)

    def test_fx_05_strd_pontius_certified_values(self) -> None:
        """FX-05-STRD-PONTIUS: certified estimates and standard deviations.

        The quadratic load-cell calibration (one channel, one quantity, the
        square as the only term) matches the certified values to the 9 digits
        the fixture requires; the achieved log relative errors are checked
        against 11 for the estimates and 12 for the deviations.
        """
        record = fixture("FX-05-STRD-PONTIUS")
        out = record["outputs"]
        x, y = read_strd("Pontius.dat")
        self.assertEqual(len(x), 40)
        fit = quadratic_gain_fit(x, y, square_terms(1))
        got = [fit.offset[0], fit.gain[0][0], fit.quadratic[0][0]]
        for value, cert in zip(got, out["certified_estimates"], strict=True):  # type: ignore[index]
            self.assertGreaterEqual(log_relative_error(value, cert), 11.0)
        sds = [math.sqrt(fit.covariance[k][k]) for k in (2, 0, 1)]
        for value, cert in zip(sds, out["certified_sd"], strict=True):  # type: ignore[index]
            self.assertGreaterEqual(log_relative_error(value, cert), 12.0)
        self.assertGreaterEqual(
            log_relative_error(
                math.sqrt(fit.error_covariance[0][0]),
                out["certified_residual_sd"],  # type: ignore[index]
            ),
            12.0,
        )
        self.assertEqual(fit.dof, 37)

    def test_normal_equations_solved_by_elimination(self) -> None:
        """Coefficients and covariance equal the normal equations written out."""
        ys = draw_quadratic(2)
        fit = quadratic_gain_fit(QDESIGN, ys, QTERMS, error_covariance=QSE)
        rows = [[*x, *(x[k] * x[level] for k, level in QTERMS), 1.0] for x in QDESIGN]
        gram = mm(tr(rows), rows)
        w = len(rows[0])
        for j in range(3):
            rhs = [
                sum(rows[i][t] * ys[i][j] for i in range(len(rows))) for t in range(w)
            ]
            beta = solve(gram, rhs)
            got = [*fit.gain[j], *fit.quadratic[j], fit.offset[j]]
            for a, b in zip(got, beta, strict=True):
                self.assertLess(abs(a - b), 1e-11 * max(1.0, abs(b)))
        ginv = inv(gram)
        for j in range(3):
            for m in range(3):
                for t in range(w):
                    for s in range(w):
                        want = QSE[j][m] * ginv[t][s]
                        have = fit.covariance[j * w + t][m * w + s]
                        self.assertLess(abs(have - want), 1e-12 * max(1.0, abs(want)))

    def test_estimated_error_covariance_from_residuals(self) -> None:
        """Without a stated covariance it is ``R'R / (n - q - m - 1)``."""
        ys = draw_quadratic(3)
        fit = quadratic_gain_fit(QDESIGN, ys, QTERMS)
        self.assertEqual(fit.dof, 14 - 2 - 3 - 1)
        self.assertFalse(fit.error_known)
        res = [
            [ys[i][j] - fit.predict(QDESIGN[i])[j] for j in range(3)] for i in range(14)
        ]
        for j in range(3):
            for m in range(3):
                want = sum(res[i][j] * res[i][m] for i in range(14)) / fit.dof
                self.assertLess(abs(fit.error_covariance[j][m] - want), 1e-12)

    def test_exact_recovery_from_noise_free_readings(self) -> None:
        """Noise-free readings return the generating coefficients exactly."""
        ys = [tuple(quad_mean(x, QG, QQ, QB, QTERMS)) for x in QDESIGN]
        fit = quadratic_gain_fit(QDESIGN, ys, QTERMS, error_covariance=QSE)
        for j in range(3):
            for k in range(2):
                self.assertLess(abs(fit.gain[j][k] - QG[j][k]), 1e-11)
            for t in range(3):
                self.assertLess(abs(fit.quadratic[j][t] - QQ[j][t]), 1e-11)
            self.assertLess(abs(fit.offset[j] - QB[j]), 1e-11)

    def test_no_terms_equals_matrix_gain(self) -> None:
        """With no quadratic term the fit is the linear matrix-gain fit."""
        ys = draw_quadratic(4)
        for stated in (QSE, None):
            lin = matrix_gain_fit(QDESIGN, ys, error_covariance=stated)
            got = quadratic_gain_fit(QDESIGN, ys, (), error_covariance=stated)
            self.assertLess(scaled_gap(got.gain, lin.gain), 1e-12)
            self.assertLess(scaled_gap([got.offset], [lin.offset]), 1e-12)
            self.assertLess(scaled_gap(got.covariance, lin.covariance), 1e-12)
            self.assertLess(scaled_gap(got.design_inverse, lin.design_inverse), 1e-12)
            self.assertLess(
                scaled_gap(got.error_covariance, lin.error_covariance), 1e-12
            )
            self.assertEqual(got.dof, lin.dof)
        self.assertEqual(got.as_matrix_gain_fit().n, 14)
        with self.assertRaises(ValueError):
            quadratic_gain_fit(QDESIGN, ys, QTERMS).as_matrix_gain_fit()


class QuadraticInverseTests(unittest.TestCase):
    """Newton inversion and its first-order covariance."""

    def setUp(self) -> None:
        """Fit one record and fix a new reading."""
        self.fit = quadratic_gain_fit(
            QDESIGN, draw_quadratic(7), QTERMS, error_covariance=QSE
        )
        self.s0 = ((0.03, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.02))
        self.y0 = tuple(quad_mean((0.6, -0.9), QG, QQ, QB, QTERMS))

    def test_scalar_case_equals_the_closed_root(self) -> None:
        """One channel, one quantity: the root of ``c x^2 + g x + b = y0``."""
        x = [float(i) - 3.0 for i in range(9)]
        rng = random.Random(9)
        y = [0.4 + 1.8 * v + 0.12 * v * v + rng.gauss(0.0, 0.05) for v in x]
        fit = quadratic_gain_fit(x, y, square_terms(1), error_covariance=((0.0025,),))
        g, c, b = fit.gain[0][0], fit.quadratic[0][0], fit.offset[0]
        for y0 in (3.7, 0.9, -0.6):
            inv_ = quadratic_gain_inverse_prediction(fit, (y0,), ((0.0025,),))
            disc = g * g - 4.0 * c * (b - y0)
            root = (-g + math.sqrt(disc)) / (2.0 * c)
            self.assertLess(abs(inv_.x[0] - root), 1e-12 * max(1.0, abs(root)))
            self.assertTrue(inv_.converged)
            # the scalar budget: u^2 from the delta method written out
            phi = (root, root * root, 1.0)
            slope = g + 2.0 * c * root
            var = sum(
                phi[s] * phi[t] * fit.covariance[s][t]
                for s in range(3)
                for t in range(3)
            )
            want = (var + 0.0025) / slope**2
            self.assertLess(abs(inv_.covariance[0][0] - want) / want, 1e-10)

    def test_square_system_solves_the_reading(self) -> None:
        """For ``p = q`` the estimate reproduces the reading, residual zero."""
        fit = quadratic_gain_fit(
            QDESIGN,
            [r[:2] for r in draw_quadratic(7)],
            QTERMS,
            error_covariance=tuple(r[:2] for r in QSE[:2]),
        )
        y0 = tuple(quad_mean((0.6, -0.9), QG, QQ, QB, QTERMS))[:2]
        inv_ = quadratic_gain_inverse_prediction(fit, y0, ((0.03, 0.0), (0.0, 0.04)))
        mean = fit.predict(inv_.x)
        for a, b in zip(mean, y0, strict=True):
            self.assertLess(abs(a - b), 1e-12)
        self.assertLess(max(abs(r) for r in inv_.residual), 1e-12)
        self.assertTrue(inv_.converged)
        self.assertLess(max(abs(v) for v in inv_.x), 5.0)

    def test_overdetermined_stationarity_by_differences(self) -> None:
        """For ``p > q`` the gradient of the weighted objective vanishes."""
        fit, y0 = (
            self.fit,
            tuple(v + d for v, d in zip(self.y0, (0.5, -0.45, 0.4), strict=True)),
        )
        inv_ = quadratic_gain_inverse_prediction(fit, y0, self.s0)
        w = inv_.weights

        def obj(x: list[float]) -> float:
            """Return the weighted squared residual.

            Args:
                x: Reference vector.

            Returns:
                ``r' W r``.

            References:
                [EQ-MEAS-CAL-084].

            """
            r = [a - b for a, b in zip(y0, fit.predict(x), strict=True)]
            return sum(r[i] * w[i][j] * r[j] for i in range(3) for j in range(3))

        x_hat = list(inv_.x)
        for i in range(2):
            up, dn = list(x_hat), list(x_hat)
            up[i] += 1e-5
            dn[i] -= 1e-5
            self.assertLess(abs(obj(up) - obj(dn)) / 2e-5, 1e-6)
        self.assertGreater(max(abs(r) for r in inv_.residual), 0.05)
        for dx in ((1e-3, 0.0), (0.0, 1e-3), (-1e-3, 1e-3)):
            moved = [a + b for a, b in zip(x_hat, dx, strict=True)]
            self.assertGreater(obj(moved), obj(x_hat))

    def _shifted_fit(self, index: int, delta: float) -> object:
        """Return the fit with one stacked coefficient shifted.

        Args:
            index: Stacked position ``j (q + m + 1) + t``.
            delta: Shift.

        Returns:
            The modified fit.

        References:
            [EQ-MEAS-CAL-084]. No mathematical equation is evaluated.

        """
        w = 2 + 3 + 1
        j, t = divmod(index, w)
        gain = [list(r) for r in self.fit.gain]
        quad = [list(r) for r in self.fit.quadratic]
        off = list(self.fit.offset)
        if t < 2:
            gain[j][t] += delta
        elif t < 5:
            quad[j][t - 2] += delta
        else:
            off[j] += delta
        return replace(
            self.fit,
            gain=tuple(tuple(r) for r in gain),
            quadratic=tuple(tuple(r) for r in quad),
            offset=tuple(off),
        )

    def test_parameter_and_reading_jacobians_by_differences(self) -> None:
        """The implicit-function Jacobians equal dense central differences.

        Every stacked coefficient and every component of the reading is
        shifted, the estimate recomputed by Newton iteration and the
        difference quotient compared with the analytic column, for the
        weighted over-determined problem (``p = 3``) at a reading with a
        non-zero residual.
        """
        y0 = tuple(v + d for v, d in zip(self.y0, (0.5, -0.45, 0.4), strict=True))
        base = quadratic_gain_inverse_prediction(self.fit, y0, self.s0)
        h = 1e-6
        cols = []
        for idx in range(18):
            up = quadratic_gain_inverse_prediction(
                self._shifted_fit(idx, h), y0, self.s0, weights=base.weights
            )  # type: ignore[arg-type]
            dn = quadratic_gain_inverse_prediction(
                self._shifted_fit(idx, -h), y0, self.s0, weights=base.weights
            )  # type: ignore[arg-type]
            cols.append([(a - b) / (2.0 * h) for a, b in zip(up.x, dn.x, strict=True)])
        self.assertLess(scaled_gap(base.parameter_jacobian, tr(cols)), 1e-6)
        rcols = []
        for j in range(3):
            up_y, dn_y = list(y0), list(y0)
            up_y[j] += h
            dn_y[j] -= h
            up = quadratic_gain_inverse_prediction(
                self.fit, up_y, self.s0, weights=base.weights
            )
            dn = quadratic_gain_inverse_prediction(
                self.fit, dn_y, self.s0, weights=base.weights
            )
            rcols.append([(a - b) / (2.0 * h) for a, b in zip(up.x, dn.x, strict=True)])
        self.assertLess(scaled_gap(base.reading_jacobian, tr(rcols)), 1e-6)
        j_mat, m_mat = lists(base.parameter_jacobian), lists(base.reading_jacobian)
        sandwich = mm(mm(j_mat, lists(self.fit.covariance)), tr(j_mat))
        reading = mm(mm(m_mat, lists(self.s0)), tr(m_mat))
        want = [[sandwich[i][k] + reading[i][k] for k in range(2)] for i in range(2)]
        self.assertLess(scaled_gap(base.covariance, want), 1e-12)

    def test_square_system_jacobian_by_differences(self) -> None:
        """The square case equals central differences of the root, too."""
        fit2 = quadratic_gain_fit(
            QDESIGN,
            [r[:2] for r in draw_quadratic(7)],
            QTERMS,
            error_covariance=tuple(r[:2] for r in QSE[:2]),
        )
        y0 = tuple(quad_mean((0.6, -0.9), QG, QQ, QB, QTERMS))[:2]
        s2 = ((0.03, 0.0), (0.0, 0.04))
        base = quadratic_gain_inverse_prediction(fit2, y0, s2)
        h = 1e-6
        cols = []
        for idx in range(12):
            j, t = divmod(idx, 6)
            outs = []
            for sign in (1.0, -1.0):
                gain = [list(r) for r in fit2.gain]
                quad = [list(r) for r in fit2.quadratic]
                off = list(fit2.offset)
                if t < 2:
                    gain[j][t] += sign * h
                elif t < 5:
                    quad[j][t - 2] += sign * h
                else:
                    off[j] += sign * h
                shifted = replace(
                    fit2,
                    gain=tuple(tuple(r) for r in gain),
                    quadratic=tuple(tuple(r) for r in quad),
                    offset=tuple(off),
                )
                outs.append(quadratic_gain_inverse_prediction(shifted, y0, s2).x)
            cols.append([(a - b) / (2.0 * h) for a, b in zip(*outs, strict=True)])
        self.assertLess(scaled_gap(base.parameter_jacobian, tr(cols)), 1e-6)

    def test_zero_quadratic_coefficients_equal_the_linear_result(self) -> None:
        """Zero quadratic coefficients reproduce the linear matrix-gain result.

        With no terms the whole inverse prediction equals
        ``matrix_gain_inverse_prediction`` at 1e-12 (estimate, covariance and
        both Jacobians). With terms present but data generated with zero
        quadratic coefficients and no noise, the estimate equals the linear
        one at 1e-12 and the columns of the Jacobian for the gains and the
        offsets equal the linear Jacobian.
        """
        ys = draw_quadratic(5)
        lin = matrix_gain_fit(QDESIGN, ys, error_covariance=QSE)
        none = quadratic_gain_fit(QDESIGN, ys, (), error_covariance=QSE)
        a = matrix_gain_inverse_prediction(lin, self.y0, self.s0)
        b = quadratic_gain_inverse_prediction(none, self.y0, self.s0)
        self.assertLess(scaled_gap([a.x], [b.x]), 1e-12)
        self.assertLess(scaled_gap(a.covariance, b.covariance), 1e-12)
        self.assertLess(scaled_gap(a.parameter_jacobian, b.parameter_jacobian), 1e-12)
        self.assertLess(scaled_gap(a.reading_jacobian, b.reading_jacobian), 1e-12)
        zero = tuple((0.0,) * 3 for _ in range(3))
        clean = [tuple(quad_mean(x, QG, zero, QB, QTERMS)) for x in QDESIGN]
        qfit = quadratic_gain_fit(QDESIGN, clean, QTERMS, error_covariance=QSE)
        lfit = matrix_gain_fit(QDESIGN, clean, error_covariance=QSE)
        y_new = tuple(quad_mean((0.6, -0.9), QG, zero, QB, QTERMS))
        qa = quadratic_gain_inverse_prediction(qfit, y_new, self.s0)
        la = matrix_gain_inverse_prediction(lfit, y_new, self.s0)
        self.assertLess(scaled_gap([qa.x], [la.x]), 1e-12)
        keep = [j * 6 + t for j in range(3) for t in (0, 1, 5)]
        sub = [[row[c] for c in keep] for row in lists(qa.parameter_jacobian)]
        self.assertLess(scaled_gap(sub, la.parameter_jacobian), 1e-11)
        self.assertLess(scaled_gap(qa.reading_jacobian, la.reading_jacobian), 1e-11)

    def test_rejections(self) -> None:
        """Wrong shapes and a bad tolerance are refused."""
        with self.assertRaises(ValueError):
            quadratic_gain_inverse_prediction(self.fit, (1.0, 2.0), self.s0)
        with self.assertRaises(ValueError):
            quadratic_gain_inverse_prediction(self.fit, self.y0, self.s0, tolerance=0.0)
        with self.assertRaises(ValueError):
            quadratic_gain_inverse_prediction(self.fit, self.y0, self.s0, start=(1.0,))


class QuadraticCoverageTests(unittest.TestCase):
    """Seeded coverage of the inverse prediction with a quadratic term."""

    def test_square_system_coverage_and_linear_bias(self) -> None:
        """Two channels, two quantities: nominal coverage, biased linear fit.

        The region of the quadratic fit covers at the nominal level within
        three Monte Carlo standard errors, both components of the bias of
        the estimate are within three standard errors of zero, the linear fit
        that omits the quadratic term is biased by more than three standard
        errors in at least one component, and the mean predicted covariance
        equals the sample covariance within three relative standard errors
        of a variance.
        """
        study = quadratic_gain_coverage_study(
            QG[:2],
            QQ[:2],
            QB[:2],
            QTERMS,
            QDESIGN,
            (0.6, -0.9),
            tuple(r[:2] for r in QSE[:2]),
            ((0.03, 0.0), (0.0, 0.04)),
            replications=300,
            seed=3,
        )
        self.assertEqual(study.not_converged, 0)
        self.assertLess(abs(study.coverage - 0.95), 3.0 * max(study.mcse, 0.0126))
        for b, s in zip(study.bias, study.bias_mcse, strict=True):
            self.assertLess(abs(b), 3.0 * s)
        self.assertTrue(
            any(
                abs(b) > 3.0 * s
                for b, s in zip(study.linear_bias, study.linear_bias_mcse, strict=True)
            )
        )
        tol = 3.0 * math.sqrt(2.0 / (study.replications - 1))
        for i in range(2):
            ratio = (
                study.mean_predicted_covariance[i][i] / study.empirical_covariance[i][i]
            )
            self.assertLess(abs(ratio - 1.0), tol)

    def test_overdetermined_coverage(self) -> None:
        """Three channels, two quantities: the region is not liberal."""
        study = quadratic_gain_coverage_study(
            QG,
            QQ,
            QB,
            QTERMS,
            QDESIGN,
            (0.6, -0.9),
            QSE,
            ((0.03, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.02)),
            replications=300,
            seed=3,
        )
        self.assertLess(study.not_converged, 3)
        self.assertGreater(study.coverage, 0.95 - 3.0 * study.mcse)
        self.assertLess(study.coverage, 0.995)
        self.assertLess(study.linear_coverage, study.coverage)

    def test_rejections(self) -> None:
        """Too few replications or a wrong quadratic shape are refused."""
        args = (
            QG,
            QQ,
            QB,
            QTERMS,
            QDESIGN,
            (0.6, -0.9),
            QSE,
            ((0.03, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.02)),
        )
        with self.assertRaises(ValueError):
            quadratic_gain_coverage_study(*args, replications=5)
        with self.assertRaises(ValueError):
            quadratic_gain_coverage_study(QG, QQ[:2], *args[2:], replications=20)


if __name__ == "__main__":
    unittest.main()
