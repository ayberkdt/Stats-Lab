"""Tests for second-order rotation uncertainty and composed uncertain links.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for these functions, so no ``FX-`` identifier is used; every
formula is derived in the library. Oracles, all independent of the code path
of the library:

- exact Gauss-Hermite quadrature over the Gaussian errors of the exact
  rotation (Rodrigues' formula, built here from the sine and cosine of the
  angle, not from the truncated series of the library), with the quadrature
  itself shown to have converged by comparing two orders;
- the existing first-order function
  ``uncertis.measurement.rotate_with_attitude_uncertainty``;
- a seeded simulation compared within a few Monte Carlo standard errors;
- the exact identity ``exp([t]x) R = R exp([R^T t]x)`` between the two angle
  conventions, and the closed form of one rotation against the polynomial
  expansion used for chains.

Analytic values are compared at relative 1e-12.

References:
    [EQ-MEAS-TIME-050], [EQ-MEAS-TIME-051], [EQ-MEAS-TIME-052],
    [EQ-MEAS-TIME-053], [EQ-MEAS-TIME-016].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.measurement import (
    FramedVector,
    FrameGraph,
    PropagatedPoint,
    Quaternion,
    UncertainLink,
    propagate_through_links,
    rotate_with_attitude_uncertainty,
    rotate_with_attitude_uncertainty_second_order,
)
from uncertis.numerics.linalg import cholesky, matmul, transpose
from uncertis.uq.modeling.inputs import gauss_hermite

Matrix = tuple[tuple[float, ...], ...]


def rodrigues(theta: Sequence[float]) -> Matrix:
    """Return the exact rotation matrix ``exp([theta]x)``.

    Args:
        theta: Rotation vector.

    Returns:
        ``I + sin(a)/a K + (1 - cos(a))/a^2 K^2`` with ``a = |theta|``.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    a = math.sqrt(sum(v * v for v in theta))
    k = (
        (0.0, -theta[2], theta[1]),
        (theta[2], 0.0, -theta[0]),
        (-theta[1], theta[0], 0.0),
    )
    c1 = 1.0 if a < 1e-8 else math.sin(a) / a
    c2 = 0.5 if a < 1e-8 else (1.0 - math.cos(a)) / (a * a)
    k2 = tuple(
        tuple(sum(k[i][m] * k[m][j] for m in range(3)) for j in range(3))
        for i in range(3)
    )
    return tuple(
        tuple((1.0 if i == j else 0.0) + c1 * k[i][j] + c2 * k2[i][j] for j in range(3))
        for i in range(3)
    )


def mat_vec(m: Matrix, v: Sequence[float]) -> tuple[float, ...]:
    """Return ``m v``.

    Args:
        m: 3 x 3 matrix.
        v: Three-vector.

    Returns:
        The product.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))


def exact_moments(
    func: Callable[[Sequence[float]], tuple[float, ...]],
    factor: Sequence[Sequence[float]],
    nodes: int,
) -> tuple[tuple[float, ...], Matrix]:
    """Return mean and covariance of ``func(L z)``, ``z ~ N(0, I)``, by quadrature.

    Args:
        func: Function of the error vector returning a three-vector.
        factor: Matrix ``L`` (rows: error components, columns: ``z``).
        nodes: Gauss-Hermite nodes per dimension.

    Returns:
        The mean and the covariance of the output.

    References:
        [REF-JCGM-101-2008]. No mathematical equation is evaluated.

    """
    z, w = gauss_hermite(nodes)
    dim = len(factor[0])
    mean = [0.0, 0.0, 0.0]
    second = [[0.0] * 3 for _ in range(3)]
    for idx in itertools.product(range(nodes), repeat=dim):
        weight = 1.0
        for i in idx:
            weight *= w[i]
        u = [z[i] for i in idx]
        err = [sum(row[k] * u[k] for k in range(dim)) for row in factor]
        out = func(err)
        for a in range(3):
            mean[a] += weight * out[a]
            for b in range(3):
                second[a][b] += weight * out[a] * out[b]
    cov = tuple(
        tuple(second[a][b] - mean[a] * mean[b] for b in range(3)) for a in range(3)
    )
    return tuple(mean), cov


def max_abs_diff(a: Matrix, b: Matrix) -> float:
    """Return the largest absolute entry of ``a - b``.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        The maximum absolute difference.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return max(
        abs(p - q)
        for r1, r2 in zip(a, b, strict=True)
        for p, q in zip(r1, r2, strict=True)
    )


def scaled(m: Matrix, factor: float) -> Matrix:
    """Return ``factor * m``.

    Args:
        m: Matrix.
        factor: Scalar.

    Returns:
        The scaled matrix.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return tuple(tuple(factor * v for v in row) for row in m)


QUAT = Quaternion.from_euler_zyx(0.4, -0.3, 0.7)
VEC = FramedVector((1.2, -0.7, 0.5), "sensor", "m")
S_THETA: Matrix = (
    (0.040, 0.012, -0.006),
    (0.012, 0.025, 0.008),
    (-0.006, 0.008, 0.030),
)
S_POINT: Matrix = (
    (0.010, 0.002, 0.000),
    (0.002, 0.020, -0.003),
    (0.000, -0.003, 0.015),
)
QUAT_B = Quaternion.from_euler_zyx(-0.5, 0.2, 0.3)


def link_params(scale: float) -> Matrix:
    """Return a positive-definite 6 x 6 covariance of ``(theta, tau)``.

    Args:
        scale: Multiplier of the angle block (the translation block is fixed).

    Returns:
        The covariance, with a correlation between angle and translation.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    rows = []
    for i in range(6):
        row = []
        for j in range(6):
            if i < 3 and j < 3:
                row.append(scale * S_THETA[i][j])
            elif i >= 3 and j >= 3:
                row.append(0.004 * (1.0 if i == j else 0.0) + 0.0005)
            else:
                row.append(0.002 * scale * ((i + j) % 3 - 1))
        rows.append(tuple(row))
    sym = tuple(
        tuple(0.5 * (rows[i][j] + rows[j][i]) for j in range(6)) for i in range(6)
    )
    cholesky(sym)  # raises if it were not positive definite
    return sym


class FirstOrderAgreementTests(unittest.TestCase):
    """The first-order part equals the existing function."""

    def test_single_rotation_first_order_equals_existing(self) -> None:
        """Both angle conventions, with and without a vector covariance."""
        for error_in in ("target", "source"):
            for s_x in (None, S_POINT):
                v = FramedVector(VEC.values, "sensor", "m", s_x)
                old = rotate_with_attitude_uncertainty(
                    QUAT, v, S_THETA, "body", error_in=error_in
                )
                new = rotate_with_attitude_uncertainty_second_order(
                    QUAT, v, S_THETA, "body", error_in=error_in
                )
                assert old.covariance is not None
                self.assertLess(
                    max_abs_diff(new.first_order_covariance, old.covariance),
                    1e-12 * 0.1,
                )
                for p, q in zip(new.nominal, old.values, strict=True):
                    self.assertAlmostEqual(p, q, delta=1e-14)

    def test_chain_order_one_equals_existing_single_link(self) -> None:
        """A chain of one link at order one is the first-order result."""
        link = UncertainLink(
            QUAT.to_frame_rotation("sensor", "body"),
            covariance=tuple(
                tuple(S_THETA[i][j] if i < 3 and j < 3 else 0.0 for j in range(6))
                for i in range(6)
            ),
        )
        old = rotate_with_attitude_uncertainty(QUAT, VEC, S_THETA, "body")
        new = propagate_through_links(VEC, [link], order=1)
        assert old.covariance is not None
        self.assertLess(max_abs_diff(new.covariance, old.covariance), 1e-13)
        self.assertEqual(new.mean, new.nominal)
        self.assertEqual(new.order, 1)

    def test_zero_uncertainty_is_the_nominal_point(self) -> None:
        """No error: mean is the nominal value and the covariance is zero."""
        zero: Matrix = tuple(tuple(0.0 for _ in range(3)) for _ in range(3))
        res = rotate_with_attitude_uncertainty_second_order(QUAT, VEC, zero, "body")
        self.assertEqual(res.mean_shift, (0.0, 0.0, 0.0))
        self.assertEqual(max_abs_diff(res.covariance, zero), 0.0)
        self.assertEqual(res.relative_covariance_correction, 0.0)


class SingleRotationSecondOrderTests(unittest.TestCase):
    """Closed form of one rotation against exact quadrature."""

    def test_isotropic_mean_shift_is_minus_variance_times_vector(self) -> None:
        """``S = s^2 I`` gives ``1/2 (s^2 - 3 s^2) y = -s^2 y`` (analytic)."""
        s2 = 0.03
        cov = tuple(tuple(s2 if i == j else 0.0 for j in range(3)) for i in range(3))
        res = rotate_with_attitude_uncertainty_second_order(QUAT, VEC, cov, "body")
        for shift, y in zip(res.mean_shift, res.nominal, strict=True):
            self.assertAlmostEqual(shift, -s2 * y, delta=1e-12 * abs(y))

    def test_quadrature_has_converged(self) -> None:
        """Five, seven and nine Gauss-Hermite nodes agree, so the oracle is exact."""
        factor = cholesky(S_THETA)
        y0 = QUAT.rotate(VEC.values)

        def func(t: Sequence[float]) -> tuple[float, ...]:
            return mat_vec(rodrigues(t), y0)

        m5, c5 = exact_moments(func, factor, 5)
        m7, c7 = exact_moments(func, factor, 7)
        m9, c9 = exact_moments(func, factor, 9)
        self.assertLess(max(abs(a - b) for a, b in zip(m5, m7, strict=True)), 1e-10)
        self.assertLess(max_abs_diff(c5, c7), 1e-8)
        self.assertLess(max(abs(a - b) for a, b in zip(m7, m9, strict=True)), 1e-13)
        self.assertLess(max_abs_diff(c7, c9), 1e-12)

    def test_second_order_against_exact_quadrature_target(self) -> None:
        """Mean and covariance of ``exp([t]x) R x`` with a vector covariance."""
        v = FramedVector(VEC.values, "sensor", "m", S_POINT)
        res = rotate_with_attitude_uncertainty_second_order(QUAT, v, S_THETA, "body")
        rot = QUAT.to_matrix()
        l_t = cholesky(S_THETA)
        l_x = cholesky(S_POINT)

        def func(e: Sequence[float]) -> tuple[float, ...]:
            x = tuple(a + b for a, b in zip(VEC.values, e[3:], strict=True))
            return mat_vec(rodrigues(e[:3]), mat_vec(rot, x))

        mean, cov = exact_moments(func, factor_block(l_t, l_x), 5)
        err_mean_2 = max(abs(a - b) for a, b in zip(res.mean, mean, strict=True))
        err_mean_1 = max(abs(a - b) for a, b in zip(res.nominal, mean, strict=True))
        err_cov_2 = max_abs_diff(res.covariance, cov)
        err_cov_1 = max_abs_diff(res.first_order_covariance, cov)
        self.assertLess(err_mean_2, 0.03 * err_mean_1)
        self.assertLess(err_cov_2, 0.08 * err_cov_1)
        self.assertLess(err_mean_2, 1.5e-3)

    def test_error_scaling_orders(self) -> None:
        """Halving the angles cuts the error by 2^6 (second) and 2^4 (first)."""
        y0 = QUAT.rotate(VEC.values)
        results = []
        for factor_scale in (1.0, 0.5):
            cov = scaled(S_THETA, factor_scale**2)
            res = rotate_with_attitude_uncertainty_second_order(QUAT, VEC, cov, "body")
            l_t = cholesky(cov)
            mean, ecov = exact_moments(lambda t: mat_vec(rodrigues(t), y0), l_t, 5)
            results.append(
                (
                    max_abs_diff(res.first_order_covariance, ecov),
                    max_abs_diff(res.covariance, ecov),
                    max(abs(a - b) for a, b in zip(res.mean, mean, strict=True)),
                    max(abs(a - b) for a, b in zip(res.nominal, mean, strict=True)),
                )
            )
        first_ratio = results[0][0] / results[1][0]
        second_ratio = results[0][1] / results[1][1]
        mean_ratio = results[0][2] / results[1][2]
        shift_ratio = results[0][3] / results[1][3]
        self.assertAlmostEqual(first_ratio, 16.0, delta=2.5)
        self.assertGreater(second_ratio, 40.0)
        self.assertGreater(mean_ratio, 10.0)
        self.assertAlmostEqual(shift_ratio, 4.0, delta=0.6)

    def test_second_order_against_exact_quadrature_source(self) -> None:
        """The source-frame error ``R exp([t]x) x``."""
        v = FramedVector(VEC.values, "sensor", "m", S_POINT)
        res = rotate_with_attitude_uncertainty_second_order(
            QUAT, v, S_THETA, "body", error_in="source"
        )
        rot = QUAT.to_matrix()
        l_t = cholesky(S_THETA)
        l_x = cholesky(S_POINT)

        def func(e: Sequence[float]) -> tuple[float, ...]:
            x = tuple(a + b for a, b in zip(VEC.values, e[3:], strict=True))
            return mat_vec(rot, mat_vec(rodrigues(e[:3]), x))

        mean, cov = exact_moments(func, factor_block(l_t, l_x), 5)
        self.assertLess(
            max(abs(a - b) for a, b in zip(res.mean, mean, strict=True)), 1.5e-3
        )
        self.assertLess(
            max_abs_diff(res.covariance, cov),
            0.1 * max_abs_diff(res.first_order_covariance, cov),
        )

    def test_conventions_are_the_same_distribution(self) -> None:
        """``exp([t]x) R = R exp([R^T t]x)``: the two results are identical."""
        rot = QUAT.to_matrix()
        s_source = matmul(matmul(transpose(rot), S_THETA), rot)
        v = FramedVector(VEC.values, "sensor", "m", S_POINT)
        a = rotate_with_attitude_uncertainty_second_order(QUAT, v, S_THETA, "body")
        b = rotate_with_attitude_uncertainty_second_order(
            QUAT, v, s_source, "body", error_in="source"
        )
        self.assertLess(max_abs_diff(a.covariance, b.covariance), 1e-14)
        self.assertLess(
            max(abs(p - q) for p, q in zip(a.mean, b.mean, strict=True)), 1e-14
        )

    def test_simulation_within_standard_errors(self) -> None:
        """Seeded simulation of the exact rotation, mean and covariance."""
        rng = random.Random(20261203)
        n = 8000
        big = scaled(S_THETA, 2.0)
        l_t = cholesky(big)
        y0 = QUAT.rotate(VEC.values)
        samples = []
        for _ in range(n):
            u = [rng.gauss(0.0, 1.0) for _ in range(3)]
            t = [sum(l_t[i][k] * u[k] for k in range(3)) for i in range(3)]
            samples.append(mat_vec(rodrigues(t), y0))
        res = rotate_with_attitude_uncertainty_second_order(QUAT, VEC, big, "body")
        z_first, z_second = simulation_z_scores(samples, res)
        self.assertLess(max(abs(z) for z in z_second), 4.0)
        self.assertGreater(max(abs(z) for z in z_first), 6.0)


def factor_block(l_a: Matrix, l_b: Matrix) -> tuple[tuple[float, ...], ...]:
    """Return the block-diagonal factor of two independent error groups.

    Args:
        l_a: Cholesky factor of the first group.
        l_b: Cholesky factor of the second group.

    Returns:
        The 6 x 6 block-diagonal matrix.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return tuple(tuple(r) + (0.0,) * 3 for r in l_a) + tuple(
        (0.0,) * 3 + tuple(r) for r in l_b
    )


def simulation_z_scores(
    samples: Sequence[Sequence[float]], res: PropagatedPoint
) -> tuple[list[float], list[float]]:
    """Return z-scores of the mean and covariance entries of a sample.

    The first list uses the nominal mean and the first-order covariance, the
    second the second-order mean and covariance; the standard errors come
    from the sample of products.

    Args:
        samples: Simulated three-vectors.
        res: A :class:`PropagatedPoint`.

    Returns:
        The z-scores of the first-order and of the second-order result.

    References:
        [REF-JCGM-101-2008]. No mathematical equation is evaluated.

    """
    n = len(samples)
    mean_hat = [sum(s[a] for s in samples) / n for a in range(3)]
    z1: list[float] = []
    z2: list[float] = []
    nominal = res.nominal
    mean2 = res.mean
    cov1 = res.first_order_covariance
    cov2 = res.covariance
    for a in range(3):
        dev = [s[a] - mean_hat[a] for s in samples]
        se = math.sqrt(sum(d * d for d in dev) / (n - 1) / n)
        z1.append((mean_hat[a] - nominal[a]) / se)
        z2.append((mean_hat[a] - mean2[a]) / se)
    for a in range(3):
        for b in range(a, 3):
            prod = [(s[a] - mean_hat[a]) * (s[b] - mean_hat[b]) for s in samples]
            est = sum(prod) / (n - 1)
            se = math.sqrt(sum((p - sum(prod) / n) ** 2 for p in prod) / (n - 1) / n)
            z1.append((est - cov1[a][b]) / se)
            z2.append((est - cov2[a][b]) / se)
    return z1, z2


# ------------------------------------------------------------------ chains


def chain_function(
    links: Sequence[tuple[Matrix, tuple[float, ...]]],
    point: Sequence[float],
    error_in: str,
) -> Callable[[Sequence[float]], tuple[float, ...]]:
    """Return the exact chain map of the errors ``(theta, tau, ..., dx)``.

    Args:
        links: Pairs of nominal rotation matrix and translation.
        point: Nominal point.
        error_in: ``"target"`` or ``"source"``.

    Returns:
        A function of the error vector (6 per link, then 3 for the point).

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    n = len(links)

    def func(e: Sequence[float]) -> tuple[float, ...]:
        p = (
            tuple(point[i] + e[6 * n + i] for i in range(3))
            if len(e) > 6 * n
            else tuple(point)
        )
        for k, (rot, trans) in enumerate(links):
            g = rodrigues(e[6 * k : 6 * k + 3])
            if error_in == "target":
                p = mat_vec(g, mat_vec(rot, p))
            else:
                p = mat_vec(rot, mat_vec(g, p))
            p = tuple(p[i] + trans[i] + e[6 * k + 3 + i] for i in range(3))
        return p

    return func


FRAME_A = QUAT.to_frame_rotation("sensor", "body")
FRAME_B = QUAT_B.to_frame_rotation("body", "world")
TRANS_A = (0.30, -0.10, 0.20)
TRANS_B = (-0.05, 0.40, 0.10)


class ChainTests(unittest.TestCase):
    """Composition of uncertain links."""

    def test_nominal_equals_frame_graph_composition(self) -> None:
        """With no uncertainty the chain is ``R2 (R1 x + t1) + t2``."""
        graph = FrameGraph()
        graph.add(FRAME_A)
        graph.add(FRAME_B)
        composed = graph.transform("sensor", "world").matrix
        res = propagate_through_links(
            VEC,
            [UncertainLink(FRAME_A, TRANS_A), UncertainLink(FRAME_B, TRANS_B)],
        )
        r2 = FRAME_B.matrix
        expect = tuple(
            a + b + c
            for a, b, c in zip(
                mat_vec(composed, VEC.values),
                mat_vec(r2, TRANS_A),
                TRANS_B,
                strict=True,
            )
        )
        for p, q in zip(res.mean, expect, strict=True):
            self.assertAlmostEqual(p, q, delta=1e-14)
        self.assertEqual(res.frame, "world")
        self.assertEqual(res.unit, "m")

    def test_chain_of_one_equals_single_rotation_closed_form(self) -> None:
        """Polynomial route against the closed form, both conventions."""
        for error_in in ("target", "source"):
            v = FramedVector(VEC.values, "sensor", "m", S_POINT)
            link = UncertainLink(
                FRAME_A,
                covariance=tuple(
                    tuple(S_THETA[i][j] if i < 3 and j < 3 else 0.0 for j in range(6))
                    for i in range(6)
                ),
            )
            chain = propagate_through_links(v, [link], error_in=error_in)
            single = rotate_with_attitude_uncertainty_second_order(
                QUAT, v, S_THETA, "body", error_in=error_in
            )
            self.assertLess(max_abs_diff(chain.covariance, single.covariance), 1e-13)
            self.assertLess(
                max_abs_diff(
                    chain.first_order_covariance, single.first_order_covariance
                ),
                1e-13,
            )
            for p, q in zip(chain.mean, single.mean, strict=True):
                self.assertAlmostEqual(p, q, delta=1e-13)

    def test_translation_alone_adds_its_covariance(self) -> None:
        """No angle error: ``S_y = R S_x R^T + S_tau`` exactly, and no shift."""
        s_tau = tuple(
            tuple(0.01 * (2.0 if i == j else 0.3) for j in range(3)) for i in range(3)
        )
        cov = tuple(
            tuple(s_tau[i - 3][j - 3] if i >= 3 and j >= 3 else 0.0 for j in range(6))
            for i in range(6)
        )
        v = FramedVector(VEC.values, "sensor", "m", S_POINT)
        res = propagate_through_links(v, [UncertainLink(FRAME_A, TRANS_A, cov)])
        rot = FRAME_A.matrix
        expect = tuple(
            tuple(a + b for a, b in zip(r1, r2, strict=True))
            for r1, r2 in zip(
                matmul(matmul(rot, S_POINT), transpose(rot)), s_tau, strict=True
            )
        )
        self.assertLess(max_abs_diff(res.covariance, expect), 1e-14)
        self.assertEqual(max(abs(s) for s in res.mean_shift), 0.0)

    def test_independent_chain_quadrature_rotation_and_translation(self) -> None:
        """Two links with correlated errors of rank four against quadrature."""
        factor = (
            (0.20, 0.05, 0.00, 0.03),
            (0.00, 0.18, 0.04, -0.02),
            (0.05, 0.00, 0.15, 0.04),
            (0.06, 0.01, 0.02, 0.00),
            (0.01, 0.05, 0.00, 0.02),
            (0.00, 0.02, 0.05, 0.01),
            (0.04, -0.03, 0.00, 0.17),
            (0.02, 0.05, 0.19, 0.00),
            (-0.03, 0.00, 0.04, 0.16),
            (0.00, 0.03, 0.01, 0.05),
            (0.02, 0.00, 0.04, 0.03),
            (0.05, 0.01, 0.00, 0.02),
        )
        joint = matmul(factor, transpose(factor))
        links = [UncertainLink(FRAME_A, TRANS_A), UncertainLink(FRAME_B, TRANS_B)]
        for error_in in ("target", "source"):
            res = propagate_through_links(
                VEC, links, joint_covariance=joint, error_in=error_in
            )
            func = chain_function(
                [(FRAME_A.matrix, TRANS_A), (FRAME_B.matrix, TRANS_B)],
                VEC.values,
                error_in,
            )
            mean, cov = exact_moments(func, factor, 7)
            mean_err_1 = max(abs(a - b) for a, b in zip(res.nominal, mean, strict=True))
            mean_err_2 = max(abs(a - b) for a, b in zip(res.mean, mean, strict=True))
            cov_err_1 = max_abs_diff(res.first_order_covariance, cov)
            cov_err_2 = max_abs_diff(res.covariance, cov)
            self.assertLess(mean_err_2, 0.1 * mean_err_1)
            self.assertLess(cov_err_2, 0.15 * cov_err_1)
            self.assertGreater(res.relative_covariance_correction, 0.01)

    def test_three_links_independent_rotation_only_quadrature(self) -> None:
        """Three independent links, nine angles, against 3-point quadrature per link.

        Each link has a rank-one angle error, so the quadrature has three
        dimensions of 9 nodes.
        """
        q3 = Quaternion.from_euler_zyx(0.2, 0.5, -0.4)
        f3 = q3.to_frame_rotation("world", "tool")
        axes = ((0.12, 0.05, -0.03), (-0.04, 0.10, 0.06), (0.07, -0.05, 0.11))
        links = []
        for ax, fr in zip(axes, (FRAME_A, FRAME_B, f3), strict=True):
            cov6 = tuple(
                tuple(ax[i] * ax[j] if i < 3 and j < 3 else 0.0 for j in range(6))
                for i in range(6)
            )
            links.append(UncertainLink(fr, (0.1, 0.0, -0.2), cov6))
        res = propagate_through_links(VEC, links)
        fac = tuple(
            tuple(
                axes[i // 6][i % 6] if i % 6 < 3 and j == i // 6 else 0.0
                for j in range(3)
            )
            for i in range(18)
        )
        func = chain_function(
            [
                (FRAME_A.matrix, (0.1, 0.0, -0.2)),
                (FRAME_B.matrix, (0.1, 0.0, -0.2)),
                (f3.matrix, (0.1, 0.0, -0.2)),
            ],
            VEC.values,
            "target",
        )
        mean, cov = exact_moments(func, fac, 9)
        cov_err_1 = max_abs_diff(res.first_order_covariance, cov)
        cov_err_2 = max_abs_diff(res.covariance, cov)
        self.assertLess(cov_err_2, 0.2 * cov_err_1)
        self.assertLess(
            max(abs(a - b) for a, b in zip(res.mean, mean, strict=True)),
            0.2 * max(abs(a - b) for a, b in zip(res.nominal, mean, strict=True)),
        )

    def test_simulation_two_independent_links_with_translation(self) -> None:
        """Seeded simulation: the second-order result is within a few SE."""
        rng = random.Random(7041)
        n = 8000
        scale = 1.0
        c1 = link_params(scale)
        c2 = link_params(scale * 0.7)
        l1, l2, lx = cholesky(c1), cholesky(c2), cholesky(S_POINT)
        links = [
            UncertainLink(FRAME_A, TRANS_A, c1),
            UncertainLink(FRAME_B, TRANS_B, c2),
        ]
        point = FramedVector(VEC.values, "sensor", "m", S_POINT)
        res = propagate_through_links(point, links)
        func = chain_function(
            [(FRAME_A.matrix, TRANS_A), (FRAME_B.matrix, TRANS_B)], VEC.values, "target"
        )
        samples = []
        for _ in range(n):
            e: list[float] = []
            for chol, dim in ((l1, 6), (l2, 6), (lx, 3)):
                u = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                e.extend(sum(chol[i][k] * u[k] for k in range(dim)) for i in range(dim))
            samples.append(func(e))
        z_first, z_second = simulation_z_scores(samples, res)
        self.assertLess(max(abs(z) for z in z_second), 4.0)
        self.assertGreater(max(abs(z) for z in z_first), 4.0)

    def test_refusals(self) -> None:
        """Broken chain, wrong frame, mixed covariances, bad options."""
        la, lb = UncertainLink(FRAME_A), UncertainLink(FRAME_B)
        with self.assertRaises(ValueError):
            propagate_through_links(VEC, [])
        with self.assertRaises(ValueError):
            propagate_through_links(VEC, [lb])
        with self.assertRaises(ValueError):
            propagate_through_links(VEC, [la, la])
        with self.assertRaises(ValueError):
            propagate_through_links(VEC, [la], order=3)
        with self.assertRaises(ValueError):
            propagate_through_links(VEC, [la], error_in="body")
        with self.assertRaises(ValueError):
            propagate_through_links(
                VEC,
                [UncertainLink(FRAME_A, covariance=link_params(1.0))],
                joint_covariance=link_params(1.0),
            )
        with self.assertRaises(ValueError):
            propagate_through_links(VEC, [la], joint_covariance=link_params(1.0)[:3])
        with self.assertRaises(ValueError):
            UncertainLink(FRAME_A, (0.0, 0.0))
        with self.assertRaises(ValueError):
            UncertainLink(
                FRAME_A,
                covariance=tuple(tuple(0.0 for _ in range(3)) for _ in range(3)),
            )
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty_second_order(
                QUAT, VEC, ((1.0, 0.0), (0.0, 1.0)), "body"
            )
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty_second_order(
                QUAT, VEC, ((-1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0)), "body"
            )
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty_second_order(
                QUAT, FramedVector((1.0, 2.0), "sensor"), S_THETA, "body"
            )


if __name__ == "__main__":
    unittest.main()
