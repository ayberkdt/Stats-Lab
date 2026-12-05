"""Tests for attitudes with polynomial angles and uncertain coefficients.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for these functions, so no ``FX-`` identifier is used; every
formula is derived in the library. Oracles, all independent of the code path
of the library:

- the rotation matrix of ``Quaternion.from_euler_zyx`` and a product of three
  elementary rotations written in the test;
- central finite differences of the exact rotation matrix for the angular
  velocity (``[omega]x = R' R^T`` and ``R^T R'``) and of the rotated vector
  and the angular velocity for the dense Jacobian with respect to the
  coefficients;
- exact Gauss-Hermite quadrature over the six coefficients of a degree-one
  attitude (the first-order error must shrink like the square of the
  coefficient standard deviations);
- the static first-order function
  ``uncertis.measurement.rotate_with_attitude_uncertainty``;
- a seeded simulation compared within a few Monte Carlo standard errors.

Analytic values are compared at relative 1e-12.

References:
    [EQ-MEAS-TIME-070], [EQ-MEAS-TIME-071], [EQ-MEAS-TIME-072],
    [EQ-MEAS-TIME-016].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.measurement import (
    AttitudePolynomial,
    FramedVector,
    Quaternion,
    angular_velocity_at,
    attitude_error_covariance,
    euler_rate_matrix,
    rotate_at_time,
    rotate_with_attitude_uncertainty,
    rotation_zyx,
)
from uncertis.numerics.linalg import cholesky, matmul, transpose
from uncertis.uq.modeling.inputs import gauss_hermite

Matrix = tuple[tuple[float, ...], ...]

COEFFS = ((0.4, 0.15), (0.3, -0.1), (-0.5, 0.2))
EPOCH = 1.0
TIME = 2.5
X = (1.2, -0.7, 0.5)
LOWER = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.3, 0.9, 0.0, 0.0, 0.0, 0.0),
    (-0.2, 0.1, 0.8, 0.0, 0.0, 0.0),
    (0.1, -0.4, 0.2, 1.1, 0.0, 0.0),
    (0.0, 0.2, -0.3, 0.2, 0.7, 0.0),
    (0.2, 0.1, 0.1, -0.1, 0.3, 0.6),
)


def elementary(axis: int, angle: float) -> Matrix:
    """Return the rotation about one coordinate axis.

    Args:
        axis: 0, 1 or 2.
        angle: Angle in radians.

    Returns:
        The elementary rotation matrix.

    References:
        [EQ-MEAS-TIME-070].

    """
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    if axis == 1:
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def scaled_covariance(scale: float) -> Matrix:
    """Return ``scale^2 L L^T`` for the fixed lower-triangular factor.

    Args:
        scale: Standard-deviation scale.

    Returns:
        A positive-definite 6 x 6 covariance.

    References:
        [EQ-MEAS-TIME-071]. No mathematical equation is evaluated.

    """
    prod = matmul(LOWER, transpose(LOWER))
    return tuple(tuple(scale * scale * v for v in row) for row in prod)


def attitude(scale: float, degree: int = 1) -> AttitudePolynomial:
    """Return the test attitude with coefficient covariance ``scale^2 L L^T``.

    Args:
        scale: Standard-deviation scale of the coefficients.
        degree: ``1`` for the 6-dimensional case, ``0`` for a constant one.

    Returns:
        The attitude polynomial.

    References:
        [EQ-MEAS-TIME-070]. No mathematical equation is evaluated.

    """
    if degree == 1:
        return AttitudePolynomial(
            "body", "ned", COEFFS, scaled_covariance(scale), EPOCH
        )
    rows = tuple(row[:1] for row in COEFFS)
    cov = tuple(
        tuple(scaled_covariance(scale)[i][j] for j in (0, 2, 4)) for i in (0, 2, 4)
    )
    return AttitudePolynomial("body", "ned", rows, cov, EPOCH)


def rotated(coef: Sequence[float], time: float = TIME) -> tuple[float, ...]:
    """Return the quaternion rotation of ``X`` for stacked degree-one coefficients.

    Args:
        coef: ``(yaw0, yaw1, pitch0, pitch1, roll0, roll1)``.
        time: Time of the evaluation.

    Returns:
        ``R(t) X``.

    References:
        [EQ-MEAS-TIME-070].

    """
    tau = time - EPOCH
    yaw, pitch, roll = (coef[2 * j] + coef[2 * j + 1] * tau for j in range(3))
    return Quaternion.from_euler_zyx(yaw, pitch, roll).rotate(X)


def matrix_of(coef: Sequence[float], time: float) -> Matrix:
    """Return ``R(t)`` from the product of elementary rotations.

    Args:
        coef: Stacked degree-one coefficients.
        time: Time of the evaluation.

    Returns:
        ``R_z R_y R_x``.

    References:
        [EQ-MEAS-TIME-070].

    """
    tau = time - EPOCH
    yaw, pitch, roll = (coef[2 * j] + coef[2 * j + 1] * tau for j in range(3))
    return matmul(matmul(elementary(2, yaw), elementary(1, pitch)), elementary(0, roll))


def omega_fd(
    coef: Sequence[float], time: float, frame: str, h: float = 1e-3
) -> tuple[float, ...]:
    """Return the angular velocity from a Richardson difference of ``R``.

    Args:
        coef: Stacked degree-one coefficients.
        time: Time of the evaluation.
        frame: ``"target"`` for ``R' R^T`` or ``"source"`` for ``R^T R'``.
        h: Outer step of the difference.

    Returns:
        The vector of the antisymmetric matrix.

    References:
        [EQ-MEAS-TIME-072].

    """

    def deriv(step: float) -> Matrix:
        plus = matrix_of(coef, time + step)
        minus = matrix_of(coef, time - step)
        return tuple(
            tuple((plus[i][j] - minus[i][j]) / (2 * step) for j in range(3))
            for i in range(3)
        )

    d1, d2 = deriv(h), deriv(h / 2)
    dr = tuple(tuple((4 * d2[i][j] - d1[i][j]) / 3 for j in range(3)) for i in range(3))
    rot = matrix_of(coef, time)
    skew = (
        matmul(dr, transpose(rot)) if frame == "target" else matmul(transpose(rot), dr)
    )
    return (skew[2][1], skew[0][2], skew[1][0])


def quadrature(
    func: Callable[[Sequence[float]], Sequence[float]],
    mean: Sequence[float],
    cov: Matrix,
    nodes: int,
) -> tuple[list[float], list[list[float]]]:
    """Return the exact mean and covariance of ``func(c)``, ``c ~ N(mean, cov)``.

    Args:
        func: Function of the six coefficients with three outputs.
        mean: Mean of the coefficients.
        cov: Positive-definite covariance.
        nodes: Gauss-Hermite nodes per dimension.

    Returns:
        The mean and the covariance of the output.

    References:
        [EQ-MOD-GH-001].

    """
    z, w = gauss_hermite(nodes)
    factor = cholesky(cov)
    dim = len(mean)
    m1 = [0.0] * 3
    m2 = [[0.0] * 3 for _ in range(3)]
    for idx in itertools.product(range(nodes), repeat=dim):
        weight = 1.0
        for i in idx:
            weight *= w[i]
        u = [z[i] for i in idx]
        c = [mean[r] + sum(factor[r][k] * u[k] for k in range(dim)) for r in range(dim)]
        out = func(c)
        for a in range(3):
            m1[a] += weight * out[a]
            for b in range(3):
                m2[a][b] += weight * out[a] * out[b]
    return m1, [[m2[a][b] - m1[a] * m1[b] for b in range(3)] for a in range(3)]


def frob(a: Sequence[Sequence[float]]) -> float:
    """Return the Frobenius norm.

    Args:
        a: Matrix.

    Returns:
        The norm.

    References:
        [EQ-MEAS-TIME-071]. No mathematical equation is evaluated.

    """
    return math.sqrt(sum(v * v for row in a for v in row))


def rel_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Return ``|a - b|_F / |b|_F``.

    Args:
        a: First matrix.
        b: Reference matrix.

    Returns:
        The relative Frobenius difference.

    References:
        [EQ-MEAS-TIME-071]. No mathematical equation is evaluated.

    """
    diff = [
        [p - q for p, q in zip(r1, r2, strict=True)]
        for r1, r2 in zip(a, b, strict=True)
    ]
    return frob(diff) / frob(b)


class TestRotationAndKinematics(unittest.TestCase):
    """The matrix, the Euler-rate matrix and the angular velocity."""

    def test_matrix_equals_quaternion_and_product(self) -> None:
        """Closed form equals the quaternion route and the product of rotations."""
        for angles in ((0.4, 0.3, -0.5), (-2.0, 1.2, 2.9), (0.0, 0.0, 0.0)):
            mine = rotation_zyx(*angles)
            quat = Quaternion.from_euler_zyx(*angles).to_matrix()
            prod = matmul(
                matmul(elementary(2, angles[0]), elementary(1, angles[1])),
                elementary(0, angles[2]),
            )
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(mine[i][j], quat[i][j], delta=1e-14)
                    self.assertAlmostEqual(mine[i][j], prod[i][j], delta=1e-14)

    def test_euler_rate_columns_from_finite_differences(self) -> None:
        """Column ``j`` of ``E`` is the vector of ``dR/da_j R^T``."""
        angles = [0.4, 0.3, -0.5]
        e = euler_rate_matrix(angles[0], angles[1])
        h = 1e-6
        rot = rotation_zyx(*angles)
        for j in range(3):
            up = list(angles)
            dn = list(angles)
            up[j] += h
            dn[j] -= h
            r_up, r_dn = rotation_zyx(*up), rotation_zyx(*dn)
            dr = tuple(
                tuple((r_up[a][b] - r_dn[a][b]) / (2 * h) for b in range(3))
                for a in range(3)
            )
            skew = matmul(dr, transpose(rot))
            vec = (skew[2][1], skew[0][2], skew[1][0])
            for i in range(3):
                self.assertAlmostEqual(e[i][j], vec[i], delta=1e-9)
        self.assertAlmostEqual(
            e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
            - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
            + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]),
            -math.cos(angles[1]),
            delta=1e-14,
        )

    def test_angular_velocity_against_finite_differences(self) -> None:
        """``omega`` equals ``R' R^T`` and ``R^T R'`` of the exact rotation."""
        mean = [v for row in COEFFS for v in row]
        att = attitude(0.01)
        for t in (1.0, 2.5, 4.0):
            for frame in ("target", "source"):
                got = angular_velocity_at(att, t, frame=frame).values
                ref = omega_fd(mean, t, frame)
                for a, b in zip(got, ref, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-9)

    def test_constant_attitude_has_zero_angular_velocity(self) -> None:
        """A degree-zero attitude does not rotate."""
        att = attitude(0.01, degree=0)
        for frame in ("target", "source"):
            res = angular_velocity_at(att, 3.0, frame=frame)
            self.assertEqual(res.values, (0.0, 0.0, 0.0))
            self.assertEqual(frob(res.covariance), 0.0)

    def test_angle_rates_and_gimbal_margin(self) -> None:
        """The rates are the derivative of the angles and the margin is cos."""
        att = attitude(0.01)
        self.assertEqual(att.angle_rates(2.0), (0.15, -0.1, 0.2))
        self.assertAlmostEqual(att.angles(2.5)[0], 0.4 + 0.15 * 1.5, delta=1e-15)
        self.assertAlmostEqual(att.gimbal_margin(1.0), math.cos(0.3), delta=1e-15)
        self.assertEqual(att.degree, 1)
        quad = AttitudePolynomial("a", "b", ((0.0, 1.0, 2.0),) * 3, epoch=1.0)
        self.assertEqual(quad.angles(3.0), (0.0 + 2.0 + 8.0,) * 3)
        self.assertEqual(quad.angle_rates(3.0), (1.0 + 8.0,) * 3)


class TestStaticEquality(unittest.TestCase):
    """At the static attitude the result equals the existing first-order one."""

    def check(self, att: AttitudePolynomial, time: float, s_x: Matrix | None) -> None:
        """Compare both angle conventions with the static function."""
        vec = FramedVector(X, "body", "m", s_x)
        quat = att.quaternion(time)
        for error_in in ("target", "source"):
            s_theta = attitude_error_covariance(att, time, error_in=error_in)
            ref = rotate_with_attitude_uncertainty(
                quat, vec, s_theta, "ned", error_in=error_in
            )
            got = rotate_at_time(att, vec, time).vector
            for a, b in zip(got.values, ref.values, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-14)
            assert ref.covariance is not None and got.covariance is not None
            self.assertLess(rel_diff(got.covariance, ref.covariance), 1e-12)

    def test_constant_attitude(self) -> None:
        """Degree zero, with and without a covariance of the vector."""
        att = attitude(0.02, degree=0)
        self.check(att, 5.0, None)
        self.check(
            att, -3.0, ((0.04, 0.01, 0.0), (0.01, 0.09, -0.02), (0.0, -0.02, 0.01))
        )

    def test_any_time_of_a_moving_attitude(self) -> None:
        """At each time the moving attitude equals the static one of that time."""
        att = attitude(0.02)
        for t in (1.0, 1.7, 2.5, 6.0):
            self.check(att, t, None)
            self.check(att, t, ((0.04, 0.0, 0.0), (0.0, 0.09, 0.0), (0.0, 0.0, 0.01)))

    def test_exact_coefficients_give_zero_covariance(self) -> None:
        """Without a coefficient covariance only the vector covariance remains."""
        att = AttitudePolynomial("body", "ned", COEFFS, None, EPOCH)
        res = rotate_at_time(att, FramedVector(X, "body"), TIME)
        self.assertIsNone(res.vector.covariance)
        omega = angular_velocity_at(att, TIME)
        self.assertEqual(frob(omega.covariance), 0.0)


class TestJacobians(unittest.TestCase):
    """The Jacobians with respect to the coefficients against differences."""

    def test_rotated_vector_and_omega_jacobians(self) -> None:
        """Dense central differences of ``y`` and ``omega`` in the six inputs."""
        mean = [v for row in COEFFS for v in row]
        att = attitude(0.01)
        res = rotate_at_time(att, FramedVector(X, "body"), TIME)
        omegas = {
            f: angular_velocity_at(att, TIME, frame=f) for f in ("target", "source")
        }
        h = 1e-6
        for col in range(6):
            up, dn = list(mean), list(mean)
            up[col] += h
            dn[col] -= h
            dy = [
                (a - b) / (2 * h) for a, b in zip(rotated(up), rotated(dn), strict=True)
            ]
            for i in range(3):
                self.assertAlmostEqual(res.jacobian[i][col], dy[i], delta=2e-9)
            for frame, omega in omegas.items():
                w_up = omega_fd(up, TIME, frame)
                w_dn = omega_fd(dn, TIME, frame)
                for i in range(3):
                    num = (w_up[i] - w_dn[i]) / (2 * h)
                    self.assertAlmostEqual(omega.jacobian[i][col], num, delta=2e-7)

    def test_labels_and_framed_result(self) -> None:
        """Frames of the results and the framed angular velocity."""
        att = attitude(0.01)
        self.assertEqual(angular_velocity_at(att, TIME).frame, "ned")
        self.assertEqual(angular_velocity_at(att, TIME, frame="source").frame, "body")
        framed = angular_velocity_at(att, TIME).to_framed()
        self.assertEqual(framed.frame, "ned")
        res = rotate_at_time(
            att, FramedVector(X, "body", "m"), TIME, target_frame="enu"
        )
        self.assertEqual(res.vector.frame, "enu")
        self.assertEqual(res.vector.unit, "m")
        self.assertEqual(att.frame_rotation(TIME).target, "ned")


class TestAgainstQuadrature(unittest.TestCase):
    """Exact Gauss-Hermite moments against the first-order result."""

    def test_rotated_vector_error_shrinks_with_the_square(self) -> None:
        """The relative covariance error scales as the coefficient variance."""
        mean = [v for row in COEFFS for v in row]
        errors = []
        for scale in (0.04, 0.02, 0.01):
            att = attitude(scale)
            res = rotate_at_time(att, FramedVector(X, "body"), TIME)
            assert res.vector.covariance is not None
            _, cov = quadrature(rotated, mean, att.covariance or (), 4)
            errors.append(rel_diff(res.vector.covariance, cov))
        self.assertLess(errors[2], 2e-3)
        for slow, fast in zip(errors[:-1], errors[1:], strict=True):
            self.assertGreater(slow / fast, 3.4)
            self.assertLess(slow / fast, 4.6)
        att = attitude(0.04)
        _, cov4 = quadrature(rotated, mean, att.covariance or (), 4)
        _, cov5 = quadrature(rotated, mean, att.covariance or (), 5)
        self.assertLess(rel_diff(cov4, cov5), 1e-7)

    def test_rotated_vector_mean(self) -> None:
        """The mean shift of the exact law is of second order in the scale."""
        mean = [v for row in COEFFS for v in row]
        nominal = rotated(mean)
        shifts = []
        for scale in (0.04, 0.02):
            att = attitude(scale)
            m1, _ = quadrature(rotated, mean, att.covariance or (), 4)
            shifts.append(math.dist(m1, nominal))
        self.assertGreater(shifts[0] / shifts[1], 3.4)
        self.assertLess(shifts[0] / shifts[1], 4.6)

    def test_angular_velocity_error_shrinks_with_the_square(self) -> None:
        """The same for the covariance of the angular velocity, both frames."""
        mean = [v for row in COEFFS for v in row]
        for frame in ("target", "source"):

            def omega(c: Sequence[float], frame: str = frame) -> tuple[float, ...]:
                """Return the finite-difference angular velocity."""
                return omega_fd(c, TIME, frame)

            errors = []
            for scale in (0.04, 0.02):
                att = attitude(scale)
                res = angular_velocity_at(att, TIME, frame=frame)
                _, cov = quadrature(omega, mean, att.covariance or (), 4)
                errors.append(rel_diff(res.covariance, cov))
            self.assertLess(errors[1], 2e-3)
            for slow, fast in zip(errors[:-1], errors[1:], strict=True):
                self.assertGreater(slow / fast, 3.2)
                self.assertLess(slow / fast, 4.8)


class TestSeededSimulation(unittest.TestCase):
    """A seeded simulation within a few Monte Carlo standard errors."""

    def test_rotated_vector_and_angular_velocity(self) -> None:
        """Sample covariances against the first-order ones, |z| < 4."""
        mean = [v for row in COEFFS for v in row]
        att = attitude(0.004)
        s_x = ((0.0004, 0.0001, 0.0), (0.0001, 0.0009, 0.0), (0.0, 0.0, 0.0001))
        vec = FramedVector(X, "body", "m", s_x)
        res = rotate_at_time(att, vec, TIME)
        omega = angular_velocity_at(att, TIME)
        factor = cholesky(att.covariance or ())
        fx = cholesky(s_x)
        rng = random.Random(20261203)
        n = 12000
        ys, ws = [], []
        for _ in range(n):
            u = [rng.gauss(0.0, 1.0) for _ in range(6)]
            c = [mean[r] + sum(factor[r][k] * u[k] for k in range(6)) for r in range(6)]
            v = [rng.gauss(0.0, 1.0) for _ in range(3)]
            ex = [sum(fx[r][k] * v[k] for k in range(3)) for r in range(3)]
            quat = Quaternion.from_euler_zyx(
                *(c[2 * j] + c[2 * j + 1] * (TIME - EPOCH) for j in range(3))
            )
            ys.append(quat.rotate([X[i] + ex[i] for i in range(3)]))
            ws.append(omega_fd(c, TIME, "target"))
        for samples, mean_ref, cov_ref in (
            (ys, res.vector.values, res.vector.covariance),
            (ws, omega.values, omega.covariance),
        ):
            assert cov_ref is not None
            mu = [sum(s[a] for s in samples) / n for a in range(3)]
            for a in range(3):
                se = math.sqrt(cov_ref[a][a] / n)
                self.assertLess(abs(mu[a] - mean_ref[a]) / se, 4.0)
            for a in range(3):
                for b in range(a, 3):
                    cab = sum((s[a] - mu[a]) * (s[b] - mu[b]) for s in samples) / (
                        n - 1
                    )
                    se = math.sqrt(
                        (cov_ref[a][a] * cov_ref[b][b] + cov_ref[a][b] ** 2) / n
                    )
                    self.assertLess(abs(cab - cov_ref[a][b]) / se, 4.0)


class TestValidation(unittest.TestCase):
    """Refusals."""

    def test_refusals(self) -> None:
        """Bad labels, shapes, covariances, frames and options."""
        with self.assertRaises(ValueError):
            AttitudePolynomial("a", "a", COEFFS)
        with self.assertRaises(ValueError):
            AttitudePolynomial("a", "b", COEFFS[:2])
        with self.assertRaises(ValueError):
            AttitudePolynomial("a", "b", ((0.0,), (0.0, 1.0), (0.0,)))
        with self.assertRaises(ValueError):
            AttitudePolynomial("a", "b", COEFFS, ((1.0,),))
        with self.assertRaises(ValueError):
            AttitudePolynomial("a", "b", ((float("nan"),),) * 3)
        bad = [list(row) for row in scaled_covariance(0.1)]
        bad[0][1] += 0.5
        with self.assertRaises(ValueError):
            AttitudePolynomial("a", "b", COEFFS, tuple(tuple(r) for r in bad))
        att = attitude(0.01)
        with self.assertRaises(ValueError):
            rotate_at_time(att, FramedVector(X, "ned"), 1.0)
        with self.assertRaises(ValueError):
            rotate_at_time(att, FramedVector((1.0, 2.0), "body"), 1.0)
        with self.assertRaises(ValueError):
            angular_velocity_at(att, 1.0, frame="x")
        with self.assertRaises(ValueError):
            attitude_error_covariance(att, 1.0, error_in="x")
        with self.assertRaises(ValueError):
            att.angles(float("inf"))


if __name__ == "__main__":
    unittest.main()
