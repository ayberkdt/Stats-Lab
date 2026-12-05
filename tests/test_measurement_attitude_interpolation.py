"""Tests for sampled attitudes, their interpolation and second-order moments.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for these functions, so no ``FX-`` identifier is used; every
formula is derived in the library or classical and labelled as not read.
Oracles, all independent of the code path of the library:

- the sine formula of the spherical linear interpolation and a rotation
  vector taken from the quaternion by the test itself;
- dense central finite differences of the exact interpolated attitude for the
  Jacobian of the interpolation error, in both error frames;
- the polynomial-trajectory result of
  ``uncertis.measurement.attitude_error_covariance`` for a constant-rate
  rotation, and the sample covariance at the sample times;
- exact Gauss-Hermite quadrature of the rotated vector and of the composed
  rotation vector (the first-order covariance must fall like the square of the
  error scale, the second-order one like its fourth power);
- a closed form for a single uncertain yaw angle;
- the exact quaternion product against the series of Baker, Campbell and
  Hausdorff;
- seeded simulations compared within a few Monte Carlo standard errors, in a
  regime where the first-order covariance fails by many of them.

Analytic values are compared at relative 1e-12.

References:
    [EQ-MEAS-TIME-080], [EQ-MEAS-TIME-081], [EQ-MEAS-TIME-082],
    [EQ-MEAS-TIME-083], [EQ-MEAS-TIME-071], [EQ-MEAS-TIME-016].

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
    SampledAttitude,
    attitude_error_covariance,
    compose_attitude_uncertainty,
    euler_rate_matrix,
    interpolate_attitude,
    rotate_at_time,
    rotate_at_time_second_order,
    rotate_interpolated,
    rotate_with_attitude_uncertainty,
    rotation_vector_of,
    slerp,
)
from uncertis.measurement.frames.attitude_interpolation import (
    _left_jacobian,
    _left_jacobian_inverse,
)
from uncertis.numerics.linalg import cholesky, matmul, transpose
from uncertis.uq.modeling.inputs import gauss_hermite

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

Q0 = Quaternion.from_euler_zyx(0.3, -0.2, 0.5)
Q1 = Quaternion.from_euler_zyx(1.1, 0.4, -0.3)
Q2 = Quaternion.from_euler_zyx(-0.6, 0.7, 0.9)
LOWER6 = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.3, 0.9, 0.0, 0.0, 0.0, 0.0),
    (-0.2, 0.1, 0.8, 0.0, 0.0, 0.0),
    (0.1, -0.4, 0.2, 1.1, 0.0, 0.0),
    (0.0, 0.2, -0.3, 0.2, 0.7, 0.0),
    (0.2, 0.1, 0.1, -0.1, 0.3, 0.6),
)
COEFFS = ((0.4, 0.15), (0.3, -0.1), (-0.5, 0.2))
EPOCH = 1.0
TIME = 2.5
X = (1.2, -0.7, 0.5)


def scaled(lower: Matrix, scale: float) -> Matrix:
    """Return ``scale^2 L L^T``.

    Args:
        lower: Lower-triangular factor.
        scale: Standard-deviation scale.

    Returns:
        A positive-definite covariance.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """
    prod = matmul(lower, transpose(lower))
    return tuple(tuple(scale * scale * v for v in row) for row in prod)


def frob(a: Sequence[Sequence[float]]) -> float:
    """Return the Frobenius norm.

    Args:
        a: Matrix.

    Returns:
        The norm.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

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
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """
    diff = [
        [p - q for p, q in zip(r1, r2, strict=True)]
        for r1, r2 in zip(a, b, strict=True)
    ]
    return frob(diff) / frob(b)


def log_quaternion(q: Quaternion) -> Vector:
    """Return the rotation vector of a unit quaternion, written in the test.

    Args:
        q: Unit quaternion.

    Returns:
        ``2 atan2(|v|, |w|) v / |v|`` with the sign of ``w`` removed.

    References:
        [EQ-MEAS-TIME-080].

    """
    sign = -1.0 if q.w < 0.0 else 1.0
    v = (sign * q.x, sign * q.y, sign * q.z)
    n = math.sqrt(sum(c * c for c in v))
    if n == 0.0:
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.atan2(n, sign * q.w)
    return tuple(angle * c / n for c in v)


def slerp_sine(a: Quaternion, b: Quaternion, s: float) -> Quaternion:
    """Return the interpolation by the sine formula of the great-circle arc.

    Args:
        a: Unit quaternion at ``s = 0``.
        b: Unit quaternion at ``s = 1``.
        s: Fraction in ``[0, 1]``.

    Returns:
        ``(sin((1 - s) w) a + sin(s w) b) / sin w`` with the sign of ``b``
        chosen so that the dot product is non-negative.

    References:
        [EQ-MEAS-TIME-080].

    """
    dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z
    sign = -1.0 if dot < 0.0 else 1.0
    omega = math.acos(min(1.0, abs(dot)))
    if omega < 1e-12:
        return a
    ca = math.sin((1.0 - s) * omega) / math.sin(omega)
    cb = sign * math.sin(s * omega) / math.sin(omega)
    return Quaternion(
        ca * a.w + cb * b.w,
        ca * a.x + cb * b.x,
        ca * a.y + cb * b.y,
        ca * a.z + cb * b.z,
    )


def true_error(
    qa: Quaternion,
    qb: Quaternion,
    th1: Sequence[float],
    th2: Sequence[float],
    s: float,
    frame: str,
) -> Vector:
    """Return the exact error of the interpolated attitude, in its error frame.

    Args:
        qa: First sample.
        qb: Second sample.
        th1: Error of the first sample.
        th2: Error of the second sample.
        s: Fraction of the interval.
        frame: ``"target"`` or ``"source"``.

    Returns:
        The rotation vector of ``q_true q_nominal^-1`` (target) or of
        ``q_nominal^-1 q_true`` (source), using the sine-formula interpolation.

    References:
        [EQ-MEAS-TIME-081].

    """
    if frame == "target":
        ta = Quaternion.from_rotation_vector(th1) * qa
        tb = Quaternion.from_rotation_vector(th2) * qb
    else:
        ta = qa * Quaternion.from_rotation_vector(th1)
        tb = qb * Quaternion.from_rotation_vector(th2)
    true = slerp_sine(ta, tb, s)
    nominal = slerp_sine(qa, qb, s)
    if frame == "target":
        return log_quaternion(true * nominal.inverse())
    return log_quaternion(nominal.inverse() * true)


def cross(u: Sequence[float], v: Sequence[float]) -> Vector:
    """Return the cross product of two three-vectors.

    Args:
        u: First vector.
        v: Second vector.

    Returns:
        ``u x v``.

    References:
        [EQ-MEAS-TIME-083].

    """
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def quadrature(
    func: Callable[[Sequence[float]], Sequence[float]],
    mean: Sequence[float],
    cov: Matrix,
    nodes: int,
) -> tuple[list[float], list[list[float]]]:
    """Return the exact mean and covariance of ``func(c)``, ``c ~ N(mean, cov)``.

    Args:
        func: Function of the variables with three outputs.
        mean: Mean of the variables.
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


def sample_moments(
    samples: Sequence[Sequence[float]],
) -> tuple[list[float], list[list[float]]]:
    """Return the sample mean and covariance of three-vectors.

    Args:
        samples: The draws.

    Returns:
        The mean and the covariance with divisor ``n - 1``.

    References:
        [EQ-MEAS-TIME-082]. No mathematical equation is evaluated.

    """
    n = len(samples)
    mu = [sum(s[a] for s in samples) / n for a in range(3)]
    cov = [
        [
            sum((s[a] - mu[a]) * (s[b] - mu[b]) for s in samples) / (n - 1)
            for b in range(3)
        ]
        for a in range(3)
    ]
    return mu, cov


def max_z(
    samples: Sequence[Sequence[float]],
    mean_ref: Sequence[float],
    cov_ref: Sequence[Sequence[float]],
    cov_se: Sequence[Sequence[float]],
) -> float:
    """Return the largest absolute z-score of the three means and six covariances.

    Args:
        samples: The draws.
        mean_ref: Reference mean.
        cov_ref: Reference covariance.
        cov_se: Covariance whose entries set the standard errors.

    Returns:
        The largest ``|estimate - reference| / standard error``.

    References:
        [EQ-MEAS-TIME-082]. No mathematical equation is evaluated.

    """
    n = len(samples)
    mu, cov = sample_moments(samples)
    worst = 0.0
    for a in range(3):
        worst = max(worst, abs(mu[a] - mean_ref[a]) / math.sqrt(cov_se[a][a] / n))
        for b in range(a, 3):
            se = math.sqrt((cov_se[a][a] * cov_se[b][b] + cov_se[a][b] ** 2) / n)
            worst = max(worst, abs(cov[a][b] - cov_ref[a][b]) / se)
    return worst


def gaussian(rng: random.Random, factor: Matrix, size: int) -> list[float]:
    """Return one draw ``L u`` with ``u`` standard normal.

    Args:
        rng: Seeded generator.
        factor: Cholesky factor.
        size: Dimension.

    Returns:
        The draw.

    References:
        [EQ-MEAS-TIME-082]. No mathematical equation is evaluated.

    """
    u = [rng.gauss(0.0, 1.0) for _ in range(size)]
    return [sum(factor[r][k] * u[k] for k in range(size)) for r in range(size)]


class TestSlerpAndLogarithm(unittest.TestCase):
    """The classical curve, written two ways."""

    def test_equals_sine_formula(self) -> None:
        """The exponential form equals the sine formula (up to the sign)."""
        for qa, qb in ((Q0, Q1), (Q1, Q2), (Q0, Q2)):
            for s in (0.0, 0.1, 0.5, 0.83, 1.0):
                mine, ref = slerp(qa, qb, s), slerp_sine(qa, qb, s)
                dot = mine.w * ref.w + mine.x * ref.x + mine.y * ref.y + mine.z * ref.z
                self.assertAlmostEqual(abs(dot), 1.0, delta=1e-14)

    def test_constant_angular_rate(self) -> None:
        """The relative rotation angle grows linearly with the fraction."""
        delta = rotation_vector_of(Q1 * Q0.inverse())
        total = math.sqrt(sum(c * c for c in delta))
        for s in (0.25, 0.5, 0.75):
            part = rotation_vector_of(slerp(Q0, Q1, s) * Q0.inverse())
            self.assertAlmostEqual(
                math.sqrt(sum(c * c for c in part)), s * total, delta=1e-14
            )
            for p, d in zip(part, delta, strict=True):
                self.assertAlmostEqual(p, s * d, delta=1e-14)

    def test_endpoints_and_shorter_arc(self) -> None:
        """The ends are reproduced, also when the second sample has flipped sign."""
        neg = Quaternion(-Q1.w, -Q1.x, -Q1.y, -Q1.z)
        for qb in (Q1, neg):
            end = slerp(Q0, qb, 1.0)
            dot = end.w * Q1.w + end.x * Q1.x + end.y * Q1.y + end.z * Q1.z
            self.assertAlmostEqual(abs(dot), 1.0, delta=1e-14)
        mid_a, mid_b = slerp(Q0, Q1, 0.4), slerp(Q0, neg, 0.4)
        self.assertAlmostEqual(
            abs(
                mid_a.w * mid_b.w
                + mid_a.x * mid_b.x
                + mid_a.y * mid_b.y
                + mid_a.z * mid_b.z
            ),
            1.0,
            delta=1e-14,
        )

    def test_rotation_vector_round_trip(self) -> None:
        """The logarithm inverts ``from_rotation_vector`` below an angle of pi."""
        for v in ((0.3, -1.2, 0.7), (1e-9, 0.0, 0.0), (0.0, 2.9, 0.0), (0.0, 0.0, 0.0)):
            back = rotation_vector_of(Quaternion.from_rotation_vector(v))
            for a, b in zip(back, v, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-14)
            for a, b in zip(
                back, log_quaternion(Quaternion.from_rotation_vector(v)), strict=True
            ):
                self.assertAlmostEqual(a, b, delta=1e-14)

    def test_refusals(self) -> None:
        """A fraction outside [0, 1] and a quaternion that is not unit."""
        with self.assertRaises(ValueError):
            slerp(Q0, Q1, 1.5)
        with self.assertRaises(ValueError):
            slerp(Q0, Q1, math.nan)
        with self.assertRaises(ValueError):
            rotation_vector_of(Quaternion(2.0, 0.0, 0.0, 0.0))


class TestJacobiansOfTheGroup(unittest.TestCase):
    """The left Jacobian and its inverse."""

    def test_inverse_and_series(self) -> None:
        """``J_l J_l^-1 = I`` at 1e-13 on both sides of the series switch."""
        for v in (
            (0.3, -1.2, 0.7),
            (5e-4, 0.0, 1e-4),
            (2e-3, 0.0, 0.0),
            (0.0, 0.0, 3.0),
        ):
            prod = matmul(_left_jacobian(v), _left_jacobian_inverse(v))
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(prod[i][j], float(i == j), delta=1e-13)

    def test_first_order_exponential(self) -> None:
        """``exp(v + e) = exp(J_l e) exp(v)`` to first order, by differences."""
        v = (0.4, -0.9, 0.5)
        for e in ((1e-6, 0.0, 0.0), (0.0, 1e-6, 0.0), (0.0, 0.0, -1e-6)):
            lhs = Quaternion.from_rotation_vector(
                tuple(a + b for a, b in zip(v, e, strict=True))
            )
            jl_e = tuple(
                sum(_left_jacobian(v)[i][j] * e[j] for j in range(3)) for i in range(3)
            )
            rhs = Quaternion.from_rotation_vector(
                jl_e
            ) * Quaternion.from_rotation_vector(v)
            self.assertLess(abs(lhs.w - rhs.w) + abs(lhs.x - rhs.x), 1e-11)


class TestFirstOrderCovariance(unittest.TestCase):
    """The Jacobian of the interpolated attitude and its covariance."""

    def test_jacobian_against_finite_differences(self) -> None:
        """Dense central differences of the exact curve, both error frames."""
        for frame in ("target", "source"):
            samples = SampledAttitude("a", "b", (0.0, 2.0), (Q0, Q1), None, frame)
            for t in (0.0, 0.3, 1.0, 1.7, 2.0):
                res = interpolate_attitude(samples, t)
                h = 1e-6
                worst = 0.0
                for k in range(6):
                    plus = [0.0] * 6
                    minus = [0.0] * 6
                    plus[k], minus[k] = h, -h
                    fp = true_error(Q0, Q1, plus[:3], plus[3:], res.fraction, frame)
                    fm = true_error(Q0, Q1, minus[:3], minus[3:], res.fraction, frame)
                    for i in range(3):
                        fd = (fp[i] - fm[i]) / (2.0 * h)
                        worst = max(worst, abs(fd - res.jacobian[i][k]))
                self.assertLess(worst, 1e-8, (frame, t))

    def test_covariance_at_sample_times(self) -> None:
        """The covariance at a sample time is the sample covariance (1e-12)."""
        lower9 = tuple(
            tuple(
                (0.5 if i == j else 0.1 * math.sin(1.0 + i + 2 * j)) if j <= i else 0.0
                for j in range(9)
            )
            for i in range(9)
        )
        big = scaled(lower9, 0.01)
        for frame in ("target", "source"):
            samples = SampledAttitude(
                "a", "b", (0.0, 1.0, 2.5), (Q0, Q1, Q2), big, frame
            )
            for k, t in enumerate(samples.times):
                res = interpolate_attitude(samples, t)
                block = tuple(
                    tuple(big[3 * k + i][3 * k + j] for j in range(3)) for i in range(3)
                )
                self.assertLess(rel_diff(res.covariance, block), 1e-12, (frame, t))
            # The cross-covariance between samples does not enter at a node.
            near = interpolate_attitude(samples, 1.0 - 1e-9)
            block = tuple(tuple(big[3 + i][3 + j] for j in range(3)) for i in range(3))
            self.assertLess(rel_diff(near.covariance, block), 1e-7)

    def test_constant_source_offset_is_interpolated_exactly(self) -> None:
        """An error that is the same body offset at every time stays that offset."""
        theta = (0.02, -0.01, 0.03)
        samples = SampledAttitude("a", "b", (0.0, 2.0), (Q0, Q1), None, "source")
        for t in (0.0, 0.5, 1.3, 2.0):
            res = interpolate_attitude(samples, t)
            out = [
                sum(res.jacobian[i][j] * theta[j % 3] for j in range(6))
                for i in range(3)
            ]
            for a, b in zip(out, theta, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-14)

    def test_source_and_target_covariances_are_consistent(self) -> None:
        """``S_target = R S_source R^T`` for the same physical error law."""
        cov = scaled(LOWER6, 0.01)
        src = SampledAttitude("a", "b", (0.0, 2.0), (Q0, Q1), cov, "source")
        res = interpolate_attitude(src, 0.7)
        rot = res.quaternion.to_matrix()
        expect = matmul(matmul(rot, res.covariance), transpose(rot))
        self.assertLess(rel_diff(res.target_covariance, expect), 1e-12)
        back = matmul(matmul(transpose(rot), res.target_covariance), rot)
        self.assertLess(rel_diff(back, res.source_covariance), 1e-12)
        tgt = SampledAttitude("a", "b", (0.0, 2.0), (Q0, Q1), cov, "target")
        res_t = interpolate_attitude(tgt, 0.7)
        self.assertLess(rel_diff(res_t.target_covariance, res_t.covariance), 1e-15)
        self.assertLess(
            rel_diff(
                res_t.source_covariance,
                matmul(matmul(transpose(rot), res_t.covariance), rot),
            ),
            1e-12,
        )

    def test_rotated_vector_uses_the_static_function(self) -> None:
        """``rotate_interpolated`` equals the static first-order function."""
        cov = scaled(LOWER6, 0.01)
        s_x = ((0.0004, 0.0001, 0.0), (0.0001, 0.0009, 0.0), (0.0, 0.0, 0.0001))
        vec = FramedVector(X, "a", "m", s_x)
        for frame in ("target", "source"):
            samples = SampledAttitude("a", "b", (0.0, 2.0), (Q0, Q1), cov, frame)
            res = interpolate_attitude(samples, 1.2)
            got = rotate_interpolated(samples, vec, 1.2)
            ref = rotate_with_attitude_uncertainty(
                res.quaternion, vec, res.covariance, "b", error_in=frame
            )
            self.assertEqual(got.frame, "b")
            for a, b in zip(got.values, ref.values, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-15)
            assert got.covariance is not None and ref.covariance is not None
            self.assertLess(rel_diff(got.covariance, ref.covariance), 1e-14)


class TestAgainstPolynomialTrajectory(unittest.TestCase):
    """A constant-rate rotation whose errors keep it a constant-rate rotation."""

    TIMES = (0.5, 1.5, 3.0)

    def attitude(self, with_pitch_rate: bool) -> AttitudePolynomial:
        """Return a yaw-rate attitude with an error law on selected coefficients.

        Args:
            with_pitch_rate: Give the pitch rate a variance as well.

        Returns:
            Degree-one polynomial with constant pitch and roll.

        References:
            [EQ-MEAS-TIME-070].

        """
        # Coefficient order: yaw0, yaw1, pitch0, pitch1, roll0, roll1.
        keep = (0, 1, 2, 4) + ((3,) if with_pitch_rate else ())
        lower = tuple(
            tuple(
                LOWER6[keep.index(i)][keep.index(j)] if i in keep and j in keep else 0.0
                for j in range(6)
            )
            if i in keep
            else (0.0,) * 6
            for i in range(6)
        )
        cov = scaled(lower, 0.02)
        return AttitudePolynomial(
            "body", "ned", ((0.4, 0.15), (0.3, 0.0), (-0.5, 0.0)), cov, 1.0
        )

    def sampled(self, att: AttitudePolynomial, frame: str) -> SampledAttitude:
        """Return samples of the attitude with the exact joint error covariance.

        Args:
            att: The polynomial attitude.
            frame: Error frame of the samples.

        Returns:
            The sampled attitude.

        References:
            [EQ-MEAS-TIME-071].

        """
        assert att.covariance is not None
        maps = []
        for t in self.TIMES:
            yaw, pitch, _roll = att.angles(t)
            m = matmul(euler_rate_matrix(yaw, pitch), att.time_matrix(t))
            if frame == "source":
                m = matmul(transpose(att.matrix(t)), m)
            maps.append(m)
        stacked = tuple(row for m in maps for row in m)
        joint = matmul(matmul(stacked, att.covariance), transpose(stacked))
        return SampledAttitude(
            "body",
            "ned",
            self.TIMES,
            tuple(att.quaternion(t) for t in self.TIMES),
            joint,
            frame,
        )

    def test_equals_polynomial_result_between_samples(self) -> None:
        """At 1e-12 in both error frames, at nodes and between them."""
        att = self.attitude(False)
        for frame in ("target", "source"):
            samples = self.sampled(att, frame)
            for t in (0.5, 0.8, 1.5, 2.2, 2.99, 3.0):
                res = interpolate_attitude(samples, t)
                ref = attitude_error_covariance(att, t, error_in=frame)
                self.assertLess(rel_diff(res.covariance, ref), 1e-12, (frame, t))
                nominal = att.quaternion(t)
                dot = (
                    res.quaternion.w * nominal.w
                    + res.quaternion.x * nominal.x
                    + res.quaternion.y * nominal.y
                    + res.quaternion.z * nominal.z
                )
                self.assertAlmostEqual(abs(dot), 1.0, delta=1e-14)

    def test_a_pitch_rate_error_breaks_the_equality(self) -> None:
        """An uncertain pitch rate bends the motion, so the two results differ."""
        att = self.attitude(True)
        samples = self.sampled(att, "target")
        res = interpolate_attitude(samples, 1.0)
        ref = attitude_error_covariance(att, 1.0)
        self.assertGreater(rel_diff(res.covariance, ref), 1e-3)


class TestSeededSimulationInterpolation(unittest.TestCase):
    """The first-order covariance within a few Monte Carlo standard errors."""

    def test_interpolated_error(self) -> None:
        """Largest |z| of three means and six covariances below four."""
        cov = scaled(LOWER6, 0.002)
        for frame in ("target", "source"):
            samples = SampledAttitude("a", "b", (0.0, 2.0), (Q0, Q1), cov, frame)
            res = interpolate_attitude(samples, 0.6)
            factor = cholesky(cov)
            rng = random.Random(20261204)
            draws = []
            for _ in range(12000):
                e = gaussian(rng, factor, 6)
                draws.append(true_error(Q0, Q1, e[:3], e[3:], res.fraction, frame))
            self.assertLess(
                max_z(draws, (0.0, 0.0, 0.0), res.covariance, res.covariance), 4.0
            )


class TestSecondOrderRotatedVector(unittest.TestCase):
    """Errors in the polynomial coefficients that are not small."""

    @staticmethod
    def attitude(scale: float, with_vector: bool = False) -> AttitudePolynomial:
        """Return the degree-one test attitude with covariance ``scale^2 L L^T``.

        Args:
            scale: Standard-deviation scale of the coefficients.
            with_vector: Unused flag kept for readability of call sites.

        Returns:
            The polynomial attitude.

        References:
            [EQ-MEAS-TIME-070].

        """
        del with_vector
        return AttitudePolynomial("body", "ned", COEFFS, scaled(LOWER6, scale), EPOCH)

    def test_first_order_part_equals_rotate_at_time(self) -> None:
        """``J Sigma J^T + R S_x R^T`` at 1e-12, with and without a vector error."""
        s_x = ((0.0004, 0.0001, 0.0), (0.0001, 0.0009, 0.0), (0.0, 0.0, 0.0001))
        att = self.attitude(0.05)
        for cov in (None, s_x):
            vec = FramedVector(X, "body", "m", cov)
            second = rotate_at_time_second_order(att, vec, TIME)
            first = rotate_at_time(att, vec, TIME)
            assert first.vector.covariance is not None
            self.assertLess(
                rel_diff(second.first_order_covariance, first.vector.covariance), 1e-12
            )
            for a, b in zip(second.nominal, first.vector.values, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-14)
            self.assertEqual(second.order, 2)
            self.assertEqual(second.frame, "ned")

    def test_closed_form_for_a_single_yaw_error(self) -> None:
        """Yaw error ``u ~ N(0, s^2)`` on ``e_1``: ``diag(s^4/2, s^2 - s^4, 0)``."""
        var = 0.09
        att = AttitudePolynomial(
            "body",
            "ned",
            ((0.0,), (0.0,), (0.0,)),
            ((var, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            0.0,
        )
        res = rotate_at_time_second_order(
            att, FramedVector((1.0, 0.0, 0.0), "body", ""), 0.0
        )
        self.assertAlmostEqual(res.mean[0], 1.0 - var / 2.0, delta=1e-15)
        self.assertAlmostEqual(res.mean[1], 0.0, delta=1e-15)
        expect = ((var**2 / 2.0, 0.0, 0.0), (0.0, var - var**2, 0.0), (0.0, 0.0, 0.0))
        self.assertLess(
            max(
                abs(res.covariance[i][j] - expect[i][j])
                for i in range(3)
                for j in range(3)
            ),
            1e-15,
        )
        # The exact moments: E cos u = exp(-var/2), Var sin u = (1 - exp(-2 var)) / 2.
        exact_mean = math.exp(-var / 2.0)
        exact_var = 0.5 * (1.0 - math.exp(-2.0 * var))
        # The series misses the next terms: v^2 / 8 - v^3 / 48 in the mean and
        # 2 v^3 / 3 - v^4 / 3 in the variance.
        self.assertLess(abs((exact_mean - res.mean[0]) - var**2 / 8.0), var**3 / 40.0)
        self.assertLess(
            abs((exact_var - res.covariance[1][1]) - 2.0 * var**3 / 3.0), var**4 / 2.0
        )

    def test_order_against_quadrature(self) -> None:
        """First-order error falls by 4 and second-order error by about 16."""
        mean = [v for row in COEFFS for v in row]

        def func(c: Sequence[float]) -> Sequence[float]:
            """Return the exactly rotated vector for the six coefficients.

            Args:
                c: The coefficients.

            Returns:
                The rotated vector.

            References:
                [EQ-MEAS-TIME-070].

            """
            quat = Quaternion.from_euler_zyx(
                *(c[2 * j] + c[2 * j + 1] * (TIME - EPOCH) for j in range(3))
            )
            return quat.rotate(X)

        first_errors, second_errors, mean_errors = [], [], []
        for scale in (0.08, 0.04, 0.02):
            att = self.attitude(scale)
            res = rotate_at_time_second_order(att, FramedVector(X, "body", "m"), TIME)
            exact_mean, exact_cov = quadrature(func, mean, att.covariance or (), 5)
            first_errors.append(rel_diff(res.first_order_covariance, exact_cov))
            second_errors.append(rel_diff(res.covariance, exact_cov))
            mean_errors.append(
                max(abs(a - b) for a, b in zip(res.mean, exact_mean, strict=True))
            )
        for k in range(2):
            self.assertAlmostEqual(
                first_errors[k] / first_errors[k + 1], 4.0, delta=0.1
            )
            self.assertGreater(second_errors[k] / second_errors[k + 1], 13.0)
            self.assertGreater(mean_errors[k] / mean_errors[k + 1], 13.0)
        self.assertLess(second_errors[0], 0.1 * first_errors[0])
        self.assertLess(second_errors[2], 1e-4 * 1.0)

    def test_seeded_simulation_where_first_order_fails(self) -> None:
        """Second order within |z| < 4.5, first order beyond |z| = 6."""
        mean = [v for row in COEFFS for v in row]
        att = self.attitude(0.11)
        s_x = ((0.0004, 0.0001, 0.0), (0.0001, 0.0009, 0.0), (0.0, 0.0, 0.0001))
        vec = FramedVector(X, "body", "m", s_x)
        res = rotate_at_time_second_order(att, vec, TIME)
        factor = cholesky(att.covariance or ())
        fx = cholesky(s_x)
        rng = random.Random(20261205)
        draws = []
        for _ in range(25000):
            c = gaussian(rng, factor, 6)
            ex = gaussian(rng, fx, 3)
            quat = Quaternion.from_euler_zyx(
                *(
                    mean[2 * j]
                    + c[2 * j]
                    + (mean[2 * j + 1] + c[2 * j + 1]) * (TIME - EPOCH)
                    for j in range(3)
                )
            )
            draws.append(quat.rotate([X[i] + ex[i] for i in range(3)]))
        z2 = max_z(draws, res.mean, res.covariance, res.covariance)
        z1 = max_z(draws, res.nominal, res.first_order_covariance, res.covariance)
        self.assertLess(z2, 4.5)
        self.assertGreater(z1, 6.0)

    def test_refusals(self) -> None:
        """A vector in another frame or of the wrong length."""
        att = self.attitude(0.05)
        with self.assertRaises(ValueError):
            rotate_at_time_second_order(att, FramedVector(X, "other", "m"), TIME)
        with self.assertRaises(ValueError):
            rotate_at_time_second_order(
                att, FramedVector((1.0, 2.0), "body", "m"), TIME
            )


class TestComposedAttitude(unittest.TestCase):
    """The rotation-vector error of two composed uncertain rotations."""

    @staticmethod
    def exact_error(c: Sequence[float], frame: str) -> Vector:
        """Return the exact rotation-vector error of ``q_2 q_1``.

        Args:
            c: The six errors ``(theta_1, theta_2)``.
            frame: ``"target"`` or ``"source"``.

        Returns:
            ``log(q_true (q_2 q_1)^-1)`` or ``log((q_2 q_1)^-1 q_true)``.

        References:
            [EQ-MEAS-TIME-083].

        """
        e1 = Quaternion.from_rotation_vector(c[:3])
        e2 = Quaternion.from_rotation_vector(c[3:])
        nominal = Q1 * Q0
        if frame == "target":
            return log_quaternion((e2 * Q1) * (e1 * Q0) * nominal.inverse())
        return log_quaternion(nominal.inverse() * (Q1 * e2) * (Q0 * e1))

    def test_series_against_the_exact_product(self) -> None:
        """The error of the series falls by 16 per halving (degree four)."""
        errors = []
        for scale in (0.2, 0.1, 0.05):
            c = [scale * v for v in (0.6, -0.4, 0.8, -0.5, 0.7, 0.3)]
            a = c[3:]
            b = tuple(
                sum(Q1.to_matrix()[i][j] * c[j] for j in range(3)) for i in range(3)
            )
            ab = cross(a, b)
            t1 = cross(a, ab)
            t2 = cross(b, tuple(-v for v in ab))
            series = tuple(
                a[i] + b[i] + 0.5 * ab[i] + (t1[i] + t2[i]) / 12.0 for i in range(3)
            )
            exact = self.exact_error(c, "target")
            errors.append(max(abs(s - e) for s, e in zip(series, exact, strict=True)))
        self.assertAlmostEqual(errors[0] / errors[1], 16.0, delta=2.0)
        self.assertAlmostEqual(errors[1] / errors[2], 16.0, delta=1.0)

    def test_first_order_covariance(self) -> None:
        """``R_2 S_1 R_2^T + S_2`` (target) and ``S_1 + R_1^T S_2 R_1`` (source)."""
        s1 = scaled(tuple(row[:3] for row in LOWER6[:3]), 0.03)
        s2 = scaled(tuple(row[:3] for row in LOWER6[3:]), 0.02)
        full = tuple(
            tuple(
                s1[i][j]
                if i < 3 and j < 3
                else s2[i - 3][j - 3]
                if i >= 3 and j >= 3
                else 0.0
                for j in range(6)
            )
            for i in range(6)
        )
        r1, r2 = Q0.to_matrix(), Q1.to_matrix()
        target = compose_attitude_uncertainty(Q0, Q1, full)
        expect_t = tuple(
            tuple(a + b for a, b in zip(r1_, r2_, strict=True))
            for r1_, r2_ in zip(matmul(matmul(r2, s1), transpose(r2)), s2, strict=True)
        )
        self.assertLess(rel_diff(target.first_order_covariance, expect_t), 1e-12)
        source = compose_attitude_uncertainty(Q0, Q1, full, error_in="source")
        expect_s = tuple(
            tuple(a + b for a, b in zip(r1_, r2_, strict=True))
            for r1_, r2_ in zip(s1, matmul(matmul(transpose(r1), s2), r1), strict=True)
        )
        self.assertLess(rel_diff(source.first_order_covariance, expect_s), 1e-12)
        self.assertLess(rel_diff(target.quaternion.to_matrix(), matmul(r2, r1)), 1e-12)

    def test_exact_link_gives_a_gaussian_error(self) -> None:
        """With an exact second link the error is ``R_2 theta_1``, exactly."""
        s1 = scaled(tuple(row[:3] for row in LOWER6[:3]), 0.4)
        full = tuple(
            tuple(s1[i][j] if i < 3 and j < 3 else 0.0 for j in range(6))
            for i in range(6)
        )
        res = compose_attitude_uncertainty(Q0, Q1, full)
        r2 = Q1.to_matrix()
        expect = matmul(matmul(r2, s1), transpose(r2))
        self.assertLess(rel_diff(res.covariance, expect), 1e-12)
        self.assertLess(max(abs(v) for v in res.mean), 1e-15)

    def test_mean_from_correlated_links(self) -> None:
        """The mean is ``1/2 E[a x b]``, zero for independent links."""
        cov = scaled(LOWER6, 0.1)
        res = compose_attitude_uncertainty(Q0, Q1, cov)
        r2 = Q1.to_matrix()
        # a = theta_2, b = R_2 theta_1, so E[a_i b_j] = sum_k R2_jk C[3 + i][k].
        cab = [
            [sum(r2[j][k] * cov[3 + i][k] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        expect = (
            0.5 * (cab[1][2] - cab[2][1]),
            0.5 * (cab[2][0] - cab[0][2]),
            0.5 * (cab[0][1] - cab[1][0]),
        )
        for a, b in zip(res.mean, expect, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-14)
        self.assertGreater(max(abs(v) for v in expect), 1e-4)

    def test_order_against_quadrature(self) -> None:
        """First-order error falls by 4, second-order by about 16, both frames."""
        for frame in ("target", "source"):
            first_errors, second_errors, mean_errors = [], [], []
            for scale in (0.16, 0.08, 0.04):
                cov = scaled(LOWER6, scale)
                res = compose_attitude_uncertainty(Q0, Q1, cov, error_in=frame)
                exact_mean, exact_cov = quadrature(
                    lambda c, f=frame: self.exact_error(c, f), [0.0] * 6, cov, 4
                )
                first_errors.append(rel_diff(res.first_order_covariance, exact_cov))
                second_errors.append(rel_diff(res.covariance, exact_cov))
                mean_errors.append(
                    max(abs(a - b) for a, b in zip(res.mean, exact_mean, strict=True))
                )
            for k in range(2):
                self.assertAlmostEqual(
                    first_errors[k] / first_errors[k + 1], 4.0, delta=0.5
                )
                self.assertGreater(second_errors[k] / second_errors[k + 1], 12.0)
                self.assertGreater(mean_errors[k] / mean_errors[k + 1], 10.0)
            self.assertLess(second_errors[0], 0.3 * first_errors[0])

    def test_seeded_simulation_where_first_order_fails(self) -> None:
        """Second order within |z| < 4.5, first order beyond |z| = 6."""
        cov = scaled(LOWER6, 0.35)
        res = compose_attitude_uncertainty(Q0, Q1, cov)
        factor = cholesky(cov)
        rng = random.Random(20261206)
        draws = [
            self.exact_error(gaussian(rng, factor, 6), "target") for _ in range(25000)
        ]
        z2 = max_z(draws, res.mean, res.covariance, res.covariance)
        z1 = max_z(draws, (0.0, 0.0, 0.0), res.first_order_covariance, res.covariance)
        self.assertLess(z2, 4.5)
        self.assertGreater(z1, 6.0)

    def test_refusals(self) -> None:
        """Bad covariance, bad frame, non-unit quaternion."""
        good = scaled(LOWER6, 0.01)
        with self.assertRaises(ValueError):
            compose_attitude_uncertainty(Q0, Q1, good, error_in="body")
        with self.assertRaises(ValueError):
            compose_attitude_uncertainty(Q0, Q1, good[:5])
        with self.assertRaises(ValueError):
            compose_attitude_uncertainty(Quaternion(2.0, 0.0, 0.0, 0.0), Q1, good)
        skew_cov = tuple(tuple(row) for row in good)
        broken = tuple(
            tuple(v + (0.1 if (i, j) == (0, 1) else 0.0) for j, v in enumerate(row))
            for i, row in enumerate(skew_cov)
        )
        with self.assertRaises(ValueError):
            compose_attitude_uncertainty(Q0, Q1, broken)


class TestSampledAttitudeValidation(unittest.TestCase):
    """Refusals of the constructor and of the interpolation."""

    def test_refusals(self) -> None:
        """Labels, times, quaternions, covariance size and range."""
        ok = scaled(LOWER6, 0.01)
        with self.assertRaises(ValueError):
            SampledAttitude("a", "a", (0.0, 1.0), (Q0, Q1))
        with self.assertRaises(ValueError):
            SampledAttitude("a", "b", (0.0,), (Q0,))
        with self.assertRaises(ValueError):
            SampledAttitude("a", "b", (1.0, 1.0), (Q0, Q1))
        with self.assertRaises(ValueError):
            SampledAttitude("a", "b", (0.0, 1.0), (Q0,))
        with self.assertRaises(ValueError):
            SampledAttitude("a", "b", (0.0, 1.0), (Q0, Quaternion(2.0, 0.0, 0.0, 0.0)))
        with self.assertRaises(ValueError):
            SampledAttitude("a", "b", (0.0, 1.0), (Q0, Q1), ok[:3], "target")
        with self.assertRaises(ValueError):
            SampledAttitude("a", "b", (0.0, 1.0), (Q0, Q1), ok, "body")
        samples = SampledAttitude("a", "b", (0.0, 1.0), (Q0, Q1), ok)
        for t in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                interpolate_attitude(samples, t)
        with self.assertRaises(ValueError):
            rotate_interpolated(samples, FramedVector(X, "elsewhere", "m"), 0.5)

    def test_independent_blocks(self) -> None:
        """The block-diagonal constructor leaves the cross blocks at zero."""
        blocks = [scaled(LOWER6, 0.01)[:3], scaled(LOWER6, 0.02)[:3]]
        blocks = [tuple(row[:3] for row in b) for b in blocks]
        samples = SampledAttitude.independent("a", "b", (0.0, 1.0), (Q0, Q1), blocks)
        assert samples.covariance is not None
        for i in range(3):
            for j in range(3):
                self.assertEqual(samples.covariance[i][3 + j], 0.0)
                self.assertEqual(samples.covariance[i][j], blocks[0][i][j])
                self.assertEqual(samples.covariance[3 + i][3 + j], blocks[1][i][j])
        with self.assertRaises(ValueError):
            SampledAttitude.independent("a", "b", (0.0, 1.0), (Q0, Q1), blocks[:1])


if __name__ == "__main__":
    unittest.main()
