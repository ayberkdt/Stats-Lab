"""Tests for the squad interpolation of sampled attitudes and its covariance.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for this function, so no ``FX-`` identifier is used. The squad
curve and its control point are classical and were not read, so every property
is checked against a route that does not share the code under test:

- the control point against the right-sided form of the same formula, written
  here with quaternion products, and the curve against a nested interpolation
  by the sine formula of a great-circle arc, written here;
- the reduction to the spherical linear rule and the closed form
  ``exp((t - t_0) w) q_0`` for equally spaced samples of a constant-rate
  rotation, and the exact displacement of the control point for unequal
  spacing;
- the angular velocity on both sides of an interior sample by one-sided finite
  differences of the attitude with a Richardson step, against the closed forms
  ``(D_i - B_i) / (2 Delta)`` derived in the module, and the jump of the
  spherical linear rule at the same sample;
- the Jacobian of the first-order covariance against central finite
  differences of the exact curve built from perturbed samples (both error
  frames; interior, first, last and two-sample records);
- a seeded Monte Carlo of the rotation error with correlated sample errors,
  compared within a few Monte Carlo standard errors.

Tolerances are absolute except where stated: 1e-15 to 1e-12 for exact
identities and reductions, 1e-7 to 1e-5 for finite-difference Jacobians,
velocities and their closed forms, and 4 for the largest Monte Carlo z-score;
the covariance at a sample time is compared relative to the sample variance at
1e-12.

References:
    [EQ-MEAS-TIME-090], [EQ-MEAS-TIME-091], [EQ-MEAS-TIME-092],
    [EQ-MEAS-TIME-080], [EQ-MEAS-TIME-081].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    FramedVector,
    Quaternion,
    SampledAttitude,
    SquadAttitude,
    interpolate_attitude,
    rotate_squad,
    rotate_with_attitude_uncertainty,
    squad,
    squad_attitude,
    squad_control_point,
    squad_control_points,
)
from uncertis.numerics.linalg import cholesky, matmul, transpose

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

N_SAMPLES = 6
UNIFORM = tuple(0.5 * k for k in range(N_SAMPLES))
UNEQUAL = (0.0, 0.5, 1.5, 2.0, 3.5, 4.0)
RATE = (0.3, -0.5, 0.4)


def sample_quaternions() -> tuple[Quaternion, ...]:
    """Return six attitudes that are not a constant-rate rotation.

    Returns:
        Unit quaternions with relative angles near 0.5 rad.

    References:
        [EQ-MEAS-TIME-090]. No mathematical equation is evaluated.

    """
    return tuple(
        Quaternion.from_euler_zyx(
            0.35 * k + 0.1 * math.sin(2.0 * k),
            0.3 * math.sin(0.9 * k),
            -0.2 * k + 0.15 * math.cos(1.3 * k),
        )
        for k in range(N_SAMPLES)
    )


QUATS = sample_quaternions()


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


def right_control_point(
    previous: Quaternion, current: Quaternion, following: Quaternion
) -> Quaternion:
    """Return the control point in its right-sided form.

    Args:
        previous: Sample before.
        current: Sample.
        following: Sample after.

    Returns:
        ``q exp(-(log(q^-1 q_prev) + log(q^-1 q_next)) / 4)``.

    References:
        [EQ-MEAS-TIME-090].

    """
    inverse = current.inverse()
    lower = log_quaternion(inverse * previous)
    upper = log_quaternion(inverse * following)
    shift = tuple(-0.25 * (p + q) for p, q in zip(lower, upper, strict=True))
    return current * Quaternion.from_rotation_vector(shift)


def squad_sine(
    first: Quaternion,
    second: Quaternion,
    control_first: Quaternion,
    control_second: Quaternion,
    s: float,
) -> Quaternion:
    """Return the squad curve built from the sine formula only.

    Args:
        first: Sample at ``s = 0``.
        second: Sample at ``s = 1``.
        control_first: Control point of the first sample.
        control_second: Control point of the second sample.
        s: Fraction in ``[0, 1]``.

    Returns:
        The nested interpolation with the outer parameter ``2 s (1 - s)``.

    References:
        [EQ-MEAS-TIME-090].

    """
    outer = slerp_sine(first, second, s)
    inner = slerp_sine(control_first, control_second, s)
    return slerp_sine(outer, inner, 2.0 * s * (1.0 - s))


def same_rotation(a: Quaternion, b: Quaternion) -> float:
    """Return ``1 - |a . b|``, zero for the same rotation.

    Args:
        a: First unit quaternion.
        b: Second unit quaternion.

    Returns:
        The distance, insensitive to the sign of the quaternion.

    References:
        [EQ-MEAS-TIME-090]. No mathematical equation is evaluated.

    """
    return 1.0 - abs(a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z)


def angle_between(a: Quaternion, b: Quaternion) -> float:
    """Return the rotation angle of ``a b^-1``.

    Args:
        a: First unit quaternion.
        b: Second unit quaternion.

    Returns:
        The norm of the rotation vector of ``a b^-1``.

    References:
        [EQ-MEAS-TIME-090]. No mathematical equation is evaluated.

    """
    return math.sqrt(sum(c * c for c in log_quaternion(a * b.inverse())))


def one_sided_velocity(
    samples: SampledAttitude, time: float, side: int, rule: str
) -> Vector:
    """Return the left-trivialised angular velocity on one side of a time.

    Args:
        samples: The sampled attitude.
        time: The time ``t``.
        side: ``+1`` for the right of ``t``, ``-1`` for the left.
        rule: ``"squad"`` or ``"slerp"``.

    Returns:
        ``2 w(h / 2) - w(h)`` with ``w(h) = log(q(t + h) q(t)^-1) / h`` (right)
        or ``log(q(t) q(t - h)^-1) / h`` (left), ``h = 1e-4``, which cancels the
        first-order term of the one-sided difference.

    References:
        [EQ-MEAS-TIME-091].

    """

    def attitude(t: float) -> Quaternion:
        """Return the attitude of the chosen rule at a time.

        Args:
            t: Time.

        Returns:
            The unit quaternion.

        References:
            [EQ-MEAS-TIME-090].

        """
        if rule == "squad":
            return squad_attitude(samples, t).quaternion
        return interpolate_attitude(samples, t).quaternion

    centre = attitude(time)

    def difference(h: float) -> Vector:
        """Return the one-sided rotation-vector quotient with step ``h``.

        Args:
            h: Step.

        Returns:
            ``log(q(t + h) q(t)^-1) / h`` or ``log(q(t) q(t - h)^-1) / h``.

        References:
            [EQ-MEAS-TIME-091].

        """
        if side > 0:
            rv = log_quaternion(attitude(time + h) * centre.inverse())
        else:
            rv = log_quaternion(centre * attitude(time - h).inverse())
        return tuple(c / h for c in rv)

    coarse, fine = difference(1e-4), difference(5e-5)
    return tuple(2.0 * f - c for f, c in zip(fine, coarse, strict=True))


def max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the largest absolute difference of two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        ``max |a - b|``.

    References:
        [EQ-MEAS-TIME-091]. No mathematical equation is evaluated.

    """
    return max(abs(p - q) for p, q in zip(a, b, strict=True))


def scaled_lower(size: int, scale: float) -> Matrix:
    """Return ``scale^2 L L^T`` for a fixed lower-triangular ``L``.

    Args:
        size: Dimension.
        scale: Standard-deviation scale.

    Returns:
        A positive-definite covariance with correlations between all entries.

    References:
        [EQ-MEAS-TIME-092]. No mathematical equation is evaluated.

    """
    lower = tuple(
        tuple(
            (1.0 + 0.1 * (i % 3))
            if i == j
            else (0.3 * math.cos(i + 2.0 * j) / (1.0 + abs(i - j)) if j < i else 0.0)
            for j in range(size)
        )
        for i in range(size)
    )
    prod = matmul(lower, transpose(lower))
    return tuple(tuple(scale * scale * v for v in row) for row in prod)


def perturbed(
    quats: Sequence[Quaternion], errors: Sequence[float], frame: str
) -> list[Quaternion]:
    """Return the true samples for stacked small-angle errors.

    Args:
        quats: Nominal samples.
        errors: ``3 n`` stacked errors.
        frame: ``"target"`` (``exp(theta) q``) or ``"source"`` (``q exp(theta)``).

    Returns:
        The perturbed samples.

    References:
        [EQ-MEAS-TIME-092].

    """
    out = []
    for k, q in enumerate(quats):
        d = Quaternion.from_rotation_vector(errors[3 * k : 3 * k + 3])
        out.append(d * q if frame == "target" else q * d)
    return out


def true_squad_error(
    quats: Sequence[Quaternion],
    errors: Sequence[float],
    index: int,
    s: float,
    nominal: Quaternion,
    frame: str,
) -> Vector:
    """Return the exact error of the squad attitude for perturbed samples.

    The control points are recomputed from the perturbed samples with the
    pure functions of the module (the end rule included).

    Args:
        quats: Nominal samples.
        errors: ``3 n`` stacked errors.
        index: Interval index.
        s: Fraction of the interval.
        nominal: The nominal squad attitude.
        frame: ``"target"`` or ``"source"``.

    Returns:
        The rotation vector of ``q_true q_nom^-1`` (target) or of
        ``q_nom^-1 q_true`` (source).

    References:
        [EQ-MEAS-TIME-092].

    """
    qs = perturbed(quats, errors, frame)
    last = len(qs) - 1

    def control(k: int) -> Quaternion:
        """Return the control point of a perturbed sample.

        Args:
            k: Sample index.

        Returns:
            The sample itself at an end, else the classical control point.

        References:
            [EQ-MEAS-TIME-090].

        """
        if k in (0, last):
            return qs[k]
        return squad_control_point(qs[k - 1], qs[k], qs[k + 1])

    true = squad(qs[index], qs[index + 1], control(index), control(index + 1), s)
    if frame == "target":
        return log_quaternion(true * nominal.inverse())
    return log_quaternion(nominal.inverse() * true)


def sample_moments(
    samples: Sequence[Sequence[float]],
) -> tuple[list[float], list[list[float]]]:
    """Return the sample mean and covariance of three-vectors.

    Args:
        samples: The draws.

    Returns:
        The mean and the covariance with divisor ``n - 1``.

    References:
        [EQ-MEAS-TIME-092]. No mathematical equation is evaluated.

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
    samples: Sequence[Sequence[float]], cov_ref: Sequence[Sequence[float]]
) -> float:
    """Return the largest absolute z-score of three means and six covariances.

    Args:
        samples: The draws, reference mean zero.
        cov_ref: Reference covariance, also used for the standard errors.

    Returns:
        The largest ``|estimate - reference| / standard error``.

    References:
        [EQ-MEAS-TIME-092]. No mathematical equation is evaluated.

    """
    n = len(samples)
    mu, cov = sample_moments(samples)
    worst = 0.0
    for a in range(3):
        worst = max(worst, abs(mu[a]) / math.sqrt(cov_ref[a][a] / n))
        for b in range(a, 3):
            se = math.sqrt((cov_ref[a][a] * cov_ref[b][b] + cov_ref[a][b] ** 2) / n)
            worst = max(worst, abs(cov[a][b] - cov_ref[a][b]) / se)
    return worst


def frame_samples(
    times: Sequence[float], frame: str, covariance: Matrix | None = None
) -> SampledAttitude:
    """Return the test record with the given times and error frame.

    Args:
        times: Sample times.
        frame: Error frame.
        covariance: Optional joint covariance.

    Returns:
        The sampled attitude (the first ``len(times)`` samples).

    References:
        [EQ-MEAS-TIME-090]. No mathematical equation is evaluated.

    """
    return SampledAttitude(
        "a", "b", tuple(times), QUATS[: len(times)], covariance, frame
    )


class TestSquadCurve(unittest.TestCase):
    """The classical curve, written two ways, and its reductions."""

    def test_control_point_equals_right_sided_form(self) -> None:
        """Left-sided and right-sided control points are the same rotation."""
        worst = 0.0
        for k in range(1, N_SAMPLES - 1):
            left = squad_control_point(QUATS[k - 1], QUATS[k], QUATS[k + 1])
            right = right_control_point(QUATS[k - 1], QUATS[k], QUATS[k + 1])
            worst = max(worst, same_rotation(left, right))
        self.assertLess(worst, 1e-14)

    def test_curve_equals_nested_sine_formula(self) -> None:
        """The curve equals the nested sine-formula interpolation."""
        samples = frame_samples(UNEQUAL, "target")
        points = squad_control_points(samples)
        worst = 0.0
        for k in range(N_SAMPLES - 1):
            for s in (0.0, 0.17, 0.5, 0.83, 1.0):
                got = squad(QUATS[k], QUATS[k + 1], points[k], points[k + 1], s)
                ref = squad_sine(QUATS[k], QUATS[k + 1], points[k], points[k + 1], s)
                worst = max(worst, same_rotation(got, ref))
                t = UNEQUAL[k] + s * (UNEQUAL[k + 1] - UNEQUAL[k])
                res = squad_attitude(samples, t)
                worst = max(worst, same_rotation(res.quaternion, ref))
        self.assertLess(worst, 1e-12)

    def test_interpolates_samples_and_keeps_unit_norm(self) -> None:
        """The curve passes through every sample and has unit norm everywhere."""
        samples = frame_samples(UNEQUAL, "target")
        for k, t in enumerate(UNEQUAL):
            res = squad_attitude(samples, t)
            self.assertLess(same_rotation(res.quaternion, QUATS[k]), 1e-15)
        worst = 0.0
        for i in range(401):
            t = UNEQUAL[0] + (UNEQUAL[-1] - UNEQUAL[0]) * i / 400.0
            q = squad_attitude(samples, t).quaternion
            worst = max(worst, abs(q.norm() - 1.0))
        self.assertLess(worst, 1e-15)

    def test_constant_rate_rotation_equals_slerp(self) -> None:
        """Equally spaced samples of ``exp(t w) q_0``: squad equals slerp."""
        q0 = Quaternion.from_euler_zyx(0.3, -0.2, 0.5)
        quats = tuple(
            Quaternion.from_rotation_vector(tuple(t * w for w in RATE)) * q0
            for t in UNIFORM
        )
        samples = SampledAttitude("a", "b", UNIFORM, quats)
        points = squad_control_points(samples)
        worst_point = max(
            same_rotation(p, q) for p, q in zip(points, quats, strict=True)
        )
        self.assertLess(worst_point, 1e-15)
        worst = 0.0
        for i in range(101):
            t = UNIFORM[0] + (UNIFORM[-1] - UNIFORM[0]) * i / 100.0
            got = squad_attitude(samples, t).quaternion
            closed = Quaternion.from_rotation_vector(tuple(t * w for w in RATE)) * q0
            worst = max(worst, same_rotation(got, closed))
            worst = max(
                worst, same_rotation(got, interpolate_attitude(samples, t).quaternion)
            )
        self.assertLess(worst, 1e-14)

    def test_unequal_spacing_displaces_the_control_point(self) -> None:
        """Without equal spacing the control point leaves the sample by an angle.

        For the constant-rate record the displacement is
        ``|Delta_i - Delta_(i-1)| |w| / 4`` exactly.
        """
        q0 = Quaternion.from_euler_zyx(0.3, -0.2, 0.5)
        quats = tuple(
            Quaternion.from_rotation_vector(tuple(t * w for w in RATE)) * q0
            for t in UNEQUAL
        )
        samples = SampledAttitude("a", "b", UNEQUAL, quats)
        points = squad_control_points(samples)
        norm = math.sqrt(sum(w * w for w in RATE))
        for k in range(1, N_SAMPLES - 1):
            expected = abs(
                (UNEQUAL[k + 1] - UNEQUAL[k]) - (UNEQUAL[k] - UNEQUAL[k - 1])
            )
            expected *= norm / 4.0
            self.assertAlmostEqual(
                angle_between(points[k], quats[k]), expected, delta=1e-13
            )
        self.assertGreater(expected, 0.1)
        gap = 0.0
        for i in range(401):
            t = UNEQUAL[0] + (UNEQUAL[-1] - UNEQUAL[0]) * i / 400.0
            gap = max(
                gap,
                same_rotation(
                    squad_attitude(samples, t).quaternion,
                    interpolate_attitude(samples, t).quaternion,
                ),
            )
        self.assertGreater(gap, 1e-5)

    def test_end_rule(self) -> None:
        """The end control points are the end samples and the end tangent is slerp's."""
        samples = frame_samples(UNIFORM, "target")
        points = squad_control_points(samples)
        self.assertEqual(points[0], QUATS[0])
        self.assertEqual(points[-1], QUATS[-1])
        delta = log_quaternion(QUATS[1] * QUATS[0].inverse())
        first = one_sided_velocity(samples, UNIFORM[0], +1, "squad")
        self.assertLess(max_abs_diff(first, tuple(d / 0.5 for d in delta)), 1e-6)
        delta_last = log_quaternion(QUATS[-1] * QUATS[-2].inverse())
        last = one_sided_velocity(samples, UNIFORM[-1], -1, "squad")
        self.assertLess(max_abs_diff(last, tuple(d / 0.5 for d in delta_last)), 1e-6)

    def test_refusals(self) -> None:
        """A fraction or time outside the interval and a wrong frame raise."""
        samples = frame_samples(UNIFORM, "target")
        with self.assertRaises(ValueError):
            squad(QUATS[0], QUATS[1], QUATS[0], QUATS[1], 1.1)
        with self.assertRaises(ValueError):
            squad_attitude(samples, -0.1)
        with self.assertRaises(ValueError):
            squad_attitude(samples, UNIFORM[-1] + 0.1)
        with self.assertRaises(ValueError):
            rotate_squad(samples, FramedVector((1.0, 0.0, 0.0), "c"), 0.7)
        with self.assertRaises(ValueError):
            squad_control_point(Quaternion(2.0, 0.0, 0.0, 0.0), QUATS[0], QUATS[1])


class TestAngularVelocity(unittest.TestCase):
    """Continuity of the angular velocity at interior samples."""

    def test_velocity_is_continuous_for_equal_spacing(self) -> None:
        """Squad has the velocity ``(D - B) / (2 Delta)`` on both sides."""
        samples = frame_samples(UNIFORM, "target")
        for k in range(1, N_SAMPLES - 1):
            d = log_quaternion(QUATS[k + 1] * QUATS[k].inverse())
            b = log_quaternion(QUATS[k - 1] * QUATS[k].inverse())
            expected = tuple(0.5 * (p - q) / 0.5 for p, q in zip(d, b, strict=True))
            right = one_sided_velocity(samples, UNIFORM[k], +1, "squad")
            left = one_sided_velocity(samples, UNIFORM[k], -1, "squad")
            self.assertLess(max_abs_diff(right, expected), 1e-6)
            self.assertLess(max_abs_diff(left, expected), 1e-6)
            self.assertLess(max_abs_diff(left, right), 1e-6)

    def test_slerp_has_a_jump_that_squad_removes(self) -> None:
        """The spherical linear rule jumps by ``(D + B) / Delta`` at a sample."""
        samples = frame_samples(UNIFORM, "target")
        for k in range(1, N_SAMPLES - 1):
            d = log_quaternion(QUATS[k + 1] * QUATS[k].inverse())
            b = log_quaternion(QUATS[k - 1] * QUATS[k].inverse())
            jump = tuple((p + q) / 0.5 for p, q in zip(d, b, strict=True))
            right = one_sided_velocity(samples, UNIFORM[k], +1, "slerp")
            left = one_sided_velocity(samples, UNIFORM[k], -1, "slerp")
            measured = tuple(p - q for p, q in zip(right, left, strict=True))
            self.assertLess(max_abs_diff(measured, jump), 1e-6)
            self.assertGreater(max(abs(c) for c in jump), 0.05)
            sq_right = one_sided_velocity(samples, UNIFORM[k], +1, "squad")
            sq_left = one_sided_velocity(samples, UNIFORM[k], -1, "squad")
            self.assertLess(max_abs_diff(sq_right, sq_left), 1e-6)

    def test_unequal_spacing_is_continuous_in_the_fraction_only(self) -> None:
        """The velocity times the interval length is continuous, not the velocity."""
        samples = frame_samples(UNEQUAL, "target")
        for k in range(1, N_SAMPLES - 1):
            before = UNEQUAL[k] - UNEQUAL[k - 1]
            after = UNEQUAL[k + 1] - UNEQUAL[k]
            d = log_quaternion(QUATS[k + 1] * QUATS[k].inverse())
            b = log_quaternion(QUATS[k - 1] * QUATS[k].inverse())
            expected = tuple(0.5 * (p - q) for p, q in zip(d, b, strict=True))
            right = one_sided_velocity(samples, UNEQUAL[k], +1, "squad")
            left = one_sided_velocity(samples, UNEQUAL[k], -1, "squad")
            self.assertLess(
                max_abs_diff(tuple(after * c for c in right), expected), 1e-5
            )
            self.assertLess(
                max_abs_diff(tuple(before * c for c in left), expected), 1e-5
            )
            if before != after:
                self.assertGreater(max_abs_diff(left, right), 1e-3)


class TestFirstOrderCovariance(unittest.TestCase):
    """The Jacobian of the squad error and the covariance."""

    def check_jacobian(self, count: int, frame: str, times: Sequence[float]) -> float:
        """Return the largest difference from central differences.

        Args:
            count: Number of samples in the record.
            frame: Error frame.
            times: Evaluation times.

        Returns:
            The largest absolute difference over entries and times.

        References:
            [EQ-MEAS-TIME-092].

        """
        record = UNEQUAL[:count]
        samples = frame_samples(record, frame)
        worst = 0.0
        step = 1e-6
        for fraction in times:
            t = record[0] + fraction * (record[-1] - record[0])
            res = squad_attitude(samples, t)
            m = len(res.jacobian[0]) // 3
            for col in range(3 * m):
                diffs = []
                for sign in (1.0, -1.0):
                    errors = [0.0] * (3 * count)
                    errors[3 * res.first_sample + col] = sign * step
                    diffs.append(
                        true_squad_error(
                            QUATS[:count],
                            errors,
                            res.index,
                            res.fraction,
                            res.quaternion,
                            frame,
                        )
                    )
                for i in range(3):
                    fd = (diffs[0][i] - diffs[1][i]) / (2.0 * step)
                    worst = max(worst, abs(fd - res.jacobian[i][col]))
        return worst

    def test_jacobian_against_finite_differences(self) -> None:
        """Four-block, end-interval and two-sample Jacobians, both frames."""
        grid = (0.0, 0.07, 0.2, 0.41, 0.58, 0.77, 0.93, 1.0)
        for frame in ("target", "source"):
            for count in (6, 3, 2):
                worst = self.check_jacobian(count, frame, grid)
                self.assertLess(worst, 1e-7, (frame, count))

    def test_window_has_up_to_four_blocks(self) -> None:
        """The window is ``i - 1 .. i + 2`` clipped to the record."""
        samples = frame_samples(UNEQUAL, "target")
        shapes = []
        for t in (0.2, 1.0, 1.7, 2.7, 3.7, 4.0):
            res = squad_attitude(samples, t)
            shapes.append((res.index, res.first_sample, len(res.jacobian[0]) // 3))
        self.assertEqual(
            shapes, [(0, 0, 3), (1, 0, 4), (2, 1, 4), (3, 2, 4), (4, 3, 3), (4, 3, 3)]
        )
        interior = squad_attitude(samples, 1.7)
        for block in range(4):
            norm = math.sqrt(
                sum(
                    interior.jacobian[r][3 * block + c] ** 2
                    for r in range(3)
                    for c in range(3)
                )
            )
            self.assertGreater(norm, 1e-3, block)

    def test_two_samples_equal_the_spherical_linear_jacobian(self) -> None:
        """With two samples the control points are the samples: squad is slerp."""
        for frame in ("target", "source"):
            samples = frame_samples((0.0, 2.0), frame)
            for t in (0.0, 0.5, 1.3, 2.0):
                a = squad_attitude(samples, t)
                b = interpolate_attitude(samples, t)
                self.assertLess(same_rotation(a.quaternion, b.quaternion), 1e-15)
                self.assertLess(
                    max(
                        abs(p - q)
                        for ra, rb in zip(a.jacobian, b.jacobian, strict=True)
                        for p, q in zip(ra, rb, strict=True)
                    ),
                    1e-12,
                )

    def test_covariance_at_sample_times(self) -> None:
        """At a sample time the covariance is the sample covariance (1e-12)."""
        cov = scaled_lower(3 * N_SAMPLES, 0.01)
        for frame in ("target", "source"):
            samples = frame_samples(UNEQUAL, frame, cov)
            for k, t in enumerate(UNEQUAL):
                res = squad_attitude(samples, t)
                block = tuple(
                    tuple(cov[3 * k + i][3 * k + j] for j in range(3)) for i in range(3)
                )
                scale = max(abs(v) for row in block for v in row)
                worst = max(
                    abs(res.covariance[i][j] - block[i][j])
                    for i in range(3)
                    for j in range(3)
                )
                self.assertLess(worst / scale, 1e-12, (frame, k))

    def test_frame_conversions_of_the_covariance(self) -> None:
        """Target covariance is ``R S R^T`` and source covariance ``R^T S R``."""
        cov = scaled_lower(3 * N_SAMPLES, 0.01)
        res_s = squad_attitude(frame_samples(UNEQUAL, "source", cov), 2.7)
        res_t = squad_attitude(frame_samples(UNEQUAL, "target", cov), 2.7)
        rot = res_s.quaternion.to_matrix()
        want_t = matmul(matmul(rot, res_s.covariance), transpose(rot))
        want_s = matmul(matmul(transpose(rot), res_t.covariance), rot)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(
                    res_s.target_covariance[i][j], want_t[i][j], delta=1e-15
                )
                self.assertAlmostEqual(
                    res_t.source_covariance[i][j], want_s[i][j], delta=1e-15
                )
                self.assertEqual(res_s.source_covariance[i][j], res_s.covariance[i][j])
        self.assertIsInstance(res_s, SquadAttitude)

    def test_rotated_vector_uses_the_static_function(self) -> None:
        """The rotated vector equals ``rotate_with_attitude_uncertainty``."""
        cov = scaled_lower(3 * N_SAMPLES, 0.01)
        samples = frame_samples(UNEQUAL, "source", cov)
        vec = FramedVector(
            (1.2, -0.7, 0.5),
            "a",
            "",
            ((0.01, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.03)),
        )
        got = rotate_squad(samples, vec, 2.7)
        res = squad_attitude(samples, 2.7)
        ref = rotate_with_attitude_uncertainty(
            res.quaternion, vec, res.covariance, "b", error_in="source"
        )
        self.assertEqual(got.frame, "b")
        for p, q in zip(got.values, ref.values, strict=True):
            self.assertAlmostEqual(p, q, delta=1e-15)

    def test_seeded_simulation(self) -> None:
        """Largest |z| of three means and six covariances below four, both frames."""
        cov = scaled_lower(3 * N_SAMPLES, 0.002)
        factor = cholesky(cov)
        for frame, t in (("target", 1.7), ("source", 2.7)):
            samples = frame_samples(UNEQUAL, frame, cov)
            res = squad_attitude(samples, t)
            rng = random.Random(20261203)
            draws = []
            for _ in range(6000):
                u = [rng.gauss(0.0, 1.0) for _ in range(3 * N_SAMPLES)]
                e = [
                    sum(factor[r][k] * u[k] for k in range(r + 1))
                    for r in range(3 * N_SAMPLES)
                ]
                draws.append(
                    true_squad_error(
                        QUATS, e, res.index, res.fraction, res.quaternion, frame
                    )
                )
            self.assertLess(max_z(draws, res.covariance), 4.0, frame)


if __name__ == "__main__":
    unittest.main()
