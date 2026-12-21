"""Attitude between sampled quaternions and second-order moments of an attitude.

The module covers three things that the polynomial attitude of
:mod:`uncertis.measurement.frames.attitude_trajectory` and the static second-order
function of :mod:`uncertis.measurement.frames.rotation_uncertainty` do not.

1. An attitude that is not a polynomial in time: unit quaternions
   ``q_i`` with errors at sample times ``t_i`` and the spherical linear
   interpolation between neighbours [EQ-MEAS-TIME-080]. The interpolation
   ``exp(s log(q_2 q_1^-1)) q_1`` is classical and was not read here; it is
   checked in the tests against the sine formula of the same curve.
2. The first-order covariance of the interpolated attitude from the joint
   covariance of the small-angle errors of the samples [EQ-MEAS-TIME-081]. The
   Jacobians are derived here with the left and right Jacobians of the
   rotation group (classical, not read, checked by finite differences). The
   result equals the sample covariance at the sample times, and equals the
   polynomial-trajectory result for a constant-rate rotation whose errors keep
   the motion a constant-rate rotation.
3. A second-order covariance of a rotated vector at a time of a polynomial
   attitude, and of a composed attitude, when the errors are not small
   [EQ-MEAS-TIME-082], [EQ-MEAS-TIME-083]. The attitude is expanded as a
   polynomial of total degree three in the Gaussian errors, the mean is taken
   to degree two and the covariance to degree four with the Gaussian fourth
   moments. For a composition the rotation-vector error is the
   Baker-Campbell-Hausdorff series of the two errors (classical, not read,
   checked against the exact product).

The order of a term is counted in the small quantities together, as in
:mod:`uncertis.measurement.frames.rotation_uncertainty`: the first-order covariance
keeps the terms of degree two, the second-order covariance those up to degree
four, and the neglected terms are of degree six.

References:
    [REF-JCGM-100-2008]. Equations [EQ-MEAS-TIME-080], [EQ-MEAS-TIME-081],
    [EQ-MEAS-TIME-082], [EQ-MEAS-TIME-083].

"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.frames.attitude_trajectory import (
    AttitudePolynomial,
    rotation_zyx,
)
from uncertis.measurement.frames.rotation_uncertainty import PropagatedPoint
from uncertis.measurement.frames.rotations import (
    Quaternion,
    rotate_with_attitude_uncertainty,
    skew,
)
from uncertis.measurement.frames.time_frames import FramedVector
from uncertis.numerics.linalg import matmul, transpose

__all__ = [
    "ComposedAttitude",
    "InterpolatedAttitude",
    "SampledAttitude",
    "compose_attitude_uncertainty",
    "interpolate_attitude",
    "rotate_at_time_second_order",
    "rotate_interpolated",
    "rotation_vector_of",
    "slerp",
]

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]
Mono = tuple[int, ...]
Poly = dict[Mono, float]
_MAX_DEGREE = 3
_SYMMETRY_TOLERANCE = 1e-12
_UNIT_TOLERANCE = 1e-9
_IDENTITY: Matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_ZERO: Matrix = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


# ------------------------------------------------------------ small matrices


@_equation("EQ-MEAS-TIME-081")
def _madd(a: Matrix, b: Matrix, scale: float = 1.0) -> Matrix:
    """Return ``a + scale * b`` entrywise.

    Args:
        a: First matrix.
        b: Second matrix of the same shape.
        scale: Factor of ``b``.

    Returns:
        The sum.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(p + scale * q for p, q in zip(r1, r2, strict=True))
        for r1, r2 in zip(a, b, strict=True)
    )


@_equation("EQ-MEAS-TIME-081")
def _mscale(a: Matrix, factor: float) -> Matrix:
    """Return ``factor * a``.

    Args:
        a: Matrix.
        factor: Scalar.

    Returns:
        The scaled matrix.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """
    return tuple(tuple(factor * v for v in row) for row in a)


@_equation("EQ-MEAS-TIME-081")
def _sym(a: Matrix) -> Matrix:
    """Return ``(a + a^T) / 2``.

    Args:
        a: Square matrix.

    Returns:
        The symmetric part.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """
    n = len(a)
    return tuple(tuple(0.5 * (a[i][j] + a[j][i]) for j in range(n)) for i in range(n))


@_equation("EQ-MEAS-TIME-081")
def _sandwich(j: Matrix, s: Matrix) -> Matrix:
    """Return the symmetric matrix ``J S J^T``.

    Args:
        j: Rectangular matrix.
        s: Square matrix compatible with the columns of ``j``.

    Returns:
        ``J S J^T`` with rounding asymmetry removed.

    References:
        [EQ-MEAS-TIME-081].

    """
    return _sym(matmul(matmul(j, s), transpose(j)))


@_equation("EQ-MEAS-TIME-081")
def _hstack(a: Matrix, b: Matrix) -> Matrix:
    """Return the matrix ``[a | b]``.

    Args:
        a: Left block.
        b: Right block with as many rows.

    Returns:
        The concatenated matrix.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """
    return tuple(ra + rb for ra, rb in zip(a, b, strict=True))


@_equation("EQ-MEAS-TIME-081")
def _checked_covariance(
    matrix: Sequence[Sequence[float]], size: int, name: str
) -> Matrix:
    """Return a symmetric covariance of the given size as a tuple of tuples.

    Args:
        matrix: Candidate matrix.
        size: Required dimension.
        name: Name used in error messages.

    Returns:
        The validated matrix.

    Raises:
        ValueError: If it is not ``size`` x ``size``, not finite, not
            symmetric or has a negative variance.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """
    cov = tuple(
        tuple(require_finite_real(v, name=f"{name} covariance") for v in row)
        for row in matrix
    )
    if len(cov) != size or any(len(row) != size for row in cov):
        raise ValueError(f"{name} covariance must be {size} x {size}")
    scale = max(abs(v) for row in cov for v in row) or 1.0
    for i in range(size):
        if cov[i][i] < 0.0:
            raise ValueError(f"{name} covariance has a negative variance")
        for j in range(i):
            if abs(cov[i][j] - cov[j][i]) > _SYMMETRY_TOLERANCE * scale:
                raise ValueError(f"{name} covariance must be symmetric")
    return cov


# ------------------------------------------------------ rotation vector, slerp


@_equation("EQ-MEAS-TIME-080")
@_scientific_method(
    "uncertis.rotation_vector_of",
    operation="measurement.frames.rotation_vector_conversion",
)
def rotation_vector_of(quaternion: Quaternion) -> Vector:
    """Return the rotation vector ``angle * axis`` of a unit quaternion.

    The angle is taken in ``[0, pi]``: ``q`` and ``-q`` give the same vector
    (the shorter of the two arcs).

    Args:
        quaternion: A unit quaternion.

    Returns:
        The inverse of ``Quaternion.from_rotation_vector`` up to the sign of
        the quaternion, ``2 atan2(|v|, w) v / |v|`` with the scalar part made
        non-negative.

    Raises:
        ValueError: If the quaternion is not a unit quaternion.

    References:
        [EQ-MEAS-TIME-080].

    """
    quaternion.require_unit(_UNIT_TOLERANCE)
    w, x, y, z = quaternion.w, quaternion.x, quaternion.y, quaternion.z
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    n = math.sqrt(x * x + y * y + z * z)
    if n == 0.0:
        return (0.0, 0.0, 0.0)
    factor = 2.0 * math.atan2(n, w) / n
    return (factor * x, factor * y, factor * z)


@_equation("EQ-MEAS-TIME-080")
def _matrix_of(rotation_vector: Sequence[float]) -> Matrix:
    """Return ``exp([v]x)``.

    Args:
        rotation_vector: Three components.

    Returns:
        The rotation matrix of the rotation vector.

    References:
        [EQ-MEAS-TIME-080].

    """
    return Quaternion.from_rotation_vector(rotation_vector).to_matrix()


@_equation("EQ-MEAS-TIME-080")
@_scientific_method("uncertis.slerp", operation="measurement.attitude.interpolation")
def slerp(first: Quaternion, second: Quaternion, fraction: float) -> Quaternion:
    """Return the spherical linear interpolation of two attitudes.

    The curve is ``exp(s log(q_2 q_1^-1)) q_1`` with the logarithm taken on the
    shorter arc, a rotation at constant angular rate about a fixed axis from
    ``q_1`` at ``s = 0`` to ``q_2`` (or ``-q_2``) at ``s = 1``. It is the
    classical curve, labelled as not read, and the tests compare it with the
    sine formula.

    Args:
        first: Unit quaternion at ``s = 0``.
        second: Unit quaternion at ``s = 1``.
        fraction: ``s`` in ``[0, 1]``.

    Returns:
        The unit quaternion at ``s``.

    Raises:
        ValueError: If a quaternion is not a unit quaternion or the fraction
            is outside ``[0, 1]``.

    References:
        [EQ-MEAS-TIME-080].

    """
    s = require_finite_real(fraction, name="fraction")
    if not 0.0 <= s <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    delta = rotation_vector_of(second * first.inverse())
    return Quaternion.from_rotation_vector(tuple(s * d for d in delta)) * first


@_equation("EQ-MEAS-TIME-081")
def _left_jacobian(rv: Vector) -> Matrix:
    """Return the left Jacobian of the rotation group at a rotation vector.

    ``J_l(v) = I + (1 - cos a) / a^2 [v]x + (a - sin a) / a^3 [v]x^2`` with
    ``a = |v|`` and series in ``a`` below ``1e-3``; ``exp([v + e]x) ~
    exp([J_l(v) e]x) exp([v]x)`` to first order in ``e`` (classical, not read,
    checked by finite differences in the tests).

    Args:
        rv: Rotation vector.

    Returns:
        The 3 x 3 matrix.

    References:
        [EQ-MEAS-TIME-081].

    """
    a2 = sum(c * c for c in rv)
    a = math.sqrt(a2)
    if a < 1e-3:
        c1 = 0.5 - a2 / 24.0 + a2 * a2 / 720.0
        c2 = 1.0 / 6.0 - a2 / 120.0 + a2 * a2 / 5040.0
    else:
        c1 = (1.0 - math.cos(a)) / a2
        c2 = (a - math.sin(a)) / (a2 * a)
    k = skew(rv)
    return _madd(_madd(_IDENTITY, k, c1), matmul(k, k), c2)


@_equation("EQ-MEAS-TIME-081")
def _left_jacobian_inverse(rv: Vector) -> Matrix:
    """Return the inverse of the left Jacobian.

    ``J_l(v)^-1 = I - 1/2 [v]x + (1 - (a/2) cot(a/2)) / a^2 [v]x^2`` with a
    series in ``a`` below ``1e-3`` (classical, not read, checked against the
    matrix inverse in the tests). The right Jacobian inverse is the same
    function at ``-v``.

    Args:
        rv: Rotation vector with ``|v| < 2 pi``.

    Returns:
        The 3 x 3 matrix.

    References:
        [EQ-MEAS-TIME-081].

    """
    a2 = sum(c * c for c in rv)
    a = math.sqrt(a2)
    if a < 1e-3:
        c3 = 1.0 / 12.0 + a2 / 720.0 + a2 * a2 / 30240.0
    else:
        c3 = (1.0 - 0.5 * a / math.tan(0.5 * a)) / a2
    k = skew(rv)
    return _madd(_madd(_IDENTITY, k, -0.5), matmul(k, k), c3)


# ------------------------------------------------------------ sampled attitude


@dataclass(frozen=True)
class SampledAttitude:
    """Unit quaternions at increasing times with errors at the samples.

    The estimated rotation at ``t_i`` is ``q_i`` (``source -> target``). The
    true rotation is ``exp([theta_i]x) q_i`` for errors in the target frame and
    ``q_i exp([theta_i]x)`` for errors in the source frame. The stacked
    errors ``(theta_0, ..., theta_(n-1))`` have the joint covariance
    ``covariance`` (``3 n`` square), so errors of different samples may be
    correlated.

    Attributes:
        source: Frame the rotation maps from.
        target: Frame the rotation maps to.
        times: Strictly increasing sample times.
        quaternions: One unit quaternion per time.
        covariance: Joint ``3 n`` x ``3 n`` covariance of the small-angle
            errors, or ``None`` for exact samples.
        error_in: ``"target"`` or ``"source"``, the frame of the errors.

    Raises:
        ValueError: If the frames are empty or equal, there are fewer than two
            samples, the times are not finite and strictly increasing, a
            quaternion is not a unit quaternion, ``error_in`` is not
            recognised, or the covariance is not a symmetric ``3 n`` square
            matrix with a non-negative diagonal.

    References:
        [EQ-MEAS-TIME-080]. No mathematical equation is evaluated.

    """

    source: str
    target: str
    times: tuple[float, ...]
    quaternions: tuple[Quaternion, ...]
    covariance: Matrix | None = None
    error_in: str = "target"

    @_equation("EQ-MEAS-TIME-080")
    def __post_init__(self) -> None:
        """Validate the labels, the samples and the covariance.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TIME-080]. No mathematical equation is evaluated.

        """
        for label in (self.source, self.target):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("an attitude needs named frames")
        if self.source == self.target:
            raise ValueError("source and target frames must differ")
        if self.error_in not in ("target", "source"):
            raise ValueError("error_in must be 'target' or 'source'")
        times = tuple(require_finite_real(t, name="times") for t in self.times)
        if len(times) < 2 or len(self.quaternions) != len(times):
            raise ValueError("at least two samples with one quaternion each")
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("sample times must be strictly increasing")
        for q in self.quaternions:
            q.require_unit(_UNIT_TOLERANCE)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "quaternions", tuple(self.quaternions))
        if self.covariance is not None:
            object.__setattr__(
                self,
                "covariance",
                _checked_covariance(self.covariance, 3 * len(times), "sample"),
            )

    @classmethod
    @_equation("EQ-MEAS-TIME-080")
    def independent(
        cls,
        source: str,
        target: str,
        times: Sequence[float],
        quaternions: Sequence[Quaternion],
        covariances: Sequence[Sequence[Sequence[float]]],
        *,
        error_in: str = "target",
    ) -> SampledAttitude:
        """Return samples whose errors are independent, one 3 x 3 block each.

        Args:
            source: Frame the rotation maps from.
            target: Frame the rotation maps to.
            times: Strictly increasing sample times.
            quaternions: One unit quaternion per time.
            covariances: One symmetric 3 x 3 covariance per sample.
            error_in: ``"target"`` or ``"source"``.

        Returns:
            The sampled attitude with a block-diagonal joint covariance.

        Raises:
            ValueError: If the number of covariances differs from the number
                of samples or a field is invalid.

        References:
            [EQ-MEAS-TIME-080]. No mathematical equation is evaluated.

        """
        n = len(times)
        if len(covariances) != n:
            raise ValueError("one covariance per sample is required")
        blocks = [_checked_covariance(c, 3, "sample") for c in covariances]
        full = [[0.0] * (3 * n) for _ in range(3 * n)]
        for k, block in enumerate(blocks):
            for i in range(3):
                for j in range(3):
                    full[3 * k + i][3 * k + j] = block[i][j]
        joint = tuple(tuple(row) for row in full)
        return cls(
            source,
            target,
            tuple(times),
            tuple(quaternions),
            joint,
            error_in,
        )


@dataclass(frozen=True)
class InterpolatedAttitude:
    """The interpolated attitude at one time with its first-order covariance.

    Attributes:
        time: The time of the evaluation.
        index: Index of the sample at the start of the interval.
        fraction: ``s`` in ``[0, 1]`` within the interval.
        quaternion: The interpolated unit quaternion.
        jacobian: The 3 x 6 matrix ``[B_1 | B_2]`` of the small-angle error of
            the interpolated attitude with respect to the errors of the two
            neighbouring samples, both in the error frame of the samples.
        covariance: 3 x 3 covariance of the interpolated small-angle error in
            the error frame of the samples (zeros for exact samples).
        error_in: Frame of ``covariance``, ``"target"`` or ``"source"``.

    References:
        [EQ-MEAS-TIME-081]. No mathematical equation is evaluated.

    """

    time: float
    index: int
    fraction: float
    quaternion: Quaternion
    jacobian: Matrix
    covariance: Matrix
    error_in: str

    @property
    @_equation("EQ-MEAS-TIME-081")
    def target_covariance(self) -> Matrix:
        """Return the error covariance in the target frame.

        Returns:
            ``covariance`` if the errors are in the target frame, else
            ``R covariance R^T``.

        References:
            [EQ-MEAS-TIME-081].

        """
        if self.error_in == "target":
            return self.covariance
        return _sandwich(self.quaternion.to_matrix(), self.covariance)

    @property
    @_equation("EQ-MEAS-TIME-081")
    def source_covariance(self) -> Matrix:
        """Return the error covariance in the source frame.

        Returns:
            ``covariance`` if the errors are in the source frame, else
            ``R^T covariance R``.

        References:
            [EQ-MEAS-TIME-081].

        """
        if self.error_in == "source":
            return self.covariance
        return _sandwich(transpose(self.quaternion.to_matrix()), self.covariance)


@_equation("EQ-MEAS-TIME-080")
@_equation("EQ-MEAS-TIME-081")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "First-order correlated-input covariance is background for the "
        "interpolation error propagation."
    ),
)
@_scientific_method(
    "uncertis.interpolate_attitude",
    operation="measurement.frames.attitude_interpolation",
)
def interpolate_attitude(samples: SampledAttitude, time: float) -> InterpolatedAttitude:
    """Interpolate the attitude at a time and propagate the sample errors.

    With ``delta = log(q_2 q_1^-1)``, the interpolation is ``exp(s delta) q_1``.
    For target-frame errors ``theta_1`` and ``theta_2`` of the two samples the
    true curve is ``exp(s log(exp(theta_2) e^delta e^-theta_1)) exp(theta_1)``
    and the error ``phi`` of the interpolated attitude, ``exp(phi)
    exp(s delta) q_1``, is to first order

    ``phi = A_1 theta_1 + A_2 theta_2``,
    ``A_2 = s J_l(s delta) J_r(delta)^-1 R(delta)^T``,
    ``A_1 = R(s delta) - s J_l(s delta) J_r(delta)^-1``,

    with ``J_l``, ``J_r`` the left and right Jacobians of the rotation group
    and ``R(v) = exp([v]x)`` (derived here from ``log(e^delta e^eta) = delta +
    J_r(delta)^-1 eta`` and ``exp(delta + e) = exp(J_l(delta) e) exp(delta)``,
    both classical and not read). ``A_1 = I``, ``A_2 = 0`` at ``s = 0`` and
    ``A_1 = 0``, ``A_2 = I`` at ``s = 1``, so the covariance at a sample time
    is the sample covariance. For errors in the source frame the sample errors
    are rotated by ``R_i`` and the result by ``R(t)^T``. The covariance is
    ``[B_1 | B_2] Sigma_pair [B_1 | B_2]^T`` with ``Sigma_pair`` the joint
    covariance of the two neighbouring samples.

    Args:
        samples: The sampled attitude.
        time: A time in ``[times[0], times[-1]]``; no extrapolation.

    Returns:
        The interpolated quaternion, its Jacobian with respect to the two
        sample errors and its first-order error covariance.

    Raises:
        ValueError: If the time is outside the sampled interval.

    References:
        [EQ-MEAS-TIME-080], [EQ-MEAS-TIME-081], [REF-JCGM-100-2008].

    """
    t = require_finite_real(time, name="time")
    times = samples.times
    if t < times[0] or t > times[-1]:
        raise ValueError("the time lies outside the sampled interval")
    idx = min(bisect_right(times, t) - 1, len(times) - 2)
    s = (t - times[idx]) / (times[idx + 1] - times[idx])
    q1, q2 = samples.quaternions[idx], samples.quaternions[idx + 1]
    delta = rotation_vector_of(q2 * q1.inverse())
    s_delta = tuple(s * d for d in delta)
    r_delta = _matrix_of(delta)
    r_s = _matrix_of(s_delta)
    link = _mscale(
        matmul(
            _left_jacobian(s_delta), _left_jacobian_inverse(tuple(-d for d in delta))
        ),
        s,
    )
    a1 = _madd(r_s, link, -1.0)
    a2 = matmul(link, transpose(r_delta))
    quat = Quaternion.from_rotation_vector(s_delta) * q1
    if samples.error_in == "target":
        b1, b2 = a1, a2
    else:
        rt = transpose(quat.to_matrix())
        b1 = matmul(matmul(rt, a1), q1.to_matrix())
        b2 = matmul(matmul(rt, a2), q2.to_matrix())
    jac = _hstack(b1, b2)
    if samples.covariance is None:
        cov = _ZERO
    else:
        lo = 3 * idx
        pair = tuple(
            tuple(samples.covariance[lo + i][lo + j] for j in range(6))
            for i in range(6)
        )
        cov = _sandwich(jac, pair)
    return InterpolatedAttitude(t, idx, s, quat, jac, cov, samples.error_in)


@_equation("EQ-MEAS-TIME-016")
@_equation("EQ-MEAS-TIME-081")
@_scientific_method(
    "uncertis.rotate_interpolated",
    operation="measurement.attitude.rotate_vector_with_uncertainty",
)
def rotate_interpolated(
    samples: SampledAttitude,
    vector: FramedVector,
    time: float,
    *,
    target_frame: str | None = None,
) -> FramedVector:
    """Rotate a vector by the interpolated attitude, to first order.

    Args:
        samples: The sampled attitude.
        vector: Three-component vector in the source frame.
        time: A time in the sampled interval.
        target_frame: Label of the result; the target of ``samples`` by
            default.

    Returns:
        The rotated vector with the covariance of
        :func:`uncertis.measurement.frames.rotations.rotate_with_attitude_uncertainty`
        for the interpolated error covariance.

    Raises:
        ValueError: If the vector is not in the source frame of the samples
            or the time is outside the sampled interval.

    References:
        [EQ-MEAS-TIME-081], [EQ-MEAS-TIME-016].

    """
    if vector.frame != samples.source:
        raise ValueError(
            f"vector is in frame {vector.frame!r}, the attitude starts in "
            f"{samples.source!r}"
        )
    res = interpolate_attitude(samples, time)
    label = samples.target if target_frame is None else target_frame
    return rotate_with_attitude_uncertainty(
        res.quaternion,
        vector,
        res.covariance,
        label,
        error_in=samples.error_in,
    )


# ---------------------------------------------------------- polynomial engine


@_equation("EQ-MEAS-TIME-082")
def _padd(a: Poly, b: Poly, scale: float = 1.0) -> Poly:
    """Return ``a + scale * b``.

    Args:
        a: First polynomial.
        b: Second polynomial.
        scale: Factor of ``b``.

    Returns:
        The sum.

    References:
        [EQ-MEAS-TIME-082]. No mathematical equation is evaluated.

    """
    out = dict(a)
    for mono, c in b.items():
        out[mono] = out.get(mono, 0.0) + scale * c
    return out


@_equation("EQ-MEAS-TIME-082")
def _pscale(a: Poly, factor: float) -> Poly:
    """Return ``factor * a``.

    Args:
        a: Polynomial.
        factor: Scalar.

    Returns:
        The scaled polynomial.

    References:
        [EQ-MEAS-TIME-082]. No mathematical equation is evaluated.

    """
    return {mono: factor * c for mono, c in a.items()}


@_equation("EQ-MEAS-TIME-082")
def _pmul(a: Poly, b: Poly) -> Poly:
    """Return the product truncated at total degree three.

    Args:
        a: First polynomial.
        b: Second polynomial.

    Returns:
        The product without the monomials of degree above three.

    References:
        [EQ-MEAS-TIME-082].

    """
    out: Poly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            if len(ma) + len(mb) > _MAX_DEGREE:
                continue
            key = tuple(sorted(ma + mb))
            out[key] = out.get(key, 0.0) + ca * cb
    return out


@_equation("EQ-MEAS-TIME-082")
def _linear(row: Sequence[float]) -> Poly:
    """Return the linear form ``sum_j row_j z_j``.

    Args:
        row: Coefficients of the variables.

    Returns:
        The polynomial of degree one.

    References:
        [EQ-MEAS-TIME-082]. No mathematical equation is evaluated.

    """
    return {(j,): c for j, c in enumerate(row) if c != 0.0}


@_equation("EQ-MEAS-TIME-082")
def _apply_const(m: Matrix, p: Sequence[Poly]) -> list[Poly]:
    """Return ``m p`` for a numeric matrix and a vector of polynomials.

    Args:
        m: 3 x 3 numeric matrix.
        p: Three polynomials.

    Returns:
        The product vector.

    References:
        [EQ-MEAS-TIME-082].

    """
    out: list[Poly] = []
    for row in m:
        acc: Poly = {}
        for j in range(3):
            acc = _padd(acc, p[j], row[j])
        out.append(acc)
    return out


@_equation("EQ-MEAS-TIME-082")
def _axis_exponential(axis: int, var: int) -> list[list[Poly]]:
    """Return ``exp(u [e_axis]x)`` as a cubic polynomial matrix in ``u = z_var``.

    The series ``I + u K + u^2 K^2 / 2 + u^3 K^3 / 6`` is exact up to degree
    three.

    Args:
        axis: 0, 1 or 2, the coordinate axis.
        var: Index of the variable that holds the angle.

    Returns:
        A 3 x 3 matrix of polynomials.

    References:
        [EQ-MEAS-TIME-082].

    """
    unit = tuple(1.0 if k == axis else 0.0 for k in range(3))
    k1 = skew(unit)
    k2 = matmul(k1, k1)
    k3 = matmul(k2, k1)
    return [
        [
            {
                (): _IDENTITY[i][j],
                (var,): k1[i][j],
                (var, var): 0.5 * k2[i][j],
                (var, var, var): k3[i][j] / 6.0,
            }
            for j in range(3)
        ]
        for i in range(3)
    ]


@_equation("EQ-MEAS-TIME-082")
def _apply_poly(g: Sequence[Sequence[Poly]], p: Sequence[Poly]) -> list[Poly]:
    """Return ``g p`` for a matrix and a vector of polynomials.

    Args:
        g: 3 x 3 matrix of polynomials.
        p: Three polynomials.

    Returns:
        The product, truncated at degree three.

    References:
        [EQ-MEAS-TIME-082].

    """
    out: list[Poly] = []
    for row in g:
        acc: Poly = {}
        for j in range(3):
            acc = _padd(acc, _pmul(row[j], p[j]))
        out.append(acc)
    return out


@_equation("EQ-MEAS-TIME-083")
def _cross_poly(u: Sequence[Poly], v: Sequence[Poly]) -> list[Poly]:
    """Return the cross product of two vectors of polynomials.

    Args:
        u: First vector.
        v: Second vector.

    Returns:
        ``u x v`` truncated at degree three.

    References:
        [EQ-MEAS-TIME-083].

    """
    out: list[Poly] = []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        out.append(_padd(_pmul(u[i], v[j]), _pmul(u[j], v[i]), -1.0))
    return out


@_equation("EQ-MEAS-TIME-082")
def _gauss_moment(idx: Mono, cov: Matrix, cache: dict[Mono, float]) -> float:
    """Return the moment ``E[z_i1 ... z_in]`` of a zero-mean Gaussian vector.

    By Isserlis' theorem the moment is the sum over the pairings of the
    products of the covariances (classical, not read; the fourth moment is
    checked against an enumeration in the tests).

    Args:
        idx: Sorted indices of the factors.
        cov: Covariance of the vector.
        cache: Moments already computed for this covariance.

    Returns:
        The moment, zero for an odd number of factors.

    References:
        [EQ-MEAS-TIME-082].

    """
    if len(idx) % 2:
        return 0.0
    if not idx:
        return 1.0
    if idx in cache:
        return cache[idx]
    first, rest = idx[0], idx[1:]
    total = 0.0
    for k, other in enumerate(rest):
        total += cov[first][other] * _gauss_moment(rest[:k] + rest[k + 1 :], cov, cache)
    cache[idx] = total
    return total


@_equation("EQ-MEAS-TIME-082")
def _by_degree(poly: Poly) -> list[Poly]:
    """Split a polynomial into its homogeneous parts of degree 0 to 3.

    Args:
        poly: Polynomial of degree at most three.

    Returns:
        A list of four polynomials.

    References:
        [EQ-MEAS-TIME-082]. No mathematical equation is evaluated.

    """
    parts: list[Poly] = [{} for _ in range(_MAX_DEGREE + 1)]
    for mono, c in poly.items():
        parts[len(mono)][mono] = c
    return parts


@_equation("EQ-MEAS-TIME-082")
def _moments_to_second_order(
    polys: Sequence[Poly], cov: Matrix
) -> tuple[Vector, Matrix, Matrix]:
    """Return the mean and covariances of polynomials of Gaussian variables.

    For ``y = c_0 + L + Q + C`` with ``L``, ``Q`` and ``C`` the parts of degree
    one, two and three in ``z ~ N(0, S)``: the mean is ``c_0 + E[Q]``, the
    first-order covariance is ``Cov(L)`` and the second-order covariance
    ``Cov(L) + Cov(Q) + Cov(L, C) + Cov(C, L)``, since the odd moments vanish
    (derived here, Isserlis' theorem for the fourth moments).

    Args:
        polys: The output polynomials (any number).
        cov: Covariance of the variables, as large as the variable indices.

    Returns:
        ``(mean, first-order covariance, second-order covariance)``.

    References:
        [EQ-MEAS-TIME-082].

    """
    cache: dict[Mono, float] = {}
    parts = [_by_degree(p) for p in polys]
    n = len(polys)
    mean = tuple(
        p[0].get((), 0.0)
        + sum(c * _gauss_moment(m, cov, cache) for m, c in p[2].items())
        for p in parts
    )
    first = [[0.0] * n for _ in range(n)]
    extra = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            pi, pj = parts[i], parts[j]
            first[i][j] = sum(
                ca * cb * cov[ma[0]][mb[0]]
                for ma, ca in pi[1].items()
                for mb, cb in pj[1].items()
            )
            acc = 0.0
            for ma, ca in pi[2].items():
                for mb, cb in pj[2].items():
                    acc += (
                        ca
                        * cb
                        * (
                            _gauss_moment(tuple(sorted(ma + mb)), cov, cache)
                            - _gauss_moment(ma, cov, cache)
                            * _gauss_moment(mb, cov, cache)
                        )
                    )
            for ma, ca in pi[1].items():
                for mb, cb in pj[3].items():
                    acc += ca * cb * _gauss_moment(tuple(sorted(ma + mb)), cov, cache)
            for ma, ca in pi[3].items():
                for mb, cb in pj[1].items():
                    acc += ca * cb * _gauss_moment(tuple(sorted(ma + mb)), cov, cache)
            extra[i][j] = acc
    first_m = _sym(tuple(tuple(r) for r in first))
    second_m = _sym(
        tuple(tuple(first[i][j] + extra[i][j] for j in range(n)) for i in range(n))
    )
    return mean, first_m, second_m


# --------------------------------------------- second order, polynomial attitude


@_equation("EQ-MEAS-TIME-071")
@_equation("EQ-MEAS-TIME-082")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, NOTE",
    review="locator_checked",
    relation="background",
    note=(
        "The second-order note has scalar independent-normal assumptions. The "
        "matching attitude interpolation and vector error-moment formula were not "
        "located. Locator read in the archived open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.rotate_at_time_second_order",
    operation="measurement.attitude.rotate_vector_with_uncertainty",
)
def rotate_at_time_second_order(
    attitude: AttitudePolynomial, vector: FramedVector, time: float
) -> PropagatedPoint:
    """Rotate a vector by a polynomial attitude with errors that are not small.

    The Z-Y-X angles at the time are ``a + u`` with ``u ~ N(0, T Sigma T^T)``
    (the covariance of :meth:`AttitudePolynomial.angle_covariance`) and the
    vector is ``x + e`` with ``e ~ N(0, S_x)`` independent. With ``R_k(a + u)
    = R_k(a) exp(u [e_k]x)`` the rotated vector
    ``R_z(a_1 + u_1) R_y(a_2 + u_2) R_x(a_3 + u_3)(x + e)`` is a polynomial in
    ``(u, e)``; the series of each exponential to degree three is exact to that
    degree. The mean keeps the terms of degree two and the covariance those up
    to degree four, from the Gaussian fourth moments (derived here). The
    first-order covariance in the result equals that of
    :func:`uncertis.measurement.frames.attitude_trajectory.rotate_at_time` (``J Sigma
    J^T + R S_x R^T``) and the second-order terms are of relative size the
    square of the angle standard deviations; the neglected terms are of
    relative size their fourth power.

    Args:
        attitude: The frame with its polynomial angles and coefficient
            covariance.
        vector: Three-component vector in the source frame, with an optional
            covariance.
        time: Time of the evaluation.

    Returns:
        The second-order mean and covariance with the first-order covariance
        and the nominal vector.

    Raises:
        ValueError: If the vector is not three-dimensional or not in the
            source frame of the attitude.

    References:
        [EQ-MEAS-TIME-082], [EQ-MEAS-TIME-071],
        [REF-JCGM-100-2008, Section 5.1.2, NOTE].

    """
    if len(vector.values) != 3:
        raise ValueError("a three-dimensional vector is required")
    if vector.frame != attitude.source:
        raise ValueError(
            f"vector is in frame {vector.frame!r}, the attitude starts in "
            f"{attitude.source!r}"
        )
    yaw, pitch, roll = attitude.angles(time)
    s_a = attitude.angle_covariance(time)
    s_x = vector.covariance
    cov = tuple(
        tuple(s_a[i][j] if i < 3 and j < 3 else 0.0 for j in range(6)) for i in range(6)
    )
    if s_x is not None:
        cov = tuple(
            tuple(
                s_x[i - 3][j - 3] if i >= 3 and j >= 3 else cov[i][j] for j in range(6)
            )
            for i in range(6)
        )
    p: list[Poly] = []
    for i in range(3):
        comp: Poly = {(): vector.values[i]}
        if s_x is not None:
            comp[(3 + i,)] = 1.0
        p.append(comp)
    for axis, var, const in (
        (0, 2, rotation_zyx(0.0, 0.0, roll)),
        (1, 1, rotation_zyx(0.0, pitch, 0.0)),
        (2, 0, rotation_zyx(yaw, 0.0, 0.0)),
    ):
        p = _apply_poly(_axis_exponential(axis, var), p)
        p = _apply_const(const, p)
    mean, first, second = _moments_to_second_order(p, cov)
    rot = attitude.matrix(time)
    nominal = tuple(
        sum(rot[i][j] * vector.values[j] for j in range(3)) for i in range(3)
    )
    return PropagatedPoint(
        mean,
        second,
        first,
        nominal,
        2,
        attitude.target,
        vector.unit,
    )


# ------------------------------------------------ second order, composed attitude


@dataclass(frozen=True)
class ComposedAttitude:
    """The composition of two uncertain rotations and its error moments.

    The nominal rotation is ``q_2 q_1`` (first ``q_1``, then ``q_2``). The true
    rotation is ``exp([phi]x) q_2 q_1`` for target-frame errors and ``q_2 q_1
    exp([phi]x)`` for source-frame errors, with ``phi`` the rotation vector of
    the combined error.

    Attributes:
        quaternion: The nominal composed unit quaternion ``q_2 q_1``.
        mean: Mean of ``phi`` to second order (zero unless the errors of the
            two links are correlated).
        covariance: Covariance of ``phi`` to second order.
        first_order_covariance: ``M Sigma M^T`` with ``M`` the 3 x 6 Jacobian.
        jacobian: The 3 x 6 first-order map from ``(theta_1, theta_2)`` to
            ``phi``.
        error_in: Frame of the errors and of ``phi``.

    References:
        [EQ-MEAS-TIME-083]. No mathematical equation is evaluated.

    """

    quaternion: Quaternion
    mean: Vector
    covariance: Matrix
    first_order_covariance: Matrix
    jacobian: Matrix
    error_in: str


@_equation("EQ-MEAS-TIME-082")
@_equation("EQ-MEAS-TIME-083")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, Eq. (10) and Note",
    review="locator_checked",
    relation="background",
    note=(
        "Taylor uncertainty propagation is background; quaternion composition "
        "and local second-order terms are separate."
    ),
)
@_scientific_method(
    "uncertis.compose_attitude_uncertainty",
    operation="measurement.attitude.composition_uncertainty",
)
def compose_attitude_uncertainty(
    first: Quaternion,
    second: Quaternion,
    covariance: Sequence[Sequence[float]],
    *,
    error_in: str = "target",
) -> ComposedAttitude:
    """Return the second-order error moments of the composition ``q_2 q_1``.

    The links are ``exp([theta_1]x) q_1`` and ``exp([theta_2]x) q_2`` (target
    errors), whose composition is ``exp([theta_2]x) R_2 exp([theta_1]x) R_2^T
    R_2 R_1 = exp([a]x) exp([b]x) R_2 R_1`` with ``a = theta_2`` and ``b =
    R_2 theta_1``; for source-frame errors it is ``R_2 R_1 exp([R_1^T
    theta_2]x) exp([theta_1]x)``, so ``a = R_1^T theta_2`` and ``b =
    theta_1``. The combined rotation vector is ``phi = log(exp a exp b)``, and
    with the cross product as bracket of the rotation group

    ``phi = a + b + 1/2 a x b + 1/12 (a x (a x b) + b x (b x a)) + ...``

    (the series of Baker, Campbell and Hausdorff, classical, not read, checked
    against the exact product in the tests). With ``z = (theta_1, theta_2)``
    Gaussian the terms of degree one, two and three give the mean
    ``1/2 E[a x b]`` and the covariance to degree four (derived here). The
    first-order covariance is ``R_2 S_1 R_2^T + S_2`` when the links are
    independent.

    Args:
        first: First link ``q_1``, a unit quaternion.
        second: Second link ``q_2``, a unit quaternion.
        covariance: Symmetric 6 x 6 joint covariance of ``(theta_1,
            theta_2)``; the blocks off the diagonal are the correlation of the
            two links.
        error_in: ``"target"`` or ``"source"``, the frame of the errors.

    Returns:
        The nominal composition and the moments of ``phi``.

    Raises:
        ValueError: If a quaternion is not a unit quaternion, the covariance
            is not a symmetric 6 x 6 matrix with a non-negative diagonal, or
            ``error_in`` is not recognised.

    References:
        [EQ-MEAS-TIME-083], [EQ-MEAS-TIME-082], [REF-JCGM-100-2008].

    """
    if error_in not in ("target", "source"):
        raise ValueError("error_in must be 'target' or 'source'")
    first.require_unit(_UNIT_TOLERANCE)
    second.require_unit(_UNIT_TOLERANCE)
    cov = _checked_covariance(covariance, 6, "link")
    r1, r2 = first.to_matrix(), second.to_matrix()
    if error_in == "target":
        m_a = _hstack(_ZERO, _IDENTITY)
        m_b = _hstack(r2, _ZERO)
    else:
        m_a = _hstack(_ZERO, transpose(r1))
        m_b = _hstack(_IDENTITY, _ZERO)
    a = [_linear(row) for row in m_a]
    b = [_linear(row) for row in m_b]
    axb = _cross_poly(a, b)
    a_axb = _cross_poly(a, axb)
    b_bxa = _cross_poly(b, [_pscale(c, -1.0) for c in axb])
    phi = [
        _padd(
            _padd(_padd(a[k], b[k]), axb[k], 0.5),
            _padd(a_axb[k], b_bxa[k]),
            1.0 / 12.0,
        )
        for k in range(3)
    ]
    mean, first_cov, second_cov = _moments_to_second_order(phi, cov)
    return ComposedAttitude(
        second * first,
        mean,
        second_cov,
        first_cov,
        _madd(m_a, m_b),
        error_in,
    )
