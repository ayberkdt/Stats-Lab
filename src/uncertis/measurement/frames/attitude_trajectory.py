"""Attitude angles that are polynomials in time with uncertain coefficients.

:func:`uncertis.measurement.frames.rotations.rotate_with_attitude_uncertainty` takes
one static attitude with a small-angle error. This module lets the attitude
change with time. The three Z-Y-X angles (yaw, pitch, roll) of a frame are
polynomials in the time ``tau = t - epoch``,

    ``a_j(t) = sum_k c_jk tau^k``,

and the coefficients ``c`` have a joint normal law (a mean and a covariance
``Sigma`` of dimension ``3 (degree + 1)``, ordered angle by angle). Everything
here is derived in this library, to first order in the coefficient errors, and
checked in the tests against exact Gauss-Hermite quadrature, finite
differences of the rotation matrix and a seeded simulation:

- :class:`AttitudePolynomial`, the frame ``source -> target`` with
  ``R(t) = R_z(yaw) R_y(pitch) R_x(roll)`` [EQ-MEAS-TIME-070];
- :func:`rotate_at_time`, the rotated vector and its covariance at one time,
  ``J Sigma J^T + R S_x R^T`` with ``J`` the Jacobian with respect to the
  coefficients [EQ-MEAS-TIME-071];
- :func:`angular_velocity_at`, the angular velocity of the frame with its
  first-order covariance [EQ-MEAS-TIME-072];
- :func:`attitude_error_covariance`, the equivalent small-angle covariance of
  the attitude at one time, which is the input of the static function
  :func:`uncertis.measurement.frames.rotations.rotate_with_attitude_uncertainty`.

At a constant attitude (degree zero) the result equals the static first-order
function at 1e-12. The Z-Y-X angles are not a good parameterisation near a
pitch of plus or minus ``pi / 2`` (gimbal lock): there the angle rates and
their errors are large for a small physical change, and the first-order
covariance is no longer a good approximation. The functions do not refuse that
case, but :attr:`AttitudePolynomial.gimbal_margin` reports ``|cos(pitch)|``.

References:
    [REF-JCGM-100-2008]. Equations [EQ-MEAS-TIME-070], [EQ-MEAS-TIME-071],
    [EQ-MEAS-TIME-072].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.frames.rotations import Quaternion, skew
from uncertis.measurement.frames.time_frames import FramedVector, FrameRotation
from uncertis.numerics.linalg import matmul, transpose

__all__ = [
    "AngularVelocity",
    "AttitudePolynomial",
    "TimedRotation",
    "angular_velocity_at",
    "attitude_error_covariance",
    "euler_rate_matrix",
    "rotate_at_time",
    "rotation_zyx",
]

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]
_SYMMETRY_TOLERANCE = 1e-12


@_equation("EQ-MEAS-TIME-071")
def _madd(a: Matrix, b: Matrix) -> Matrix:
    """Return ``a + b`` entrywise.

    Args:
        a: First matrix.
        b: Second matrix of the same shape.

    Returns:
        The sum.

    References:
        [EQ-MEAS-TIME-071]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(p + q for p, q in zip(r1, r2, strict=True))
        for r1, r2 in zip(a, b, strict=True)
    )


@_equation("EQ-MEAS-TIME-071")
def _sandwich(j: Matrix, s: Matrix) -> Matrix:
    """Return the symmetric matrix ``J S J^T``.

    Args:
        j: Rectangular matrix.
        s: Square matrix compatible with the columns of ``j``.

    Returns:
        ``J S J^T`` with rounding asymmetry removed.

    References:
        [EQ-MEAS-TIME-071].

    """
    full = matmul(matmul(j, s), transpose(j))
    n = len(full)
    return tuple(
        tuple(0.5 * (full[a][b] + full[b][a]) for b in range(n)) for a in range(n)
    )


@_equation("EQ-MEAS-TIME-070")
def _matvec(a: Matrix, v: Sequence[float]) -> Vector:
    """Return ``a v``.

    Args:
        a: Matrix with ``len(v)`` columns.
        v: Vector.

    Returns:
        The product.

    References:
        [EQ-MEAS-TIME-070]. No mathematical equation is evaluated.

    """
    return tuple(sum(row[j] * v[j] for j in range(len(v))) for row in a)


@_equation("EQ-MEAS-TIME-071")
def _cross(u: Sequence[float], v: Sequence[float]) -> Vector:
    """Return the cross product of two three-vectors.

    Args:
        u: First vector.
        v: Second vector.

    Returns:
        ``u x v``.

    References:
        [EQ-MEAS-TIME-071].

    """
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


@_equation("EQ-MEAS-TIME-070")
@_scientific_method(
    "uncertis.rotation_zyx", operation="measurement.frames.rotation_from_euler_angles"
)
def rotation_zyx(yaw: float, pitch: float, roll: float) -> Matrix:
    """Return ``R = R_z(yaw) R_y(pitch) R_x(roll)`` in closed form.

    Args:
        yaw: Angle about the third axis in radians.
        pitch: Angle about the second axis in radians.
        roll: Angle about the first axis in radians.

    Returns:
        The proper orthogonal matrix, equal to
        ``Quaternion.from_euler_zyx(yaw, pitch, roll).to_matrix()``.

    References:
        [EQ-MEAS-TIME-070].

    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


@_equation("EQ-MEAS-TIME-070")
@_scientific_method(
    "uncertis.euler_rate_matrix", operation="measurement.frames.angular_rate_kinematics"
)
def euler_rate_matrix(yaw: float, pitch: float) -> Matrix:
    """Return ``E`` with ``omega = E (yaw', pitch', roll')`` in the target frame.

    For ``R = R_z R_y R_x`` the rate ``R' R^T = [omega]x`` is
    ``omega = yaw' e_3 + R_z e_2 pitch' + R_z R_y e_1 roll'``, so the columns
    of ``E`` are ``(0, 0, 1)``, ``(-sin yaw, cos yaw, 0)`` and
    ``(cos yaw cos pitch, sin yaw cos pitch, -sin pitch)``; they do not depend
    on the roll. ``det E = -cos pitch``.

    Args:
        yaw: Yaw angle in radians.
        pitch: Pitch angle in radians.

    Returns:
        The 3 x 3 matrix ``E``.

    References:
        [EQ-MEAS-TIME-070].

    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return ((0.0, -sy, cy * cp), (0.0, cy, sy * cp), (1.0, 0.0, -sp))


@_equation("EQ-MEAS-TIME-072")
def _euler_rate_partials(yaw: float, pitch: float) -> tuple[Matrix, Matrix]:
    """Return ``dE/d yaw`` and ``dE/d pitch``.

    Args:
        yaw: Yaw angle in radians.
        pitch: Pitch angle in radians.

    Returns:
        The two 3 x 3 derivative matrices (the roll does not enter ``E``).

    References:
        [EQ-MEAS-TIME-072].

    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    d_yaw = ((0.0, -cy, -sy * cp), (0.0, -sy, cy * cp), (0.0, 0.0, 0.0))
    d_pitch = ((0.0, 0.0, -cy * sp), (0.0, 0.0, -sy * sp), (0.0, 0.0, -cp))
    return d_yaw, d_pitch


@_equation("EQ-MEAS-TIME-071")
def _checked_covariance(matrix: Sequence[Sequence[float]], size: int) -> Matrix:
    """Return a symmetric coefficient covariance of the given size.

    Args:
        matrix: Candidate matrix.
        size: Required dimension.

    Returns:
        The validated matrix as a tuple of tuples.

    Raises:
        ValueError: If it is not square of the given size, not finite, not
            symmetric or has a negative variance.

    References:
        [EQ-MEAS-TIME-071]. No mathematical equation is evaluated.

    """
    cov = tuple(
        tuple(require_finite_real(v, name="covariance") for v in row) for row in matrix
    )
    if len(cov) != size or any(len(row) != size for row in cov):
        raise ValueError(f"covariance must be {size} x {size}")
    scale = max(abs(v) for row in cov for v in row) or 1.0
    for i in range(size):
        if cov[i][i] < 0.0:
            raise ValueError("covariance has a negative variance")
        for j in range(i):
            if abs(cov[i][j] - cov[j][i]) > _SYMMETRY_TOLERANCE * scale:
                raise ValueError("covariance must be symmetric")
    return cov


@dataclass(frozen=True)
class AttitudePolynomial:
    """A frame whose Z-Y-X attitude angles are polynomials in time.

    ``yaw(t), pitch(t), roll(t) = sum_k c_jk (t - epoch)^k`` for ``j = 0, 1,
    2``, and ``x_target = R(t) x_source`` with ``R = R_z R_y R_x``. The
    coefficient covariance is ordered ``(yaw_0 .. yaw_p, pitch_0 .. pitch_p,
    roll_0 .. roll_p)``.

    Attributes:
        source: Frame the matrix maps from.
        target: Frame the matrix maps to.
        coefficients: Three rows (yaw, pitch, roll) of ``degree + 1``
            polynomial coefficients, radians per time unit to the power ``k``.
        covariance: Covariance of the coefficients, ``3 (degree + 1)`` square,
            or ``None`` for exact coefficients.
        epoch: Time at which the polynomial variable is zero.

    Raises:
        ValueError: If the frames are empty or equal, the rows differ in
            length, a number is not finite, or the covariance is not a
            symmetric matrix of the right size with a non-negative diagonal.

    References:
        [EQ-MEAS-TIME-070]. No mathematical equation is evaluated.

    """

    source: str
    target: str
    coefficients: tuple[tuple[float, ...], ...]
    covariance: Matrix | None = None
    epoch: float = 0.0

    @_equation("EQ-MEAS-TIME-070")
    def __post_init__(self) -> None:
        """Validate the labels, the coefficients and the covariance.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TIME-070]. No mathematical equation is evaluated.

        """
        for label in (self.source, self.target):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("an attitude needs named frames")
        if self.source == self.target:
            raise ValueError("source and target frames must differ")
        rows = tuple(
            tuple(require_finite_real(v, name="coefficients") for v in row)
            for row in self.coefficients
        )
        if len(rows) != 3 or len(rows[0]) == 0:
            raise ValueError("three non-empty rows of coefficients are required")
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("every angle needs the same number of coefficients")
        object.__setattr__(self, "coefficients", rows)
        object.__setattr__(self, "epoch", require_finite_real(self.epoch, name="epoch"))
        if self.covariance is not None:
            object.__setattr__(
                self,
                "covariance",
                _checked_covariance(self.covariance, 3 * len(rows[0])),
            )

    @property
    @_equation("EQ-MEAS-TIME-070")
    def degree(self) -> int:
        """Return the degree of the polynomials.

        Returns:
            The highest power of time.

        References:
            [EQ-MEAS-TIME-070]. No mathematical equation is evaluated.

        """
        return len(self.coefficients[0]) - 1

    @_equation("EQ-MEAS-TIME-070")
    def angles(self, time: float) -> Vector:
        """Return ``(yaw, pitch, roll)`` at a time.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            The three angles in radians.

        References:
            [EQ-MEAS-TIME-070].

        """
        tau = require_finite_real(time, name="time") - self.epoch
        return tuple(
            sum(c * tau**k for k, c in enumerate(row)) for row in self.coefficients
        )

    @_equation("EQ-MEAS-TIME-070")
    def angle_rates(self, time: float) -> Vector:
        """Return the time derivatives of the three angles at a time.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            ``(yaw', pitch', roll')`` in radians per time unit.

        References:
            [EQ-MEAS-TIME-070].

        """
        tau = require_finite_real(time, name="time") - self.epoch
        return tuple(
            sum(k * c * tau ** (k - 1) for k, c in enumerate(row) if k > 0)
            for row in self.coefficients
        )

    @_equation("EQ-MEAS-TIME-071")
    def time_matrix(self, time: float) -> Matrix:
        """Return ``T`` with ``angles = T c`` for the stacked coefficients.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            The 3 x ``3 (degree + 1)`` matrix whose row ``j`` holds
            ``tau^k`` in the columns of angle ``j``.

        References:
            [EQ-MEAS-TIME-071].

        """
        return self._powers(time, rates=False)

    @_equation("EQ-MEAS-TIME-072")
    def rate_matrix(self, time: float) -> Matrix:
        """Return ``T'`` with ``angle_rates = T' c``.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            The 3 x ``3 (degree + 1)`` matrix of ``k tau^(k-1)``.

        References:
            [EQ-MEAS-TIME-072].

        """
        return self._powers(time, rates=True)

    @_equation("EQ-MEAS-TIME-071")
    def _powers(self, time: float, *, rates: bool) -> Matrix:
        """Return the matrix of powers of time or of their derivatives.

        Args:
            time: Time in the unit of the coefficients.
            rates: Use ``k tau^(k-1)`` instead of ``tau^k``.

        Returns:
            The 3 x ``3 (degree + 1)`` block matrix.

        References:
            [EQ-MEAS-TIME-071].

        """
        tau = require_finite_real(time, name="time") - self.epoch
        width = self.degree + 1
        rows = []
        for j in range(3):
            row = [0.0] * (3 * width)
            for k in range(width):
                if rates:
                    row[j * width + k] = 0.0 if k == 0 else k * tau ** (k - 1)
                else:
                    row[j * width + k] = tau**k
            rows.append(tuple(row))
        return tuple(rows)

    @_equation("EQ-MEAS-TIME-070")
    def matrix(self, time: float) -> Matrix:
        """Return the rotation matrix ``R(t)``.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            ``R_z(yaw) R_y(pitch) R_x(roll)`` at the mean coefficients.

        References:
            [EQ-MEAS-TIME-070].

        """
        return rotation_zyx(*self.angles(time))

    @_equation("EQ-MEAS-TIME-070")
    def quaternion(self, time: float) -> Quaternion:
        """Return the unit quaternion of the attitude at a time.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            ``Quaternion.from_euler_zyx`` of the angles at ``time``.

        References:
            [EQ-MEAS-TIME-070].

        """
        return Quaternion.from_euler_zyx(*self.angles(time))

    @_equation("EQ-MEAS-TIME-070")
    def frame_rotation(self, time: float) -> FrameRotation:
        """Return the labelled rotation ``source -> target`` at a time.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            A :class:`FrameRotation` with the matrix of :meth:`matrix`.

        References:
            [EQ-MEAS-TIME-070].

        """
        return FrameRotation(self.source, self.target, self.matrix(time))

    @_equation("EQ-MEAS-TIME-070")
    def gimbal_margin(self, time: float) -> float:
        """Return ``|cos(pitch)|`` at a time.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            A number in ``[0, 1]``; the angle parameterisation degenerates as
            it tends to zero.

        References:
            [EQ-MEAS-TIME-070].

        """
        return abs(math.cos(self.angles(time)[1]))

    @_equation("EQ-MEAS-TIME-071")
    def angle_covariance(self, time: float) -> Matrix:
        """Return the covariance of the three angles at a time, ``T S T^T``.

        Args:
            time: Time in the unit of the coefficients.

        Returns:
            The 3 x 3 covariance, zeros when the coefficients are exact.

        References:
            [EQ-MEAS-TIME-071].

        """
        if self.covariance is None:
            return ((0.0,) * 3,) * 3
        return _sandwich(self.time_matrix(time), self.covariance)


@dataclass(frozen=True)
class TimedRotation:
    """A vector rotated by a time-dependent attitude at one time.

    Attributes:
        time: The time of the evaluation.
        vector: The rotated vector in the target frame with its first-order
            covariance.
        matrix: The rotation matrix at the mean coefficients.
        jacobian: The 3 x ``3 (degree + 1)`` Jacobian of the rotated vector
            with respect to the coefficients.
        angle_covariance: The 3 x 3 covariance of the angles at the time.

    References:
        [EQ-MEAS-TIME-071]. No mathematical equation is evaluated.

    """

    time: float
    vector: FramedVector
    matrix: Matrix
    jacobian: Matrix
    angle_covariance: Matrix


@dataclass(frozen=True)
class AngularVelocity:
    """The angular velocity of a frame at one time and its covariance.

    Attributes:
        time: The time of the evaluation.
        values: The three components in ``frame``.
        covariance: First-order covariance, from the coefficient covariance.
        jacobian: The 3 x ``3 (degree + 1)`` Jacobian with respect to the
            coefficients.
        frame: Label of the frame that the components refer to.
        unit: Unit text of the components.

    References:
        [EQ-MEAS-TIME-072]. No mathematical equation is evaluated.

    """

    time: float
    values: Vector
    covariance: Matrix
    jacobian: Matrix
    frame: str
    unit: str

    @_equation("EQ-MEAS-TIME-072")
    def to_framed(self) -> FramedVector:
        """Return the angular velocity as a :class:`FramedVector`.

        Returns:
            The values in ``frame`` with the covariance.

        References:
            [EQ-MEAS-TIME-072]. No mathematical equation is evaluated.

        """
        return FramedVector(self.values, self.frame, self.unit, self.covariance)


@_equation("EQ-MEAS-TIME-071")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "The source gives propagation of correlated input errors; the rotation "
        "model is local."
    ),
)
@_scientific_method(
    "uncertis.rotate_at_time",
    operation="measurement.attitude.rotate_vector_with_uncertainty",
)
def rotate_at_time(
    attitude: AttitudePolynomial,
    vector: FramedVector,
    time: float,
    *,
    target_frame: str | None = None,
) -> TimedRotation:
    """Rotate a vector by the attitude at a time, with a first-order covariance.

    With ``y = R(a) x`` and the angles ``a = T c``, a change of the angles
    changes the rotation by ``[E da]x R``, so ``dy = (E da) x y`` and the
    Jacobian with respect to the coefficients is ``J = -[y]x E T``. The
    covariance is ``J Sigma J^T + R S_x R^T`` with ``S_x`` the optional
    covariance of the vector, independent of the coefficients (derived here).
    At a degree-zero polynomial it equals the static first-order function.

    Args:
        attitude: The frame with its polynomial angles and coefficient
            covariance.
        vector: Three-component vector in the source frame.
        time: Time of the evaluation.
        target_frame: Label of the result; the target of ``attitude`` by
            default.

    Returns:
        The rotated vector, the matrix, the Jacobian and the angle
        covariance.

    Raises:
        ValueError: If the vector is not three-dimensional or not in the
            source frame of the attitude.

    References:
        [EQ-MEAS-TIME-071], [REF-JCGM-100-2008].

    """
    if len(vector.values) != 3:
        raise ValueError("a three-dimensional vector is required")
    if vector.frame != attitude.source:
        raise ValueError(
            f"vector is in frame {vector.frame!r}, the attitude starts in "
            f"{attitude.source!r}"
        )
    yaw, pitch, _roll = attitude.angles(time)
    rot = attitude.matrix(time)
    y = _matvec(rot, vector.values)
    jac = matmul(
        matmul(
            tuple(tuple(-v for v in row) for row in skew(y)),
            euler_rate_matrix(yaw, pitch),
        ),
        attitude.time_matrix(time),
    )
    cov: Matrix = ((0.0,) * 3,) * 3
    if attitude.covariance is not None:
        cov = _sandwich(jac, attitude.covariance)
    if vector.covariance is not None:
        cov = _madd(cov, _sandwich(rot, vector.covariance))
    has_cov = attitude.covariance is not None or vector.covariance is not None
    label = attitude.target if target_frame is None else target_frame
    result = FramedVector(y, label, vector.unit, cov if has_cov else None)
    return TimedRotation(time, result, rot, jac, attitude.angle_covariance(time))


@_equation("EQ-MEAS-TIME-071")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "The small-angle sensitivities are propagated by the covariance law; "
        "their geometry is local."
    ),
)
@_scientific_method(
    "uncertis.attitude_error_covariance",
    operation="measurement.attitude.error_covariance",
)
def attitude_error_covariance(
    attitude: AttitudePolynomial, time: float, *, error_in: str = "target"
) -> Matrix:
    """Return the small-angle error covariance of the attitude at a time.

    A change ``da`` of the Z-Y-X angles rotates the frame by the small angle
    ``E da`` in the target frame, ``exp([E da]x) R``; the same rotation is
    ``R exp([R^T E da]x)`` in the source frame. With ``da`` of covariance
    ``T Sigma T^T`` the small-angle covariance is ``E T Sigma T^T E^T``
    (target) or ``R^T`` times that times ``R`` (source). It is the input of
    :func:`uncertis.measurement.frames.rotations.rotate_with_attitude_uncertainty`
    with the same ``error_in`` (derived here).

    Args:
        attitude: The frame with its polynomial angles and covariance.
        time: Time of the evaluation.
        error_in: ``"target"`` or ``"source"``, the frame of the small angle.

    Returns:
        The 3 x 3 covariance matrix.

    Raises:
        ValueError: If ``error_in`` is not recognised.

    References:
        [EQ-MEAS-TIME-071], [REF-JCGM-100-2008].

    """
    if error_in not in ("target", "source"):
        raise ValueError("error_in must be 'target' or 'source'")
    yaw, pitch, _roll = attitude.angles(time)
    target = _sandwich(euler_rate_matrix(yaw, pitch), attitude.angle_covariance(time))
    if error_in == "target":
        return target
    return _sandwich(transpose(attitude.matrix(time)), target)


@_equation("EQ-MEAS-TIME-072")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "Supplies the sensitivity-covariance form; the angular velocity "
        "extraction is local."
    ),
)
@_scientific_method(
    "uncertis.angular_velocity_at", operation="measurement.attitude.angular_velocity"
)
def angular_velocity_at(
    attitude: AttitudePolynomial, time: float, *, frame: str = "target"
) -> AngularVelocity:
    """Return the angular velocity of the frame at a time, with its covariance.

    The target-frame angular velocity ``omega`` is defined by ``R' R^T =
    [omega]x`` and equals ``E(yaw, pitch) (a')`` with ``a' = T' c`` the
    angle rates. Its Jacobian with respect to the coefficients is ``(dE a') T
    + E T'`` with ``dE a'`` the matrix whose columns are ``(dE/d yaw) a'``
    and ``(dE/d pitch) a'`` and a zero column for the roll. The source-frame
    (body) angular velocity is ``R^T omega`` (``R' = R [omega_s]x``), with
    Jacobian ``R^T J - R^T [E_j x omega]`` column by column, since
    ``dR^T = -R^T [E da]x`` (derived here). The covariance is ``J Sigma
    J^T``.

    Args:
        attitude: The frame with its polynomial angles and covariance.
        time: Time of the evaluation.
        frame: ``"target"`` for ``R' R^T`` or ``"source"`` for ``R^T R'``.

    Returns:
        The angular velocity in radians per time unit, its covariance and its
        Jacobian.

    Raises:
        ValueError: If ``frame`` is not recognised.

    References:
        [EQ-MEAS-TIME-072], [REF-JCGM-100-2008].

    """
    if frame not in ("target", "source"):
        raise ValueError("frame must be 'target' or 'source'")
    yaw, pitch, _roll = attitude.angles(time)
    rates = attitude.angle_rates(time)
    e = euler_rate_matrix(yaw, pitch)
    d_yaw, d_pitch = _euler_rate_partials(yaw, pitch)
    omega = _matvec(e, rates)
    col_yaw = _matvec(d_yaw, rates)
    col_pitch = _matvec(d_pitch, rates)
    m = tuple((col_yaw[i], col_pitch[i], 0.0) for i in range(3))
    jac = _madd(
        matmul(m, attitude.time_matrix(time)),
        matmul(e, attitude.rate_matrix(time)),
    )
    values = omega
    label = attitude.target
    if frame == "source":
        rt = transpose(attitude.matrix(time))
        # d(R^T omega) = R^T d omega - R^T (E da) x omega, column j of E.
        correction = tuple(
            _cross(tuple(e[i][j] for i in range(3)), omega) for j in range(3)
        )
        corr_matrix = tuple(tuple(correction[j][i] for j in range(3)) for i in range(3))
        jac = matmul(
            rt,
            _madd(
                jac,
                tuple(
                    tuple(-v for v in row)
                    for row in matmul(corr_matrix, attitude.time_matrix(time))
                ),
            ),
        )
        values = _matvec(rt, omega)
        label = attitude.source
    cov: Matrix = ((0.0,) * 3,) * 3
    if attitude.covariance is not None:
        cov = _sandwich(jac, attitude.covariance)
    return AngularVelocity(time, values, cov, jac, label, "rad/time")
