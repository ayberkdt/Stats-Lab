"""Spherical quadrangle interpolation (squad) of sampled attitudes.

The module adds a smooth interpolation to
:mod:`uncertis.measurement.frames.attitude_interpolation`, whose spherical linear
rule has an angular velocity that jumps at every interior sample.

What is classical, what is derived here, and what the tests check:

1. The squad curve [EQ-MEAS-TIME-090]. Between samples ``q_i`` and ``q_(i+1)``
   with inner control points ``a_i`` and ``a_(i+1)`` it is
   ``slerp(slerp(q_i, q_(i+1); s), slerp(a_i, a_(i+1); s); 2 s (1 - s))`` with
   the library's ``slerp``. The curve and the inner control point
   ``a_i = exp(-(log(q_(i-1) q_i^-1) + log(q_(i+1) q_i^-1)) / 4) q_i`` are
   classical and were not read here; the tests compare the control point with
   the equivalent right-sided form ``q_i exp(-(log(q_i^-1 q_(i-1)) + log(q_i^-1
   q_(i+1))) / 4)`` and the curve with a nested sine-formula interpolation
   written in the test. At the first and the last sample the rule used here is
   ``a_0 = q_0`` and ``a_(n-1) = q_(n-1)`` (a choice made here, not a read
   rule): the end intervals then start (end) with the tangent of the spherical
   linear arc. For samples of a rotation at constant angular velocity about a
   fixed axis at equally spaced times the control points coincide with the
   samples and the curve equals ``slerp`` (tested); for unequal spacing the
   control point is displaced by the angle ``|Delta_i - Delta_(i-1)| |omega|
   / 4`` (tested) and the curve is no longer ``slerp``.
2. The angular velocity at an interior sample [EQ-MEAS-TIME-091]. Derived
   here: with the outer parameter ``h(s) = 2 s (1 - s)`` (zero at both ends of
   the interval, slope 2 and -2) the left-trivialised velocity with respect to
   the interval fraction is ``(D_i - B_i) / 2`` at the start of interval ``i``
   and at the end of interval ``i - 1``, with ``D_i = log(q_(i+1) q_i^-1)`` and
   ``B_i = log(q_(i-1) q_i^-1)``. The velocity is therefore continuous in
   time for equally spaced samples, while the spherical linear rule has the
   two different velocities ``D_i`` and ``-B_i`` there. For unequally spaced
   samples it is the velocity with respect to the fraction that is
   continuous, not the one with respect to time, which jumps by the ratio of
   the two interval lengths. The tests measure one-sided finite differences
   of the attitude on both sides of a sample and compare them with these
   closed forms.
3. The first-order covariance [EQ-MEAS-TIME-092]. The error of every
   intermediate attitude is propagated as a left perturbation ``exp(phi) X``
   through the product rule ``phi_(X Y^-1) = phi_X - R(X Y^-1) phi_Y``, the
   logarithm ``d log Z = J_l(log Z)^-1 phi_Z``, and the exponential ``exp(v +
   dv) = exp(J_l(v) dv) exp(v)`` (classical, not read; the same left Jacobians
   as in :mod:`uncertis.measurement.frames.attitude_interpolation`). Squad depends on
   up to four samples, so the Jacobian has up to four 3 x 3 blocks. It is
   derived here and checked against central finite differences of the exact
   curve built from perturbed samples (both error frames, interior and end
   intervals) and against a seeded Monte Carlo of the rotation error within a
   few Monte Carlo standard errors. At a sample time it equals the sample
   covariance.

Domain: every rotation whose logarithm is taken (consecutive samples, each
sample to its two neighbours, and the two inner curves of an interval) must
have an angle below ``pi``; the neglected terms of the covariance are of
second order in the sample error standard deviations. The curve is not
extended beyond the first and last sample.

References:
    [EQ-MEAS-TIME-090], [EQ-MEAS-TIME-091], [EQ-MEAS-TIME-092],
    [EQ-MEAS-TIME-080], [EQ-MEAS-TIME-081].

"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.frames.attitude_interpolation import (
    _ZERO,
    SampledAttitude,
    _left_jacobian,
    _left_jacobian_inverse,
    _madd,
    _matrix_of,
    _mscale,
    _sandwich,
    rotation_vector_of,
    slerp,
)
from uncertis.measurement.frames.rotations import (
    Quaternion,
    rotate_with_attitude_uncertainty,
)
from uncertis.measurement.frames.time_frames import FramedVector
from uncertis.numerics.linalg import matmul, transpose

__all__ = [
    "SquadAttitude",
    "rotate_squad",
    "squad",
    "squad_attitude",
    "squad_control_point",
    "squad_control_points",
]

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]
_Node = tuple[Quaternion, Matrix]


# ----------------------------------------------------------- pure curve values


@_equation("EQ-MEAS-TIME-090")
@_scientific_method(
    "uncertis.squad_control_point",
    operation="measurement.frames.attitude_interpolation",
)
def squad_control_point(
    previous: Quaternion, current: Quaternion, following: Quaternion
) -> Quaternion:
    """Return the inner control point of a sample from its two neighbours.

    ``a = exp(-(log(q_prev q^-1) + log(q_next q^-1)) / 4) q`` with the
    logarithms on the shorter arc (classical, not read).

    Args:
        previous: Unit quaternion of the sample before.
        current: Unit quaternion of the sample.
        following: Unit quaternion of the sample after.

    Returns:
        The control point, a unit quaternion.

    Raises:
        ValueError: If a quaternion is not a unit quaternion.

    References:
        [EQ-MEAS-TIME-090].

    """
    inverse = current.inverse()
    lower = rotation_vector_of(previous * inverse)
    upper = rotation_vector_of(following * inverse)
    shift = tuple(-0.25 * (p + q) for p, q in zip(lower, upper, strict=True))
    return Quaternion.from_rotation_vector(shift) * current


@_equation("EQ-MEAS-TIME-090")
@_scientific_method(
    "uncertis.squad", operation="measurement.frames.attitude_interpolation"
)
def squad(
    first: Quaternion,
    second: Quaternion,
    control_first: Quaternion,
    control_second: Quaternion,
    fraction: float,
) -> Quaternion:
    """Return the squad curve of one interval at a fraction.

    ``slerp(slerp(q_1, q_2; s), slerp(a_1, a_2; s); 2 s (1 - s))``. The curve
    is ``q_1`` at ``s = 0`` and ``q_2`` (or ``-q_2``) at ``s = 1``.

    Args:
        first: Unit quaternion at ``s = 0``.
        second: Unit quaternion at ``s = 1``.
        control_first: Control point of the first sample.
        control_second: Control point of the second sample.
        fraction: ``s`` in ``[0, 1]``.

    Returns:
        The unit quaternion at ``s``.

    Raises:
        ValueError: If a quaternion is not a unit quaternion or the fraction
            is outside ``[0, 1]``.

    References:
        [EQ-MEAS-TIME-090].

    """
    s = require_finite_real(fraction, name="fraction")
    if not 0.0 <= s <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    outer = slerp(first, second, s)
    inner = slerp(control_first, control_second, s)
    return slerp(outer, inner, 2.0 * s * (1.0 - s))


@_equation("EQ-MEAS-TIME-090")
@_scientific_method(
    "uncertis.squad_control_points", operation="measurement.attitude.interpolation"
)
def squad_control_points(samples: SampledAttitude) -> tuple[Quaternion, ...]:
    """Return the control point of every sample of a sampled attitude.

    Interior samples use :func:`squad_control_point`; the first and the last
    sample are their own control points.

    Args:
        samples: The sampled attitude.

    Returns:
        One control point per sample.

    References:
        [EQ-MEAS-TIME-090].

    """
    quats = samples.quaternions
    last = len(quats) - 1
    points = [quats[0]]
    for k in range(1, last):
        points.append(squad_control_point(quats[k - 1], quats[k], quats[k + 1]))
    points.append(quats[last])
    return tuple(points)


# -------------------------------------------- attitude with its error Jacobian


@_equation("EQ-MEAS-TIME-092")
def _ratio(x: _Node, y: _Node) -> _Node:
    """Return the node of ``X Y^-1`` from the nodes of ``X`` and ``Y``.

    Args:
        x: Quaternion and Jacobian of its left error.
        y: Quaternion and Jacobian of its left error.

    Returns:
        The product with the Jacobian ``J_X - R(X Y^-1) J_Y``.

    References:
        [EQ-MEAS-TIME-092].

    """
    quat = x[0] * y[0].inverse()
    return quat, _madd(x[1], matmul(quat.to_matrix(), y[1]), -1.0)


@_equation("EQ-MEAS-TIME-092")
def _log(z: _Node) -> tuple[Vector, Matrix]:
    """Return the rotation vector of a node and the Jacobian of its error.

    Args:
        z: Quaternion and Jacobian of its left error.

    Returns:
        ``log Z`` and ``J_l(log Z)^-1 J_Z``.

    References:
        [EQ-MEAS-TIME-092].

    """
    delta = rotation_vector_of(z[0])
    return delta, matmul(_left_jacobian_inverse(delta), z[1])


@_equation("EQ-MEAS-TIME-092")
def _exp_times(vector: Vector, jac: Matrix, base: _Node) -> _Node:
    """Return the node of ``exp(v) X`` for an uncertain ``v`` and node ``X``.

    Args:
        vector: Rotation vector ``v``.
        jac: Jacobian of the error of ``v``.
        base: Node of ``X``.

    Returns:
        The product with the Jacobian ``J_l(v) J_v + R(v) J_X``.

    References:
        [EQ-MEAS-TIME-092].

    """
    quat = Quaternion.from_rotation_vector(vector) * base[0]
    total = _madd(
        matmul(_left_jacobian(vector), jac), matmul(_matrix_of(vector), base[1])
    )
    return quat, total


@_equation("EQ-MEAS-TIME-081")
@_equation("EQ-MEAS-TIME-092")
def _slerp_node(x: _Node, y: _Node, fraction: float) -> _Node:
    """Return the node of the spherical linear interpolation of two nodes.

    Args:
        x: Node at ``s = 0``.
        y: Node at ``s = 1``.
        fraction: ``s`` in ``[0, 1]``, not uncertain.

    Returns:
        The node of ``exp(s log(Y X^-1)) X``.

    References:
        [EQ-MEAS-TIME-092], [EQ-MEAS-TIME-081].

    """
    delta, jac = _log(_ratio(y, x))
    scaled = tuple(fraction * d for d in delta)
    return _exp_times(scaled, _mscale(jac, fraction), x)


@_equation("EQ-MEAS-TIME-090")
@_equation("EQ-MEAS-TIME-092")
def _control_node(
    previous: _Node | None, current: _Node, following: _Node | None
) -> _Node:
    """Return the node of the inner control point of a sample.

    Args:
        previous: Node of the sample before, or ``None`` at the first sample.
        current: Node of the sample.
        following: Node of the sample after, or ``None`` at the last sample.

    Returns:
        ``current`` at an end of the record, else the node of the control
        point of :func:`squad_control_point`.

    References:
        [EQ-MEAS-TIME-090], [EQ-MEAS-TIME-092].

    """
    if previous is None or following is None:
        return current
    low, jac_low = _log(_ratio(previous, current))
    up, jac_up = _log(_ratio(following, current))
    shift = tuple(-0.25 * (p + q) for p, q in zip(low, up, strict=True))
    return _exp_times(shift, _mscale(_madd(jac_low, jac_up), -0.25), current)


@dataclass(frozen=True)
class SquadAttitude:
    """The squad attitude at one time with its first-order covariance.

    Attributes:
        time: The time of the evaluation.
        index: Index of the sample at the start of the interval.
        fraction: ``s`` in ``[0, 1]`` within the interval.
        quaternion: The interpolated unit quaternion.
        first_sample: Index of the first sample of the window the attitude
            depends on, ``max(index - 1, 0)``; the window ends at
            ``min(index + 2, n - 1)``.
        jacobian: The ``3 x 3 m`` matrix of the small-angle error of the
            interpolated attitude with respect to the errors of the ``m``
            samples of the window (up to four), in the error frame of the
            samples.
        covariance: 3 x 3 covariance of the interpolated small-angle error in
            the error frame of the samples (zeros for exact samples).
        error_in: Frame of ``covariance``, ``"target"`` or ``"source"``.

    References:
        [EQ-MEAS-TIME-092]. No mathematical equation is evaluated.

    """

    time: float
    index: int
    fraction: float
    quaternion: Quaternion
    first_sample: int
    jacobian: Matrix
    covariance: Matrix
    error_in: str

    @property
    @_equation("EQ-MEAS-TIME-092")
    def target_covariance(self) -> Matrix:
        """Return the error covariance in the target frame.

        Returns:
            ``covariance`` if the errors are in the target frame, else
            ``R covariance R^T``.

        References:
            [EQ-MEAS-TIME-092].

        """
        if self.error_in == "target":
            return self.covariance
        return _sandwich(self.quaternion.to_matrix(), self.covariance)

    @property
    @_equation("EQ-MEAS-TIME-092")
    def source_covariance(self) -> Matrix:
        """Return the error covariance in the source frame.

        Returns:
            ``covariance`` if the errors are in the source frame, else
            ``R^T covariance R``.

        References:
            [EQ-MEAS-TIME-092].

        """
        if self.error_in == "source":
            return self.covariance
        return _sandwich(transpose(self.quaternion.to_matrix()), self.covariance)


@_equation("EQ-MEAS-TIME-090")
@_equation("EQ-MEAS-TIME-092")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "Supplies the covariance law applied to the sampled errors; quaternion "
        "SQUAD is the local model."
    ),
)
@_scientific_method(
    "uncertis.squad_attitude", operation="measurement.frames.attitude_interpolation"
)
def squad_attitude(samples: SampledAttitude, time: float) -> SquadAttitude:
    """Interpolate the attitude by squad and propagate the sample errors.

    For target-frame errors ``theta_k`` (true samples ``exp(theta_k) q_k``) the
    error ``phi`` of the interpolated attitude, ``exp(phi) q(t)``, is to first
    order ``phi = sum_k B_k theta_k`` over the window ``k = i - 1 .. i + 2``
    clipped to the record. The blocks come from the chain rule through the two
    inner spherical interpolations, the outer one with the parameter ``2 s (1
    - s)`` and the control points, whose own errors depend on the two
    neighbours of their sample (derived here, see [EQ-MEAS-TIME-092]). For
    errors in the source frame the sample errors are rotated by ``R_k`` and
    the result by ``R(t)^T``. The covariance is ``B Sigma_window B^T``.

    Args:
        samples: The sampled attitude, at least two samples.
        time: A time in ``[times[0], times[-1]]``; no extrapolation.

    Returns:
        The interpolated quaternion, its Jacobian with respect to the errors
        of the window and its first-order error covariance.

    Raises:
        ValueError: If the time is outside the sampled interval.

    References:
        [EQ-MEAS-TIME-090], [EQ-MEAS-TIME-092], [REF-JCGM-100-2008].

    """
    t = require_finite_real(time, name="time")
    times = samples.times
    if t < times[0] or t > times[-1]:
        raise ValueError("the time lies outside the sampled interval")
    count = len(times)
    idx = min(bisect_right(times, t) - 1, count - 2)
    s = (t - times[idx]) / (times[idx + 1] - times[idx])
    lo = max(idx - 1, 0)
    hi = min(idx + 2, count - 1)
    width = 3 * (hi - lo + 1)
    nodes: dict[int, _Node] = {}
    for k in range(lo, hi + 1):
        rows = tuple(
            tuple(1.0 if col == 3 * (k - lo) + r else 0.0 for col in range(width))
            for r in range(3)
        )
        nodes[k] = (samples.quaternions[k], rows)

    def control(k: int) -> _Node:
        """Return the control node of sample ``k`` of the window.

        Args:
            k: Sample index inside the window.

        Returns:
            The node of the inner control point.

        References:
            [EQ-MEAS-TIME-090].

        """
        before = nodes[k - 1] if k > 0 else None
        after = nodes[k + 1] if k < count - 1 else None
        return _control_node(before, nodes[k], after)

    outer = _slerp_node(nodes[idx], nodes[idx + 1], s)
    inner = _slerp_node(control(idx), control(idx + 1), s)
    quat, jac = _slerp_node(outer, inner, 2.0 * s * (1.0 - s))
    if samples.error_in == "source":
        rt = transpose(quat.to_matrix())
        blocks = []
        for k in range(lo, hi + 1):
            cols = tuple(
                tuple(jac[r][3 * (k - lo) + c] for c in range(3)) for r in range(3)
            )
            blocks.append(matmul(matmul(rt, cols), samples.quaternions[k].to_matrix()))
        jac = tuple(tuple(v for block in blocks for v in block[r]) for r in range(3))
    if samples.covariance is None:
        cov = _ZERO
    else:
        base = 3 * lo
        window = tuple(
            tuple(samples.covariance[base + i][base + j] for j in range(width))
            for i in range(width)
        )
        cov = _sandwich(jac, window)
    return SquadAttitude(t, idx, s, quat, lo, jac, cov, samples.error_in)


@_equation("EQ-MEAS-TIME-016")
@_equation("EQ-MEAS-TIME-092")
@_scientific_method(
    "uncertis.rotate_squad",
    operation="measurement.attitude.rotate_vector_with_uncertainty",
)
def rotate_squad(
    samples: SampledAttitude,
    vector: FramedVector,
    time: float,
    *,
    target_frame: str | None = None,
) -> FramedVector:
    """Rotate a vector by the squad attitude, to first order.

    Args:
        samples: The sampled attitude.
        vector: Three-component vector in the source frame.
        time: A time in the sampled interval.
        target_frame: Label of the result; the target of ``samples`` by
            default.

    Returns:
        The rotated vector with the covariance of
        :func:`uncertis.measurement.frames.rotations.rotate_with_attitude_uncertainty`
        for the squad error covariance.

    Raises:
        ValueError: If the vector is not in the source frame of the samples
            or the time is outside the sampled interval.

    References:
        [EQ-MEAS-TIME-092], [EQ-MEAS-TIME-016].

    """
    if vector.frame != samples.source:
        raise ValueError(
            f"vector is in frame {vector.frame!r}, the attitude starts in "
            f"{samples.source!r}"
        )
    res = squad_attitude(samples, time)
    label = samples.target if target_frame is None else target_frame
    return rotate_with_attitude_uncertainty(
        res.quaternion,
        vector,
        res.covariance,
        label,
        error_in=samples.error_in,
    )
