"""Unit quaternions, Euler angles, frame graphs and uncertain rotations.

:class:`uncertis.measurement.frames.time_frames.FrameRotation` maps a labelled vector
between two frames through a caller-supplied matrix. This module adds the
parameterisations and the bookkeeping around it. Every formula is a textbook
result derived here and checked in the tests by an independent route.

- :class:`Quaternion` (scalar first, Hamilton product, active rotation
  ``v' = q v q*``) with product, conjugate, rotation of a vector and
  conversion to and from a rotation matrix [EQ-MEAS-TIME-013].
- Z-Y-X (yaw, pitch, roll) Euler angles with a refusal at gimbal lock
  [EQ-MEAS-TIME-014].
- :class:`FrameGraph`, which composes labelled rotations along a path, adds
  the inverse of every edge, refuses a link that closes a loop with a
  different rotation and a request across missing links [EQ-MEAS-TIME-015].
- :func:`rotate_with_attitude_uncertainty`, the first-order covariance of a
  rotated vector when the rotation carries a small-angle error with a given
  covariance [EQ-MEAS-TIME-016].

References:
    [REF-JCGM-100-2008]. Equations [EQ-MEAS-TIME-013], [EQ-MEAS-TIME-014],
    [EQ-MEAS-TIME-015], [EQ-MEAS-TIME-016].

"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import known_number
from uncertis.measurement.frames.time_frames import FramedVector, FrameRotation
from uncertis.numerics.linalg import matmul, transpose

__all__ = [
    "FrameGraph",
    "Quaternion",
    "rotate_with_attitude_uncertainty",
    "rotation_to_quaternion",
    "skew",
]

Matrix = tuple[tuple[float, ...], ...]
_UNIT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Quaternion:
    """A quaternion ``w + x i + y j + z k``, scalar first.

    A unit quaternion ``(cos(a/2), sin(a/2) n)`` is the active rotation by
    the angle ``a`` about the unit axis ``n``; ``q`` and ``-q`` are the same
    rotation. The product is the Hamilton product, so ``(p q)`` rotates
    first by ``q`` and then by ``p``.

    Attributes:
        w: Scalar part.
        x: First component of the vector part.
        y: Second component of the vector part.
        z: Third component of the vector part.

    Raises:
        ValueError: If a component is not finite.

    References:
        [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

    """

    w: float
    x: float
    y: float
    z: float

    @_equation("EQ-MEAS-TIME-013")
    def __post_init__(self) -> None:
        """Validate that the components are finite.

        Raises:
            ValueError: If a component is not finite.

        References:
            [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

        """
        for name in ("w", "x", "y", "z"):
            object.__setattr__(
                self, name, require_finite_real(getattr(self, name), name=name)
            )

    @_equation("EQ-MEAS-TIME-013")
    def __mul__(self, other: Quaternion) -> Quaternion:
        """Return the Hamilton product ``self * other``.

        Args:
            other: Right factor.

        Returns:
            The product.

        References:
            [EQ-MEAS-TIME-013].

        """
        return Quaternion(
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
        )

    @_equation("EQ-MEAS-TIME-013")
    def conjugate(self) -> Quaternion:
        """Return ``w - x i - y j - z k``.

        Returns:
            The conjugate.

        References:
            [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

        """
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    @_equation("EQ-MEAS-TIME-013")
    def norm(self) -> float:
        """Return the Euclidean norm of the four components.

        Returns:
            ``sqrt(w^2 + x^2 + y^2 + z^2)``, formed without squaring a
            component outside the ordinary range.

        Raises:
            ValueError: If the norm exceeds the largest finite double.

        References:
            [EQ-MEAS-TIME-013].

        """
        return _euclidean_norm((self.w, self.x, self.y, self.z), "the quaternion norm")

    @_equation("EQ-MEAS-TIME-013")
    def normalized(self) -> Quaternion:
        """Return the quaternion divided by its norm.

        Returns:
            A unit quaternion.

        Raises:
            ValueError: If the quaternion is zero.

        References:
            [EQ-MEAS-TIME-013].

        """
        parts = (self.w, self.x, self.y, self.z)
        if not any(parts):
            raise ValueError("the zero quaternion has no direction")
        if _ORDINARY_LOW**2 < sum(c * c for c in parts) < _ORDINARY_HIGH**2:
            n = self.norm()
            return Quaternion(self.w / n, self.x / n, self.y / n, self.z / n)
        scaled, _ = _power_of_two_scaled(parts)
        n = math.sqrt(math.fsum(c * c for c in scaled))
        w, x, y, z = (c / n for c in scaled)
        return Quaternion(w, x, y, z)

    @_equation("EQ-MEAS-TIME-013")
    def inverse(self) -> Quaternion:
        """Return ``q* / |q|^2``, the inverse in the quaternion algebra.

        Returns:
            The inverse (the conjugate for a unit quaternion).

        Raises:
            ValueError: If the quaternion is zero.

        References:
            [EQ-MEAS-TIME-013].

        """
        parts = (self.w, self.x, self.y, self.z)
        if not any(parts):
            raise ValueError("the zero quaternion has no inverse")
        if _ORDINARY_LOW**2 < sum(c * c for c in parts) < _ORDINARY_HIGH**2:
            n2 = self.norm() ** 2
            conj = self.conjugate()
            return Quaternion(conj.w / n2, conj.x / n2, conj.y / n2, conj.z / n2)
        scaled, exponent = _power_of_two_scaled(parts)
        n2 = math.fsum(c * c for c in scaled)
        values = (scaled[0] / n2, -scaled[1] / n2, -scaled[2] / n2, -scaled[3] / n2)
        try:
            result = tuple(math.ldexp(c, -exponent) for c in values)
        except OverflowError:
            result = (math.inf,) * 4
        for got, exact in zip(result, values, strict=True):
            if not math.isfinite(got) or (exact != 0.0 and got == 0.0):
                raise ValueError(
                    "the inverse quaternion is not representable: its components "
                    "leave the double range"
                )
        return Quaternion(result[0], result[1], result[2], result[3])

    @_equation("EQ-MEAS-TIME-013")
    def require_unit(self, tolerance: float = _UNIT_TOLERANCE) -> None:
        """Refuse a quaternion whose norm differs from one.

        Args:
            tolerance: Largest accepted ``|norm - 1|``.

        Raises:
            ValueError: If the quaternion is not a unit quaternion.

        References:
            [EQ-MEAS-TIME-013].

        """
        if abs(self.norm() - 1.0) > tolerance:
            raise ValueError(
                f"not a unit quaternion: |q| = {self.norm():.15g}; call normalized()"
            )

    @classmethod
    @_equation("EQ-MEAS-TIME-013")
    def from_axis_angle(cls, axis: Sequence[float], angle: float) -> Quaternion:
        """Return the rotation by ``angle`` radians about ``axis``.

        Args:
            axis: Three components, not all zero (normalised here).
            angle: Rotation angle in radians.

        Returns:
            The unit quaternion ``(cos(a/2), sin(a/2) n)``.

        Raises:
            ValueError: If the axis is not three finite numbers or is zero.

        References:
            [EQ-MEAS-TIME-013].

        """
        vec = _vec3(axis, "axis")
        if not any(vec):
            raise ValueError("the rotation axis must not be zero")
        length = _euclidean_norm(vec, "the axis length")
        half = 0.5 * require_finite_real(angle, name="angle")
        if _ORDINARY_LOW < length < _ORDINARY_HIGH:
            s = math.sin(half) / length
            return cls(math.cos(half), vec[0] * s, vec[1] * s, vec[2] * s)
        s = math.sin(half)
        ux, uy, uz = (c / length for c in vec)
        return cls(math.cos(half), ux * s, uy * s, uz * s)

    @classmethod
    @_equation("EQ-MEAS-TIME-013")
    @_equation("EQ-MEAS-TIME-016")
    def from_rotation_vector(cls, rotation_vector: Sequence[float]) -> Quaternion:
        """Return the rotation whose axis-angle vector is ``rotation_vector``.

        Args:
            rotation_vector: ``angle * axis``; the zero vector is the
                identity.

        Returns:
            The unit quaternion.

        References:
            [EQ-MEAS-TIME-013], [EQ-MEAS-TIME-016].

        """
        vec = _vec3(rotation_vector, "rotation_vector")
        if not any(vec):
            return cls(1.0, 0.0, 0.0, 0.0)
        angle = _euclidean_norm(vec, "the rotation angle")
        return cls.from_axis_angle(vec, angle)

    @classmethod
    @_equation("EQ-MEAS-TIME-014")
    def from_euler_zyx(cls, yaw: float, pitch: float, roll: float) -> Quaternion:
        """Return ``q_z(yaw) q_y(pitch) q_x(roll)``, the Z-Y-X rotation.

        The matrix is ``R = R_z(yaw) R_y(pitch) R_x(roll)``: a vector is
        rotated by the roll about the first axis, then the pitch about the
        second and last the yaw about the third, all about fixed axes.

        Args:
            yaw: Angle about the third axis in radians.
            pitch: Angle about the second axis in radians.
            roll: Angle about the first axis in radians.

        Returns:
            The unit quaternion.

        References:
            [EQ-MEAS-TIME-014].

        """
        qz = cls.from_axis_angle((0.0, 0.0, 1.0), yaw)
        qy = cls.from_axis_angle((0.0, 1.0, 0.0), pitch)
        qx = cls.from_axis_angle((1.0, 0.0, 0.0), roll)
        return qz * qy * qx

    @_equation("EQ-MEAS-TIME-014")
    def to_euler_zyx(
        self, gimbal_tolerance: float = 1e-9
    ) -> tuple[float, float, float]:
        """Return ``(yaw, pitch, roll)`` of the Z-Y-X decomposition.

        With ``R = R_z(yaw) R_y(pitch) R_x(roll)`` the angles follow from
        ``R[2][0] = -sin(pitch)``, ``R[2][1] / R[2][2] = tan(roll)`` and
        ``R[1][0] / R[0][0] = tan(yaw)``. The pitch lies in ``[-pi/2, pi/2]``.

        Args:
            gimbal_tolerance: Smallest accepted ``cos(pitch)``.

        Returns:
            ``(yaw, pitch, roll)`` in radians.

        Raises:
            ValueError: If ``cos(pitch)`` is below the tolerance: at gimbal
                lock only the sum or difference of yaw and roll is defined.

        References:
            [EQ-MEAS-TIME-014].

        """
        m = self.to_matrix()
        sin_pitch = max(-1.0, min(1.0, -m[2][0]))
        cos_pitch = math.hypot(m[0][0], m[1][0])
        if cos_pitch < gimbal_tolerance:
            raise ValueError(
                "gimbal lock: pitch is +-pi/2 within tolerance, yaw and roll "
                "are not separately defined"
            )
        return (
            math.atan2(m[1][0], m[0][0]),
            math.atan2(sin_pitch, cos_pitch),
            math.atan2(m[2][1], m[2][2]),
        )

    @_equation("EQ-MEAS-TIME-013")
    def to_matrix(self) -> Matrix:
        """Return the rotation matrix of a unit quaternion.

        Returns:
            The proper orthogonal matrix ``R`` with ``R v = q v q*``.

        Raises:
            ValueError: If the quaternion is not a unit quaternion.

        References:
            [EQ-MEAS-TIME-013].

        """
        self.require_unit()
        w, x, y, z = self.w, self.x, self.y, self.z
        return (
            (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
        )

    @_equation("EQ-MEAS-TIME-013")
    @_equation("EQ-MEAS-TIME-015")
    def to_frame_rotation(self, source: str, target: str) -> FrameRotation:
        """Return the labelled rotation ``source -> target`` of this quaternion.

        Args:
            source: Frame the vector is in.
            target: Frame it is rotated to.

        Returns:
            A :class:`FrameRotation` whose matrix is :meth:`to_matrix`.

        Raises:
            ValueError: If the quaternion is not a unit quaternion or the
                labels are invalid.

        References:
            [EQ-MEAS-TIME-013], [EQ-MEAS-TIME-015].

        """
        return FrameRotation(source, target, self.to_matrix())

    @_equation("EQ-MEAS-TIME-013")
    def rotate(self, vector: Sequence[float]) -> tuple[float, float, float]:
        """Return ``q v q*`` for a unit quaternion and a vector.

        Args:
            vector: Three finite components.

        Returns:
            The rotated vector.

        Raises:
            ValueError: If the quaternion is not a unit quaternion or the
                vector is not three finite numbers.

        References:
            [EQ-MEAS-TIME-013].

        """
        self.require_unit()
        v = _vec3(vector, "vector")
        p = self * Quaternion(0.0, v[0], v[1], v[2]) * self.conjugate()
        return (p.x, p.y, p.z)


_ORDINARY_LOW = 1e-140
_ORDINARY_HIGH = 1e140


@_equation("EQ-MEAS-TIME-013")
def _power_of_two_scaled(values: Sequence[float]) -> tuple[tuple[float, ...], int]:
    """Return ``values * 2^-e`` with the largest magnitude in ``[1/2, 1)``, and ``e``.

    The scaling by a power of two is exact (no component of an ordinary
    quaternion loses a bit), so a norm or ratio formed from the scaled
    components neither underflows nor overflows.

    Args:
        values: Finite components, not all zero.

    Returns:
        The scaled components and the binary exponent ``e``.

    References:
        [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

    """
    exponent = math.frexp(max(abs(v) for v in values))[1]
    return tuple(math.ldexp(v, -exponent) for v in values), exponent


@_equation("EQ-MEAS-TIME-013")
def _euclidean_norm(values: Sequence[float], name: str) -> float:
    """Return ``sqrt(sum v^2)`` without squaring a component out of range.

    Squares are summed directly when the sum lies in the ordinary range, which
    keeps the value of ordinary data unchanged; otherwise the components are
    rescaled by an exact power of two first.

    Args:
        values: Finite components.
        name: Name of the quantity, used in the message.

    Returns:
        The Euclidean norm.

    Raises:
        ValueError: If the norm exceeds the largest finite double.

    References:
        [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

    """
    total = 0.0
    for v in values:
        total += v * v
    if _ORDINARY_LOW**2 < total < _ORDINARY_HIGH**2:
        return math.sqrt(total)
    if not any(values):
        return 0.0
    scaled, exponent = _power_of_two_scaled(values)
    root = math.sqrt(math.fsum(c * c for c in scaled))
    try:
        return math.ldexp(root, exponent)
    except OverflowError:
        raise ValueError(f"{name} exceeds the largest finite double") from None


@_equation("EQ-MEAS-TIME-013")
def _vec3(values: Sequence[float], name: str) -> tuple[float, float, float]:
    """Return three finite numbers.

    Args:
        values: Candidate vector.
        name: Name used in messages.

    Returns:
        The vector as a tuple.

    Raises:
        ValueError: If the length is not three or a value is not finite.

    References:
        [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

    """
    items = tuple(require_finite_real(v, name=name) for v in values)
    if len(items) != 3:
        raise ValueError(f"{name} needs three components")
    return (items[0], items[1], items[2])


@_equation("EQ-MEAS-TIME-016")
def skew(vector: Sequence[float]) -> Matrix:
    """Return the matrix ``[v]x`` with ``[v]x u = v x u``.

    Args:
        vector: Three finite components.

    Returns:
        The antisymmetric matrix.

    References:
        [EQ-MEAS-TIME-016].

    """
    a, b, c = _vec3(vector, "vector")
    return ((0.0, -c, b), (c, 0.0, -a), (-b, a, 0.0))


@_equation("EQ-MEAS-TIME-013")
@_scientific_method(
    "uncertis.rotation_to_quaternion",
    operation="measurement.frames.rotation_representation",
)
def rotation_to_quaternion(
    matrix: Sequence[Sequence[float]], tolerance: float = 1e-9
) -> Quaternion:
    """Return the unit quaternion of a proper rotation matrix.

    The largest of ``w^2, x^2, y^2, z^2`` is taken from the trace identities
    and the other components from the off-diagonal sums, which avoids a
    division by a small number. The sign is chosen so that ``w >= 0``.

    Args:
        matrix: A 3 x 3 matrix.
        tolerance: Largest accepted ``|R R^T - I|`` entry and ``|det R - 1|``.

    Returns:
        A unit quaternion ``q`` with ``to_matrix() = matrix``.

    Raises:
        ValueError: If the matrix is not a 3 x 3 proper rotation within the
            tolerance.

    References:
        [EQ-MEAS-TIME-013].

    """
    known_number(tolerance, "tolerance")
    m = tuple(tuple(require_finite_real(v, name="matrix") for v in r) for r in matrix)
    if len(m) != 3 or any(len(r) != 3 for r in m):
        raise ValueError("a 3 x 3 matrix is required")
    gram = matmul(m, transpose(m))
    if any(
        abs(gram[i][j] - (1.0 if i == j else 0.0)) > tolerance
        for i in range(3)
        for j in range(3)
    ):
        raise ValueError("matrix is not orthonormal")
    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    if abs(det - 1.0) > tolerance:
        raise ValueError(f"matrix is not a proper rotation: det = {det:.12g}")
    trace = m[0][0] + m[1][1] + m[2][2]
    diag = (trace, m[0][0], m[1][1], m[2][2])
    best = max(range(4), key=lambda i: diag[i])
    if best == 0:
        s = 2.0 * math.sqrt(1.0 + trace)
        q = (
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        )
    elif best == 1:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        q = (
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        )
    elif best == 2:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        q = (
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        )
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        q = (
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        )
    if q[0] < 0.0:
        q = (-q[0], -q[1], -q[2], -q[3])
    return Quaternion(*q).normalized()


class FrameGraph:
    """Labelled frame rotations composed along a path.

    Each added :class:`FrameRotation` is an edge and its inverse is stored as
    the reverse edge. A rotation between two frames that are already
    connected is a loop: it is accepted only when it equals the composition
    along the existing path within ``tolerance``, and then it adds nothing.

    Args:
        tolerance: Largest accepted entry of the difference between a new
            loop-closing rotation and the existing composition.

    Raises:
        ValueError: If the tolerance is not positive.

    References:
        [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

    """

    @_equation("EQ-MEAS-TIME-015")
    def __init__(self, tolerance: float = 1e-9) -> None:
        """Create an empty graph.

        Args:
            tolerance: Loop-closure tolerance on matrix entries.

        Raises:
            ValueError: If the tolerance is not positive.

        References:
            [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

        """
        self.tolerance = require_finite_real(tolerance, name="tolerance")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        self._edges: dict[str, dict[str, FrameRotation]] = {}

    @_equation("EQ-MEAS-TIME-015")
    def frames(self) -> tuple[str, ...]:
        """Return the frame labels in the order they were first seen.

        Returns:
            The labels.

        References:
            [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

        """
        return tuple(self._edges)

    @_equation("EQ-MEAS-TIME-015")
    def add(self, rotation: FrameRotation) -> bool:
        """Add a rotation and its inverse, or check that a loop closes.

        Args:
            rotation: Rotation ``source -> target``.

        Returns:
            True if an edge was stored, False if the frames were already
            connected and the rotation closed the loop.

        Raises:
            ValueError: If the frames are already connected and the
                rotation differs from the composition along the existing
                path by more than the tolerance.

        References:
            [EQ-MEAS-TIME-015].

        """
        a, b = rotation.source, rotation.target
        if a in self._edges and b in self._edges and self._path(a, b) is not None:
            existing = self.transform(a, b)
            gap = max(
                abs(p - q)
                for r1, r2 in zip(existing.matrix, rotation.matrix, strict=True)
                for p, q in zip(r1, r2, strict=True)
            )
            if gap > self.tolerance:
                raise ValueError(
                    f"the cycle through {a!r} and {b!r} does not close: the "
                    f"new rotation differs from the composed one by {gap:.3g}"
                )
            return False
        self._edges.setdefault(a, {})[b] = rotation
        self._edges.setdefault(b, {})[a] = rotation.inverse()
        return True

    @_equation("EQ-MEAS-TIME-015")
    def _path(self, source: str, target: str) -> list[str] | None:
        """Return the shortest list of frames from ``source`` to ``target``.

        Args:
            source: First frame.
            target: Last frame.

        Returns:
            The frames along the path, or None if they are not connected.

        References:
            [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

        """
        if source not in self._edges:
            return None
        parent: dict[str, str | None] = {source: None}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            if node == target:
                break
            for nxt in self._edges[node]:
                if nxt not in parent:
                    parent[nxt] = node
                    queue.append(nxt)
        if target not in parent:
            return None
        path = [target]
        while parent[path[-1]] is not None:
            previous = parent[path[-1]]
            assert previous is not None  # noqa: S101 - narrowed by the loop test
            path.append(previous)
        return path[::-1]

    @_equation("EQ-MEAS-TIME-015")
    def transform(self, source: str, target: str) -> FrameRotation:
        """Return the composed rotation ``source -> target``.

        Args:
            source: Frame the vector is in.
            target: Frame to rotate to.

        Returns:
            The product of the edge matrices along the shortest path,
            ``R_n ... R_2 R_1``.

        Raises:
            ValueError: If a frame is unknown, the frames are equal, or no
                chain of links connects them.

        References:
            [EQ-MEAS-TIME-015].

        """
        if source == target:
            raise ValueError("source and target frames must differ")
        for label in (source, target):
            if label not in self._edges:
                raise ValueError(f"unknown frame {label!r}")
        path = self._path(source, target)
        if path is None:
            raise ValueError(f"no chain of links connects {source!r} to {target!r}")
        matrix: Matrix | None = None
        for a, b in zip(path, path[1:], strict=False):
            step = self._edges[a][b].matrix
            matrix = step if matrix is None else matmul(step, matrix)
        assert matrix is not None  # noqa: S101 - path has at least one edge
        return FrameRotation(source, target, matrix)


@_equation("EQ-MEAS-TIME-016")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "Applies correlated uncertainty propagation after deriving local "
        "small-angle sensitivities."
    ),
)
@_scientific_method(
    "uncertis.rotate_with_attitude_uncertainty",
    operation="measurement.frames.attitude_uncertainty_propagation",
)
def rotate_with_attitude_uncertainty(
    quaternion: Quaternion,
    vector: FramedVector,
    attitude_covariance: Sequence[Sequence[float]],
    target_frame: str,
    *,
    error_in: str = "target",
) -> FramedVector:
    """Rotate a vector whose rotation has a small-angle error.

    The true rotation is ``exp([theta]x) R`` when the error angle ``theta``
    (radians, covariance ``S_theta``) is expressed in the target frame, and
    ``R exp([theta]x)`` when it is expressed in the source frame. To first
    order, with ``y = R x`` and independent ``theta`` and ``x``:

    - target frame: ``S_y = [y]x S_theta [y]x^T + R S_x R^T``;
    - source frame: ``S_y = R ([x]x S_theta [x]x^T + S_x) R^T``.

    The result is accurate while the angle standard deviations are small
    (the neglected terms are of second order in them).

    Args:
        quaternion: The estimated rotation, a unit quaternion.
        vector: Three-component vector in the source frame, with an
            optional covariance.
        attitude_covariance: Symmetric 3 x 3 covariance of ``theta``.
        target_frame: Label of the frame of the result.
        error_in: ``"target"`` or ``"source"``, the frame of ``theta``.

    Returns:
        The rotated vector in ``target_frame`` with the propagated
        covariance.

    Raises:
        ValueError: If the vector is not three-dimensional, the attitude
            covariance is not a symmetric 3 x 3 matrix with a non-negative
            diagonal, or ``error_in`` is not recognised.

    References:
        [EQ-MEAS-TIME-016], [REF-JCGM-100-2008].

    """
    if error_in not in ("target", "source"):
        raise ValueError("error_in must be 'target' or 'source'")
    if len(vector.values) != 3:
        raise ValueError("a three-dimensional vector is required")
    s_theta = tuple(
        tuple(require_finite_real(v, name="attitude_covariance") for v in row)
        for row in attitude_covariance
    )
    if len(s_theta) != 3 or any(len(row) != 3 for row in s_theta):
        raise ValueError("attitude_covariance must be 3 x 3")
    scale = max(abs(v) for row in s_theta for v in row) or 1.0
    for i in range(3):
        if s_theta[i][i] < 0.0:
            raise ValueError("attitude covariance has a negative variance")
        for j in range(i):
            if abs(s_theta[i][j] - s_theta[j][i]) > 1e-12 * scale:
                raise ValueError("attitude covariance must be symmetric")
    rot = quaternion.to_matrix()
    y = quaternion.rotate(vector.values)
    s_x = vector.covariance
    if error_in == "target":
        j_theta = skew(y)
        cov = matmul(matmul(j_theta, s_theta), transpose(j_theta))
        if s_x is not None:
            cov = _add(cov, matmul(matmul(rot, s_x), transpose(rot)))
    else:
        j_theta = skew(vector.values)
        inner = matmul(matmul(j_theta, s_theta), transpose(j_theta))
        if s_x is not None:
            inner = _add(inner, s_x)
        cov = matmul(matmul(rot, inner), transpose(rot))
    return FramedVector(y, target_frame, vector.unit, _symmetrise(cov))


@_equation("EQ-MEAS-TIME-016")
def _add(a: Matrix, b: Sequence[Sequence[float]]) -> Matrix:
    """Return the entrywise sum of two matrices.

    Args:
        a: First matrix.
        b: Second matrix of the same shape.

    Returns:
        ``a + b``.

    References:
        [EQ-MEAS-TIME-016]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(p + q for p, q in zip(r1, r2, strict=True))
        for r1, r2 in zip(a, b, strict=True)
    )


@_equation("EQ-MEAS-TIME-016")
def _symmetrise(a: Matrix) -> Matrix:
    """Return ``(a + a^T) / 2`` to remove rounding asymmetry.

    Args:
        a: Square matrix.

    Returns:
        The symmetric part.

    References:
        [EQ-MEAS-TIME-016]. No mathematical equation is evaluated.

    """
    n = len(a)
    return tuple(tuple(0.5 * (a[i][j] + a[j][i]) for j in range(n)) for i in range(n))
