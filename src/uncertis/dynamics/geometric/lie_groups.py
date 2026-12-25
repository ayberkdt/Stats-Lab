"""Integration on matrix groups: rotations, rigid bodies, linear flows.

The solution of ``Y' = A(t, Y) Y`` stays in a matrix group when ``A`` lies in its
Lie algebra: rotations remain rotations, volume and symplectic form are kept. A
Runge-Kutta method adds matrices and leaves the group. The methods here multiply
by exponentials instead ([EQ-GEO-LIE-001]). For a linear equation ``Y' = A(t) Y``
the exponent is the Magnus series ([EQ-GEO-MAG-001]). A free or driven rigid body
is a composition of rotations about its principal axes, which keeps the angular
momentum in space exactly ([EQ-GEO-LIE-002]).

Main entry points:
    ``rotation_exponential``, ``rotation_logarithm``: rotations and rotation
        vectors.
    ``integrate_on_group``: Runge-Kutta-Munthe-Kaas method of order four.
    ``magnus_propagator``: linear equations, order four or six.
    ``RigidBody``: attitude and body angular momentum.

Assumptions:
    ``A`` lies in the Lie algebra of the group in question. It is not checked.

Common pitfalls:
    - ``Y' = A Y`` multiplies from the left. For body rates of a rotation from the
      body to space, ``R' = R W``, integrate the transpose or use ``RigidBody``.
    - The Magnus series converges for steps with ``int |A| dt < pi``.

References:
    [EQ-GEO-LIE-001], [EQ-GEO-LIE-002], [EQ-GEO-MAG-001],
    [REF-ISERLES-ETAL-2000], [REF-BLANES-ETAL-2009],
    [REF-HAIRER-LUBICH-WANNER-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.geometric.hamiltonian import SYMPLECTIC_METHODS
from uncertis.numerics.linalg import matrix_exponential

__all__ = [
    "RigidBody",
    "RigidBodyTrajectory",
    "integrate_on_group",
    "magnus_propagator",
    "rotation_exponential",
    "rotation_logarithm",
]

Matrix = tuple[tuple[float, ...], ...]
Rows = Sequence[Sequence[float]]
Generator = Callable[[float, Matrix], Rows]

_CYCLES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


@_source("REF-ISERLES-ETAL-2000", where=None, relation="background")
def _product(a: Rows, b: Rows) -> Matrix:
    """Return the product of two matrices.

    References:
        [REF-ISERLES-ETAL-2000]. No mathematical equation is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return tuple(tuple(sum(map(mul, row, c)) for c in columns) for row in a)


@_source("REF-ISERLES-ETAL-2000", where=None, relation="background")
def _blend(*parts: tuple[float, Rows]) -> Matrix:
    """Return a linear combination of matrices.

    References:
        [REF-ISERLES-ETAL-2000]. No mathematical equation is evaluated.

    """
    factors = [f for f, _ in parts]
    return tuple(
        tuple(
            sum(map(mul, factors, entries)) for entries in zip(*rows, strict=True)
        )
        for rows in zip(*(m for _, m in parts), strict=True)
    )


@_source("REF-ISERLES-ETAL-2000", where=None, relation="background")
def _exponential(matrix: Rows) -> Matrix:
    """Return the matrix exponential in floating point.

    References:
        [REF-ISERLES-ETAL-2000]. No equation of its own is evaluated.

    """
    return cast(Matrix, matrix_exponential(matrix))


@_equation("EQ-GEO-LIE-001")
def _commutator(a: Rows, b: Rows) -> Matrix:
    """Return ``a b - b a``.

    References:
        [EQ-GEO-LIE-001]. Two products are formed.

    """
    return _blend((1.0, _product(a, b)), (-1.0, _product(b, a)))


@_equation("EQ-GEO-LIE-002")
@_source("REF-ISERLES-ETAL-2000", where=None, relation="background")
def rotation_exponential(vector: Sequence[float]) -> Matrix:
    """Return the rotation about a vector by its length in radians.

    The formula of Rodrigues is used with series for small angles.

    Args:
        vector: Rotation vector with three components.

    Equation:
        [EQ-GEO-LIE-002].

    References:
        [EQ-GEO-LIE-002], [REF-ISERLES-ETAL-2000].

    """
    x, y, z = (float(v) for v in vector)
    finite_entries((x, y, z), "vector")
    square = x * x + y * y + z * z
    angle = math.sqrt(square)
    if angle < 1e-2:
        a = 1.0 - square / 6.0 * (1.0 - square / 20.0 * (1.0 - square / 42.0))
        b = 0.5 - square / 24.0 * (1.0 - square / 30.0 * (1.0 - square / 56.0))
    else:
        a = math.sin(angle) / angle
        b = 2.0 * (math.sin(0.5 * angle) / angle) ** 2
    return (
        (1.0 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y),
        (b * x * y + a * z, 1.0 - b * (x * x + z * z), b * y * z - a * x),
        (b * x * z - a * y, b * y * z + a * x, 1.0 - b * (x * x + y * y)),
    )


@_equation("EQ-GEO-LIE-002")
def _is_rotation(r: Rows) -> bool:
    """Return whether a matrix is a rotation up to ``1e-6``.

    Every row of a rotation is the cross product of the two others. This also holds for
    the zero matrix, so the length of one row is checked as well.

    References:
        [EQ-GEO-LIE-002]. No other equation is evaluated.

    """
    if len(r) != 3 or any(len(row) != 3 for row in r):
        return False
    if not abs(math.hypot(*r[0]) - 1.0) <= 1e-6:
        return False
    return all(
        abs(r[i][j] - (r[k][m] * r[n][q] - r[k][q] * r[n][m])) <= 1e-6
        for i, k, n in _CYCLES
        for j, m, q in _CYCLES
    )


@_equation("EQ-GEO-LIE-002")
@_source("REF-ISERLES-ETAL-2000", where=None, relation="background")
def rotation_logarithm(rotation: Rows) -> tuple[float, float, float]:
    """Return the rotation vector of a rotation matrix.

    The result has a length of at most ``pi``. Near ``pi`` the axis is taken from
    the symmetric part of the matrix, where it is well determined.

    Args:
        rotation: An orthogonal 3 x 3 matrix with determinant one.

    Raises:
        ValueError: If the matrix differs from a rotation by more than ``1e-6``.

    Equation:
        [EQ-GEO-LIE-002].

    References:
        [EQ-GEO-LIE-002], [REF-ISERLES-ETAL-2000].

    """
    r = rotation
    if not _is_rotation(r):
        raise ValueError("the matrix is not a rotation")
    axis = [
        0.5 * (r[2][1] - r[1][2]),
        0.5 * (r[0][2] - r[2][0]),
        0.5 * (r[1][0] - r[0][1]),
    ]
    sine = math.sqrt(math.fsum(v * v for v in axis))
    cosine = 0.5 * (r[0][0] + r[1][1] + r[2][2] - 1.0)
    angle = math.atan2(sine, cosine)
    if angle < 1e-8:
        return (axis[0], axis[1], axis[2])
    if math.pi - angle > 1e-3:
        factor = angle / sine
        return (factor * axis[0], factor * axis[1], factor * axis[2])
    # (R + R')/2 = cos I + (1 - cos) a a'; the largest diagonal entry gives a.
    k = max(range(3), key=lambda i: r[i][i])
    column = [
        0.5 * (r[i][k] + r[k][i]) - (cosine if i == k else 0.0) for i in range(3)
    ]
    size = math.sqrt(math.fsum(v * v for v in column))
    direction = [v / size for v in column]
    if math.fsum(map(mul, direction, axis)) < 0.0:
        direction = [-v for v in direction]
    return (angle * direction[0], angle * direction[1], angle * direction[2])


@_equation("EQ-GEO-LIE-001")
@_source("REF-ISERLES-ETAL-2000", where=None, relation="background")
def integrate_on_group(
    generator: Generator,
    initial: Rows,
    *,
    step: float,
    count: int,
    start: float = 0.0,
    every: int = 1,
) -> tuple[tuple[float, ...], tuple[Matrix, ...]]:
    """Integrate ``Y' = A(t, Y) Y`` with a method of order four on the group.

    Args:
        generator: ``A(t, Y)``, a matrix of the Lie algebra.
        initial: The matrix ``Y`` at the start.
        step: The constant step.
        count: Number of steps.
        start: Initial time.
        every: Record every so many steps.

    Returns:
        The times and the matrices of the records.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-GEO-LIE-001].

    References:
        [EQ-GEO-LIE-001], [REF-ISERLES-ETAL-2000].

    """
    if step == 0.0 or not math.isfinite(step):
        raise ValueError("step must be finite and not zero")
    y: Matrix = tuple(tuple(float(v) for v in row) for row in initial)
    finite_entries(y, "initial")
    gap = integer_at_least(every, "every")
    times, values = [start], [y]
    for k in range(1, integer_at_least(count, "count") + 1):
        t = start + (k - 1) * step
        k1 = _blend((step, generator(t, y)))
        at = _product(_exponential(_blend((0.5, k1))), y)
        k2 = _blend((step, generator(t + 0.5 * step, at)))
        inner = _blend((0.5, k2), (-0.125, _commutator(k1, k2)))
        at = _product(_exponential(inner), y)
        k3 = _blend((step, generator(t + 0.5 * step, at)))
        at = _product(_exponential(k3), y)
        k4 = _blend((step, generator(t + step, at)))
        sixth = 1.0 / 6.0
        exponent = _blend(
            (sixth, k1),
            (2.0 * sixth, k2),
            (2.0 * sixth, k3),
            (sixth, k4),
            (-0.5 * sixth, _commutator(k1, k4)),
        )
        y = _product(_exponential(exponent), y)
        if k % gap == 0:
            times.append(start + k * step)
            values.append(y)
    if not all(math.isfinite(v) for row in y for v in row):
        raise ArithmeticError("the generator was not finite on the way")
    return tuple(times), tuple(values)


@_equation("EQ-GEO-MAG-001")
@_source("REF-BLANES-ETAL-2009", where=None, relation="background")
def magnus_propagator(
    matrix: Callable[[float], Rows],
    start: float,
    stop: float,
    *,
    steps: int,
    order: int = 6,
) -> Matrix:
    """Return ``Y(stop)`` of the linear equation ``Y' = A(t) Y``, ``Y(start) = I``.

    Args:
        matrix: ``A(t)``.
        start: Initial time.
        stop: Final time.
        steps: Number of steps.
        order: Four or six.

    Returns:
        The propagator.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-GEO-MAG-001].

    References:
        [EQ-GEO-MAG-001], [REF-BLANES-ETAL-2009].

    """
    if order not in (4, 6):
        raise ValueError("order must be 4 or 6")
    count = integer_at_least(steps, "steps")
    h = (stop - start) / count
    total: Matrix | None = None
    root = math.sqrt(15.0)
    for k in range(count):
        middle = start + (k + 0.5) * h
        if order == 4:
            away = math.sqrt(3.0) / 6.0 * h
            a, b = matrix(middle - away), matrix(middle + away)
            exponent = _blend(
                (0.5 * h, a),
                (0.5 * h, b),
                (-math.sqrt(3.0) / 12.0 * h * h, _commutator(a, b)),
            )
        else:
            away = root / 10.0 * h
            a1, a2, a3 = matrix(middle - away), matrix(middle), matrix(middle + away)
            first = _blend((h, a2))
            second = _blend((root / 3.0 * h, a3), (-root / 3.0 * h, a1))
            third = _blend(
                (10.0 / 3.0 * h, a3), (-20.0 / 3.0 * h, a2), (10.0 / 3.0 * h, a1)
            )
            c1 = _commutator(first, second)
            c2 = _blend(
                (-1.0 / 60.0, _commutator(first, _blend((2.0, third), (1.0, c1))))
            )
            left = _blend((-20.0, first), (-1.0, third), (1.0, c1))
            exponent = _blend(
                (1.0, first),
                (1.0 / 12.0, third),
                (1.0 / 240.0, _commutator(left, _blend((1.0, second), (1.0, c2)))),
            )
        factor = _exponential(exponent)
        total = factor if total is None else _product(factor, total)
    return total if total is not None else ()


@dataclass(frozen=True, slots=True)
class RigidBodyTrajectory:
    """Attitude and angular momentum of a rigid body at the grid times.

    Attributes:
        times: The times of the records.
        attitudes: Rotations from the body to space.
        momenta: Angular momenta in the body frame.
        energies: Kinetic energies.

    References:
        [EQ-GEO-LIE-002], [REF-HAIRER-LUBICH-WANNER-2006].

    """

    times: tuple[float, ...]
    attitudes: tuple[Matrix, ...]
    momenta: tuple[tuple[float, ...], ...]
    energies: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RigidBody:
    """A rigid body with principal moments of inertia.

    Attributes:
        inertia: The three principal moments.

    References:
        [EQ-GEO-LIE-002], [REF-HAIRER-LUBICH-WANNER-2006].

    """

    inertia: tuple[float, float, float]

    @_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
    def __post_init__(self) -> None:
        """Check the moments.

        Raises:
            ValueError: If a moment is not positive or exceeds the sum of the
                other two, which no mass distribution allows.

        References:
            [REF-HAIRER-LUBICH-WANNER-2006]. No equation is evaluated.

        """
        values = [positive_real(v, "inertia") for v in self.inertia]
        if 2.0 * max(values) > sum(values) * (1.0 + 1e-12):
            raise ValueError("a moment of inertia exceeds the sum of the other two")

    @_equation("EQ-GEO-LIE-002")
    @_source(
        "REF-HAIRER-LUBICH-WANNER-2006", where="Section VII.5", relation="background"
    )
    def integrate(
        self,
        attitude: Rows,
        momentum: Sequence[float],
        *,
        step: float,
        count: int,
        torque: Callable[[float, Matrix], Sequence[float]] | None = None,
        method: str = "suzuki4",
        every: int = 1,
    ) -> RigidBodyTrajectory:
        """Integrate the attitude by rotations about the principal axes.

        The kinetic energy is a sum of three terms whose flows are rotations
        with constant rates. Their symmetric composition keeps the size of the
        angular momentum and, without a torque, its direction in space to
        rounding; the energy error is bounded.

        Args:
            attitude: Rotation from the body to space.
            momentum: Angular momentum in the body frame.
            step: The constant step.
            count: Number of steps.
            torque: Torque in the body frame as a function of time and attitude.
            method: One of ``SYMPLECTIC_METHODS``.
            every: Record every so many steps.

        Returns:
            The recorded motion.

        Raises:
            ValueError: If an argument is out of range.

        Equation:
            [EQ-GEO-LIE-002].

        References:
            [EQ-GEO-LIE-002], [REF-HAIRER-LUBICH-WANNER-2006, Section VII.5].

        """
        if method not in SYMPLECTIC_METHODS:
            raise ValueError(f"method must be one of {sorted(SYMPLECTIC_METHODS)}")
        if step == 0.0 or not math.isfinite(step):
            raise ValueError("step must be finite and not zero")
        weights = SYMPLECTIC_METHODS[method][1]
        r: Matrix = tuple(tuple(float(v) for v in row) for row in attitude)
        m = [float(v) for v in momentum]
        gap = integer_at_least(every, "every")
        times, attitudes, momenta = [0.0], [r], [tuple(m)]
        time = 0.0
        for k in range(1, integer_at_least(count, "count") + 1):
            inside = time
            for w in weights:
                h = w * step
                if torque is not None:
                    m = [
                        a + 0.5 * h * b
                        for a, b in zip(m, torque(inside, r), strict=True)
                    ]
                for axis, part in ((0, 0.5), (1, 0.5), (2, 1.0), (1, 0.5), (0, 0.5)):
                    r, m = self._turn(r, m, axis, part * h)
                inside += h
                if torque is not None:
                    m = [
                        a + 0.5 * h * b
                        for a, b in zip(m, torque(inside, r), strict=True)
                    ]
            time = k * step
            if k % gap == 0:
                times.append(time)
                attitudes.append(r)
                momenta.append(tuple(m))
        return RigidBodyTrajectory(
            tuple(times),
            tuple(attitudes),
            tuple(momenta),
            tuple(self.energy(v) for v in momenta),
        )

    @_equation("EQ-GEO-LIE-002")
    def energy(self, momentum: Sequence[float]) -> float:
        """Return the kinetic energy of a body angular momentum.

        References:
            [EQ-GEO-LIE-002]. ``sum m_i^2 / (2 I_i)`` is evaluated.

        """
        return math.fsum(
            0.5 * v * v / i for v, i in zip(momentum, self.inertia, strict=True)
        )

    @_equation("EQ-GEO-LIE-002")
    def _turn(
        self, r: Matrix, m: list[float], axis: int, h: float
    ) -> tuple[Matrix, list[float]]:
        """Return attitude and momentum after the flow of one energy term.

        References:
            [EQ-GEO-LIE-002]. A rotation about one axis is applied to both.

        """
        angle = h * m[axis] / self.inertia[axis]
        c, s = math.cos(angle), math.sin(angle)
        i, j = (axis + 1) % 3, (axis + 2) % 3
        # The body turns by the angle, the momentum in the body turns back.
        fresh = list(m)
        fresh[i], fresh[j] = c * m[i] + s * m[j], c * m[j] - s * m[i]
        rows = []
        for row in r:
            line = list(row)
            line[i], line[j] = c * row[i] + s * row[j], c * row[j] - s * row[i]
            rows.append(tuple(line))
        return tuple(rows), fresh
