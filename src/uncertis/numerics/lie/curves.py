"""Smooth curves on Lie groups with exact velocities and accelerations.

A spline of rotations or poses cannot add its control points. It multiplies them: the
curve is ``X_0 exp(b_1 d_1) exp(b_2 d_2) ...`` with the steps ``d_j`` from one control
element to the next one and with weights ``b_j(t)`` that go smoothly from zero to one
([EQ-LIE-CURVE-001]). The velocity and the acceleration in the body frame follow from a
short recursion without differences ([EQ-LIE-CURVE-002]). They are what gyroscopes and
accelerometers measure.

A curve that has to pass through measured elements is built from cubic polynomials in
the Lie algebra between neighbours. Their velocities are chosen so that the acceleration
has no jumps ([EQ-LIE-CURVE-003]).

Main entry points:
    ``interpolate``: the motion with constant velocity between two elements.
    ``GroupSpline``: a spline with given control elements.
    ``interpolating_spline``: the smooth curve through given elements.
    ``HermiteSpline``: a curve through given elements with given velocities.

Assumptions:
    Neighbouring elements differ by less than a half turn.

Common pitfalls:
    - A ``GroupSpline`` does not pass through its control elements. Use
      :func:`interpolating_spline` for that.
    - Between two poses the constant velocity gives a screw motion. The origin of the
      body then moves on a helix, not on a straight line.

References:
    [EQ-LIE-CURVE-001], [EQ-LIE-CURVE-002], [EQ-LIE-CURVE-003],
    [REF-SOMMER-ETAL-2020], [REF-KIM-KIM-SHIN-1995], [REF-KANG-PARK-1999].

"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, largest_error, positive_real
from uncertis.numerics import Dual
from uncertis.numerics.lie.groups import GroupElement, LieGroup
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    add,
    identity,
    lu_solve,
    matmul,
    scale_matrix,
    transpose,
)

__all__ = [
    "CurvePoint",
    "GroupSpline",
    "HermiteSpline",
    "interpolate",
    "interpolating_spline",
]


@dataclass(frozen=True)
class CurvePoint:
    """A curve at one time.

    Args:
        element: The position and orientation.
        velocity: The vector ``w`` with ``X' = X w``, as seen from the body.
        acceleration: The derivative of this vector.

    References:
        [EQ-LIE-CURVE-002], [REF-SOMMER-ETAL-2020].

    """

    element: GroupElement
    velocity: tuple[Any, ...]
    acceleration: tuple[Any, ...]


@_equation("EQ-LIE-CURVE-001")
@_source("REF-SOMMER-ETAL-2020", where=None, relation="background")
def interpolate(start: GroupElement, end: GroupElement, share: Any) -> GroupElement:
    """Return the element that is reached after a share of a constant motion.

    Args:
        start: Element at the share zero.
        end: Element at the share one.
        share: Any number; outside of ``[0, 1]`` the motion goes on.

    Raises:
        CutLocusError: If the elements differ by a half turn.

    References:
        [EQ-LIE-CURVE-001], [REF-SOMMER-ETAL-2020].

    """
    return start.plus(tuple(share * v for v in end.minus(start)))


@dataclass(frozen=True)
class GroupSpline:
    """A spline on a Lie group.

    Args:
        knots: Times that do not decrease, ``len(controls) + degree + 1`` of them.
        controls: The control elements.
        degree: Degree of the weights. The derivative of the order ``degree - 1`` is
            continuous where knots are different.

    Raises:
        ValueError: If the numbers do not fit.

    References:
        [EQ-LIE-CURVE-001], [EQ-LIE-CURVE-002], [REF-SOMMER-ETAL-2020].

    """

    knots: tuple[float, ...]
    controls: tuple[GroupElement, ...]
    degree: int = 3

    @_equation("EQ-LIE-CURVE-001")
    def __post_init__(self) -> None:
        """Check the knots.

        References:
            [EQ-LIE-CURVE-001]. No equation is evaluated.

        """
        object.__setattr__(self, "knots", tuple(float(t) for t in self.knots))
        object.__setattr__(self, "controls", tuple(self.controls))
        if self.degree < 1:
            raise ValueError("the degree must be at least one")
        if len(self.controls) <= self.degree:
            raise ValueError("a spline needs more control elements than its degree")
        if len(self.knots) != len(self.controls) + self.degree + 1:
            raise ValueError("the number of knots must be controls + degree + 1")
        if not all(map(math.isfinite, self.knots)):
            raise ValueError("the knots must be finite")
        if any(b < a for a, b in itertools.pairwise(self.knots)):
            raise ValueError("the knots must not decrease")
        if not self.start < self.end:
            raise ValueError("the spline has no length")
        if any(c.group != self.group for c in self.controls):
            raise ValueError("the control elements belong to different groups")

    @property
    @_equation("EQ-LIE-CURVE-001")
    def group(self) -> LieGroup:
        """Return the group of the control elements.

        References:
            [EQ-LIE-CURVE-001]. No equation is evaluated.

        """
        return self.controls[0].group

    @property
    @_equation("EQ-LIE-CURVE-001")
    def start(self) -> float:
        """Return the first time of the curve.

        References:
            [EQ-LIE-CURVE-001]. No equation is evaluated.

        """
        return self.knots[self.degree]

    @property
    @_equation("EQ-LIE-CURVE-001")
    def end(self) -> float:
        """Return the last time of the curve.

        References:
            [EQ-LIE-CURVE-001]. No equation is evaluated.

        """
        return self.knots[len(self.controls)]

    @cached_property
    @_equation("EQ-LIE-CURVE-001")
    def _steps(self) -> tuple[tuple[Any, ...], ...]:
        """Return the vectors from each control element to the next one.

        References:
            [EQ-LIE-CURVE-001]. No other equation is evaluated.

        """
        return tuple(b.minus(a) for a, b in itertools.pairwise(self.controls))

    @_equation("EQ-LIE-CURVE-001")
    @_equation("EQ-LIE-CURVE-002")
    @_source("REF-SOMMER-ETAL-2020", where=None, relation="background")
    def at(self, time: float) -> CurvePoint:
        """Return the element, the velocity and the acceleration at one time.

        Raises:
            ValueError: If the time is outside of the curve.

        References:
            [EQ-LIE-CURVE-001], [EQ-LIE-CURVE-002], [REF-SOMMER-ETAL-2020].

        """
        if not self.start <= time <= self.end:
            raise ValueError(f"the curve goes from {self.start} to {self.end}")
        k = self.degree
        span = bisect.bisect_right(self.knots, time, k, len(self.controls)) - 1
        weights = _cumulative(self.knots, span, k, time)
        group = self.group
        element = self.controls[span - k]
        velocity: tuple[Any, ...] = (0.0,) * group.dimension
        acceleration = velocity
        for j, (share, slope, curvature) in enumerate(weights, start=span - k):
            step = self._steps[j]
            factor = group.exp(tuple(share * v for v in step))
            back = factor.inverse().adjoint()
            velocity = _plus(_times(back, velocity), slope, step)
            turned = _times(back, acceleration)
            coupling = group.bracket(velocity, step)
            acceleration = tuple(
                a + slope * c + curvature * d
                for a, c, d in zip(turned, coupling, step, strict=True)
            )
            element = element @ factor
        return CurvePoint(element, velocity, acceleration)

    @_equation("EQ-LIE-CURVE-001")
    def __call__(self, time: float) -> GroupElement:
        """Return the element at one time.

        References:
            [EQ-LIE-CURVE-001]. No other equation is evaluated.

        """
        return self.at(time).element


@dataclass(frozen=True)
class HermiteSpline:
    """A curve through group elements with given velocities.

    Between two elements the curve is ``X_i exp(p(t))`` with a cubic polynomial ``p``.
    The velocity is continuous. The acceleration is continuous if the velocities come
    from :func:`interpolating_spline`.

    Args:
        times: Increasing times.
        elements: One element for each time.
        velocities: One body velocity for each time.

    Raises:
        ValueError: If the numbers do not fit.
        CutLocusError: If two neighbouring elements differ by a half turn.

    References:
        [EQ-LIE-CURVE-003], [REF-KANG-PARK-1999].

    """

    times: tuple[float, ...]
    elements: tuple[GroupElement, ...]
    velocities: tuple[tuple[Any, ...], ...]

    @_equation("EQ-LIE-CURVE-003")
    def __post_init__(self) -> None:
        """Check the numbers.

        References:
            [EQ-LIE-CURVE-003]. No equation is evaluated.

        """
        object.__setattr__(self, "times", tuple(float(t) for t in self.times))
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "velocities", tuple(map(tuple, self.velocities)))
        _check_path(self.times, self.elements)
        n = self.elements[0].group.dimension
        if len(self.velocities) != len(self.times) or any(
            len(v) != n for v in self.velocities
        ):
            raise ValueError("one velocity is needed for each element")
        finite_entries(self.velocities, "the velocities")
        for a, b in itertools.pairwise(self.elements):
            b.minus(a)

    @_equation("EQ-LIE-CURVE-003")
    @_source("REF-KANG-PARK-1999", where=None, relation="background")
    def at(self, time: float) -> CurvePoint:
        """Return the element, the velocity and the acceleration at one time.

        Raises:
            ValueError: If the time is outside of the curve.

        References:
            [EQ-LIE-CURVE-003], [REF-KANG-PARK-1999].

        """
        if not self.times[0] <= time <= self.times[-1]:
            raise ValueError(f"the curve goes from {self.times[0]} to {self.times[-1]}")
        i = min(bisect.bisect_right(self.times, time), len(self.times) - 1) - 1
        start, end = self.elements[i], self.elements[i + 1]
        group = start.group
        h = self.times[i + 1] - self.times[i]
        x = (time - self.times[i]) / h
        step = end.minus(start)
        first = self.velocities[i]
        last = _times(group.inverse_right_jacobian(step), self.velocities[i + 1])
        # Cubic with the values 0 and step and the slopes first and last.
        weights = (
            (x * x * (3.0 - 2.0 * x), x * (1.0 - x) ** 2 * h, x * x * (x - 1.0) * h),
            (6.0 * x * (1.0 - x) / h, (1.0 - x) * (1.0 - 3.0 * x), x * (3.0 * x - 2.0)),
            ((6.0 - 12.0 * x) / h**2, (6.0 * x - 4.0) / h, (6.0 * x - 2.0) / h),
        )
        place, slope, curvature = (
            tuple(
                p * d + q * u + r * w for d, u, w in zip(step, first, last, strict=True)
            )
            for p, q, r in weights
        )
        # The velocity is J_r(p) p'; its derivative comes from dual numbers.
        moving = group.right_jacobian(
            [Dual(a, (b,)) for a, b in zip(place, slope, strict=True)]
        )
        rate = _times(
            moving, [Dual(a, (b,)) for a, b in zip(slope, curvature, strict=True)]
        )
        return CurvePoint(
            start.plus(place),
            tuple(r.value for r in rate),
            tuple(r.tangent[0] for r in rate),
        )

    @_equation("EQ-LIE-CURVE-003")
    def __call__(self, time: float) -> GroupElement:
        """Return the element at one time.

        References:
            [EQ-LIE-CURVE-003]. No other equation is evaluated.

        """
        return self.at(time).element


@_equation("EQ-LIE-CURVE-003")
@_source("REF-KANG-PARK-1999", where=None, relation="background")
def interpolating_spline(
    times: Sequence[float],
    elements: Sequence[GroupElement],
    *,
    start_velocity: Sequence[float] | None = None,
    end_velocity: Sequence[float] | None = None,
    tolerance: float = 1e-12,
    max_iterations: int = 50,
) -> HermiteSpline:
    """Return the curve through elements whose velocity and acceleration are continuous.

    The velocities solve equations with three neighbours each, which are linear except
    for one square. In a vector space the result is the usual cubic spline.

    Args:
        times: At least two increasing times.
        elements: One element for each time.
        start_velocity: Body velocity at the start. Without it the acceleration is zero
            there.
        end_velocity: Body velocity at the end, in the same way.
        tolerance: Largest last change of a velocity relative to the largest velocity.
        max_iterations: Largest number of steps of Newton's method.

    Raises:
        ValueError: If the numbers do not fit.
        CutLocusError: If two neighbouring elements differ by a half turn.
        ArithmeticError: If the velocities were not found. Give more elements then.

    References:
        [EQ-LIE-CURVE-003], [REF-KANG-PARK-1999].

    """
    _check_path(tuple(times), tuple(elements))
    group = elements[0].group
    n, count = group.dimension, len(times)
    unit = identity(n)
    parts = [
        _Piece.between(a, b, t - s)
        for a, b, s, t in zip(
            elements[:-1], elements[1:], times[:-1], times[1:], strict=True
        )
    ]
    fixed = {0: start_velocity, count - 1: end_velocity}
    velocities: list[Sequence[float]] = [(0.0,) * n for _ in range(count)]
    positive_real(tolerance, "tolerance")
    for i, given in fixed.items():
        if given is not None:
            if len(given) != n:
                raise ValueError(f"a velocity has {n} numbers")
            finite_entries(given, "a velocity")
            velocities[i] = tuple(given)
    rows: list[tuple[Matrix | None, Matrix, Matrix | None, Vector]]
    for _ in range(max_iterations):
        rows = []
        for i in range(count):
            if fixed.get(i) is not None:
                rows.append((None, unit, None, (0.0,) * n))
                continue
            left: Matrix | None = None
            right: Matrix | None = None
            middle = scale_matrix(unit, 0.0)
            rest: Vector = (0.0,) * n
            here = velocities[i]
            if i > 0:
                p = parts[i - 1]
                left = scale_matrix(p.jacobian, 2.0 / p.length)
                bend, turn = p.bent(here)
                middle = add(add(middle, scale_matrix(unit, 4.0 / p.length)), turn)
                known = _times(left, velocities[i - 1])
                rest = tuple(
                    r + 6.0 * d / p.length**2 - k - 4.0 * v / p.length - b
                    for r, d, k, v, b in zip(
                        rest, p.step, known, here, bend, strict=True
                    )
                )
            if i < count - 1:
                p = parts[i]
                right = scale_matrix(p.inverse, 2.0 / p.length)
                middle = add(middle, scale_matrix(unit, 4.0 / p.length))
                known = _times(right, velocities[i + 1])
                rest = tuple(
                    r + 6.0 * d / p.length**2 - k - 4.0 * v / p.length
                    for r, d, k, v in zip(rest, p.step, known, here, strict=True)
                )
            rows.append((left, middle, right, rest))
        moves = _three_diagonals(rows)
        velocities = [
            tuple(a + b for a, b in zip(v, m, strict=True))
            for v, m in zip(velocities, moves, strict=True)
        ]
        size = max(max(map(abs, v)) for v in velocities)
        change = largest_error(v for m in moves for v in m)
        if not math.isfinite(change):
            break
        if change <= tolerance * size:
            return HermiteSpline(
                tuple(times), tuple(elements), tuple(map(tuple, velocities))
            )
    raise ArithmeticError("the velocities of the spline were not found")


@dataclass(frozen=True)
class _Piece:
    """What the equations need from the step between two elements.

    References:
        [EQ-LIE-CURVE-003]. No other equation is evaluated.

    """

    step: Vector
    length: float
    jacobian: Matrix
    inverse: Matrix
    slopes: tuple[Matrix, ...]

    @classmethod
    @_equation("EQ-LIE-CURVE-003")
    def between(cls, start: GroupElement, end: GroupElement, length: float) -> _Piece:
        """Return the numbers for two neighbouring elements.

        References:
            [EQ-LIE-CURVE-003]. No other equation is evaluated.

        """
        group = start.group
        step = end.minus(start)
        n = group.dimension
        moving = group.right_jacobian(
            [Dual(v, row) for v, row in zip(step, identity(n), strict=True)]
        )
        slopes = [
            tuple(
                tuple(float(v.tangent[k]) if isinstance(v, Dual) else 0.0 for v in row)
                for row in moving
            )
            for k in range(n)
        ]
        return cls(
            step,
            length,
            group.right_jacobian(step),
            group.inverse_right_jacobian(step),
            tuple(slopes),
        )

    @_equation("EQ-LIE-CURVE-003")
    def bent(self, velocity: Sequence[float]) -> tuple[Vector, Matrix]:
        """Return the part of the acceleration that is a square, with its derivative.

        References:
            [EQ-LIE-CURVE-003]. No other equation is evaluated.

        """
        u = _times(self.inverse, velocity)
        n = len(u)
        # columns[k] = T_k u, and total = sum_k u_k T_k.
        columns = [_times(slope, u) for slope in self.slopes]
        total = [
            [
                sum(w * slope[i][j] for w, slope in zip(u, self.slopes, strict=True))
                for j in range(n)
            ]
            for i in range(n)
        ]
        value = _times(total, u)
        both = tuple(
            tuple(columns[k][i] + total[i][k] for k in range(n)) for i in range(n)
        )
        return value, matmul(both, self.inverse)


@_equation("EQ-LIE-CURVE-003")
def _check_path(times: Sequence[float], elements: Sequence[GroupElement]) -> None:
    """Check times and elements of a curve.

    References:
        [EQ-LIE-CURVE-003]. No equation is evaluated.

    """
    if len(times) < 2 or len(elements) != len(times):
        raise ValueError("at least two times with one element each are needed")
    if any(not b > a for a, b in itertools.pairwise(times)):
        raise ValueError("the times must increase")
    if any(e.group != elements[0].group for e in elements):
        raise ValueError("the elements belong to different groups")


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _three_diagonals(
    rows: Sequence[tuple[Matrix | None, Matrix, Matrix | None, Vector]],
) -> list[Vector]:
    """Solve equations in which every block of unknowns meets its two neighbours only.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    factors: list[tuple[Matrix | None, Vector]] = []
    for left, middle, right, rest in rows:
        if left is not None:
            above, value = factors[-1]
            if above is not None:
                middle = add(middle, scale_matrix(matmul(left, above), -1.0))
            known = _times(left, value)
            rest = tuple(a - b for a, b in zip(rest, known, strict=True))
        quotient = None
        if right is not None:
            columns = [lu_solve(middle, c) for c in transpose(right)]
            quotient = transpose(tuple(columns))
        factors.append((quotient, lu_solve(middle, rest)))
    result = [factors[-1][1]]
    for quotient, value in reversed(factors[:-1]):
        if quotient is not None:
            known = _times(quotient, result[-1])
            value = tuple(a - b for a, b in zip(value, known, strict=True))
        result.append(value)
    return result[::-1]


@_equation("EQ-LIE-CURVE-001")
@_source("REF-DE-BOOR-1972", where=None, relation="background")
def _cumulative(
    knots: Sequence[float], span: int, degree: int, time: float
) -> list[tuple[float, float, float]]:
    """Return the weights of the ``degree`` active steps with two derivatives.

    The weight of a step is the sum of the basis functions of all later control
    elements.

    References:
        [EQ-LIE-CURVE-001], [REF-DE-BOOR-1972].

    """
    table = [[1.0]]
    for d in range(1, degree + 1):
        last = table[-1]
        row = [0.0] * (d + 1)
        for i in range(d):
            left = knots[span - d + 1 + i]
            right = knots[span + 1 + i]
            part = last[i] / (right - left)
            row[i] += part * (right - time)
            row[i + 1] += part * (time - left)
        table.append(row)

    @_equation("EQ-LIE-CURVE-001")
    def slopes(values: list[float], d: int) -> list[float]:
        """Return the derivative of the sum with coefficients from the last degree.

        References:
            [EQ-LIE-CURVE-001]. No other equation is evaluated.

        """
        row = [0.0] * (d + 1)
        for i in range(d):
            part = d * values[i] / (knots[span + 1 + i] - knots[span - d + 1 + i])
            row[i] -= part
            row[i + 1] += part
        return row

    first = slopes(table[degree - 1], degree)
    second = [0.0] * (degree + 1)
    if degree > 1:
        second = slopes(slopes(table[degree - 2], degree - 1), degree)
    result = []
    for j in range(1, degree + 1):
        result.append((sum(table[degree][j:]), sum(first[j:]), sum(second[j:])))
    return result


@_equation("EQ-LIE-CURVE-002")
def _times(matrix: Sequence[Sequence[Any]], vector: Sequence[Any]) -> tuple[Any, ...]:
    """Return the product of a matrix and a vector.

    References:
        [EQ-LIE-CURVE-002]. No other equation is evaluated.

    """
    return tuple(sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix)


@_equation("EQ-LIE-CURVE-002")
def _plus(vector: Sequence[Any], factor: Any, other: Sequence[Any]) -> tuple[Any, ...]:
    """Return ``vector + factor other``.

    References:
        [EQ-LIE-CURVE-002]. No other equation is evaluated.

    """
    return tuple(a + factor * b for a, b in zip(vector, other, strict=True))
