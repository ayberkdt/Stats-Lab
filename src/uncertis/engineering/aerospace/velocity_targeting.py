"""Returning to a point or a path with velocity measurements alone.

A constant velocity gain cannot hold every point near a rotating body
[EQ-AERO-VHOLD-001]; the collinear libration points are examples. A rule that
changes with time can. Stop the deviation in velocity, coast, and the velocity
that builds up shows the position. One impulse then makes the next coast end at
zero deviation, where the velocity is stopped again [EQ-AERO-VTARGET-001].

With ``H`` the Jacobian of all forces that depend on position, in the frame in
which the velocity is measured, the rule exists for short coasts exactly when
``det H`` is not zero. If ``det H`` is zero, some deviation at rest never shows
in the velocity and no feedback on velocity removes it. The coasts may be as
short as wanted, so there is no limit on the rate; short coasts pay with a
larger effect of the measurement errors. Along one unstable axis with growth
rate ``k`` the position error at the stops is, for two equal coasts, at least
``sqrt(5 + 4 sqrt(2)) / k``, or ``3.26 / k``, times the error of the velocity
[EQ-AERO-VTARGET-002]. Unequal coasts can leave less at the stops.

The algebra of the rule, the condition on ``H`` and the least value are proved in
Lean (``formal/StatsLabFormal/VelocityTargeting.lean``); the link to the
differential equation and to random errors is not.

Assumptions and validity.
    Linear deviations, known transition matrices, impulses without error, and
    a velocity known relative to the point or path. The rule uses only the last
    measurement; a filter that uses all of them can do better. That periodic
    feedback on an output can place the poles of a linear system is known
    [REF-CHAMMAS-LEONDES-1979].

Units are free but must be consistent.

Experimental (added in 0.28).

References:
    [EQ-AERO-VTARGET-001], [EQ-AERO-VTARGET-002],
    [REF-CHAMMAS-LEONDES-1979].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import NamedTuple

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.numerics.linalg import Matrix

__all__ = [
    "VelocityOnlyCorrection",
    "VelocityOnlyHold",
    "velocity_only_correction",
    "velocity_only_hold_error",
]

_Exact = list[list[Fraction]]


class VelocityOnlyCorrection(NamedTuple):
    """Impulse rule for one cycle of two coasts.

    Attributes:
        throw: Matrix that turns the velocity deviation measured after the first
            coast into the one with which the second coast starts.
        throw_error: Position deviation at the end of the cycle per error of
            that measurement.
        stop_error: Position deviation at the end of the cycle per error of the
            measurement at the stop before the cycle.

    """

    throw: Matrix
    throw_error: Matrix
    stop_error: Matrix


class VelocityOnlyHold(NamedTuple):
    """Position error of the repeated rule along one unstable axis.

    Attributes:
        coast_time: Length of each coast.
        position_deviation: Standard deviation of the position at the end of a
            cycle, in units of velocity times time.

    """

    coast_time: float
    position_deviation: float


@_equation("EQ-AERO-VTARGET-001")
def _blocks(value: Sequence[Sequence[float]], name: str) -> list[_Exact]:
    """Return the four 3 x 3 blocks of a 6 x 6 matrix, row by row.

    References:
        [EQ-AERO-VTARGET-001].

    """
    rows = [list(row) for row in value]
    if len(rows) != 6 or any(len(row) != 6 for row in rows):
        raise ValueError(f"{name} must be a 6 x 6 matrix")
    exact = [[Fraction(_real(v, name=name)) for v in row] for row in rows]
    return [
        [row[j : j + 3] for row in exact[i : i + 3]] for i in (0, 3) for j in (0, 3)
    ]


@_equation("EQ-AERO-VTARGET-001")
def _product(a: _Exact, b: _Exact) -> _Exact:
    """Return the product of two matrices.

    References:
        [EQ-AERO-VTARGET-001].

    """
    columns = list(zip(*b, strict=True))
    return [
        [
            sum((x * y for x, y in zip(row, column, strict=True)), Fraction(0))
            for column in columns
        ]
        for row in a
    ]


@_equation("EQ-AERO-VTARGET-001")
def _inverse(a: _Exact, name: str) -> _Exact:
    """Return the inverse of a 3 x 3 matrix that is not nearly singular.

    References:
        [EQ-AERO-VTARGET-001].

    """
    cofactors = [
        [
            a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3]
            - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3]
            for i in range(3)
        ]
        for j in range(3)
    ]
    determinant = sum((a[0][k] * cofactors[k][0] for k in range(3)), Fraction(0))
    size = max(abs(v) for row in a for v in row)
    largest = max(abs(v) for row in cofactors for v in row)
    # Largest entry of the matrix times that of its inverse.
    if abs(determinant) * 10**10 <= size * largest:
        raise ValueError(f"{name} is singular")
    return [[v / determinant for v in row] for row in cofactors]


@_equation("EQ-AERO-VTARGET-001")
def _floats(a: _Exact) -> Matrix:
    """Return a matrix of floats.

    References:
        [EQ-AERO-VTARGET-001].

    """
    try:
        return tuple(tuple(float(v) for v in row) for row in a)
    except OverflowError:
        raise ValueError("the result exceeds the floating-point range") from None


@_equation("EQ-AERO-VTARGET-001")
@_source("REF-CHAMMAS-LEONDES-1979", where=None, relation="background")
@_scientific_method(
    "uncertis.velocity_only_correction",
    operation="orbit.hovering.velocity_only_correction",
)
def velocity_only_correction(
    first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]
) -> VelocityOnlyCorrection:
    """Return the impulse that removes a deviation seen only in the velocity.

    One cycle starts with zero velocity deviation. After the first coast the
    impulse ``(E - I) v`` changes the velocity deviation ``v`` to ``E v``; after
    the second coast the impulse ``-v`` changes it to zero. With exact values
    every position deviation is then zero. Repeating the cycle holds the point
    or the path. Both impulses use the measured ``v``, so an error ``e`` of the
    measurement leaves ``(E - I) e`` or ``-e``.

    A velocity deviation that is not zero at the start needs one stop before the
    cycle. Coasts after which the first velocity block or the second position
    block is nearly singular give large error matrices.

    Args:
        first: 6 x 6 transition matrix of position and velocity deviations over
            the first coast, position first.
        second: The same over the second coast.

    Returns:
        The matrix ``E`` and the effect of the two measurement errors.

    Raises:
        ValueError: If a matrix is not finite or not 6 x 6, the velocity after the
            first coast does not determine the position before it, the velocity
            before the second coast does not reach every position after it, or a
            result exceeds the floating-point range.

    Equation:
        [EQ-AERO-VTARGET-001].

    References:
        [EQ-AERO-VTARGET-001], [REF-CHAMMAS-LEONDES-1979].

    """
    a1, b1, c1, d1 = _blocks(first, "first")
    a2, b2, _, _ = _blocks(second, "second")
    seen = _inverse(c1, "the velocity block of the first coast")
    reach = _inverse(b2, "the position block of the second coast")
    # Position after the second coast per velocity after the first one.
    past = _product(a2, _product(a1, seen))
    throw = [[-v for v in row] for row in _product(reach, past)]
    coast, turned = _product(a2, b1), _product(past, d1)
    return VelocityOnlyCorrection(
        throw=_floats(throw),
        throw_error=_floats(
            [[-past[i][j] - b2[i][j] for j in range(3)] for i in range(3)]
        ),
        stop_error=_floats(
            [[turned[i][j] - coast[i][j] for j in range(3)] for i in range(3)]
        ),
    )


@_equation("EQ-AERO-VTARGET-002")
@_scientific_method(
    "uncertis.velocity_only_hold_error",
    operation="orbit.hovering.velocity_only_hold_error",
)
def velocity_only_hold_error(
    growth_rate: float,
    velocity_deviation: float,
    *,
    coast_time: float | None = None,
) -> VelocityOnlyHold:
    """Return the position error of the repeated rule along one unstable axis.

    The deviation obeys ``x'' = k^2 x``. Every measurement has an independent
    error with the same standard deviation ``s``. The position at the end of each
    cycle then has the standard deviation
    ``(s / k) sqrt(cosh(2 k t)^2 + cosh(k t)^2) / sinh(k t)`` for coasts of
    length ``t``. The smallest value, ``sqrt(5 + 4 sqrt(2)) s / k``, belongs to
    ``sinh(k t)^2 = 1 / sqrt(2)``. The two coasts of a cycle are equal here; a
    long first and a short second coast leave less at the stops, but the position
    error is larger during the first one.

    Args:
        growth_rate: Growth rate ``k``, positive.
        velocity_deviation: Standard deviation ``s`` of the error of the measured
            velocity, not negative.
        coast_time: Length ``t`` of each coast, positive and at most
            ``350 / k``; the best one by default.

    Returns:
        The coast time and the standard deviation of the position.

    Raises:
        ValueError: If an argument is not finite or outside its range, or a result
            exceeds the floating-point range.

    Equation:
        [EQ-AERO-VTARGET-002].

    References:
        [EQ-AERO-VTARGET-002].

    """
    rate = _real(growth_rate, name="growth_rate")
    error = _real(velocity_deviation, name="velocity_deviation")
    if rate <= 0.0:
        raise ValueError("growth_rate must be positive")
    if error < 0.0:
        raise ValueError("velocity_deviation must not be negative")
    if coast_time is None:
        time = math.asinh(2.0**-0.25) / rate
        factor = math.sqrt(5.0 + 4.0 * math.sqrt(2.0))
    else:
        time = _real(coast_time, name="coast_time")
        if time <= 0.0:
            raise ValueError("coast_time must be positive")
        angle = rate * time
        if not 0.0 < angle <= 350.0:
            raise ValueError("growth_rate * coast_time is out of range")
        factor = math.hypot(math.cosh(2.0 * angle), math.cosh(angle)) / math.sinh(angle)
    deviation = error / rate * factor
    if not (math.isfinite(deviation) and math.isfinite(time)):
        raise ValueError("the result exceeds the floating-point range")
    return VelocityOnlyHold(coast_time=time, position_deviation=deviation)
