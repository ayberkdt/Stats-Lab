"""Inertial navigation with extended poses: exact steps and combined increments.

A gyroscope measures the rate of the body and an accelerometer the force per unit of
mass, both in the body frame. If both are constant during a short time, the step of
attitude, velocity and position has a closed form ([EQ-FILT-INS-001]). It is a product
of three parts: gravity on the left, the motion with the old velocity in the middle, and
an increment of the body on the right that does not depend on the state. So hundreds of
readings can be combined into one increment, with its covariance and with its derivative
with respect to the biases of the sensors ([EQ-FILT-INS-002]).

Main entry points:
    ``inertial_step``: attitude, velocity and position after a short time.
    ``InertialIncrement``: many readings combined.
    ``inertial_model``: a model for the filters on groups, with or without biases.

Assumptions:
    The base frame does not rotate, and gravity is constant during an increment. Units
    are those of the input, for example radian, metre and second.

Common pitfalls:
    - An accelerometer at rest measures the reaction to gravity: ``-g`` turned into the
      body frame, not zero.
    - The derivative with respect to the biases is of the first order. For large changes
      combine the readings again.

References:
    [EQ-FILT-INS-001], [EQ-FILT-INS-002], [EQ-FILT-INS-003],
    [REF-BARRAU-BONNABEL-2017], [REF-FORSTER-ETAL-2017].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, known_number
from uncertis.inverse.filtering.on_groups import GroupModel, GroupSensor
from uncertis.numerics import Dual, admath
from uncertis.numerics.lie import SE23, DirectProduct, GroupElement, Translations
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    add,
    as_matrix,
    as_vector,
    identity,
    matmul,
    scale_matrix,
    symmetrize,
    transpose,
)
from uncertis.stats.directional import GroupNormal

__all__ = ["INERTIAL_STATE", "InertialIncrement", "inertial_model", "inertial_step"]

#: Extended pose with the biases of the rate and of the force.
INERTIAL_STATE = DirectProduct(SE23, Translations(6))

_FACTORIALS = tuple(float(math.factorial(k)) for k in range(32))


@_equation("EQ-FILT-INS-001")
@_source("REF-BARRAU-BONNABEL-2017", where=None, relation="background")
def inertial_step(
    state: GroupElement,
    rate: Sequence[Any],
    force: Sequence[Any],
    duration: float,
    gravity: Sequence[float],
) -> GroupElement:
    """Return the extended pose after a time with constant rate and force in the body.

    Args:
        state: Element of ``SE23``: attitude, velocity and position in the base frame.
        rate: Angular rate in the body frame.
        force: Force per unit of mass in the body frame, what an accelerometer measures.
        duration: Length of the step.
        gravity: Acceleration of free fall in the base frame.

    References:
        [EQ-FILT-INS-001], [REF-BARRAU-BONNABEL-2017].

    """
    if state.group != SE23:
        raise ValueError("the state must be an extended pose")
    if len(gravity) != 3:
        raise ValueError("gravity has three coordinates")
    finite_entries((*rate, *force, duration, *gravity), "the readings and gravity")
    return _joined(state, _body_part(rate, force, duration), duration, gravity)


@dataclass(frozen=True)
class InertialIncrement:
    """Readings of an inertial sensor, combined into one step.

    Args:
        element: The part of the step that belongs to the body.
        covariance: Covariance of its error as a small motion in the body frame.
        duration: Total time.
        bias_slope: Derivative of the element with respect to the biases of rate and
            force, as a small motion in the body frame.
        rate_bias: Bias of the rate that was subtracted from the readings.
        force_bias: Bias of the force that was subtracted.

    References:
        [EQ-FILT-INS-002], [REF-FORSTER-ETAL-2017], [REF-BARRAU-BONNABEL-2018].

    """

    element: GroupElement
    covariance: Matrix
    duration: float
    bias_slope: Matrix
    rate_bias: Vector
    force_bias: Vector

    @classmethod
    @_equation("EQ-FILT-INS-002")
    def start(
        cls,
        rate_bias: Sequence[float] = (0.0, 0.0, 0.0),
        force_bias: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> InertialIncrement:
        """Return the increment without readings.

        References:
            [EQ-FILT-INS-002]. No other equation is evaluated.

        """
        biases = as_vector(rate_bias), as_vector(force_bias)
        if any(len(b) != 3 for b in biases):
            raise ValueError("a bias has three coordinates")
        zero = ((0.0,) * 9,) * 9
        return cls(SE23.identity(), zero, 0.0, ((0.0,) * 6,) * 9, *biases)

    @_equation("EQ-FILT-INS-002")
    @_source("REF-FORSTER-ETAL-2017", where=None, relation="background")
    def with_reading(
        self,
        rate: Sequence[float],
        force: Sequence[float],
        duration: float,
        rate_noise: Sequence[Sequence[float]],
        force_noise: Sequence[Sequence[float]],
    ) -> InertialIncrement:
        """Return the increment with one more reading.

        Args:
            rate: Measured rate.
            force: Measured force per unit of mass.
            duration: Time for which the reading holds.
            rate_noise: Covariance of the error of the rate during this time.
            force_noise: Covariance of the error of the force during this time.

        References:
            [EQ-FILT-INS-002], [REF-FORSTER-ETAL-2017].

        """
        if not duration > 0.0:
            raise ValueError("duration must be positive")
        noise = [[0.0] * 6 for _ in range(6)]
        for place, given in ((0, rate_noise), (3, force_noise)):
            block = as_matrix(given, name="noise", square=True)
            if len(block) != 3:
                raise ValueError("the noise of a sensor has three rows")
            for i in range(3):
                noise[place + i][place : place + 3] = block[i]
        w = [a - b for a, b in zip(rate, self.rate_bias, strict=True)]
        f = [a - b for a, b in zip(force, self.force_bias, strict=True)]
        body = _body_part(w, f, duration)
        units = identity(6)
        moved = _body_part(
            [Dual(v, units[i]) for i, v in enumerate(w)],
            [Dual(v, units[3 + i]) for i, v in enumerate(f)],
            duration,
        )
        slope = tuple(
            tuple(float(t) for t in v.tangent)
            if isinstance(v, Dual) and v.tangent
            else (0.0,) * 6
            for v in body.between(moved).log()
        )
        # An error before the reading is carried by the flow and by the new part.
        carry = matmul(body.inverse().adjoint(), _flow(duration))
        covariance = add(
            matmul(matmul(carry, self.covariance), transpose(carry)),
            matmul(matmul(slope, tuple(map(tuple, noise))), transpose(slope)),
        )
        return InertialIncrement(
            _joined(self.element, body, duration, (0.0, 0.0, 0.0)),
            symmetrize(covariance),
            self.duration + duration,
            add(matmul(carry, self.bias_slope), scale_matrix(slope, -1.0)),
            self.rate_bias,
            self.force_bias,
        )

    @_equation("EQ-FILT-INS-002")
    @_source("REF-FORSTER-ETAL-2017", where=None, relation="background")
    def for_biases(
        self, rate_bias: Sequence[Any], force_bias: Sequence[Any]
    ) -> GroupElement:
        """Return the element for other biases, to the first order in their change.

        References:
            [EQ-FILT-INS-002], [REF-FORSTER-ETAL-2017].

        """
        change = [
            a - b
            for a, b in zip(
                (*rate_bias, *force_bias),
                (*self.rate_bias, *self.force_bias),
                strict=True,
            )
        ]
        return self.element.plus(
            [
                sum(s * c for s, c in zip(row, change, strict=True))
                for row in self.bias_slope
            ]
        )

    @_equation("EQ-FILT-INS-001")
    def applied(self, state: GroupElement, gravity: Sequence[float]) -> GroupElement:
        """Return the state after the increment.

        References:
            [EQ-FILT-INS-001]. No other equation is evaluated.

        """
        if state.group != SE23:
            raise ValueError("the state must be an extended pose")
        return _joined(state, self.element, self.duration, gravity)


@_equation("EQ-FILT-INS-003")
@_source("REF-BARRAU-BONNABEL-2018", where=None, relation="background")
@_source("REF-FORSTER-ETAL-2017", where=None, relation="background")
def inertial_model(
    initial: GroupNormal,
    sensors: Mapping[str, GroupSensor],
    gravity: Sequence[float],
    *,
    rate_walk: float = 0.0,
    force_walk: float = 0.0,
) -> GroupModel:
    """Return a model whose controls are inertial increments.

    Args:
        initial: Law of an extended pose, or of ``INERTIAL_STATE``: an extended pose
            with the biases of rate and force.
        sensors: The other sensors, by their names.
        gravity: Acceleration of free fall in the base frame.
        rate_walk: Standard deviation of the change of a bias of the rate in one unit of
            time; it grows with the square root of the time.
        force_walk: The same for the biases of the force.

    Raises:
        ValueError: If a number is missing.

    References:
        [EQ-FILT-INS-003], [REF-BARRAU-BONNABEL-2018], [REF-FORSTER-ETAL-2017].

    """
    known_number(rate_walk, "rate_walk")
    known_number(force_walk, "force_walk")
    if len(gravity) != 3:
        raise ValueError("gravity has three coordinates")
    if initial.group == SE23:
        return GroupModel(
            initial,
            lambda state, control: control.applied(state, gravity),
            lambda _, control: control.covariance,
            sensors,
        )
    if initial.group != INERTIAL_STATE:
        raise ValueError("the state must be an extended pose, with or without biases")
    if not (0.0 <= rate_walk < math.inf and 0.0 <= force_walk < math.inf):
        raise ValueError("the walk of a bias must be finite and not negative")

    @_equation("EQ-FILT-INS-003")
    def step(state: GroupElement, control: InertialIncrement) -> GroupElement:
        """Return extended pose and biases after an increment.

        References:
            [EQ-FILT-INS-003]. No other equation is evaluated.

        """
        pose, biases = INERTIAL_STATE.split(state)
        body = control.for_biases(biases.data[:3], biases.data[3:])
        moved = _joined(pose, body, control.duration, gravity)
        return INERTIAL_STATE.combine(moved, biases)

    @_equation("EQ-FILT-INS-003")
    def noise(_: GroupElement, control: InertialIncrement) -> Matrix:
        """Return the covariance of the increment and of the walk of the biases.

        References:
            [EQ-FILT-INS-003]. No other equation is evaluated.

        """
        rows = [[0.0] * 15 for _ in range(15)]
        for i, row in enumerate(control.covariance):
            rows[i][:9] = row
        for i in range(3):
            rows[9 + i][9 + i] = control.duration * rate_walk**2
            rows[12 + i][12 + i] = control.duration * force_walk**2
        return tuple(tuple(row) for row in rows)

    return GroupModel(initial, step, noise, sensors)


@_equation("EQ-FILT-INS-001")
def _body_part(
    rate: Sequence[Any], force: Sequence[Any], duration: float
) -> GroupElement:
    """Return attitude, velocity and position after a step from rest without gravity.

    The exponential of the extended pose gives ``J(w t) f t`` for the velocity. The
    position is ``t^2`` times the next coefficient of the same series.

    References:
        [EQ-FILT-INS-001]. No other equation is evaluated.

    """
    if len(rate) != 3 or len(force) != 3:
        raise ValueError("rate and force have three coordinates")
    turn = [duration * v for v in rate]
    push = [duration * v for v in force]
    base = SE23.exp((*turn, *push, 0.0, 0.0, 0.0)).data
    # integral_0^1 of the velocity: exp of ((W, f), (0, 0)) integrated once more.
    step = _second_integral(turn, push)
    return GroupElement(SE23, (*base[:7], *(duration * v for v in step)))


@_equation("EQ-FILT-INS-001")
def _second_integral(turn: Sequence[Any], push: Sequence[Any]) -> list[Any]:
    """Return ``(I/2 + c_3 W + c_4 W^2) p`` with ``W y = w x y``.

    References:
        [EQ-FILT-INS-001]. No other equation is evaluated.

    """
    square = sum(v * v for v in turn)
    third, fourth = _coefficients(square)
    inner = _cross(turn, push)
    outer = _cross(turn, inner)
    return [
        0.5 * p + third * a + fourth * b
        for p, a, b in zip(push, inner, outer, strict=True)
    ]


@_equation("EQ-FILT-INS-001")
def _coefficients(square: Any) -> tuple[Any, Any]:
    """Return ``(t - sin t)/t^3`` and ``(cos t - 1 + t^2/2)/t^4`` from ``t^2``.

    References:
        [EQ-FILT-INS-001]. No other equation is evaluated.

    """
    if square < 4.0:
        first: Any = 0.0
        second: Any = 0.0
        for k in range(12, -1, -1):
            first = 1.0 / _FACTORIALS[2 * k + 3] - square * first
            second = 1.0 / _FACTORIALS[2 * k + 4] - square * second
        return first, second
    angle = admath.sqrt(square)
    return (
        (angle - admath.sin(angle)) / (square * angle),
        (admath.cos(angle) - 1.0 + 0.5 * square) / (square * square),
    )


@_equation("EQ-FILT-INS-001")
def _cross(a: Sequence[Any], b: Sequence[Any]) -> list[Any]:
    """Return the cross product.

    References:
        [EQ-FILT-INS-001]. No other equation is evaluated.

    """
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


@_equation("EQ-FILT-INS-001")
def _joined(
    state: GroupElement,
    body: GroupElement,
    duration: float,
    gravity: Sequence[float],
) -> GroupElement:
    """Return ``G F(X) B``: gravity, the motion with the old velocity, the body part.

    References:
        [EQ-FILT-INS-001]. No other equation is evaluated.

    """
    d = state.data
    drifted = GroupElement(
        SE23, (*d[:7], *(p + duration * v for p, v in zip(d[7:], d[4:7], strict=True)))
    )
    after = (drifted @ body).data
    half = 0.5 * duration * duration
    return GroupElement(
        SE23,
        (
            *after[:4],
            *(v + duration * g for v, g in zip(after[4:7], gravity, strict=True)),
            *(p + half * g for p, g in zip(after[7:], gravity, strict=True)),
        ),
    )


@_equation("EQ-FILT-INS-001")
def _flow(duration: float) -> Matrix:
    """Return the matrix of the motion with the old velocity on small motions.

    References:
        [EQ-FILT-INS-001]. No other equation is evaluated.

    """
    rows = [list(row) for row in identity(9)]
    for i in range(3):
        rows[6 + i][3 + i] = duration
    return tuple(tuple(row) for row in rows)
