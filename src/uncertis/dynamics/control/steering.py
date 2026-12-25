"""Inputs that bring a system from one state to another.

A car cannot move sideways, and yet it can be parked beside its place: some turns of the
wheel while driving forth and back add up to a motion in a direction that no input has.
Such motions are the brackets of the input fields. Near rest the system cannot see them,
because the first derivative of the end point with respect to the inputs has no part in
these directions, and methods that start from rest get stuck
([EQ-CTRL-STEER-001]). Here the search starts from loops, where the derivative has full
rank, and moves the end point to the goal. Then the effort is lowered while the end
point stays ([EQ-CTRL-STEER-002]).

Main entry points:
    ``steer``: smooth inputs from a start to a goal.
    ``SteeringPlan``: the result, with the distance that is left.

Assumptions:
    No obstacles and no limits of states or inputs. The fields are written with
    operators and ``admath``.

Common pitfalls:
    - ``reached`` is false if no inputs were found. This does not prove that there are
      none; :func:`~uncertis.dynamics.control.accessibility` can.
    - The effort is a local minimum among inputs with the chosen number of waves. Other
      seeds can find better ones.
    - A plan does not know about disturbances. Plan again on the way.

References:
    [EQ-CTRL-STEER-001], [EQ-CTRL-STEER-002], [REF-MURRAY-SASTRY-1993],
    [REF-LEWIS-MURRAY-1997].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    integer_at_least,
    largest_error,
    positive_real,
)
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.dynamics.control.structure import ControlAffineSystem, accessibility
from uncertis.numerics import admath
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    dot,
    solve_spd,
    symmetric_eigen,
)
from uncertis.numerics.ode.taylor_series import TaylorFlow, TaylorSolution

__all__ = ["SteeringPlan", "steer"]

_FAILURES = (ArithmeticError, ValueError)
#: Iterations of the search from one start.
_STEPS = 40
#: Steps of one integration; more are needed only near a pole of the fields.
_LONGEST = 60


@dataclass(frozen=True)
class SteeringPlan:
    """Smooth inputs from a start to a goal.

    Attributes:
        reached: Whether the end point agrees with the goal up to the tolerance.
        miss: Largest distance of a coordinate of the end point from the goal.
        effort: Integral of the squared inputs, each divided by its typical size.
        authority: Smallest singular value of the derivative of the end point with
            respect to the inputs; near zero some direction is hard to correct.
        waves: For every input the coefficients of ``1``, ``cos(w t)``, ``sin(w t)``,
            ``cos(2 w t)``, and so on, with ``w = 2 pi / duration``.
        start: First state.
        goal: Wanted last state.
        duration: Length of the motion.
        evaluations: Number of solutions of the system during the search.
        message: What happened.

    References:
        [EQ-CTRL-STEER-001], [EQ-CTRL-STEER-002].

    """

    reached: bool
    miss: float
    effort: float
    authority: float
    waves: tuple[tuple[float, ...], ...]
    start: tuple[float, ...]
    goal: tuple[float, ...]
    duration: float
    evaluations: int
    message: str
    _system: ControlAffineSystem = field(repr=False, compare=False)

    @_equation("EQ-CTRL-STEER-001")
    def inputs(self, time: Any) -> tuple[Any, ...]:
        """Return the inputs at a time.

        References:
            [EQ-CTRL-STEER-001]. Sums of waves.

        """
        shapes = _shapes(time, self.duration, len(self.waves[0]))
        return tuple(
            sum(c * s for c, s in zip(w, shapes, strict=True)) for w in self.waves
        )

    @_equation("EQ-CTRL-STEER-001")
    def rates(self, time: Any, state: Sequence[Any]) -> list[Any]:
        """Return the rates of the states along the plan.

        The function accepts any arithmetic, so it can be given to
        :func:`~uncertis.numerics.verified.verified_flow` for a proof of the end point.

        References:
            [EQ-CTRL-STEER-001]. The system with its inputs.

        """
        return _rates(self._system, state, self.inputs(time))

    @_equation("EQ-CTRL-STEER-001")
    def trajectory(self) -> TaylorSolution:
        """Return the motion as a function of time.

        References:
            [EQ-CTRL-STEER-001]. An integration with small error.

        """
        flow = TaylorFlow(self.rates, len(self.start))
        return flow.integrate(self.start, self.duration)


@_equation("EQ-CTRL-STEER-001")
def _shapes(time: Any, duration: float, count: int) -> list[Any]:
    """Return ``1, cos(w t), sin(w t), cos(2 w t), ...``.

    References:
        [EQ-CTRL-STEER-001]. Waves that fit into the duration.

    """
    shapes: list[Any] = [1.0]
    for k in range(1, count // 2 + 1):
        angle = 2.0 * math.pi * k / duration * time
        shapes += [admath.cos(angle), admath.sin(angle)]
    return shapes


@_equation("EQ-CTRL-STEER-001")
def _rates(
    system: ControlAffineSystem, state: Sequence[Any], inputs: Sequence[Any]
) -> list[Any]:
    """Return ``f(x) + sum u_i g_i(x)``.

    References:
        [EQ-CTRL-STEER-001]. No other equation is evaluated.

    """
    total: list[Any] = (
        [0.0] * system.dimension if system.drift is None else list(system.drift(state))
    )
    for u, g in zip(inputs, system.inputs, strict=True):
        total = [a + u * b for a, b in zip(total, g(state), strict=True)]
    return total


class _Ends:
    """The end point as a function of all coefficients, with its derivative.

    The coefficients are scaled so that the effort is their sum of squares times the
    duration.

    References:
        [EQ-CTRL-STEER-001], [EQ-CTRL-STEER-002].

    """

    @_equation("EQ-CTRL-STEER-001")
    def __init__(
        self,
        system: ControlAffineSystem,
        start: Sequence[float],
        goal: Sequence[float],
        duration: float,
        typical: Sequence[float],
        count: int,
    ) -> None:
        """Record the system with the coefficients as parameters.

        References:
            [EQ-CTRL-STEER-001]. No equation is evaluated.

        """
        self.start, self.goal, self.duration = start, goal, duration
        self.scales = [
            t * (1.0 if j == 0 else math.sqrt(2.0))
            for t in typical
            for j in range(count)
        ]
        self.count, self.size = count, len(self.scales)
        self.used = 0

        @_equation("EQ-CTRL-STEER-001")
        def rates(time: Any, state: Sequence[Any], c: Sequence[Any]) -> list[Any]:
            """Return the rates for scaled coefficients.

            References:
                [EQ-CTRL-STEER-001]. Waves times the fields.

            """
            shapes = _shapes(time, duration, count)
            scaled = [a * s for a, s in zip(c, self.scales, strict=True)]
            inputs = [
                sum(a * s for a, s in zip(scaled[k : k + count], shapes, strict=True))
                for k in range(0, self.size, count)
            ]
            return _rates(system, state, inputs)

        n = system.dimension
        self.flow = TaylorFlow(rates, n, parameters=self.size, order=16, tolerance=1e-8)
        self.fine = TaylorFlow(rates, n, parameters=self.size)

    @_equation("EQ-CTRL-STEER-001")
    def at(self, c: Vector) -> tuple[Vector, Matrix]:
        """Return what is missing at the end, and the derivative of the end point.

        References:
            [EQ-CTRL-STEER-001]. One solution with its sensitivities.

        """
        self.used += 1
        n, p = len(self.start), self.size
        last = None
        for step in self.flow.steps(
            self.start,
            self.duration,
            parameters=c,
            tangents=[[0.0] * p] * n,
            parameter_tangents=[[float(i == j) for j in range(p)] for i in range(p)],
            max_steps=_LONGEST,
        ):
            last = step
        assert last is not None
        values = last.at(last.length)
        slope = tuple(tuple(values[n + p * i : n + p * (i + 1)]) for i in range(n))
        return tuple(g - v for g, v in zip(self.goal, values[:n], strict=True)), slope

    @_equation("EQ-CTRL-STEER-001")
    def missing(self, c: Vector) -> Vector:
        """Return what is missing at the end, with the smallest possible error.

        References:
            [EQ-CTRL-STEER-001]. One solution.

        """
        found = self.fine.integrate(
            self.start, self.duration, parameters=c, dense=False
        )
        return tuple(g - v for g, v in zip(self.goal, found.final, strict=True))


@_equation("EQ-CTRL-STEER-001")
def _shortest(slope: Matrix, wanted: Vector) -> Vector:
    """Return the shortest change of the coefficients for a change of the end point.

    References:
        [EQ-CTRL-STEER-001]. ``J' (J J')^(-1) r`` with a small multiple of the unit
        matrix.

    """
    square = _square(slope)
    room = 1e-12 * max(row[i] for i, row in enumerate(square)) + 1e-300
    lifted = tuple(
        tuple(v + (room if i == j else 0.0) for j, v in enumerate(row))
        for i, row in enumerate(square)
    )
    y = solve_spd(lifted, wanted)
    return tuple(dot(column, y) for column in zip(*slope, strict=True))


@_equation("EQ-CTRL-STEER-001")
def _square(slope: Matrix) -> Matrix:
    """Return ``J J'``.

    References:
        [EQ-CTRL-STEER-001]. Its eigenvalues are the squares of the singular values.

    """
    return tuple(tuple(dot(a, b) for b in slope) for a in slope)


@_equation("EQ-CTRL-STEER-001")
@_source("REF-MURRAY-SASTRY-1993", where=None, relation="background")
def _arrived(
    ends: _Ends, c: Vector, accuracy: float, steps: int
) -> tuple[Vector, Vector, Matrix]:
    """Move the end point to the goal by damped Newton steps.

    References:
        [EQ-CTRL-STEER-001], [REF-MURRAY-SASTRY-1993]. The shortest step that is
        sufficient to first order.

    """
    rest, slope = ends.at(c)
    for _ in range(steps):
        size = math.hypot(*rest)
        if largest_error(rest) <= accuracy:
            break
        step = _shortest(slope, rest)
        share = min(
            1.0, 2.0 * max(1.0, math.hypot(*c)) / max(math.hypot(*step), 1e-300)
        )
        while share > 1e-4:
            trial = tuple(a + share * b for a, b in zip(c, step, strict=True))
            try:
                fresh = ends.at(trial)
            except _FAILURES:
                fresh = None
            if fresh and math.hypot(*fresh[0]) < (1.0 - 0.3 * share) * size:
                break
            share *= 0.4
        else:
            break
        c, (rest, slope) = trial, fresh
    return c, rest, slope


@_equation("EQ-CTRL-STEER-002")
def _easier(
    ends: _Ends, c: Vector, accuracy: float, steps: int
) -> tuple[Vector, Matrix]:
    """Lower the effort while the end point stays at the goal.

    References:
        [EQ-CTRL-STEER-002]. The shortest coefficients that reach the goal to first
        order, approached with a damped step and a correction.

    """
    rest, slope = ends.at(c)
    effort, share = dot(c, c), 1.0
    for _ in range(steps):
        wanted = tuple(dot(row, c) + r for row, r in zip(slope, rest, strict=True))
        way = tuple(a - b for a, b in zip(_shortest(slope, wanted), c, strict=True))
        size = dot(way, way)
        if size <= 1e-8 * effort:
            break
        while share > 1e-3:
            trial = tuple(a + share * b for a, b in zip(c, way, strict=True))
            try:
                trial, left, fresh = _arrived(ends, trial, accuracy, 4)
            except _FAILURES:
                left = (math.inf,)
            lower = dot(trial, trial)
            # On a flat set of solutions the effort would fall by this much.
            hoped = share * (2.0 - share) * size
            if largest_error(left) <= accuracy and lower <= effort - 0.5 * hoped:
                break
            share *= 0.5
        else:
            break
        c, rest, slope, effort = trial, left, fresh, lower
        share = min(1.0, 2.0 * share)
    return c, slope


@_equation("EQ-CTRL-STEER-001")
@_equation("EQ-CTRL-STEER-002")
@_source("REF-MURRAY-SASTRY-1993", where=None, relation="background")
@_source("REF-LEWIS-MURRAY-1997", where=None, relation="background")
def steer(
    system: ControlAffineSystem,
    start: Sequence[float],
    goal: Sequence[float],
    *,
    duration: float = 1.0,
    waves: int = 2,
    typical: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    effort_steps: int = 15,
    attempts: int = 8,
    seed: int | RandomStream | None = 0,
) -> SteeringPlan:
    """Return smooth inputs that bring a system from a start to a goal.

    Args:
        system: The system; it may have a drift.
        start: First state.
        goal: Wanted state at the end.
        duration: Length of the motion.
        waves: Number of frequencies per input, beside a constant part. Two are enough
            for brackets of two and three fields; more give lower efforts.
        typical: Typical sizes of the inputs; one divided by the duration by default.
        tolerance: Largest accepted distance of a coordinate from the goal.
        effort_steps: Iterations that lower the effort; zero for the first plan found.
        attempts: Number of starts of the search.
        seed: Seed or stream of the loops from which the search starts.

    Returns:
        The plan. Look at ``reached`` before it is used.

    Raises:
        ValueError: If shapes do not fit or a setting is out of range.

    Equation:
        [EQ-CTRL-STEER-001], [EQ-CTRL-STEER-002].

    References:
        [EQ-CTRL-STEER-001], [EQ-CTRL-STEER-002], [REF-MURRAY-SASTRY-1993],
        [REF-LEWIS-MURRAY-1997].

    """
    first, last = tuple(map(float, start)), tuple(map(float, goal))
    if len(first) != system.dimension or len(last) != system.dimension:
        raise ValueError("start and goal need one number per state")
    finite_entries((first, last), "start and goal")
    if not system.inputs:
        raise ValueError("a system without inputs cannot be steered")
    time = positive_real(duration, "duration")
    sizes = [1.0 / time] * len(system.inputs) if typical is None else list(typical)
    if len(sizes) != len(system.inputs):
        raise ValueError("one typical size per input is needed")
    for v in sizes:
        positive_real(v, "typical")
    count = 2 * integer_at_least(waves, "waves") + 1
    integer_at_least(effort_steps, "effort_steps", minimum=0)
    goal_error = positive_real(tolerance, "tolerance")
    ends = _Ends(system, first, last, time, sizes, count)
    draw: random.Random = resolve_stream(seed).generator()
    best: tuple[float, Vector, Matrix] | None = None
    work = max(1e-9, goal_error)
    for _ in range(integer_at_least(attempts, "attempts")):
        c: Vector = tuple(draw.gauss(0.0, 1.0) for _ in range(ends.size))
        arrived = None
        while arrived is None and math.hypot(*c) > 1e-3:
            try:
                arrived = _arrived(ends, c, work, _STEPS)
            except _FAILURES:  # these loops pass a singular state; smaller ones may not
                c = tuple(0.6 * v for v in c)
        if arrived is None:
            continue
        c, rest, slope = arrived
        miss = largest_error(rest)
        if best is None or miss < best[0]:
            best = (miss, c, slope)
        if miss <= work:
            break
    if best is None:
        c, miss = (0.0,) * ends.size, math.inf
        slope = ((0.0,) * ends.size,) * len(first)
    else:
        miss, c, slope = best
    if miss <= work:
        c, slope = _easier(ends, c, work, effort_steps)
        for _ in range(4):
            rest = ends.missing(c)
            miss = largest_error(rest)
            if miss <= 0.1 * goal_error:
                break
            c = tuple(a + b for a, b in zip(c, _shortest(slope, rest), strict=True))
        else:
            miss = largest_error(ends.missing(c))
    reached = miss <= goal_error
    message = "the goal is reached"
    if not reached:
        message = f"no inputs were found in {attempts} attempts"
        directions = accessibility(system, first).rank
        if directions < system.dimension:
            message += (
                f"; brackets at the start give only {directions} of "
                f"{system.dimension} directions"
            )
    scaled = [a * s for a, s in zip(c, ends.scales, strict=True)]
    return SteeringPlan(
        reached,
        miss,
        time * dot(c, c),
        math.sqrt(max(min(symmetric_eigen(_square(slope))[0]), 0.0)),
        tuple(tuple(scaled[k : k + count]) for k in range(0, ends.size, count)),
        first,
        last,
        time,
        ends.used,
        message,
        system,
    )
