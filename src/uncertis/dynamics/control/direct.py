"""Direct solution of optimal control problems by Hermite-Simpson collocation.

The state is a piecewise cubic and the control a piecewise quadratic function.
The differential equation holds at the ends and in the middle of every interval,
which leaves a finite optimization problem with sparse derivatives
([EQ-CTL-COL-001]). One interval is recorded once; its first and second
derivatives are exact and are evaluated for every interval. After the solution the
error of the differential equation *between* the collocation points and the error
of the cost are measured, and the intervals where one is too large are divided
([EQ-CTL-COL-002]).

Main entry points:
    ``solve_by_collocation``: states, controls, costates and an error estimate.

Assumptions:
    Smooth functions. Limits on states and controls and path constraints hold at
    the grid points and midpoints. The problem is solved without units
    ([EQ-CTL-OCP-002]), so that tolerances do not depend on them.

Common pitfalls:
    - The result is a local minimum. Try more than one first guess.
    - Where a control jumps the error of the interval does not fall quickly; the
      refinement then puts many small intervals there.

References:
    [EQ-CTL-COL-001], [EQ-CTL-COL-002], [REF-BETTS-2010], [REF-KELLY-2017].

"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.control.problem import OptimalControlProblem
from uncertis.dynamics.control.scaling import ProblemUnits
from uncertis.dynamics.control.stagewise import stage_solver
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.linalg import from_triplets
from uncertis.numerics.optimize import (
    SparseConstraintBlock,
    SparseNonlinearProblem,
    minimize_interior_point_sparse,
)

__all__ = ["ControlSolution", "solve_by_collocation"]

Vector = tuple[float, ...]
Guess = Callable[[float], tuple[Sequence[float], Sequence[float]]]


@_equation("EQ-CTL-COL-001")
def _cubic(
    left: float, right: float, slope: float, after: float, h: float, s: float
) -> tuple[float, float]:
    """Return a cubic Hermite interpolant and its rate at the fraction ``s``.

    References:
        [EQ-CTL-COL-001]. Values and slopes at both ends determine the cubic.

    """
    away = right - left
    a = (h * slope + h * after - 2.0 * away) * s**3
    b = (3.0 * away - 2.0 * h * slope - h * after) * s**2
    value = left + h * slope * s + b + a
    rate = slope + (2.0 * b + 3.0 * a) / (s * h) if s else slope
    return value, rate


@dataclass(frozen=True, slots=True)
class ControlSolution:
    """States, controls and costates of an optimal control problem.

    Attributes:
        times: The grid.
        states: States at the grid times.
        controls: Controls at the grid times.
        middle_controls: Controls in the middle of the intervals.
        costates: Costates in the middle of the intervals, from the multipliers
            of the collocation conditions.
        terminal_multipliers: Multipliers of the terminal constraints.
        cost: The value of the cost.
        error: Largest estimated relative error of a state or of the cost over an
            interval.
        converged: Whether optimizer and error estimate met their tolerances.
        minimum: Whether the curvature of the discrete problem is positive in all
            directions that the constraints allow, which is sufficient for a local
            minimum of the discrete problem.
        message: What the optimizer said.
        iterations: Iterations of the optimizer over all grids.

    References:
        [EQ-CTL-COL-001], [EQ-CTL-COL-002], [REF-BETTS-2010].

    """

    times: Vector
    states: tuple[Vector, ...] = field(repr=False)
    controls: tuple[Vector, ...] = field(repr=False)
    middle_controls: tuple[Vector, ...] = field(repr=False)
    costates: tuple[Vector, ...] = field(repr=False)
    terminal_multipliers: Vector
    cost: float
    error: float
    converged: bool
    minimum: bool
    message: str
    iterations: int
    _slopes: tuple[Vector, ...] = field(repr=False)

    @property
    @_equation("EQ-CTL-COL-001")
    def duration(self) -> float:
        """Return the final time.

        References:
            [EQ-CTL-COL-001]. No equation is evaluated.

        """
        return self.times[-1]

    @_equation("EQ-CTL-COL-001")
    def _place(self, time: float) -> tuple[int, float, float]:
        """Return interval, length and fraction of a time.

        Raises:
            ValueError: If the time lies outside the solution.

        References:
            [EQ-CTL-COL-001]. The grid is searched.

        """
        if not self.times[0] <= time <= self.times[-1]:
            raise ValueError("the time is outside the solution")
        k = min(bisect.bisect_right(self.times, time), len(self.times) - 1) - 1
        h = self.times[k + 1] - self.times[k]
        return k, h, (time - self.times[k]) / h

    @_equation("EQ-CTL-COL-001")
    def state(self, time: float) -> Vector:
        """Return the state at any time by cubic interpolation.

        References:
            [EQ-CTL-COL-001]. The Hermite interpolant is evaluated.

        """
        k, h, s = self._place(time)
        return tuple(
            _cubic(a, b, c, d, h, s)[0]
            for a, b, c, d in zip(
                self.states[k],
                self.states[k + 1],
                self._slopes[k],
                self._slopes[k + 1],
                strict=True,
            )
        )

    @_equation("EQ-CTL-COL-001")
    def control(self, time: float) -> Vector:
        """Return the control at any time by quadratic interpolation.

        References:
            [EQ-CTL-COL-001]. Three values per interval are interpolated.

        """
        k, _, s = self._place(time)
        return tuple(
            (1.0 - s) * (1.0 - 2.0 * s) * a
            + 4.0 * s * (1.0 - s) * m
            - s * (1.0 - 2.0 * s) * b
            for a, m, b in zip(
                self.controls[k],
                self.middle_controls[k],
                self.controls[k + 1],
                strict=True,
            )
        )

    @_equation("EQ-CTL-COL-001")
    def costate(self, time: float) -> Vector:
        """Return the costate by linear interpolation between the midpoints.

        References:
            [EQ-CTL-COL-001]. The multipliers belong to the midpoints.

        """
        k, h, s = self._place(time)
        if len(self.costates) == 1:
            return self.costates[0]
        j = min(max(k if s >= 0.5 else k - 1, 0), len(self.costates) - 2)
        first = 0.5 * (self.times[j] + self.times[j + 1])
        second = 0.5 * (self.times[j + 1] + self.times[j + 2])
        w = (self.times[k] + s * h - first) / (second - first)
        return tuple(
            (1.0 - w) * a + w * b
            for a, b in zip(self.costates[j], self.costates[j + 1], strict=True)
        )


class _Transcription:
    """The recorded interval and the places of its variables.

    References:
        [EQ-CTL-COL-001].

    """

    @_equation("EQ-CTL-COL-001")
    @_source("REF-KELLY-2017", where=None, relation="background")
    def __init__(self, problem: OptimalControlProblem) -> None:
        """Record defect, cost, path constraints and terminal functions.

        References:
            [EQ-CTL-COL-001], [REF-KELLY-2017].

        """
        self.problem = problem
        self.n, self.m = len(problem.initial), problem.controls
        self.width = 2 * self.n + 3 * self.m + 1
        self.paths = 0
        inputs = 2 + self.width
        self.interval = trace_program(self._interval, inputs)
        self.slope = self.interval.jacobian(range(2, inputs))
        outputs = len(self.interval.outputs)
        total = trace_program(
            lambda z: sum(
                a * b
                for a, b in zip(
                    self.interval.evaluate(z[:inputs]), z[inputs:], strict=True
                )
            ),
            inputs + outputs,
        )
        gradient = total.gradient()
        wanted = Program(
            gradient.graph, inputs + outputs, gradient.outputs[2:inputs], False
        )
        self.curvature = wanted.jacobian(range(2, inputs))
        self.held = 0
        self.end = trace_program(self._end, 1 + self.n)
        self.held = len(self.end.outputs) - 1
        self.end_slope = self.end.jacobian()
        count = 1 + self.n
        last = trace_program(
            lambda z: sum(
                a * b
                for a, b in zip(self.end.evaluate(z[:count]), z[count:], strict=True)
            ),
            count + self.held + 1,
        )
        gradient = last.gradient()
        wanted = Program(
            gradient.graph, count + self.held + 1, gradient.outputs[:count], False
        )
        self.end_curvature = wanted.jacobian(range(count))
        self.rate = trace_program(
            lambda z: (
                *problem.rates(z[0], z[1 : 1 + self.n], z[1 + self.n :]),
                problem.running(z[0], z[1 : 1 + self.n], z[1 + self.n :]),
            ),
            1 + self.n + self.m,
        )

    @_equation("EQ-CTL-COL-001")
    def _interval(self, z: Sequence[Any]) -> tuple[Any, ...]:
        """Return defects, path constraints and cost of one interval.

        The inputs are start and width as fractions of the duration, the states
        and controls at the ends and in the middle, and the duration.

        References:
            [EQ-CTL-COL-001]. The formulas of Hermite and Simpson.

        """
        n, m, problem = self.n, self.m, self.problem
        at, wide = z[0], z[1]
        x0, u0 = z[2 : 2 + n], z[2 + n : 2 + n + m]
        um = z[2 + n + m : 2 + n + 2 * m]
        x1 = z[2 + n + 2 * m : 2 + 2 * n + 2 * m]
        u1 = z[2 + 2 * n + 2 * m : 2 + 2 * n + 3 * m]
        total = z[-1]
        h = wide * total
        t0 = at * total
        tm, t1 = t0 + 0.5 * h, t0 + h
        f0, f1 = problem.rates(t0, x0, u0), problem.rates(t1, x1, u1)
        xm = [
            0.5 * (a + b) + 0.125 * h * (c - d)
            for a, b, c, d in zip(x0, x1, f0, f1, strict=True)
        ]
        fm = problem.rates(tm, xm, um)
        sixth = h * (1.0 / 6.0)
        defects = [
            b - a - sixth * (c + 4.0 * d + e)
            for a, b, c, d, e in zip(x0, x1, f0, fm, f1, strict=True)
        ]
        cost = sixth * (
            problem.running(t0, x0, u0)
            + 4.0 * problem.running(tm, xm, um)
            + problem.running(t1, x1, u1)
        )
        limits: list[Any] = []
        if problem.path_constraint is not None:
            limits = [
                *problem.path_constraint(t0, x0, u0),
                *problem.path_constraint(tm, xm, um),
                *problem.path_constraint(t1, x1, u1),
            ]
        if problem.state_bounds is not None:
            for x, (low, high) in zip(xm, problem.state_bounds, strict=True):
                if low > -math.inf:
                    limits.append(low - x)
                if high < math.inf:
                    limits.append(x - high)
        self.paths = len(limits)
        return (*defects, *limits, cost)

    @_equation("EQ-CTL-OCP-001")
    def _end(self, z: Sequence[Any]) -> tuple[Any, ...]:
        """Return the terminal constraints and the terminal cost.

        References:
            [EQ-CTL-OCP-001]. The functions of the user are recorded.

        """
        problem = self.problem
        held = (
            []
            if problem.terminal_constraint is None
            else list(problem.terminal_constraint(z[0], z[1:]))
        )
        cost = (
            0.0 if problem.terminal_cost is None else problem.terminal_cost(z[0], z[1:])
        )
        return (*held, cost)


class _Grid:
    """The finite optimization problem on one grid.

    References:
        [EQ-CTL-COL-001].

    """

    @_equation("EQ-CTL-COL-001")
    def __init__(self, parts: _Transcription, fractions: Sequence[float]) -> None:
        """Lay out the variables.

        The first state is no variable. The unknowns are ``u_0`` and then
        ``um_k``, ``x_(k+1)``, ``u_(k+1)`` for every interval, and the duration if
        it is free.

        References:
            [EQ-CTL-COL-001]. No equation is evaluated.

        """
        self.parts = parts
        self.fractions = list(fractions)
        n, m = parts.n, parts.m
        self.count = len(fractions) - 1
        low, high = parts.problem.span
        self.free = low < high
        self.size = m + self.count * (n + 2 * m) + int(self.free)
        self.total = low
        self.initial = [float(v) for v in parts.problem.initial]
        self.places: list[list[int | None]] = []
        for k in range(self.count):
            base = m + k * (n + 2 * m)
            before = base - m - n
            first: list[int | None] = (
                [None] * n if k == 0 else [before + i for i in range(n)]
            )
            self.places.append(
                [
                    *first,
                    *range(base - m, base + 2 * m + n),
                    self.size - 1 if self.free else None,
                ]
            )

    @_equation("EQ-CTL-COL-001")
    def point(self, z: Sequence[float], k: int) -> list[float]:
        """Return the inputs of the recorded interval ``k``.

        References:
            [EQ-CTL-COL-001]. The variables are gathered.

        """
        total = z[-1] if self.free else self.total
        n = self.parts.n
        values = [
            (self.initial[i] if i < n else total) if place is None else z[place]
            for i, place in enumerate(self.places[k])
        ]
        at = self.fractions[k]
        return [at, self.fractions[k + 1] - at, *values]

    @_equation("EQ-CTL-COL-001")
    def last(self, z: Sequence[float]) -> list[float]:
        """Return the inputs of the terminal functions.

        References:
            [EQ-CTL-COL-001]. The variables are gathered.

        """
        point = self.point(z, self.count - 1)
        n, m = self.parts.n, self.parts.m
        return [point[-1], *point[2 + n + 2 * m : 2 + 2 * n + 2 * m]]

    @_equation("EQ-CTL-COL-001")
    def last_places(self) -> list[int | None]:
        """Return the places of the inputs of the terminal functions.

        References:
            [EQ-CTL-COL-001]. No equation is evaluated.

        """
        place = self.places[-1]
        n, m = self.parts.n, self.parts.m
        return [place[-1], *place[n + 2 * m : 2 * n + 2 * m]]

    @_equation("EQ-CTL-COL-001")
    def values(self, z: Sequence[float]) -> list[list[float]]:
        """Return all outputs of all intervals and of the end.

        References:
            [EQ-CTL-COL-001]. The recorded programs are evaluated.

        """
        rows = [
            [float(v) for v in self.parts.interval.evaluate(self.point(z, k))]
            for k in range(self.count)
        ]
        rows.append([float(v) for v in self.parts.end.evaluate(self.last(z))])
        return rows

    @_equation("EQ-CTL-COL-001")
    def problem(self) -> SparseNonlinearProblem:
        """Return the optimization problem with sparse exact derivatives.

        References:
            [EQ-CTL-COL-001]. Defects are equalities, path constraints
            inequalities.

        """
        parts = self.parts
        n, m, paths, held = parts.n, parts.m, parts.paths, parts.held
        width = parts.width
        outputs = n + paths + 1
        kept: dict[str, tuple[tuple[float, ...], Any]] = {}

        @_equation("EQ-CTL-COL-001")
        def once(name: str, z: Sequence[float], make: Callable[[], Any]) -> Any:
            """Return a value that is formed once per point.

            References:
                [EQ-CTL-COL-001]. No equation is evaluated.

            """
            key = tuple(z)
            if name not in kept or kept[name][0] != key:
                kept[name] = (key, make())
            return kept[name][1]

        @_equation("EQ-CTL-COL-001")
        def all_values(z: Sequence[float]) -> list[list[float]]:
            """Return the outputs of all recorded functions.

            References:
                [EQ-CTL-COL-001]. The values are shared by the callbacks.

            """
            found: list[list[float]] = once("values", z, lambda: self.values(z))
            return found

        @_equation("EQ-CTL-COL-001")
        def slopes(z: Sequence[float]) -> list[list[float]]:
            """Return the first derivatives of all recorded functions.

            References:
                [EQ-CTL-COL-001]. The derivatives are shared by the callbacks.

            """
            found: list[list[float]] = once(
                "slopes",
                z,
                lambda: [
                    *(
                        [float(v) for v in parts.slope.evaluate(self.point(z, k))]
                        for k in range(self.count)
                    ),
                    [float(v) for v in parts.end_slope.evaluate(self.last(z))],
                ],
            )
            return found

        ends = self.last_places()

        @_equation("EQ-CTL-COL-001")
        def gradient(z: Sequence[float]) -> list[float]:
            """Return the gradient of the cost.

            References:
                [EQ-CTL-COL-001]. The rows of the cost are added.

            """
            total = [0.0] * self.size
            table = slopes(z)
            for places, row in zip(self.places, table[:-1], strict=True):
                for j, place in enumerate(places):
                    if place is not None:
                        total[place] += row[width * (outputs - 1) + j]
            for j, place in enumerate(ends):
                if place is not None:
                    total[place] += table[-1][(1 + n) * held + j]
            return total

        @_equation("EQ-CTL-COL-001")
        def jacobian(z: Sequence[float], first: int, count: int, end: bool) -> Any:
            """Return the derivative of some rows of every interval.

            References:
                [EQ-CTL-COL-001]. The blocks are placed.

            """
            entries = []
            table = slopes(z)
            for k, (places, row) in enumerate(
                zip(self.places, table[:-1], strict=True)
            ):
                for i in range(count):
                    for j, place in enumerate(places):
                        value = row[width * (first + i) + j]
                        if place is not None and (first + i, j) in shape:
                            entries.append((k * count + i, place, value))
            rows = self.count * count
            if end:
                for i in range(held):
                    for j, place in enumerate(ends):
                        if place is not None:
                            value = table[-1][(1 + n) * i + j]
                            entries.append((rows + i, place, value))
                rows += held
            return from_triplets((rows, self.size), entries)

        # Entries that are zero for every point are left out.
        shape = {
            (i, j)
            for i in range(outputs)
            for j in range(width)
            if not _is_zero(parts.slope, width * i + j)
        }
        curved = [
            (i, j)
            for i in range(width)
            for j in range(width)
            if not _is_zero(parts.curvature, width * i + j)
        ]

        @_equation("EQ-CTL-COL-001")
        def hessian(
            z: Sequence[float],
            weights: Callable[[int], Sequence[float]],
            end: Sequence[float],
        ) -> Any:
            """Return the second derivative of a weighted sum of all outputs.

            References:
                [EQ-CTL-COL-001]. The blocks are added.

            """
            entries = []
            for k, places in enumerate(self.places):
                flat = parts.curvature.evaluate([*self.point(z, k), *weights(k)])
                for i, j in curved:
                    a, b = places[i], places[j]
                    if a is not None and b is not None:
                        entries.append((a, b, float(flat[width * i + j])))
            flat = parts.end_curvature.evaluate([*self.last(z), *end])
            for i, a in enumerate(ends):
                for j, b in enumerate(ends):
                    if a is not None and b is not None:
                        entries.append((a, b, float(flat[(1 + n) * i + j])))
            return from_triplets((self.size, self.size), entries)

        blank = [0.0] * outputs
        equality = SparseConstraintBlock(
            kind="equality",
            size=self.count * n + held,
            value=lambda z: [
                *(v for row in all_values(z)[:-1] for v in row[:n]),
                *all_values(z)[-1][:held],
            ],
            jacobian=lambda z: jacobian(z, 0, n, True),
            hessian=lambda z, w: hessian(
                z,
                lambda k: [*w[k * n : (k + 1) * n], *([0.0] * (paths + 1))],
                [*w[self.count * n :], 0.0],
            ),
            name="collocation",
        )
        inequality = None
        if paths:
            inequality = SparseConstraintBlock(
                kind="inequality",
                size=self.count * paths,
                value=lambda z: [
                    v for row in all_values(z)[:-1] for v in row[n : n + paths]
                ],
                jacobian=lambda z: jacobian(z, n, paths, False),
                hessian=lambda z, w: hessian(
                    z,
                    lambda k: [
                        *([0.0] * n),
                        *w[k * paths : (k + 1) * paths],
                        0.0,
                    ],
                    [0.0] * (held + 1),
                ),
                name="path",
            )
        lower, upper = [-math.inf] * self.size, [math.inf] * self.size
        controls = parts.problem.control_bounds
        states = parts.problem.state_bounds
        for places in self.places:
            groups = (
                (places[n : n + 2 * m], controls),
                (places[n + 2 * m : 2 * n + 2 * m], states),
                (places[2 * n + 2 * m : 2 * n + 3 * m], controls),
            )
            for group, bounds in groups:
                if bounds is not None:
                    for i, place in enumerate(group):
                        if place is not None:
                            low, high = bounds[i % len(bounds)]
                            lower[place], upper[place] = low, high
        if self.free:
            lower[-1], upper[-1] = parts.problem.span
        return SparseNonlinearProblem(
            dimension=self.size,
            objective=lambda z: math.fsum(row[-1] for row in all_values(z)),
            gradient=gradient,
            hessian=lambda z: hessian(
                z, lambda k: [*blank[:-1], 1.0], [*([0.0] * held), 1.0]
            ),
            equality=equality,
            inequality=inequality,
            lower=lower,
            upper=upper,
            name="optimal control",
        )

    @_equation("EQ-CTL-COL-001")
    def start(self, guess: Guess, duration: float) -> list[float]:
        """Return the variables of a first guess.

        References:
            [EQ-CTL-COL-001]. The guess is sampled on the grid.

        """
        z = [float(v) for v in guess(self.fractions[0])[1]]
        for a, b in zip(self.fractions, self.fractions[1:], strict=False):
            z += [float(v) for v in guess(0.5 * (a + b))[1]]
            x, u = guess(b)
            z += [*map(float, x), *map(float, u)]
        return [*z, duration] if self.free else z

    @_equation("EQ-CTL-COL-001")
    def multipliers(self, found: ControlSolution | None) -> list[float] | None:
        """Return multipliers for this grid from the solution on another one.

        References:
            [EQ-CTL-COL-001]. The costate is evaluated in the middle of the
            intervals.

        """
        if found is None:
            return None
        values = []
        for a, b in zip(self.fractions, self.fractions[1:], strict=False):
            values += [-v for v in found.costate(0.5 * (a + b) * found.duration)]
        return [*values, *found.terminal_multipliers]

    @_equation("EQ-CTL-COL-001")
    @_equation("EQ-CTL-COL-002")
    def solution(
        self,
        z: Sequence[float],
        multipliers: Sequence[float],
        outcome: tuple[bool, bool, str, int],
        smallest: float,
    ) -> tuple[ControlSolution, list[float]]:
        """Return the solution with the error of every interval.

        Args:
            z: The variables.
            multipliers: The multipliers of the defects and terminal constraints.
            outcome: What the optimizer said.
            smallest: The smallest cost against which errors of it are measured.

        Equation:
            [EQ-CTL-COL-001], [EQ-CTL-COL-002].

        References:
            [EQ-CTL-COL-001], [EQ-CTL-COL-002]. The residual of the differential
            equation and the running cost are integrated over each interval by a
            Gauss rule.

        """
        parts = self.parts
        n, m = parts.n, parts.m
        total = float(z[-1]) if self.free else self.total
        times = [f * total for f in self.fractions]
        states, controls = [tuple(self.initial)], [tuple(map(float, z[:m]))]
        middles = []
        for k in range(self.count):
            values = self.point(z, k)[2:]
            middles.append(tuple(values[n + m : n + 2 * m]))
            states.append(tuple(values[n + 2 * m : 2 * n + 2 * m]))
            controls.append(tuple(values[2 * n + 2 * m : 2 * n + 3 * m]))
        slopes = [
            tuple(float(v) for v in parts.rate.evaluate([t, *x, *u])[:n])
            for t, x, u in zip(times, states, controls, strict=True)
        ]
        parts_of_cost = [row[-1] for row in self.values(z)]
        held = parts.held
        costates = [
            tuple(-v for v in multipliers[k * n : (k + 1) * n])
            for k in range(self.count)
        ]
        found = ControlSolution(
            times=tuple(times),
            states=tuple(states),
            controls=tuple(controls),
            middle_controls=tuple(middles),
            costates=tuple(costates),
            terminal_multipliers=tuple(multipliers[len(multipliers) - held :])
            if held
            else (),
            cost=math.fsum(parts_of_cost),
            error=0.0,
            converged=outcome[0],
            minimum=outcome[1],
            message=outcome[2],
            iterations=outcome[3],
            _slopes=tuple(slopes),
        )
        sizes = [
            1.0 + max(max(abs(x[i]) for x in states), max(abs(v[i]) for v in slopes))
            for i in range(n)
        ]
        spent = max(math.fsum(map(abs, parts_of_cost)), smallest)
        errors = []
        root = math.sqrt(0.6)
        rule = ((0.5 - 0.5 * root, 5.0), (0.5, 8.0), (0.5 + 0.5 * root, 5.0))
        for k in range(self.count):
            h = times[k + 1] - times[k]
            residual = [0.0] * n
            running = 0.0
            # Each half has its own rule, because the residual is zero in the
            # middle.
            for half in (0.0, 0.5):
                for node, weight in rule:
                    s = half + 0.5 * node
                    t = times[k] + s * h
                    pairs = [
                        _cubic(a, b, c, d, h, s)
                        for a, b, c, d in zip(
                            states[k],
                            states[k + 1],
                            slopes[k],
                            slopes[k + 1],
                            strict=True,
                        )
                    ]
                    u = found.control(min(max(t, times[0]), times[-1]))
                    *rates, price = parts.rate.evaluate(
                        [t, *(v for v, _ in pairs), *u]
                    )
                    for i, (pair, rate) in enumerate(zip(pairs, rates, strict=True)):
                        gap = abs(pair[1] - float(rate))
                        residual[i] += h * weight / 36.0 * gap
                    running += h * weight / 36.0 * float(price)
            errors.append(
                max(
                    abs(running - parts_of_cost[k]) / spent,
                    *(v / size for v, size in zip(residual, sizes, strict=True)),
                )
            )
        return found, errors


@_equation("EQ-CTL-COL-001")
def _is_zero(program: Program, output: int) -> bool:
    """Return whether an output of a program is the constant zero.

    References:
        [EQ-CTL-COL-001]. No equation is evaluated.

    """
    graph = program.graph
    node = program.outputs[output]
    return graph.names[node] == "constant" and graph.data[node] == 0


@_equation("EQ-CTL-COL-002")
@_source("REF-BETTS-2010", where=None, relation="background")
def _refined(
    fractions: Sequence[float], errors: Sequence[float], tolerance: float
) -> list[float]:
    """Return a grid whose intervals should meet the tolerance.

    Equation:
        [EQ-CTL-COL-002].

    References:
        [EQ-CTL-COL-002], [REF-BETTS-2010].

    """
    grid = [fractions[0]]
    for a, b, error in zip(fractions, fractions[1:], errors, strict=False):
        pieces = 1
        # Intervals that barely pass are divided too: every grid costs a solution.
        if error > 0.1 * tolerance:
            pieces = min(4, max(2, math.ceil((2.0 * error / tolerance) ** 0.2)))
        grid += [a + (b - a) * i / pieces for i in range(1, pieces)]
        grid.append(b)
    return grid


@_equation("EQ-CTL-COL-001")
@_equation("EQ-CTL-COL-002")
@_source("REF-BETTS-2010", where=None, relation="background")
@_source("REF-KELLY-2017", where=None, relation="background")
def solve_by_collocation(
    problem: OptimalControlProblem,
    guess: Guess,
    *,
    duration: float | None = None,
    intervals: int = 12,
    tolerance: float = 1e-6,
    refinements: int = 6,
    optimizer_tolerance: float = 1e-9,
    max_iterations: int = 300,
) -> ControlSolution:
    """Solve an optimal control problem by collocation on an adapted grid.

    Args:
        problem: The problem.
        guess: State and control as functions of the fraction ``t/T`` of the
            duration, from zero to one. A straight line often suffices.
        duration: First guess of a free duration; the middle of its interval by
            default.
        intervals: Number of intervals of the first grid.
        tolerance: Largest error over an interval: of a state, relative to its
            typical size plus its largest value and rate, and of the running cost,
            relative to the cost.
        refinements: Largest number of finer grids.
        optimizer_tolerance: Tolerance of the optimality conditions.
        max_iterations: Iterations of the optimizer on one grid.

    Returns:
        The solution on the last grid. ``converged`` is false when the optimizer
        or the refinement stopped early.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-CTL-COL-001], [EQ-CTL-COL-002].

    References:
        [EQ-CTL-COL-001], [EQ-CTL-COL-002], [REF-BETTS-2010], [REF-KELLY-2017].

    """
    wanted = positive_real(tolerance, "tolerance")
    count = integer_at_least(intervals, "intervals", minimum=2)
    integer_at_least(refinements, "refinements", minimum=0)
    low, high = problem.span
    length = 0.5 * (low + high) if duration is None else float(duration)
    if not low <= length <= high:
        raise ValueError("duration lies outside the interval of the problem")
    units = ProblemUnits.of(problem, guess, length)
    parts = _Transcription(units.reduced(problem))
    length /= units.time
    fractions = [k / count for k in range(count + 1)]
    used = 0
    current = units.guess(guess)
    found: ControlSolution | None = None
    while True:
        grid = _Grid(parts, fractions)
        outcome = minimize_interior_point_sparse(
            grid.problem(),
            grid.start(current, length),
            equality_multipliers0=grid.multipliers(found),
            mu0=0.1 if found is None else 1e-4,
            slack_floor=1e-2 if found is None else 1e-5,
            tolerance=optimizer_tolerance,
            max_iterations=max_iterations,
            kkt_factorization=stage_solver(
                parts.n, parts.m, grid.count, grid.free, parts.held
            ),
        )
        used += outcome.iterations
        found, errors = grid.solution(
            outcome.x,
            outcome.equality_multipliers,
            (
                outcome.converged,
                bool(outcome.solves) and outcome.solves[-1].primal_shift == 0.0,
                outcome.message,
                used,
            ),
            optimizer_tolerance / wanted,
        )
        worst = max(errors)
        done = worst <= wanted
        found = _with_error(found, worst, outcome.converged and done)
        if done or not outcome.converged or refinements == 0:
            return converted(found, units)
        refinements -= 1
        fractions = _refined(fractions, errors, wanted)
        length = found.duration
        current = sampled(found)


@_equation("EQ-CTL-OCP-002")
def converted(
    found: ControlSolution, units: ProblemUnits, *, reduce: bool = False
) -> ControlSolution:
    """Return a solution in the units of the user, or without units.

    Args:
        found: The solution.
        units: The sizes of the problem.
        reduce: Divide by the sizes instead of multiplying with them.

    References:
        [EQ-CTL-OCP-002]. A change of units by powers of two, which is exact.

    """

    @_equation("EQ-CTL-OCP-002")
    def rows(values: Sequence[Vector], sizes: Vector) -> tuple[Vector, ...]:
        """Return vectors with every component in its new unit.

        References:
            [EQ-CTL-OCP-002]. A change of units.

        """
        factors = [1.0 / s for s in sizes] if reduce else sizes
        return tuple(
            tuple(v * a for v, a in zip(row, factors, strict=True)) for row in values
        )

    clock = units.time
    return ControlSolution(
        times=tuple(t / clock if reduce else t * clock for t in found.times),
        states=rows(found.states, units.states),
        controls=rows(found.controls, units.controls),
        middle_controls=rows(found.middle_controls, units.controls),
        costates=rows(found.costates, units.costates),
        terminal_multipliers=rows([found.terminal_multipliers], units.multipliers)[0],
        cost=found.cost / units.cost if reduce else found.cost * units.cost,
        error=found.error,
        converged=found.converged,
        minimum=found.minimum,
        message=found.message,
        iterations=found.iterations,
        _slopes=rows(found._slopes, tuple(s / clock for s in units.states)),
    )


@_equation("EQ-CTL-COL-002")
def _with_error(
    found: ControlSolution, error: float, converged: bool
) -> ControlSolution:
    """Return a solution with its error estimate.

    References:
        [EQ-CTL-COL-002]. No equation is evaluated.

    """
    values = {name: getattr(found, name) for name in ControlSolution.__slots__}
    return ControlSolution(**{**values, "error": error, "converged": converged})


@_equation("EQ-CTL-COL-001")
def sampled(found: ControlSolution) -> Guess:
    """Return a solution as the first guess for a finer grid.

    References:
        [EQ-CTL-COL-001]. The interpolants are evaluated.

    """
    total = found.duration
    return lambda s: (
        found.state(min(s * total, total)),
        found.control(min(s * total, total)),
    )
