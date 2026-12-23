"""Units in which the numbers of an optimal control problem are near one.

An optimizer compares residuals, steps and barriers with fixed numbers such as
``1e-9``. In metres, newtons and seconds these numbers mean something else than in
kilometres, kilonewtons and hours, and a problem would be solved in one system of
units and missed in another. Every solver of this package therefore works on a
problem with dimensionless variables and returns the solution in the units of the
user ([EQ-CTL-OCP-002]).

The sizes of the states come from the first guess, the sizes of the controls from
the guess, from their bounds and from the motion they have to cause. All factors are
powers of two, so that the conversion has no rounding error, and the same problem in
units that differ by powers of two gives the same digits.

Main entry points:
    ``ProblemUnits``: the sizes of a problem, and the problem without units.

Assumptions:
    The guess shows the order of magnitude of the states that it moves.

Common pitfalls:
    - A state that is zero in the guess is measured through the equation of motion.
      If it is coupled to nothing, its size is taken as one.

References:
    [EQ-CTL-OCP-002], [REF-BETTS-2010].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.control.problem import OptimalControlProblem
from uncertis.numerics.autodiff.graph import trace_program

__all__ = ["ProblemUnits"]

Vector = tuple[float, ...]
Guess = Callable[[float], tuple[Sequence[float], Sequence[float]]]

_SAMPLES = 8


@_equation("EQ-CTL-OCP-002")
def nearest_power(value: float) -> float:
    """Return the power of two nearest to a positive number, one for others.

    References:
        [EQ-CTL-OCP-002]. The factors are exact.

    """
    if not 0.0 < value < math.inf:
        return 1.0
    return 2.0 ** min(max(round(math.log2(value)), -1000), 1000)


@_equation("EQ-CTL-OCP-002")
def _times(values: Sequence[Any], factors: Sequence[float]) -> list[Any]:
    """Return products, without an operation where the factor is one.

    References:
        [EQ-CTL-OCP-002]. A change of units.

    """
    return [v if a == 1.0 else v * a for v, a in zip(values, factors, strict=True)]


@_equation("EQ-CTL-OCP-002")
def _reach(slopes: Sequence[float], sizes: Sequence[float]) -> float:
    """Return ``sum |df/dz_j| s_j``, the change of a function over all sizes.

    References:
        [EQ-CTL-OCP-002]. The first order of a function is summed.

    """
    return math.fsum(abs(a) * b for a, b in zip(slopes, sizes, strict=True))


class _Samples:
    """Values and derivatives of the functions of a problem along a guess.

    References:
        [EQ-CTL-OCP-002].

    """

    @_equation("EQ-CTL-OCP-002")
    def __init__(
        self, problem: OptimalControlProblem, guess: Guess, duration: float
    ) -> None:
        """Evaluate everything at some times of the guess.

        A time at which a function is not defined is left out.

        References:
            [EQ-CTL-OCP-002]. The derivatives are exact.

        """
        n, m = len(problem.initial), problem.controls
        self.n, self.m = n, m
        inputs = 1 + n + m

        @_equation("EQ-CTL-OCP-002")
        def functions(z: Sequence[Any]) -> tuple[Any, ...]:
            """Return rates, path constraints and running cost.

            References:
                [EQ-CTL-OCP-002]. The functions of the user are recorded.

            """
            t, x, u = z[0], z[1 : 1 + n], z[1 + n :]
            path = problem.path_constraint
            limits = () if path is None else tuple(path(t, x, u))
            return (*problem.rates(t, x, u), *limits, problem.running(t, x, u))

        @_equation("EQ-CTL-OCP-002")
        def end(z: Sequence[Any]) -> tuple[Any, ...]:
            """Return terminal constraints and terminal cost.

            References:
                [EQ-CTL-OCP-002]. The functions of the user are recorded.

            """
            held = problem.terminal_constraint
            cost = problem.terminal_cost
            return (
                *(() if held is None else held(z[0], z[1:])),
                0.0 if cost is None else cost(z[0], z[1:]),
            )

        interval, last = trace_program(functions, inputs), trace_program(end, 1 + n)
        self.paths = len(interval.outputs) - n - 1
        self.held = len(last.outputs) - 1
        slopes, last_slopes = interval.jacobian(), last.jacobian()
        self.points: list[list[float]] = []
        self.values: list[list[float]] = []
        self.slopes: list[list[list[float]]] = []
        for k in range(_SAMPLES + 1):
            x, u = guess(k / _SAMPLES)
            point = [duration * k / _SAMPLES, *map(float, x), *map(float, u)]
            self.points.append(point)
            try:
                values = [float(v) for v in interval.evaluate(point)]
                flat = [float(v) for v in slopes.evaluate(point)]
            except (ArithmeticError, ValueError):
                continue
            if all(map(math.isfinite, (*values, *flat))):
                self.values.append(values)
                self.slopes.append(
                    [flat[i : i + inputs] for i in range(0, len(flat), inputs)]
                )
        self.end: list[float] = []
        self.end_slopes: list[list[float]] = []
        try:
            point = [duration, *self.points[-1][1 : 1 + n]]
            end_values = [float(v) for v in last.evaluate(point)]
            flat = [float(v) for v in last_slopes.evaluate(point)]
        except (ArithmeticError, ValueError):
            return
        if all(map(math.isfinite, (*end_values, *flat))):
            self.end = end_values
            self.end_slopes = [
                flat[i : i + 1 + n] for i in range(0, len(flat), 1 + n)
            ]

    @_equation("EQ-CTL-OCP-002")
    def largest_slope(self, output: int, variable: int) -> float:
        """Return the largest derivative of an output along the guess.

        References:
            [EQ-CTL-OCP-002]. The samples are compared.

        """
        return max((abs(rows[output][variable]) for rows in self.slopes), default=0.0)


@_equation("EQ-CTL-OCP-002")
def _state_sizes(
    problem: OptimalControlProblem, samples: _Samples, duration: float
) -> list[float]:
    """Return the sizes of the states, zero where nothing is known.

    References:
        [EQ-CTL-OCP-002]. A state without a size in the guess is as large as it must
        be to change a known one within the duration.

    """
    n = samples.n
    sizes = [
        max(abs(float(problem.initial[i])), *(abs(p[1 + i]) for p in samples.points))
        for i in range(n)
    ]
    # A target that the guess misses gives a size too.
    for value, slopes in zip(samples.end[:-1], samples.end_slopes, strict=False):
        for i in range(n):
            if sizes[i] == 0.0 and slopes[1 + i] != 0.0:
                sizes[i] = abs(value / slopes[1 + i])
    for _ in range(n):
        if all(sizes):
            break
        found = list(sizes)
        for j in range(n):
            if sizes[j] > 0.0:
                continue
            others = [i for i in range(n) if i != j and sizes[i] > 0.0]
            moved = [
                sizes[i] / (duration * samples.largest_slope(i, 1 + j))
                for i in others
                if samples.largest_slope(i, 1 + j) > 0.0
            ]
            driven = [duration * abs(row[j]) for row in samples.values]
            driven += [
                duration * samples.largest_slope(j, 1 + i) * sizes[i] for i in others
            ]
            found[j] = min(moved) if moved else max(driven, default=0.0)
        if found == sizes:
            break
        sizes = found
    return sizes


@_equation("EQ-CTL-OCP-002")
def _control_sizes(
    problem: OptimalControlProblem,
    samples: _Samples,
    duration: float,
    states: Sequence[float],
) -> list[float]:
    """Return the sizes of the controls.

    References:
        [EQ-CTL-OCP-002]. A control must be able to change the states within the
        duration, but it does not exceed its bounds.

    """
    n = samples.n
    sizes = []
    for j in range(samples.m):
        place = 1 + n + j
        guessed = max(abs(p[place]) for p in samples.points)
        needed = [
            states[i] / (duration * samples.largest_slope(i, place))
            for i in range(n)
            if samples.largest_slope(i, place) > 0.0
        ]
        size = max(guessed, min(needed, default=0.0))
        if problem.control_bounds is not None:
            ends = [abs(v) for v in problem.control_bounds[j] if math.isfinite(v)]
            limit = max(ends, default=0.0)
            if limit > 0.0:
                size = min(size, limit) if size > 0.0 else limit
        sizes.append(size)
    return sizes


@_equation("EQ-CTL-OCP-002")
def _cost_size(
    problem: OptimalControlProblem,
    samples: _Samples,
    duration: float,
    sizes: Sequence[float],
) -> float:
    """Return the size of the cost.

    Args:
        problem: The problem.
        samples: Its functions along the guess.
        duration: Length of the time span.
        sizes: Sizes of the time, the states and the controls.

    References:
        [EQ-CTL-OCP-002]. The cost along the guess, its first order over all sizes,
        or its value after a step of these sizes.

    """
    found = [duration * abs(row[-1]) for row in samples.values]
    found += [duration * _reach(rows[-1], sizes) for rows in samples.slopes]
    if samples.end:
        found.append(abs(samples.end[-1]))
        found.append(_reach(samples.end_slopes[-1], sizes[: 1 + samples.n]))
    if max(found, default=0.0) > 0.0:
        return max(found)
    n = samples.n
    for point in samples.points:
        away = [a + b for a, b in zip(point, sizes, strict=True)]
        try:
            running = float(problem.running(point[0], away[1 : 1 + n], away[1 + n :]))
        except (ArithmeticError, ValueError, TypeError):
            continue
        if 0.0 < abs(running) < math.inf:
            return duration * abs(running)
    return 1.0


@dataclass(frozen=True, slots=True)
class ProblemUnits:
    """The sizes by which the variables of a problem are divided.

    Attributes:
        states: Size of every state.
        controls: Size of every control.
        time: Size of the time.
        cost: Size of the cost.
        terminal: Size of every terminal constraint.
        path: Size of every path constraint.

    References:
        [EQ-CTL-OCP-002], [REF-BETTS-2010].

    """

    states: Vector
    controls: Vector
    time: float
    cost: float
    terminal: Vector
    path: Vector

    @classmethod
    @_equation("EQ-CTL-OCP-002")
    @_source("REF-BETTS-2010", where=None, relation="background")
    def of(
        cls, problem: OptimalControlProblem, guess: Guess, duration: float
    ) -> ProblemUnits:
        """Return the sizes of a problem near a guess, as powers of two.

        Args:
            problem: The problem.
            guess: State and control as functions of the fraction of the duration.
            duration: First guess of the duration.

        Equation:
            [EQ-CTL-OCP-002].

        References:
            [EQ-CTL-OCP-002], [REF-BETTS-2010].

        """
        samples = _Samples(problem, guess, duration)
        n = samples.n
        states = [v or 1.0 for v in _state_sizes(problem, samples, duration)]
        controls = [
            v or 1.0 for v in _control_sizes(problem, samples, duration, states)
        ]
        sizes = [duration, *states, *controls]
        path = [
            max((_reach(rows[k], sizes) for rows in samples.slopes), default=0.0)
            or max((abs(row[k]) for row in samples.values), default=0.0)
            for k in range(n, n + samples.paths)
        ]
        terminal = [
            _reach(rows, sizes[: 1 + n]) or abs(value)
            for value, rows in zip(samples.end, samples.end_slopes, strict=True)
        ][:-1] or [1.0] * samples.held
        return cls(
            states=tuple(map(nearest_power, states)),
            controls=tuple(map(nearest_power, controls)),
            time=nearest_power(duration),
            cost=nearest_power(_cost_size(problem, samples, duration, sizes)),
            terminal=tuple(map(nearest_power, terminal)),
            path=tuple(map(nearest_power, path)),
        )

    @_equation("EQ-CTL-OCP-002")
    def reduced(self, problem: OptimalControlProblem) -> OptimalControlProblem:
        """Return the problem for the variables divided by their sizes.

        Equation:
            [EQ-CTL-OCP-002].

        References:
            [EQ-CTL-OCP-002]. Every function is evaluated in the units of the user.

        """
        clock = self.time
        rate = [clock / v for v in self.states]
        running, final = problem.running_cost, problem.terminal_cost
        held, path = problem.terminal_constraint, problem.path_constraint
        low, high = problem.span
        fixed = not isinstance(problem.duration, tuple)

        @_equation("EQ-CTL-OCP-002")
        def bounds(
            given: Sequence[tuple[float, float]] | None, sizes: Vector
        ) -> list[tuple[float, float]] | None:
            """Return intervals for the divided variables.

            References:
                [EQ-CTL-OCP-002]. A change of units.

            """
            if given is None:
                return None
            return [(a / s, b / s) for (a, b), s in zip(given, sizes, strict=True)]

        return OptimalControlProblem(
            dynamics=lambda t, x, u: _times(
                problem.rates(
                    t * clock, _times(x, self.states), _times(u, self.controls)
                ),
                rate,
            ),
            initial=[
                float(v) / s for v, s in zip(problem.initial, self.states, strict=True)
            ],
            controls=problem.controls,
            duration=low / clock if fixed else (low / clock, high / clock),
            running_cost=None
            if running is None
            else lambda t, x, u: (
                running(t * clock, _times(x, self.states), _times(u, self.controls))
                * (clock / self.cost)
            ),
            terminal_cost=None
            if final is None
            else lambda t, x: (
                final(t * clock, _times(x, self.states)) * (1.0 / self.cost)
            ),
            terminal_constraint=None
            if held is None
            else lambda t, x: _divided(
                held(t * clock, _times(x, self.states)), self.terminal
            ),
            path_constraint=None
            if path is None
            else lambda t, x, u: _divided(
                path(t * clock, _times(x, self.states), _times(u, self.controls)),
                self.path,
            ),
            control_bounds=bounds(problem.control_bounds, self.controls),
            state_bounds=bounds(problem.state_bounds, self.states),
        )

    @_equation("EQ-CTL-OCP-002")
    def guess(self, guess: Guess) -> Guess:
        """Return a guess for the divided variables.

        References:
            [EQ-CTL-OCP-002]. A change of units.

        """

        @_equation("EQ-CTL-OCP-002")
        def divided(fraction: float) -> tuple[Sequence[float], Sequence[float]]:
            """Return state and control without units.

            References:
                [EQ-CTL-OCP-002]. A change of units.

            """
            x, u = guess(fraction)
            return (
                [float(v) / s for v, s in zip(x, self.states, strict=True)],
                [float(v) / s for v, s in zip(u, self.controls, strict=True)],
            )

        return divided

    @property
    @_equation("EQ-CTL-OCP-002")
    def costates(self) -> Vector:
        """Return the sizes of the costates.

        References:
            [EQ-CTL-OCP-002]. A costate is a cost per state.

        """
        return tuple(self.cost / v for v in self.states)

    @property
    @_equation("EQ-CTL-OCP-002")
    def multipliers(self) -> Vector:
        """Return the sizes of the multipliers of the terminal constraints.

        References:
            [EQ-CTL-OCP-002]. A multiplier is a cost per constraint.

        """
        return tuple(self.cost / v for v in self.terminal)


@_equation("EQ-CTL-OCP-002")
def _divided(values: Sequence[Any], sizes: Vector) -> list[Any]:
    """Return constraints divided by their sizes.

    References:
        [EQ-CTL-OCP-002]. A change of units.

    """
    return _times(list(values), [1.0 / s for s in sizes])
