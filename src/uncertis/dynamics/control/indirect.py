"""Optimal control by the conditions of Pontryagin and multiple shooting.

An optimal motion is a solution of a boundary value problem for the state and the
costate, in which the control makes the Hamiltonian ``H = L + p'f`` stationary
([EQ-CTL-PMP-001]). Here the user does not have to derive anything. The equations
follow from the recorded problem, and the condition ``H_u = 0`` is differentiated
once in time, which turns the control into a further state with its own
differential equation ([EQ-CTL-PMP-002]). The Taylor integrator solves the
equations and their derivative to rounding, and Newton's method closes the
boundary conditions ([EQ-CTL-PMP-003]).

The method needs a good approximation, which collocation provides. In return its
result has twelve or more correct digits and is independent of the grid of the
direct method, so that each checks the other.

Main entry points:
    ``solve_extremal``: the extremal near an approximate solution.

Assumptions:
    No bound or path constraint is active, and ``H_uu`` is positive definite.

Common pitfalls:
    - The conditions are necessary. ``ControlSolution.minimum`` says whether the
      discrete problem has positive curvature at its solution.

References:
    [EQ-CTL-PMP-001], [EQ-CTL-PMP-002], [EQ-CTL-PMP-003],
    [REF-BRYSON-HO-1975].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.control.direct import ControlSolution, converted, sampled
from uncertis.dynamics.control.problem import OptimalControlProblem
from uncertis.dynamics.control.riccati import divided
from uncertis.dynamics.control.scaling import ProblemUnits
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.ode.taylor_series import TaylorFlow, TaylorSolution

__all__ = ["Extremal", "solve_extremal"]

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Extremal:
    """A solution of the conditions of Pontryagin.

    Attributes:
        duration: The final time.
        initial_costate: Costate at the start; it is the gradient of the optimal
            cost with respect to the initial state.
        terminal_multipliers: Multipliers of the terminal constraints.
        cost: The value of the cost.
        residual: Largest violation of a boundary or matching condition, in units
            of the typical sizes of the variables.
        hamiltonian_change: Largest change of the Hamiltonian between the ends of
            the segments; it vanishes for a problem that does not depend on time.
        iterations: Newton steps.

    References:
        [EQ-CTL-PMP-001], [REF-BRYSON-HO-1975].

    """

    duration: float
    initial_costate: Vector
    terminal_multipliers: Vector
    cost: float
    residual: float
    hamiltonian_change: float
    iterations: int
    _pieces: tuple[TaylorSolution, ...] = field(repr=False)
    _units: ProblemUnits = field(repr=False)

    @_equation("EQ-CTL-PMP-001")
    def _at(self, time: float) -> Vector:
        """Return state, costate, control and cost at a time.

        Raises:
            ValueError: If the time lies outside the solution.

        References:
            [EQ-CTL-PMP-001]. The Taylor polynomials are evaluated.

        """
        if not 0.0 <= time <= self.duration:
            raise ValueError("the time is outside the solution")
        units = self._units
        clock = time / units.time
        for piece in self._pieces:
            if clock <= piece.times[-1]:
                break
        found = piece(min(max(clock, piece.times[0]), piece.times[-1]))
        sizes = (*units.states, *units.costates, *units.controls, units.cost)
        return tuple(v * a for v, a in zip(found, sizes, strict=True))

    @_equation("EQ-CTL-PMP-001")
    def state(self, time: float) -> Vector:
        """Return the state at a time.

        References:
            [EQ-CTL-PMP-001]. The Taylor polynomials are evaluated.

        """
        return self._at(time)[: len(self._units.states)]

    @_equation("EQ-CTL-PMP-001")
    def costate(self, time: float) -> Vector:
        """Return the costate at a time.

        References:
            [EQ-CTL-PMP-001]. The Taylor polynomials are evaluated.

        """
        n = len(self._units.states)
        return self._at(time)[n : 2 * n]

    @_equation("EQ-CTL-PMP-001")
    def control(self, time: float) -> Vector:
        """Return the control at a time.

        References:
            [EQ-CTL-PMP-001]. The Taylor polynomials are evaluated.

        """
        return self._at(time)[2 * len(self._units.states) : -1]


class _Conditions:
    """The recorded Hamiltonian system of a problem.

    References:
        [EQ-CTL-PMP-001], [EQ-CTL-PMP-002].

    """

    @_equation("EQ-CTL-PMP-001")
    @_equation("EQ-CTL-PMP-002")
    def __init__(self, problem: OptimalControlProblem) -> None:
        """Record the Hamiltonian, its derivatives and the terminal functions.

        References:
            [EQ-CTL-PMP-001], [EQ-CTL-PMP-002].

        """
        self.problem = problem
        n, m = len(problem.initial), problem.controls
        self.n, self.m = n, m
        self.hamiltonian = problem.hamiltonian()
        self.gradient = self.hamiltonian.gradient()
        size = 1 + 2 * n + m
        first = size - m
        slope = Program(self.gradient.graph, size, self.gradient.outputs[first:], False)
        self.curvature = slope.jacobian()
        self.flow = TaylorFlow(self.rates, 2 * n + m + 1)
        self.held = 0
        if problem.terminal_constraint is not None:
            probe = trace_program(
                lambda z: tuple(problem.terminal_constraint(z[0], z[1:])),  # type: ignore[misc]
                1 + n,
            )
            self.held = len(probe.outputs)
        self.end = trace_program(self._end, 1 + n + self.held)
        self.end_slope = self.end.gradient()
        self.end_curvature = self.end.hessian()

    @_equation("EQ-CTL-PMP-001")
    def _end(self, z: Sequence[Any]) -> Any:
        """Return ``phi + v'psi`` for the inputs ``(T, x, v)``.

        References:
            [EQ-CTL-PMP-001]. The terminal functions are recorded.

        """
        n, problem = self.n, self.problem
        t, x, v = z[0], z[1 : n + 1], z[n + 1 :]
        total = 0.0 if problem.terminal_cost is None else problem.terminal_cost(t, x)
        if problem.terminal_constraint is not None:
            for a, b in zip(v, problem.terminal_constraint(t, x), strict=True):
                total = total + a * b
        return total

    @_equation("EQ-CTL-PMP-001")
    @_equation("EQ-CTL-PMP-002")
    def rates(self, t: Any, y: Sequence[Any]) -> list[Any]:
        """Return the rates of state, costate, control and cost.

        References:
            [EQ-CTL-PMP-001], [EQ-CTL-PMP-002]. The control follows from
            ``H_uu u' = -(H_ut + H_ux x' + H_up p')``.

        """
        n, m = self.n, self.m
        x, p, u = y[:n], y[n : 2 * n], y[2 * n : 2 * n + m]
        point = [t, *x, *p, *u]
        slopes = self.gradient.evaluate(point)
        dx = list(slopes[n + 1 : 2 * n + 1])
        dp = [-v for v in slopes[1 : n + 1]]
        flat = self.curvature.evaluate(point)
        width = 1 + 2 * n + m
        rows = []
        right = []
        for i in range(m):
            row = flat[width * i : width * (i + 1)]
            total = -row[0]
            for a, b in zip(row[1 : 2 * n + 1], [*dx, *dp], strict=True):
                total = total - a * b
            rows.append(list(row[2 * n + 1 :]))
            right.append(total)
        # H_uu is positive definite, so elimination needs no pivoting.
        for k in range(m):
            for i in range(k + 1, m):
                factor = rows[i][k] / rows[k][k]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
                right[i] = right[i] - factor * right[k]
        du: list[Any] = [0.0] * m
        for i in reversed(range(m)):
            total = right[i]
            for j in range(i + 1, m):
                total = total - rows[i][j] * du[j]
            du[i] = total / rows[i][i]
        return [*dx, *dp, *du, self.problem.running(t, x, u)]

    @_equation("EQ-CTL-PMP-001")
    def value(self, t: float, y: Sequence[float]) -> float:
        """Return the Hamiltonian.

        References:
            [EQ-CTL-PMP-001]. The recorded program is evaluated.

        """
        return float(self.hamiltonian.evaluate([t, *y[: 2 * self.n + self.m]])[0])

    @_equation("EQ-CTL-PMP-001")
    def stationary(
        self, t: float, y: Sequence[float]
    ) -> tuple[list[float], list[list[float]]]:
        """Return ``H_u`` and its derivative with respect to ``(x, p, u)``.

        References:
            [EQ-CTL-PMP-001]. The recorded programs are evaluated.

        """
        n, m = self.n, self.m
        point = [t, *y[: 2 * n + m]]
        width = 1 + 2 * n + m
        slope = [float(v) for v in self.gradient.evaluate(point)][2 * n + 1 :]
        flat = [float(v) for v in self.curvature.evaluate(point)]
        return slope, [flat[width * i + 1 : width * (i + 1)] for i in range(m)]


@_equation("EQ-CTL-PMP-001")
@_equation("EQ-CTL-PMP-002")
@_equation("EQ-CTL-PMP-003")
@_source("REF-BRYSON-HO-1975", where=None, relation="background")
def solve_extremal(
    problem: OptimalControlProblem,
    approximation: ControlSolution,
    *,
    segments: int = 4,
    tolerance: float = 1e-11,
    max_iterations: int = 40,
) -> Extremal:
    """Return the extremal near an approximate solution.

    Args:
        problem: The problem; its bounds and path constraints must not be active.
        approximation: A solution by collocation.
        segments: Number of segments of the multiple shooting method. More
            segments help for long or unstable motions.
        tolerance: Largest violation of a condition, relative to the typical sizes
            of the variables.
        max_iterations: Largest number of Newton steps.

    Returns:
        The extremal.

    Raises:
        ArithmeticError: If Newton's method does not converge or ``H_uu`` is not
            positive definite.
        ValueError: If a constraint is active or an argument is out of range.

    Equation:
        [EQ-CTL-PMP-001], [EQ-CTL-PMP-002], [EQ-CTL-PMP-003].

    References:
        [EQ-CTL-PMP-001], [EQ-CTL-PMP-002], [EQ-CTL-PMP-003],
        [REF-BRYSON-HO-1975].

    """
    count = integer_at_least(segments, "segments")
    wanted = positive_real(tolerance, "tolerance")
    units = ProblemUnits.of(problem, sampled(approximation), approximation.duration)
    problem = units.reduced(problem)
    approximation = converted(approximation, units, reduce=True)
    _check_inactive(problem, approximation)
    parts = _Conditions(problem)
    n, m, held = parts.n, parts.m, parts.held
    low, high = problem.span
    free = low < high
    total = approximation.duration
    start = [float(v) for v in problem.initial]
    width = 2 * n + m
    fractions = [k / count for k in range(count + 1)]
    nodes = []
    for f in fractions[:-1]:
        t = f * total
        nodes.append(
            [
                *(start if f == 0.0 else approximation.state(t)),
                *approximation.costate(t),
                *approximation.control(t),
            ]
        )
    # The first control satisfies its condition before the first step.
    ends = list(approximation.terminal_multipliers)
    previous = math.inf
    for used in range(max_iterations + 1):
        residual, rows, pieces = _shooting(parts, nodes, ends, total, fractions, free)
        size = 1.0 + max(max(map(abs, y)) for y in nodes)
        norm = max(map(abs, residual))
        if not norm < math.inf:
            raise ArithmeticError("the shooting method diverged")
        if norm <= wanted * size or (
            norm >= 0.5 * previous and previous <= 1e3 * wanted * size
        ):
            break
        if used == max_iterations:
            raise ArithmeticError("the shooting method did not converge")
        previous = norm
        move = divided(rows, [[-v] for v in residual])
        step = [row[0] for row in move]
        rate = 1.0
        while True:
            trial_nodes, trial_ends, trial_total = _moved(
                nodes, ends, total, step, rate, n, free
            )
            try:
                fresh = _shooting(
                    parts, trial_nodes, trial_ends, trial_total, fractions, free, False
                )[0]
                better = max(map(abs, fresh)) < (1.0 - 0.1 * rate) * norm
            except (ArithmeticError, ValueError):
                better = False
            if better or rate < 1e-4 or (rate == 1.0 and norm < 1e-7 * size):
                break
            rate *= 0.5
        nodes, ends, total = trial_nodes, trial_ends, trial_total
    levels = []
    cost = 0.0
    for k, (y, piece) in enumerate(zip(nodes, pieces, strict=True)):
        bend = parts.stationary(fractions[k] * total, y)[1]
        if not _positive([row[2 * n :] for row in bend]):
            raise ArithmeticError("H_uu is not positive definite along the extremal")
        levels.append(parts.value(piece.times[0], y))
        levels.append(parts.value(piece.times[-1], piece.final[:width]))
        cost += piece.final[-1]
    cost += float(
        parts.end.evaluate([total, *pieces[-1].final[:n], *([0.0] * held)])[0]
    )
    return Extremal(
        duration=total * units.time,
        initial_costate=tuple(
            v * a for v, a in zip(nodes[0][n : 2 * n], units.costates, strict=True)
        ),
        terminal_multipliers=tuple(
            v * a for v, a in zip(ends, units.multipliers, strict=True)
        ),
        cost=cost * units.cost,
        residual=norm,
        hamiltonian_change=(max(levels) - min(levels)) * (units.cost / units.time),
        iterations=used,
        _pieces=tuple(pieces),
        _units=units,
    )


@_equation("EQ-CTL-OCP-001")
def _check_inactive(
    problem: OptimalControlProblem, approximation: ControlSolution
) -> None:
    """Refuse a problem with an active constraint.

    Raises:
        ValueError: If a bound or path constraint is active.

    References:
        [EQ-CTL-OCP-001]. The approximate solution is compared with the bounds.

    """
    for name, bounds, values in (
        ("control", problem.control_bounds, approximation.controls),
        ("state", problem.state_bounds, approximation.states),
    ):
        for i, (low, high) in enumerate(bounds or ()):
            room = 1e-4 * (high - low if high - low < math.inf else 1.0)
            if any(not low + room < v[i] < high - room for v in values):
                raise ValueError(f"a bound of {name} {i} is active")
    if problem.path_constraint is not None:
        for t, x, u in zip(
            approximation.times,
            approximation.states,
            approximation.controls,
            strict=True,
        ):
            if max(map(float, problem.path_constraint(t, x, u))) > -1e-4:
                raise ValueError("a path constraint is active")
    low, high = problem.span
    if low < high and not (
        low + 1e-6 * high < approximation.duration < high - 1e-6 * high
    ):
        raise ValueError("the bound of the duration is active")


@_equation("EQ-CTL-PMP-003")
def _positive(a: Sequence[Sequence[float]]) -> bool:
    """Return whether a symmetric matrix is positive definite.

    References:
        [EQ-CTL-PMP-003]. The pivots of the elimination are positive.

    """
    rows = [list(row) for row in a]
    for k in range(len(rows)):
        if not rows[k][k] > 0.0:
            return False
        for i in range(k + 1, len(rows)):
            factor = rows[i][k] / rows[k][k]
            rows[i] = [u - factor * v for u, v in zip(rows[i], rows[k], strict=True)]
    return True


@_equation("EQ-CTL-PMP-003")
def _moved(
    nodes: Sequence[Sequence[float]],
    ends: Sequence[float],
    total: float,
    step: Sequence[float],
    rate: float,
    n: int,
    free: bool,
) -> tuple[list[list[float]], list[float], float]:
    """Return the unknowns after a fraction of a Newton step.

    References:
        [EQ-CTL-PMP-003]. The first state is given and does not move.

    """
    fresh = []
    at = 0
    for k, y in enumerate(nodes):
        fixed = n if k == 0 else 0
        part = step[at : at + len(y) - fixed]
        at += len(part)
        fresh.append(
            [*y[:fixed], *(a + rate * b for a, b in zip(y[fixed:], part, strict=True))]
        )
    more = [a + rate * b for a, b in zip(ends, step[at : at + len(ends)], strict=True)]
    return fresh, more, total + rate * step[-1] if free else total


@_equation("EQ-CTL-PMP-001")
@_equation("EQ-CTL-PMP-003")
def _shooting(
    parts: _Conditions,
    nodes: Sequence[Sequence[float]],
    ends: Sequence[float],
    total: float,
    fractions: Sequence[float],
    free: bool,
    derivative: bool = True,
) -> tuple[list[float], list[list[float]], list[TaylorSolution]]:
    """Return the residual, its derivative and the solution of every segment.

    Equation:
        [EQ-CTL-PMP-001], [EQ-CTL-PMP-003].

    References:
        [EQ-CTL-PMP-001], [EQ-CTL-PMP-003]. Matching conditions, transversality
        and the condition of the free final time are collected.

    """
    n, m, held = parts.n, parts.m, parts.held
    width = 2 * n + m
    count = len(nodes)
    size = n + m + width * (count - 1) + held + int(free)
    offsets = [0, *(n + m + width * k for k in range(count - 1))]
    last = size - 1
    residual: list[float] = []
    rows: list[list[float]] = []
    slope, bend = parts.stationary(0.0, nodes[0])
    residual += slope
    if derivative:
        for line in bend:
            rows.append([*line[n:], *([0.0] * (size - n - m))])
    pieces = []
    finals = []
    maps: list[Any] = []
    drifts = []
    for k, y in enumerate(nodes):
        a, b = fractions[k] * total, fractions[k + 1] * total
        piece = parts.flow.integrate(
            [*y, 0.0], b - a, start=a, derivative=derivative, dense=True
        )
        pieces.append(piece)
        finals.append(piece.final[:width])
        if derivative and piece.derivative is not None:
            block = [list(row[:width]) for row in piece.derivative[:width]]
            maps.append(block)
            before = [float(v) for v in parts.rates(a, [*y, 0.0])][:width]
            after = [float(v) for v in parts.rates(b, piece.final)][:width]
            # The ends of a segment move with the duration.
            drifts.append(
                [
                    fractions[k + 1] * v
                    - fractions[k]
                    * sum(p * q for p, q in zip(row, before, strict=True))
                    for v, row in zip(after, block, strict=True)
                ]
            )
    for k in range(count - 1):
        residual += [a - b for a, b in zip(finals[k], nodes[k + 1], strict=True)]
        if derivative:
            skip = n if k == 0 else 0
            for i in range(width):
                line = [0.0] * size
                line[offsets[k] : offsets[k] + width - skip] = maps[k][i][skip:]
                line[offsets[k + 1] + i] -= 1.0
                if free:
                    line[last] += drifts[k][i]
                rows.append(line)
    final = finals[-1]
    point = [total, *final[:n], *ends]
    slopes = [float(v) for v in parts.end_slope.evaluate(point)]
    residual += slopes[n + 1 :]
    residual += [
        p - v for p, v in zip(final[n : 2 * n], slopes[1 : n + 1], strict=True)
    ]
    if free:
        residual.append(parts.value(total, final) + slopes[0])
    if derivative:
        whole = 1 + n + held
        flat = [float(v) for v in parts.end_curvature.evaluate(point)]
        table = [flat[whole * i : whole * (i + 1)] for i in range(whole)]
        gradient = [float(v) for v in parts.gradient.evaluate([total, *final])]
        skip = n if count == 1 else 0
        base = offsets[-1]
        ends_at = size - held - int(free)

        @_equation("EQ-CTL-PMP-003")
        def pulled(
            weights: Sequence[float], extra: Sequence[float], own: float
        ) -> None:
            """Append the derivative of a function of the final values.

            References:
                [EQ-CTL-PMP-003]. The chain rule with the derivative of the flow.

            """
            line = [0.0] * size
            for w, row in zip(weights, maps[-1], strict=True):
                if w:
                    for j, v in enumerate(row[skip:]):
                        line[base + j] += w * v
            for j, v in enumerate(extra):
                line[ends_at + j] += v
            if free:
                line[last] += own + sum(
                    w * v for w, v in zip(weights, drifts[-1], strict=True)
                )
            rows.append(line)

        blank = [0.0] * (n + m)
        for i in range(held):
            row = table[1 + n + i]
            pulled([*row[1 : n + 1], *blank], row[n + 1 :], row[0])
        for i in range(n):
            row = table[1 + i]
            weights = [*(-v for v in row[1 : n + 1]), *blank]
            weights[n + i] += 1.0
            pulled(weights, [-v for v in row[n + 1 :]], -row[0])
        if free:
            row = table[0]
            weights = list(gradient[1:])
            for j in range(n):
                weights[j] += row[1 + j]
            pulled(weights, row[n + 1 :], gradient[0] + row[0])
    return residual, rows, pieces
