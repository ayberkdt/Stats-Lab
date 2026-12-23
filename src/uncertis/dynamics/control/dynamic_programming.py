"""Feedback control by the equation of Hamilton, Jacobi and Bellman on a grid.

The least expected cost ``V(x)`` of a controlled diffusion solves a nonlinear
partial differential equation, and the minimizing control in that equation is the
optimal feedback ([EQ-CTL-HJB-001]). The diffusion is replaced by a Markov chain
on a grid whose steps have the right mean and variance. The discrete equation is
then again a control problem, which has a unique solution, and the scheme is
monotone, so that its solution converges to that of the partial differential
equation also where ``V`` has a kink ([EQ-CTL-HJB-002]). It is solved by policy
iteration, a Newton method for this equation.

In contrast to a trajectory the result is a control for every state, and it is a
global minimum. The price is the number of grid points: the method is meant for
one or two states.

Main entry points:
    ``solve_hjb``: value function and feedback on a grid.

Assumptions:
    The noise acts on each state separately (a diagonal diffusion matrix).

Common pitfalls:
    - Without exit costs the chain is reflected at the edge of the grid. Choose
      the grid larger than the region of interest.
    - The error is of first order in the grid size where the drift dominates the
      noise, and of second order where the noise dominates.

References:
    [EQ-CTL-HJB-001], [EQ-CTL-HJB-002], [REF-KUSHNER-DUPUIS-2001],
    [REF-BARLES-SOUGANIDIS-1991].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least

__all__ = ["FeedbackLaw", "solve_hjb"]

Vector = tuple[float, ...]
Axis = tuple[float, float, int]


@dataclass(frozen=True, slots=True)
class FeedbackLaw:
    """Value function and control on a grid.

    Attributes:
        axes: Start, end and number of points of every axis.
        values: ``V`` at the grid points, the last axis running fastest.
        controls: The minimizing control at the grid points; at a point where the
            process has stopped it is the first control.
        iterations: Policy iterations.
        residual: Largest violation of the discrete equation, relative to the
            largest value.

    References:
        [EQ-CTL-HJB-001], [REF-KUSHNER-DUPUIS-2001].

    """

    axes: tuple[Axis, ...]
    values: Vector = field(repr=False)
    controls: tuple[Vector, ...] = field(repr=False)
    iterations: int
    residual: float

    @_equation("EQ-CTL-HJB-001")
    def _corners(self, state: Sequence[float]) -> list[tuple[int, float]]:
        """Return the surrounding grid points and their weights.

        Raises:
            ValueError: If the state lies outside the grid.

        References:
            [EQ-CTL-HJB-001]. The weights of multilinear interpolation.

        """
        if len(state) != len(self.axes):
            raise ValueError("the state has the wrong length")
        found = [(0, 1.0)]
        for x, (low, high, count) in zip(state, self.axes, strict=True):
            if not low <= x <= high:
                raise ValueError("the state lies outside the grid")
            place = (x - low) / (high - low) * (count - 1)
            k = min(int(place), count - 2)
            s = place - k
            found = [
                (index * count + k + shift, weight * part)
                for index, weight in found
                for shift, part in ((0, 1.0 - s), (1, s))
                if part
            ]
        return found

    @_equation("EQ-CTL-HJB-001")
    def value(self, state: Sequence[float]) -> float:
        """Return the value function by multilinear interpolation.

        References:
            [EQ-CTL-HJB-001]. The table is interpolated.

        """
        return math.fsum(w * self.values[i] for i, w in self._corners(state))

    @_equation("EQ-CTL-HJB-001")
    def control(self, state: Sequence[float]) -> Vector:
        """Return the control by multilinear interpolation.

        References:
            [EQ-CTL-HJB-001]. The table is interpolated.

        """
        corners = self._corners(state)
        return tuple(
            math.fsum(w * self.controls[i][j] for i, w in corners)
            for j in range(len(self.controls[0]))
        )


@_equation("EQ-CTL-HJB-002")
@_source("REF-KUSHNER-DUPUIS-2001", where=None, relation="background")
def _rates(drift: float, noise: float, h: float) -> tuple[float, float]:
    """Return the rates of a step up and a step down along one axis.

    Both have the right mean and variance to leading order. Central differences
    are used where they give positive rates, one-sided ones elsewhere.

    Equation:
        [EQ-CTL-HJB-002].

    References:
        [EQ-CTL-HJB-002], [REF-KUSHNER-DUPUIS-2001].

    """
    half = 0.5 * noise * noise / (h * h)
    if abs(drift) * h <= noise * noise:
        return half + 0.5 * drift / h, half - 0.5 * drift / h
    return half + max(drift, 0.0) / h, half + max(-drift, 0.0) / h


@_equation("EQ-CTL-HJB-002")
def _banded(
    rows: Sequence[dict[int, float]], right: Sequence[float], width: int
) -> list[float]:
    """Solve a diagonally dominant system with a small bandwidth.

    Raises:
        ArithmeticError: If a pivot vanishes, which means that the process never
            stops and the cost is infinite.

    References:
        [EQ-CTL-HJB-002]. Elimination without pivoting is stable for these
        matrices.

    """
    n = len(rows)
    table = [dict(row) for row in rows]
    b = list(right)
    for k in range(n):
        line = table[k]
        pivot = line[k]
        if not pivot > 1e-14 * max(map(abs, line.values())):
            raise ArithmeticError("the expected cost is infinite for some state")
        rest = [(j, v) for j, v in line.items() if j > k]
        for i in range(k + 1, min(n, k + width + 1)):
            other = table[i]
            v = other.pop(k, 0.0)
            if v:
                factor = v / pivot
                for j, w in rest:
                    other[j] = other.get(j, 0.0) - factor * w
                b[i] -= factor * b[k]
    x = [0.0] * n
    for i in reversed(range(n)):
        line = table[i]
        x[i] = (b[i] - math.fsum(v * x[j] for j, v in line.items() if j > i)) / line[i]
    return x


@_equation("EQ-CTL-HJB-001")
@_equation("EQ-CTL-HJB-002")
@_source("REF-KUSHNER-DUPUIS-2001", where=None, relation="background")
@_source("REF-BARLES-SOUGANIDIS-1991", where=None, relation="background")
def solve_hjb(
    drift: Callable[[Vector, Vector], Sequence[float]],
    running_cost: Callable[[Vector, Vector], float],
    controls: Sequence[Sequence[float]],
    axes: Sequence[Axis],
    *,
    noise: Callable[[Vector], Sequence[float]] | None = None,
    discount: float = 0.0,
    exit_cost: Callable[[Vector], float] | None = None,
    target: Callable[[Vector], bool] | None = None,
    max_iterations: int = 100,
) -> FeedbackLaw:
    """Return the optimal feedback of a controlled diffusion on a grid.

    The process ``dX = b(X, u) dt + s(X) dW`` has the cost ``E int exp(-r t)
    l(X, u) dt`` until it stops, plus the cost of stopping.

    Args:
        drift: ``b(x, u)``.
        running_cost: ``l(x, u)``.
        controls: The control values to choose from.
        axes: ``(start, end, points)`` for every state; one or two states.
        noise: Standard deviations ``s_i(x)`` per root of time; none by default.
        discount: The rate ``r``.
        exit_cost: Cost of stopping. When it is given the process stops at the
            edge of the grid; otherwise it is reflected there.
        target: Set in which the process stops, at the exit cost or at no cost.
        max_iterations: Largest number of policy iterations.

    Returns:
        The feedback law.

    Raises:
        ArithmeticError: If the cost is infinite for some state, for example
            because neither a discount nor a reachable target limits it.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-CTL-HJB-001], [EQ-CTL-HJB-002].

    References:
        [EQ-CTL-HJB-001], [EQ-CTL-HJB-002], [REF-KUSHNER-DUPUIS-2001],
        [REF-BARLES-SOUGANIDIS-1991].

    """
    grid = [
        (float(a), float(b), integer_at_least(n, "points", minimum=3))
        for a, b, n in axes
    ]
    if not 1 <= len(grid) <= 2 or any(not a < b for a, b, _ in grid):
        raise ValueError("axes must describe one or two intervals")
    choices = [tuple(map(float, u)) for u in controls]
    if not choices:
        raise ValueError("controls must not be empty")
    rate = float(discount)
    if not 0.0 <= rate < math.inf:
        raise ValueError("discount must be finite and not negative")
    steps = [(b - a) / (n - 1) for a, b, n in grid]
    ranges = [
        [a + k * h for k in range(n)] for (a, _, n), h in zip(grid, steps, strict=True)
    ]
    points = [tuple(p) for p in itertools.product(*ranges)]
    strides = [math.prod(n for _, _, n in grid[i + 1 :]) for i in range(len(grid))]
    rows, costs, stopped = [], [], []
    for index, x in enumerate(points):
        places = [(index // s) % n for s, (_, _, n) in zip(strides, grid, strict=True)]
        edge = any(p in (0, n - 1) for p, (_, _, n) in zip(places, grid, strict=True))
        done = (target is not None and target(x)) or (edge and exit_cost is not None)
        stopped.append(done)
        if done:
            rows.append([{index: 1.0}])
            costs.append([0.0 if exit_cost is None else float(exit_cost(x))])
            continue
        shaken = [0.0] * len(grid) if noise is None else list(noise(x))
        lines, prices = [], []
        for u in choices:
            line: dict[int, float] = {}
            total = rate
            for b, s, h, p, stride, (_, _, n) in zip(
                drift(x, u), shaken, steps, places, strides, grid, strict=True
            ):
                up, down = _rates(float(b), float(s), h)
                for size, to in ((up, 1), (down, -1)):
                    # A step out of the grid is reflected: the process stays.
                    if size > 0.0 and 0 <= p + to < n:
                        line[index + to * stride] = -size
                        total += size
            line[index] = total
            lines.append(line)
            prices.append(float(running_cost(x, u)))
        rows.append(lines)
        costs.append(prices)
    policy = [0] * len(points)
    width = strides[0]
    used = 0
    values: list[float] = []
    for _ in range(integer_at_least(max_iterations, "max_iterations")):
        used += 1
        values = _evaluated(rows, costs, policy, width)
        changed = False
        for i, (lines, prices) in enumerate(zip(rows, costs, strict=True)):
            if stopped[i]:
                continue
            best = _excess(lines[policy[i]], prices[policy[i]], values)
            slack = 1e-12 * (
                abs(prices[policy[i]]) + abs(lines[policy[i]][i] * values[i])
            )
            for k in range(len(lines)):
                found = _excess(lines[k], prices[k], values)
                if found < best - slack:
                    best, changed = found, True
                    policy[i] = k
        if not changed:
            break
    else:
        raise ArithmeticError("the policy iteration did not converge")
    top = max(map(abs, values)) or 1.0
    worst = max(
        (
            abs(
                min(
                    _excess(a, b, values) / a[i]
                    for a, b in zip(lines, prices, strict=True)
                    if a[i] > 0.0
                )
            )
            for i, (lines, prices) in enumerate(zip(rows, costs, strict=True))
            if not stopped[i]
        ),
        default=0.0,
    )
    return FeedbackLaw(
        axes=tuple(grid),
        values=tuple(values),
        controls=tuple(
            choices[0] if done else choices[k]
            for done, k in zip(stopped, policy, strict=True)
        ),
        iterations=used,
        residual=worst / top,
    )


@_equation("EQ-CTL-HJB-002")
def _excess(line: dict[int, float], price: float, values: Sequence[float]) -> float:
    """Return cost rate minus loss of value for one control at one point.

    References:
        [EQ-CTL-HJB-002]. The minimum over the controls vanishes at the solution.

    """
    return price - sum(v * values[j] for j, v in line.items())


@_equation("EQ-CTL-HJB-002")
def _evaluated(
    rows: Sequence[Sequence[dict[int, float]]],
    costs: Sequence[Sequence[float]],
    policy: Sequence[int],
    width: int,
) -> list[float]:
    """Return the cost of a fixed policy.

    References:
        [EQ-CTL-HJB-002]. A linear system is solved.

    """
    chosen = [lines[k] for lines, k in zip(rows, policy, strict=True)]
    right = [prices[k] for prices, k in zip(costs, policy, strict=True)]
    return _banded(chosen, right, width)
