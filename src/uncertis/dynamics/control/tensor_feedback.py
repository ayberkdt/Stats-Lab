"""Optimal feedback for systems with many states.

The equation of Hamilton, Jacobi and Bellman for ``dx = (f(x) + G(x) u) dt + s dW`` with
the cost ``integral exp(-r t) (q(x) + sum_j w_j u_j^2) dt``. The value function is a
polynomial in every state on a box, its values at the Gauss points are a tensor train.
Policy iteration solves one linear equation for the value of the present feedback, and
the value gives the next feedback ([EQ-CTL-TEN-001]).

Main entry points:
    ``solve_tensor_feedback``: the value function and the feedback.
    ``TensorFeedback``: value, control, residual of the equation, and the cost that the
        closed loop really has.

Assumptions:
    A start feedback that stabilizes the system, and a box that the closed loop does not
    leave. The value function is smooth.

Common pitfalls:
    - A small residual of the equation does not prove that the feedback is optimal or
      that it stabilizes the system outside of the box. Compare with
      ``TensorFeedback.closed_loop``.
    - A value function with kinks, as for minimal time, is not a polynomial. Use
      ``solve_hjb`` for one or two states then.

References:
    [EQ-CTL-TEN-001], [EQ-CTL-TEN-002], [REF-DOLGOV-KALISE-KUNISCH-2021].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.numerics.tensor import (
    TensorMatrix,
    TensorTrain,
    interpolate_tensor,
    solve_tensor_system,
)

__all__ = ["ClosedLoop", "TensorFeedback", "solve_tensor_feedback"]

Vector = tuple[float, ...]
StateFunction = Callable[[Vector], float]


class _Grid:
    """The Gauss points of all states and the matrices for polynomials through them.

    References:
        [EQ-CTL-TEN-001].

    """

    __slots__ = ("factors", "nodes", "roots", "slopes")

    @_equation("EQ-CTL-TEN-001")
    def __init__(self, box: Sequence[tuple[float, float]], count: int) -> None:
        """Place the points.

        References:
            [EQ-CTL-TEN-001]. Barycentric formulas for derivatives.

        """
        self.nodes, self.roots, self.factors, self.slopes = [], [], [], []
        for low, high in box:
            nodes, weights = uniform_gauss_rule(count, low, high)
            half = 0.5 * (high - low)
            factors = [
                1.0 / math.prod((a - b) / half for j, b in enumerate(nodes) if j != i)
                for i, a in enumerate(nodes)
            ]
            rows = []
            for i, a in enumerate(nodes):
                row = [
                    factors[j] / factors[i] / (a - b) if i != j else 0.0
                    for j, b in enumerate(nodes)
                ]
                row[i] = -math.fsum(row)
                rows.append(row)
            self.nodes.append(nodes)
            self.roots.append([math.sqrt(w) for w in weights])
            self.factors.append(factors)
            self.slopes.append(rows)

    @property
    @_equation("EQ-CTL-TEN-001")
    def shape(self) -> tuple[int, ...]:
        """Return the numbers of points.

        References:
            [EQ-CTL-TEN-001]. No equation is evaluated.

        """
        return tuple(map(len, self.nodes))

    @_equation("EQ-CTL-TEN-001")
    def basis(self, k: int, x: float) -> list[float]:
        """Return the values of the Lagrange polynomials of one state.

        References:
            [EQ-CTL-TEN-001].

        """
        parts = []
        for node, factor in zip(self.nodes[k], self.factors[k], strict=True):
            if x == node:
                return [float(other == node) for other in self.nodes[k]]
            parts.append(factor / (x - node))
        total = math.fsum(parts)
        return [p / total for p in parts]

    @_equation("EQ-CTL-TEN-001")
    @_equation("EQ-TEN-CROSS-001")
    def table(self, function: StateFunction) -> TensorTrain:
        """Return the values of a function at the points as a train.

        Raises:
            ValueError: If the ranks are too large.

        References:
            [EQ-CTL-TEN-001], [EQ-TEN-CROSS-001].

        """
        found = interpolate_tensor(
            lambda index: float(
                function(tuple(x[i] for x, i in zip(self.nodes, index, strict=True)))
            ),
            self.shape,
            tolerance=1e-12,
        )
        if not found.converged:
            raise ValueError("a function of the problem has too large ranks")
        return found.train

    @_equation("EQ-TEN-MPO-001")
    def along(self, k: int, matrix: Sequence[Sequence[float]]) -> TensorMatrix:
        """Return a matrix that acts on one state only.

        References:
            [EQ-TEN-MPO-001].

        """
        return TensorMatrix.kronecker_product(
            [
                matrix
                if j == k
                else [[float(a == b) for b in range(n)] for a in range(n)]
                for j, n in enumerate(self.shape)
            ]
        )


class _Entry:
    """One entry of a function that returns a list or a matrix.

    References:
        [EQ-CTL-TEN-001]. No equation is evaluated.

    """

    __slots__ = ("function", "place")

    @_equation("EQ-CTL-TEN-001")
    def __init__(self, function: Callable[[Vector], Any], *place: int) -> None:
        """Store the function and the position of the entry.

        References:
            [EQ-CTL-TEN-001]. No equation is evaluated.

        """
        self.function, self.place = function, place

    @_equation("EQ-CTL-TEN-001")
    def __call__(self, x: Vector) -> float:
        """Return the entry for a state.

        References:
            [EQ-CTL-TEN-001]. The function of the user is evaluated.

        """
        found = self.function(x)
        for i in self.place:
            found = found[i]
        return float(found)


class _Tables:
    """The functions of a problem at the points of a grid.

    References:
        [EQ-CTL-TEN-001].

    """

    __slots__ = ("actuators", "cost", "drift", "grid", "noise", "weights")

    @_equation("EQ-CTL-TEN-001")
    def __init__(
        self,
        grid: _Grid,
        drift: Callable[[Vector], Sequence[float]],
        actuators: Callable[[Vector], Sequence[Sequence[float]]],
        cost: StateFunction,
        weights: Vector,
        noise: Vector,
    ) -> None:
        """Tabulate the functions.

        References:
            [EQ-CTL-TEN-001].

        """
        n, m = len(grid.shape), len(weights)
        self.grid, self.weights, self.noise = grid, weights, noise
        self.drift = [grid.table(_Entry(drift, i)) for i in range(n)]
        self.actuators = [
            [grid.table(_Entry(actuators, i, j)) for j in range(m)] for i in range(n)
        ]
        self.cost = grid.table(cost)

    @_equation("EQ-CTL-TEN-001")
    def controls(self, value: TensorTrain) -> list[TensorTrain]:
        """Return the feedback that belongs to a value function.

        References:
            [EQ-CTL-TEN-001]. ``u_j = -sum_i G_ij dV/dx_i / (2 w_j)``.

        """
        grid = self.grid
        slopes = [
            grid.along(i, grid.slopes[i]).apply(value, 1e-15).train
            for i in range(len(grid.shape))
        ]
        found = []
        for j, weight in enumerate(self.weights):
            total: TensorTrain | None = None
            for slope, row in zip(slopes, self.actuators, strict=True):
                if row[j].norm > 0.0:
                    part = row[j].product(slope)
                    total = part if total is None else total + part
            if total is None:
                raise ValueError("a control does not act on any state")
            found.append(total.scaled(-0.5 / weight).round(1e-13))
        return found

    @_equation("EQ-CTL-TEN-001")
    def moved(self, controls: Sequence[TensorTrain]) -> list[TensorTrain]:
        """Return the drift of the closed loop.

        References:
            [EQ-CTL-TEN-001].

        """
        found = []
        for own, row in zip(self.drift, self.actuators, strict=True):
            total = own
            for part, control in zip(row, controls, strict=True):
                if part.norm > 0.0:
                    total = total + part.product(control)
            found.append(total.round(1e-13))
        return found

    @_equation("EQ-CTL-TEN-001")
    def price(self, controls: Sequence[TensorTrain]) -> TensorTrain:
        """Return the cost per time of the closed loop.

        References:
            [EQ-CTL-TEN-001].

        """
        total = self.cost
        for weight, control in zip(self.weights, controls, strict=True):
            total = total + control.product(control, tolerance=1e-13).scaled(weight)
        return total.round(1e-13)

    @_equation("EQ-CTL-TEN-001")
    def operator(self, drift: Sequence[TensorTrain], discount: float) -> TensorMatrix:
        """Return the matrix ``r - F . grad - (1/2) sum s_i^2 d_i^2``.

        References:
            [EQ-CTL-TEN-001]. Without a discount and noise the value at the origin is
            added, which fixes the constant.

        """
        grid = self.grid
        total = TensorMatrix.identity(grid.shape).scaled(discount)
        for i, own in enumerate(drift):
            rows = grid.slopes[i]
            if own.norm > 0.0:
                part = TensorMatrix.diagonal(own) @ grid.along(i, rows)
                total = total - part
            if self.noise[i] > 0.0:
                twice = [
                    [
                        math.fsum(a * rows[k][q] for k, a in enumerate(row))
                        for q in range(len(rows))
                    ]
                    for row in rows
                ]
                total = total - grid.along(i, twice).scaled(0.5 * self.noise[i] ** 2)
        if discount == 0.0:
            total = total + TensorMatrix.kronecker_product(
                [
                    [grid.basis(k, 0.0) for _ in range(n)]
                    for k, n in enumerate(grid.shape)
                ]
            )
        return total.round(1e-13)

    @_equation("EQ-CTL-TEN-001")
    def balanced(self, matrix: TensorMatrix) -> TensorMatrix:
        """Return a matrix between values times the roots of the weights.

        References:
            [EQ-CTL-TEN-001]. The residual is then measured in the mean square.

        """
        roots = self.grid.roots
        left = TensorMatrix.diagonal(TensorTrain.from_vectors(roots))
        right = TensorMatrix.diagonal(
            TensorTrain.from_vectors([[1.0 / r for r in row] for row in roots])
        )
        found: TensorMatrix = left @ (matrix @ right)
        return found


@dataclass(frozen=True, slots=True)
class ClosedLoop:
    """A simulated path of the system with its feedback, without noise.

    Attributes:
        cost: The cost up to the last time, discounted.
        states: The states at all times.
        inside: Whether the path has stayed in the box.

    References:
        [EQ-CTL-TEN-002].

    """

    cost: float
    states: tuple[Vector, ...] = field(repr=False)
    inside: bool


@dataclass(frozen=True, slots=True)
class TensorFeedback:
    """A value function with its feedback on a box.

    Attributes:
        box: The ranges of the states.
        values: The values at the Gauss points.
        iterations: Number of policy iterations.
        change: Relative change of the values in the last iteration.
        residual: What the value function leaves over in the equation on a finer grid,
            in the mean square relative to the cost of the state. It contains the error
            of the polynomials. It does not prove optimality.
        converged: Whether the iteration has settled.
        reason: Why not, or an empty text.

    References:
        [EQ-CTL-TEN-001], [EQ-CTL-TEN-002].

    """

    box: tuple[tuple[float, float], ...]
    values: TensorTrain = field(repr=False)
    iterations: int
    change: float
    residual: float
    converged: bool
    reason: str
    _grid: _Grid = field(repr=False)
    _controls: tuple[TensorTrain, ...] = field(repr=False)
    _drift: Callable[[Vector], Sequence[float]] = field(repr=False)
    _actuators: Callable[[Vector], Sequence[Sequence[float]]] = field(repr=False)
    _cost: StateFunction = field(repr=False)
    _weights: Vector = field(repr=False)
    _discount: float = field(repr=False)

    @_equation("EQ-CTL-TEN-001")
    def _place(self, state: Sequence[float]) -> list[list[float]]:
        """Return the Lagrange polynomials at a state.

        Raises:
            ValueError: If the state is outside of the box.

        References:
            [EQ-CTL-TEN-001].

        """
        if len(state) != len(self.box) or any(
            not a <= x <= b for x, (a, b) in zip(state, self.box, strict=False)
        ):
            raise ValueError("the state is outside of the box")
        return [self._grid.basis(k, float(x)) for k, x in enumerate(state)]

    @_equation("EQ-CTL-TEN-001")
    def value(self, state: Sequence[float]) -> float:
        """Return the cost to go from a state.

        References:
            [EQ-CTL-TEN-001].

        """
        return self.values.contracted(self._place(state))

    @_equation("EQ-CTL-TEN-001")
    def control(self, state: Sequence[float]) -> Vector:
        """Return the controls for a state.

        References:
            [EQ-CTL-TEN-001].

        """
        place = self._place(state)
        return tuple(own.contracted(place) for own in self._controls)

    @_equation("EQ-CTL-TEN-002")
    def closed_loop(
        self, start: Sequence[float], duration: float, *, steps: int = 400
    ) -> ClosedLoop:
        """Return the path and the cost of the system with this feedback.

        For a system without noise the cost of any feedback is at least the optimal
        one. So the cost of a path that ends near the origin is an upper bound of the
        optimal cost, up to the rest and the error of the integration.

        Args:
            start: The first state.
            duration: Length of the path.
            steps: Number of steps of the classical Runge-Kutta method.

        Raises:
            ValueError: If the start is outside of the box or a number is out of range.

        Equation:
            [EQ-CTL-TEN-002].

        References:
            [EQ-CTL-TEN-002].

        """
        positive_real(duration, "duration")
        if not duration > 0.0 or steps < 1:
            raise ValueError("duration and steps must be positive")
        h = duration / steps
        state, cost = tuple(map(float, start)), 0.0
        self._place(state)
        states = [state]

        @_equation("EQ-CTL-TEN-002")
        def rate(t: float, x: Vector) -> tuple[list[float], float]:
            """Return the rates of the state and of the cost.

            References:
                [EQ-CTL-TEN-002].

            """
            u = self.control(x)
            gain = self._actuators(x)
            slope = [
                f + math.fsum(g * v for g, v in zip(row, u, strict=True))
                for f, row in zip(self._drift(x), gain, strict=True)
            ]
            price = self._cost(x) + math.fsum(
                w * v * v for w, v in zip(self._weights, u, strict=True)
            )
            return slope, math.exp(-self._discount * t) * price

        for i in range(steps):
            t = i * h
            try:
                slope, price = rate(t, state)
                total, paid = [v / 6 for v in slope], price / 6
                for part, weight in ((0.5, 1 / 3), (0.5, 1 / 3), (1.0, 1 / 6)):
                    place = tuple(
                        x + part * h * v for x, v in zip(state, slope, strict=True)
                    )
                    slope, price = rate(t + part * h, place)
                    total = [a + weight * v for a, v in zip(total, slope, strict=True)]
                    paid += weight * price
            except ValueError:
                return ClosedLoop(cost, tuple(states), False)
            state = tuple(x + h * v for x, v in zip(state, total, strict=True))
            cost += h * paid
            states.append(state)
        return ClosedLoop(cost, tuple(states), True)


@_equation("EQ-CTL-TEN-001")
@_source("REF-DOLGOV-KALISE-KUNISCH-2021", where=None, relation="background")
def solve_tensor_feedback(
    drift: Callable[[Vector], Sequence[float]],
    actuators: Callable[[Vector], Sequence[Sequence[float]]],
    state_cost: StateFunction,
    control_weights: Sequence[float],
    box: Sequence[tuple[float, float]],
    *,
    start: Callable[[Vector], Sequence[float]] | None = None,
    noise: Sequence[float] | None = None,
    discount: float = 0.0,
    degree: int = 4,
    tolerance: float = 1e-8,
    max_iterations: int = 30,
) -> TensorFeedback:
    """Return the optimal feedback of a system with many states on a box.

    Args:
        drift: ``f(x)``.
        actuators: ``G(x)``, one row per state and one column per control.
        state_cost: ``q(x)``.
        control_weights: ``w_j``, positive.
        box: The range of every state. It contains the origin.
        start: The first feedback ``u(x)``. The default is zero, which needs a system
            that is stable without control.
        noise: Standard deviations ``s_i`` per root of time, constant. With noise a
            discount is needed.
        discount: The rate ``r``. Without it ``f(0) = 0`` and ``q(0) = 0``.
        degree: Degree of the value function in every state.
        tolerance: Relative change of the values at which the iteration ends.
        max_iterations: Largest number of iterations.

    Returns:
        The feedback. ``converged`` is false if a linear equation could not be solved or
        the iteration did not settle, for example because the start does not stabilize
        the system.

    Raises:
        ValueError: If the shapes do not fit or a number is out of range.

    Equation:
        [EQ-CTL-TEN-001].

    References:
        [EQ-CTL-TEN-001], [REF-DOLGOV-KALISE-KUNISCH-2021].

    """
    ranges = tuple((float(a), float(b)) for a, b in box)
    weights = tuple(map(float, control_weights))
    spread = tuple(map(float, noise)) if noise is not None else (0.0,) * len(ranges)
    if not ranges or any(not a < 0.0 < b for a, b in ranges):
        raise ValueError("the box must contain the origin")
    if not weights or min(weights) <= 0.0:
        raise ValueError("the weights of the controls must be positive")
    if len(spread) != len(ranges) or min(spread) < 0.0:
        raise ValueError("the noise needs one number per state")
    if discount < 0.0 or (discount == 0.0 and max(spread) > 0.0):
        raise ValueError("with noise the discount must be positive")
    finite_entries((ranges, weights, spread, discount), "box, weights, noise, discount")
    integer_at_least(max_iterations, "max_iterations")
    if not 1 <= degree <= 20 or not tolerance > 0.0:
        raise ValueError("degree, tolerance or max_iterations are out of range")
    grid = _Grid(ranges, degree + 1)
    data = (drift, actuators, state_cost, weights, spread)
    tables = _Tables(grid, *data)
    if start is None:
        zero = TensorTrain.from_vectors([[0.0] * n for n in grid.shape])
        controls = [zero] * len(weights)
    else:
        controls = [grid.table(_Entry(start, j)) for j in range(len(weights))]
    roots = TensorTrain.from_vectors(grid.roots)
    inverse = TensorTrain.from_vectors([[1.0 / r for r in row] for row in grid.roots])
    values: TensorTrain | None = None
    change, reason, count = math.inf, "", 0
    while True:
        count += 1
        moved = tables.moved(controls)
        system = tables.balanced(tables.operator(moved, discount)).round(1e-13)
        found = solve_tensor_system(
            system,
            tables.price(controls).product(roots),
            tolerance=max(1e-12, 0.01 * tolerance),
            structure="general",
            start=None if values is None else values.product(roots),
        )
        fresh = found.solution.product(inverse).round(1e-13)
        if found.residual > 1e-3:
            reason = f"a linear equation was not solved: {found.reason}"
            values = fresh if values is None else values
            break
        if values is not None:
            change = (fresh - values).norm / fresh.norm
        values = fresh
        controls = tables.controls(values)
        if change <= tolerance:
            break
        if count >= max_iterations:
            reason = "the values have not settled"
            break
    assert values is not None
    return TensorFeedback(
        box=ranges,
        values=values,
        iterations=count,
        change=change,
        residual=_leftover(grid, values, ranges, data, discount),
        converged=not reason,
        reason=reason,
        _grid=grid,
        _controls=tuple(controls),
        _drift=drift,
        _actuators=actuators,
        _cost=state_cost,
        _weights=weights,
        _discount=discount,
    )


@_equation("EQ-CTL-TEN-002")
def _leftover(
    grid: _Grid,
    values: TensorTrain,
    box: Sequence[tuple[float, float]],
    data: tuple[
        Callable[[Vector], Sequence[float]],
        Callable[[Vector], Sequence[Sequence[float]]],
        StateFunction,
        Vector,
        Vector,
    ],
    discount: float,
) -> float:
    """Return the residual of the equation on a grid with more points.

    References:
        [EQ-CTL-TEN-002]. ``q + f . grad V - sum_j w_j u_j^2 + (1/2) sum s_i^2 d_i^2 V -
        r V`` with the feedback ``u`` of ``V``.

    """
    finer = _Grid(box, grid.shape[0] + 3)
    tables = _Tables(finer, *data)
    carried = TensorMatrix.kronecker_product(
        [[grid.basis(k, x) for x in nodes] for k, nodes in enumerate(finer.nodes)]
    )
    value = carried.apply(values, 1e-15).train
    controls = tables.controls(value)
    total = tables.cost + value.scaled(-discount)
    for i, own in enumerate(tables.drift):
        slope = finer.along(i, finer.slopes[i]).apply(value, 1e-15).train
        if own.norm > 0.0:
            total = total + own.product(slope)
        if tables.noise[i] > 0.0:
            second = finer.along(i, finer.slopes[i]).apply(slope, 1e-15).train
            total = total + second.scaled(0.5 * tables.noise[i] ** 2)
    for weight, control in zip(tables.weights, controls, strict=True):
        total = total + control.product(control, tolerance=1e-13).scaled(-weight)
    roots = TensorTrain.from_vectors(finer.roots)
    return total.product(roots).norm / tables.cost.product(roots).norm
