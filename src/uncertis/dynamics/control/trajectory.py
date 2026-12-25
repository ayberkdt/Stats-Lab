"""Optimal trajectories of discrete systems by differential dynamic programming.

For a nonlinear system ``x+ = F(k, x, u)`` with a sum of stage costs the method
expands the cost-to-go to second order along the current trajectory, which gives
a new control *and* a linear feedback at every stage, and repeats that until the
gradient of the cost vanishes ([EQ-CTL-DDP-001]). The system and the cost are
recorded once. All first and second derivatives are exact, so the full method
with the curvature of the dynamics is available and converges quadratically.
Limits on the controls are treated exactly in the subproblem of each stage
([EQ-CTL-DDP-002]).

Main entry points:
    ``optimize_trajectory``: trajectory, controls and feedback gains.
    ``runge_kutta_step``: a discrete system from a differential equation.

Assumptions:
    Smooth functions; the result is a local minimum near the first guess.

Common pitfalls:
    - The feedback is a linearization about the trajectory. It is the optimal
      policy to first order only.
    - A long horizon with an unstable system needs a first guess that stays
      finite.

References:
    [EQ-CTL-DDP-001], [EQ-CTL-DDP-002], [REF-TASSA-EREZ-TODOROV-2012].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.control.riccati import plus, times, transposed
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.linalg.nonsymmetric import typical_sizes

__all__ = ["OptimalTrajectory", "optimize_trajectory", "runge_kutta_step"]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Stage = Callable[[Any, Sequence[Any], Sequence[Any]], Sequence[Any]]
StageCost = Callable[[Any, Sequence[Any], Sequence[Any]], Any]


@_equation("EQ-CTL-DDP-001")
def runge_kutta_step(
    rhs: Callable[[Any, Sequence[Any], Sequence[Any]], Sequence[Any]], step: float
) -> Stage:
    """Return the discrete system of one classical Runge-Kutta step.

    The control is constant during a step.

    Args:
        rhs: ``f(t, x, u)`` of ``x' = f``.
        step: Length of a stage.

    References:
        [EQ-CTL-DDP-001]. The method of order four is applied.

    """
    h = positive_real(step, "step")

    @_equation("EQ-CTL-DDP-001")
    def advance(k: Any, x: Sequence[Any], u: Sequence[Any]) -> list[Any]:
        """Return the state after one step.

        References:
            [EQ-CTL-DDP-001]. Four slopes are combined.

        """
        t = k * h
        k1 = rhs(t, x, u)
        k2 = rhs(t + 0.5 * h, [a + 0.5 * h * b for a, b in zip(x, k1, strict=True)], u)
        k3 = rhs(t + 0.5 * h, [a + 0.5 * h * b for a, b in zip(x, k2, strict=True)], u)
        k4 = rhs(t + h, [a + h * b for a, b in zip(x, k3, strict=True)], u)
        return [
            v + h / 6.0 * (a + 2.0 * b + 2.0 * c + d)
            for v, a, b, c, d in zip(x, k1, k2, k3, k4, strict=True)
        ]

    return advance


@dataclass(frozen=True, slots=True)
class OptimalTrajectory:
    """A locally optimal trajectory with its feedback.

    Attributes:
        states: ``x_0, ..., x_N``.
        controls: ``u_0, ..., u_(N-1)``.
        gains: ``K_k`` of ``u = u_k + K_k (x - x_k)``; the rows of controls at a
            limit are zero.
        costates: Gradient of the cost with respect to each state.
        cost: The total cost.
        gradient_norm: Largest entry of the gradient of the cost with respect to
            the controls, without the parts that point out of the limits.
        iterations: Number of accepted steps.
        converged: Whether the gradient met the tolerance.

    References:
        [EQ-CTL-DDP-001], [REF-TASSA-EREZ-TODOROV-2012].

    """

    states: tuple[Vector, ...]
    controls: tuple[Vector, ...]
    gains: tuple[Matrix, ...] = field(repr=False)
    costates: tuple[Vector, ...] = field(repr=False)
    cost: float
    gradient_norm: float
    iterations: int
    converged: bool

    @_equation("EQ-CTL-DDP-001")
    def control(self, stage: int, state: Sequence[float]) -> Vector:
        """Return the control of the linear feedback in a stage.

        References:
            [EQ-CTL-DDP-001]. ``u_k + K_k (x - x_k)`` is evaluated.

        """
        away = [a - b for a, b in zip(state, self.states[stage], strict=True)]
        return tuple(
            u + math.fsum(map(mul, row, away))
            for u, row in zip(self.controls[stage], self.gains[stage], strict=True)
        )


@_equation("EQ-CTL-DDP-002")
def _box_step(
    h: Matrix, g: Sequence[float], low: Sequence[float], high: Sequence[float]
) -> tuple[list[float], list[int]] | None:
    """Minimize ``x'H x/2 + g'x`` in a box by a projected Newton method.

    Returns:
        The minimizer and the indices of the free variables, or ``None`` if the
        matrix is not positive definite on the free variables.

    References:
        [EQ-CTL-DDP-002]. The clamped variables satisfy the sign conditions.

    """
    m = len(g)
    x = [min(max(0.0, a), b) for a, b in zip(low, high, strict=True)]
    free: list[int] = []
    for _ in range(100):
        slope = [b + math.fsum(map(mul, row, x)) for row, b in zip(h, g, strict=True)]
        free = [
            i
            for i in range(m)
            if not (
                (x[i] <= low[i] and slope[i] > 0.0)
                or (x[i] >= high[i] and slope[i] < 0.0)
            )
        ]
        factor = _cholesky([[h[i][j] for j in free] for i in free])
        if factor is None:
            return None
        if not free:
            return x, free
        move = _solved(factor, [-slope[i] for i in free])
        value = math.fsum(
            v * (b + 0.5 * math.fsum(map(mul, row, x)))
            for v, b, row in zip(x, g, h, strict=True)
        )
        decrease = -math.fsum(slope[i] * d for i, d in zip(free, move, strict=True))
        if decrease <= 1e-28 * abs(value):
            return x, free
        rate = 1.0
        for _ in range(60):
            trial = list(x)
            for i, d in zip(free, move, strict=True):
                trial[i] = min(max(x[i] + rate * d, low[i]), high[i])
            fresh = math.fsum(
                v * (b + 0.5 * math.fsum(map(mul, row, trial)))
                for v, b, row in zip(trial, g, h, strict=True)
            )
            gain = math.fsum(
                s * (a - b) for s, a, b in zip(slope, x, trial, strict=True)
            )
            if fresh <= value - 0.1 * gain + 1e-15 * abs(value):
                break
            rate *= 0.5
        if trial == x:
            return x, free
        x = trial
    return x, free


@_equation("EQ-CTL-DDP-001")
def _cholesky(a: Sequence[Sequence[float]]) -> list[list[float]] | None:
    """Return the Cholesky factor, or ``None`` if a pivot is not positive.

    References:
        [EQ-CTL-DDP-001]. The matrix has to be positive definite.

    """
    n = len(a)
    top = max((a[i][i] for i in range(n)), default=1.0)
    lower: list[list[float]] = []
    for i in range(n):
        row: list[float] = []
        for j in range(i + 1):
            left = a[i][j] - math.fsum(map(mul, row, lower[j] if j < i else row))
            if i == j:
                if not left > 1e-14 * top:
                    return None
                row.append(math.sqrt(left))
            else:
                row.append(left / lower[j][j])
        lower.append(row)
    return lower


@_equation("EQ-CTL-DDP-001")
def _solved(lower: Sequence[Sequence[float]], b: Sequence[float]) -> list[float]:
    """Solve a system from its Cholesky factor.

    References:
        [EQ-CTL-DDP-001]. Two triangular systems are solved.

    """
    n = len(b)
    y: list[float] = []
    for row, v in zip(lower, b, strict=True):
        y.append((v - math.fsum(map(mul, row, y))) / row[len(y)])
    for i in reversed(range(n)):
        y[i] = (y[i] - math.fsum(lower[k][i] * y[k] for k in range(i + 1, n))) / lower[
            i
        ][i]
    return y


class _Problem:
    """Recorded system and cost with their derivatives.

    References:
        [EQ-CTL-DDP-001].

    """

    @_equation("EQ-CTL-DDP-001")
    def __init__(
        self,
        dynamics: Stage,
        stage_cost: StageCost,
        terminal_cost: Callable[[Sequence[Any]], Any],
        n: int,
        m: int,
    ) -> None:
        """Record ``F``, the cost and ``l + p'F`` with two derivatives.

        References:
            [EQ-CTL-DDP-001]. The derivatives follow from the chain rule.

        """
        self.n, self.m = n, m
        inputs = 1 + n + m

        @_equation("EQ-CTL-DDP-001")
        def model(z: Sequence[Any]) -> tuple[Any, ...]:
            """Return the next state and the stage cost.

            References:
                [EQ-CTL-DDP-001]. The functions of the user are recorded.

            """
            x, u = z[1 : 1 + n], z[1 + n :]
            after = tuple(dynamics(z[0], x, u))
            if len(after) != n:
                raise ValueError("dynamics must return one value per state")
            return (*after, stage_cost(z[0], x, u))

        self.model = trace_program(model, inputs)
        self.slope = self.model.jacobian(range(1, inputs))
        total = trace_program(
            lambda z: _weighted(self.model.evaluate(z[:inputs]), z[inputs:]),
            inputs + n,
        )
        gradient = total.gradient()
        wanted = Program(gradient.graph, inputs + n, gradient.outputs[1:inputs], False)
        self.curvature = wanted.jacobian(range(1, inputs))
        self.final = trace_program(lambda x: terminal_cost(x), n)
        self.final_slope = self.final.gradient()
        self.final_curvature = self.final.hessian()

    @_equation("EQ-CTL-DDP-001")
    def rollout(
        self,
        start: Sequence[float],
        controls: Callable[[int, Sequence[float]], Sequence[float]],
        stages: int,
    ) -> tuple[list[Vector], list[Vector], float, float]:
        """Return states, controls, the cost of a policy and the size of its terms.

        References:
            [EQ-CTL-DDP-001]. The system is iterated.

        """
        states, used, costs = [tuple(map(float, start))], [], []
        for k in range(stages):
            u = tuple(controls(k, states[-1]))
            used.append(u)
            *after, cost = self.model.evaluate((float(k), *states[-1], *u))
            states.append(tuple(map(float, after)))
            costs.append(float(cost))
        costs.append(float(self.final.evaluate(states[-1])[0]))
        if not all(map(math.isfinite, costs)):
            return states, used, math.inf, math.inf
        return states, used, math.fsum(costs), math.fsum(map(abs, costs))

    @_equation("EQ-CTL-DDP-001")
    def shift(self, states: Sequence[Vector], control: Vector, size: float) -> Vector:
        """Return the diagonal of a curvature in the units of cost and states.

        References:
            [EQ-CTL-DDP-001]. The size of the cost is divided by the squares of the
            largest states.

        """
        n = self.n
        flat = [float(v) for v in self.slope.evaluate((0.0, *states[0], *control))]
        width = n + self.m
        coupling = [flat[width * i : width * i + n] for i in range(n)]
        largest = [max(map(abs, line)) for line in zip(*states, strict=True)]
        sizes = typical_sizes(largest, coupling)
        return tuple((size or 1.0) / (v * v) for v in sizes)


@_equation("EQ-CTL-DDP-001")
def _weighted(values: Sequence[Any], costate: Sequence[Any]) -> Any:
    """Return ``l + p'F`` from the outputs of the model.

    References:
        [EQ-CTL-DDP-001]. The Hamiltonian function of a stage is formed.

    """
    total = values[-1]
    for v, p in zip(values[:-1], costate, strict=True):
        total = total + p * v
    return total


@_equation("EQ-CTL-DDP-001")
@_equation("EQ-CTL-DDP-002")
@_source("REF-TASSA-EREZ-TODOROV-2012", where=None, relation="background")
def optimize_trajectory(
    dynamics: Stage,
    stage_cost: StageCost,
    terminal_cost: Callable[[Sequence[Any]], Any],
    initial: Sequence[float],
    guess: Sequence[Sequence[float]],
    *,
    control_limits: Sequence[tuple[float, float]] | None = None,
    curvature: bool = True,
    tolerance: float = 1e-9,
    max_iterations: int = 500,
) -> OptimalTrajectory:
    """Minimize the cost of a trajectory over its controls.

    Args:
        dynamics: ``F(k, x, u)``, the next state.
        stage_cost: ``l(k, x, u)``.
        terminal_cost: Cost of the last state.
        initial: The first state.
        guess: One control vector per stage.
        control_limits: Lower and upper limit of each control.
        curvature: Use the second derivatives of the dynamics. Without them the
            method is the iterated linear-quadratic regulator, which has cheaper
            and more robust steps but converges linearly.
        tolerance: Relative accuracy of the controls. The iteration ends when the
            predicted decrease of the cost is below the square of this number times
            the size of the cost, whatever the units are.
        max_iterations: Largest number of iterations.

    Returns:
        The trajectory with its feedback.

    Raises:
        ArithmeticError: If the first guess leads to an infinite cost.
        ValueError: If shapes do not fit.

    Equation:
        [EQ-CTL-DDP-001], [EQ-CTL-DDP-002].

    References:
        [EQ-CTL-DDP-001], [EQ-CTL-DDP-002], [REF-TASSA-EREZ-TODOROV-2012].

    """
    finite_entries(guess, "guess")
    small = positive_real(tolerance, "tolerance")
    integer_at_least(max_iterations, "max_iterations")
    stages = len(guess)
    if stages < 1:
        raise ValueError("guess needs at least one stage")
    n, m = len(initial), len(guess[0])
    if any(len(u) != m for u in guess) or m < 1:
        raise ValueError("every stage of the guess needs the same controls")
    limits = (
        [(-math.inf, math.inf)] * m
        if control_limits is None
        else [(float(a), float(b)) for a, b in control_limits]
    )
    if len(limits) != m or any(not a < b for a, b in limits):
        raise ValueError("control_limits needs an interval per control")
    problem = _Problem(dynamics, stage_cost, terminal_cost, n, m)

    @_equation("EQ-CTL-DDP-002")
    def clipped(u: Sequence[float]) -> list[float]:
        """Return controls inside their limits.

        References:
            [EQ-CTL-DDP-002]. Each control is projected.

        """
        return [min(max(float(v), a), b) for v, (a, b) in zip(u, limits, strict=True)]

    states, controls, cost, size = problem.rollout(
        initial, lambda k, x: clipped(guess[k]), stages
    )
    if not cost < math.inf:
        raise ArithmeticError("the first guess leads to an infinite cost")
    shift = problem.shift(states, controls[0], size)
    push = 0.0
    done = False
    norm = smallest = math.inf
    accepted = stalled = 0
    sweep = None
    for _ in range(max_iterations):
        while True:
            pushed = tuple(push * v for v in shift)
            sweep = _backward(problem, states, controls, limits, pushed, curvature)
            if sweep is not None:
                break
            push = max(1e-6, 4.0 * push)
            if push > 1e12:
                raise ArithmeticError("the cost has no curvature in the controls")
        moves, gains, costates, norm, linear, quadratic = sweep
        decrease = -(linear + 0.5 * quadratic)
        if decrease * (1.0 + push) <= small * small * size:
            done = True
            break
        stalled = 0 if decrease < smallest else stalled + 1
        smallest = min(smallest, decrease)
        if stalled > 5 and decrease <= 1e-13 * size:
            break
        improved = False
        # Below the rounding errors of the cost only the prediction can decide.
        hidden = decrease <= 1e-13 * size
        rate = 1.0
        for _ in range(40):
            policy = _policy(states, controls, moves, gains, rate, clipped)
            try:
                trial = problem.rollout(initial, policy, stages)
            except (ArithmeticError, ValueError):
                rate *= 0.5
                continue
            expected = -(rate * linear + 0.5 * rate * rate * quadratic)
            if (hidden and trial[2] - cost <= 1e-14 * size) or (
                trial[2] < cost and cost - trial[2] >= 1e-4 * expected
            ):
                improved = True
                break
            rate *= 0.5
        if improved:
            states, controls, cost, size = trial
            accepted += 1
            push = 0.0 if push < 1e-6 else push / 4.0
        else:
            if push > 1e10 or decrease <= 1e-15 * size:
                break
            push = max(1e-6, 10.0 * push)
    if sweep is None:
        raise ArithmeticError("no iteration was made")
    return OptimalTrajectory(
        states=tuple(states),
        controls=tuple(controls),
        gains=tuple(sweep[1]),
        costates=tuple(sweep[2]),
        cost=cost,
        gradient_norm=norm,
        iterations=accepted,
        converged=done,
    )


@_equation("EQ-CTL-DDP-001")
def _policy(
    states: Sequence[Vector],
    controls: Sequence[Vector],
    moves: Sequence[Vector],
    gains: Sequence[Matrix],
    rate: float,
    clipped: Callable[[Sequence[float]], list[float]],
) -> Callable[[int, Sequence[float]], list[float]]:
    """Return the policy ``u + rate d + K (x - x_old)`` inside the limits.

    References:
        [EQ-CTL-DDP-001]. The step is scaled, the feedback is not.

    """

    @_equation("EQ-CTL-DDP-001")
    def policy(k: int, x: Sequence[float]) -> list[float]:
        """Return the control of the new trajectory.

        References:
            [EQ-CTL-DDP-001]. The linear feedback is evaluated.

        """
        away = [a - b for a, b in zip(x, states[k], strict=True)]
        return clipped(
            [
                u + rate * d + math.fsum(map(mul, row, away))
                for u, d, row in zip(controls[k], moves[k], gains[k], strict=True)
            ]
        )

    return policy


_Sweep = tuple[list[Vector], list[Matrix], list[Vector], float, float, float]


@_equation("EQ-CTL-DDP-001")
@_equation("EQ-CTL-DDP-002")
def _backward(
    problem: _Problem,
    states: Sequence[Vector],
    controls: Sequence[Vector],
    limits: Sequence[tuple[float, float]],
    push: Vector,
    curvature: bool,
) -> _Sweep | None:
    """Return control steps, gains, costates and the predicted change of the cost.

    A positive ``push`` is added to the diagonal of the curvature of the cost-to-go.

    Returns:
        ``None`` if a stage has no positive curvature.

    Equation:
        [EQ-CTL-DDP-001], [EQ-CTL-DDP-002].

    References:
        [EQ-CTL-DDP-001], [EQ-CTL-DDP-002]. The cost-to-go is expanded from the
        last stage backwards.

    """
    n, m = problem.n, problem.m
    size = n + m
    last = states[-1]
    vx = [float(v) for v in problem.final_slope.evaluate(last)]
    flat = [float(v) for v in problem.final_curvature.evaluate(last)]
    vxx: Matrix = tuple(tuple(flat[n * i : n * (i + 1)]) for i in range(n))
    costate = list(vx)
    moves: list[Vector] = []
    gains: list[Matrix] = []
    costates = [tuple(costate)]
    norm, linear, quadratic = 0.0, 0.0, 0.0
    blank = [0.0] * n
    for k in reversed(range(len(controls))):
        point = (float(k), *states[k], *controls[k])
        flat = [float(v) for v in problem.slope.evaluate(point)]
        rows = [flat[size * i : size * (i + 1)] for i in range(n + 1)]
        f = transposed(rows[:n])
        first = rows[n]
        flat = [
            float(v)
            for v in problem.curvature.evaluate((*point, *(vx if curvature else blank)))
        ]
        second = [flat[size * i : size * (i + 1)] for i in range(size)]
        q = [a + math.fsum(map(mul, row, vx)) for a, row in zip(first, f, strict=True)]
        exact = [
            a + math.fsum(map(mul, row, costate))
            for a, row in zip(first, f, strict=True)
        ]
        costate = exact[:n]
        costates.append(tuple(costate))
        for v, u, (a, b) in zip(exact[n:], controls[k], limits, strict=True):
            if not ((u <= a and v > 0.0) or (u >= b and v < 0.0)):
                norm = max(norm, abs(v))
        qq = plus(second, times(f, times(vxx, transposed(f))))
        # The shift acts on the next state, so it keeps the units of the problem.
        tilted = qq
        if any(push):
            pushed = tuple(tuple(map(mul, row, push)) for row in f)
            tilted = plus(qq, times(pushed, transposed(f)))
        quu: Matrix = tuple(tuple(row[n:]) for row in tilted[n:])
        low = [a - u for (a, _), u in zip(limits, controls[k], strict=True)]
        high = [b - u for (_, b), u in zip(limits, controls[k], strict=True)]
        solved = _box_step(quu, q[n:], low, high)
        if solved is None:
            return None
        step, free = solved
        gain = [[0.0] * n for _ in range(m)]
        if free:
            factor = _cholesky([[quu[i][j] for j in free] for i in free])
            if factor is None:
                return None
            for j in range(n):
                column = _solved(factor, [-tilted[n + i][j] for i in free])
                for i, v in zip(free, column, strict=True):
                    gain[i][j] = v
        qu = q[n:]
        bend = [math.fsum(map(mul, qq[n + i][n:], step)) for i in range(m)]
        linear += math.fsum(map(mul, step, qu))
        quadratic += math.fsum(map(mul, step, bend))
        turned = transposed(gain)
        push_u = [a + b for a, b in zip(qu, bend, strict=True)]
        vx = [
            q[j]
            + math.fsum(map(mul, turned[j], push_u))
            + math.fsum(qq[n + i][j] * step[i] for i in range(m))
            for j in range(n)
        ]
        qux: Matrix = tuple(tuple(row[:n]) for row in qq[n:])
        mixed = times(turned, qux)
        inner = times(turned, times(tuple(tuple(row[n:]) for row in qq[n:]), gain))
        vxx = plus(
            plus(tuple(tuple(row[:n]) for row in qq[:n]), inner),
            plus(mixed, transposed(mixed)),
        )
        vxx = tuple(
            tuple(0.5 * (vxx[i][j] + vxx[j][i]) for j in range(n)) for i in range(n)
        )
        moves.append(tuple(step))
        gains.append(tuple(map(tuple, gain)))
    moves.reverse()
    gains.reverse()
    costates.reverse()
    return moves, gains, costates, norm, linear, quadratic
