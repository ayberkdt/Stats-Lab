"""Tables that change with time, as trains.

``X' = F(t, X)`` is solved without ever forming the table. Four methods answer
different questions.

``evolve_linear_train`` solves ``X' = A X + B`` with an implicit method. The time
becomes one more index, and every step is one linear system for a train. The defect of
the polynomial in time is computed afterwards. If the growth of the solutions of
``X' = A X`` is known, the defect gives an upper bound of the error
([EQ-TEN-DYN-001]). Stiff problems such as diffusion belong here.

``evolve_train`` takes explicit steps and truncates after each of them
([EQ-TEN-DYN-002]). ``F`` can be nonlinear. The error is an estimate.

``evolve_projected`` keeps the ranks fixed and follows the projection of ``F`` onto the
tangent space ([EQ-TEN-DYN-003]). It says how much of ``F`` was lost by this.

``evolve_split`` treats reaction and diffusion one after the other
([EQ-TEN-DYN-005]). The diffusion is solved exactly.

Main entry points:
    ``evolve_linear_train``, ``evolve_train``, ``evolve_projected``, ``evolve_split``.
    ``conserving_truncation``: a truncation that keeps the values of linear functions.

Common pitfalls:
    - All errors refer to the differential equation for the table. The error of a grid
      on which the table lives is not part of it.
    - Fixed ranks are a model. A small time step does not remove their error.

References:
    [EQ-TEN-DYN-001], [EQ-TEN-DYN-002], [EQ-TEN-DYN-003], [EQ-TEN-DYN-004],
    [REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015], [REF-DOLGOV-2019].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_real,
    integer_at_least,
    integer_seed,
    seeded_generator,
)
from uncertis.numerics.linalg import lu_solve, matrix_exponential
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.numerics.tensor._acting import extended, facing, local_product
from uncertis.numerics.tensor._kernels import Block, Kernels, active_kernels
from uncertis.numerics.tensor._sweeps import Working
from uncertis.numerics.tensor.cross import interpolate_tensor
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.systems import residual_train, solve_tensor_system
from uncertis.numerics.tensor.tangent import TangentSpace
from uncertis.numerics.tensor.train import TensorTrain, Truncation

__all__ = [
    "TrainEvolution",
    "conserving_truncation",
    "evolve_linear_train",
    "evolve_projected",
    "evolve_split",
    "evolve_train",
]

Field = Callable[[float, TensorTrain], TensorTrain]

# Every step may use this share of the error that is still allowed. Very small steps at
# the start would otherwise be asked for more digits than the arithmetic has.
_SMALLEST_SHARE = 0.03


@dataclass(frozen=True, slots=True)
class TrainEvolution:
    """The table at the requested times.

    Attributes:
        times: The requested times that were reached.
        states: The table at these times. The first one is the start.
        errors: One number for every time in the Frobenius norm. If ``bounded`` is
            true they are upper bounds, otherwise estimates.
        bounded: Whether ``errors`` are upper bounds, up to rounding.
        completed: Whether the last requested time was reached.
        steps: The sizes of the accepted steps.
        rejected: Number of steps that were repeated with a smaller size.
        limited: Whether the largest rank was reached in a truncation or a solve.
        outside: For fixed ranks: the part of the right-hand side at every time that
            the ranks cannot follow, relative to its norm. Empty for other methods.
        reason: Why the method stopped before the last time, or an empty text.

    References:
        [EQ-TEN-DYN-001], [EQ-TEN-DYN-002], [EQ-TEN-DYN-003].

    """

    times: tuple[float, ...]
    states: tuple[TensorTrain, ...] = field(repr=False)
    errors: tuple[float, ...]
    bounded: bool
    completed: bool
    steps: tuple[float, ...] = field(repr=False)
    rejected: int = 0
    limited: bool = False
    outside: tuple[float, ...] = ()
    reason: str = ""


@_equation("EQ-TEN-DYN-004")
@_equation("EQ-TEN-TT-002")
def conserving_truncation(
    table: TensorTrain,
    functionals: Sequence[TensorTrain],
    *,
    tolerance: float | None = 1e-10,
    max_rank: int | None = None,
    values: Sequence[float] | None = None,
) -> Truncation:
    """Return a train with smaller ranks and the same values of linear functions.

    The table is truncated and then moved by the shortest way to a table with the
    required values. For the values of the given table this makes the error of the
    truncation smaller, never larger.

    Args:
        table: The train.
        functionals: Trains ``m`` whose scalar products ``<m, table>`` are kept.
        tolerance: As for ``TensorTrain.truncated``.
        max_rank: Largest rank of the result, or ``None``. The ranks of the
            functionals need a part of it.
        values: Required values. The default is those of the given table.

    Returns:
        The train and its error.

    Raises:
        ValueError: If the functionals depend on each other or leave no room below
            the largest rank.

    Equation:
        [EQ-TEN-DYN-004].

    References:
        [EQ-TEN-DYN-004], [EQ-TEN-TT-002].

    """
    if not functionals:
        return table.truncated(tolerance, max_rank)
    room = max_rank
    if max_rank is not None:
        room = max_rank - sum(max(m.ranks, default=1) for m in functionals)
        if room < 1:
            raise ValueError("the functionals leave no room below the largest rank")
    goals = values if values is not None else [m.inner(table) for m in functionals]
    if len(goals) != len(functionals):
        raise ValueError("every functional needs one value")
    cut = table.truncated(tolerance, room)
    kept = cut.train + _shortest_way(cut.train, functionals, goals)
    error = (kept - table).norm
    return Truncation(
        train=kept,
        relative_error=error / cut.norm if cut.norm > 0.0 else 0.0,
        tolerance=tolerance,
        norm=cut.norm,
        limited=cut.limited,
        ranks_before=cut.ranks_before,
        singular_values=cut.singular_values,
    )


@_equation("EQ-TEN-DYN-004")
def _shortest_way(
    table: TensorTrain, functionals: Sequence[TensorTrain], goals: Sequence[float]
) -> TensorTrain:
    """Return the smallest change that gives linear functions the values ``goals``.

    References:
        [EQ-TEN-DYN-004]. A combination of the functionals.

    """
    sizes = [m.norm for m in functionals]
    if min(sizes) <= 0.0:
        raise ValueError("a functional is zero")
    gram = tuple(
        tuple(a.inner(b) / (p * q) for b, q in zip(functionals, sizes, strict=True))
        for a, p in zip(functionals, sizes, strict=True)
    )
    missing = tuple(
        (goal - m.inner(table)) / p
        for goal, m, p in zip(goals, functionals, sizes, strict=True)
    )
    try:
        factors = lu_solve(gram, missing)
    except (ValueError, ArithmeticError):
        raise ValueError("the functionals depend on each other") from None
    if max(map(abs, factors)) > 1e8 * max(map(abs, missing)):
        raise ValueError("the functionals depend on each other")
    change = functionals[0].scaled(factors[0] / sizes[0])
    for m, factor, size in zip(functionals[1:], factors[1:], sizes[1:], strict=True):
        change = change + m.scaled(factor / size)
    return change


@_equation("EQ-TEN-DYN-002")
def _checked_times(times: Sequence[float]) -> list[float]:
    """Return the times as floats after a check of their order.

    References:
        [EQ-TEN-DYN-002]. No equation is evaluated.

    """
    found = [float(t) for t in times]
    if len(found) < 2 or not all(map(math.isfinite, found)):
        raise ValueError("times must hold a start and at least one later time")
    if any(b <= a for a, b in zip(found, found[1:], strict=False)):
        raise ValueError("times must increase")
    return found


class _Collocation:
    """The Radau points of a step and the matrices of a polynomial through them.

    The unknown values at the points are multiplied by the roots of the weights, so
    that the norm of all of them is that of the polynomial in the mean over the step.

    References:
        [EQ-TEN-DYN-001].

    """

    __slots__ = ("count", "initial", "last", "roots", "slopes", "system", "values")

    @_equation("EQ-TEN-DYN-001")
    def __init__(self, count: int) -> None:
        """Compute the matrices for a number of points.

        References:
            [EQ-TEN-DYN-001]. Barycentric formulas for the polynomial through the
            start and the points.

        """
        nodes, weights = _radau_points(count)
        points = [0.0, *nodes]
        self.count = count
        self.roots = [math.sqrt(w) for w in weights]
        size = count + 1
        factors = [
            1.0 / math.prod(points[i] - points[j] for j in range(size) if j != i)
            for i in range(size)
        ]
        slopes = [[0.0] * size for _ in range(size)]
        for i in range(size):
            for j in range(size):
                if i != j:
                    slopes[i][j] = factors[j] / factors[i] / (points[i] - points[j])
            slopes[i][i] = -math.fsum(slopes[i])
        scale = [1.0, *(1.0 / r for r in self.roots)]
        self.system = [
            [self.roots[i] * slopes[i + 1][j + 1] * scale[j + 1] for j in range(count)]
            for i in range(count)
        ]
        self.initial = [-self.roots[i] * slopes[i + 1][0] for i in range(count)]
        self.last = [0.0] * (count - 1) + [scale[-1]]
        between, shares = uniform_gauss_rule(size, 0.0, 1.0)
        self.values = []
        for x, share in zip(between, shares, strict=True):
            parts = [f / (x - p) for f, p in zip(factors, points, strict=True)]
            total = math.fsum(parts)
            root = math.sqrt(share)
            self.values.append([root * p / total for p in parts])
        self.slopes = [
            [
                scale[j] * math.fsum(row[k] * slopes[k][j] for k in range(size))
                for j in range(size)
            ]
            for row in self.values
        ]
        self.values = [
            [v * s for v, s in zip(row, scale, strict=True)] for row in self.values
        ]


@_equation("EQ-TEN-DYN-001")
def _radau_points(count: int) -> tuple[list[float], list[float]]:
    """Return the points and weights of the right Radau rule on the unit interval.

    References:
        [EQ-TEN-DYN-001]. The roots of ``P_s - P_(s-1)``, found between those of
        ``P_(s-1)`` by bisection and Newton steps.

    """

    @_equation("EQ-TEN-DYN-001")
    def legendre(x: float) -> tuple[float, float]:
        """Return the polynomials of the degrees ``count - 1`` and ``count``.

        References:
            [EQ-TEN-DYN-001]. The recursion with three terms.

        """
        before, now = 1.0, x
        for k in range(1, count):
            before, now = now, ((2 * k + 1) * x * now - k * before) / (k + 1)
        return before, now

    if count == 1:
        return [1.0], [1.0]
    points = []
    samples = 64 * count
    grid = [-math.cos(math.pi * (i + 0.5) / samples) for i in range(samples)]
    values = [b - a for a, b in map(legendre, grid)]
    for low, high, first, second in zip(
        grid, grid[1:], values, values[1:], strict=False
    ):
        if first * second > 0.0:
            continue
        for _ in range(80):
            middle = 0.5 * (low + high)
            a, b = legendre(middle)
            if (b - a) * first > 0.0:
                low = middle
            else:
                high = middle
        points.append(0.5 * (low + high))
    points = [*points[: count - 1], 1.0]
    weights = []
    for x in points:
        a, _ = legendre(x)
        weights.append((1.0 + x) / (count * a) ** 2)
    total = math.fsum(weights)
    return [0.5 * (1.0 + x) for x in points], [w / total for w in weights]


@_equation("EQ-TEN-DYN-001")
@_equation("EQ-TEN-DYN-004")
@_source("REF-DOLGOV-2019", where=None, relation="background")
def evolve_linear_train(
    matrix: TensorMatrix,
    start: TensorTrain,
    times: Sequence[float],
    *,
    source: TensorTrain | None = None,
    growth: float | None = None,
    tolerance: float = 1e-6,
    stages: int = 6,
    max_rank: int | None = None,
    structure: str = "coercive",
    conserved: Sequence[TensorTrain] = (),
    max_steps: int = 1000,
) -> TrainEvolution:
    """Solve ``X' = A X + B`` with an implicit method of high order.

    In every step the solution is a polynomial in time that meets the equation at the
    Radau points. Its values at the points form one table with one more index, the
    solution of one linear system. The defect of the polynomial between the points is
    integrated exactly and gives the error of the step.

    Args:
        matrix: ``A``, constant in time, with square cores.
        start: The table at the first time.
        times: Increasing times. The first one belongs to the start.
        source: ``B``, constant in time, or ``None``.
        growth: A number ``g`` with ``<X, A X> <= g <X, X>`` for all tables ``X``,
            zero for diffusion without sources. With it the errors are upper bounds.
            Without it they hold only if ``g = 0`` is true. A value that one of the
            computed tables contradicts is refused.
        tolerance: Error at the last time relative to the norm of the start, before
            the factor of growth.
        stages: Number of points in a step.
        max_rank: Largest rank of the solution, or ``None``.
        structure: As for ``solve_tensor_system``. The default fits matrices with
            ``growth <= 0``.
        conserved: Trains ``m`` whose scalar products with the table do not change.
            They are kept exactly.
        max_steps: Largest number of steps, with those that are repeated.

    Returns:
        The states with their errors. If the tolerance cannot be met, for example
        because of ``max_rank``, the evolution ends early with ``completed=False``.

    Raises:
        ValueError: If the shapes do not fit, a value is out of range, a functional
            in ``conserved`` changes with time, or ``growth`` is too small.

    Equation:
        [EQ-TEN-DYN-001].

    References:
        [EQ-TEN-DYN-001], [EQ-TEN-DYN-004], [REF-DOLGOV-2019].

    """
    integer_at_least(max_steps, "max_steps", 0)
    integer_at_least(max_steps, "max_steps", 0)
    moments = _checked_times(times)
    if growth is not None:
        finite_real(growth, "growth")
    if not tolerance > 0.0 or not 1 <= stages <= 16 or max_steps < 1:
        raise ValueError("tolerance, stages or max_steps are out of range")
    if matrix.row_shape != start.shape or matrix.column_shape != start.shape:
        raise ValueError("the matrix does not fit the start")
    if source is not None and source.shape != start.shape:
        raise ValueError("the source does not fit the start")
    goals = _conserved_values(matrix, source, conserved, start)
    space = _TimeAndSpace(_Collocation(stages), matrix)
    whole = moments[-1] - moments[0]
    speed = _speed(matrix, start, source)
    scale = max(start.norm, speed * whole if start.norm == 0.0 else 0.0)
    size = whole if speed == 0.0 else min(whole, 0.5 * scale / speed)
    state, error, now = start, 0.0, moments[0]
    states, errors, reached = [start], [0.0], [now]
    steps: list[float] = []
    rejected, blocked, limited, reason = 0, 0, False, ""
    budget = tolerance * scale
    for goal in moments[1:]:
        while now < goal and not reason:
            left = goal - now
            h = left if size >= left else min(size, 0.5 * left + 0.2 * size)
            # A share of what is left, so that the sum never exceeds the tolerance.
            allowed = budget * max(h / (moments[-1] - now), _SMALLEST_SHARE)
            weight = _defect_weight(growth or 0.0, h)
            found = _linear_step(
                space,
                state,
                source,
                h,
                0.7 * allowed / weight,
                max_rank,
                structure,
            )
            limited = limited or found.limited
            ratio = weight * found.defect / (0.7 * allowed) if allowed > 0.0 else 0.0
            change = 0.9 * max(ratio, 1e-8) ** (-1.0 / (stages + 1))
            if ratio > 1.0:
                rejected += 1
                blocked = blocked + 1 if found.limited and not found.converged else 0
                if blocked >= 3:
                    reason = "the largest rank does not allow the tolerance"
                elif rejected + len(steps) >= max_steps or h <= 1e-12 * whole:
                    reason = "the number or the size of the steps is at its limit"
                    if not found.converged:
                        reason = f"a linear system was not solved: {found.reason}"
                size = h * (min(0.8, max(0.1, change)) if found.converged else 0.3)
                continue
            if growth is not None:
                _check_growth(matrix, found.state, growth)
            length = found.state.norm
            cut = conserving_truncation(
                found.state,
                conserved,
                tolerance=0.3 * allowed / length if length > 0.0 else None,
                max_rank=max_rank,
                values=goals,
            )
            if cut.limited and cut.error > 0.3 * allowed:
                limited = True
                reason = "the largest rank does not allow the tolerance"
                break
            blocked = 0
            budget -= weight * found.defect + cut.error
            error = math.exp((growth or 0.0) * h) * error
            error += weight * found.defect + cut.error
            state = cut.train
            now = goal if h == left else now + h
            steps.append(h)
            if h >= size or change < 1.0:
                size = h * min(5.0, max(0.5, change))
            if rejected + len(steps) >= max_steps and now < moments[-1]:
                reason = "the number of steps is at its limit"
        if reason:
            break
        states.append(state)
        errors.append(error)
        reached.append(goal)
    return TrainEvolution(
        times=tuple(reached),
        states=tuple(states),
        errors=tuple(errors),
        bounded=growth is not None,
        completed=not reason,
        steps=tuple(steps),
        rejected=rejected,
        limited=limited,
        reason=reason,
    )


@_equation("EQ-TEN-DYN-001")
def _defect_weight(growth: float, h: float) -> float:
    """Return the factor between the mean defect of a step and the error.

    References:
        [EQ-TEN-DYN-001]. ``((e^(2 g h) - 1) / (2 g h))^(1/2)``, one for ``g = 0``.

    """
    x = 2.0 * growth * h
    return math.sqrt(math.expm1(x) / x) if abs(x) > 1e-12 else 1.0


@dataclass(frozen=True, slots=True)
class _Step:
    """The end of one implicit step and the size of its defect.

    References:
        [EQ-TEN-DYN-001].

    """

    state: TensorTrain
    defect: float
    converged: bool
    limited: bool
    reason: str


@_equation("EQ-TEN-DYN-001")
class _TimeAndSpace:
    """The matrices ``T x 1 - h (V x A)`` for all steps.

    Only the first core depends on the step, so that the others are built once.

    References:
        [EQ-TEN-DYN-001], [EQ-TEN-MPO-001].

    """

    __slots__ = ("rule", "shape", "tail", "unit")

    @_equation("EQ-TEN-DYN-001")
    def __init__(self, rule: _Collocation, matrix: TensorMatrix) -> None:
        """Build the cores behind the index of time.

        References:
            [EQ-TEN-DYN-001]. The cores of a sum of two products.

        """
        one = TensorMatrix.identity((1,))
        plain = one.kronecker(TensorMatrix.identity(matrix.row_shape))
        self.rule, self.shape = rule, matrix.row_shape
        self.tail = (plain + one.kronecker(matrix)).cores[1:]
        self.unit = [
            [float(i == j) for j in range(rule.count)] for i in range(rule.count)
        ]

    @_equation("EQ-TEN-DYN-001")
    def system(self, h: float) -> TensorMatrix:
        """Return the matrix of the equations at the points.

        References:
            [EQ-TEN-DYN-001].

        """
        return self._joined(self.rule.system, self.unit, h)

    @_equation("EQ-TEN-DYN-001")
    def between(self, h: float) -> TensorMatrix:
        """Return the matrix from the values at the points to the defect.

        References:
            [EQ-TEN-DYN-001].

        """
        return self._joined(self.rule.slopes, self.rule.values, h)

    @_equation("EQ-TEN-DYN-001")
    @_equation("EQ-TEN-MPO-001")
    def _joined(
        self,
        slopes: Sequence[Sequence[float]],
        values: Sequence[Sequence[float]],
        h: float,
    ) -> TensorMatrix:
        """Return ``slopes x 1 - h (values x A)``.

        References:
            [EQ-TEN-DYN-001], [EQ-TEN-MPO-001].

        """
        first = [
            [[[a, -h * b]] for a, b in zip(p, q, strict=True)]
            for p, q in zip(slopes, values, strict=True)
        ]
        return TensorMatrix([first, *self.tail])


@_equation("EQ-TEN-DYN-001")
def _linear_step(
    space: _TimeAndSpace,
    state: TensorTrain,
    source: TensorTrain | None,
    h: float,
    allowed: float,
    max_rank: int | None,
    structure: str,
) -> _Step:
    """Solve for the values at the points of a step and measure the defect.

    References:
        [EQ-TEN-DYN-001].

    """
    rule = space.rule
    right = TensorTrain.from_vectors([rule.initial]).outer(state)
    if source is not None:
        right = right + TensorTrain.from_vectors([rule.roots]).outer(source.scaled(h))
    size = right.norm
    if size == 0.0:
        return _Step(state, 0.0, True, False, "")
    found = solve_tensor_system(
        space.system(h),
        right,
        tolerance=min(1e-2, max(1e-14, 0.3 * allowed / size)),
        structure=structure,
        start=TensorTrain.from_vectors([rule.roots]).outer(state),
        max_rank=max_rank,
    )
    values = found.solution
    first = [[0.0] * len(values.cores[0][0][0])]
    longer = TensorTrain([[first, *values.cores[0]], *values.cores[1:]])
    path = longer + TensorTrain.from_vectors([[1.0] + [0.0] * rule.count]).outer(state)
    weights = [math.sqrt(w) for w in uniform_gauss_rule(rule.count + 1, 0.0, 1.0)[1]]
    drive = TensorTrain.from_vectors([weights]).outer(
        source.scaled(h)
        if source is not None
        else TensorTrain.from_vectors([[0.0] * n for n in state.shape])
    )
    defect = residual_train(space.between(h), path, drive, 0.5).norm
    return _Step(
        state=values.summed({0: rule.last}),
        defect=defect,
        converged=found.converged,
        limited=found.limited,
        reason=found.reason,
    )


@_equation("EQ-TEN-DYN-001")
def _speed(
    matrix: TensorMatrix, state: TensorTrain, source: TensorTrain | None
) -> float:
    """Return the norm of ``A X + B``.

    References:
        [EQ-TEN-DYN-001].

    """
    zero = TensorTrain.from_vectors([[0.0] * n for n in state.shape])
    drive = zero if source is None else source.scaled(-1.0)
    return residual_train(matrix, state, drive, 0.5).norm


@_equation("EQ-TEN-DYN-004")
def _conserved_values(
    matrix: TensorMatrix,
    source: TensorTrain | None,
    conserved: Sequence[TensorTrain],
    start: TensorTrain,
) -> list[float]:
    """Return the values of linear functions after a check that they are constant.

    References:
        [EQ-TEN-DYN-004]. ``m`` is constant if ``A' m = 0`` and ``<m, B> = 0``.

    """
    goals = []
    if conserved:
        turned, bound = matrix.transposed(), matrix.norm_bounds(0)[1]
    for m in conserved:
        change = turned.apply(m, 1e-2).norm
        drift = 0.0 if source is None else abs(m.inner(source))
        size = m.norm
        if change > 1e-11 * bound * size or (
            source is not None and drift > 1e-11 * size * source.norm
        ):
            raise ValueError("a functional in conserved changes with time")
        goals.append(m.inner(start))
    return goals


@_equation("EQ-TEN-DYN-001")
def _check_growth(matrix: TensorMatrix, state: TensorTrain, growth: float) -> None:
    """Refuse a stated growth that a table contradicts.

    References:
        [EQ-TEN-DYN-001]. ``<X, A X> <= g <X, X>``.

    """
    square = state.inner(state)
    if square == 0.0:
        return
    found = matrix.bilinear(state, state) / square
    if found > growth + 1e-9 * (abs(found) + abs(growth)) + 1e-12:
        raise ValueError(
            f"growth={growth:g} is too small: a computed table grows with {found:g}"
        )


# The coefficients of the pair of the orders five and four.
_NODES = (0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0)
_TABLE: tuple[tuple[float, ...], ...] = (
    (),
    (0.2,),
    (3.0 / 40.0, 9.0 / 40.0),
    (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
    (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
    (
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
    ),
    (
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    ),
)
_DIFFERENCE = (
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
)


@_equation("EQ-TEN-DYN-002")
@_equation("EQ-TEN-DYN-004")
def evolve_train(
    rhs: Field | TensorMatrix,
    start: TensorTrain,
    times: Sequence[float],
    *,
    tolerance: float = 1e-5,
    max_rank: int | None = None,
    conserved: Sequence[TensorTrain] = (),
    max_steps: int = 10000,
) -> TrainEvolution:
    """Solve ``X' = F(t, X)`` with explicit steps and truncations.

    A Runge-Kutta pair of the orders five and four gives the step and an estimate of
    its error. Every sum of trains is truncated so that its error is a small part of
    what the step may contribute. The ranks follow the solution, also from a start
    with small ranks.

    Args:
        rhs: ``F(t, X)`` as a function that returns a train, or a constant matrix.
        start: The table at the first time.
        times: Increasing times. The first one belongs to the start.
        tolerance: Allowed sum of the local errors relative to the largest norm of
            the states so far.
        max_rank: Largest rank, or ``None``. If it does not allow the tolerance the
            evolution ends early.
        conserved: Trains ``m`` whose scalar products with the table do not change.
            They are kept exactly. It is the duty of the caller that ``F`` has this
            property.
        max_steps: Largest number of steps, with those that are repeated.

    Returns:
        The states. ``errors`` are sums of estimated local errors. The true error is
        larger if solutions of the equation move away from each other.

    Raises:
        ValueError: If the shapes do not fit or a value is out of range.

    Equation:
        [EQ-TEN-DYN-002].

    References:
        [EQ-TEN-DYN-002], [EQ-TEN-DYN-004]. For stiff equations the steps become very
        small; ``evolve_linear_train`` is made for them.

    """
    integer_at_least(max_steps, "max_steps", 0)
    integer_at_least(max_steps, "max_steps", 0)
    moments = _checked_times(times)
    if not tolerance > 0.0 or max_steps < 1:
        raise ValueError("tolerance and max_steps must be positive")
    field = _as_field(rhs, start)
    goals = [m.inner(start) for m in conserved]
    whole = moments[-1] - moments[0]
    now, state, error = moments[0], start, 0.0
    slope = _checked_slope(field, now, state)
    scale = state.norm
    speed = slope.norm
    size = whole if speed == 0.0 else min(whole, 0.05 * max(scale, 1e-300) / speed)
    if scale == 0.0:
        size, scale = 1e-3 * whole, speed * whole
    states, errors, reached = [start], [0.0], [now]
    steps: list[float] = []
    rejected, limited, reason = 0, False, ""
    for goal in moments[1:]:
        while now < goal and not reason:
            left = goal - now
            h = min(size, left)
            allowed = tolerance * scale * h / whole
            if allowed == 0.0:
                allowed = 1e-300
            slopes = [slope]
            fresh = state
            for node, row in zip(_NODES[1:], _TABLE[1:], strict=True):
                fresh = _combined(
                    state, [(h * c, k) for c, k in zip(row, slopes, strict=True)]
                )
                fresh = _cut(fresh, 0.05 * allowed)
                slopes.append(
                    _cut(
                        _checked_slope(field, now + node * h, fresh), 0.05 * allowed / h
                    )
                )
            local = _combined(
                None, [(h * c, k) for c, k in zip(_DIFFERENCE, slopes, strict=True)]
            ).norm
            ratio = local / (0.7 * allowed)
            change = 0.9 * max(ratio, 1e-8) ** -0.2
            if not ratio <= 1.0:
                rejected += 1
                size = h * min(0.8, max(0.1, change if change == change else 0.1))
                if rejected + len(steps) >= max_steps or now + 0.1 * size == now:
                    reason = "the number or the size of the steps is at its limit"
                continue
            cut = conserving_truncation(
                fresh,
                conserved,
                tolerance=0.2 * allowed / max(fresh.norm, 1e-300),
                max_rank=max_rank,
                values=goals,
            )
            if cut.limited and cut.error > 0.2 * allowed:
                limited, reason = True, "the largest rank does not allow the tolerance"
                break
            error += local + cut.error + 0.1 * allowed
            now = goal if h == left else now + h
            state = cut.train
            slope = _cut(_checked_slope(field, now, state), 0.05 * allowed / h)
            scale = max(scale, cut.norm)
            steps.append(h)
            if h == size or change < 1.0:
                size = h * min(5.0, max(0.2, change))
            if rejected + len(steps) >= max_steps and now < moments[-1]:
                reason = "the number of steps is at its limit"
        if reason:
            break
        states.append(state)
        errors.append(error)
        reached.append(goal)
    return TrainEvolution(
        times=tuple(reached),
        states=tuple(states),
        errors=tuple(errors),
        bounded=False,
        completed=not reason,
        steps=tuple(steps),
        rejected=rejected,
        limited=limited,
        reason=reason,
    )


@_equation("EQ-TEN-DYN-002")
def _as_field(rhs: Field | TensorMatrix, start: TensorTrain) -> Field:
    """Return a right-hand side as a function.

    References:
        [EQ-TEN-DYN-002]. No equation is evaluated.

    """
    if not isinstance(rhs, TensorMatrix):
        return rhs
    if rhs.row_shape != start.shape or rhs.column_shape != start.shape:
        raise ValueError("the matrix does not fit the start")
    matrix = rhs
    return lambda _, table: matrix.apply(table, 1e-15).train


@_equation("EQ-TEN-DYN-002")
def _checked_slope(field: Field, t: float, state: TensorTrain) -> TensorTrain:
    """Return the right-hand side after a check of its shape.

    References:
        [EQ-TEN-DYN-002]. No equation is evaluated.

    """
    found = field(t, state)
    if found.shape != state.shape:
        raise ValueError("the right-hand side has another shape than the state")
    return found


@_equation("EQ-TEN-TT-001")
def _combined(
    first: TensorTrain | None, terms: Sequence[tuple[float, TensorTrain]]
) -> TensorTrain:
    """Return a sum of trains with factors.

    References:
        [EQ-TEN-TT-001]. Terms with the factor zero are left out.

    """
    total = first
    for factor, train in terms:
        if factor != 0.0:
            part = train.scaled(factor)
            total = part if total is None else total + part
    if total is None:
        raise ValueError("a sum needs at least one term")
    return total


@_equation("EQ-TEN-TT-002")
def _cut(table: TensorTrain, allowed: float) -> TensorTrain:
    """Truncate a train to an absolute error.

    References:
        [EQ-TEN-TT-002].

    """
    size = table.norm
    return table if size == 0.0 else table.truncated(allowed / size).train


@_equation("EQ-TEN-DYN-003")
@_source("REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015", where=None, relation="background")
@_source("REF-KIERI-LUBICH-WALACH-2016", where=None, relation="background")
def evolve_projected(
    rhs: Field | TensorMatrix,
    start: TensorTrain,
    times: Sequence[float],
    *,
    steps: int = 100,
    order: int = 2,
    ranks: Sequence[int] | None = None,
    seed: int = 0,
) -> TrainEvolution:
    """Follow ``X' = F(t, X)`` on the trains with fixed ranks.

    The projection onto the tangent space is a sum of ``2 d - 1`` projections. The
    equation with each of them alone changes one core or one matrix between two cores.
    The steps for all of them are taken one after the other. No inverse of a singular
    value appears, so that small ones do no harm.

    Args:
        rhs: ``F(t, X)`` as a function that returns a train, or a constant matrix.
        start: The table at the first time.
        times: Increasing times. The first one belongs to the start.
        steps: Number of steps of equal size from the first to the last time, at
            least. Every interval between two times gets a whole number of steps.
        order: One for a single sweep in every step, two for a sweep and its mirror
            image.
        ranks: The fixed ranks, at least those of the start. The default is the ranks
            of the start. New directions are random and have the weight zero.
        seed: Seed of the random directions.

    Returns:
        The states. ``errors`` compare with a run of half as many steps, which
        contains the error of the steps and not that of the fixed ranks. ``outside``
        is a sign of the latter.

    Raises:
        ValueError: If the shapes do not fit or a value is out of range.

    Equation:
        [EQ-TEN-DYN-003].

    References:
        [EQ-TEN-DYN-003], [REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015],
        [REF-KIERI-LUBICH-WALACH-2016]. The small equations are solved with one step
        of the classical Runge-Kutta method, so that ``F`` must not be stiff for the
        step.

    """
    integer_seed(seed)
    moments = _checked_times(times)
    if steps < 2 or order not in (1, 2):
        raise ValueError("steps must be at least 2 and order 1 or 2")
    field = _as_field(rhs, start)
    whole = moments[-1] - moments[0]
    counts = [
        2 * max(1, math.ceil(0.5 * steps * (b - a) / whole - 1e-9))
        for a, b in zip(moments, moments[1:], strict=False)
    ]
    first = _enlarged(start, ranks, seed)
    runs = []
    for divisor in (1, 2):
        path = _Splitting(active_kernels(), rhs, first, order)
        found = [first]
        for a, b, count in zip(moments, moments[1:], counts, strict=False):
            path.advance(a, b, count // divisor)
            found.append(path.state())
        runs.append(found)
    outside = []
    for t, state in zip(moments, runs[0], strict=True):
        slope = field(t, state)
        size = slope.norm
        try:
            space = TangentSpace(state.round(1e-14))
        except ValueError:
            outside.append(math.nan)
            continue
        part = space.project(slope).to_train()
        outside.append((slope - part).norm / size if size > 0.0 else 0.0)
    return TrainEvolution(
        times=tuple(moments),
        states=(start, *runs[0][1:]),
        errors=tuple((a - b).norm for a, b in zip(*runs, strict=True)),
        bounded=False,
        completed=True,
        steps=tuple(
            (b - a) / count
            for a, b, count in zip(moments, moments[1:], counts, strict=False)
            for _ in range(count)
        ),
        outside=tuple(outside),
    )


@_equation("EQ-TEN-DYN-003")
def _enlarged(
    start: TensorTrain, ranks: Sequence[int] | None, seed: int
) -> TensorTrain:
    """Return the same table with larger ranks.

    References:
        [EQ-TEN-DYN-003]. Random cores are added with the factor zero in the last.

    """
    if ranks is None:
        return start
    wanted, shape = list(ranks), start.shape
    if len(wanted) != len(shape) - 1 or any(
        r < own for r, own in zip(wanted, start.ranks, strict=False)
    ):
        raise ValueError("ranks must be at least those of the start")
    rng = seeded_generator(seed)
    extra = [1, *(r - own for r, own in zip(wanted, start.ranks, strict=True)), 1]
    if max(extra[1:-1], default=0) == 0:
        return start
    bounds = [1, *wanted, 1]
    cores = []
    old = [1, *start.ranks, 1]
    for k, n in enumerate(shape):
        rows, columns = bounds[k], bounds[k + 1]
        core = []
        for i in range(n):
            block = [[rng.gauss(0.0, 1.0) for _ in range(columns)] for _ in range(rows)]
            for a in range(old[k]):
                for b in range(columns):
                    own = b < old[k + 1]
                    block[a][b] = start.cores[k][i][a][b] if own else 0.0
            if k == len(shape) - 1:
                for a in range(old[k], rows):
                    block[a][0] = 0.0
            core.append(block)
        cores.append(core)
    return TensorTrain(cores)


class _Splitting:
    """The projector-splitting integrator for trains.

    References:
        [EQ-TEN-DYN-003], [REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015].

    """

    __slots__ = (
        "acting",
        "behind",
        "field",
        "front",
        "kernels",
        "mirror",
        "order",
        "work",
    )

    @_equation("EQ-TEN-DYN-003")
    def __init__(
        self,
        kernels: Kernels,
        rhs: Field | TensorMatrix,
        start: TensorTrain,
        order: int,
    ) -> None:
        """Prepare the cores: all but the first one have orthonormal rows.

        References:
            [EQ-TEN-DYN-003].

        """
        self.kernels, self.order = kernels, order
        self.acting = rhs.acting() if isinstance(rhs, TensorMatrix) else None
        self.field = None if isinstance(rhs, TensorMatrix) else rhs
        self.mirror = False
        self.work = Working.of(kernels, start.cores)
        self.behind: list[tuple[Block, int]] = []
        self.front: tuple[Block, int] = (kernels.matrix((1.0,), 1), 0)
        self._settle()

    @_equation("EQ-TEN-TT-002")
    def _settle(self) -> None:
        """Make the rows of all cores but the first one orthonormal.

        References:
            [EQ-TEN-TT-002].

        """
        self.work.orthogonal_rows()
        size = math.ldexp(1.0, self.work.exponent)
        self.work.cores[0] = self.kernels.scaled(self.work.cores[0], size)
        self.work.exponent = 0

    @_equation("EQ-TEN-DYN-003")
    def state(self) -> TensorTrain:
        """Return the present table.

        References:
            [EQ-TEN-DYN-003]. No equation is evaluated.

        """
        return TensorTrain(self.work.nested())

    @_equation("EQ-TEN-DYN-003")
    def _turn(self, work: Working) -> Working:
        """Return the train with the opposite order of its indices.

        References:
            [EQ-TEN-DYN-003]. No equation is evaluated.

        """
        ranks = work.ranks
        cores = [
            self.kernels.mirrored(c, ranks[k], ranks[k + 1])
            for k, c in enumerate(work.cores)
        ]
        return Working(
            self.kernels, cores[::-1], work.shape[::-1], ranks[::-1], work.exponent
        )

    @_equation("EQ-TEN-DYN-003")
    def advance(self, begin: float, end: float, count: int) -> None:
        """Take a number of steps of equal size.

        References:
            [EQ-TEN-DYN-003]. Order two: half a step with a sweep and half a step with
            the sweep in the opposite direction.

        """
        h = (end - begin) / count
        for i in range(count):
            t = begin + i * h
            if self.order == 1:
                self._sweep(t, h)
                self._settle()
                continue
            self._sweep(t, 0.5 * h)
            self.work, self.mirror = self._turn(self.work), True
            self._sweep(t + 0.5 * h, 0.5 * h)
            self.work, self.mirror = self._turn(self.work), False

    @_equation("EQ-TEN-DYN-003")
    def _sweep(self, t: float, h: float) -> None:
        """Solve the small equations from the first to the last core.

        References:
            [EQ-TEN-DYN-003]. Forward for a core, backward for a matrix between two
            cores.

        """
        kernels, work = self.kernels, self.work
        d = len(work.cores)
        self._prepare()
        for k in range(d):
            work.cores[k] = self._flow(t, h, k, None)
            if k == d - 1:
                return
            q, carry = kernels.qr(
                kernels.folded(work.cores[k], work.ranks[k] * work.shape[k])
            )
            work.cores[k] = kernels.folded(q, work.ranks[k])
            self._extend(k)
            carry = self._flow(t, h, k, carry)
            work.cores[k + 1] = kernels.product(carry, work.cores[k + 1])

    @_equation("EQ-TEN-ALS-001")
    def _prepare(self) -> None:
        """Contract the matrix with the bases behind every bond.

        References:
            [EQ-TEN-ALS-001]. Nothing is done for a right-hand side without a matrix.

        """
        if self.acting is None:
            return
        one = self.kernels.matrix((1.0,), 1)
        d = len(self.work.cores)
        self.front = (one, 0)
        self.behind = [(one, 0)] * (d + 1)
        for j in range(d - 1, 0, -1):
            block, exponent = self.behind[j + 1]
            core = self.work.cores[j]
            place = d - 1 - j if self.mirror else j
            block, more = extended(
                self.acting, place, block, core, core, mirrored=self.mirror
            )
            self.behind[j] = (block, exponent + more)

    @_equation("EQ-TEN-ALS-001")
    def _extend(self, k: int) -> None:
        """Contract the matrix with the new basis in front of a bond.

        References:
            [EQ-TEN-ALS-001]. Nothing is done for a right-hand side without a matrix.

        """
        if self.acting is None:
            return
        work = self.work
        core = self.kernels.mirrored(work.cores[k], work.ranks[k], work.ranks[k + 1])
        place = len(work.cores) - 1 - k if self.mirror else k
        block, more = extended(
            self.acting, place, self.front[0], core, core, mirrored=not self.mirror
        )
        self.front = (block, self.front[1] + more)

    @_equation("EQ-TEN-DYN-003")
    def _flow(self, t: float, h: float, k: int, carry: Block | None) -> Block:
        """Return the solution of one small equation after the time ``h``.

        Args:
            t: The time.
            h: The step.
            k: Position of the core.
            carry: The matrix behind the core, or ``None`` for the core itself.

        References:
            [EQ-TEN-DYN-003]. One step of the classical Runge-Kutta method.

        """
        kernels = self.kernels
        bond = carry is not None
        sign = -h if bond else h
        begin = self.work.cores[k] if carry is None else carry
        slope = self._slope(t, k, begin, bond)
        total = slope
        for part, weight in ((0.5, 2.0), (0.5, 2.0), (1.0, 1.0)):
            place = kernels.combined(begin, part * sign, slope)
            slope = self._slope(t + part * h, k, place, bond)
            total = kernels.combined(total, weight, slope)
        return kernels.combined(begin, sign / 6.0, total)

    @_equation("EQ-TEN-DYN-003")
    def _slope(self, t: float, k: int, present: Block, bond: bool) -> Block:
        """Return the projected right-hand side for one core or matrix.

        References:
            [EQ-TEN-DYN-003]. The train of ``F`` is multiplied with the bases on both
            sides.

        """
        kernels, work = self.kernels, self.work
        if self.acting is not None:
            d = len(work.cores)
            place = d - 1 - k if self.mirror else k
            behind, exponent = self.behind[k + 1]
            size = work.ranks[k + 1] if bond else work.ranks[k]
            block = local_product(
                self.acting,
                () if bond else (place,),
                facing(kernels, self.front[0], size),
                behind,
                present,
                mirrored=self.mirror,
            )
            exponent += self.front[1] + self.acting.exponent
            return kernels.scaled(block, math.ldexp(1.0, exponent))
        if self.field is None:
            raise AssertionError("a right-hand side is missing")
        cores = list(work.cores)
        if bond:
            cores[k + 1] = kernels.product(present, cores[k + 1])
        else:
            cores[k] = present
        full = Working(kernels, cores, work.shape, work.ranks)
        ordered = self._turn(full) if self.mirror else full
        found = _checked_slope(self.field, t, TensorTrain(ordered.nested()))
        slope = Working.of(kernels, found.cores)
        if self.mirror:
            slope = self._turn(slope)
        front = kernels.matrix((math.ldexp(1.0, slope.exponent),), 1)
        for j in range(k + 1 if bond else k):
            rows = kernels.folded(
                kernels.product(front, slope.cores[j]), work.ranks[j] * work.shape[j]
            )
            own = kernels.folded(work.cores[j], work.ranks[j] * work.shape[j])
            front = kernels.product(kernels.turned(own), rows)
        behind = kernels.matrix((1.0,), 1)
        for j in range(len(cores) - 1, k, -1):
            rows = kernels.product(
                kernels.folded(slope.cores[j], slope.ranks[j] * work.shape[j]), behind
            )
            behind = kernels.product(
                kernels.folded(rows, slope.ranks[j]), kernels.turned(work.cores[j])
            )
        if bond:
            return kernels.product(front, behind)
        middle = kernels.folded(
            kernels.product(front, slope.cores[k]), work.ranks[k] * work.shape[k]
        )
        return kernels.folded(kernels.product(middle, behind), work.ranks[k])


@_equation("EQ-TEN-DYN-005")
@_equation("EQ-TEN-CROSS-001")
def evolve_split(
    matrices: Sequence[Sequence[Sequence[float]]],
    flow: Callable[[float, float], float],
    start: TensorTrain,
    times: Sequence[float],
    *,
    steps: int = 50,
    tolerance: float = 1e-8,
    max_rank: int | None = None,
) -> TrainEvolution:
    """Solve ``X' = sum_k A_k X + R(X)`` with ``R`` acting on every entry alone.

    Reaction and diffusion on a box have this form, with one matrix of differences for
    every direction. The linear part is solved exactly with one matrix exponential per
    index, whatever its stiffness. The reaction is applied to the entries, and the
    result is interpolated as a new train.

    Args:
        matrices: One square matrix ``A_k`` per index.
        flow: ``flow(x, h)``, the solution of ``x' = R(x)`` after the time ``h`` for the
            start ``x``.
        start: The table at the first time.
        times: Increasing times. The first one belongs to the start.
        steps: Number of steps of equal size from the first to the last time, at least.
        tolerance: Largest error of the interpolation relative to the largest entry.
        max_rank: Largest rank, or ``None``.

    Returns:
        The states. ``errors`` compare with a run of half as many steps. If the
        interpolation fails, the evolution ends early with ``completed=False``.

    Raises:
        ValueError: If the shapes do not fit or a value is out of range.

    Equation:
        [EQ-TEN-DYN-005].

    References:
        [EQ-TEN-DYN-005], [EQ-TEN-CROSS-001]. Half a step of the linear part, a step of
        the reaction, half a step of the linear part.

    """
    moments = _checked_times(times)
    if steps < 2 or not tolerance > 0.0:
        raise ValueError("steps must be at least 2 and tolerance positive")
    if tuple(len(a) for a in matrices) != start.shape:
        raise ValueError("one matrix with the length of its index is needed")
    whole = moments[-1] - moments[0]
    counts = [
        2 * max(1, math.ceil(0.5 * steps * (b - a) / whole - 1e-9))
        for a, b in zip(moments, moments[1:], strict=False)
    ]
    runs: list[list[TensorTrain]] = []
    limited, reason = False, ""
    for divisor in (1, 2):
        state, found = start, [start]
        for a, b, count in zip(moments, moments[1:], counts, strict=False):
            h = (b - a) * divisor / count
            half = _exact_part(matrices, 0.5 * h)
            for _ in range(count // divisor):
                state = half.apply(state, 0.1 * tolerance, max_rank).train
                cross = interpolate_tensor(
                    partial(_reacted, state, flow, h),
                    state.shape,
                    tolerance=tolerance,
                    max_rank=60 if max_rank is None else max_rank,
                )
                if not cross.converged:
                    limited = True
                    reason = "the reaction gives a table with too large ranks"
                    break
                state = half.apply(cross.train, 0.1 * tolerance, max_rank).train
            if reason:
                break
            found.append(state)
        runs.append(found)
        if reason:
            break
    reached = min(map(len, runs)) if len(runs) == 2 else 1
    return TrainEvolution(
        times=tuple(moments[:reached]),
        states=tuple(runs[0][:reached]),
        errors=tuple(
            (a - b).norm for a, b in zip(runs[0][:reached], runs[-1], strict=False)
        ),
        bounded=False,
        completed=not reason,
        steps=tuple(
            (b - a) / count
            for a, b, count in zip(moments, moments[1:], counts, strict=False)
            for _ in range(count)
        ),
        limited=limited,
        reason=reason,
    )


@_equation("EQ-TEN-DYN-005")
def _exact_part(
    matrices: Sequence[Sequence[Sequence[float]]], duration: float
) -> TensorMatrix:
    """Return the product of the exponentials of ``duration A_k``.

    References:
        [EQ-TEN-DYN-005]. The matrices for different indices commute.

    """
    found = []
    for own in matrices:
        flow = matrix_exponential([[duration * float(v) for v in row] for row in own])
        found.append([[float(v) for v in row] for row in flow])
    return TensorMatrix.kronecker_product(found)


@_equation("EQ-TEN-DYN-005")
def _reacted(
    table: TensorTrain,
    flow: Callable[[float, float], float],
    duration: float,
    index: tuple[int, ...],
) -> float:
    """Return an entry of a table after the reaction.

    References:
        [EQ-TEN-DYN-005].

    """
    return flow(table[index], duration)
