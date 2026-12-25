"""Predictions of controlled nonlinear systems from lifted models, with a tube.

Take functions ``v(x)`` of the state, for example all polynomials of a degree. Along
``x' = f(x) + sum_j u_j g_j(x)`` they obey
``v' = (A + sum_j u_j N_j) v + r_0(x) + sum_j u_j r_j(x)``, where the matrices are free
to choose and ``r_0``, ``r_j`` are what they leave out ([EQ-OPER-LIFT-001]). Here the
matrices are projections on a region, and the largest size of every residual on the
region is *proved*. The model without the residuals is linear in ``v``. So a prediction
costs one exponential of a matrix per step, and the residuals give the radius of a tube
that contains the true state ([EQ-OPER-LIFT-002]).

The inputs multiply the functions. The simpler model ``v' = A v + B u``, which leads to
one quadratic program [REF-KORDA-MEZIC-2018B], is available with ``products=False``. Its
residual does not become small with more functions, because the products are missing.

Main entry points:
    ``lifted_predictor``: matrices and proved residuals for a system on a region.
    ``LiftedPredictor.tube``: states for given inputs, with radii.
    ``PredictedTube``: the result, with the question whether it is valid.

Assumptions:
    The inputs are constant during a step. The system is known; unknown forces enter
    with a largest size.

Common pitfalls:
    - The proof ends where the tube leaves the region. ``valid`` counts the steps
      before that.
    - The number of functions is ``C(n + p, p)`` for ``n`` states and degree ``p``.
    - A larger region needs a higher degree for the same width.

References:
    [EQ-OPER-LIFT-001], [EQ-OPER-LIFT-002], [REF-KOOPMAN-1931],
    [REF-KLUS-ETAL-2020], [REF-KORDA-MEZIC-2018B].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.control import ControlAffineSystem
from uncertis.numerics import trace_program, uniform_gauss_rule
from uncertis.numerics.linalg import cholesky, cholesky_solve
from uncertis.numerics.tensor import train_model_variables
from uncertis.numerics.verified import Interval

__all__ = ["LiftedPredictor", "PredictedTube", "Sweep", "lifted_predictor"]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Rates = Callable[[Sequence[Any]], Sequence[Any]]

#: Allowance for the rounding errors of products of small matrices.
_SLACK = 1.0 + 1e-9


@dataclass(frozen=True)
class PredictedTube:
    """States for given inputs, with a radius for every state.

    Attributes:
        times: The times, beginning with zero.
        states: The predicted states.
        radii: Largest distance of the true state from the prediction, one number per
            state.
        lower: Smallest value of every state during the step that ends at a time; at
            time zero the start.
        upper: Largest value of every state during that step.
        valid: Number of steps for which the tube is proved to contain the true state.

    References:
        [EQ-OPER-LIFT-002].

    """

    times: Vector
    states: tuple[Vector, ...]
    radii: tuple[Vector, ...]
    lower: tuple[Vector, ...]
    upper: tuple[Vector, ...]
    valid: int

    @_equation("EQ-OPER-LIFT-002")
    def contains(self, step: int, state: Sequence[float]) -> bool:
        """Say whether a state lies in the tube at the end of a step.

        References:
            [EQ-OPER-LIFT-002]. No equation is evaluated.

        """
        return all(
            abs(x - c) <= r
            for x, c, r in zip(state, self.states[step], self.radii[step], strict=True)
        )

    @_equation("EQ-OPER-LIFT-002")
    def keeps(self, limits: Sequence[tuple[float, float]]) -> bool:
        """Say whether all states between all times are proved to keep limits.

        References:
            [EQ-OPER-LIFT-002]. No equation is evaluated.

        """
        if self.valid < len(self.times) - 1:
            return False
        return all(
            a <= low and high <= b
            for lows, highs in zip(self.lower, self.upper, strict=True)
            for low, high, (a, b) in zip(lows, highs, limits, strict=True)
        )


@dataclass(frozen=True)
class Sweep:
    """A tube with the effects of small changes of the inputs.

    Attributes:
        tube: The tube.
        effects: For every step, every earlier step and every state the derivatives by
            the inputs; empty if they were not asked for.
        gaps: How far the states can lie outside of the boxes at the ends of a step.

    References:
        [EQ-OPER-LIFT-002].

    """

    tube: PredictedTube
    effects: tuple[list[list[list[float]]], ...]
    gaps: tuple[Vector, ...]


@dataclass(frozen=True, eq=False)
class LiftedPredictor:
    """A model that is linear in functions of the state, with proved residuals.

    Attributes:
        system: The system.
        region: The interval of every state on which the residuals are proved.
        functions: Number of functions, with the constant.
        matrix: The matrix ``A``.
        products: The matrices ``N_j``, one per input.
        output: The matrix that turns the functions into the states.
        residual: Bounds of ``|r_0|``, one per function.
        input_residuals: Bounds of ``|r_j|`` for an input of size one.
        rate_sizes: Bounds of ``|f|``, one per state.
        input_sizes: Bounds of ``|g_j|``, one row per input.
        slope_sizes: Bounds of the derivatives of the functions, one row per function.

    References:
        [EQ-OPER-LIFT-001], [REF-KORDA-MEZIC-2018B].

    """

    system: ControlAffineSystem = field(repr=False)
    region: tuple[tuple[float, float], ...]
    functions: int
    matrix: Matrix = field(repr=False)
    products: tuple[Matrix, ...] = field(repr=False)
    output: Matrix = field(repr=False)
    residual: Vector = field(repr=False)
    input_residuals: Matrix = field(repr=False)
    rate_sizes: Vector = field(repr=False)
    input_sizes: Matrix = field(repr=False)
    slope_sizes: Matrix = field(repr=False)
    _values: Callable[[Sequence[Any]], Sequence[Any]] = field(repr=False)
    _slopes: Callable[[Sequence[Any]], Sequence[Any]] = field(repr=False)

    @_equation("EQ-OPER-LIFT-001")
    def lifted(self, state: Sequence[float]) -> Vector:
        """Return the functions at a state.

        References:
            [EQ-OPER-LIFT-001]. No other equation is evaluated.

        """
        return tuple(float(v) for v in self._values([float(x) for x in state]))

    @_equation("EQ-OPER-LIFT-002")
    def tube(
        self,
        start: Sequence[float],
        inputs: Sequence[Sequence[float]],
        step: float,
        *,
        start_error: Sequence[float] | None = None,
        force: Sequence[float] | None = None,
    ) -> PredictedTube:
        """Return the states for inputs that are constant during every step.

        Args:
            start: The state at time zero.
            inputs: One vector of inputs per step.
            step: Length of a step.
            start_error: Largest error of every entry of ``start``.
            force: Largest size of an unknown force on every state, a term that is added
                to its rate and may change at any time.

        Raises:
            ValueError: If a shape does not fit or the start lies outside of the region.

        References:
            [EQ-OPER-LIFT-002].

        """
        return self.sweep(
            start, inputs, step, start_error=start_error, force=force
        ).tube

    @_equation("EQ-OPER-LIFT-002")
    def sweep(
        self,
        start: Sequence[float],
        inputs: Sequence[Sequence[float]],
        step: float,
        *,
        start_error: Sequence[float] | None = None,
        force: Sequence[float] | None = None,
        effects: bool = False,
    ) -> Sweep:
        """Return the tube, and the effects of small changes of the inputs.

        Args:
            start: The state at time zero.
            inputs: One vector of inputs per step.
            step: Length of a step.
            start_error: Largest error of every entry of ``start``.
            force: Largest size of an unknown force on every state.
            effects: Whether to compute the derivatives of all states by all inputs.

        Raises:
            ValueError: If a shape does not fit or the start lies outside of the region.

        References:
            [EQ-OPER-LIFT-002]. Products of the transitions from the last step back.

        """
        h = positive_real(step, "step")
        x0, doubt, push, plan = self._checked(start, inputs, start_error, force)
        extra = [math.fsum(map(mul, row, push)) for row in self.slope_sizes]
        values, turns, gains, moves = [list(self.lifted(x0))], [], [], []
        pushes: list[list[list[float]]] = []
        for u in plan:
            matrix = self._matrix(u)
            turn = _exponential(matrix, h)
            sizes = [abs(v) for v in u]
            left = list(zip(sizes, self.input_residuals, strict=True))
            rest = [
                math.fsum((base, more, *(v * row[i] for v, row in left)))
                for i, (base, more) in enumerate(zip(self.residual, extra, strict=True))
            ]
            values.append(_image(turn, values[-1]))
            turns.append(turn)
            gains.append(_gathered(matrix, rest, h))
            pulls = list(zip(sizes, self.input_sizes, strict=True))
            moves.append(
                tuple(
                    math.fsum((base, p, *(v * row[k] for v, row in pulls)))
                    for k, (base, p) in enumerate(
                        zip(self.rate_sizes, push, strict=True)
                    )
                )
            )
            if effects:
                pushes.append(self._pushed(values[-2], values[-1], turn, h))
        columns = self._start_columns(x0, doubt)
        states, radii = [tuple(x0)], [tuple(doubt)]
        table: list[list[list[list[float]]]] = []
        for k in range(1, len(plan) + 1):
            rows = [list(row) for row in self.output]
            radius = [0.0] * len(rows)
            line: list[list[list[float]]] = []
            for j in range(k - 1, -1, -1):
                for i, row in enumerate(rows):
                    radius[i] += sum(map(mul, map(abs, row), gains[j]))
                if effects:
                    line.append(
                        [[sum(map(mul, row, c)) for c in pushes[j]] for row in rows]
                    )
                rows = _multiplied(rows, turns[j])
            for i, row in enumerate(rows):
                radius[i] += math.fsum(abs(sum(map(mul, row, c))) for c in columns)
            state = _image(self.output, values[k])
            states.append(tuple(state))
            radii.append(
                tuple(
                    _SLACK * r + 1e-12 * abs(x)
                    for r, x in zip(radius, state, strict=True)
                )
            )
            table.append(line[::-1])
        tube, gaps = self._between(states, radii, moves, plan, push, h)
        return Sweep(tube, tuple(table), gaps)

    @_equation("EQ-OPER-LIFT-002")
    def _checked(
        self,
        start: Sequence[float],
        inputs: Sequence[Sequence[float]],
        start_error: Sequence[float] | None,
        force: Sequence[float] | None,
    ) -> tuple[list[float], list[float], list[float], list[list[float]]]:
        """Return the arguments of a prediction as lists of floats.

        Raises:
            ValueError: If a shape does not fit or the start lies outside of the region.

        References:
            [EQ-OPER-LIFT-002]. No equation is evaluated.

        """
        n, m = len(self.region), len(self.products)
        x0 = [float(v) for v in start]
        doubt = [0.0] * n if start_error is None else [float(v) for v in start_error]
        push = [0.0] * n if force is None else [float(v) for v in force]
        if len(x0) != n or len(doubt) != n or len(push) != n:
            raise ValueError(f"start, start_error and force need {n} entries")
        if any(v < 0.0 or not math.isfinite(v) for v in (*doubt, *push)):
            raise ValueError("errors and forces must be finite and not negative")
        plan = [[float(v) for v in u] for u in inputs]
        if any(len(u) != m or not all(map(math.isfinite, u)) for u in plan):
            raise ValueError(f"every step needs {m} finite inputs")
        if any(
            not (a <= x - d and x + d <= b)
            for x, d, (a, b) in zip(x0, doubt, self.region, strict=True)
        ):
            raise ValueError("the start lies outside of the region")
        return x0, doubt, push, plan

    @_equation("EQ-OPER-LIFT-002")
    def _pushed(
        self,
        before: Sequence[float],
        after: Sequence[float],
        turn: Sequence[Sequence[float]],
        step: float,
    ) -> list[list[float]]:
        """Return how each input during a step changes the functions at its end.

        References:
            [EQ-OPER-LIFT-002]. The rule of Simpson for the integral over the step would
            need the middle; the trapezoidal rule is enough for a search direction.

        """
        found = []
        for table in self.products:
            first = _image(turn, _image(table, before))
            second = _image(table, after)
            found.append(
                [0.5 * step * (a + b) for a, b in zip(first, second, strict=True)]
            )
        return found

    @_equation("EQ-OPER-LIFT-002")
    def _between(
        self,
        states: Sequence[Vector],
        radii: Sequence[Vector],
        moves: Sequence[Vector],
        plan: Sequence[Sequence[float]],
        push: Sequence[float],
        step: float,
    ) -> tuple[PredictedTube, tuple[Vector, ...]]:
        """Return a tube with bounds between the times, and the room that they need.

        References:
            [EQ-OPER-LIFT-002]. While the state stays in the region, it moves by at most
            the largest rate times the time. The rate is bounded again on the box that
            follows, which makes this box smaller.

        """
        boxes = [
            [(x - r, x + r) for x, r in zip(*pair, strict=True)]
            for pair in zip(states, radii, strict=True)
        ]
        lower = [tuple(low for low, _ in boxes[0])]
        upper = [tuple(high for _, high in boxes[0])]
        gaps = []
        valid, inside = 0, True
        for k, rates in enumerate(moves):
            inside = inside and all(
                a < low - step * r and high + step * r < b
                for (low, high), r, (a, b) in zip(
                    boxes[k], rates, self.region, strict=True
                )
            )
            valid += inside
            hull = [
                (min(a, c), max(b, d))
                for (a, b), (c, d) in zip(boxes[k], boxes[k + 1], strict=True)
            ]
            gap = [0.5 * step * r for r in rates]
            for _ in range(3 if inside else 0):
                box = [
                    Interval(a - g, b + g) for (a, b), g in zip(hull, gap, strict=True)
                ]
                near = self._rates(box, plan[k], push)
                gap = [min(g, 0.5 * step * r) for g, r in zip(gap, near, strict=True)]
            gaps.append(tuple(_SLACK * g for g in gap))
            lower.append(tuple(a - g for (a, _), g in zip(hull, gaps[-1], strict=True)))
            upper.append(tuple(b + g for (_, b), g in zip(hull, gaps[-1], strict=True)))
        tube = PredictedTube(
            tuple(step * k for k in range(len(states))),
            tuple(states),
            tuple(radii),
            tuple(lower),
            tuple(upper),
            valid,
        )
        return tube, tuple(gaps)

    @_equation("EQ-OPER-LIFT-002")
    def _rates(
        self, box: Sequence[Interval], inputs: Sequence[float], push: Sequence[float]
    ) -> list[float]:
        """Return bounds of the rates of all states on a box.

        References:
            [EQ-OPER-LIFT-002]. Interval arithmetic for the equations of the system.

        """
        n = len(box)
        total = [Interval(-p, p) for p in push]
        if self.system.drift is not None:
            total = [a + b for a, b in zip(total, self.system.drift(box), strict=True)]
        for u, field_ in zip(inputs, self.system.inputs, strict=True):
            if u:
                total = [a + u * b for a, b in zip(total, field_(box), strict=True)]
        return [(Interval(0.0) + total[k]).magnitude for k in range(n)]

    @_equation("EQ-OPER-LIFT-001")
    def _matrix(self, inputs: Sequence[float]) -> list[list[float]]:
        """Return ``A + sum_j u_j N_j``.

        References:
            [EQ-OPER-LIFT-001]. No other equation is evaluated.

        """
        rows = [list(row) for row in self.matrix]
        for u, table in zip(inputs, self.products, strict=True):
            if u:
                for row, more in zip(rows, table, strict=True):
                    for j, v in enumerate(more):
                        if v:
                            row[j] += u * v
        return rows

    @_equation("EQ-OPER-LIFT-002")
    def _start_columns(
        self, start: Sequence[float], doubt: Sequence[float]
    ) -> list[list[float]]:
        """Return vectors whose signed sums contain the error of the functions.

        References:
            [EQ-OPER-LIFT-002]. The mean value theorem with an enclosure of the slopes.

        """
        if not any(doubt):
            return []
        box = [Interval(x) + Interval(-d, d) for x, d in zip(start, doubt, strict=True)]
        slopes = [Interval(0.0) + v for v in self._slopes(box)]
        n = len(doubt)
        columns = [
            [d * slopes[i * n + k].midpoint for i in range(self.functions)]
            for k, d in enumerate(doubt)
        ]
        rest = [
            math.fsum(d * slopes[i * n + k].radius for k, d in enumerate(doubt))
            for i in range(self.functions)
        ]
        columns.extend(
            [r if k == i else 0.0 for k in range(self.functions)]
            for i, r in enumerate(rest)
            if r
        )
        return columns


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _image(rows: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    """Return a product of a matrix and a vector.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    return [sum(map(mul, row, vector)) for row in rows]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _multiplied(
    first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Return a product of two matrices.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    columns = list(zip(*second, strict=True))
    return [[sum(map(mul, row, c)) for c in columns] for row in first]


@_source("REF-MOLER-VAN-LOAN-2003", where=None, relation="background")
def _exponential(matrix: Sequence[Sequence[float]], step: float) -> list[list[float]]:
    """Return ``exp(h M)`` from a Taylor polynomial of degree 15 and squares.

    The polynomial is summed in powers of ``M^4``, which needs six products.

    References:
        [REF-MOLER-VAN-LOAN-2003]. No numbered equation is evaluated.

    """
    norm = step * max(math.fsum(map(abs, row)) for row in matrix)
    turns = max(0, math.ceil(math.log2(norm)) + 1) if norm > 0.0 else 0
    scale = step / 2.0**turns
    size = len(matrix)
    one = [[float(i == j) for j in range(size)] for i in range(size)]
    first = [[scale * v for v in row] for row in matrix]
    second = _multiplied(first, first)
    third = _multiplied(second, first)
    fourth = _multiplied(second, second)
    total = [[0.0] * size for _ in range(size)]
    for block in (12, 8, 4, 0):
        weights = [1.0 / math.factorial(block + k) for k in range(4)]
        moved = _multiplied(total, fourth) if block < 12 else total
        total = [
            [
                v + weights[0] * a + weights[1] * b + weights[2] * c + weights[3] * d
                for v, a, b, c, d in zip(*rows, strict=True)
            ]
            for rows in zip(moved, one, first, second, third, strict=True)
        ]
    for _ in range(turns):
        total = _multiplied(total, total)
    return total


@_equation("EQ-OPER-LIFT-002")
def _gathered(
    matrix: Sequence[Sequence[float]], rest: Sequence[float], step: float
) -> list[float]:
    """Return a bound of what a residual adds during a step.

    References:
        [EQ-OPER-LIFT-002]. ``integral_0^h exp(s |M|) ds rho``, term by term.

    """
    sizes = [[abs(v) for v in row] for row in matrix]
    term = [step * r for r in rest]
    total = list(term)
    norm = max(map(math.fsum, sizes)) * step
    k = 1
    while True:
        k += 1
        term = [step / k * v for v in _image(sizes, term)]
        total = [a + b for a, b in zip(total, term, strict=True)]
        ratio = norm / (k + 1)
        if ratio < 0.5 and max(term) <= 1e-16 * max(total):
            left = max(term) * ratio / (1.0 - ratio)
            return [_SLACK * (v + left) for v in total]


@_equation("EQ-OPER-LIFT-001")
@_source("REF-KORDA-MEZIC-2018B", where=None, relation="background")
def lifted_predictor(
    system: ControlAffineSystem,
    region: Sequence[tuple[float, float]],
    degree: int,
    *,
    extra: Rates | None = None,
    products: bool = True,
    tolerance: float = 1e-9,
) -> LiftedPredictor:
    """Return a lifted model of a controlled system with proved residuals.

    Args:
        system: The system, written with operators and ``admath``.
        region: An interval for every state.
        degree: All polynomials up to this degree are used as functions.
        extra: More functions of the state, for example its sines and cosines.
        products: Whether inputs multiply the functions. Without products the model is
            ``v' = A v + B u``.
        tolerance: Accuracy of the bounds of the residuals.

    Raises:
        ValueError: If the region does not fit the system.
        ArithmeticError: If a function of the system cannot be bounded on the region.

    References:
        [EQ-OPER-LIFT-001], [REF-KORDA-MEZIC-2018B].

    """
    n = system.dimension
    box = tuple((float(a), float(b)) for a, b in region)
    if len(box) != n or any(not (math.isfinite(b - a) and a < b) for a, b in box):
        raise ValueError(f"the region needs {n} finite intervals")
    integer_at_least(degree, "degree")
    program = trace_program(_dictionary(box, degree, extra), n)
    slopes = program.jacobian()
    fields = [system.drift or (lambda x: [0.0] * n), *system.inputs]
    tables, gram, exits = _projections(program, slopes, fields, box, degree)
    lower = cholesky(tuple(map(tuple, gram)))
    solved = [
        tuple(tuple(cholesky_solve(lower, tuple(row))) for row in table)
        for table in tables
    ]
    if not products:
        solved[1:] = [
            tuple((row[0], *([0.0] * (len(row) - 1))) for row in table)
            for table in solved[1:]
        ]
    # What is left out, as functions on the region with proved errors.
    models = train_model_variables(box, tolerance=tolerance)
    values = program.evaluate(models)
    turned = slopes.evaluate(models)
    count = len(values)
    rates = [[_model(models[0], v) for v in g(models)] for g in fields]
    bounds = []
    for rate, table in zip(rates, solved, strict=True):
        row = []
        for i in range(count):
            rest = 0.0 * models[0]
            for k in range(n):
                rest = rest + turned[i * n + k] * rate[k]
            for weight, value in zip(table[i], values, strict=True):
                if weight:
                    rest = rest - weight * value
            row.append(_size(rest))
        bounds.append(tuple(row))
    return LiftedPredictor(
        system,
        box,
        count,
        solved[0],
        tuple(solved[1:]),
        tuple(tuple(cholesky_solve(lower, tuple(row))) for row in exits),
        bounds[0],
        tuple(bounds[1:]),
        tuple(_size(v) for v in rates[0]),
        tuple(tuple(_size(v) for v in rate) for rate in rates[1:]),
        tuple(
            tuple(_size(_model(models[0], turned[i * n + k])) for k in range(n))
            for i in range(count)
        ),
        program.evaluate,
        slopes.evaluate,
    )


@_equation("EQ-OPER-LIFT-001")
def _model(like: Any, value: Any) -> Any:
    """Return a value as a function on the region.

    References:
        [EQ-OPER-LIFT-001]. No equation is evaluated.

    """
    return 0.0 * like + value


@_equation("EQ-OPER-LIFT-001")
def _size(value: Any) -> float:
    """Return a bound of the largest absolute value of a function on the region.

    References:
        [EQ-OPER-LIFT-001]. No other equation is evaluated.

    """
    return float(value.bound().magnitude)


@_equation("EQ-OPER-LIFT-001")
@_source("REF-NIST-DLMF-ORTHOGONAL", where=None, relation="background")
def _dictionary(
    box: Sequence[tuple[float, float]], degree: int, extra: Rates | None
) -> Rates:
    """Return the functions: products of Legendre polynomials and others.

    The polynomials are orthonormal for the uniform law on the region.

    References:
        [EQ-OPER-LIFT-001], [REF-NIST-DLMF-ORTHOGONAL].

    """
    n = len(box)
    chosen = sorted(
        (a for a in itertools.product(range(degree + 1), repeat=n) if sum(a) <= degree),
        key=lambda a: (sum(a), tuple(-k for k in a)),
    )

    @_equation("EQ-OPER-LIFT-001")
    def functions(state: Sequence[Any]) -> list[Any]:
        """Return the functions at a state.

        References:
            [EQ-OPER-LIFT-001]. The recurrence of the Legendre polynomials.

        """
        tables = []
        for x, (a, b) in zip(state, box, strict=True):
            s = (x - 0.5 * (a + b)) * (2.0 / (b - a))
            row: list[Any] = [1.0, s]
            for k in range(1, degree):
                row.append(((2 * k + 1) * s * row[k] - k * row[k - 1]) / (k + 1))
            tables.append(row)
        found = []
        for index in chosen:
            term: Any = math.sqrt(math.prod(2 * k + 1 for k in index))
            for row, k in zip(tables, index, strict=True):
                if k:
                    term = term * row[k]
            found.append(term)
        if extra is not None:
            found.extend(extra(state))
        return found

    return functions


@_equation("EQ-OPER-LIFT-001")
def _projections(
    program: Any,
    slopes: Any,
    fields: Sequence[Rates],
    box: Sequence[tuple[float, float]],
    degree: int,
) -> tuple[list[list[list[float]]], list[list[float]], list[list[float]]]:
    """Return mean values of products over the region.

    Returns:
        For every field the products of the rates with the functions, the products of
        the functions with each other, and those of the states with the functions.

    References:
        [EQ-OPER-LIFT-001]. A product rule of Gauss.

    """
    n = len(box)
    count = max(degree + 4, 8) if n < 4 else degree + 3
    rules = [uniform_gauss_rule(count, a, b) for a, b in box]
    size = len(program.outputs)
    tables = [[[0.0] * size for _ in range(size)] for _ in fields]
    gram = [[0.0] * size for _ in range(size)]
    exits = [[0.0] * size for _ in range(n)]
    for choice in itertools.product(range(count), repeat=n):
        point = [rule[0][k] for rule, k in zip(rules, choice, strict=True)]
        weight = math.prod(rule[1][k] for rule, k in zip(rules, choice, strict=True))
        value = [float(v) for v in program.evaluate(point)]
        turned = [float(v) for v in slopes.evaluate(point)]
        scaled = [weight * v for v in value]
        for field_, table in zip(fields, tables, strict=True):
            rate = [float(v) for v in field_(point)]
            for i, row in enumerate(table):
                push = sum(map(mul, turned[i * n : (i + 1) * n], rate))
                if push:
                    for j, v in enumerate(scaled):
                        row[j] += push * v
        for v, line in zip((*value, *point), (*gram, *exits), strict=True):
            for j, u in enumerate(scaled):
                line[j] += v * u
    return tables, gram, exits
