"""Elliptic equations with many variables on a box, with a bound of the error.

``-div(a grad u) + c u = f`` on a box with ``u = 0`` on its surface. The coefficient and
the source may depend on further parameters with uniform laws, so that one solution
holds for all values of the parameters. The solution is a polynomial in every variable,
and its coefficients are a tensor train ([EQ-PDE-SEP-001]).

The equation is evaluated for the computed polynomial. What is left over bounds the
error of the solution in the energy norm and in the mean square, together with the
error of any number that depends linearly on the solution ([EQ-PDE-SEP-002],
[EQ-PDE-SEP-003]). The bound contains all errors: that of the polynomials, of the
truncation and of the linear solver.

Main entry points:
    ``BoxProblem``: the equation.
    ``solve_box_problem``: the solution with its bounds.
    ``BoxSolution.goal``: a linear quantity with an interval that contains it.
    ``BoxSolution.quantity``: a linear quantity as a function of the parameters, with
        its mean and variance.

Assumptions:
    ``a >= smallest > 0`` and ``c >= 0``. The bounds hold, up to rounding, if the data
    are polynomials of the stated degree. Otherwise they are estimates, because the data
    are replaced by polynomials.

Common pitfalls:
    - The solution of an equation on a box is not smooth at edges and corners if the
      source does not vanish there. The degree then grows for small tolerances.

References:
    [EQ-PDE-SEP-001], [EQ-PDE-SEP-002], [EQ-PDE-SEP-003], [REF-SHEN-1994],
    [REF-REPIN-2008], [REF-PRAGER-SYNGE-1947].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.numerics.tensor import (
    TensorMatrix,
    TensorSolution,
    TensorTrain,
    fit_function_train,
    solve_tensor_system,
)
from uncertis.numerics.tensor.systems import residual_train

__all__ = [
    "BoxProblem",
    "BoxSolution",
    "GoalEnclosure",
    "ParametricQuantity",
    "solve_box_problem",
]

Vector = tuple[float, ...]
Factor = float | Callable[[float], float]
Terms = Sequence[Sequence[Factor]]
Data = Terms | Callable[[Vector], float]
Blocks = list[list[list[list[float]]]]


@dataclass(frozen=True, slots=True)
class BoxProblem:
    """``-div(a grad u) + c u = f`` on a box, with parameters.

    Attributes:
        box: The ends of the interval of every space variable.
        source: ``f``: a sum of products, every one with one factor per variable (a
            number or a function of one variable), or a function of all variables.
        coefficient: ``a`` in the same form, or ``None`` for one.
        reaction: ``c``, a number that is not negative.
        parameters: The intervals of the parameters. They follow the space variables.
        smallest: A positive lower bound of ``a``.
        data_degree: Largest degree of ``a`` and ``f`` as polynomials of one variable,
            or ``None`` if they are not polynomials.

    References:
        [EQ-PDE-SEP-001].

    """

    box: Sequence[tuple[float, float]]
    source: Data
    coefficient: Data | None = None
    reaction: float = 0.0
    parameters: Sequence[tuple[float, float]] = ()
    smallest: float = 1.0
    data_degree: int | None = None

    @_equation("EQ-PDE-SEP-001")
    def __post_init__(self) -> None:
        """Check the numbers.

        Raises:
            ValueError: If an interval is empty or a number is out of range.

        References:
            [EQ-PDE-SEP-001]. No equation is evaluated.

        """
        for low, high in (*self.box, *self.parameters):
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError("every interval must be finite and not empty")
        if not self.box:
            raise ValueError("at least one space variable is needed")
        if not self.smallest > 0.0 or self.reaction < 0.0:
            raise ValueError("smallest must be positive and reaction not negative")
        if self.coefficient is None and self.smallest > 1.0:
            raise ValueError("smallest is larger than the coefficient one")

    @property
    @_equation("EQ-PDE-SEP-002")
    def friedrichs(self) -> float:
        """Return the constant of the inequality ``|v| <= C |grad v|`` on the box.

        References:
            [EQ-PDE-SEP-002]. ``1 / (pi (sum 1 / L_i^2)^(1/2))``.

        """
        return 1.0 / (
            math.pi * math.sqrt(math.fsum((b - a) ** -2 for a, b in self.box))
        )


class _Axis:
    """The points and the polynomials of one variable.

    References:
        [EQ-PDE-SEP-001], [REF-SHEN-1994].

    """

    __slots__ = (
        "low",
        "nodes",
        "second",
        "size",
        "slopes",
        "space",
        "span",
        "values",
        "weights",
    )

    @_equation("EQ-PDE-SEP-001")
    def __init__(
        self, ends: tuple[float, float], size: int, points: int, space: bool
    ) -> None:
        """Tabulate the polynomials at the Gauss points.

        References:
            [EQ-PDE-SEP-001]. ``(P_k - P_(k+2)) (4 k + 6)^(-1/2)`` for a space
            variable, ``(2 k + 1)^(1/2) P_k`` for a parameter.

        """
        self.low, self.span, self.space = ends[0], ends[1] - ends[0], space
        self.size = size
        local, shares = uniform_gauss_rule(points)
        self.nodes = tuple(self.low + 0.5 * self.span * (1.0 + t) for t in local)
        factor = self.span if space else 1.0
        self.weights = tuple(factor * w for w in shares)
        tables = [self._table(t) for t in local]
        self.values = [row[0] for row in tables]
        self.slopes = [row[1] for row in tables]
        self.second = [row[2] for row in tables]

    @_equation("EQ-PDE-SEP-001")
    def _table(self, t: float) -> tuple[list[float], list[float], list[float]]:
        """Return all polynomials and two derivatives at a point from -1 to 1.

        References:
            [EQ-PDE-SEP-001]. ``(P_k - P_(k+2))' = -(2 k + 3) P_(k+1)``.

        """
        count = self.size + 2
        p, q = [1.0, t], [0.0, 1.0]
        for n in range(1, count):
            p.append(((2 * n + 1) * t * p[n] - n * p[n - 1]) / (n + 1))
            q.append(q[n - 1] + (2 * n + 1) * p[n])
        if not self.space:
            roots = [math.sqrt(2 * k + 1) for k in range(self.size)]
            return (
                [r * v for r, v in zip(roots, p, strict=False)],
                [2.0 / self.span * r * v for r, v in zip(roots, q, strict=False)],
                [0.0] * self.size,
            )
        scale = [1.0 / math.sqrt(4 * k + 6) for k in range(self.size)]
        inner = 2.0 / self.span
        return (
            [c * (p[k] - p[k + 2]) for k, c in enumerate(scale)],
            [-inner * c * (2 * k + 3) * p[k + 1] for k, c in enumerate(scale)],
            [-inner * inner * c * (2 * k + 3) * q[k + 1] for k, c in enumerate(scale)],
        )

    @_equation("EQ-PDE-SEP-001")
    def at(self, x: float) -> list[float]:
        """Return the values of all polynomials at a point.

        Raises:
            ValueError: If the point is outside of the interval.

        References:
            [EQ-PDE-SEP-001].

        """
        t = 2.0 * (x - self.low) / self.span - 1.0
        if not abs(t) <= 1.0 + 1e-12:
            raise ValueError(f"{x} is outside of the interval")
        return self._table(min(1.0, max(-1.0, t)))[0]


@_equation("EQ-PDE-SEP-001")
def _separable(terms: Terms, axes: Sequence[_Axis]) -> TensorTrain:
    """Return a sum of products at the points of all axes.

    Raises:
        ValueError: If a term has the wrong number of factors.

    References:
        [EQ-PDE-SEP-001].

    """
    total: TensorTrain | None = None
    for term in terms:
        if len(term) != len(axes):
            raise ValueError("a product needs one factor per variable")
        vectors = [
            [float(part(x)) if callable(part) else float(part) for x in axis.nodes]
            for part, axis in zip(term, axes, strict=True)
        ]
        product = TensorTrain.from_vectors(vectors)
        total = product if total is None else total + product
    if total is None:
        raise ValueError("a sum needs at least one product")
    return total.round(1e-15)


@_equation("EQ-PDE-SEP-001")
@_equation("EQ-TEN-FUN-001")
def _tabulated(data: Data, axes: Sequence[_Axis]) -> tuple[TensorTrain, float]:
    """Return data at the points of all axes and the error of the table.

    Raises:
        ValueError: If the interpolation of a function fails.

    References:
        [EQ-PDE-SEP-001], [EQ-TEN-FUN-001].

    """
    if not callable(data):
        return _separable(data, axes), 0.0
    rules = [
        (axis.nodes, tuple(w / math.fsum(axis.weights) for w in axis.weights))
        for axis in axes
    ]
    found = fit_function_train(data, rules, tolerance=1e-10)
    if not found.converged:
        raise ValueError("a function of the data has too large ranks for a train")
    return found.train, found.error


@_equation("EQ-PDE-SEP-002")
def _checked_degree(
    table: TensorTrain, axes: Sequence[_Axis], degree: int, name: str
) -> None:
    """Refuse data that are not polynomials of the stated degree.

    References:
        [EQ-PDE-SEP-002]. The Legendre coefficients above the degree must vanish.

    """
    size = table.norm
    for k, axis in enumerate(axes):
        points = len(axis.nodes)
        local = [2.0 * (x - axis.low) / axis.span - 1.0 for x in axis.nodes]
        whole = math.fsum(axis.weights)
        for n in range(degree + 1, min(points, degree + 4)):
            row = []
            for t, w in zip(local, axis.weights, strict=True):
                before, now = 1.0, t
                for m in range(1, n):
                    before, now = now, ((2 * m + 1) * t * now - m * before) / (m + 1)
                row.append(math.sqrt(2 * n + 1) * now * w / whole)
            if len(axes) == 1:
                left = abs(table.contracted([row]))
            else:
                left = table.summed({k: row}).norm
            if left > 1e-10 * size:
                raise ValueError(
                    f"the {name} is not a polynomial of the degree {degree} in the "
                    f"variable {k}"
                )


@_equation("EQ-PDE-SEP-001")
def _blocks(
    rows: Sequence[Sequence[float]],
    columns: Sequence[Sequence[float]],
    core: Any,
) -> Blocks:
    """Return ``sum_s rows[s][p] columns[s][q] core[s]`` for all ``p`` and ``q``.

    References:
        [EQ-PDE-SEP-001]. The factors of the integrals of one variable.

    """
    before, after = len(core[0]), len(core[0][0])
    flat = [[v for line in block for v in line] for block in core]
    found = []
    for p in range(len(rows[0])):
        weighted = [[rows[s][p] * v for v in flat[s]] for s in range(len(rows))]
        line = []
        for q in range(len(columns[0])):
            total = [0.0] * (before * after)
            for s, own in enumerate(weighted):
                factor = columns[s][q]
                if factor != 0.0:
                    total = [t + factor * v for t, v in zip(total, own, strict=True)]
            line.append([total[a * after : (a + 1) * after] for a in range(before)])
        found.append(line)
    return found


@_equation("EQ-PDE-SEP-001")
@_equation("EQ-TEN-MPO-001")
def _summed_over_space(
    plain: Sequence[Blocks], special: Sequence[Blocks | None]
) -> TensorMatrix:
    """Return the sum over the space variables of products with one special factor.

    References:
        [EQ-PDE-SEP-001], [EQ-TEN-MPO-001]. The ranks are doubled as long as the
        special factor can still come.

    """
    count = sum(block is not None for block in special)
    cores = []
    for k, (own, other) in enumerate(zip(plain, special, strict=True)):
        core = []
        for p, row in enumerate(own):
            line = []
            for q, block in enumerate(row):
                if other is None:
                    line.append(block)
                    continue
                extra = other[p][q]
                width = len(block[0])
                if count == 1:
                    line.append(extra)
                elif k == 0:
                    line.append([[*a, *b] for a, b in zip(extra, block, strict=True)])
                elif k == count - 1:
                    line.append([*block, *extra])
                else:
                    upper = [[*a, *([0.0] * width)] for a in block]
                    lower = [[*a, *b] for a, b in zip(extra, block, strict=True)]
                    line.append(upper + lower)
            core.append(line)
        cores.append(core)
    return TensorMatrix(cores)


class _Discretization:
    """The Galerkin system and the residual for one set of degrees.

    References:
        [EQ-PDE-SEP-001], [EQ-PDE-SEP-002].

    """

    @_equation("EQ-PDE-SEP-001")
    def __init__(self, problem: BoxProblem, size: int, sizes: int) -> None:
        """Build the matrices.

        Args:
            problem: The equation.
            size: Number of polynomials of every space variable.
            sizes: Number of polynomials of every parameter.

        References:
            [EQ-PDE-SEP-001]. All integrals are exact for data of the stated degree.

        """
        extra = 12 if problem.data_degree is None else problem.data_degree
        largest = max(size + 1, sizes) + extra
        points = largest + 2 + extra // 2
        self.problem = problem
        self.axes = [_Axis(ends, size, points, True) for ends in problem.box]
        self.axes += [_Axis(ends, sizes, points, False) for ends in problem.parameters]
        self.space = len(problem.box)
        self.source, first = _tabulated(problem.source, self.axes)
        if problem.coefficient is None:
            ones = [[1.0] * points] * len(self.axes)
            self.coefficient, second = TensorTrain.from_vectors(ones), 0.0
        else:
            self.coefficient, second = _tabulated(problem.coefficient, self.axes)
        self.exact = problem.data_degree is not None and first == second == 0.0
        if self.exact and problem.data_degree is not None:
            _checked_degree(self.source, self.axes, problem.data_degree, "source")
            _checked_degree(
                self.coefficient, self.axes, problem.data_degree, "coefficient"
            )
        self.matrix = self._galerkin()
        self.right = self._projected(self.source)

    @_equation("EQ-PDE-SEP-001")
    def _galerkin(self) -> TensorMatrix:
        """Return the matrix of the equation.

        References:
            [EQ-PDE-SEP-001].

        """
        plain, special = [], []
        masses = []
        for k, (axis, core) in enumerate(
            zip(self.axes, self.coefficient.cores, strict=True)
        ):
            values = [
                [w * v for v in row]
                for w, row in zip(axis.weights, axis.values, strict=True)
            ]
            slopes = [
                [w * v for v in row]
                for w, row in zip(axis.weights, axis.slopes, strict=True)
            ]
            plain.append(_blocks(values, axis.values, core))
            special.append(
                _blocks(slopes, axis.slopes, core) if k < self.space else None
            )
            one = [[[1.0]]] * len(axis.nodes)
            masses.append(
                [[b[0][0] for b in row] for row in _blocks(values, axis.values, one)]
            )
        found = _summed_over_space(plain, special)
        if self.problem.reaction > 0.0:
            found = found + TensorMatrix.kronecker_product(masses).scaled(
                self.problem.reaction
            )
        return found.round(1e-15)

    @_equation("EQ-PDE-SEP-001")
    def _projected(self, table: TensorTrain) -> TensorTrain:
        """Return the integrals of a function with all products of polynomials.

        References:
            [EQ-PDE-SEP-001].

        """
        cores = []
        for axis, core in zip(self.axes, table.cores, strict=True):
            columns = [[1.0]] * len(axis.nodes)
            values = [
                [w * v for v in row]
                for w, row in zip(axis.weights, axis.values, strict=True)
            ]
            cores.append([row[0] for row in _blocks(values, columns, core)])
        return TensorTrain(cores)

    @_equation("EQ-PDE-SEP-002")
    def leftover(self, coefficients: TensorTrain, source: TensorTrain) -> TensorTrain:
        """Return ``f + div(a grad v) - c v`` at the points, times root weights.

        References:
            [EQ-PDE-SEP-002]. The derivatives of the polynomials are exact.

        """
        plain, values = [], []
        special: list[Blocks | None] = []
        for k, (axis, core) in enumerate(
            zip(self.axes, self.coefficient.cores, strict=True)
        ):
            roots = [math.sqrt(w) for w in axis.weights]
            points = len(roots)
            unit = [[r * (s == t) for s in range(points)] for t, r in enumerate(roots)]
            plain.append(_blocks(unit, axis.values, core))
            values.append(
                [
                    [r * v for v in row]
                    for r, row in zip(roots, axis.values, strict=True)
                ]
            )
            if k >= self.space:
                special.append(None)
                continue
            first = _blocks(unit, axis.slopes, _differentiated(core, axis))
            second = _blocks(unit, axis.second, core)
            special.append(
                [
                    [
                        [
                            [p + q for p, q in zip(a, b, strict=True)]
                            for a, b in zip(x, y, strict=True)
                        ]
                        for x, y in zip(one, two, strict=True)
                    ]
                    for one, two in zip(first, second, strict=True)
                ]
            )
        operator = _summed_over_space(plain, special).scaled(-1.0)
        if self.problem.reaction > 0.0:
            operator = operator + TensorMatrix.kronecker_product(values).scaled(
                self.problem.reaction
            )
        return residual_train(operator, coefficients, self.weighted(source), 1e-3).train

    @_equation("EQ-PDE-SEP-002")
    def weighted(self, table: TensorTrain) -> TensorTrain:
        """Return a table times the roots of the weights.

        References:
            [EQ-PDE-SEP-002]. Its norm is that of the function in the mean square.

        """
        return TensorTrain(
            [
                [
                    [[math.sqrt(w) * v for v in line] for line in block]
                    for w, block in zip(axis.weights, core, strict=True)
                ]
                for axis, core in zip(self.axes, table.cores, strict=True)
            ]
        )


@_equation("EQ-PDE-SEP-002")
def _differentiated(core: Any, axis: _Axis) -> list[list[list[float]]]:
    """Return the derivative of the polynomials through the values of a core.

    References:
        [EQ-PDE-SEP-002]. The barycentric matrix of derivatives.

    """
    x = axis.nodes
    half = 0.5 * axis.span
    factors = [
        1.0 / math.prod((a - b) / half for j, b in enumerate(x) if j != i)
        for i, a in enumerate(x)
    ]
    found = []
    for i, a in enumerate(x):
        row = [
            factors[j] / factors[i] / (a - b) if j != i else 0.0
            for j, b in enumerate(x)
        ]
        row[i] = -math.fsum(row)
        found.append(
            [
                [
                    math.fsum(r * core[s][p][q] for s, r in enumerate(row))
                    for q in range(len(core[0][0]))
                ]
                for p in range(len(core[0]))
            ]
        )
    return found


@dataclass(frozen=True, slots=True)
class GoalEnclosure:
    """A linear quantity of the solution of an equation.

    Attributes:
        value: The quantity of the computed solution with the correction from the
            adjoint problem.
        radius: Bound of the difference to the quantity of the true solution.
        bounded: Whether this is a bound, up to rounding, and not an estimate.

    References:
        [EQ-PDE-SEP-003].

    """

    value: float
    radius: float
    bounded: bool

    @property
    @_equation("EQ-PDE-SEP-003")
    def interval(self) -> tuple[float, float]:
        """Return the ends of the interval that contains the quantity.

        References:
            [EQ-PDE-SEP-003].

        """
        return self.value - self.radius, self.value + self.radius


@dataclass(frozen=True, slots=True)
class ParametricQuantity:
    """A linear quantity of the solution as a function of the parameters.

    Attributes:
        coefficients: Its coefficients for products of normalized Legendre
            polynomials, as a train.
        error: Bound of its error in the mean square over the parameters.
        bounded: Whether this is a bound, up to rounding, and not an estimate.

    References:
        [EQ-PDE-SEP-003].

    """

    coefficients: TensorTrain = field(repr=False)
    error: float
    bounded: bool
    _axes: tuple[_Axis, ...] = field(repr=False)

    @_equation("EQ-PDE-SEP-003")
    def __call__(self, parameters: Sequence[float]) -> float:
        """Return the value for given parameters.

        References:
            [EQ-PDE-SEP-003].

        """
        return self.coefficients.contracted(
            [axis.at(y) for axis, y in zip(self._axes, parameters, strict=True)]
        )

    @property
    @_equation("EQ-PDE-SEP-003")
    def mean(self) -> float:
        """Return the mean value. Its error is at most ``error``.

        References:
            [EQ-PDE-SEP-003]. The coefficient of the constant polynomial.

        """
        return self.coefficients.contracted(
            [[float(k == 0) for k in range(axis.size)] for axis in self._axes]
        )

    @property
    @_equation("EQ-PDE-SEP-003")
    def standard_deviation(self) -> float:
        """Return the standard deviation. Its error is at most ``error``.

        References:
            [EQ-PDE-SEP-003]. The norm of all coefficients but the first one.

        """
        first = TensorTrain.from_vectors(
            [[float(k == 0) for k in range(axis.size)] for axis in self._axes]
        )
        return (self.coefficients - first.scaled(self.mean)).norm


@dataclass(frozen=True, slots=True)
class BoxSolution:
    """The solution of an equation on a box with bounds of its error.

    Attributes:
        problem: The equation.
        coefficients: The coefficients for the products of polynomials.
        degrees: Largest degree in a space variable and in a parameter.
        residual: Norm of what is left over when the solution is inserted.
        energy: Norm ``(integral a |grad v|^2 + c v^2)^(1/2)`` of the solution.
        energy_error: Bound of the error in this norm.
        error: Bound of the error in the mean square.
        bounded: Whether these are bounds, up to rounding, and not estimates.
        converged: Whether ``energy_error`` is within the tolerance.
        algebraic: What the linear solver says about the system.

    References:
        [EQ-PDE-SEP-001], [EQ-PDE-SEP-002]. The norms are means over the parameters.

    """

    problem: BoxProblem
    coefficients: TensorTrain = field(repr=False)
    degrees: tuple[int, int]
    residual: float
    energy: float
    energy_error: float
    error: float
    bounded: bool
    converged: bool
    algebraic: TensorSolution = field(repr=False)
    _system: _Discretization = field(repr=False)

    @_equation("EQ-PDE-SEP-001")
    def __call__(self, point: Sequence[float]) -> float:
        """Return the value at a point, space variables first, then parameters.

        Raises:
            ValueError: If the point is outside of the box.

        References:
            [EQ-PDE-SEP-001].

        """
        axes = self._system.axes
        if len(point) != len(axes):
            raise ValueError(f"a point needs {len(axes)} values")
        return self.coefficients.contracted(
            [axis.at(x) for axis, x in zip(axes, point, strict=True)]
        )

    @_equation("EQ-PDE-SEP-003")
    @_source("REF-PIERCE-GILES-2000", where=None, relation="background")
    def goal(self, density: Data) -> GoalEnclosure:
        """Return ``integral g u`` with an interval that contains it.

        Args:
            density: ``g`` in the form of the source. The integral is a mean value over
                the parameters.

        Raises:
            ValueError: If ``g`` does not fit the problem.

        Equation:
            [EQ-PDE-SEP-003].

        References:
            [EQ-PDE-SEP-003], [REF-PIERCE-GILES-2000]. The bound is the product of two
            residuals.

        """
        system, problem = self._system, self.problem
        table, gap = _tabulated(density, system.axes)
        if problem.data_degree is not None and gap == 0.0:
            _checked_degree(table, system.axes, problem.data_degree, "density")
        right = system._projected(table)
        dual = solve_tensor_system(system.matrix, right, tolerance=1e-8)
        first = system.leftover(self.coefficients, system.source)
        second = system.leftover(dual.solution, table)
        nodal = _nodal(dual.solution, system.axes)
        constant = problem.friedrichs**2 / problem.smallest
        return GoalEnclosure(
            value=right.inner(self.coefficients) + first.inner(system.weighted(nodal)),
            radius=constant * first.norm * second.norm,
            bounded=self.bounded and gap == 0.0,
        )

    @_equation("EQ-PDE-SEP-003")
    def quantity(self, density: Terms) -> ParametricQuantity:
        """Return ``integral g(x) u(x, y) dx`` as a function of the parameters ``y``.

        Args:
            density: ``g`` as a sum of products with one factor per space variable.

        Raises:
            ValueError: If the problem has no parameters or ``g`` does not fit.

        Equation:
            [EQ-PDE-SEP-003].

        References:
            [EQ-PDE-SEP-003]. The error is at most the norm of ``g`` times that of the
            solution in the mean square.

        """
        system = self._system
        axes, count = system.axes, system.space
        if len(axes) == count:
            raise ValueError("the problem has no parameters; use goal")
        table = _separable(density, axes[:count])
        if self.problem.data_degree is not None:
            _checked_degree(table, axes[:count], self.problem.data_degree, "density")
        cores = []
        for axis, core in zip(axes[:count], table.cores, strict=True):
            values = [
                [w * v for v in row]
                for w, row in zip(axis.weights, axis.values, strict=True)
            ]
            ones = [[1.0]] * len(axis.nodes)
            cores.append([row[0] for row in _blocks(values, ones, core)])
        # The product is summed over the space indices, one core after the other.
        state = [[1.0]]
        front = self.coefficients.cores[:count]
        for own, other in zip(TensorTrain(cores).cores, front, strict=True):
            state = _contracted(state, own, other)
        rest = self.coefficients.cores[count:]
        first_core = [
            [
                [
                    math.fsum(a * v for a, v in zip(state[0], column, strict=True))
                    for column in zip(*block, strict=True)
                ]
            ]
            for block in rest[0]
        ]
        found = TensorTrain([first_core, *rest[1:]])
        roots = [
            [
                [[math.sqrt(w) * v for v in line] for line in block]
                for w, block in zip(axis.weights, core, strict=True)
            ]
            for axis, core in zip(axes[:count], table.cores, strict=True)
        ]
        return ParametricQuantity(
            coefficients=found,
            error=TensorTrain(roots).norm * self.error,
            bounded=self.bounded,
            _axes=tuple(axes[count:]),
        )


@_equation("EQ-TEN-TT-001")
def _contracted(state: list[list[float]], own: Any, other: Any) -> list[list[float]]:
    """Return ``sum_i A[i]' S B[i]`` for the cores of two trains.

    References:
        [EQ-TEN-TT-001].

    """
    rows, columns = len(own[0][0]), len(other[0][0])
    total = [[0.0] * columns for _ in range(rows)]
    for a, b in zip(own, other, strict=True):
        for i, line in enumerate(state):
            moved = [
                math.fsum(v * row[q] for v, row in zip(line, b, strict=True))
                for q in range(columns)
            ]
            for p in range(rows):
                factor = a[i][p]
                if factor != 0.0:
                    total[p] = [
                        t + factor * v for t, v in zip(total[p], moved, strict=True)
                    ]
    return total


@_equation("EQ-PDE-SEP-001")
def _nodal(coefficients: TensorTrain, axes: Sequence[_Axis]) -> TensorTrain:
    """Return the values of a solution at the points of all axes.

    References:
        [EQ-PDE-SEP-001].

    """
    return (
        TensorMatrix.kronecker_product([axis.values for axis in axes])
        .apply(coefficients, 1e-15)
        .train
    )


@_equation("EQ-PDE-SEP-001")
@_equation("EQ-PDE-SEP-002")
@_source("REF-SHEN-1994", where=None, relation="background")
@_source("REF-REPIN-2008", where=None, relation="background")
def solve_box_problem(
    problem: BoxProblem,
    *,
    tolerance: float = 1e-4,
    degree: int = 6,
    max_degree: int = 48,
    max_rank: int | None = None,
) -> BoxSolution:
    """Solve an elliptic equation on a box with a bound of the error.

    Args:
        problem: The equation.
        tolerance: Largest error in the energy norm relative to the norm of the
            solution.
        degree: Number of polynomials per variable at first.
        max_degree: Largest number of polynomials per variable.
        max_rank: Largest rank of the solution, or ``None``.

    Returns:
        The solution with its bounds. ``converged`` is false if the tolerance was not
        reached with the largest degree or rank.

    Raises:
        ValueError: If a value is out of range or the data do not fit.

    Equation:
        [EQ-PDE-SEP-001], [EQ-PDE-SEP-002].

    References:
        [EQ-PDE-SEP-001], [EQ-PDE-SEP-002], [REF-SHEN-1994], [REF-REPIN-2008].

    """
    if not 0.0 < tolerance < 1.0 or not 1 <= degree <= max_degree <= 80:
        raise ValueError("tolerance, degree or max_degree are out of range")
    size = degree
    best: BoxSolution | None = None
    constant = problem.friedrichs / math.sqrt(problem.smallest)
    while True:
        system = _Discretization(problem, size, size)
        found, left, energy = _solved(system, tolerance, constant, max_rank)
        bound = constant * left
        result = BoxSolution(
            problem=problem,
            coefficients=found.solution,
            degrees=(size + 1, size - 1),
            residual=left,
            energy=energy,
            energy_error=bound,
            error=constant * bound,
            bounded=system.exact,
            converged=bound <= tolerance * energy,
            algebraic=found,
            _system=system,
        )
        if best is None or result.energy_error < best.energy_error:
            best = result
        if result.converged or size >= max_degree or found.limited:
            return best
        size = min(max_degree, max(size + 2, math.ceil(1.4 * size)))


@_equation("EQ-PDE-SEP-002")
def _solved(
    system: _Discretization, tolerance: float, constant: float, max_rank: int | None
) -> tuple[TensorSolution, float, float]:
    """Return the solution for given degrees, what it leaves over and its energy.

    References:
        [EQ-PDE-SEP-002]. The linear system is solved more and more accurately, until
        the bound is small enough or no longer falls.

    """
    level, last = 1e-2 * tolerance, math.inf
    start: TensorTrain | None = None
    while True:
        found = solve_tensor_system(
            system.matrix, system.right, tolerance=level, max_rank=max_rank, start=start
        )
        left = system.leftover(found.solution, system.source).norm
        square = system.matrix.bilinear(found.solution, found.solution)
        energy = math.sqrt(max(0.0, square))
        if (
            constant * left <= tolerance * energy
            or found.limited
            or left > 0.5 * last
            or level <= 1e-13
        ):
            return found, left, energy
        level, last, start = max(1e-13, 1e-2 * level), left, found.solution
