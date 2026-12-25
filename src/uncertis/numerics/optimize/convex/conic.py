"""Linear, second-order cone and semidefinite programs.

The problem is ``min c'x`` subject to ``A x = b`` and ``h - G x`` in a product of
cones. Many questions of engineering have this form or are bounded by it: robust
design, norms and largest eigenvalues, chance constraints, stability certificates
and polynomial optimization. The solver is a primal-dual interior-point method on
the homogeneous embedding ([EQ-OPT-CONIC-001]). It returns either an optimal pair
with a small gap, or a certificate that one of the two problems has no feasible
point ([EQ-OPT-CONIC-002]).

Main entry points:
    ``solve_conic``: the general form.
    ``solve_linear_program``, ``solve_semidefinite_program``: two common forms.

Assumptions:
    Finite data. The method needs interior points for its theory; without them
    the result is less accurate, and the status says so.

Common pitfalls:
    - The solution lies in the cone up to the tolerance only. For a proof use the
      certificates of ``uncertis.numerics.optimize.polynomial``, which are exact.

References:
    [EQ-OPT-CONIC-001], [EQ-OPT-CONIC-002], [REF-NESTEROV-TODD-1998],
    [REF-MEHROTRA-1992], [REF-VANDENBERGHE-BOYD-1996].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from operator import add, mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.optimize.convex.cones import (
    Cone,
    Scaling,
    matrix_to_vector,
    vector_to_matrix,
)

__all__ = [
    "ConicResult",
    "solve_conic",
    "solve_linear_program",
    "solve_semidefinite_program",
]

Vector = tuple[float, ...]
Rows = Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class ConicResult:
    """Outcome of a conic program.

    Attributes:
        status: ``"optimal"``, ``"primal_infeasible"``, ``"dual_infeasible"`` or
            ``"stalled"``. The last one means that rounding stopped the method
            before the tolerance; the best point is returned.
        x: The variables.
        slack: ``h - G x``.
        equality_multipliers: ``y`` of ``A x = b``.
        cone_multipliers: ``z`` in the cone.
        value: ``c'x``.
        dual_value: ``-b'y - h'z``, a lower bound for the optimum when the dual
            residual is zero.
        gap: Relative difference of the two values.
        residual: Largest relative residual of the primal and dual equations, or of
            the equations of the certificate.
        iterations: Number of iterations.

    For an infeasible problem ``y`` and ``z`` (or ``x``) hold the certificate.

    References:
        [EQ-OPT-CONIC-001], [EQ-OPT-CONIC-002].

    """

    status: str
    x: Vector
    slack: Vector
    equality_multipliers: Vector
    cone_multipliers: Vector
    value: float
    dual_value: float
    gap: float
    residual: float
    iterations: int
    cones: tuple[Cone, ...] = field(repr=False)

    @property
    @_equation("EQ-OPT-CONIC-001")
    def optimal(self) -> bool:
        """Return whether an optimal pair was found.

        References:
            [EQ-OPT-CONIC-001]. No equation is evaluated.

        """
        return self.status == "optimal"

    @_equation("EQ-OPT-CONIC-001")
    def multiplier_matrix(self, block: int) -> tuple[Vector, ...]:
        """Return the multiplier of a semidefinite block as a matrix.

        References:
            [EQ-OPT-CONIC-001]. The vector is unpacked.

        """
        return tuple(
            map(tuple, vector_to_matrix(self._part(self.cone_multipliers, block)))
        )

    @_equation("EQ-OPT-CONIC-001")
    def slack_matrix(self, block: int) -> tuple[Vector, ...]:
        """Return the slack of a semidefinite block as a matrix.

        References:
            [EQ-OPT-CONIC-001]. The vector is unpacked.

        """
        return tuple(map(tuple, vector_to_matrix(self._part(self.slack, block))))

    @_equation("EQ-OPT-CONIC-001")
    def _part(self, vector: Vector, block: int) -> Vector:
        """Return the entries of one cone.

        References:
            [EQ-OPT-CONIC-001]. No equation is evaluated.

        """
        start = sum(cone.dimension for cone in self.cones[:block])
        return vector[start : start + self.cones[block].dimension]


class _Program:
    """The data of a conic program with its blocks.

    References:
        [EQ-OPT-CONIC-001].

    """

    @_equation("EQ-OPT-CONIC-001")
    def __init__(
        self,
        cost: Sequence[float],
        matrix: Rows,
        right: Sequence[float],
        cones: Sequence[Cone],
        equality: Rows,
        level: Sequence[float],
    ) -> None:
        """Check the shapes and collect the nonzero columns of every block.

        Raises:
            ValueError: If the shapes do not fit or a number is not finite.

        References:
            [EQ-OPT-CONIC-001]. No equation is evaluated.

        """
        self.c = [float(v) for v in cost]
        self.n = len(self.c)
        self.g = [[float(v) for v in row] for row in matrix]
        self.h = [float(v) for v in right]
        self.a = [[float(v) for v in row] for row in equality]
        self.b = [float(v) for v in level]
        self.cones = tuple(cones)
        size = sum(cone.dimension for cone in self.cones)
        if not self.n or not self.cones:
            raise ValueError("a program needs variables and at least one cone")
        if len(self.g) != size or len(self.h) != size:
            raise ValueError(f"G and h need {size} rows for the given cones")
        if any(len(row) != self.n for row in (*self.g, *self.a)):
            raise ValueError("every row of G and A needs one entry per variable")
        if len(self.a) != len(self.b):
            raise ValueError("A and b need the same number of rows")
        for group in (self.c, self.h, self.b, *self.g, *self.a):
            if not all(map(math.isfinite, group)):
                raise ValueError("the data must be finite")
        self.spans = []
        start = 0
        for cone in self.cones:
            self.spans.append(slice(start, start + cone.dimension))
            start += cone.dimension
        # A block touches few variables; only those take part in its products.
        self.columns: list[list[tuple[int, list[float]]]] = []
        for span in self.spans:
            block = list(zip(*self.g[span], strict=True))
            self.columns.append(
                [(j, list(col)) for j, col in enumerate(block) if any(col)]
            )
        self.degree = sum(cone.degree for cone in self.cones)

    @_equation("EQ-OPT-CONIC-001")
    def cone_product(self, x: Sequence[float]) -> list[float]:
        """Return ``G x``.

        References:
            [EQ-OPT-CONIC-001]. Nonzero columns are added.

        """
        out = [0.0] * len(self.h)
        for span, columns in zip(self.spans, self.columns, strict=True):
            for j, column in columns:
                v = x[j]
                if v:
                    for k, w in enumerate(column, span.start):
                        out[k] += v * w
        return out

    @_equation("EQ-OPT-CONIC-001")
    def cone_turned(self, z: Sequence[float]) -> list[float]:
        """Return ``G'z``.

        References:
            [EQ-OPT-CONIC-001]. Scalar products with the nonzero columns.

        """
        out = [0.0] * self.n
        for span, columns in zip(self.spans, self.columns, strict=True):
            part = z[span]
            for j, column in columns:
                out[j] += math.fsum(map(mul, column, part))
        return out

    @_equation("EQ-OPT-CONIC-001")
    def equal_product(self, x: Sequence[float]) -> list[float]:
        """Return ``A x``.

        References:
            [EQ-OPT-CONIC-001]. Scalar products with the rows.

        """
        return [math.fsum(map(mul, row, x)) for row in self.a]

    @_equation("EQ-OPT-CONIC-001")
    def equal_turned(self, y: Sequence[float]) -> list[float]:
        """Return ``A'y``.

        References:
            [EQ-OPT-CONIC-001]. Rows are added.

        """
        out = [0.0] * self.n
        for v, row in zip(y, self.a, strict=True):
            if v:
                for j, w in enumerate(row):
                    out[j] += v * w
        return out


@_equation("EQ-OPT-CONIC-001")
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the scalar product.

    References:
        [EQ-OPT-CONIC-001]. No equation of its own is evaluated.

    """
    return math.fsum(map(mul, a, b))


@_equation("EQ-OPT-CONIC-001")
def _size(a: Sequence[float]) -> float:
    """Return the Euclidean norm.

    References:
        [EQ-OPT-CONIC-001]. No equation of its own is evaluated.

    """
    return math.sqrt(math.fsum(v * v for v in a))


@_equation("EQ-OPT-CONIC-001")
def _factor(a: list[list[float]]) -> list[list[float]]:
    """Return a Cholesky factor; a vanishing pivot is made very large.

    A large pivot removes the direction, which is right for a consistent system
    with a dependent row or column.

    References:
        [EQ-OPT-CONIC-001]. The matrix is positive semidefinite.

    """
    n = len(a)
    top = max((a[i][i] for i in range(n)), default=1.0)
    lower: list[list[float]] = []
    for i, row in enumerate(a):
        line: list[float] = []
        for j in range(i):
            other = lower[j]
            line.append((row[j] - sum(map(mul, line, other))) / other[j])
        left = row[i] - sum(v * v for v in line)
        line.append(math.sqrt(left) if left > 1e-15 * row[i] + 1e-30 * top else 1e64)
        lower.append(line)
    return lower


@_equation("EQ-OPT-CONIC-001")
def _solved(lower: list[list[float]], b: Sequence[float]) -> list[float]:
    """Solve a system from its Cholesky factor.

    References:
        [EQ-OPT-CONIC-001]. Two triangular systems.

    """
    y: list[float] = []
    for row, v in zip(lower, b, strict=True):
        y.append((v - sum(map(mul, row, y))) / row[len(y)])
    for i in reversed(range(len(y))):
        row = lower[i]
        y[i] /= row[i]
        v = y[i]
        if v:
            for k in range(i):
                y[k] -= v * row[k]
    return y


class _Newton:
    """The factorized linear system of one iteration.

    References:
        [EQ-OPT-CONIC-001].

    """

    @_equation("EQ-OPT-CONIC-001")
    def __init__(self, data: _Program, scalings: Sequence[Scaling]) -> None:
        """Form and factor ``G'(W'W)^(-1) G`` and the Schur complement of ``A``.

        References:
            [EQ-OPT-CONIC-001]. The cone multipliers are eliminated first.

        """
        self.data, self.scalings = data, scalings
        n = data.n
        gram = [[0.0] * (i + 1) for i in range(n)]
        self.scaled = []
        for columns, scaling in zip(data.columns, scalings, strict=True):
            turned = [(j, scaling.dual(column)) for j, column in columns]
            self.scaled.append(turned)
            for k, (i, column) in enumerate(turned):
                row = gram[i]
                for j, other in turned[: k + 1]:
                    row[j] += sum(map(mul, column, other))
        # A'A closes directions that the cones do not see.
        weight = max(gram[i][i] for i in range(n)) or 1.0
        top = max((abs(v) for row in data.a for v in row), default=1.0) or 1.0
        self.weight = weight / (top * top) if data.a else 0.0
        for line in data.a:
            for i, v in enumerate(line):
                if v:
                    row = gram[i]
                    for j in range(i + 1):
                        row[j] += self.weight * v * line[j]
        self.lower = _factor(gram)
        self.sides = [_solved(self.lower, row) for row in data.a]
        self.schur = _factor(
            [[_dot(row, side) for side in self.sides] for row in data.a]
        )

    @_equation("EQ-OPT-CONIC-001")
    def _once(
        self, first: Sequence[float], second: Sequence[float], third: Sequence[float]
    ) -> tuple[list[float], list[float], list[float]]:
        """Solve the system once.

        References:
            [EQ-OPT-CONIC-001]. Back substitution in the eliminated system.

        """
        data = self.data
        right = [
            a + self.weight * b
            for a, b in zip(first, data.equal_turned(second), strict=True)
        ]
        parts = [
            scaling.dual(third[span])
            for span, scaling in zip(data.spans, self.scalings, strict=True)
        ]
        for part, turned in zip(parts, self.scaled, strict=True):
            for j, column in turned:
                right[j] += sum(map(mul, column, part))
        x = _solved(self.lower, right)
        y: list[float] = []
        if data.a:
            short = [_dot(row, x) - b for row, b in zip(data.a, second, strict=True)]
            y = _solved(self.schur, short)
            for v, side in zip(y, self.sides, strict=True):
                x = [a - v * b for a, b in zip(x, side, strict=True)]
        # W dz = W^(-T) (G dx - third)
        scaled = []
        for part, turned, cone in zip(parts, self.scaled, data.cones, strict=True):
            line = [-v for v in part]
            for j, column in turned:
                v = x[j]
                if v:
                    for k in range(cone.dimension):
                        line[k] += v * column[k]
            scaled += line
        return x, y, scaled

    @_equation("EQ-OPT-CONIC-001")
    def solve(
        self, first: Sequence[float], second: Sequence[float], third: Sequence[float]
    ) -> tuple[list[float], list[float], list[float]]:
        """Return ``dx``, ``dy`` and the scaled ``W dz`` after refinement.

        References:
            [EQ-OPT-CONIC-001]. The residual of the full system is corrected.

        """
        data = self.data
        x, y, w = self._once(first, second, third)
        best = math.inf
        for _ in range(3):
            z = self.unscaled(w)
            one = [
                a - b - c
                for a, b, c in zip(
                    first, data.equal_turned(y), data.cone_turned(z), strict=True
                )
            ]
            two = [a - b for a, b in zip(second, data.equal_product(x), strict=True)]
            back: list[float] = []
            for span, scaling in zip(data.spans, self.scalings, strict=True):
                back += scaling.turned(w[span])
            three = [
                a - b + c
                for a, b, c in zip(third, data.cone_product(x), back, strict=True)
            ]
            norm = max(map(abs, (*one, *two, *three)))
            if not norm < 0.5 * best:
                break
            best = norm
            dx, dy, dw = self._once(one, two, three)
            kept = (x, y, w)
            x = [a + b for a, b in zip(x, dx, strict=True)]
            y = [a + b for a, b in zip(y, dy, strict=True)]
            w = [a + b for a, b in zip(w, dw, strict=True)]
            if not all(map(math.isfinite, (*x, *y, *w))):
                return kept
        return x, y, w

    @_equation("EQ-OPT-CONIC-001")
    def unscaled(self, w: Sequence[float]) -> list[float]:
        """Return ``dz`` from ``W dz``.

        References:
            [EQ-OPT-CONIC-001]. ``W^(-1)`` is applied.

        """
        out: list[float] = []
        for span, scaling in zip(self.data.spans, self.scalings, strict=True):
            out += scaling.restored(w[span])
        return out


@_equation("EQ-OPT-CONIC-001")
@_equation("EQ-OPT-CONIC-002")
@_source("REF-NESTEROV-TODD-1998", where=None, relation="background")
@_source("REF-MEHROTRA-1992", where=None, relation="background")
@_source("REF-VANDENBERGHE-BOYD-1996", where=None, relation="background")
def solve_conic(
    cost: Sequence[float],
    matrix: Rows,
    right: Sequence[float],
    cones: Sequence[Cone],
    *,
    equality: Rows = (),
    level: Sequence[float] = (),
    tolerance: float = 1e-9,
    max_iterations: int = 100,
) -> ConicResult:
    """Minimize ``c'x`` subject to ``A x = b`` and ``h - G x`` in the cones.

    Args:
        cost: ``c``.
        matrix: ``G``. The rows of a semidefinite block are the entries of
            :func:`~uncertis.numerics.optimize.convex.cones.matrix_to_vector`.
        right: ``h``.
        cones: The cones in the order of the rows.
        equality: ``A``.
        level: ``b``.
        tolerance: Bound on the relative residuals and the relative gap.
        max_iterations: Largest number of iterations.

    Returns:
        The solution or a certificate of infeasibility.

    Raises:
        ValueError: If the shapes do not fit or a number is not finite.

    Equation:
        [EQ-OPT-CONIC-001], [EQ-OPT-CONIC-002].

    References:
        [EQ-OPT-CONIC-001], [EQ-OPT-CONIC-002], [REF-NESTEROV-TODD-1998],
        [REF-MEHROTRA-1992], [REF-VANDENBERGHE-BOYD-1996].

    """
    data = _Program(cost, matrix, right, cones, equality, level)
    wanted = positive_real(tolerance, "tolerance")
    integer_at_least(max_iterations, "max_iterations")
    work, units = _in_units(data)
    unit = [v for cone in data.cones for v in cone.unit()]
    x, y = [0.0] * work.n, [0.0] * len(work.b)
    s, z = list(unit), list(unit)
    tau = kappa = 1.0
    sizes = (max(1.0, _size(data.c)), max(1.0, _size((*data.b, *data.h))))
    best: ConicResult | None = None
    refuted: ConicResult | None = None
    score = flaw = math.inf
    stuck = 0
    for used in range(max_iterations + 1):
        # An optimum is judged in the units of the user, a certificate, which has no
        # units, in those of the method.
        plain = units.restored((x, y, s, z))
        found, measure = _report(data, plain, tau, sizes, wanted, used)
        if found.optimal:
            return found
        status, error = _refutation(work, (x, y, s, z))
        if error < flaw:
            refuted = _certificate(data, plain, status, error, used)
            flaw = error
            if error <= wanted:
                return refuted
        if measure < 0.9 * score:
            stuck = 0
        else:
            stuck += 1
        if measure < score:
            best, score = found, measure
        if used == max_iterations or stuck > 12 or best is None:
            break
        (r1, r2, r3), values = _residuals(work, (x, y, s, z), tau)
        r4 = -math.fsum(values) - kappa
        mu = (_dot(s, z) + kappa * tau) / (data.degree + 1)
        try:
            scalings = [
                cone.scaling(s[span], z[span])
                for cone, span in zip(data.cones, data.spans, strict=True)
            ]
            newton = _Newton(work, scalings)
            step = _directions(
                work, scalings, newton, (r1, r2, r3, r4), (tau, kappa), mu, (x, y, s, z)
            )
        except (ArithmeticError, ValueError):
            break
        if step is None:
            break
        x, y, s, z, tau, kappa = step
    if best is None:
        raise ArithmeticError("the data overflowed")
    # The equations become nearly singular beside the boundary of the cones, which
    # can stop a certificate a little above the tolerance.
    if refuted is not None and flaw <= 100.0 * wanted and flaw < score:
        return refuted
    return _linear_certificate(data, best)


_State = tuple[list[float], list[float], list[float], list[float]]
_Residuals = tuple[list[float], list[float], list[float]]


@_equation("EQ-OPT-CONIC-001")
def _residuals(
    data: _Program, state: _State, tau: float
) -> tuple[_Residuals, tuple[float, float, float]]:
    """Return the residuals of the embedding and ``c'x``, ``b'y``, ``h'z``.

    References:
        [EQ-OPT-CONIC-001]. The linear equations are evaluated.

    """
    x, y, s, z = state
    ay, gz = data.equal_turned(y), data.cone_turned(z)
    ax, gx = data.equal_product(x), data.cone_product(x)
    return (
        (
            [a + b + c * tau for a, b, c in zip(ay, gz, data.c, strict=True)],
            [b * tau - a for a, b in zip(ax, data.b, strict=True)],
            [h * tau - a - v for a, h, v in zip(gx, data.h, s, strict=True)],
        ),
        (_dot(data.c, x), _dot(data.b, y), _dot(data.h, z)),
    )


@dataclass(frozen=True, slots=True)
class _Units:
    """The form in which a program is solved, and the way back.

    Attributes:
        price: Size of the cost.
        load: Size of the right-hand sides.
        kept: Positions of the equalities that do not depend on earlier ones.
        equalities: Number of all equalities.
        basis: Directions that the constraints see, if there are fewer constraints
            than variables.

    References:
        [EQ-OPT-CONIC-001].

    """

    price: float
    load: float
    kept: list[int]
    equalities: int
    basis: list[list[float]] | None

    @_equation("EQ-OPT-CONIC-001")
    def restored(self, state: _State) -> _State:
        """Return a point in the units of the user.

        References:
            [EQ-OPT-CONIC-001]. Every group of variables has one factor.

        """
        x, y, s, z = state
        if self.basis is not None:
            x = [
                math.fsum(map(mul, x, column))
                for column in zip(*self.basis, strict=True)
            ]
        full = [0.0] * self.equalities
        for k, v in zip(self.kept, y, strict=True):
            full[k] = self.price * v
        return (
            [self.load * v for v in x],
            full,
            [self.load * v for v in s],
            [self.price * v for v in z],
        )


@_equation("EQ-OPT-CONIC-001")
def _in_units(data: _Program) -> tuple[_Program, _Units]:
    """Return an equivalent program with numbers near one and independent equations.

    Cost and right-hand sides are divided by their size, because the method starts
    from the unit element of the cones. Equalities that follow from others are left
    out. With fewer constraints than variables only the directions that the
    constraints see remain. If the left out parts contradict the solution, the
    residuals of the full program show it.

    References:
        [EQ-OPT-CONIC-001]. The solution is changed back by ``_Units``.

    """
    cost, cone = data.c, data.g
    _, kept = _orthonormal(data.a)
    equal = [data.a[k] for k in kept]
    basis = None
    if len(data.a) + len(data.g) < data.n:
        basis, _ = _orthonormal([*equal, *cone])
        if basis:
            cost = [_dot(cost, unit) for unit in basis]
            equal = [[_dot(row, unit) for unit in basis] for row in equal]
            cone = [[_dot(row, unit) for unit in basis] for row in cone]
        else:
            basis = None
    price = _size(cost) or 1.0
    load = _size((*data.b, *data.h)) or 1.0
    program = _Program(
        [v / price for v in cost],
        cone,
        [v / load for v in data.h],
        data.cones,
        equal,
        [data.b[k] / load for k in kept],
    )
    return program, _Units(price, load, kept, len(data.a), basis)


@_equation("EQ-OPT-CONIC-002")
def _orthonormal(vectors: Rows) -> tuple[list[list[float]], list[int]]:
    """Return an orthonormal basis of a span and the vectors that contributed.

    References:
        [EQ-OPT-CONIC-002]. Gram-Schmidt with a second pass.

    """
    basis: list[list[float]] = []
    used = []
    for k, vector in enumerate(vectors):
        if len(basis) == len(vector):
            break
        rest = _outside(basis, vector)
        size = _size(rest)
        if size > 1e-10 * _size(vector):
            basis.append([v / size for v in rest])
            used.append(k)
    return basis, used


@_equation("EQ-OPT-CONIC-002")
def _outside(basis: Rows, vector: Sequence[float]) -> list[float]:
    """Return the part of a vector that is orthogonal to an orthonormal basis.

    References:
        [EQ-OPT-CONIC-002]. The projections are subtracted twice.

    """
    rest = list(vector)
    for _ in range(2):
        for unit in basis:
            shadow = _dot(rest, unit)
            rest = [a - shadow * b for a, b in zip(rest, unit, strict=True)]
    return rest


@_equation("EQ-OPT-CONIC-002")
def _linear_certificate(data: _Program, stalled: ConicResult) -> ConicResult:
    """Return a certificate that needs no cone, or the stalled result itself.

    Equalities that contradict each other, ``A'y = 0`` with ``b'y < 0``, and a cost
    along a direction that no constraint sees, ``A d = 0`` and ``G d = 0`` with ``c'd <
    0``, make the equations of the interior-point method singular, and it stops. Both
    are questions of linear algebra.

    References:
        [EQ-OPT-CONIC-002]. The two certificates with ``z = 0`` and ``s = 0``.

    """
    nothing = tuple([0.0] * len(data.h))
    if data.a:
        heights = [max(map(abs, row)) or 1.0 for row in data.a]
        level = [v / h for v, h in zip(data.b, heights, strict=True)]
        columns = [
            [row[j] / h for row, h in zip(data.a, heights, strict=True)]
            for j in range(data.n)
        ]
        rest = _outside(_orthonormal(columns)[0], level)
        if _size(rest) > 1e-9 * _size(level):
            y = [-v / h for v, h in zip(rest, heights, strict=True)]
            scale = -1.0 / _dot(data.b, y)
            return replace(
                stalled,
                status="primal_infeasible",
                x=tuple([0.0] * data.n),
                slack=nothing,
                equality_multipliers=tuple(scale * v for v in y),
                cone_multipliers=nothing,
                value=math.inf,
                dual_value=math.inf,
            )
    rows = [*data.a, *data.g]
    widths = [max(abs(row[j]) for row in rows) or 1.0 for j in range(data.n)]
    price = [v / w for v, w in zip(data.c, widths, strict=True)]
    seen = [[v / w for v, w in zip(row, widths, strict=True)] for row in rows]
    rest = _outside(_orthonormal(seen)[0], price)
    if _size(rest) > 1e-9 * _size(price):
        d = [-v / w for v, w in zip(rest, widths, strict=True)]
        scale = -1.0 / _dot(data.c, d)
        return replace(
            stalled,
            status="dual_infeasible",
            x=tuple(scale * v for v in d),
            slack=nothing,
            equality_multipliers=tuple([0.0] * len(data.b)),
            cone_multipliers=nothing,
            value=-math.inf,
            dual_value=-math.inf,
        )
    return stalled


@_equation("EQ-OPT-CONIC-001")
@_source("REF-MEHROTRA-1992", where=None, relation="background")
def _directions(
    data: _Program,
    scalings: Sequence[Scaling],
    newton: _Newton,
    residuals: tuple[list[float], list[float], list[float], float],
    pair: tuple[float, float],
    mu: float,
    state: _State,
) -> tuple[list[float], list[float], list[float], list[float], float, float] | None:
    """Return the point after a predictor and a corrector step.

    Equation:
        [EQ-OPT-CONIC-001].

    References:
        [EQ-OPT-CONIC-001], [REF-MEHROTRA-1992].

    """
    tau, kappa = pair
    r1, r2, r3, r4 = residuals
    c, b, h = data.c, data.b, data.h
    # The part of the direction that is proportional to the change of tau.
    x1, y1, w1 = newton.solve([-v for v in c], b, h)
    z1 = newton.unscaled(w1)
    slope = kappa / tau - (_dot(c, x1) + _dot(b, y1) + _dot(h, z1))

    @_equation("EQ-OPT-CONIC-001")
    def direction(
        part: float, cone_side: Sequence[float], last_side: float
    ) -> tuple[list[float], list[float], list[float], list[float], float, float]:
        """Return the direction for one right-hand side of the complementarity.

        References:
            [EQ-OPT-CONIC-001]. The scaled changes of ``z`` and ``s`` are kept.

        """
        quotient: list[float] = []
        shifted: list[float] = []
        for scaling, span in zip(scalings, data.spans, strict=True):
            piece = scaling.quotient(cone_side[span])
            quotient += piece
            shifted += scaling.turned(piece)
        x2, y2, w2 = newton.solve(
            [-part * v for v in r1],
            [part * v for v in r2],
            [part * v - u for v, u in zip(r3, shifted, strict=True)],
        )
        z2 = newton.unscaled(w2)
        change = (
            -part * r4 + last_side / tau + _dot(c, x2) + _dot(b, y2) + _dot(h, z2)
        ) / slope
        dx = [p + change * q for p, q in zip(x2, x1, strict=True)]
        dy = [p + change * q for p, q in zip(y2, y1, strict=True)]
        dw = [p + change * q for p, q in zip(w2, w1, strict=True)]
        ds = [p - q for p, q in zip(quotient, dw, strict=True)]
        return dx, dy, dw, ds, change, (last_side - kappa * change) / tau

    @_equation("EQ-OPT-CONIC-001")
    def longest(
        dw: Sequence[float], ds: Sequence[float], dt: float, dk: float
    ) -> float:
        """Return the longest step that stays inside all cones.

        References:
            [EQ-OPT-CONIC-001]. The step is found in the scaled variables.

        """
        reach = min(
            -tau / dt if dt < 0.0 else math.inf, -kappa / dk if dk < 0.0 else math.inf
        )
        for scaling, span in zip(scalings, data.spans, strict=True):
            reach = min(reach, scaling.reach(dw[span]), scaling.reach(ds[span]))
        return reach

    square: list[float] = []
    for scaling in scalings:
        square += scaling.product(scaling.point, scaling.point)
    _, _, dw, ds, dt, dk = direction(1.0, [-v for v in square], -kappa * tau)
    reach = min(1.0, longest(dw, ds, dt, dk))
    sigma = (1.0 - reach) ** 3
    side: list[float] = []
    for scaling, cone, span in zip(scalings, data.cones, data.spans, strict=True):
        second = scaling.product(ds[span], dw[span])
        side += [
            sigma * mu * e - v - w
            for e, v, w in zip(cone.unit(), square[span], second, strict=True)
        ]
    dx, dy, dw, ds, dt, dk = direction(
        1.0 - sigma, side, sigma * mu - kappa * tau - dt * dk
    )
    if not all(map(math.isfinite, (*dx, *dy, *dw, *ds, dt, dk))):
        return None
    rate = min(1.0, 0.99 * longest(dw, ds, dt, dk))
    if rate < 1e-10:
        return None
    x, y, s, z = state
    move_z = newton.unscaled(dw)
    move_s: list[float] = []
    for scaling, span in zip(scalings, data.spans, strict=True):
        move_s += scaling.turned(ds[span])
    fresh = (
        [a + rate * b for a, b in zip(x, dx, strict=True)],
        [a + rate * b for a, b in zip(y, dy, strict=True)],
        [a + rate * b for a, b in zip(s, move_s, strict=True)],
        [a + rate * b for a, b in zip(z, move_z, strict=True)],
        tau + rate * dt,
        kappa + rate * dk,
    )
    # The embedding is homogeneous; a common factor keeps the numbers near one.
    top = max(fresh[4], fresh[5], max(map(abs, fresh[2])), max(map(abs, fresh[3])))
    if 1e-6 < top < 1e6:
        return fresh
    scale = 1.0 / top
    return (
        [scale * v for v in fresh[0]],
        [scale * v for v in fresh[1]],
        [scale * v for v in fresh[2]],
        [scale * v for v in fresh[3]],
        scale * fresh[4],
        scale * fresh[5],
    )


@_equation("EQ-OPT-CONIC-001")
def _report(
    data: _Program,
    state: _State,
    tau: float,
    sizes: tuple[float, float],
    wanted: float,
    used: int,
) -> tuple[ConicResult, float]:
    """Return the current point divided by ``tau`` with its quality.

    Equation:
        [EQ-OPT-CONIC-001].

    References:
        [EQ-OPT-CONIC-001]. The residuals and the gap are evaluated.

    """
    x, y, s, z = state
    (r1, r2, r3), (cx, by, hz) = _residuals(data, state, tau)
    primal, dual = cx / tau, -(by + hz) / tau
    residual = max(_size(r1) / tau / sizes[0], _size((*r2, *r3)) / tau / sizes[1])
    gap = _dot(s, z) / (tau * tau) / (1.0 + min(abs(primal), abs(dual)))
    worst = max(residual, gap)
    scale = 1.0 / tau
    return (
        ConicResult(
            status="optimal" if worst <= wanted else "stalled",
            x=tuple(scale * v for v in x),
            slack=tuple(scale * v for v in s),
            equality_multipliers=tuple(scale * v for v in y),
            cone_multipliers=tuple(scale * v for v in z),
            value=primal,
            dual_value=dual,
            gap=gap,
            residual=residual,
            iterations=used,
            cones=data.cones,
        ),
        worst,
    )


@_equation("EQ-OPT-CONIC-002")
def _refutation(data: _Program, state: _State) -> tuple[str, float]:
    """Return the better one of the two certificates with its relative error.

    References:
        [EQ-OPT-CONIC-002]. The error is that of the equations of the certificate
        when the product with the cost or with the right-hand side is ``-1``.

    """
    x, y, s, z = state
    best = ("primal_infeasible", math.inf)
    lost = -(_dot(data.b, y) + _dot(data.h, z))
    if lost > 0.0:
        left = map(add, data.equal_turned(y), data.cone_turned(z))
        best = ("primal_infeasible", _size(tuple(left)) / lost)
    gain = -_dot(data.c, x)
    if gain > 0.0:
        left = map(add, data.cone_product(x), s)
        error = _size((*data.equal_product(x), *left)) / gain
        if error < best[1]:
            best = ("dual_infeasible", error)
    return best


@_equation("EQ-OPT-CONIC-002")
def _certificate(
    data: _Program, state: _State, status: str, error: float, used: int
) -> ConicResult:
    """Return a certificate in the units of the user.

    References:
        [EQ-OPT-CONIC-002]. It is scaled so that the decisive product is ``-1``.

    """
    x, y, s, z = state
    primal = status == "primal_infeasible"
    amount = _dot(data.b, y) + _dot(data.h, z) if primal else _dot(data.c, x)
    scale = -1.0 / amount
    value = math.inf if primal else -math.inf
    return ConicResult(
        status=status,
        x=tuple(scale * v for v in x),
        slack=tuple(scale * v for v in s),
        equality_multipliers=tuple(scale * v for v in y),
        cone_multipliers=tuple(scale * v for v in z),
        value=value,
        dual_value=value,
        gap=math.inf,
        residual=error,
        iterations=used,
        cones=data.cones,
    )


@_equation("EQ-OPT-CONIC-001")
@_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
def solve_linear_program(
    cost: Sequence[float],
    *,
    upper: Rows = (),
    upper_level: Sequence[float] = (),
    equality: Rows = (),
    level: Sequence[float] = (),
    bounds: Sequence[tuple[float, float]] | None = None,
    tolerance: float = 1e-9,
) -> ConicResult:
    """Minimize ``c'x`` subject to ``C x <= d``, ``A x = b`` and bounds.

    Args:
        cost: ``c``.
        upper: ``C``.
        upper_level: ``d``.
        equality: ``A``.
        level: ``b``.
        bounds: Lower and upper bound of every variable, which may be infinite;
            the variables are free by default.
        tolerance: Bound on the relative residuals and the relative gap.

    Returns:
        The solution or a certificate of infeasibility.

    Raises:
        ValueError: If the shapes do not fit or there is no inequality.

    Equation:
        [EQ-OPT-CONIC-001].

    References:
        [EQ-OPT-CONIC-001], [REF-BOYD-VANDENBERGHE-2004].

    """
    n = len(cost)
    rows = [list(row) for row in upper]
    right = [float(v) for v in upper_level]
    if bounds is not None:
        if len(bounds) != n:
            raise ValueError("bounds needs an interval per variable")
        for j, (low, high) in enumerate(bounds):
            if not low <= high or low == math.inf or high == -math.inf:
                raise ValueError("bounds must be numbers with room between them")
            if low > -math.inf:
                rows.append([-float(i == j) for i in range(n)])
                right.append(-float(low))
            if high < math.inf:
                rows.append([float(i == j) for i in range(n)])
                right.append(float(high))
    if not rows:
        raise ValueError("a linear program needs at least one inequality or bound")
    return solve_conic(
        cost,
        rows,
        right,
        [Cone("nonnegative", len(rows))],
        equality=equality,
        level=level,
        tolerance=tolerance,
    )


@_equation("EQ-OPT-CONIC-001")
@_source("REF-VANDENBERGHE-BOYD-1996", where=None, relation="background")
def solve_semidefinite_program(
    cost: Sequence[float],
    blocks: Sequence[Sequence[Rows]],
    *,
    equality: Rows = (),
    level: Sequence[float] = (),
    tolerance: float = 1e-9,
) -> ConicResult:
    """Minimize ``c'x`` subject to ``F_0 + sum_i x_i F_i`` positive semidefinite.

    Args:
        cost: ``c``.
        blocks: For every matrix inequality the matrices ``F_0, F_1, ..., F_n``.
        equality: ``A`` of ``A x = b``.
        level: ``b``.
        tolerance: Bound on the relative residuals and the relative gap.

    Returns:
        The solution; the multipliers ``Z_j`` of the blocks are the variables of
        the dual problem.

    Raises:
        ValueError: If the shapes do not fit.

    Equation:
        [EQ-OPT-CONIC-001].

    References:
        [EQ-OPT-CONIC-001], [REF-VANDENBERGHE-BOYD-1996].

    """
    n = len(cost)
    rows: list[list[float]] = []
    right: list[float] = []
    cones = []
    for block in blocks:
        if len(block) != n + 1:
            raise ValueError(f"every block needs {n + 1} matrices")
        size = len(block[0])
        vectors = []
        for matrix in block:
            if len(matrix) != size or any(len(row) != size for row in matrix):
                raise ValueError("the matrices of a block must have one size")
            if any(matrix[i][j] != matrix[j][i] for i in range(size) for j in range(i)):
                raise ValueError("the matrices must be symmetric")
            vectors.append(matrix_to_vector(matrix))
        cones.append(Cone("semidefinite", size))
        right += vectors[0]
        rows += [[-v for v in line] for line in zip(*vectors[1:], strict=True)]
    return solve_conic(
        cost,
        rows,
        right,
        cones,
        equality=equality,
        level=level,
        tolerance=tolerance,
    )
