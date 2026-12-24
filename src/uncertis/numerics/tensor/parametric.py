"""Linear systems with many uncertain parameters, solved for all values at once.

A network of conductors, a truss or a finite element model with uncertain stiffnesses
leads to ``(A_0 + p_1 A_1 + ... + p_d A_d) u = b_0 + p_1 b_1 + ... + p_d b_d``. The
solution is a function of all parameters. Its coefficients for products of Legendre
polynomials form a table with ``d + 1`` indices, and this table is the solution of one
linear system in train form ([EQ-TEN-PAR-002]).

The equation gives the error as well. What is left when the solution is inserted is a
polynomial in the parameters, whose mean square is a sum of squares. A lower bound of
the matrix that holds for all parameters turns it into a bound of the error
([EQ-TEN-PAR-001]). For the mean value of a linear quantity the bound is a product of
two small numbers ([EQ-TEN-PAR-003]).

Main entry points:
    ``ParametricSystem``: the matrices, the right side and the ranges.
    ``solve_parametric_system``: the solution with a bound of its error.
    ``ParametricSolution.quantity``: a linear quantity as a function of the parameters,
        with a sharper bound for its mean value.

Assumptions:
    All matrices are symmetric, and the matrix of the system is positive definite for
    all parameters in their ranges. The parameters are independent and uniform; the
    solution itself does not depend on this, but its mean square error does.

Common pitfalls:
    - The proof covers the equation, the polynomials, the ranks and the stopping of the
      iteration. For the rounding errors of the residual an allowance of ``2e-14`` of
      the solution is added, which is not proved.
    - The error is one in the mean square over the parameters. For a probability it has
      to be given as ``mean_square_error``.
    - The order of the parameters changes the ranks. Put neighbours next to each other.
    - A parameter whose range comes close to a singular matrix makes the bound useless.

References:
    [EQ-TEN-PAR-001], [EQ-TEN-PAR-002], [EQ-TEN-PAR-003], [REF-GHANEM-SPANOS-1991],
    [REF-KHOROMSKIJ-SCHWAB-2011].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.linalg import cholesky
from uncertis.numerics.tensor._kernels import Block, Kernels, active_kernels
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.systems import solve_tensor_system
from uncertis.numerics.tensor.train import TensorTrain
from uncertis.numerics.verified import Interval, smallest_eigenvalue_bound

__all__ = [
    "ParametricSolution",
    "ParametricSystem",
    "SystemQuantity",
    "solve_parametric_system",
]

Vector = tuple[float, ...]
Rows = tuple[Vector, ...]
Core = list[list[list[float]]]

_UNIT = 2.0**-53
# Allowance for the rounding errors of residuals and scalar products.
_ROUNDING = 2e-14


@dataclass(frozen=True, slots=True)
class ParametricSystem:
    """The equation ``(A_0 + sum_m p_m A_m) u = b_0 + sum_m p_m b_m``.

    Attributes:
        matrices: ``A_0`` and one symmetric matrix for every parameter.
        right: ``b_0``.
        ranges: Lower and upper end for every parameter.
        right_parts: One vector ``b_m`` for every parameter, or nothing if the right
            side does not depend on the parameters.

    References:
        [EQ-TEN-PAR-001].

    """

    matrices: Sequence[Sequence[Sequence[float]]] = field(repr=False)
    right: Sequence[float]
    ranges: Sequence[tuple[float, float]]
    right_parts: Sequence[Sequence[float]] = ()

    @_equation("EQ-TEN-PAR-001")
    def __post_init__(self) -> None:
        """Convert the data and check that they fit.

        Raises:
            ValueError: If a size does not fit, a matrix is not symmetric, or a range is
                empty.

        References:
            [EQ-TEN-PAR-001]. No equation is evaluated.

        """
        right = tuple(map(float, self.right))
        n, d = len(right), len(self.ranges)
        matrices = tuple(tuple(tuple(map(float, r)) for r in m) for m in self.matrices)
        parts = tuple(tuple(map(float, v)) for v in self.right_parts)
        ranges = tuple((float(a), float(b)) for a, b in self.ranges)
        if not n or not d or len(matrices) != d + 1 or len(parts) not in (0, d):
            raise ValueError("one matrix more than ranges, and no or all right_parts")
        if any(len(m) != n or any(len(r) != n for r in m) for m in matrices):
            raise ValueError("every matrix needs the size of the right side")
        if any(len(v) != n for v in parts):
            raise ValueError("every part of the right side needs the same length")
        numbers = [v for m in matrices for r in m for v in r]
        numbers += [*right, *(v for p in parts for v in p)]
        numbers += [v for r in ranges for v in r]
        if not all(map(math.isfinite, numbers)):
            raise ValueError("all numbers must be finite")
        if any(
            m[i][j] != m[j][i] for m in matrices for i in range(n) for j in range(i)
        ):
            raise ValueError("every matrix must be symmetric; use (A + A') / 2")
        if any(not a < b for a, b in ranges):
            raise ValueError("every range needs a lower end below the upper one")
        object.__setattr__(self, "matrices", matrices)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "right_parts", parts)

    @_equation("EQ-TEN-PAR-001")
    def at(self, parameters: Sequence[float]) -> tuple[Rows, Vector]:
        """Return the matrix and the right side for given parameters.

        References:
            [EQ-TEN-PAR-001].

        """
        p = (1.0, *map(float, parameters))
        n = len(self.right)
        matrix = tuple(
            tuple(
                math.fsum(v * m[i][j] for v, m in zip(p, self.matrices, strict=True))
                for j in range(n)
            )
            for i in range(n)
        )
        if not self.right_parts:
            return matrix, tuple(self.right)
        sides = (self.right, *self.right_parts)
        return matrix, tuple(
            math.fsum(v * s[i] for v, s in zip(p, sides, strict=True)) for i in range(n)
        )


@dataclass(frozen=True, slots=True)
class SystemQuantity:
    """A linear quantity of the solution as a function of the parameters.

    Attributes:
        coefficients: Its coefficients for products of Legendre polynomials whose mean
            square is one, in variables from -1 to 1, as a train.
        error: Bound of its error in the mean square over the parameters.
        mean: Mean value over independent uniform parameters.
        mean_error: Bound of the error of ``mean``. It is much smaller than ``error``.
        ranges: The ranges of the parameters.

    References:
        [EQ-TEN-PAR-003].

    """

    coefficients: TensorTrain = field(repr=False)
    error: float
    mean: float
    mean_error: float
    ranges: Sequence[tuple[float, float]] = field(repr=False)

    @_equation("EQ-TEN-PAR-002")
    def __call__(self, parameters: Sequence[float]) -> float:
        """Return the value for given parameters.

        References:
            [EQ-TEN-PAR-002].

        """
        return self.coefficients.contracted(
            _polynomials(parameters, self.ranges, self.coefficients.shape)
        )

    @property
    @_equation("EQ-TEN-PAR-003")
    def standard_deviation(self) -> float:
        """Return the standard deviation. Its error is at most ``error``.

        References:
            [EQ-TEN-PAR-003]. The norm of all coefficients but the first one.

        """
        units = [[float(k == 0) for k in range(n)] for n in self.coefficients.shape]
        constant = self.coefficients.contracted(units)
        first = TensorTrain.from_vectors(units).scaled(constant)
        return (self.coefficients - first).norm


@dataclass(frozen=True, slots=True)
class ParametricSolution:
    """The solution for all parameters, and how far it can be from the exact one.

    Errors are measured in the norm ``|e|^2 = e' A e`` with the matrix ``A`` for the
    middle of all ranges, and in the mean square over independent uniform parameters.

    Attributes:
        system: The equation.
        coefficients: Coefficients of the scaled solution for products of Legendre
            polynomials. The first index counts the components.
        error: Bound of the error, proved up to rounding.
        relative_error: The bound divided by the norm of the solution.
        lowest: The matrix for any parameters is at least this multiple of the one for
            the middle of all ranges.
        residual: What is left when the solution is inserted into the scaled equation.
        degrees: Largest degree of the polynomials in every parameter.
        converged: Whether ``relative_error`` is within the tolerance.
        reason: Why the calculation ended.

    References:
        [EQ-TEN-PAR-001], [EQ-TEN-PAR-002].

    """

    system: ParametricSystem
    coefficients: TensorTrain = field(repr=False)
    error: float
    relative_error: float
    lowest: float
    residual: float
    degrees: tuple[int, ...]
    converged: bool
    reason: str
    _scaled: _Scaled = field(repr=False)
    _settings: tuple[float, int | None, int] = field(repr=False)

    @_equation("EQ-TEN-PAR-002")
    def __call__(self, parameters: Sequence[float]) -> Vector:
        """Return ``u`` for given parameters.

        Raises:
            ValueError: If their number does not fit.

        References:
            [EQ-TEN-PAR-002].

        """
        shape = self.coefficients.shape
        values = _polynomials(parameters, self.system.ranges, shape[1:])
        n = shape[0]
        scaled = [
            self.coefficients.contracted([[float(i == k) for k in range(n)], *values])
            for i in range(n)
        ]
        inverse = self._scaled.inverse
        return tuple(
            math.fsum(inverse[i][j] * scaled[i] for i in range(j, n)) for j in range(n)
        )

    @_equation("EQ-TEN-PAR-003")
    def quantity(self, weights: Sequence[float]) -> SystemQuantity:
        """Return ``c' u`` as a function of the parameters.

        The error in the mean square is that of the solution. For the mean value a
        second equation is solved, with ``c`` as its right side; it says how the
        residual changes the mean value, so that only a product of two errors is left.
        If ``c`` is the right side itself, no second equation is needed.

        Args:
            weights: ``c``.

        Returns:
            The quantity with its errors.

        Raises:
            ValueError: If the length does not fit.

        Equation:
            [EQ-TEN-PAR-003].

        References:
            [EQ-TEN-PAR-003].

        """
        c = tuple(map(float, weights))
        if len(c) != len(self.system.right):
            raise ValueError("weights need the length of the right side")
        side = self._scaled.moved(c)
        first, second, *rest = self.coefficients.cores
        row = [
            math.fsum(w * block[0][b] for w, block in zip(side, first, strict=True))
            for b in range(len(first[0][0]))
        ]
        core = [
            [
                [
                    math.fsum(v * line[b] for v, line in zip(row, block, strict=True))
                    for b in range(len(block[0]))
                ]
            ]
            for block in second
        ]
        found = TensorTrain([core, *rest])
        sizes = self.coefficients.shape[1:]
        matrix, right = self._scaled.discrete(sizes)
        own = c == self.system.right and not self.system.right_parts
        if own:
            other, left = self.coefficients, self.residual
        else:
            tolerance, max_rank, seed = self._settings
            other_side = self._scaled.constant(side, sizes)
            solved = solve_tensor_system(
                matrix, other_side, tolerance=tolerance, max_rank=max_rank, seed=seed
            )
            other = solved.solution
            left = math.hypot(solved.residual_norm, *self._scaled.beyond(other))
            left += _ROUNDING * other.norm
        units = [[float(k == 0) for k in range(n)] for n in sizes]
        correction = right.inner(other) - matrix.bilinear(other, self.coefficients)
        mean = found.contracted(units) + correction
        size = left * self.residual / self.lowest
        if own:
            # The error has a sign: the exact mean value is not smaller.
            size *= 0.5
            mean += size
        size += _ROUNDING * other.norm * self.coefficients.norm
        return SystemQuantity(
            coefficients=found,
            error=math.hypot(*side) * self.error,
            mean=mean,
            mean_error=size,
            ranges=self.system.ranges,
        )


@_equation("EQ-TEN-PAR-001")
@_equation("EQ-TEN-PAR-002")
@_source("REF-GHANEM-SPANOS-1991", where=None, relation="background")
@_source("REF-KHOROMSKIJ-SCHWAB-2011", where=None, relation="background")
def solve_parametric_system(
    system: ParametricSystem,
    *,
    tolerance: float = 1e-2,
    degree: int = 3,
    max_degree: int = 20,
    max_rank: int | None = None,
    seed: int = 0,
) -> ParametricSolution:
    """Solve a linear system for all parameters in their ranges.

    Args:
        system: The equation.
        tolerance: Largest bound of the error relative to the norm of the solution. It
            of the mean value of a quantity is about its square.
        degree: Degree of the polynomials in every parameter at first.
        max_degree: Largest degree.
        max_rank: Largest rank of the solution, or ``None``.
        seed: Seed of the first guess of the solver.

    Returns:
        The solution with its bounds. ``converged`` is false if a limit was reached.

    Raises:
        ValueError: If an option is out of range, or if the matrix is not positive
            definite for all parameters, or if this cannot be shown.

    Equation:
        [EQ-TEN-PAR-001], [EQ-TEN-PAR-002].

    References:
        [EQ-TEN-PAR-001], [EQ-TEN-PAR-002], [REF-GHANEM-SPANOS-1991],
        [REF-KHOROMSKIJ-SCHWAB-2011].

    """
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must be between zero and one")
    integer_at_least(degree, "degree")
    integer_at_least(max_degree, "max_degree", degree)
    scaled = _Scaled(system)
    sizes = [degree + 1] * len(system.ranges)
    start: TensorTrain | None = None
    inner = 0.3 * tolerance * scaled.lowest
    for _ in range(12 * max_degree):
        matrix, right = scaled.discrete(sizes)
        found = solve_tensor_system(
            matrix, right, tolerance=inner, start=start, max_rank=max_rank, seed=seed
        )
        solution = found.solution
        size = solution.norm
        beyond = scaled.beyond(solution)
        residual = math.hypot(found.residual_norm, *beyond) + _ROUNDING * size
        error = residual / scaled.lowest
        goal = tolerance * scaled.lowest * size
        reason = "the error is within the tolerance"
        if residual <= goal:
            break
        # Degrees first: more steps of the iteration cannot replace them.
        limit = 0.7 * goal / math.sqrt(len(sizes))
        raised = False
        for m, part in enumerate(beyond):
            if part > limit and sizes[m] <= max_degree:
                sizes[m] = min(
                    max_degree + 1, sizes[m] + (2 if part > 5 * limit else 1)
                )
                raised = True
        start = _lengthened(solution, sizes)
        if raised:
            continue
        if max(beyond) > limit:
            reason = "max_degree was reached"
            break
        if not found.converged:
            reason = f"the linear system was not solved: {found.reason}"
            break
        inner *= 0.5
    else:  # pragma: no cover - every pass raises a degree or halves a tolerance
        reason = "too many passes"
    relative = error / size if size else (0.0 if not error else math.inf)
    return ParametricSolution(
        system=system,
        coefficients=solution,
        error=error,
        relative_error=relative,
        lowest=scaled.lowest,
        residual=residual,
        degrees=tuple(n - 1 for n in solution.shape[1:]),
        converged=residual <= goal,
        reason=reason,
        _scaled=scaled,
        _settings=(inner, max_rank, seed),
    )


@_equation("EQ-TEN-PAR-002")
def _polynomials(
    parameters: Sequence[float],
    ranges: Sequence[tuple[float, float]],
    sizes: Sequence[int],
) -> list[list[float]]:
    """Return the values of the normalized Legendre polynomials.

    Raises:
        ValueError: If the number of parameters does not fit.

    References:
        [EQ-TEN-PAR-002]. ``(k + 1) P_(k+1) = (2 k + 1) y P_k - k P_(k-1)``.

    """
    if len(parameters) != len(ranges):
        raise ValueError("one value per parameter is needed")
    found = []
    for p, (low, high), size in zip(parameters, ranges, sizes, strict=True):
        y = (2.0 * p - low - high) / (high - low)
        values = [1.0, y]
        for k in range(1, size - 1):
            values.append(((2 * k + 1) * y * values[k] - k * values[k - 1]) / (k + 1))
        found.append([math.sqrt(2 * k + 1) * v for k, v in enumerate(values[:size])])
    return found


@_equation("EQ-TEN-PAR-002")
def _lengthened(train: TensorTrain, sizes: Sequence[int]) -> TensorTrain:
    """Return a train with zeros for polynomials of higher degree.

    References:
        [EQ-TEN-PAR-002]. No equation is evaluated.

    """
    cores: list[list[Sequence[Sequence[float]]]] = [list(train.cores[0])]
    for core, size in zip(train.cores[1:], sizes, strict=True):
        zero = [[0.0] * len(core[0][0]) for _ in core[0]]
        cores.append([*core, *(zero for _ in range(size - len(core)))])
    return TensorTrain(cores)


@_equation("EQ-TEN-PAR-002")
def _slope(k: int) -> float:
    """Return the entry between the degrees ``k - 1`` and ``k`` for a factor ``y``.

    References:
        [EQ-TEN-PAR-002]. ``y phi_(k-1) = b_k phi_k + b_(k-1) phi_(k-2)`` with
        ``b_k = k / sqrt(4 k^2 - 1)``.

    """
    return k / math.sqrt(4.0 * k * k - 1.0)


class _Scaled:
    """The system in variables in which the matrix for the middle ranges is one.

    Attributes:
        lowest: Proved lower bound of the scaled matrix for all parameters.
        inverse: The inverse of the Cholesky factor of the matrix in the middle.
        parts: The scaled matrices of the parameters, times half of their ranges.

    References:
        [EQ-TEN-PAR-001].

    """

    @_equation("EQ-TEN-PAR-001")
    def __init__(self, system: ParametricSystem) -> None:
        """Scale the system and bound the matrix from below.

        Raises:
            ValueError: If the matrix is not positive definite for all parameters, or if
                this cannot be shown.

        References:
            [EQ-TEN-PAR-001].

        """
        kernels = active_kernels()
        middles = [0.5 * (a + b) for a, b in system.ranges]
        halves = [0.5 * (b - a) for a, b in system.ranges]
        mean, right = system.at(middles)
        n = len(right)
        try:
            lower = cholesky(mean)
        except (ArithmeticError, ValueError) as error:
            raise ValueError(
                "the matrix for the middle of all ranges is not positive definite"
            ) from error
        inverse: list[list[float]] = []
        for i in range(n):
            row = [
                (
                    float(i == j)
                    - math.fsum(lower[i][k] * inverse[k][j] for k in range(j, i))
                )
                / lower[i][i]
                for j in range(i + 1)
            ]
            inverse.append(row + [0.0] * (n - i - 1))
        self.inverse = inverse
        self._kernels = kernels
        factor = kernels.matrix([v for row in inverse for v in row], n)
        self.parts: list[Block | None] = []
        for half, matrix in zip(halves, system.matrices[1:], strict=True):
            numbers = [v for row in matrix for v in row]
            if not any(numbers):
                self.parts.append(None)
                continue
            block = kernels.matrix(numbers, n)
            both = kernels.product(
                kernels.product(factor, block), kernels.turned(factor)
            )
            both = kernels.combined(both, 1.0, kernels.turned(both))
            self.parts.append(kernels.scaled(both, 0.5 * half))
        self.lowest = _lowest(system, middles, halves, inverse, kernels, factor)
        if not self.lowest > 0.0:
            raise ValueError(
                "the matrix is not positive definite for all parameters, or this "
                "cannot be shown"
            )
        self._right = self.moved(right)
        self._loads = [
            self.moved([half * v for v in part])
            for half, part in zip(halves, system.right_parts, strict=False)
        ]

    @_equation("EQ-TEN-PAR-001")
    def moved(self, vector: Sequence[float]) -> list[float]:
        """Return a vector times the inverse of the Cholesky factor.

        References:
            [EQ-TEN-PAR-001].

        """
        return [
            math.fsum(row[j] * vector[j] for j in range(i + 1))
            for i, row in enumerate(self.inverse)
        ]

    @_equation("EQ-TEN-PAR-002")
    def constant(self, side: Sequence[float], sizes: Sequence[int]) -> TensorTrain:
        """Return a right side that does not depend on the parameters.

        References:
            [EQ-TEN-PAR-002]. The first polynomial is one.

        """
        units = [[float(k == 0) for k in range(size)] for size in sizes]
        return TensorTrain.from_vectors([list(side), *units])

    @_equation("EQ-TEN-PAR-002")
    def discrete(self, sizes: Sequence[int]) -> tuple[TensorMatrix, TensorTrain]:
        """Return the matrix and the right side for the coefficients.

        Args:
            sizes: Number of polynomials for every parameter.

        References:
            [EQ-TEN-PAR-002]. The state between two cores says which parameter is still
            to come; the first state stands for none.

        """
        n = len(self._right)
        used = [m for m, part in enumerate(self.parts) if part is not None]
        numbers = [self._kernels.numbers(self.parts[m]) for m in used]
        cores = [
            [
                [[[float(i == j), *(v[i * n + j] for v in numbers)]] for j in range(n)]
                for i in range(n)
            ]
        ]
        for m, size in enumerate(sizes):
            before = [None, *(p for p in used if p >= m)]
            after = [None, *(p for p in used if p > m)]
            same = [[float(a == b) for b in after] for a in before]
            next_ = [
                [float(a == m and b is None and m in used) for b in after]
                for a in before
            ]
            nothing = [[0.0] * len(after) for _ in before]
            cores.append(
                [
                    [
                        same
                        if i == j
                        else [[_slope(max(i, j)) * v for v in row] for row in next_]
                        if abs(i - j) == 1
                        else nothing
                        for j in range(size)
                    ]
                    for i in range(size)
                ]
            )
        matrix = TensorMatrix(cores)
        if not any(any(load) for load in self._loads):
            return matrix, self.constant(self._right, sizes)
        used = [m for m, load in enumerate(self._loads) if any(load)]
        train: list[Core] = [
            [
                [[value, *(self._loads[m][i] for m in used)]]
                for i, value in enumerate(self._right)
            ]
        ]
        for m, size in enumerate(sizes):
            before = [None, *(p for p in used if p >= m)]
            after = [None, *(p for p in used if p > m)]
            same = [[float(a == b) for b in after] for a in before]
            # y is the second polynomial divided by the root of three.
            next_ = [
                [float(a == m and b is None) * 3.0**-0.5 for b in after] for a in before
            ]
            nothing = [[0.0] * len(after) for _ in before]
            train.append([same, next_, *(nothing for _ in range(size - 2))])
        return matrix, TensorTrain(train)

    @_equation("EQ-TEN-PAR-002")
    def beyond(self, solution: TensorTrain) -> list[float]:
        """Return the parts of the residual whose degree is too high for the basis.

        Every parameter has one. They are orthogonal to each other and to the residual
        of the linear system, since each has a degree that nothing else has.

        References:
            [EQ-TEN-PAR-002]. ``b_n |A_m U_(n-1)|`` with the coefficients of the highest
            degree ``n - 1`` in the parameter ``m``.

        """
        kernels = self._kernels
        n = solution.shape[0]
        slices = [
            [
                kernels.matrix([v for row in block for v in row], len(block))
                for block in c
            ]
            for c in solution.cores[1:]
        ]
        # Products of all cores behind an index with themselves.
        behind = [kernels.matrix([1.0], 1)]
        for core in reversed(slices):
            total: Block | None = None
            for block in core:
                part = kernels.product(
                    kernels.product(block, behind[-1]), kernels.turned(block)
                )
                total = part if total is None else kernels.combined(total, 1.0, part)
            behind.append(total)
        behind.reverse()
        first = kernels.matrix([v for block in solution.cores[0] for v in block[0]], n)
        found = []
        for m, matrix in enumerate(self.parts):
            if matrix is None:
                found.append(0.0)
                continue
            moved = kernels.product(matrix, first)
            state = kernels.product(kernels.turned(moved), moved)
            for k in range(m + 1):
                blocks = slices[k] if k < m else slices[k][-1:]
                total = None
                for block in blocks:
                    part = kernels.product(
                        kernels.product(kernels.turned(block), state), block
                    )
                    total = (
                        part if total is None else kernels.combined(total, 1.0, part)
                    )
                state = total
            square = kernels.inner(state, behind[m + 1])
            found.append(_slope(len(slices[m])) * math.sqrt(max(0.0, square)))
        return found


@_equation("EQ-TEN-PAR-001")
def _lowest(
    system: ParametricSystem,
    middles: Sequence[float],
    halves: Sequence[float],
    inverse: Sequence[Sequence[float]],
    kernels: Kernels,
    factor: Block,
) -> float:
    """Return a proved lower bound of the scaled matrix over all parameters.

    Args:
        system: The equation.
        middles: Middle of every range.
        halves: Half of the length of every range.
        inverse: Inverse of the Cholesky factor ``W``, or any other matrix.
        kernels: The kernels in use.
        factor: The same matrix as a block.

    References:
        [EQ-TEN-PAR-001]. ``y_m A_m >= -H_m`` for ``|y_m| <= 1`` if ``H_m - A_m`` and
        ``H_m + A_m`` are not negative. For a matrix without negative eigenvalues
        ``H_m`` is the matrix itself. All rounding errors are included.

    """
    n = len(system.right)
    rows = [list(row) for row in system.matrices[0]]
    # Sums of the absolute values of all terms, for the rounding errors.
    spread = math.hypot(*(v for row in rows for v in row))
    doubt = 0.0
    for middle, half, matrix in zip(middles, halves, system.matrices[1:], strict=True):
        places = [i for i, row in enumerate(matrix) if any(row)]
        if not places:
            continue
        block = [[matrix[i][j] for j in places] for i in places]
        size = math.hypot(*(v for row in block for v in row))
        negative = -smallest_eigenvalue_bound(block)
        if negative <= 1e-10 * size:
            above, missing = block, 2.0 * max(0.0, negative)
        else:
            above, missing = _absolute(block, kernels)
        extent = math.hypot(*(abs(v) for row in above for v in row))
        spread += (abs(middle) + half) * (size + extent)
        for a, i in enumerate(places):
            for b, j in enumerate(places):
                rows[i][j] += middle * matrix[i][j] - half * above[a][b]
        columns = math.fsum(row[j] ** 2 for row in inverse for j in places)
        doubt += half * missing * columns
    # The sum has at most 3 d + 3 operations per entry, the product 2 n + 2.
    size = math.fsum(v * v for row in inverse for v in row)
    corner = kernels.matrix([v for row in rows for v in row], n)
    doubt += (3 * len(halves) + 8) * _UNIT * spread * size
    doubt += (2 * n + 8) * _UNIT * size * kernels.norm(corner)
    scaled = kernels.product(kernels.product(factor, corner), kernels.turned(factor))
    numbers = kernels.numbers(scaled)
    table = [
        [0.5 * (numbers[i * n + j] + numbers[j * n + i]) for j in range(n)]
        for i in range(n)
    ]
    return smallest_eigenvalue_bound(table) - 1.01 * doubt


@_equation("EQ-TEN-PAR-001")
def _absolute(
    block: Sequence[Sequence[float]], kernels: Kernels
) -> tuple[list[list[float]], float]:
    """Return a matrix above ``A`` and ``-A``, and how far this may fail.

    References:
        [EQ-TEN-PAR-001]. The eigenvalues are replaced by their absolute values; the two
        differences are bounded afterwards.

    """
    n = len(block)
    values, vectors = kernels.eigh(kernels.matrix([v for row in block for v in row], n))
    whole = kernels.product(
        kernels.times_columns(vectors, [abs(v) for v in values]),
        kernels.turned(vectors),
    )
    numbers = kernels.numbers(whole)
    above = [
        [0.5 * (numbers[i * n + j] + numbers[j * n + i]) for j in range(n)]
        for i in range(n)
    ]
    missing = 0.0
    for sign in (1.0, -1.0):
        table = [
            [Interval(h) + sign * a for h, a in zip(high, row, strict=True)]
            for high, row in zip(above, block, strict=True)
        ]
        missing = max(missing, -smallest_eigenvalue_bound(table))
    return above, missing
