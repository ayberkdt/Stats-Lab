"""Proved error bounds for trains, with every rounding error included.

The other modules of this package report errors that hold up to the rounding of
floating-point arithmetic. The functions here leave nothing out. The numbers in the
cores are binary fractions; scalar products of trains are sums of products of them and
are computed exactly, with integers of any length. Only the final square root is
rounded, upwards ([EQ-TEN-CERT-001]).

Together with a proved lower bound of the smallest singular value this gives a proved
bound of the error of a solution, whatever method has found it ([EQ-TEN-CERT-002]).

Main entry points:
    ``certify_distance``: a bound of the distance of two trains.
    ``certify_residual``: a bound of ``|b - A x|``.
    ``certify_solution``: a bound of ``|x - A^(-1) b|``.
    ``certify_kronecker_solution``: the same for a Kronecker sum of symmetric
        matrices, whose smallest eigenvalue is bounded too.

Assumptions:
    The trains are taken as they are given: the bound refers to the numbers in their
    cores, not to the function or the equation that they stand for.

Common pitfalls:
    - The work grows with the third power of the ranks, and exact products are a
      hundred times slower than floating-point ones. Ranks up to a few dozen are
      practical.

References:
    [EQ-TEN-CERT-001], [EQ-TEN-CERT-002], [REF-RUMP-2010].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis.core._checks import positive_real
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.train import TensorTrain
from uncertis.numerics.verified import smallest_eigenvalue_bound

__all__ = [
    "CertifiedError",
    "certify_distance",
    "certify_kronecker_solution",
    "certify_residual",
    "certify_solution",
]

Rows = Sequence[Sequence[float]]
IntegerRows = list[list[int]]


class _Exact:
    """A train whose cores hold integers, times a power of two.

    References:
        [EQ-TEN-CERT-001].

    """

    __slots__ = ("cores", "exponent")

    @_equation("EQ-TEN-CERT-001")
    def __init__(self, cores: list[list[IntegerRows]], exponent: int) -> None:
        """Store the parts.

        References:
            [EQ-TEN-CERT-001]. No equation is evaluated.

        """
        self.cores = cores
        self.exponent = exponent

    @classmethod
    @_equation("EQ-TEN-CERT-001")
    def of(cls, train: TensorTrain) -> _Exact:
        """Return the exact form of a train.

        Raises:
            ValueError: If a number is not finite.

        References:
            [EQ-TEN-CERT-001]. Every float is an integer times a power of two.

        """
        cores, total = [], 0
        for core in train.cores:
            numbers, exponent = _integers([v for m in core for row in m for v in row])
            total += exponent
            rows, columns = len(core[0]), len(core[0][0])
            step = rows * columns
            cores.append(
                [
                    [
                        numbers[k * step + a * columns : k * step + (a + 1) * columns]
                        for a in range(rows)
                    ]
                    for k in range(len(core))
                ]
            )
        return cls(cores, total)

    @_equation("EQ-TEN-CERT-001")
    @_equation("EQ-TEN-TT-001")
    def inner(self, other: _Exact) -> tuple[int, int]:
        """Return the scalar product as an integer and a power of two.

        References:
            [EQ-TEN-CERT-001], [EQ-TEN-TT-001]. All products are exact.

        """
        state: IntegerRows = [[1]]
        for first, second in zip(self.cores, other.cores, strict=True):
            rows, columns = len(first[0][0]), len(second[0][0])
            total = [[0] * columns for _ in range(rows)]
            for a, b in zip(first, second, strict=True):
                part = _product(state, b)
                for old, line in zip(a, part, strict=True):
                    for i, v in enumerate(old):
                        if v:
                            target = total[i]
                            for j, w in enumerate(line):
                                target[j] += v * w
            state = total
        return state[0][0], self.exponent + other.exponent


@_equation("EQ-TEN-CERT-001")
def _integers(numbers: Sequence[float]) -> tuple[list[int], int]:
    """Return integers and a power of two with the same values.

    Raises:
        ValueError: If a number is not finite.

    References:
        [EQ-TEN-CERT-001].

    """
    parts = []
    lowest = 0
    for v in numbers:
        if not math.isfinite(v):
            raise ValueError("a certificate needs finite numbers")
        top, bottom = v.as_integer_ratio()
        # The denominator is a power of two; whole numbers may end in zeros.
        parts.append((top, 1 - bottom.bit_length()))
        lowest = min(lowest, parts[-1][1])
    return [top << (shift - lowest) for top, shift in parts], lowest


@_equation("EQ-TEN-CERT-001")
def _product(a: IntegerRows, b: IntegerRows) -> IntegerRows:
    """Return the exact product of two matrices.

    References:
        [EQ-TEN-CERT-001]. No equation of its own is evaluated.

    """
    columns = len(b[0])
    found = []
    for row in a:
        line = [0] * columns
        for v, other in zip(row, b, strict=True):
            if v:
                for j, w in enumerate(other):
                    line[j] += v * w
        found.append(line)
    return found


@_equation("EQ-TEN-CERT-001")
@_equation("EQ-TEN-MPO-001")
def _image(matrix: TensorMatrix, x: _Exact) -> _Exact:
    """Return the exact product of a matrix and a train.

    References:
        [EQ-TEN-CERT-001], [EQ-TEN-MPO-001].

    """
    entries = _Exact.of(matrix.as_train())
    cores = []
    for core, own, columns in zip(
        entries.cores, x.cores, matrix.column_shape, strict=True
    ):
        rows, before, after = len(core) // columns, len(core[0]), len(core[0][0])
        small, behind = len(own[0]), len(own[0][0])
        fresh = []
        for i in range(rows):
            block = [[0] * (after * behind) for _ in range(before * small)]
            for j in range(columns):
                m, u = core[i * columns + j], own[j]
                for a in range(before):
                    for b in range(after):
                        v = m[a][b]
                        if not v:
                            continue
                        for c, row in enumerate(u):
                            line = block[a * small + c]
                            for e, w in enumerate(row, b * behind):
                                line[e] += v * w
            fresh.append(block)
        cores.append(fresh)
    return _Exact(cores, entries.exponent + x.exponent)


@_equation("EQ-TEN-CERT-001")
def _distance_squared(a: _Exact, b: _Exact) -> tuple[int, int]:
    """Return ``|a - b|^2`` as an integer and a power of two.

    References:
        [EQ-TEN-CERT-001]. ``<a, a> - 2 <a, b> + <b, b>`` without cancellation.

    """
    parts = [a.inner(a), a.inner(b), b.inner(b)]
    lowest = min(exponent for _, exponent in parts)
    first, mixed, last = (n << (exponent - lowest) for n, exponent in parts)
    return first - 2 * mixed + last, lowest


@_equation("EQ-TEN-CERT-001")
def _root(n: int, exponent: int, up: bool) -> float:
    """Return a float on one side of ``sqrt(n 2^exponent)``.

    Raises:
        OverflowError: If the root is too large for a float.

    References:
        [EQ-TEN-CERT-001]. The integer root is rounded outwards.

    """
    if n == 0:
        return 0.0
    shift = max(0, 130 - n.bit_length())
    if (exponent - shift) % 2:
        shift += 1
    n, exponent = n << shift, exponent - shift
    root = math.isqrt(n)
    if up and root * root < n:
        root += 1
    extra = max(0, root.bit_length() - 53)
    root = -((-root) >> extra) if up else root >> extra
    value = math.ldexp(root, extra + exponent // 2)
    # Below the normal numbers the last step can round.
    if value < 1e-300:
        value = math.nextafter(value, math.inf if up else 0.0)
    return value


@_equation("EQ-TEN-CERT-001")
def certify_distance(first: TensorTrain, second: TensorTrain) -> float:
    """Return a proved bound of the Frobenius norm of a difference.

    Args:
        first: A train, for example the given one.
        second: Another one, for example its truncation.

    Returns:
        The smallest float above the root of the exact sum of squares, up to the last
        digit.

    Raises:
        ValueError: If the shapes differ or a number is not finite.

    Equation:
        [EQ-TEN-CERT-001].

    References:
        [EQ-TEN-CERT-001].

    """
    if first.shape != second.shape:
        raise ValueError("the tables have different shapes")
    return _root(*_distance_squared(_Exact.of(first), _Exact.of(second)), True)


@_equation("EQ-TEN-CERT-001")
def certify_residual(
    matrix: TensorMatrix, solution: TensorTrain, right: TensorTrain
) -> float:
    """Return a proved bound of ``|b - A x|``.

    Args:
        matrix: ``A``.
        solution: ``x``.
        right: ``b``.

    Returns:
        The bound, tight up to the last digit.

    Raises:
        ValueError: If the shapes do not fit or a number is not finite.

    Equation:
        [EQ-TEN-CERT-001].

    References:
        [EQ-TEN-CERT-001].

    """
    if solution.shape != matrix.column_shape or right.shape != matrix.row_shape:
        raise ValueError("the shapes of matrix, solution and right side do not fit")
    image = _image(matrix, _Exact.of(solution))
    return _root(*_distance_squared(_Exact.of(right), image), True)


@dataclass(frozen=True, slots=True)
class CertifiedError:
    """A proved bound of the error of a solution.

    Attributes:
        absolute: Bound of ``|x - A^(-1) b|`` in the Euclidean norm.
        relative: The same relative to the norm of the exact solution. Infinite if the
            bound is as large as the solution.
        residual: Bound of ``|b - A x|``.
        smallest: The lower bound of the smallest singular value of ``A``.

    References:
        [EQ-TEN-CERT-002].

    """

    absolute: float
    relative: float
    residual: float
    smallest: float


@_equation("EQ-TEN-CERT-002")
def certify_solution(
    matrix: TensorMatrix, solution: TensorTrain, right: TensorTrain, smallest: float
) -> CertifiedError:
    """Return a proved bound of the error of a solution of ``A x = b``.

    Args:
        matrix: ``A``.
        solution: The approximate solution, from any method.
        right: ``b``.
        smallest: A number that is proved to be at most the smallest singular value of
            ``A``. The certificate is as good as this proof.

    Returns:
        The bounds.

    Raises:
        ValueError: If ``smallest`` is not positive or the shapes do not fit.

    Equation:
        [EQ-TEN-CERT-002].

    References:
        [EQ-TEN-CERT-002].

    """
    positive_real(smallest, "smallest")
    if not smallest > 0.0:
        raise ValueError("the smallest singular value must be positive")
    residual = certify_residual(matrix, solution, right)
    absolute = math.nextafter(residual / smallest, math.inf)
    exact = _Exact.of(solution)
    size = _root(*exact.inner(exact), False)
    # |A^(-1) b| >= |x| - |x - A^(-1) b|
    rest = math.nextafter(size - absolute, -math.inf)
    relative = math.nextafter(absolute / rest, math.inf) if rest > 0.0 else math.inf
    return CertifiedError(absolute, relative, residual, smallest)


@_equation("EQ-TEN-CERT-002")
@_equation("EQ-VER-LIN-002")
def certify_kronecker_solution(
    matrices: Sequence[Rows], solution: TensorTrain, right: TensorTrain
) -> CertifiedError:
    """Return a proved bound of the error for a Kronecker sum.

    The matrix is ``A_1 x 1 x ... + 1 x A_2 x ... + ...``. Its smallest eigenvalue is
    the sum of the smallest ones of the parts, and these have proved bounds.

    Args:
        matrices: The symmetric parts.
        solution: The approximate solution, from any method.
        right: The right-hand side.

    Returns:
        The bounds.

    Raises:
        ValueError: If a part is not symmetric, or if the sum cannot be shown to be
            positive definite.

    Equation:
        [EQ-TEN-CERT-002].

    References:
        [EQ-TEN-CERT-002], [EQ-VER-LIN-002].

    """
    smallest = 0.0
    for a in matrices:
        if any(a[i][j] != a[j][i] for i in range(len(a)) for j in range(i)):
            raise ValueError("the parts must be exactly symmetric")
        smallest = math.nextafter(smallest + smallest_eigenvalue_bound(a), -math.inf)
    if not smallest > 0.0:
        raise ValueError("the sum could not be shown to be positive definite")
    return certify_solution(
        TensorMatrix.kronecker_sum(matrices), solution, right, smallest
    )
