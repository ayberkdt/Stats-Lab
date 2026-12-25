"""Integral equations for kernels that are known at points, with estimated errors.

References:
    [REF-NYSTROM-1930], [REF-ATKINSON-1997], [REF-BORNEMANN-2010].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    finite_real,
    integer_at_least,
    interval_ends,
    largest_error,
)
from uncertis.numerics.linalg import lu_solve, symmetric_eigen
from uncertis.numerics.quadrature.gauss import power_gauss_rule

Kernel = Callable[[float, float], float]
Function = Callable[[float], float]
Rows = list[list[float]]


@dataclass(frozen=True)
class SampledSolution:
    """The solution of an integral equation, a function of one number.

    Args:
        interval: Where the function is defined.
        error: Estimate of the largest error, from two resolutions.

    References:
        [EQ-INTEQ-NYS-001]. No other equation is evaluated.

    """

    interval: tuple[float, float]
    error: float
    _value: Function = field(repr=False, compare=False)

    @_equation("EQ-INTEQ-NYS-001")
    def __call__(self, x: float) -> float:
        """Return the value at a point.

        Raises:
            ValueError: If the point is outside of the interval.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        a, b = self.interval
        if not a <= x <= b:
            raise ValueError("the point must lie in the interval of the equation")
        return self._value(float(x))


class SampledKernel:
    """A kernel ``K(x, t)`` on a square, given as a function of two numbers.

    Args:
        kernel: The function ``K``.
        interval: Two numbers; ``x`` and ``t`` lie between them.
        nodes: Number of functions or points. The error is estimated with two thirds of
            them.
        split: Whether the kernel has a kink where ``x = t``, as ``exp(-|x - t|)`` or
            ``min(x, t)``. Integrals are then taken on both sides.

    Raises:
        ValueError: If a setting is out of range or the kernel is not finite.

    References:
        [EQ-INTEQ-NYS-001], [REF-NYSTROM-1930], [REF-ATKINSON-1997]. No other equation
        is evaluated.

    """

    @_equation("EQ-INTEQ-NYS-001")
    def __init__(
        self,
        kernel: Kernel,
        interval: tuple[float, float],
        *,
        nodes: int = 48,
        split: bool = False,
    ) -> None:
        """Evaluate the kernel at two resolutions.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        a, b = interval_ends(interval, "interval")
        if not 6 <= integer_at_least(nodes, "nodes") <= 200:
            raise ValueError("nodes must be between 6 and 200")
        self.interval, self.split, self._kernel = (a, b), bool(split), kernel
        make: type[_Smooth] | type[_Split] = _Split if split else _Smooth
        self._fine: _Smooth | _Split = make(kernel, a, b, nodes)
        self._coarse = make(kernel, a, b, (2 * nodes) // 3)

    @_equation("EQ-INTEQ-NYS-001")
    def solve(self, right: Function, *, factor: float = 1.0) -> SampledSolution:
        """Solve ``u(x) = f(x) + c integral K(x, t) u(t) dt`` over the interval.

        Args:
            right: The function ``f``.
            factor: The number ``c``.

        Raises:
            ArithmeticError: If ``1/c`` is an eigenvalue of the kernel.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        c = finite_real(factor, "factor")
        a, b = self.interval
        right_values(right, self._fine.nodes)
        try:
            fine = self._fine.solution(right, c)
            coarse = self._coarse.solution(right, c)
        except ValueError:
            raise ArithmeticError(
                "the equation has no unique solution; the factor belongs to an "
                "eigenvalue"
            ) from None
        places = [a + (b - a) * (k + 0.31) / 23 for k in range(23)]
        error = largest_error(fine(x) - coarse(x) for x in [a, *places[:-1], b])
        return SampledSolution(self.interval, error, fine)

    @_equation("EQ-INTEQ-NYS-001")
    @_source("REF-BORNEMANN-2010", where=None, relation="background")
    def determinant(self, factor: complex = 1.0) -> tuple[complex, float]:
        """Return the determinant of Fredholm of ``1 - c K`` and its estimated error.

        For a kernel with a kink the parts beyond the resolution enter through the
        integrals of ``K(x, x)`` and ``K(x, t) K(t, x)``.

        References:
            [EQ-INTEQ-NYS-001], [REF-BORNEMANN-2010]. No other equation is evaluated.

        """
        c = complex(factor)
        fine, coarse = self._fine.determinant(c), self._coarse.determinant(c)
        return fine, abs(fine - coarse)

    @_equation("EQ-INTEQ-NYS-001")
    def eigenvalues(self, count: int | None = None) -> tuple[tuple[float, float], ...]:
        """Return the eigenvalues of a symmetric kernel by size, with estimated errors.

        Raises:
            ValueError: If the kernel is not symmetric.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        fine, coarse = self._fine.eigenvalues(), self._coarse.eigenvalues()
        n = len(coarse) // 2 if count is None else integer_at_least(count, "count")
        if n > len(coarse):
            raise ValueError("more eigenvalues need more nodes")
        return tuple((x, abs(x - y)) for x, y in zip(fine[:n], coarse[:n], strict=True))

    @_equation("EQ-INTEQ-NYS-001")
    def traces(self) -> tuple[float, float]:
        """Return the integrals of ``K(x, x)`` and of ``K(x, t) K(t, x)``.

        They are the sums of the eigenvalues and of their squares.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        return self._fine.traces


class _Smooth:
    """Values of a smooth kernel at Gauss nodes.

    References:
        [EQ-INTEQ-NYS-001]. No other equation is evaluated.

    """

    @_equation("EQ-INTEQ-NYS-001")
    def __init__(self, kernel: Kernel, a: float, b: float, count: int) -> None:
        """Evaluate the kernel.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        nodes, weights = power_gauss_rule(count)
        self.kernel, self.size = kernel, count
        self.nodes = [a + (b - a) * x for x in nodes]
        self.weights = [(b - a) * w for w in weights]
        self.values = _finite(
            [[float(kernel(x, t)) for t in self.nodes] for x in self.nodes]
        )
        roots = [math.sqrt(w) for w in self.weights]
        self.rows = [
            [p * v * q for v, q in zip(row, roots, strict=True)]
            for p, row in zip(roots, self.values, strict=True)
        ]
        self.traces: tuple[float, float] = (
            math.fsum(self.rows[k][k] for k in range(count)),
            math.fsum(
                v * self.rows[j][i]
                for i, row in enumerate(self.rows)
                for j, v in enumerate(row)
            ),
        )

    @_equation("EQ-INTEQ-NYS-001")
    def solution(self, right: Function, c: float) -> Function:
        """Return the solution, continued from the nodes with the equation itself.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        matrix = tuple(
            tuple(
                float(i == j) - c * w * v
                for j, (v, w) in enumerate(zip(row, self.weights, strict=True))
            )
            for i, row in enumerate(self.values)
        )
        found = lu_solve(matrix, tuple(right_values(right, self.nodes)))
        loads = [c * w * u for w, u in zip(self.weights, found, strict=True)]
        kernel, nodes = self.kernel, self.nodes

        @_equation("EQ-INTEQ-NYS-001")
        def value(x: float) -> float:
            """Return ``f(x)`` and the integral with the values at the nodes.

            References:
                [EQ-INTEQ-NYS-001]. No other equation is evaluated.

            """
            return right(x) + math.fsum(
                p * kernel(x, t) for p, t in zip(loads, nodes, strict=True)
            )

        return value

    @_equation("EQ-INTEQ-NYS-001")
    def determinant(self, c: complex) -> complex:
        """Return the determinant of ``1 - c A``.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        return cmath.exp(log_determinant(self.rows, c))

    @_equation("EQ-INTEQ-NYS-001")
    def eigenvalues(self) -> list[float]:
        """Return the eigenvalues, largest modulus first.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        return _ordered(self.rows)


class _Split:
    """A kernel with a kink in the space of polynomials, by integrals on both sides.

    References:
        [EQ-INTEQ-NYS-001]. No other equation is evaluated.

    """

    @_equation("EQ-INTEQ-NYS-001")
    def __init__(self, kernel: Kernel, a: float, b: float, count: int) -> None:
        """Compute the matrix for the polynomials of Legendre with the norm one.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        self.kernel, self.a, self.b, self.size = kernel, a, b, count
        self.inner = power_gauss_rule(count + 4)
        nodes, weights = power_gauss_rule(2 * count)
        self.nodes = [a + (b - a) * x for x in nodes]
        self.weights = [(b - a) * w for w in weights]
        heights = [self.polynomials(x) for x in self.nodes]
        images, squares = [], []
        for x in self.nodes:
            image, square = self.integrated(x)
            images.append(image)
            squares.append(square)
        self.rows = [
            [
                math.fsum(
                    w * p[i] * q[j]
                    for w, p, q in zip(self.weights, heights, images, strict=True)
                )
                for j in range(count)
            ]
            for i in range(count)
        ]
        _finite(self.rows)
        self.traces: tuple[float, float] = (
            math.fsum(
                w * kernel(x, x) for w, x in zip(self.weights, self.nodes, strict=True)
            ),
            math.fsum(w * v for w, v in zip(self.weights, squares, strict=True)),
        )

    @_equation("EQ-INTEQ-NYS-001")
    def polynomials(self, x: float) -> list[float]:
        """Return the polynomials of Legendre with the norm one on the interval.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        z = (2.0 * x - self.a - self.b) / (self.b - self.a)
        p, q, found = 1.0, 0.0, []
        scale = 1.0 / (self.b - self.a)
        for j in range(self.size):
            found.append(math.sqrt((2 * j + 1) * scale) * p)
            p, q = ((2 * j + 1) * z * p - j * q) / (j + 1), p
        return found

    @_equation("EQ-INTEQ-NYS-001")
    def parts(self, x: float) -> list[tuple[float, float]]:
        """Return nodes and weights on both sides of a point.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        found = []
        for low, high in ((self.a, x), (x, self.b)):
            if high > low:
                found += [
                    (low + (high - low) * r, (high - low) * w)
                    for r, w in zip(*self.inner, strict=True)
                ]
        return found

    @_equation("EQ-INTEQ-NYS-001")
    def integrated(self, x: float) -> tuple[list[float], float]:
        """Return the integrals of the kernel times each polynomial, and of its square.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        total, square = [0.0] * self.size, 0.0
        for t, w in self.parts(x):
            v = float(self.kernel(x, t))
            share = w * v
            total = [
                s + share * p for s, p in zip(total, self.polynomials(t), strict=True)
            ]
            square += share * float(self.kernel(t, x))
        return total, square

    @_equation("EQ-INTEQ-NYS-001")
    def solution(self, right: Function, c: float) -> Function:
        """Return the solution, continued from the polynomial with the equation.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        load = [0.0] * self.size
        values = right_values(right, self.nodes)
        for x, w, v in zip(self.nodes, self.weights, values, strict=True):
            share = w * v
            load = [
                s + share * p for s, p in zip(load, self.polynomials(x), strict=True)
            ]
        matrix = tuple(
            tuple(float(i == j) - c * v for j, v in enumerate(row))
            for i, row in enumerate(self.rows)
        )
        found = lu_solve(matrix, tuple(load))

        @_equation("EQ-INTEQ-NYS-001")
        def value(x: float) -> float:
            """Return ``f(x)`` and the integral of the kernel with the polynomial.

            References:
                [EQ-INTEQ-NYS-001]. No other equation is evaluated.

            """
            return right(x) + c * math.fsum(
                w * self.kernel(x, t) * sum(map(mul, found, self.polynomials(t)))
                for t, w in self.parts(x)
            )

        return value

    @_equation("EQ-INTEQ-NYS-001")
    def determinant(self, c: complex) -> complex:
        """Return the determinant with the first two traces of what is left out.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        first = math.fsum(self.rows[k][k] for k in range(self.size))
        second = math.fsum(
            v * self.rows[j][i]
            for i, row in enumerate(self.rows)
            for j, v in enumerate(row)
        )
        rest = -c * (self.traces[0] - first) - 0.5 * c * c * (self.traces[1] - second)
        return cmath.exp(log_determinant(self.rows, c) + rest)

    @_equation("EQ-INTEQ-NYS-001")
    def eigenvalues(self) -> list[float]:
        """Return the eigenvalues, largest modulus first.

        References:
            [EQ-INTEQ-NYS-001]. No other equation is evaluated.

        """
        return _ordered(self.rows)


@_equation("EQ-INTEQ-NYS-001")
@_source("REF-BORNEMANN-2010", where=None, relation="background")
def log_determinant(rows: Sequence[Sequence[float]], c: complex) -> complex:
    """Return a logarithm of the determinant of ``1 - c A``.

    Raises:
        ArithmeticError: If the matrix is singular.

    References:
        [EQ-INTEQ-NYS-001], [REF-BORNEMANN-2010]. No other equation is evaluated.

    """
    n = len(rows)
    factor: complex | float = c.real if not c.imag else c
    work = [
        [(1.0 if i == j else 0.0) - factor * v for j, v in enumerate(row)]
        for i, row in enumerate(rows)
    ]
    total = 0.0j
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(work[i][k]))
        if pivot != k:
            work[k], work[pivot] = work[pivot], work[k]
            total += 1j * math.pi
        line = work[k]
        if line[k] == 0.0:
            raise ArithmeticError("the determinant is zero")
        total += cmath.log(line[k])
        tail = line[k + 1 :]
        for i in range(k + 1, n):
            row = work[i]
            share = row[k] / line[k]
            if share:
                row[k + 1 :] = [
                    x - share * y for x, y in zip(row[k + 1 :], tail, strict=True)
                ]
    return total


@_equation("EQ-INTEQ-NYS-001")
def right_values(right: Function, nodes: Sequence[float]) -> list[float]:
    """Return the values of the right-hand side and refuse those that are not finite.

    References:
        [EQ-INTEQ-NYS-001]. No other equation is evaluated.

    """
    found = [float(right(x)) for x in nodes]
    finite_entries(found, "the right-hand side")
    return found


@_equation("EQ-INTEQ-NYS-001")
def _finite(rows: Rows) -> Rows:
    """Refuse kernels that are not finite.

    References:
        [EQ-INTEQ-NYS-001]. No other equation is evaluated.

    """
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError("the kernel must be finite")
    return rows


@_equation("EQ-INTEQ-NYS-001")
def _ordered(rows: Rows) -> list[float]:
    """Return the eigenvalues of a symmetric matrix, largest modulus first.

    References:
        [EQ-INTEQ-NYS-001]. No other equation is evaluated.

    """
    n = len(rows)
    top = max(abs(v) for row in rows for v in row)
    if any(
        abs(rows[i][j] - rows[j][i]) > 1e-9 * top for i in range(n) for j in range(i)
    ):
        raise ValueError("the kernel must be symmetric")
    even = tuple(
        tuple(0.5 * (rows[i][j] + rows[j][i]) for j in range(n)) for i in range(n)
    )
    return sorted(symmetric_eigen(even)[0], key=lambda v: -abs(v))
