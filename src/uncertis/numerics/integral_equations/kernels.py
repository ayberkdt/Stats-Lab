"""Integral equations with smooth kernels, solved with a proved error.

A smooth kernel ``K(x, t)`` on a square is a short sum of products ``a_k(x) b_k(t)`` up
to a small rest. With the sum in place of the kernel an integral equation is a small
linear system. Intervals carry all rounding errors, and the rest is bounded too.

References:
    [REF-ATKINSON-1997], [REF-KRESS-2014], [REF-RUMP-2010].

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real
from uncertis.numerics import admath
from uncertis.numerics.integral_equations import _series as s
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.numerics.tensor import train_model
from uncertis.numerics.verified import (
    Interval,
    VerificationError,
    verified_inverse,
    verified_solve,
)

Kernel = Callable[[Any, Any], Any]
Function = Callable[[Any], Any]


@dataclass(frozen=True)
class EnclosedSolution:
    """A function on an interval, a polynomial up to a proved error.

    Args:
        interval: Where the function is defined.
        error: Bound of the largest difference to the polynomial.

    References:
        [EQ-INTEQ-DEG-002]. No other equation is evaluated.

    """

    interval: tuple[float, float]
    error: float
    _series: tuple[Interval, ...] = field(repr=False)

    @_equation("EQ-INTEQ-DEG-002")
    def __call__(self, x: float) -> Interval:
        """Return an enclosure of the value at a point.

        Raises:
            ValueError: If the point is outside of the interval.

        References:
            [EQ-INTEQ-DEG-002]. No other equation is evaluated.

        """
        a, b = self.interval
        if not a <= x <= b:
            raise ValueError("the point must lie in the interval of the equation")
        place = (Interval(x) - a) / (Interval(b) - a) * 2.0 - 1.0
        place = place.intersection(Interval(-1.0, 1.0)) or Interval(-1.0, 1.0)
        return s.evaluated(self._series, place) + Interval(-self.error, self.error)

    @_equation("EQ-INTEQ-DEG-002")
    def integral(self) -> Interval:
        """Return an enclosure of the integral over the whole interval.

        References:
            [EQ-INTEQ-DEG-002]. No other equation is evaluated.

        """
        length = Interval(self.interval[1]) - self.interval[0]
        main = s.pairing(list(self._series), [Interval(1.0)]) * 0.5
        return length * (main + Interval(-self.error, self.error))


class SmoothKernel:
    """A kernel on a square as a short sum of products with a proved rest.

    Args:
        kernel: The function ``K(x, t)``, written with operators and ``admath``.
        interval: Two numbers; ``x`` and ``t`` lie between them.
        tolerance: What one operation of the kernel may drop, relative to its result.
        max_degree: Largest degree of the polynomials.

    Raises:
        ValueError: If the interval is empty or a setting is out of range.
        ArithmeticError: If the kernel cannot be bounded, for example for a quotient
            whose divisor may be zero.

    References:
        [EQ-INTEQ-DEG-001], [REF-ATKINSON-1997], [REF-KRESS-2014]. No other equation is
        evaluated.

    """

    @_equation("EQ-INTEQ-DEG-001")
    def __init__(
        self,
        kernel: Kernel,
        interval: tuple[float, float],
        *,
        tolerance: float = 1e-14,
        max_degree: int = 60,
    ) -> None:
        """Expand the kernel.

        References:
            [EQ-INTEQ-DEG-001]. No other equation is evaluated.

        """
        a, b = (
            finite_real(interval[0], "interval"),
            finite_real(interval[1], "interval"),
        )
        if not a < b:
            raise ValueError("interval must have two increasing ends")
        self.interval = (a, b)
        self._tolerance, self._max_degree = tolerance, max_degree
        model = train_model(
            lambda p: kernel(p[0], p[1]),
            [(a, b), (a, b)],
            tolerance=self._tolerance,
            max_degree=self._max_degree,
        )
        first, second = model.coefficients.cores
        self.rank = len(first[0][0])
        self.error = model.error.total
        self._left = [
            [Interval(face[0][k]) for face in first] for k in range(self.rank)
        ]
        self._right = [
            [Interval(face[k][0]) for face in second] for k in range(self.rank)
        ]
        self._half = (Interval(b) - a) * 0.5

    @_equation("EQ-INTEQ-DEG-001")
    @_equation("EQ-INTEQ-DEG-002")
    @_source("REF-KRESS-2014", where=None, relation="background")
    def solve(self, right: Function, *, factor: float = 1.0) -> EnclosedSolution:
        """Solve ``u(x) = f(x) + c integral K(x, t) u(t) dt`` over the interval.

        Args:
            right: The function ``f``, written with operators and ``admath``.
            factor: The number ``c``.

        Raises:
            ArithmeticError: If it cannot be proved that there is one solution, for
                example because ``1/c`` is an eigenvalue of the kernel.

        References:
            [EQ-INTEQ-DEG-001], [EQ-INTEQ-DEG-002], [REF-KRESS-2014]. No other equation
            is evaluated.

        """
        c = finite_real(factor, "factor")
        start, rest = self._expanded(right)
        matrix = self._matrix(c)
        goal = [self._half * s.pairing(b, start) for b in self._right]
        try:
            weights = list(verified_solve(matrix, goal))
        except VerificationError:
            raise ArithmeticError(_SINGULAR) from None
        series = start
        for left, w in zip(self._left, weights, strict=True):
            series = s.added(series, s.scaled(left, c * w))
        reach = self._reach(matrix, c)
        spread = abs(c) * (2.0 * self._half * self.error)
        total = Interval(rest) + spread * s.height(series)
        return EnclosedSolution(self.interval, (reach * total).hi, tuple(series))

    @_equation("EQ-INTEQ-DET-001")
    @_source("REF-BORNEMANN-2010", where=None, relation="background")
    def determinant(self, factor: float = 1.0) -> Interval:
        """Return the determinant of Fredholm of ``1 - c K``.

        It is zero exactly if ``1/c`` is an eigenvalue.

        Raises:
            ArithmeticError: If ``1/c`` is too close to an eigenvalue for a proof.

        References:
            [EQ-INTEQ-DET-001], [REF-BORNEMANN-2010]. No other equation is evaluated.

        """
        c = finite_real(factor, "factor")
        matrix = self._matrix(c)
        try:
            inverse = verified_inverse(matrix)
        except VerificationError:
            raise ArithmeticError(_SINGULAR) from None
        n = self.rank
        middle = [[v.midpoint for v in row] for row in matrix]
        main = Interval(1.0) * _exact_determinant(middle)
        gap = Interval(0.0)
        for row, line in zip(matrix, middle, strict=True):
            for v, m in zip(row, line, strict=True):
                gap = gap + (v - m).magnitude
        size = Interval(0.0)
        for entries in inverse:
            for v in entries:
                size = size + v.magnitude
        # The determinant of ``1 + E`` lies within ``(1 + |E|)^n - 1`` of one.
        relative = (1.0 + size * gap) ** n - 1.0
        # The part of the kernel outside of the sum, with the norms of Hilbert-Schmidt.
        length = 2.0 * self._half
        small = abs(c) * length * self.error
        resolvent = self._resolvent(inverse) * length
        moved = small * (1.0 + abs(c) * resolvent)
        if not moved.hi < 0.5:
            raise ArithmeticError(_SINGULAR)
        exponent = moved + moved * moved / (2.0 * (1.0 - moved))
        relative = (1.0 + relative) * _exp(exponent) - 1.0
        return main * (1.0 + Interval(-relative.hi, relative.hi))

    @_equation("EQ-INTEQ-EIG-001")
    @_source("REF-ATKINSON-1997", where=None, relation="background")
    def eigenvalues(self, count: int | None = None) -> tuple[Interval, ...]:
        """Return enclosures of the eigenvalues of a symmetric kernel, by size.

        For the covariance function of a process these are the variances of the terms of
        its expansion of Karhunen and Loeve.

        Raises:
            ValueError: If the kernel is not symmetric.

        References:
            [EQ-INTEQ-EIG-001], [REF-ATKINSON-1997]. No other equation is evaluated.

        """
        n = max(len(self._left[0]), len(self._right[0]))
        change = _to_legendre(n)
        # Coefficients in polynomials with the norm one on the interval.
        rows = [
            [
                self._half * _entry(self._left, self._right, change, i, j)
                for j in range(n)
            ]
            for i in range(n)
        ]
        lost = max(
            (rows[i][j] - rows[j][i]).magnitude for i in range(n) for j in range(n)
        )
        length = 2.0 * self._half
        room = (length * self.error).hi
        if lost > 4.0 * n * room + 1e-12 * max(v.magnitude for r in rows for v in r):
            raise ValueError("the kernel must be symmetric")
        middle = tuple(
            tuple(0.5 * (rows[i][j].midpoint + rows[j][i].midpoint) for j in range(n))
            for i in range(n)
        )
        values, vectors = symmetric_eigen(middle)
        blur = Interval(0.0)
        for i in range(n):
            for j in range(n):
                blur = (
                    blur
                    + (0.5 * (rows[i][j] + rows[j][i]) - middle[i][j]).magnitude ** 2
                )
        radius = _sqrt(blur) + _spectral_error(middle, values, vectors) + room
        found = sorted(values, reverse=True)[: n if count is None else count]
        return tuple(v + Interval(-radius.hi, radius.hi) for v in found)

    @_equation("EQ-INTEQ-DEG-001")
    def _expanded(self, right: Function) -> tuple[s.Series, float]:
        """Return the series of a function and the bound of its error.

        References:
            [EQ-INTEQ-DEG-001]. No other equation is evaluated.

        """
        model = train_model(
            lambda p: right(p[0]),
            [self.interval],
            tolerance=self._tolerance,
            max_degree=self._max_degree,
        )
        core = model.coefficients.cores[0]
        return [Interval(face[0][0]) for face in core], model.error.total

    @_equation("EQ-INTEQ-DEG-001")
    def _matrix(self, c: float) -> list[list[Interval]]:
        """Return ``1 - c B' A`` for the integrals ``B' A`` of the products.

        References:
            [EQ-INTEQ-DEG-001]. No other equation is evaluated.

        """
        return [
            [
                float(k == m) - c * self._half * s.pairing(b, a)
                for m, a in enumerate(self._left)
            ]
            for k, b in enumerate(self._right)
        ]

    @_equation("EQ-INTEQ-DEG-002")
    def _resolvent(self, inverse: Sequence[Sequence[Interval]]) -> Interval:
        """Return a bound of the kernel ``a(x)' N b(t)``.

        References:
            [EQ-INTEQ-DEG-002]. No other equation is evaluated.

        """
        lefts = [s.height(a) for a in self._left]
        rights = [s.height(b) for b in self._right]
        total = Interval(0.0)
        for a, row in zip(lefts, inverse, strict=True):
            for v, b in zip(row, rights, strict=True):
                total = total + Interval(a) * v.magnitude * b
        return total

    @_equation("EQ-INTEQ-DEG-002")
    def _reach(self, matrix: list[list[Interval]], c: float) -> Interval:
        """Return a bound of the inverse of ``1 - c K`` in the maximum norm.

        References:
            [EQ-INTEQ-DEG-002]. No other equation is evaluated.

        """
        try:
            inverse = verified_inverse(matrix)
        except VerificationError:
            raise ArithmeticError(_SINGULAR) from None
        length = 2.0 * self._half
        inside = 1.0 + abs(c) * length * self._resolvent(inverse)
        rest = 1.0 - inside * abs(c) * length * self.error
        if not rest.lo > 0.0:
            raise ArithmeticError(_SINGULAR)
        return inside / rest


# The functions of ``admath`` accept intervals.
_exp: Callable[[Interval], Interval] = cast(Any, admath.exp)
_sqrt: Callable[[Interval], Interval] = cast(Any, admath.sqrt)

_SINGULAR = (
    "it cannot be proved that the equation has one solution; the factor may belong "
    "to an eigenvalue, or the kernel needs a smaller tolerance"
)


@_equation("EQ-INTEQ-DET-001")
def _exact_determinant(rows: Sequence[Sequence[float]]) -> Interval:
    """Return the determinant of a matrix of floats, computed with fractions.

    References:
        [EQ-INTEQ-DET-001]. No other equation is evaluated.

    """
    work = [[Fraction(v) for v in row] for row in rows]
    n, value = len(work), Fraction(1)
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(work[i][k]))
        if work[pivot][k] == 0:
            return Interval(0.0)
        if pivot != k:
            work[k], work[pivot] = work[pivot], work[k]
            value = -value
        value *= work[k][k]
        for i in range(k + 1, n):
            share = work[i][k] / work[k][k]
            if share:
                work[i] = [p - share * q for p, q in zip(work[i], work[k], strict=True)]
    return Interval(value)


@_equation("EQ-INTEQ-EIG-001")
def _to_legendre(count: int) -> list[list[Interval]]:
    """Return ``S`` with ``T_i = sum_m S_im p_m`` for polynomials of norm one.

    References:
        [EQ-INTEQ-EIG-001]. No other equation is evaluated.

    """
    exact = [[Fraction(0)] * count for _ in range(count)]
    # Powers first: ``T_i`` in powers, then ``x^n`` in Legendre polynomials.
    chebyshev = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    while len(chebyshev) < count:
        a, b = chebyshev[-1], chebyshev[-2]
        fresh = [Fraction(0), *(2 * v for v in a)]
        for k, v in enumerate(b):
            fresh[k] -= v
        chebyshev.append(fresh)
    powers = [[Fraction(1)]]
    while len(powers) < count:
        # ``(2 m + 1) x P_m = (m + 1) P_(m+1) + m P_(m-1)``.
        last = powers[-1]
        fresh = [Fraction(0)] * (len(last) + 1)
        for m, v in enumerate(last):
            fresh[m + 1] += v * Fraction(m + 1, 2 * m + 1)
            if m:
                fresh[m - 1] += v * Fraction(m, 2 * m + 1)
        powers.append(fresh)
    for i in range(count):
        for n, v in enumerate(chebyshev[i]):
            if v:
                for m, w in enumerate(powers[n]):
                    exact[i][m] += v * w
    weights = [_sqrt(Interval(2.0) / (2 * m + 1)) for m in range(count)]
    return [
        [Interval(v) * w for v, w in zip(row, weights, strict=True)] for row in exact
    ]


@_equation("EQ-INTEQ-EIG-001")
def _entry(
    lefts: Sequence[s.Series],
    rights: Sequence[s.Series],
    change: Sequence[Sequence[Interval]],
    i: int,
    j: int,
) -> Interval:
    """Return one coefficient of the kernel in the polynomials of norm one.

    References:
        [EQ-INTEQ-EIG-001]. No other equation is evaluated.

    """
    total = Interval(0.0)
    for a, b in zip(lefts, rights, strict=True):
        first = second = Interval(0.0)
        for k in range(i, len(a), 2):
            first = first + a[k] * change[k][i]
        for k in range(j, len(b), 2):
            second = second + b[k] * change[k][j]
        total = total + first * second
    return total


@_equation("EQ-INTEQ-EIG-001")
def _spectral_error(
    matrix: Sequence[Sequence[float]],
    values: Sequence[float],
    vectors: Sequence[Sequence[float]],
) -> Interval:
    """Return how far computed eigenvalues of a symmetric matrix may be off.

    ``V`` is within ``t = |V' V - 1|`` of an orthogonal matrix ``Q``, and the
    eigenvalues of ``Q' A Q`` differ from ``L`` by at most
    ``|A V - V L| + t (|A| + |L|)``.

    References:
        [EQ-INTEQ-EIG-001]. No other equation is evaluated.

    """
    n = len(matrix)
    a = [[Interval(v) for v in row] for row in matrix]
    v = [[Interval(x) for x in row] for row in vectors]
    rest = defect = size = Interval(0.0)
    for i in range(n):
        for k in range(n):
            moved = overlap = Interval(0.0)
            for j in range(n):
                moved = moved + a[i][j] * v[j][k]
                overlap = overlap + v[j][i] * v[j][k]
            rest = rest + (moved - values[k] * v[i][k]).magnitude ** 2
            defect = defect + (overlap - float(i == k)).magnitude ** 2
            size = size + a[i][k].magnitude ** 2
    top = max(map(abs, values))
    return _sqrt(rest) + _sqrt(defect) * (_sqrt(size) + top)
