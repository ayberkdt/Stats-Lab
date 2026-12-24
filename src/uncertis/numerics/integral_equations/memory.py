"""Equations with a memory, solved with a proved error.

The kernel ``K(x, t)`` is only used for ``t <= x``. Many memories fade like
``exp(-q (x - t))``; on the other side such a function explodes, and an expansion on the
whole square would lose all digits. With ``t = a + (x - a) r`` the triangle becomes a
square.

References:
    [REF-BRUNNER-2004], [REF-MOORE-KEARFOTT-CLOUD-2009].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real
from uncertis.numerics.integral_equations import _series as s
from uncertis.numerics.integral_equations.kernels import EnclosedSolution
from uncertis.numerics.integral_equations.volterra import collocated
from uncertis.numerics.tensor import train_model
from uncertis.numerics.verified import Interval

Kernel = Callable[[Any, Any], Any]
Function = Callable[[Any], Any]


class MemoryKernel:
    """The kernel of an equation with a memory.

    Args:
        kernel: The function ``K(x, t)`` for ``t <= x``, written with operators and
            ``admath``.
        interval: Start and end; the memory begins at the start.
        tolerance: What one operation of the kernel may drop, relative to its result.
        max_degree: Largest degree of the polynomials.

    Raises:
        ValueError: If the interval is empty or a setting is out of range.
        ArithmeticError: If the kernel cannot be bounded.

    References:
        [EQ-INTEQ-VOLT-001], [REF-BRUNNER-2004]. No other equation is evaluated.

    """

    @_equation("EQ-INTEQ-VOLT-001")
    def __init__(
        self,
        kernel: Kernel,
        interval: tuple[float, float],
        *,
        tolerance: float = 1e-14,
        max_degree: int = 60,
    ) -> None:
        """Expand the kernel in ``x`` and ``r``.

        References:
            [EQ-INTEQ-VOLT-001]. No other equation is evaluated.

        """
        a, b = (
            finite_real(interval[0], "interval"),
            finite_real(interval[1], "interval"),
        )
        if not a < b:
            raise ValueError("interval must have two increasing ends")
        self.interval, self._kernel = (a, b), kernel
        self._tolerance, self._max_degree = tolerance, max_degree
        model = train_model(
            lambda p: kernel(p[0], a + (p[0] - a) * p[1]),
            [(a, b), (0.0, 1.0)],
            tolerance=tolerance,
            max_degree=max_degree,
        )
        first, second = model.coefficients.cores
        self.rank, self.error = len(first[0][0]), model.error.total
        self._left = [
            [Interval(face[0][k]) for face in first] for k in range(self.rank)
        ]
        self._right = [[face[k][0] for face in second] for k in range(self.rank)]
        self._length = Interval(b) - a

    @_equation("EQ-INTEQ-VOLT-001")
    @_equation("EQ-INTEQ-VOLT-003")
    @_source("REF-BRUNNER-2004", where=None, relation="background")
    def solve(self, right: Function, *, factor: float = 1.0) -> EnclosedSolution:
        """Solve ``u(x) = f(x) + c integral_a^x K(x, t) u(t) dt``.

        A polynomial is computed first. What it leaves over in the equation is bounded,
        and the error is at most ``v`` times as large, where ``v`` solves the equation
        with ``|c K|`` for the kernel and one for the right-hand side.

        Args:
            right: The function ``f``, written with operators and ``admath``.
            factor: The number ``c``.

        Raises:
            ArithmeticError: If the kernel is too large for a bound.

        References:
            [EQ-INTEQ-VOLT-001], [EQ-INTEQ-VOLT-003], [REF-BRUNNER-2004]. No other
            equation is evaluated.

        """
        c = finite_real(factor, "factor")
        model = train_model(
            lambda p: right(p[0]),
            [self.interval],
            tolerance=self._tolerance,
            max_degree=self._max_degree,
        )
        start = [Interval(face[0][0]) for face in model.coefficients.cores[0]]
        found = self._polynomial(right, c)
        series = [Interval(v) for v in found]
        size = s.height(series)
        # The integral of the short sum, ``L s sum_k a_k(x) integral b_k(r) p(s r) dr``
        # with ``s = (x - a)/L``, which is ``(1 + z)/2`` for the variable of the series.
        inner: s.Series = []
        powers = _powers(found)
        for left, b in zip(self._left, self._right, strict=True):
            inner = s.added(inner, s.multiplied(left, _shrunk(powers, b)))
        half = Interval(0.5) * self._length * c
        inside = s.multiplied([half, half], inner)
        left_over = s.added(s.added(start, inside), s.scaled(series, -1.0))
        total = Interval(s.height(left_over)) + model.error.total
        total = total + abs(c) * self._length * self.error * size
        return EnclosedSolution(
            self.interval, (total * self._growth(c)).hi, tuple(series)
        )

    @_equation("EQ-INTEQ-VOLT-001")
    def _polynomial(self, right: Function, c: float) -> list[float]:
        """Return a polynomial that satisfies the equation at some points.

        The degree rises until the last coefficients are as small as rounding errors.

        References:
            [EQ-INTEQ-VOLT-001]. No other equation is evaluated.

        """
        a, b = self.interval
        count = 16
        while True:
            found = collocated(
                lambda x, t: float(self._kernel(x, t)),
                lambda x: float(right(x)),
                (a, b),
                c,
                (0.0, 1),
                count,
            )
            small = max(map(abs, found[-3:])) <= 1e-15 * max(map(abs, found))
            if small or count >= 90:
                return found
            count += count // 2

    @_equation("EQ-INTEQ-VOLT-001")
    def _growth(self, c: float) -> Interval:
        """Return a bound of ``v(x) = 1 + |c| integral_a^x |K(x, t)| v(t) dt``.

        On short pieces ``|K|`` is at most the bound that intervals give. With ``v``
        replaced by its largest value on each piece this is a triangular system. The
        pieces are halved until this changes little.

        References:
            [EQ-INTEQ-VOLT-001]. No other equation is evaluated.

        """
        found = math.inf
        for pieces in (16, 32, 64, 128, 256):
            fresh = self._majorant(c, pieces)
            if fresh > 0.9 * found and math.isfinite(fresh):
                return Interval(min(fresh, found))
            found = min(found, fresh)
        if not math.isfinite(found):
            raise ArithmeticError("the kernel is too large for a bound")
        return Interval(found)

    @_equation("EQ-INTEQ-VOLT-001")
    def _majorant(self, c: float, pieces: int) -> float:
        """Return the bound of ``v`` for a number of pieces, or infinity.

        References:
            [EQ-INTEQ-VOLT-001]. No other equation is evaluated.

        """
        a, b = self.interval
        ends = [a + self._length * k / pieces for k in range(pieces + 1)]
        parts = [Interval(p.lo, q.hi) for p, q in pairwise(ends)]
        step = self._length / pieces
        found: list[Interval] = []
        largest = 1.0
        for i, x in enumerate(parts):
            total = Interval(1.0)
            for j in range(i + 1):
                value = self._kernel(x, parts[j])
                size = value.magnitude if isinstance(value, Interval) else abs(value)
                share = abs(c) * step * size
                if j < i:
                    total = total + share * found[j]
                elif share.hi < 0.9:
                    total = total / (1.0 - share)
                else:
                    return math.inf
            # ``v`` may fall again, so the largest value so far is kept.
            largest = max(largest, total.hi)
            found.append(Interval(largest))
        return largest


@lru_cache(maxsize=4)
@_equation("EQ-INTEQ-VOLT-003")
def _shifted(count: int) -> tuple[tuple[int, ...], ...]:
    """Return the integer coefficients of ``T_j(2 s - 1)`` in powers of ``s``.

    References:
        [EQ-INTEQ-VOLT-003]. No other equation is evaluated.

    """
    rows = [(1,), (-1, 2)]
    while len(rows) < count:
        a, b = rows[-1], rows[-2]
        fresh = [0] * (len(a) + 1)
        for k, v in enumerate(a):
            fresh[k] -= 2 * v
            fresh[k + 1] += 4 * v
        for k, v in enumerate(b):
            fresh[k] -= v
        rows.append(tuple(fresh))
    return tuple(rows[:count])


@_equation("EQ-INTEQ-VOLT-003")
def _powers(series: Sequence[float]) -> list[Fraction]:
    """Return the exact coefficients of a Chebyshev series in powers of ``s``.

    References:
        [EQ-INTEQ-VOLT-003]. No other equation is evaluated.

    """
    found = [Fraction(0)] * len(series)
    for v, row in zip(series, _shifted(len(series)), strict=True):
        exact = Fraction(v)
        for k, t in enumerate(row):
            found[k] += exact * t
    return found


@_equation("EQ-INTEQ-VOLT-003")
def _shrunk(powers: Sequence[Fraction], weight: Sequence[float]) -> s.Series:
    """Return the series of ``integral_0^1 b(r) p(s r) dr`` for two polynomials.

    ``p(s r) = sum p_m s^m r^m``, and ``s^m`` has the coefficients
    ``2^(1 - 2 m) C(2 m, m - j)`` in ``T_j(2 s - 1)``, half of this for ``j = 0``. The
    sums are taken with fractions, because their terms are far larger than the result.

    References:
        [EQ-INTEQ-VOLT-003]. No other equation is evaluated.

    """
    b = _powers(weight)
    count = len(powers)
    found = [Fraction(0)] * count
    for m, p in enumerate(powers):
        moment = sum((v / (k + m + 1) for k, v in enumerate(b)), Fraction(0))
        share = p * moment / 4**m
        for j in range(m + 1):
            found[j] += share * math.comb(2 * m, m - j) * (2 if j else 1)
    return [Interval(v) for v in found]


__all__ = ["MemoryKernel"]
