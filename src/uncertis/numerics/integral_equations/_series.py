"""Chebyshev series with intervals for their coefficients.

References:
    [REF-NIST-DLMF-ORTHOGONAL], [REF-MOORE-KEARFOTT-CLOUD-2009].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis.numerics.verified import Interval

Series = list[Interval]

_HALF = Interval(0.5)


@_equation("EQ-INTEQ-CHEB-001")
def height(series: Sequence[Interval]) -> float:
    """Return a bound of the largest absolute value on ``[-1, 1]``.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    total = Interval(0.0)
    for v in series:
        total = total + v.magnitude
    return total.hi


@_equation("EQ-INTEQ-CHEB-001")
def added(first: Sequence[Interval], second: Sequence[Interval]) -> Series:
    """Return the sum of two series.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    if len(first) < len(second):
        first, second = second, first
    return [v + second[k] if k < len(second) else v for k, v in enumerate(first)]


@_equation("EQ-INTEQ-CHEB-001")
def scaled(series: Sequence[Interval], share: Interval | float) -> Series:
    """Return a multiple of a series.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    return [share * v for v in series]


@_equation("EQ-INTEQ-CHEB-001")
def multiplied(first: Sequence[Interval], second: Sequence[Interval]) -> Series:
    """Return the product, with ``2 T_i T_j = T_(i+j) + T_|i-j|``.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    found = [Interval(0.0)] * (len(first) + len(second) - 1)
    for i, a in enumerate(first):
        if a.magnitude == 0.0:
            continue
        for j, b in enumerate(second):
            half = _HALF * a * b
            found[i + j] = found[i + j] + half
            found[abs(i - j)] = found[abs(i - j)] + half
    return found


@_equation("EQ-INTEQ-CHEB-001")
def pairing(first: Sequence[Interval], second: Sequence[Interval]) -> Interval:
    """Return the integral of the product of two series over ``[-1, 1]``.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    total = Interval(0.0)
    for i, a in enumerate(first):
        if a.magnitude == 0.0:
            continue
        for j in range(i % 2, len(second), 2):
            total = total + a * second[j] * _product_integral(i, j)
    return total


@_equation("EQ-INTEQ-CHEB-001")
def _product_integral(i: int, j: int) -> Interval:
    """Return the integral of ``T_i T_j`` for ``i + j`` even.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    exact = Fraction(1, 1 - (i + j) ** 2) + Fraction(1, 1 - (i - j) ** 2)
    return Interval(exact)


@_equation("EQ-INTEQ-CHEB-001")
def evaluated(series: Sequence[Interval], x: Interval) -> Interval:
    """Return the value at a point of ``[-1, 1]``.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    value, before, last = Interval(0.0), Interval(1.0), x
    for k, a in enumerate(series):
        if k == 0:
            value = a
        elif k == 1:
            value = value + a * x
        else:
            before, last = last, 2.0 * x * last - before
            last = last.intersection(Interval(-1.0, 1.0)) or Interval(-1.0, 1.0)
            value = value + a * last
    return value


@_equation("EQ-INTEQ-CHEB-001")
def points(count: int) -> list[float]:
    """Return the zeros of ``T_n``.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    return [math.cos(math.pi * (k + 0.5) / count) for k in range(count)]


@_equation("EQ-INTEQ-CHEB-001")
def number(series: Sequence[float], x: float) -> float:
    """Return the value of a series with plain numbers.

    References:
        [EQ-INTEQ-CHEB-001]. No other equation is evaluated.

    """
    b1 = b2 = 0.0
    for v in reversed(series[1:]):
        b1, b2 = 2.0 * x * b1 - b2 + v, b1
    return x * b1 - b2 + (series[0] if series else 0.0)
