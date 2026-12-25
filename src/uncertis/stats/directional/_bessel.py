"""Modified Bessel functions for the normalizing constants of directional laws.

The constant of the law of von Mises and Fisher in ``d`` dimensions is a Bessel function
``I_m`` with ``m = d/2 - 1``. For large arguments ``I_m(x)`` leaves the range of the
floats, so everything here is a logarithm or a quotient. Two formulas cover all cases:
the power series, whose terms are positive, and for large ``(m^2 + x^2)^(1/2)`` the
uniform expansion of Debye, whose terms fall like powers of that root
([EQ-DIR-BESSEL-001]).

Main entry points:
    ``log_mean_exponential``: logarithm of the mean of ``exp(x u)`` for one coordinate
        ``u`` of a uniform point of a sphere.
    ``ratio``: ``I_(m+1)(x) / I_m(x)``.
    ``gap``: ``1 - I_(m+1)(x) / I_m(x)`` without loss of digits.

Assumptions:
    ``m >= 0`` and ``x >= 0``.

Common pitfalls:
    - ``1 - ratio`` loses digits for large ``x``; use ``gap``.

References:
    [EQ-DIR-BESSEL-001], [REF-AMOS-1974].

"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

__all__ = ["gap", "log_mean_exponential", "ratio"]

_BORDER = 40.0
_TERMS = 14


@_equation("EQ-DIR-BESSEL-001")
@_source("REF-AMOS-1974", where=None, relation="background")
def log_mean_exponential(order: float, x: float) -> float:
    """Return ``log(Gamma(m + 1) (2 / x)^m I_m(x))``.

    This is the logarithm of the mean of ``exp(x u)`` over the unit sphere with
    ``2 m + 2`` dimensions.

    References:
        [EQ-DIR-BESSEL-001], [REF-AMOS-1974].

    """
    if _is_small(order, x):
        return math.log1p(_series(order, x))
    return math.lgamma(order + 1.0) + order * math.log(2.0 / x) + x + _scaled(order, x)


@_equation("EQ-DIR-BESSEL-001")
@_source("REF-AMOS-1974", where=None, relation="background")
def ratio(order: float, x: float) -> float:
    """Return ``I_(m+1)(x) / I_m(x)``.

    References:
        [EQ-DIR-BESSEL-001], [REF-AMOS-1974].

    """
    if _is_small(order, x):
        upper = 1.0 + _series(order + 1.0, x)
        return 0.5 * x / (order + 1.0) * upper / (1.0 + _series(order, x))
    return math.exp(_step(order, x))


@_equation("EQ-DIR-BESSEL-001")
@_source("REF-AMOS-1974", where=None, relation="background")
def gap(order: float, x: float) -> float:
    """Return ``1 - I_(m+1)(x) / I_m(x)``.

    References:
        [EQ-DIR-BESSEL-001], [REF-AMOS-1974].

    """
    if _is_small(order, x):
        return 1.0 - ratio(order, x)
    return -math.expm1(_step(order, x))


@_equation("EQ-DIR-BESSEL-001")
def _is_small(order: float, x: float) -> bool:
    """Say whether the power series needs few terms.

    References:
        [EQ-DIR-BESSEL-001]. No other equation is evaluated.

    """
    return math.hypot(order, x) < _BORDER or x * x < 100.0 * (order + 1.0)


@_equation("EQ-DIR-BESSEL-001")
def _series(order: float, x: float) -> float:
    """Return ``sum_(k >= 1) (x^2/4)^k / (k! (m+1) ... (m+k))``.

    References:
        [EQ-DIR-BESSEL-001]. No other equation is evaluated.

    """
    quarter = 0.25 * x * x
    term = total = quarter / (order + 1.0)
    k = 1
    while term > 1e-18 * total:
        k += 1
        term *= quarter / (k * (order + k))
        total += term
    return total


@_equation("EQ-DIR-BESSEL-001")
@_source("REF-AMOS-1974", where=None, relation="background")
def _scaled(order: float, x: float) -> float:
    """Return ``log(I_m(x)) - x`` from the uniform expansion.

    References:
        [EQ-DIR-BESSEL-001], [REF-AMOS-1974].

    """
    size = math.hypot(order, x)
    return (
        order * order / (size + x)
        - order * math.asinh(order / x)
        - 0.5 * math.log(2.0 * math.pi * size)
        + math.log1p(_correction(order, size))
    )


@_equation("EQ-DIR-BESSEL-001")
def _step(order: float, x: float) -> float:
    """Return ``log(I_(m+1)(x) / I_m(x))``.

    References:
        [EQ-DIR-BESSEL-001]. No other equation is evaluated.

    """
    upper = order + 1.0
    size, larger = math.hypot(order, x), math.hypot(upper, x)
    # Differences of the terms of _scaled, written without cancellation.
    first = (upper * upper - order * order) / (larger + size)
    angle = math.asinh(order / x)
    turned = math.asinh((upper * size - order * larger) / (x * x))
    second = angle + upper * turned
    third = 0.25 * math.log1p((2.0 * order + 1.0) / (size * size))
    a, b = _correction(order, size), _correction(upper, larger)
    return first - second - third + math.log1p((b - a) / (1.0 + a))


@_equation("EQ-DIR-BESSEL-001")
def _correction(order: float, size: float) -> float:
    """Return the sum of the expansion without its first term one.

    References:
        [EQ-DIR-BESSEL-001]. No other equation is evaluated.

    """
    square = (order / size) ** 2
    total = 0.0
    for k in range(_TERMS, 0, -1):
        part = 0.0
        for c in reversed(_coefficients()[k]):
            part = part * square + c
        total = (total + part) / size
    return total


@lru_cache(maxsize=1)
@_equation("EQ-DIR-BESSEL-001")
@_source("REF-AMOS-1974", where=None, relation="background")
def _coefficients() -> tuple[tuple[float, ...], ...]:
    """Return the numbers ``c_kj`` of ``u_k(t) = t^k sum_j c_kj t^(2 j)``.

    ``u_(k+1) = t^2 (1 - t^2) u_k' / 2 + integral_0^t (1 - 5 s^2) u_k(s) ds / 8``.

    References:
        [EQ-DIR-BESSEL-001], [REF-AMOS-1974].

    """
    rows: list[tuple[Fraction, ...]] = [(Fraction(1),)]
    for k in range(_TERMS):
        row = [Fraction(0)] * (k + 2)
        for j, c in enumerate(rows[-1]):
            power = k + 2 * j
            row[j] += c * (Fraction(power, 2) + Fraction(1, 8 * (power + 1)))
            row[j + 1] -= c * (Fraction(power, 2) + Fraction(5, 8 * (power + 3)))
        rows.append(tuple(row))
    return tuple(tuple(float(c) for c in row) for row in rows)
