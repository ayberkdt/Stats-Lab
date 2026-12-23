"""Gauss rules for mean values under a uniform or a normal law.

Main entry points:
    ``uniform_gauss_rule``: nodes and weights for the uniform law on an interval.
    ``normal_gauss_rule``: nodes and weights for the standard normal law.

Assumptions:
    A rule with ``n`` nodes is exact for polynomials up to the degree ``2 n - 1``.

Common pitfalls:
    - The weights add to one: a sum gives a mean value, not an integral over the
      interval.

References:
    [EQ-QUAD-GAUSS-001], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Callable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least

__all__ = ["normal_gauss_rule", "uniform_gauss_rule"]

Vector = tuple[float, ...]
Values = Callable[[float, int], list[float]]


@_equation("EQ-QUAD-GAUSS-001")
def _legendre_values(x: float, count: int) -> list[float]:
    """Return the orthonormal Legendre polynomials of the degrees below a number.

    References:
        [EQ-QUAD-GAUSS-001]. The recurrence with three terms.

    """
    p, q = 1.0, 0.0
    found = []
    for j in range(count):
        found.append(math.sqrt(2 * j + 1) * p)
        p, q = ((2 * j + 1) * x * p - j * q) / (j + 1), p
    return found


@_equation("EQ-QUAD-GAUSS-001")
def _hermite_values(x: float, count: int) -> list[float]:
    """Return the orthonormal Hermite polynomials of the degrees below a number.

    References:
        [EQ-QUAD-GAUSS-001]. The recurrence with three terms.

    """
    p, q = 1.0, 0.0
    found = []
    for j in range(count):
        found.append(p)
        p, q = (x * p - math.sqrt(j) * q) / math.sqrt(j + 1), p
    return found


@_equation("EQ-QUAD-GAUSS-001")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _rule(count: int, values: Values, edge: float) -> tuple[Vector, Vector]:
    """Return a rule for a symmetric law from its orthonormal polynomials.

    The zeros of a polynomial lie between those of the one before, so every zero
    has a bracket.

    Equation:
        [EQ-QUAD-GAUSS-001].

    References:
        [EQ-QUAD-GAUSS-001], [REF-GOLUB-VANLOAN-2013].

    """
    zeros: list[float] = []
    for n in range(1, count + 1):
        ends = [-edge, *zeros, edge]
        zeros = []
        for low, high in zip(ends, ends[1:], strict=False):
            sign = values(low, n + 1)[n] > 0.0
            # Zeros on the way only serve as brackets for the next ones.
            for _ in range(200 if n == count else 22):
                middle = 0.5 * (low + high)
                if middle in (low, high):
                    break
                if (values(middle, n + 1)[n] > 0.0) == sign:
                    low = middle
                else:
                    high = middle
            zeros.append(0.5 * (low + high))
        # The rule is symmetric; this removes the last rounding error.
        zeros = [0.5 * (a - b) for a, b in zip(zeros, reversed(zeros), strict=True)]
    weights = [1.0 / math.fsum(v * v for v in values(x, count)) for x in zeros]
    total = math.fsum(weights)
    return tuple(zeros), tuple(w / total for w in weights)


@_equation("EQ-QUAD-GAUSS-001")
def uniform_gauss_rule(
    count: int, low: float = -1.0, high: float = 1.0
) -> tuple[Vector, Vector]:
    """Return the Gauss rule for the uniform law on an interval.

    Args:
        count: Number of nodes, at most 100.
        low: Start of the interval.
        high: End of the interval.

    Returns:
        The nodes in ascending order and weights that add to one.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-QUAD-GAUSS-001]. The zeros of the Legendre polynomial.

    """
    if integer_at_least(count, "count") > 100:
        raise ValueError("count must not exceed 100")
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError("the interval must be finite and not empty")
    nodes, weights = _rule(count, _legendre_values, 1.0)
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    return tuple(middle + half * x for x in nodes), weights


@_equation("EQ-QUAD-GAUSS-001")
def normal_gauss_rule(count: int) -> tuple[Vector, Vector]:
    """Return the Gauss rule for the standard normal law.

    Args:
        count: Number of nodes, at most 100.

    Returns:
        The nodes in ascending order and weights that add to one.

    Raises:
        ValueError: If ``count`` is out of range.

    References:
        [EQ-QUAD-GAUSS-001]. The zeros of the Hermite polynomial.

    """
    if integer_at_least(count, "count") > 100:
        raise ValueError("count must not exceed 100")
    return _rule(count, _hermite_values, 2.0 * math.sqrt(count) + 1.0)
