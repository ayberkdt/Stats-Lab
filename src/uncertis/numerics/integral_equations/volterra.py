"""Volterra equations whose kernel may have a power of the distance as a factor.

References:
    [REF-BRUNNER-2004], [REF-CHEN-TANG-2010], [REF-LINZ-1985].

"""

from __future__ import annotations

import math
from collections.abc import Callable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    finite_entries,
    finite_real,
    integer_at_least,
    interval_ends,
    largest_error,
)
from uncertis.numerics.integral_equations import _series as s
from uncertis.numerics.integral_equations.sampled import SampledSolution
from uncertis.numerics.linalg import lu_solve
from uncertis.numerics.quadrature.gauss import power_gauss_rule

Kernel = Callable[[float, float], float]
Function = Callable[[float], float]


@_equation("EQ-INTEQ-VOLT-002")
@_source("REF-BRUNNER-2004", where=None, relation="background")
@_source("REF-CHEN-TANG-2010", where=None, relation="background")
def solve_volterra(
    kernel: Kernel,
    right: Function,
    interval: tuple[float, float],
    *,
    factor: float = 1.0,
    power: float = 0.0,
    grading: int = 1,
    nodes: int = 32,
) -> SampledSolution:
    """Solve ``u(x) = f(x) + c integral_a^x (x - t)^p K(x, t) u(t) dt``.

    The solution is a polynomial in ``z``, where ``x = a + (b - a) z^q``, and the
    equation holds at the zeros of a Chebyshev polynomial. The integrals use Gauss rules
    with the weight ``(1 - r)^p``. If the solution is smooth in ``z``, the error falls
    faster than any power of the number of nodes.

    Args:
        kernel: The smooth function ``K(x, t)``.
        right: The function ``f``.
        interval: The numbers ``a`` and ``b``.
        factor: The number ``c``.
        power: The exponent ``p``, larger than minus one. For ``p < 0`` the kernel is
            infinite at ``t = x``.
        grading: The number ``q``. For ``p = -1/2`` solutions are usually smooth in the
            square root of ``x - a``, and two is right; for ``p = -1/3`` three.
        nodes: Number of nodes. The error is estimated with two thirds of them.

    Raises:
        ValueError: If a setting is out of range.
        ArithmeticError: If the equations at the nodes have no unique solution.

    References:
        [EQ-INTEQ-VOLT-002], [REF-BRUNNER-2004], [REF-CHEN-TANG-2010]. No other equation
        is evaluated.

    """
    a, b = interval_ends(interval, "interval")
    c, p = finite_real(factor, "factor"), finite_real(power, "power")
    if not p > -1.0:
        raise ValueError("power must be larger than minus one")
    q = integer_at_least(grading, "grading")
    if not 6 <= integer_at_least(nodes, "nodes") <= 200:
        raise ValueError("nodes must be between 6 and 200")
    fine = collocated(kernel, right, (a, b), c, (p, q), nodes)
    coarse = collocated(kernel, right, (a, b), c, (p, q), (2 * nodes) // 3)

    @_equation("EQ-INTEQ-VOLT-002")
    def value(x: float) -> float:
        """Return the polynomial at the place of ``x``.

        References:
            [EQ-INTEQ-VOLT-002]. No other equation is evaluated.

        """
        return s.number(fine, 2.0 * ((x - a) / (b - a)) ** (1.0 / q) - 1.0)

    error = largest_error(
        s.number(fine, z) - s.number(coarse, z)
        for z in (-1.0, *(-1.0 + (k + 0.31) / 16 for k in range(32)), 1.0)
    )
    return SampledSolution((a, b), error, value)


@_equation("EQ-INTEQ-VOLT-002")
def collocated(
    kernel: Kernel,
    right: Function,
    interval: tuple[float, float],
    c: float,
    powers: tuple[float, int],
    count: int,
) -> list[float]:
    """Return the coefficients of the polynomial in ``2 z - 1``.

    With ``t = a + (b - a) (z r)^q`` the integral is ``(b - a)^(1 + p) z^(q (1 + p))``
    times ``integral_0^1 (1 - r)^p ((1 - r^q)/(1 - r))^p q r^(q - 1) K u dr``.

    Raises:
        ValueError: If the kernel or the right-hand side is not finite at a node.
        ArithmeticError: If the equations have no unique solution.

    References:
        [EQ-INTEQ-VOLT-002]. No other equation is evaluated.

    """
    (a, b), (p, q) = interval, powers
    length = b - a
    shares, weights = power_gauss_rule(count + 8, p)
    loads = [
        w / (1.0 + p) * q * r ** (q - 1) * math.fsum(r**k for k in range(q)) ** p
        for r, w in zip(shares, weights, strict=True)
    ]
    rows, goal = [], []
    for place in s.points(count):
        z = 0.5 * (place + 1.0)
        x = a + length * z**q
        size = c * length ** (1.0 + p) * z ** (q * (1.0 + p))
        row = _chebyshev(place, count)
        for r, w in zip(shares, loads, strict=True):
            share = size * w * kernel(x, a + length * (z * r) ** q)
            if share:
                row = [
                    v - share * t
                    for v, t in zip(
                        row, _chebyshev(2.0 * z * r - 1.0, count), strict=True
                    )
                ]
        rows.append(tuple(row))
        goal.append(float(right(x)))
    finite_entries((*rows, goal), "the kernel and the right-hand side")
    try:
        return list(lu_solve(tuple(rows), tuple(goal)))
    except ValueError:
        raise ArithmeticError(
            "the equations at the nodes have no unique solution"
        ) from None


@_equation("EQ-INTEQ-VOLT-002")
def _chebyshev(x: float, count: int) -> list[float]:
    """Return the values of the first Chebyshev polynomials.

    References:
        [EQ-INTEQ-VOLT-002]. No other equation is evaluated.

    """
    found = [1.0, x]
    while len(found) < count:
        found.append(2.0 * x * found[-1] - found[-2])
    return found[:count]


__all__ = ["solve_volterra"]
