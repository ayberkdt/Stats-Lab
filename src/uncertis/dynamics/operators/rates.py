"""Bounds of the rates of a reversible process from functions of its state.

For a reversible diffusion the generator ``L`` is symmetric in ``L^2(pi)``, and the
rates ``0 = lambda_0 <= lambda_1 <= ...`` of ``-L`` are the inverses of the relaxation
times. From the matrices of a few functions three statements follow
([EQ-OPER-RATE-001]):

- the eigenvalues of the matrix are upper bounds of the rates, in order;
- within the residual of each of them there is a point of the spectrum;
- if a number is known that one later rate is not below, there are lower bounds too,
  which are much sharper than the residual.

Main entry points:
    ``rate_bounds``: the three bounds for a :class:`CompressedOperator` of a generator.

Assumptions:
    The process is reversible, and the points with their weights integrate the products
    of the functions and of their images exactly (up to rounding). With samples of
    ``pi`` in place of a rule the numbers are estimates and not bounds.

Common pitfalls:
    - The first bound says nothing about how far the rate is below it. A slow process
      that no function describes is not seen.
    - For one dimension :func:`~uncertis.dynamics.operators.relaxation_rate` proves both
      sides without a known number.

References:
    [EQ-OPER-RATE-001], [REF-KATO-1949], [REF-KLUS-ETAL-2020].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.dynamics.operators._columns import image, inner, length, triangular_factor
from uncertis.dynamics.operators.compression import CompressedOperator
from uncertis.numerics.linalg import symmetric_eigen

__all__ = ["RateBound", "rate_bounds"]


@dataclass(frozen=True, slots=True)
class RateBound:
    """Bounds of one rate of a reversible process.

    Attributes:
        upper: The rate with this position is not larger.
        residual: The spectrum has a point within this distance of ``upper``.
        lower: The rate with this position is not smaller, or ``None`` without a known
            number.
        coefficients: The function of the upper bound as a combination of the given
            functions.

    References:
        [EQ-OPER-RATE-001].

    """

    upper: float
    residual: float
    lower: float | None
    coefficients: tuple[float, ...]


@_equation("EQ-OPER-RATE-001")
@_source("REF-KATO-1949", where=None, relation="background")
@_source("REF-KLUS-ETAL-2020", where=None, relation="background")
def rate_bounds(
    operator: CompressedOperator,
    *,
    beyond: tuple[int, float] | None = None,
    tolerance: float = 1e-8,
) -> tuple[RateBound, ...]:
    """Return bounds of the rates of a reversible diffusion.

    Args:
        operator: The generator on some functions, from
            :func:`~uncertis.dynamics.operators.generator_operator`. Position zero is
            the rate zero of the constants, if they are among the functions.
        beyond: ``(k, number)`` if it is known that the rate at position ``k`` is not
            below the number. Lower bounds follow for the positions before ``k``.
        tolerance: Largest part of the matrix that may be antisymmetric.

    Returns:
        One bound per function of the span, by increasing rate.

    Raises:
        ValueError: If the operator is not a generator, or if its matrix is not
            symmetric: the process is not reversible for the points and weights, or they
                do not
            integrate the products exactly.

    Equation:
        [EQ-OPER-RATE-001].

    References:
        [EQ-OPER-RATE-001], [REF-KATO-1949], [REF-KLUS-ETAL-2020]. No other equation is
        evaluated.

    """
    known_number(tolerance, "tolerance")
    if not operator.generator:
        raise ValueError("rates need the generator of a process")
    n = operator.size
    m = operator.matrix
    scale = length([v for row in m for v in row]) or 1.0
    odd = length([m[i][j] - m[j][i] for i in range(n) for j in range(n)])
    if odd > tolerance * scale:
        raise ValueError(
            f"the matrix is not symmetric (relative difference {odd / scale:.1e}); the "
            "bounds need a reversible process and an exact rule for its stationary law"
        )
    form = tuple(tuple(-0.5 * (m[i][j] + m[j][i]) for j in range(n)) for i in range(n))
    values, vectors = symmetric_eigen(form)
    order = sorted(range(n), key=lambda k: values[k])
    lower = _known_number_bounds(operator, form, beyond) if beyond is not None else {}
    found = []
    for position, k in enumerate(order):
        v = [vectors[i][k] for i in range(n)]
        stay = [a + values[k] * b for a, b in zip(image(m, v), v, strict=True)]
        residual = math.hypot(length(stay), length(image(operator.leaving, v)))
        found.append(
            RateBound(values[k], residual, lower.get(position), operator.combination(v))
        )
    return tuple(found)


@_equation("EQ-OPER-RATE-001")
def _known_number_bounds(
    operator: CompressedOperator,
    form: tuple[tuple[float, ...], ...],
    beyond: tuple[int, float],
) -> dict[int, float]:
    """Return lower bounds of the rates before a position with a known number.

    With ``A = <q, -L q>`` and ``B = |(-L - nu) q|^2`` the negative eigenvalues ``tau``
    of ``(A - nu) x = tau B x`` give ``lambda_(k-i) >= nu + 1/tau_i``.

    References:
        [EQ-OPER-RATE-001]. No other equation is evaluated.

    """
    position = integer_at_least(beyond[0], "beyond")
    number = float(beyond[1])
    if not math.isfinite(number):
        raise ValueError("the known number must be finite")
    n = operator.size
    # Columns of ``(-L - nu) q``: the part in the span and the part that leaves it.
    columns = [
        [-operator.matrix[i][j] - (number if i == j else 0.0) for i in range(n)]
        + [operator.leaving[i][j] for i in range(n)]
        for j in range(n)
    ]
    r = triangular_factor(columns)
    # A relative size below the root of the rounding error leaves no digits.
    sizes = [r[i][i] for i in range(n)]
    if min(sizes) <= 1e-7 * max(sizes):
        raise ValueError(
            "the known number is itself a rate of the matrix; choose another"
        )
    shifted = [
        [form[i][j] - (number if i == j else 0.0) for j in range(n)] for i in range(n)
    ]
    # R^(-T) (A - nu) R^(-1)
    half = [_solved(r, row) for row in shifted]
    whole = [_solved(r, [half[i][j] for i in range(n)]) for j in range(n)]
    form_ = tuple(
        tuple(0.5 * (whole[i][j] + whole[j][i]) for j in range(n)) for i in range(n)
    )
    values = sorted(symmetric_eigen(form_)[0])
    found = {}
    for i, value in enumerate(values[:position], start=1):
        if value < 0.0:
            found[position - i] = number + 1.0 / value
    return found


@_equation("EQ-OPER-RATE-001")
def _solved(r: list[list[float]], right: list[float]) -> list[float]:
    """Return ``x`` with ``x R = b`` for an upper triangular ``R``.

    References:
        [EQ-OPER-RATE-001]. No other equation is evaluated.

    """
    x: list[float] = []
    for j in range(len(right)):
        x.append((right[j] - inner([r[i][j] for i in range(j)], x)) / r[j][j])
    return x
