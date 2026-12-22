"""Definite integrals between proved bounds.

A quadrature rule estimates its error by comparison with another rule, which
can be wrong for both. Here each piece of the interval of integration carries
the Taylor polynomial of the integrand about its centre, integrated exactly,
and the remainder, which is the coefficient of the next order *on the whole
piece*, evaluated in interval arithmetic ([EQ-VER-QUAD-001]). The result
contains the integral, rounding included.

Main entry points:
    ``verified_integral`` and ``VerifiedIntegral``.

Assumptions:
    The integrand is analytic on the closed interval and written with operators
    and :class:`~uncertis.numerics.admath`. A pole or an endpoint singularity
    raises; remove it by a substitution first.

Common pitfalls:
    - A limit such as ``math.pi`` is a double and not ``pi``. Pass
      ``Interval.pi()``.

References:
    [EQ-VER-QUAD-001], [REF-MOORE-KEARFOTT-CLOUD-2009], [REF-TUCKER-2011].

"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.recurrences import univariate_coefficients
from uncertis.numerics.verified.interval import Interval, _coerce, _make
from uncertis.numerics.verified.matrix import VerificationError
from uncertis.numerics.verified.roots import enclose_constant

__all__ = ["VerifiedIntegral", "verified_integral"]


@dataclass(frozen=True, slots=True)
class VerifiedIntegral:
    """An integral with its proved enclosure.

    Attributes:
        value: Interval that contains the integral.
        pieces: Number of pieces of the interval of integration.
        converged: Whether the width met the tolerance.

    References:
        [EQ-VER-QUAD-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """

    value: Interval
    pieces: int
    converged: bool


@_equation("EQ-VER-QUAD-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _piece(program: Program, lo: float, hi: float, order: int) -> Interval:
    """Return an enclosure of the integral over one piece.

    ``order`` is even, so the weight ``(x - m)^order`` of the remainder does not
    change its sign and the remainder is one value of the coefficient times the
    integral of the weight.

    Equation:
        [EQ-VER-QUAD-001].

    References:
        [EQ-VER-QUAD-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    middle = 0.5 * lo + 0.5 * hi
    left, right = Interval(lo) - middle, Interval(hi) - middle
    inner = univariate_coefficients(
        program, _make(middle, middle), order - 1, constant=enclose_constant
    )[0]
    outer = univariate_coefficients(
        program, _make(lo, hi), order, constant=enclose_constant
    )[0]
    total = _make(0.0, 0.0)
    for k, c in enumerate([*inner[:order], *outer[order:]]):
        total = total + (right ** (k + 1) - left ** (k + 1)) / (k + 1) * c
    return total


@_equation("EQ-VER-QUAD-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
@_source("REF-TUCKER-2011", where=None, relation="background")
def verified_integral(
    function: Callable[[Any], Any],
    lower: object,
    upper: object,
    *,
    tolerance: float = 1e-10,
    order: int = 16,
    max_pieces: int = 20_000,
) -> VerifiedIntegral:
    """Enclose the integral of a function over a bounded interval.

    Args:
        function: The integrand, a function of one variable.
        lower: Lower limit, a number or an interval that contains it.
        upper: Upper limit, a number or an interval that contains it.
        tolerance: Wanted width of the enclosure.
        order: Order of the Taylor remainder; an odd number is raised by one.
        max_pieces: Largest number of pieces.

    Returns:
        The enclosure with the number of pieces.

    Raises:
        VerificationError: If the integrand cannot be bounded on some piece,
            however short.
        TypeError: If a limit is not a number or an interval.
        ValueError: If a limit is infinite.

    Equation:
        [EQ-VER-QUAD-001].

    References:
        [EQ-VER-QUAD-001], [REF-MOORE-KEARFOTT-CLOUD-2009],
        [REF-TUCKER-2011].

    """
    a, b = _coerce(lower), _coerce(upper)
    if a is None or b is None:
        raise TypeError("limits must be real numbers or intervals")
    if math.isinf(a.magnitude) or math.isinf(b.magnitude):
        raise ValueError("limits must be finite; substitute a bounded variable")
    wanted = positive_real(tolerance, "tolerance")
    terms = integer_at_least(order, "order", 2)
    terms += terms % 2
    limit = integer_at_least(max_pieces, "max_pieces")
    program = trace_program(lambda x: function(x[0]), 1)
    start, end = a.midpoint, b.midpoint
    if start > end:
        reverse = verified_integral(
            function, b, a, tolerance=wanted, order=terms, max_pieces=limit
        )
        return VerifiedIntegral(-reverse.value, reverse.pieces, reverse.converged)
    ends = _make(0.0, 0.0)
    for point, sign in ((a, -1), (b, 1)):
        if point.lo < point.hi:
            # The integral from the midpoint to the true limit.
            height = enclose_constant(
                program.evaluate([point], constant=enclose_constant)[0]
            )
            ends = ends + sign * height * (point - point.midpoint)
    heap: list[tuple[float, float, float, Interval]] = []

    @_equation("EQ-VER-QUAD-001")
    def add(lo: float, hi: float) -> None:
        """Put the enclosure over ``[lo, hi]`` on the heap, widest first.

        References:
            [EQ-VER-QUAD-001]. One piece is evaluated.

        """
        try:
            value = _piece(program, lo, hi, terms)
            width = value.width
        except (ValueError, ArithmeticError):
            value, width = _make(-math.inf, math.inf), math.inf
        if width != width:
            width = math.inf
        heapq.heappush(heap, (-width, lo, hi, value))

    if start < end:
        add(start, end)
    total = math.fsum(-h[0] for h in heap)
    while total + ends.width > wanted and len(heap) < limit and heap:
        negative, lo, hi, _ = heapq.heappop(heap)
        middle = 0.5 * lo + 0.5 * hi
        if hi - lo <= 1e-13 * max(abs(lo), abs(hi), 1e-300) or not lo < middle < hi:
            if math.isinf(negative):
                raise VerificationError(
                    f"the integrand cannot be bounded near x = {middle!r}"
                )
            heapq.heappush(heap, (negative, lo, hi, _))
            break
        before = len(heap)
        add(lo, middle)
        add(middle, hi)
        # The sum of the widths steers the subdivision only; it is formed anew
        # while pieces are few or unbounded and then once per 32 divisions.
        if before < 64 or before % 32 == 0 or math.isinf(total):
            total = math.fsum(-h[0] for h in heap)
    value = ends
    for entry in sorted(heap, key=lambda h: h[1]):
        value = value + entry[3]
    if math.isinf(value.magnitude):
        raise VerificationError("the integrand cannot be bounded on some piece")
    return VerifiedIntegral(value, len(heap), value.width <= wanted)
