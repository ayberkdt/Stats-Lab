"""Functions of one variable as Chebyshev series with a proved error.

A Taylor model is accurate near its centre. A sum of Chebyshev polynomials has the same
quality on the whole interval, and with the same number of terms its error is smaller by
orders of magnitude. The coefficients come from an interpolation in floating-point
numbers. The proof comes afterwards: on small pieces of the interval the sum is compared
with a Taylor polynomial of the function whose rest is bounded in interval arithmetic
([EQ-VER-CHEB-001]). So the bound is close to the true error, also near singularities.

Main entry points:
    ``verified_series``: the sum with a bound of its error.
    ``smallest_value``: a proved lower bound of a sum of Chebyshev polynomials.

Assumptions:
    A function that is written with operators and :class:`~uncertis.numerics.admath`
    and that is smooth on the interval.

Common pitfalls:
    - A pole close to the interval needs many terms. For a reciprocal or a logarithm the
      number grows like the root of the ratio of the largest and the smallest argument.
    - Numbers that Python computes before they meet the argument have rounding errors
      that are not seen, as with every enclosure.

References:
    [EQ-VER-CHEB-001], [EQ-VER-CHEB-002], [REF-BRISEBARRE-JOLDES-2010],
    [REF-TREFETHEN-2019].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.recurrences import univariate_coefficients
from uncertis.numerics.verified.interval import (
    Interval,
    _coerce,
    _make,
    enclose_constant,
)

__all__ = ["VerifiedSeries", "smallest_value", "verified_series"]

Vector = list[float]

# Order of the Taylor polynomials that a series is compared with.
_ORDER: Final = 16
_UNIT: Final = 2.0**-53


@dataclass(frozen=True, slots=True)
class VerifiedSeries:
    """A function of one variable as a sum of Chebyshev polynomials.

    Attributes:
        centre: The middle of the interval.
        radius: Half of its length.
        coefficients: Coefficients of ``T_k((x - centre) / radius)``.
        error: Proved bound of the largest distance of the function and the sum.
        slope: Proved bound of the first derivative.
        largest: Proved bound of the absolute value of the function.

    References:
        [EQ-VER-CHEB-001].

    """

    centre: float
    radius: float
    coefficients: tuple[float, ...] = field(repr=False)
    error: float
    slope: float
    largest: float

    @_equation("EQ-VER-CHEB-001")
    def enclosure(self, x: object) -> Interval:
        """Return an interval that contains the function at a point.

        Args:
            x: A number or an interval inside of the interval of the series.

        Raises:
            TypeError: If the argument is not a number or an interval.
            ValueError: If it is outside.

        Equation:
            [EQ-VER-CHEB-001].

        References:
            [EQ-VER-CHEB-001]. The recurrence of Clenshaw in interval arithmetic.

        """
        point = _coerce(x)
        if point is None:
            raise TypeError("x must be a number or an interval")
        y = (point - self.centre) / self.radius
        if not y.magnitude <= 1.0 + 1e-12:
            raise ValueError("x is outside of the interval of the series")
        last = before = _make(0.0, 0.0)
        for value in reversed(self.coefficients[1:]):
            last, before = 2.0 * y * last - before + value, last
        return y * last - before + self.coefficients[0] + _make(-self.error, self.error)


@_equation("EQ-VER-CHEB-001")
@_source("REF-BRISEBARRE-JOLDES-2010", where=None, relation="background")
def verified_series(
    function: Callable[[Any], Any],
    lower: float,
    upper: float,
    *,
    tolerance: float = 1e-10,
    max_degree: int = 100,
) -> VerifiedSeries:
    """Return a sum of Chebyshev polynomials for a function with a proved error.

    Args:
        function: A function of one variable.
        lower: Lower end of the interval.
        upper: Upper end of the interval.
        tolerance: Wanted error relative to the largest value. The bound holds also if
            it is larger.
        max_degree: Largest degree.

    Returns:
        The sum and its bounds.

    Raises:
        ArithmeticError: If the function cannot be bounded on the interval.
        ValueError: If the interval is empty or a setting is out of range.

    Equation:
        [EQ-VER-CHEB-001].

    References:
        [EQ-VER-CHEB-001], [REF-BRISEBARRE-JOLDES-2010].

    """
    low, high = float(lower), float(upper)
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError("the interval needs two finite ends in ascending order")
    positive_real(tolerance, "tolerance")
    integer_at_least(max_degree, "max_degree")
    centre = 0.5 * low + 0.5 * high
    radius = max(high - centre, centre - low) * (1.0 + 4.0 * _UNIT)
    program = trace_program(lambda x: function(x[0]), 1)
    return series_of(program, centre, radius, tolerance, max_degree)


@_equation("EQ-VER-CHEB-001")
@_source("REF-TREFETHEN-2019", where=None, relation="background")
def series_of(
    program: Program, centre: float, radius: float, tolerance: float, limit: int
) -> VerifiedSeries:
    """Return the sum for a recorded function on ``centre - radius, centre + radius``.

    Raises:
        ArithmeticError: If the function cannot be bounded on the interval.

    References:
        [EQ-VER-CHEB-001], [REF-TREFETHEN-2019].

    """

    @_equation("EQ-VER-CHEB-001")
    def coefficients(x: Interval, order: int) -> list[Interval]:
        """Return Taylor coefficients that hold for all points of an interval.

        References:
            [EQ-VER-CHEB-001].

        """
        found = univariate_coefficients(program, x, order, constant=enclose_constant)
        row = [enclose_constant(v) for v in found[0]]
        return row + [_make(0.0, 0.0)] * (order + 1 - len(row))

    numbers = interpolated(program, centre, radius, tolerance, limit)
    largest = slope = error = 0.0
    waiting, done = [(0.0, 1.0)], 0
    # Pieces are not halved for a gain below the rounding errors of a very small one.
    tiny = (local_polynomial(numbers, y, 2.0**-20) for y in (-0.999, 0.0, 0.999))
    noise = max(slip + _doubt(local) for local, slip in tiny)
    goal = max(0.1 * tolerance * max(map(abs, numbers)), 2.0 * noise)
    while waiting:
        middle, half = waiting.pop()
        piece = centre + radius * _make(middle - half, middle + half)
        small = half <= 2.0**-30 or done + len(waiting) >= 2000
        try:
            wide = coefficients(piece, _ORDER + 1)
        except (ArithmeticError, ValueError):
            if small:
                raise
            wide = []
        step = radius * _make(half, half)
        rest = (wide[-1] * step ** (_ORDER + 1)).magnitude if wide else math.inf
        local, slip = [0.0], 0.0
        if rest <= goal or small:
            local, slip = local_polynomial(numbers, middle, half)
        # A bound that is not a number is not a bound.
        if not rest + slip + _doubt(local) <= goal and not small:
            half *= 0.5
            waiting += [(middle + half, half), (middle - half, half)]
            continue
        done += 1
        if not rest < math.inf:
            raise ArithmeticError("the derivatives of the function are not bounded")
        near = coefficients(centre + radius * _make(middle, middle), _ORDER)
        # What the Taylor polynomial has more than the sum.
        excess, power = [-v for v in local], _make(1.0, 1.0)
        excess += [0.0] * (_ORDER + 1 - len(excess))
        doubt = rest + slip
        for k, value in enumerate(near):
            term = value * power + excess[k]
            excess[k] = term.midpoint
            doubt += term.radius
            power = power * step
        error = max(error, (_peak(excess) + doubt) * (1.0 + 1e-12))
        largest = max(largest, wide[0].magnitude)
        slope = max(slope, wide[1].magnitude)
    return VerifiedSeries(
        centre, radius, numbers, error * (1.0 + 1e-12), slope, largest
    )


@_equation("EQ-VER-CHEB-001")
@_source("REF-TREFETHEN-2019", where=None, relation="background")
def interpolated(
    program: Program, centre: float, radius: float, tolerance: float, limit: int
) -> tuple[float, ...]:
    """Return Chebyshev coefficients of a function, without a bound of their error.

    Raises:
        ArithmeticError: If the function is not defined somewhere.

    References:
        [EQ-VER-CHEB-001], [REF-TREFETHEN-2019]. Interpolation at Chebyshev points;
        coefficients below the tolerance are left out.

    """
    n = 8
    while True:
        n = min(2 * n, limit + 1)
        points = [math.cos(math.pi * (i + 0.5) / n) for i in range(n)]
        try:
            values = [float(program.evaluate([centre + radius * y])[0]) for y in points]
        except (ArithmeticError, TypeError, ValueError) as reason:
            # A power of a negative number is complex, a logarithm is refused.
            raise ArithmeticError(
                "the function is not defined on the whole interval"
            ) from reason
        table = [math.cos(math.pi * j / (2 * n)) for j in range(4 * n)]
        numbers = [
            (2.0 if k else 1.0)
            / n
            * math.fsum(
                v * table[k * (2 * i + 1) % (4 * n)] for i, v in enumerate(values)
            )
            for k in range(n)
        ]
        small = 0.2 * tolerance * max(map(abs, values))
        keep, lost = n, 0.0
        while keep > 1 and lost + abs(numbers[keep - 1]) <= small:
            lost += abs(numbers[keep - 1])
            keep -= 1
        if keep <= n - 2 or n > limit:
            return tuple(numbers[:keep])


@_equation("EQ-VER-CHEB-001")
@_source("REF-HIGHAM-2002", where=None, relation="background")
def _doubt(numbers: Sequence[float]) -> float:
    """Return a bound of the rounding error of a polynomial at a point of a grid.

    Args:
        numbers: The coefficients of the powers.

    References:
        [EQ-VER-CHEB-001], [REF-HIGHAM-2002]. The scheme of Horner changes the
        coefficient ``k`` by at most ``2 k + 1`` units of rounding. The point is a
        cosine with an error of at most twelve units, which changes the power ``k`` by
        ``k`` times this number.

    """
    return (
        1.01 * _UNIT * math.fsum((14 * k + 2) * abs(v) for k, v in enumerate(numbers))
    )


@_equation("EQ-VER-CHEB-001")
@_source("REF-EHLICH-ZELLER-1964", where=None, relation="background")
def _peak(numbers: Sequence[float]) -> float:
    """Return a bound of the absolute value of a polynomial on the interval (-1, 1).

    Args:
        numbers: The coefficients of the powers.

    References:
        [EQ-VER-CHEB-001], [REF-EHLICH-ZELLER-1964]. Values at four times as many
        points as the degree, and the factor that this leaves open.

    """
    count = 4 * max(1, len(numbers) - 1)
    largest = 0.0
    for i in range(count + 1):
        t, value = math.cos(math.pi * i / count), 0.0
        for v in reversed(numbers):
            value = value * t + v
        largest = max(largest, abs(value))
    return (largest + _doubt(numbers)) / math.cos(math.pi / 8.0) * (1.0 + 1e-12)


@_equation("EQ-VER-CHEB-001")
@_source("REF-CLENSHAW-1955", where=None, relation="background")
def local_polynomial(
    numbers: Sequence[float], middle: float, half: float
) -> tuple[Vector, float]:
    """Return a sum of Chebyshev polynomials as a polynomial on a piece.

    Args:
        numbers: The coefficients.
        middle: The middle of the piece.
        half: Half of its length. The piece lies in the interval from -1 to 1.

    Returns:
        Coefficients of the powers of ``t`` for the argument ``middle + half t``, and a
        bound of the error of the sum for ``t`` from -1 to 1.

    References:
        [EQ-VER-CHEB-001], [REF-CLENSHAW-1955]. The rounding errors of every step count
        once, because the polynomials are at most one.

    """
    last: Vector = [0.0]
    before: Vector = [0.0]
    slip = 0.0
    a, b = 2.0 * middle, 2.0 * half
    for k in range(len(numbers) - 1, -1, -1):
        if k == 0:
            a, b = middle, half
        n = len(last) + 1
        fresh = [0.0] * n
        for j, v in enumerate(last):
            fresh[j] += a * v
            fresh[j + 1] += b * v
        for j, v in enumerate(before):
            fresh[j] -= v
        fresh[0] += numbers[k]
        slip += (
            (abs(a) + b) * math.fsum(map(abs, last))
            + math.fsum(map(abs, before))
            + abs(numbers[k])
        )
        last, before = fresh, last
    # At most six rounding errors per number.
    return last, slip * 6.1 * _UNIT


@_equation("EQ-VER-CHEB-002")
def smallest_value(
    coefficients: Sequence[float], lower: float = -1.0, upper: float = 1.0
) -> tuple[float, tuple[tuple[float, float], ...]]:
    """Return a proved lower bound of a sum of Chebyshev polynomials.

    Args:
        coefficients: Coefficients of ``T_0, T_1, ...``.
        lower: Lower end of the interval, not below -1.
        upper: Upper end of the interval, not above 1.

    Returns:
        The bound, and pairs of a value and its place near the smallest values, the
        smallest one first. The pairs are not proved.

    Raises:
        ValueError: If the interval is not part of the one from -1 to 1, or a
            coefficient is not finite.

    Equation:
        [EQ-VER-CHEB-002].

    References:
        [EQ-VER-CHEB-002]. The interval is halved until the polynomials on the pieces
        are parabolas up to a small rest.

    """
    if not -1.0 <= lower <= upper <= 1.0:
        raise ValueError("the interval must lie between -1 and 1")
    finite_entries(coefficients, "coefficients")
    size = math.fsum(map(abs, coefficients))
    accuracy = 1e-10 * max(1.0, size) + 1e-10
    top, floor = math.inf, math.inf
    # The pieces overlap by more than their middles are rounded.
    room = 4.0 * _UNIT
    waiting = [(0.5 * (lower + upper), 0.5 * (upper - lower) + room)]
    places: list[tuple[float, float]] = []
    while waiting:
        middle, half = waiting.pop()
        part, slip = local_polynomial(coefficients, middle, half)
        a, b, c = (*part, 0.0, 0.0, 0.0)[:3]
        ends = [(a + b + c, 1.0), (a - b + c, -1.0)]
        if c > 0.0 and abs(b) < 2.0 * c:
            ends.append((a - b * b / (4.0 * c), -b / (2.0 * c)))
        value, place = min(ends)
        rest = math.fsum(map(abs, part[3:])) + slip
        rest += 4e-16 * (abs(a) + abs(b) + abs(c))
        top = min(top, value + rest)
        if rest <= accuracy or value - rest >= top + accuracy or half < 2.0**-40:
            floor = min(floor, value - rest)
            places.append((value, middle + half * place))
        else:
            waiting.append((middle - 0.5 * half, 0.5 * half + room))
            waiting.append((middle + 0.5 * half, 0.5 * half + room))
    places.sort()
    chosen: list[tuple[float, float]] = []
    for value, y in places:
        if len(chosen) >= 2 * len(coefficients):
            break
        if all(abs(y - other) > 1e-4 for _, other in chosen):
            chosen.append((value, max(lower, min(upper, y))))
    return floor, tuple(chosen)
