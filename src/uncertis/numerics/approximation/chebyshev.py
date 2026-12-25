"""Functions of one variable as polynomials that are exact to rounding.

A smooth function on an interval is replaced by its Chebyshev series, with as many
terms as the function needs ([EQ-APX-CHEB-001]). From then on it can be treated
like a number: added, multiplied, differentiated, integrated. All its roots and its
largest value are found, not only one near a first guess ([EQ-APX-CHEB-002]).

Main entry points:
    ``approximate``: a function as a ``ChebyshevSeries``.
    ``ChebyshevSeries``: arithmetic, ``derivative``, ``antiderivative``,
        ``integral``, ``roots``, ``extrema``.

Assumptions:
    A function that is smooth on the closed interval. An analytic function needs a
    number of terms proportional to the number of digits.

Common pitfalls:
    - A kink or a pole needs thousands of terms. Split the interval there;
      ``approximate`` refuses instead of returning a wrong polynomial.
    - Outside of the interval the polynomial grows without any relation to the
      function.

References:
    [EQ-APX-CHEB-001], [EQ-APX-CHEB-002], [REF-TREFETHEN-2019],
    [REF-BATTLES-TREFETHEN-2004].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, integer_at_least

__all__ = ["ApproximationError", "ChebyshevSeries", "approximate"]

Vector = tuple[float, ...]


@_source("REF-TREFETHEN-2019", where=None, relation="background")
class ApproximationError(ArithmeticError):
    """A function that no polynomial of moderate degree represents.

    References:
        [EQ-APX-CHEB-001], [REF-TREFETHEN-2019].

    """


@_equation("EQ-APX-CHEB-001")
def chebyshev_points(degree: int) -> list[float]:
    """Return the ``degree + 1`` extrema of the Chebyshev polynomial, from -1 to 1.

    References:
        [EQ-APX-CHEB-001]. The sine keeps the points symmetric.

    """
    if degree == 0:
        return [0.0]
    return [
        math.sin(math.pi * (2 * k - degree) / (2 * degree)) for k in range(degree + 1)
    ]


@_equation("EQ-APX-CHEB-001")
def coefficients_from_values(values: Sequence[float]) -> list[float]:
    """Return the Chebyshev coefficients of the interpolant at the extrema.

    References:
        [EQ-APX-CHEB-001]. A discrete cosine transform by its definition.

    """
    n = len(values) - 1
    if n == 0:
        return [float(values[0])]
    wave = [math.cos(math.pi * k / n) for k in range(2 * n)]
    turned = list(values)[::-1]
    turned[0] *= 0.5
    turned[n] *= 0.5
    found = [
        2.0 / n * math.fsum(v * wave[(j * k) % (2 * n)] for j, v in enumerate(turned))
        for k in range(n + 1)
    ]
    found[0] *= 0.5
    found[n] *= 0.5
    return found


class ChebyshevSeries:
    """A polynomial on an interval in the basis of Chebyshev.

    Args:
        low: Left end.
        high: Right end.
        coefficients: The coefficients, the constant first.

    References:
        [EQ-APX-CHEB-001], [REF-TREFETHEN-2019].

    """

    __slots__ = ("coefficients", "high", "low")

    @_equation("EQ-APX-CHEB-001")
    def __init__(self, low: float, high: float, coefficients: Sequence[float]) -> None:
        """Store the coefficients without zeros at the end.

        Raises:
            ValueError: If the interval is empty or a coefficient is not finite.

        References:
            [EQ-APX-CHEB-001]. No equation is evaluated.

        """
        self.low = finite_real(low, "low")
        self.high = finite_real(high, "high")
        if not self.low < self.high:
            raise ValueError("the interval is empty")
        kept = [float(c) for c in coefficients] or [0.0]
        if not all(map(math.isfinite, kept)):
            raise ValueError("coefficients must be finite")
        while len(kept) > 1 and kept[-1] == 0.0:
            kept.pop()
        self.coefficients: Vector = tuple(kept)

    @property
    @_equation("EQ-APX-CHEB-001")
    def degree(self) -> int:
        """Return the degree.

        References:
            [EQ-APX-CHEB-001]. No equation is evaluated.

        """
        return len(self.coefficients) - 1

    @_equation("EQ-APX-CHEB-001")
    def __call__(self, x: Any) -> Any:
        """Return the value at a point.

        Args:
            x: A number, or an operand of any other arithmetic of the library.

        References:
            [EQ-APX-CHEB-001]. The recurrence of Clenshaw.

        """
        z = (2.0 * x - (self.low + self.high)) / (self.high - self.low)
        after: Any = 0.0
        last: Any = 0.0
        for c in reversed(self.coefficients[1:]):
            last, after = c + 2.0 * z * last - after, last
        return self.coefficients[0] + z * last - after

    @_equation("EQ-APX-CHEB-001")
    def __repr__(self) -> str:
        """Return a short description.

        References:
            [EQ-APX-CHEB-001]. No equation is evaluated.

        """
        return f"ChebyshevSeries([{self.low}, {self.high}], degree={self.degree})"

    @_equation("EQ-APX-CHEB-001")
    def _with(self, coefficients: Sequence[float]) -> ChebyshevSeries:
        """Return a series on the same interval.

        References:
            [EQ-APX-CHEB-001]. No equation is evaluated.

        """
        return ChebyshevSeries(self.low, self.high, coefficients)

    @_equation("EQ-APX-CHEB-001")
    def _other(self, other: ChebyshevSeries | float) -> Vector:
        """Return the coefficients of a number or of a series on this interval.

        Raises:
            ValueError: If the intervals differ.

        References:
            [EQ-APX-CHEB-001]. No equation is evaluated.

        """
        if isinstance(other, ChebyshevSeries):
            if (other.low, other.high) != (self.low, self.high):
                raise ValueError("the series live on different intervals")
            return other.coefficients
        return (float(other),)

    @_equation("EQ-APX-CHEB-001")
    def __add__(self, other: ChebyshevSeries | float) -> ChebyshevSeries:
        """Return the sum.

        References:
            [EQ-APX-CHEB-001]. The coefficients are added.

        """
        a, b = self.coefficients, self._other(other)
        size = max(len(a), len(b))
        return self._with(
            [
                (a[k] if k < len(a) else 0.0) + (b[k] if k < len(b) else 0.0)
                for k in range(size)
            ]
        )

    __radd__ = __add__

    @_equation("EQ-APX-CHEB-001")
    def __neg__(self) -> ChebyshevSeries:
        """Return the negative.

        References:
            [EQ-APX-CHEB-001]. The coefficients change their sign.

        """
        return self._with([-c for c in self.coefficients])

    @_equation("EQ-APX-CHEB-001")
    def __sub__(self, other: ChebyshevSeries | float) -> ChebyshevSeries:
        """Return the difference.

        References:
            [EQ-APX-CHEB-001]. The coefficients are subtracted.

        """
        return self + (-other)

    @_equation("EQ-APX-CHEB-001")
    def __rsub__(self, other: float) -> ChebyshevSeries:
        """Return ``other - self``.

        References:
            [EQ-APX-CHEB-001]. The coefficients are subtracted.

        """
        return -self + other

    @_equation("EQ-APX-CHEB-001")
    def __mul__(self, other: ChebyshevSeries | float) -> ChebyshevSeries:
        """Return the product.

        References:
            [EQ-APX-CHEB-001]. ``T_m T_n = (T_(m+n) + T_|m-n|)/2``.

        """
        a, b = self.coefficients, self._other(other)
        found = [0.0] * (len(a) + len(b) - 1)
        for i, u in enumerate(a):
            for j, v in enumerate(b):
                found[i + j] += 0.5 * u * v
                found[abs(i - j)] += 0.5 * u * v
        return self._with(found)

    __rmul__ = __mul__

    @_equation("EQ-APX-CHEB-001")
    def derivative(self) -> ChebyshevSeries:
        """Return the derivative.

        References:
            [EQ-APX-CHEB-001]. ``d_(k-1) = d_(k+1) + 2 k c_k``.

        """
        n = self.degree
        found = [0.0] * (n + 2)
        for k in range(n, 0, -1):
            found[k - 1] = found[k + 1] + 2.0 * k * self.coefficients[k]
        found[0] *= 0.5
        scale = 2.0 / (self.high - self.low)
        return self._with([scale * d for d in found[: max(n, 1)]])

    @_equation("EQ-APX-CHEB-001")
    def antiderivative(self) -> ChebyshevSeries:
        """Return the integral from the left end to a point.

        References:
            [EQ-APX-CHEB-001]. ``C_k = (c_(k-1) - c_(k+1)) / (2 k)``.

        """
        c = [2.0 * self.coefficients[0], *self.coefficients[1:], 0.0, 0.0]
        half = 0.5 * (self.high - self.low)
        found = [0.0] + [
            half * (c[k - 1] - c[k + 1]) / (2.0 * k) for k in range(1, self.degree + 2)
        ]
        found[0] = math.fsum(-v if k % 2 == 0 else v for k, v in enumerate(found))
        return self._with(found)

    @_equation("EQ-APX-CHEB-001")
    def integral(self) -> float:
        """Return the integral over the interval.

        References:
            [EQ-APX-CHEB-001]. Odd terms have the integral zero.

        """
        terms = [
            2.0 * c / (1.0 - k * k)
            for k, c in enumerate(self.coefficients)
            if k % 2 == 0
        ]
        return 0.5 * (self.high - self.low) * math.fsum(terms)

    @_equation("EQ-APX-CHEB-001")
    def restricted(self, low: float, high: float) -> ChebyshevSeries:
        """Return the same polynomial on another interval.

        References:
            [EQ-APX-CHEB-001]. It is interpolated again, which is exact.

        """
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        points = chebyshev_points(self.degree)
        values = [float(self(middle + half * z)) for z in points]
        return ChebyshevSeries(low, high, coefficients_from_values(values))

    @_equation("EQ-APX-CHEB-002")
    @_source("REF-BATTLES-TREFETHEN-2004", where=None, relation="background")
    def roots(self) -> Vector:
        """Return all real roots in the interval in increasing order.

        A root of even multiplicity is found if the polynomial touches zero to
        rounding there. An interval on which the polynomial is zero to rounding is
        not reported.

        Raises:
            ArithmeticError: If the polynomial vanishes everywhere.

        Equation:
            [EQ-APX-CHEB-002].

        References:
            [EQ-APX-CHEB-002], [REF-BATTLES-TREFETHEN-2004].

        """
        if not any(self.coefficients):
            raise ArithmeticError("the polynomial is zero everywhere")
        noise = 4e-16 * (self.degree + 4) * math.fsum(map(abs, self.coefficients))
        width = self.high - self.low
        found: list[float] = []
        parts = [self]
        while parts:
            piece = parts.pop()
            low, high = piece.low, piece.high
            c = _trimmed(piece.coefficients, 0.25 * noise)
            rest = math.fsum(map(abs, c[1:]))
            if abs(c[0]) > rest + noise:
                continue
            if abs(c[0]) + rest <= noise or high - low <= 1e-9 * width:
                found += self._touching(0.5 * (low + high), noise)
                continue
            piece = ChebyshevSeries(low, high, c)
            d = piece.derivative().coefficients
            if abs(d[0]) > math.fsum(map(abs, d[1:])):
                a, b = float(self(low)), float(self(high))
                at_edge = (low == self.low and abs(a) <= noise) or (
                    high == self.high and abs(b) <= noise
                )
                if a * b <= 0.0 or at_edge:
                    found.append(_crossing(self, low, high))
                continue
            # A split away from the middle does not hit symmetric roots.
            middle = low + 0.4951 * (high - low)
            parts += [piece.restricted(middle, high), piece.restricted(low, middle)]
        found.sort()
        kept: list[float] = []
        for x in found:
            if not kept or x - kept[-1] > 1e-7 * width:
                kept.append(x)
        return tuple(kept)

    @_equation("EQ-APX-CHEB-002")
    def _touching(self, x: float, noise: float) -> list[float]:
        """Return the place where the polynomial touches zero, if it does.

        References:
            [EQ-APX-CHEB-002]. Away from the place the values must leave the level
            of rounding on both sides; on the edge of a flat part they do so on one
            side only.

        """
        width = self.high - self.low
        reach = 1e-8 * width
        while reach < 0.01 * width:
            low, high = max(self.low, x - reach), min(self.high, x + reach)
            left, right = abs(float(self(low))), abs(float(self(high)))
            if max(left, right) > 4.0 * noise:
                if (
                    min(left, right) <= 2.0 * noise
                    and self.low < low
                    and high < self.high
                ):
                    return []
                slope = self.derivative()
                if float(slope(low)) * float(slope(high)) < 0.0:
                    return [_crossing(slope, low, high)]
                return [x]
            reach *= 1.5
        return []

    @_equation("EQ-APX-CHEB-002")
    def extrema(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the place and value of the smallest and of the largest value.

        References:
            [EQ-APX-CHEB-002]. The ends and all roots of the derivative are
            compared.

        """
        slope = self.derivative()
        places = [self.low, self.high]
        if any(slope.coefficients):
            places += slope.roots()
        pairs = [(x, float(self(x))) for x in places]
        return min(pairs, key=lambda p: p[1]), max(pairs, key=lambda p: p[1])


@_equation("EQ-APX-CHEB-001")
def _trimmed(coefficients: Sequence[float], level: float) -> Vector:
    """Return the coefficients without a tail below a level.

    References:
        [EQ-APX-CHEB-001]. The constant stays.

    """
    size = len(coefficients)
    while size > 1 and abs(coefficients[size - 1]) <= level / len(coefficients):
        size -= 1
    return tuple(coefficients[:size])


@_equation("EQ-APX-CHEB-002")
def _crossing(piece: ChebyshevSeries, low: float, high: float) -> float:
    """Return the only root in an interval where the polynomial is monotone.

    References:
        [EQ-APX-CHEB-002]. The secant is replaced by a bisection when it is slow.

    """
    a, b = float(piece(low)), float(piece(high))
    if a * b >= 0.0:
        return low if abs(a) < abs(b) else high
    for k in range(200):
        x = (
            0.5 * (low + high)
            if k % 3 == 2 or a == b
            else low - a * (high - low) / (b - a)
        )
        if not low < x < high:
            x = 0.5 * (low + high)
            if not low < x < high:
                break
        y = float(piece(x))
        if y == 0.0:
            return x
        if (y < 0.0) == (a < 0.0):
            low, a = x, y
        else:
            high, b = x, y
    return low if abs(a) < abs(b) else high


@_equation("EQ-APX-CHEB-001")
@_source("REF-TREFETHEN-2019", where=None, relation="background")
@_source("REF-BATTLES-TREFETHEN-2004", where=None, relation="background")
def approximate(
    function: Callable[[float], float],
    low: float,
    high: float,
    *,
    tolerance: float = 1e-14,
    max_degree: int = 2048,
) -> ChebyshevSeries:
    """Return a function as a Chebyshev series of sufficient degree.

    The degree is doubled until the last coefficients are below the tolerance;
    values are used again. The tail is then cut.

    Args:
        function: The function. It is evaluated at the ends as well.
        low: Left end.
        high: Right end.
        tolerance: Size of the neglected coefficients relative to the largest one.
        max_degree: Largest degree.

    Returns:
        The series.

    Raises:
        ApproximationError: If the coefficients do not fall below the tolerance.
        ValueError: If an argument is out of range or a value is not finite.

    Equation:
        [EQ-APX-CHEB-001].

    References:
        [EQ-APX-CHEB-001], [REF-TREFETHEN-2019], [REF-BATTLES-TREFETHEN-2004].

    """
    integer_at_least(max_degree, "max_degree", 0)
    if not 0.0 < tolerance < 1.0 or max_degree < 16:
        raise ValueError("tolerance must lie in (0, 1) and max_degree be at least 16")
    a, b = finite_real(low, "low"), finite_real(high, "high")
    if not a < b:
        raise ValueError("the interval is empty")
    middle, half = 0.5 * (a + b), 0.5 * (b - a)
    n = 16
    values = [_checked(function, middle + half * z) for z in chebyshev_points(n)]
    while True:
        coefficients = coefficients_from_values(values)
        size = max(map(abs, coefficients))
        run = max(3, n // 8)
        tail = max(map(abs, coefficients[-run:]))
        if tail <= tolerance * size:
            level = max(tolerance, 2.0**-52) * size
            return ChebyshevSeries(a, b, _trimmed(coefficients, level * len(values)))
        if 2 * n > max_degree:
            raise ApproximationError(
                f"the function is not resolved with the degree {n}: the last "
                f"coefficients are {tail / size:.1e} of the largest one; split the "
                "interval at kinks and poles, or allow a larger tolerance"
            )
        n *= 2
        points = chebyshev_points(n)
        fresh = [_checked(function, middle + half * z) for z in points[1::2]]
        values = [values[k // 2] if k % 2 == 0 else fresh[k // 2] for k in range(n + 1)]


@_source("REF-TREFETHEN-2019", where=None, relation="background")
def _checked(function: Callable[[float], float], x: float) -> float:
    """Return a finite value of the function.

    Raises:
        ValueError: If the value is not finite.

    References:
        [REF-TREFETHEN-2019]. No mathematical equation is evaluated.

    """
    value = float(function(x))
    if not math.isfinite(value):
        raise ValueError(f"the function is not finite at {x}")
    return value
