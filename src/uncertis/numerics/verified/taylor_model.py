"""Taylor models: a polynomial with a proved bound of the rest.

A :class:`TaylorModel` encloses a function on a box by a polynomial in the
scaled variables ``s_i in [-1, 1]`` and an interval ``I``:

``f(c + r s)`` lies in ``p(s) + I`` for every ``s`` ([EQ-VER-TM-001]).

The polynomial keeps the dependence on the variables, also the nonlinear part
that an affine form loses; the interval holds only the terms above the order,
and the rounding errors. Its width shrinks like the power ``order + 1`` of the
size of the box. Two uses follow. The model of a complicated function is a
surrogate with a *proved* error, in contrast to one fitted to samples. And the
range of a function that cancels badly in interval arithmetic can be read from
its polynomial.

Main entry points:
    ``taylor_model``: the model of a function on a box.
    ``TaylorModel``: arithmetic, ``bound``, ``tight_bound``, ``evaluate``,
        ``polynomial`` and ``remainder``.
    ``taylor_model_variables``: the variables of a box as models.

Assumptions:
    The function is differentiable ``order + 1`` times on the box and written
    with operators and :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - The number of coefficients is ``C(n + p, p)``. Four variables at order six
      are 210.
    - The remainder belongs to the whole box. A smaller box needs a new model,
      not the old polynomial.

References:
    [EQ-VER-TM-001], [EQ-VER-TM-002], [EQ-VER-TM-003],
    [REF-MAKINO-BERZ-1999], [REF-BERZ-1999], [REF-FARIN-2002].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import lru_cache
from typing import Any, Final, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError, _TapeOperand
from uncertis.numerics.autodiff.graph import UNARY_FUNCTIONS, Program
from uncertis.numerics.autodiff.recurrences import univariate_coefficients
from uncertis.numerics.differential_algebra.monomials import monomial_basis
from uncertis.numerics.differential_algebra.series import TruncatedSeries
from uncertis.numerics.verified.affine import scalar_program
from uncertis.numerics.verified.interval import Interval, _coerce, _make, as_box
from uncertis.numerics.verified.roots import enclose_constant

__all__ = ["TaylorModel", "taylor_model", "taylor_model_variables"]

_UNIT: Final = 2.0**-53


@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def _size(values: Sequence[float]) -> float:
    """Return an upper bound of the sum of the absolute values.

    References:
        [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

    """
    return sum(map(abs, values)) * (1.0 + (len(values) + 2) * 2.0 * _UNIT)


@lru_cache(maxsize=64)
@_equation("EQ-VER-TM-003")
@_source("REF-FARIN-2002", where=None, relation="background")
def _bernstein_table(degree: int) -> tuple[tuple[Interval, ...], ...]:
    """Return the Bernstein coefficients of the powers of ``s`` on ``[-1, 1]``.

    Entry ``(j, k)`` is the coefficient ``j`` of ``s^k = (2 t - 1)^k`` with ``t``
    in ``[0, 1]``; it is computed exactly and enclosed.

    Equation:
        [EQ-VER-TM-003].

    References:
        [EQ-VER-TM-003], [REF-FARIN-2002].

    """
    return tuple(
        tuple(
            Interval(
                sum(
                    Fraction(
                        math.comb(k, i) * 2**i * (-1) ** (k - i) * math.comb(j, i),
                        math.comb(degree, i),
                    )
                    for i in range(min(j, k) + 1)
                )
            )
            for k in range(degree + 1)
        )
        for j in range(degree + 1)
    )


@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def _symmetric(radius: float) -> Interval:
    """Return ``[-r, r]``.

    References:
        [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

    """
    return _make(-radius, radius)


class TaylorModel(_TapeOperand):
    """A polynomial in ``s in [-1, 1]^n`` with an interval remainder.

    Args:
        polynomial: Coefficients in the scaled variables, as doubles.
        remainder: Interval that is added to the polynomial.

    References:
        [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

    """

    __slots__ = ("polynomial", "remainder")

    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def __init__(self, polynomial: TruncatedSeries, remainder: Interval) -> None:
        """Store the two parts.

        Raises:
            ValueError: If the coefficients are exact fractions, or if the
                basis limits the degree of single variables: the products
                that such a basis drops are not part of the bounds here.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        if polynomial.exact:
            raise ValueError("a Taylor model needs floating coefficients")
        if polynomial.basis.max_degrees is not None:
            raise ValueError("a Taylor model needs all monomials up to its order")
        self.polynomial = polynomial
        self.remainder = remainder

    @property
    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def value(self) -> float:  # type: ignore[override]
        """Return the constant coefficient.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        return float(self.polynomial.value)

    @property
    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def order(self) -> int:
        """Return the largest degree of the polynomial.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        return self.polynomial.order

    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def _constant(self, value: float) -> TruncatedSeries:
        """Return a constant polynomial of the same basis.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        return TruncatedSeries.constant(self.polynomial.basis, value)

    @_equation("EQ-VER-TM-002")
    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def polynomial_bound(self) -> Interval:
        """Return an enclosure of the values of the polynomial.

        For each variable the terms ``a s + b s^2`` are bounded together and
        exactly; every other monomial has values in ``[-1, 1]``, or ``[0, 1]``
        when all its exponents are even.

        Equation:
            [EQ-VER-TM-002].

        References:
            [EQ-VER-TM-002], [REF-MAKINO-BERZ-1999].

        """
        total = _make(0.0, 0.0)
        linear: dict[int, float] = {}
        square: dict[int, float] = {}
        for alpha, value in self._terms():
            degree = sum(alpha)
            if degree == 0:
                total = total + value
            elif degree <= 2 and max(alpha) == degree:
                (linear if degree == 1 else square)[alpha.index(degree)] = value
            elif all(a % 2 == 0 for a in alpha):
                total = total + _make(min(value, 0.0), max(value, 0.0))
            else:
                total = total + _symmetric(abs(value))
        for i in linear.keys() | square.keys():
            a, b = linear.get(i, 0.0), square.get(i, 0.0)
            ends = Interval(b) + _symmetric(abs(a))
            if abs(a) < 2.0 * abs(b):
                # The vertex -a/(2 b) lies inside; its value is -a^2/(4 b).
                ends = ends.hull(-(Interval(a).square() / (4.0 * Interval(b))))
            total = total + ends
        return total

    @_equation("EQ-VER-TM-001")
    def bound(self) -> Interval:
        """Return an enclosure of all values on the box.

        This is the fast bound that the arithmetic uses; :meth:`tight_bound` is
        sharper.

        References:
            [EQ-VER-TM-001]. The polynomial bound and the remainder are added.

        """
        return self.polynomial_bound() + self.remainder

    @_equation("EQ-VER-TM-003")
    @_source("REF-FARIN-2002", where=None, relation="background")
    def tight_bound(self, *, max_terms: int = 20_000) -> Interval:
        """Return a sharp enclosure of all values on the box.

        The values of a polynomial lie between its smallest and its largest
        Bernstein coefficient. The coefficients at the corners are values of
        the polynomial, so a monotone polynomial is bounded exactly up to
        rounding.

        Args:
            max_terms: Largest size of the tensor of coefficients. The fast
                bound is returned when the polynomial needs more.

        Equation:
            [EQ-VER-TM-003].

        References:
            [EQ-VER-TM-003], [REF-FARIN-2002].

        """
        terms = self._terms()
        n = self.polynomial.dimension
        degrees = [max((a[i] for a, _ in terms), default=0) for i in range(n)]
        fast = self.bound()
        if math.prod(d + 1 for d in degrees) > max_terms:
            return fast
        zero = _make(0.0, 0.0)
        tensor: dict[tuple[int, ...], Interval] = {
            alpha: _make(c, c) for alpha, c in terms
        }
        for axis, degree in enumerate(degrees):
            table = _bernstein_table(degree)
            moved: dict[tuple[int, ...], Interval] = {}
            for alpha, c in tensor.items():
                k = alpha[axis]
                for j in range(degree + 1):
                    key = (*alpha[:axis], j, *alpha[axis + 1 :])
                    moved[key] = moved.get(key, zero) + table[j][k] * c
            tensor = moved
        values = list(tensor.values()) or [zero]
        hull = _make(min(v.lo for v in values), max(v.hi for v in values))
        both = (hull + self.remainder).intersection(fast)
        return fast if both is None else both

    @_equation("EQ-VER-TM-001")
    def evaluate(self, scaled: Sequence[object]) -> Interval:
        """Return an enclosure of the value at a point or on a smaller box.

        Args:
            scaled: One number or interval in ``[-1, 1]`` per variable.

        Raises:
            ValueError: If a coordinate leaves ``[-1, 1]``.

        References:
            [EQ-VER-TM-001]. The polynomial is run on intervals.

        """
        point = as_box(scaled, "scaled")
        if len(point) != self.polynomial.dimension:
            raise ValueError("one coordinate per variable is needed")
        if any(v.magnitude > 1.0 for v in point):
            raise ValueError("scaled coordinates must lie in [-1, 1]")
        total = self.remainder
        for alpha, c in self._terms():
            term = Interval(c)
            for v, a in zip(point, alpha, strict=True):
                if a:
                    term = term * v**a
            total = total + term
        return total

    # -- arithmetic -----------------------------------------------------------

    @_equation("EQ-VER-TM-001")
    def _plus(self, other: object, sign: float) -> TaylorModel | None:
        """Return ``self + sign other``, or ``None`` for an unknown operand.

        A sum of two coefficients has an error of at most ``2**-53`` of its
        size.

        References:
            [EQ-VER-TM-001]. The coefficients are added.

        """
        if isinstance(other, TaylorModel):
            poly = (
                self.polynomial + other.polynomial
                if sign > 0.0
                else self.polynomial - other.polynomial
            )
            lost = _UNIT * _size(cast(Sequence[float], poly._values))
            rest = self.remainder + other.remainder * sign
            return TaylorModel(poly, rest + _symmetric(lost * (1.0 + 4.0 * _UNIT)))
        operand = _coerce(other)
        if operand is None:
            return None
        middle = operand.midpoint
        shifted = Interval(float(self.polynomial.value)) + sign * Interval(middle)
        poly = self.polynomial + (shifted.midpoint - float(self.polynomial.value))
        # Whatever constant the sum of the series holds, the rest covers it.
        rest = shifted - float(poly.value) + (operand - middle) * sign
        return TaylorModel(poly, self.remainder + rest)

    @_equation("EQ-VER-TM-001")
    def __add__(self, other: object) -> TaylorModel:
        """Return the sum.

        References:
            [EQ-VER-TM-001]. The coefficients are added.

        """
        result = self._plus(other, 1.0)
        return NotImplemented if result is None else result

    __radd__ = __add__

    @_equation("EQ-VER-TM-001")
    def __sub__(self, other: object) -> TaylorModel:
        """Return the difference.

        References:
            [EQ-VER-TM-001]. The coefficients are subtracted.

        """
        result = self._plus(other, -1.0)
        return NotImplemented if result is None else result

    @_equation("EQ-VER-TM-001")
    def __neg__(self) -> TaylorModel:
        """Return the negative, which is exact.

        References:
            [EQ-VER-TM-001]. The coefficients change their sign.

        """
        return TaylorModel(-self.polynomial, -self.remainder)

    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def __pos__(self) -> TaylorModel:
        """Return the model itself.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        return self

    @_equation("EQ-VER-TM-001")
    def __rsub__(self, other: object) -> TaylorModel:
        """Return ``other - self``.

        References:
            [EQ-VER-TM-001]. The coefficients are subtracted.

        """
        return (-self) + other

    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def _degrees(self) -> list[float]:
        """Return the sums of the absolute coefficients of each degree.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        sums: list[list[float]] = [[] for _ in range(self.order + 1)]
        series = self.polynomial
        degrees = series.basis.degrees
        for position, c in zip(series._positions, series._values, strict=True):
            sums[degrees[position]].append(cast(float, c))
        return [_size(s) if s else 0.0 for s in sums]

    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def _terms(self) -> list[tuple[tuple[int, ...], float]]:
        """Return the exponents and the coefficient of every stored monomial.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        series = self.polynomial
        exponents = series.basis.exponents
        return [
            (exponents[position], cast(float, c))
            for position, c in zip(series._positions, series._values, strict=True)
        ]

    @_equation("EQ-VER-TM-001")
    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def __mul__(self, other: object) -> TaylorModel:
        """Return the product.

        The products of terms above the order are bounded degree by degree and
        go to the remainder, together with the rounding error of the
        coefficients: each is a sum of at most ``m`` products, so its error is
        at most ``m 2**-53 / (1 - m 2**-53)`` of the sum of their sizes.

        Equation:
            [EQ-VER-TM-001].

        References:
            [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

        """
        if isinstance(other, TaylorModel):
            poly = self.polynomial * other.polynomial
            left, right = self._degrees(), other._degrees()
            top = self.order
            beyond = 0.0
            for i, u in enumerate(left):
                if u:
                    beyond += u * sum(right[max(top - i + 1, 0) :])
            count = min(self.polynomial.stored_terms, other.polynomial.stored_terms) + 2
            rounding = 2.0 * count * _UNIT * sum(left) * sum(right)
            slack = 1.0 + (4.0 * top + 64.0) * _UNIT
            rest = _symmetric((beyond + rounding) * slack + 1e-300)
            if other.remainder.hi != 0.0 or other.remainder.lo != 0.0:
                rest = rest + self.polynomial_bound() * other.remainder
            if self.remainder.hi != 0.0 or self.remainder.lo != 0.0:
                rest = rest + other.polynomial_bound() * self.remainder
                rest = rest + self.remainder * other.remainder
            return TaylorModel(poly, rest)
        operand = _coerce(other)
        if operand is None:
            return NotImplemented
        middle = operand.midpoint
        size = sum(self._degrees())
        poly = self.polynomial * middle
        rest = self.remainder * operand
        if middle not in (0.0, 1.0, -1.0):
            rest = rest + _symmetric(size * abs(middle) * _UNIT * 1.000001 + 1e-300)
        if operand.lo < operand.hi:
            rest = rest + self.polynomial_bound() * (operand - middle)
        return TaylorModel(poly, rest)

    __rmul__ = __mul__

    @_equation("EQ-VER-TM-001")
    def square(self) -> TaylorModel:
        """Return the square.

        References:
            [EQ-VER-TM-001]. The product with itself is evaluated.

        """
        return self * self

    @_equation("EQ-VER-TM-001")
    def __truediv__(self, other: object) -> TaylorModel:
        """Return the quotient.

        Raises:
            ZeroDivisionError: If the divisor may be zero.

        References:
            [EQ-VER-TM-001]. The product with the reciprocal is evaluated.

        """
        if isinstance(other, TaylorModel):
            return self * other._apply(scalar_program("reciprocal"))
        operand = _coerce(other)
        if operand is None:
            return NotImplemented
        return self * (1.0 / operand)

    @_equation("EQ-VER-TM-001")
    def __rtruediv__(self, other: object) -> TaylorModel:
        """Return ``other / self``.

        References:
            [EQ-VER-TM-001]. The product with the reciprocal is evaluated.

        """
        operand = _coerce(other)
        if operand is None:
            return NotImplemented
        return self._apply(scalar_program("reciprocal")) * operand

    @_equation("EQ-VER-TM-001")
    def __pow__(self, exponent: object) -> TaylorModel:
        """Return the power for a constant real exponent.

        References:
            [EQ-VER-TM-001]. Products or the series of the power are evaluated.

        """
        if isinstance(exponent, bool) or not isinstance(exponent, int | float):
            return NotImplemented
        if exponent == int(exponent) and 0 <= exponent <= 64:
            n = int(exponent)
            if n == 0:
                return TaylorModel(self._constant(1.0), _make(0.0, 0.0))
            half = self if n == 1 else self ** (n // 2)
            if n == 1:
                return self
            return half * half * self if n % 2 else half * half
        return self._apply(scalar_program("power", float(exponent)))

    @_equation("EQ-VER-TM-001")
    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def _apply(self, program: Program) -> TaylorModel:
        """Return the model of a function of this model.

        With the constant coefficient ``c`` and ``h`` for the rest, ``f(c + h)``
        is the Taylor polynomial of ``f`` at ``c`` in ``h`` plus the coefficient
        of order ``p + 1`` on the whole range, times ``h^(p + 1)``.

        Equation:
            [EQ-VER-TM-001].

        References:
            [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

        """
        centre = float(self.polynomial.value)
        rest = TaylorModel(self.polynomial - centre, self.remainder)
        # The subtraction of the constant from itself is exact.
        spread = rest.bound()
        order = self.order
        near = univariate_coefficients(
            program, _make(centre, centre), order, constant=enclose_constant
        )[0]
        far = univariate_coefficients(
            program, centre + spread.hull(0.0), order + 1, constant=enclose_constant
        )[0]
        coefficients = [enclose_constant(c) for c in near]
        result = TaylorModel(self._constant(0.0), _make(0.0, 0.0)) + coefficients[-1]
        for c in reversed(coefficients[:-1]):
            result = result * rest + c
        if len(far) > order + 1:
            tail = enclose_constant(far[order + 1]) * spread ** (order + 1)
            result = result + tail
        return result

    @_equation("EQ-VER-TM-001")
    def __abs__(self) -> TaylorModel:
        """Return the absolute value where the sign is known.

        Raises:
            ValueError: If the values may change their sign.

        References:
            [EQ-VER-TM-001]. The sign is taken from the bound.

        """
        whole = self.bound()
        if whole.lo >= 0.0:
            return self
        if whole.hi <= 0.0:
            return -self
        raise ValueError("abs of a Taylor model whose values change their sign")

    @_equation("EQ-VER-TM-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Evaluate ``admath.<name>(*arguments)`` on Taylor models.

        Raises:
            AutodiffUnsupportedError: For a function without an enclosure.

        References:
            [EQ-VER-TM-001]. The series of the function is evaluated.

        """
        models = []
        for argument in arguments:
            if isinstance(argument, TaylorModel):
                models.append(argument)
                continue
            operand = _coerce(argument)
            if operand is None:
                raise AutodiffUnsupportedError(f"admath.{name}: unsupported operand")
            models.append(TaylorModel(self._constant(0.0), _make(0.0, 0.0)) + operand)
        if name in UNARY_FUNCTIONS:
            return models[0]._apply(scalar_program(name))
        if name == "fabs":
            return abs(models[0])
        if name in ("fsum", "hypot"):
            total = TaylorModel(self._constant(0.0), _make(0.0, 0.0))
            for model in models:
                total = total + (model if name == "fsum" else model * model)
            return total if name == "fsum" else total._apply(scalar_program("sqrt"))
        if name == "atan2" and models[1].bound().lo > 0.0:
            return (models[0] / models[1])._apply(scalar_program("atan"))
        raise AutodiffUnsupportedError(f"admath.{name} has no Taylor model here")

    @_equation("EQ-VER-TM-001")
    def __lt__(self, other: object) -> bool:
        """Return whether all values are smaller; raise when undecided.

        References:
            [EQ-VER-TM-001]. The bound of the difference is evaluated.

        """
        return (self - other).bound() < 0.0

    @_equation("EQ-VER-TM-001")
    def __gt__(self, other: object) -> bool:
        """Return whether all values are larger; raise when undecided.

        References:
            [EQ-VER-TM-001]. The bound of the difference is evaluated.

        """
        return (self - other).bound() > 0.0

    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def __repr__(self) -> str:
        """Return the order, the number of coefficients and the remainder.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        return (
            f"TaylorModel(order={self.order}, "
            f"coefficients={self.polynomial.stored_terms}, "
            f"remainder={self.remainder})"
        )


@_equation("EQ-VER-TM-001")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def taylor_model_variables(
    box: Sequence[object], order: int
) -> tuple[TaylorModel, ...]:
    """Return the coordinates of a box as Taylor models ``c_i + r_i s_i``.

    Args:
        box: One interval or ``(lo, hi)`` pair per variable.
        order: Largest degree of the polynomials.

    Raises:
        ValueError: If a side of the box is unbounded.

    Equation:
        [EQ-VER-TM-001].

    References:
        [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

    """
    sides = as_box(box)
    if any(math.isinf(v.lo) or math.isinf(v.hi) for v in sides):
        raise ValueError("a Taylor model needs a bounded box")
    n = len(sides)
    basis = monomial_basis(n, integer_at_least(order, "order"))
    models = []
    for i, side in enumerate(sides):
        unit = tuple(1 if j == i else 0 for j in range(n))
        series = TruncatedSeries(basis, {(0,) * n: side.midpoint, unit: side.radius})
        models.append(TaylorModel(series, _make(0.0, 0.0)))
    return tuple(models)


@_equation("EQ-VER-TM-001")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def taylor_model(
    function: Callable[[tuple[Any, ...]], Any], box: Sequence[object], order: int
) -> Any:
    """Return a polynomial with a proved error for a function on a box.

    Args:
        function: Written with operators and :class:`~uncertis.numerics.admath`.
        box: One interval or ``(lo, hi)`` pair per variable.
        order: Largest degree of the polynomial.

    Returns:
        A :class:`TaylorModel`, or a tuple of them for a vector function. A
        constant value is returned as it is.

    Raises:
        ValueError: If the box leaves the domain of an operation.
        ZeroDivisionError: If a divisor may be zero on the box.

    Equation:
        [EQ-VER-TM-001].

    References:
        [EQ-VER-TM-001], [REF-MAKINO-BERZ-1999].

    """
    result = function(taylor_model_variables(box, order))
    return tuple(result) if isinstance(result, Sequence) else result
