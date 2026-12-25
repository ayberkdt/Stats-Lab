"""Power series in one variable with complex coefficients.

A program that is evaluated on ``z + dz`` returns the values of all derivatives of an
analytic function at the complex number ``z``. Functions of matrices need them at the
eigenvalues, which are complex for real matrices as well. The functions of
:class:`~uncertis.numerics.admath` accept these series, so the same program works for
real numbers, for real power series and here.

Main entry points:
    ``ComplexSeries``: the series with its arithmetic.
    ``complex_expansion``: Taylor coefficients of a function at a complex number.

Assumptions:
    The function is analytic at the number. The principal branches of ``log``, ``sqrt``
    and powers are used, as in :mod:`cmath`.

Common pitfalls:
    - ``abs``, comparisons and the real part are not analytic and are refused.
    - On the negative real axis ``log`` and ``sqrt`` take the value from above.

References:
    [EQ-DA-COMPLEX-001], [REF-GRIEWANK-WALTHER-2008], [REF-HIGHAM-2008].

"""

from __future__ import annotations

import cmath
from collections.abc import Callable, Sequence
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.numerics.autodiff.forward import _TapeOperand, _unsupported

__all__ = ["ComplexSeries", "complex_expansion"]

Terms = tuple[complex, ...]


class ComplexSeries(_TapeOperand):
    """The series ``c_0 + c_1 h + ... + c_p h^p`` with complex numbers ``c_k``.

    Args:
        coefficients: The numbers ``c_k``.

    References:
        [EQ-DA-COMPLEX-001], [REF-GRIEWANK-WALTHER-2008].

    """

    __slots__ = ("coefficients",)

    coefficients: Terms

    @_equation("EQ-DA-COMPLEX-001")
    def __init__(self, coefficients: Sequence[complex]) -> None:
        """Store the coefficients.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        if not coefficients:
            raise ValueError("a series needs at least one coefficient")
        self.coefficients = tuple(map(complex, coefficients))

    @_equation("EQ-DA-COMPLEX-001")
    def __repr__(self) -> str:
        """Return the coefficients as text.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        return f"ComplexSeries({self.coefficients!r})"

    @_equation("EQ-DA-COMPLEX-001")
    def __float__(self) -> float:
        """Refuse a conversion that would lose the derivatives.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        raise TypeError("a complex series is not a real number")

    @_equation("EQ-DA-COMPLEX-001")
    def __bool__(self) -> bool:
        """Return whether the constant term differs from zero.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        return self.coefficients[0] != 0.0

    @_equation("EQ-DA-COMPLEX-001")
    def _terms(self, other: Any) -> Terms | None:
        """Return the coefficients of an operand, or ``None`` for an unknown one.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        size = len(self.coefficients)
        if isinstance(other, ComplexSeries):
            if len(other.coefficients) != size:
                raise ValueError("the series have different orders")
            return other.coefficients
        if isinstance(other, int | float | complex) or hasattr(other, "__float__"):
            number = other if isinstance(other, complex) else float(other)
            return (complex(number), *(0.0j,) * (size - 1))
        return None

    @_equation("EQ-DA-COMPLEX-001")
    def __neg__(self) -> ComplexSeries:
        """Return ``-f``.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        return ComplexSeries([-c for c in self.coefficients])

    @_equation("EQ-DA-COMPLEX-001")
    def __pos__(self) -> ComplexSeries:
        """Return ``f``.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        return self

    @_equation("EQ-DA-COMPLEX-001")
    def __add__(self, other: object) -> Any:
        """Return ``f + g``.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        terms = self._terms(other)
        if terms is None:
            return NotImplemented
        return ComplexSeries(
            [a + b for a, b in zip(self.coefficients, terms, strict=True)]
        )

    __radd__ = __add__

    @_equation("EQ-DA-COMPLEX-001")
    def __sub__(self, other: object) -> Any:
        """Return ``f - g``.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        terms = self._terms(other)
        if terms is None:
            return NotImplemented
        return ComplexSeries(
            [a - b for a, b in zip(self.coefficients, terms, strict=True)]
        )

    @_equation("EQ-DA-COMPLEX-001")
    def __rsub__(self, other: object) -> Any:
        """Return ``g - f``.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        return (-self).__add__(other)

    @_equation("EQ-DA-COMPLEX-001")
    def __mul__(self, other: object) -> Any:
        """Return ``f g`` without the terms beyond the order.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        terms = self._terms(other)
        if terms is None:
            return NotImplemented
        return ComplexSeries(_product(self.coefficients, terms))

    __rmul__ = __mul__

    @_equation("EQ-DA-COMPLEX-001")
    def __truediv__(self, other: object) -> Any:
        """Return ``f / g``; the constant term of ``g`` must not be zero.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        terms = self._terms(other)
        if terms is None:
            return NotImplemented
        return ComplexSeries(_quotient(self.coefficients, terms))

    @_equation("EQ-DA-COMPLEX-001")
    def __rtruediv__(self, other: object) -> Any:
        """Return ``g / f``.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        terms = self._terms(other)
        if terms is None:
            return NotImplemented
        return ComplexSeries(_quotient(terms, self.coefficients))

    @_equation("EQ-DA-COMPLEX-001")
    def __pow__(self, other: object) -> Any:
        """Return ``f**p`` for a number or a series ``p``, on the principal branch.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        if isinstance(other, ComplexSeries):
            return ComplexSeries(
                _exp(_product(other.coefficients, _log(self.coefficients)))
            )
        if isinstance(other, int) or (isinstance(other, float) and other.is_integer()):
            return self._whole_power(int(other))
        terms = self._terms(other)
        if terms is None:
            return NotImplemented
        return ComplexSeries(_power(self.coefficients, terms[0]))

    @_equation("EQ-DA-COMPLEX-001")
    def __rpow__(self, other: object) -> Any:
        """Return ``a**f`` for a number ``a``.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        terms = self._terms(other)
        if terms is None:
            return NotImplemented
        return ComplexSeries(_exp(_product(self.coefficients, _log(terms))))

    @_equation("EQ-DA-COMPLEX-001")
    def _whole_power(self, exponent: int) -> ComplexSeries:
        """Return a power with a whole exponent from repeated squares.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        if exponent < 0:
            base = 1.0 / self
            exponent = -exponent
        else:
            base = self
        found = ComplexSeries((1.0, *(0.0,) * (len(self.coefficients) - 1)))
        while exponent:
            if exponent & 1:
                found = found * base
            exponent >>= 1
            if exponent:
                base = base * base
        return found

    @_equation("EQ-DA-COMPLEX-001")
    def _admath(self, name: str, arguments: tuple[Any, ...]) -> Any:
        """Evaluate a function of ``admath``.

        Raises:
            AutodiffUnsupportedError: If the function has no rule for complex numbers.

        References:
            [EQ-DA-COMPLEX-001]. No other equation is evaluated.

        """
        if name == "fsum":
            total: Any = 0.0
            for v in arguments:
                total = v + total
            return total
        rule = _RULES.get(name)
        if rule is None:
            raise _unsupported(f"admath.{name} of a ComplexSeries")
        return ComplexSeries(rule(self.coefficients))


@_equation("EQ-DA-COMPLEX-001")
@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def complex_expansion(
    function: Callable[[Any], Any], center: complex, order: int
) -> Terms:
    """Return ``f(c), f'(c), f''(c)/2, ...`` up to an order.

    Args:
        function: A program written with operators and ``admath``.
        center: The complex number ``c``.
        order: Largest degree.

    Raises:
        ValueError: If a number is missing or infinite.

    References:
        [EQ-DA-COMPLEX-001], [REF-GRIEWANK-WALTHER-2008].

    """
    finite_entries((center,), "center")
    if order < 0:
        raise ValueError("order must not be negative")
    variable = ComplexSeries((center, *(1.0, *(0.0,) * order)[:order]))
    found = function(variable)
    if isinstance(found, ComplexSeries):
        return found.coefficients
    return (complex(found), *(0.0j,) * order)


# --------------------------------------------------------------------------


@_equation("EQ-DA-COMPLEX-001")
def _product(a: Terms, b: Terms) -> Terms:
    """Return the product of two series.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    back = b[::-1]
    n = len(a)
    return tuple(sum(map(mul, a[: k + 1], back[n - 1 - k :])) for k in range(n))


@_equation("EQ-DA-COMPLEX-001")
def _quotient(a: Terms, b: Terms) -> Terms:
    """Return the quotient of two series.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    if b[0] == 0.0:
        raise ZeroDivisionError("a series is divided by one without a constant term")
    found: list[complex] = []
    for k, v in enumerate(a):
        rest = v - sum(found[j] * b[k - j] for j in range(k))
        found.append(rest / b[0])
    return tuple(found)


@_equation("EQ-DA-COMPLEX-001")
def _exp(a: Terms) -> Terms:
    """Return the exponential from ``y' = a' y``.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    found = [cmath.exp(a[0])]
    for k in range(1, len(a)):
        found.append(sum(j * a[j] * found[k - j] for j in range(1, k + 1)) / k)
    return tuple(found)


@_equation("EQ-DA-COMPLEX-001")
def _log(a: Terms) -> Terms:
    """Return the logarithm from ``a y' = a'``.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    if a[0] == 0.0:
        raise ValueError("the logarithm has no value at zero")
    found = [cmath.log(a[0])]
    for k in range(1, len(a)):
        rest = a[k] - sum(j * found[j] * a[k - j] for j in range(1, k)) / k
        found.append(rest / a[0])
    return tuple(found)


@_equation("EQ-DA-COMPLEX-001")
def _power(a: Terms, exponent: complex) -> Terms:
    """Return a power from ``a y' = p a' y``.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    if a[0] == 0.0:
        raise ValueError("a power that is not whole has no series at zero")
    found = [a[0] ** exponent]
    for k in range(1, len(a)):
        total = sum(
            (exponent * j - (k - j)) * a[j] * found[k - j] for j in range(1, k + 1)
        )
        found.append(total / (k * a[0]))
    return tuple(found)


@_equation("EQ-DA-COMPLEX-001")
def _sqrt(a: Terms) -> Terms:
    """Return the square root.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    if a[0] == 0.0 and len(a) == 1:
        return (0.0j,)
    found = _power(a, 0.5)
    return (cmath.sqrt(a[0]), *found[1:])


@_equation("EQ-DA-COMPLEX-001")
def _circular(a: Terms, sign: float) -> tuple[Terms, Terms]:
    """Return sine and cosine, or with ``sign = 1`` their hyperbolic relatives.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    if sign < 0.0:
        first, second = [cmath.sin(a[0])], [cmath.cos(a[0])]
    else:
        first, second = [cmath.sinh(a[0])], [cmath.cosh(a[0])]
    for k in range(1, len(a)):
        x = sum(j * a[j] * second[k - j] for j in range(1, k + 1)) / k
        y = sign * sum(j * a[j] * first[k - j] for j in range(1, k + 1)) / k
        first.append(x)
        second.append(y)
    return tuple(first), tuple(second)


@_equation("EQ-DA-COMPLEX-001")
def _integrated(start: complex, slope: Terms, a: Terms) -> Terms:
    """Return the series with a constant term and the derivative ``slope a'``.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    n = len(a)
    inner = tuple((k + 1) * a[k + 1] if k + 1 < n else 0.0j for k in range(n))
    whole = _product(slope, inner)
    return (start, *(whole[k - 1] / k for k in range(1, n)))


@_equation("EQ-DA-COMPLEX-001")
def _shifted(a: Terms, shift: complex) -> Terms:
    """Return the series with a number added.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    return (a[0] + shift, *a[1:])


@_equation("EQ-DA-COMPLEX-001")
def _atan(a: Terms) -> Terms:
    """Return the inverse tangent.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    one = (1.0 + 0.0j, *(0.0j,) * (len(a) - 1))
    return _integrated(
        cmath.atan(a[0]), _quotient(one, _shifted(_product(a, a), 1.0)), a
    )


@_equation("EQ-DA-COMPLEX-001")
def _asin(a: Terms) -> Terms:
    """Return the inverse sine.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    square = tuple(-v for v in _product(a, a))
    return _integrated(cmath.asin(a[0]), _power(_shifted(square, 1.0), -0.5), a)


@_equation("EQ-DA-COMPLEX-001")
def _acos(a: Terms) -> Terms:
    """Return the inverse cosine.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    return (cmath.acos(a[0]), *(-v for v in _asin(a)[1:]))


@_equation("EQ-DA-COMPLEX-001")
def _scaled(a: Terms, share: float) -> Terms:
    """Return the series times a number.

    References:
        [EQ-DA-COMPLEX-001]. No other equation is evaluated.

    """
    return tuple(share * v for v in a)


_RULES: dict[str, Callable[[Terms], Terms]] = {
    "exp": _exp,
    "expm1": lambda a: _shifted(_exp(a), -1.0),
    "log": _log,
    "log1p": lambda a: _log(_shifted(a, 1.0)),
    "log2": lambda a: _scaled(_log(a), 1.0 / cmath.log(2.0).real),
    "log10": lambda a: _scaled(_log(a), 1.0 / cmath.log(10.0).real),
    "sqrt": _sqrt,
    "sin": lambda a: _circular(a, -1.0)[0],
    "cos": lambda a: _circular(a, -1.0)[1],
    "tan": lambda a: _quotient(*_circular(a, -1.0)),
    "sinh": lambda a: _circular(a, 1.0)[0],
    "cosh": lambda a: _circular(a, 1.0)[1],
    "tanh": lambda a: _quotient(*_circular(a, 1.0)),
    "asin": _asin,
    "acos": _acos,
    "atan": _atan,
}
