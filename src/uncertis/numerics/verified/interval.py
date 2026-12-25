"""Interval arithmetic with outward rounding.

An :class:`Interval` is the closed set of the real numbers between two
doubles. Every operation returns an interval that contains the result for
*all* pairs of numbers of its operands, rounding included, so the value of a
program on intervals contains the values of the program on all points of its
inputs ([EQ-VER-INT-001]). A statement such as "``f`` has no zero in this box"
is then a proof and not an observation at sampled points.

Sums and differences are rounded only when they are not exact; products and
quotients are widened by one step in each direction; elementary functions are
those of :mod:`uncertis.numerics.verified._elementary`, whose error is proved
and does not rest on the C library.

Main entry points:
    ``Interval``: the operators, ``abs``, integer and real powers, and every
        function of :class:`~uncertis.numerics.admath` with a rule.
    ``Interval.parse``: an enclosure of a decimal number such as ``"0.1"``.
    ``extended_quotient``: the quotient by an interval that contains zero.
    ``evaluate_enclosure``: a function on a box, by intervals.

Assumptions:
    Doubles are IEEE 754 binary64 numbers with rounding to nearest, which
    CPython provides on every supported platform.

Common pitfalls:
    - ``Interval(0.1)`` is the double nearest to one tenth, which is not one
      tenth. ``Interval.parse("0.1")`` contains one tenth.
    - The enclosure depends on how a function is written: on ``[-1, 1]``,
      ``x * x`` of two *different* variables is ``[-1, 1]`` and ``x - x`` is
      ``[-2, 2]``, because each occurrence is treated as its own quantity.
      Smaller boxes, a mean-value form, affine forms or Taylor models reduce
      this effect.
    - A comparison that holds for some points and fails for others raises
      :class:`UndecidedComparisonError`; no branch is taken by chance.

References:
    [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009], [REF-RUMP-2010].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from math import nextafter
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError, _TapeOperand
from uncertis.numerics.verified import _elementary as elementary

__all__ = [
    "Interval",
    "UndecidedComparisonError",
    "enclose_constant",
    "evaluate_enclosure",
    "extended_quotient",
]

_INF: Final = math.inf
_LARGEST: Final = elementary._LARGEST


class UndecidedComparisonError(ValueError):
    """A comparison is true for some points of an interval and false for others.

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _make(lo: float, hi: float) -> Interval:
    """Build an interval without validation (internal fast path).

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No mathematical equation is evaluated.

    """
    result: Interval = object.__new__(Interval)
    result.lo = lo
    result.hi = hi
    return result


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _number_bounds(value: object) -> tuple[float, float] | None:
    """Return doubles around a real number, or ``None`` for another type.

    Raises:
        ValueError: If the number is not a number.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No mathematical equation is evaluated.

    """
    if isinstance(value, float):
        if value != value:
            raise ValueError("an interval bound must not be nan")
        return value, value
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if -9007199254740992 <= value <= 9007199254740992:
            return float(value), float(value)
        return elementary.round_down(value, 0), elementary.round_up(value, 0)
    if isinstance(value, Fraction):
        return elementary.fraction_bounds(value)
    return None


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _coerce(value: object) -> Interval | None:
    """Return an operand as an interval, or ``None`` for another type.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No mathematical equation is evaluated.

    """
    if isinstance(value, Interval):
        return value
    bounds = _number_bounds(value)
    return None if bounds is None else _make(*bounds)


@_equation("EQ-VER-INT-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _add_down(a: float, b: float) -> float:
    """Return the largest double that is at most ``a + b``.

    The rounding error of a sum of doubles is a double and is found by six
    operations; its sign tells whether the rounded sum has to move. Beside the
    largest double one of these operations can overflow although the sum does
    not; the error is then unknown, and the sum moves in any case.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-RUMP-2010].

    """
    s = a + b
    z = s - a
    error = (a - (s - z)) + (b - z)
    if 0.0 <= error < _INF:
        return s
    if a - a == 0.0 and b - b == 0.0:
        return nextafter(s, -_INF)
    return s if s == s else -_INF


@_equation("EQ-VER-INT-001")
def _add_up(a: float, b: float) -> float:
    """Return the smallest double that is at least ``a + b``.

    References:
        [EQ-VER-INT-001]. The sum is rounded upward.

    """
    return -_add_down(-a, -b)


@_equation("EQ-VER-INT-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _product_bounds(a: float, b: float, c: float, d: float) -> tuple[float, float]:
    """Return bounds of ``[a, b] [c, d]`` when a factor is zero or infinite.

    A product with the factor zero is zero, also beside an infinite bound.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    lo, hi = _INF, -_INF
    for x in (a, b):
        for y in (c, d):
            if x == 0.0 or y == 0.0:
                lo, hi = min(lo, 0.0), max(hi, 0.0)
            else:
                p = x * y
                lo = min(lo, nextafter(p, -_INF))
                hi = max(hi, nextafter(p, _INF))
    return lo, hi


class Interval(_TapeOperand):
    """The closed interval ``[lo, hi]`` of real numbers.

    Args:
        lo: Lower bound, or the number itself when ``hi`` is omitted. An
            ``int`` or a ``Fraction`` that is not a double is rounded outward.
        hi: Upper bound; it may be infinite.

    Attributes:
        lo: Lower bound as a double.
        hi: Upper bound as a double.

    Raises:
        TypeError: If a bound is not a real number.
        ValueError: If a bound is not a number or ``lo > hi``.

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """

    __slots__ = ("hi", "lo")

    lo: float
    hi: float

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __init__(self, lo: object, hi: object = None) -> None:
        """Validate the bounds and round them outward to doubles.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        low = _number_bounds(lo)
        high = low if hi is None else _number_bounds(hi)
        if low is None or high is None:
            raise TypeError("interval bounds must be real numbers")
        if low[0] > high[1] or low[0] == _INF or high[1] == -_INF:
            raise ValueError(f"interval needs lo <= hi, got {lo} and {hi}")
        self.lo = low[0]
        self.hi = high[1]

    @classmethod
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def parse(cls, text: str) -> Interval:
        """Return the smallest interval around a decimal number or fraction.

        Args:
            text: For example ``"0.1"``, ``"1.5e-3"``, ``"2/3"`` or
                ``"[0.1, 0.2]"``.

        Raises:
            ValueError: If the text is not a number.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        body = text.strip()
        if body.startswith("[") and body.endswith("]"):
            parts = body[1:-1].split(",")
            if len(parts) != 2:
                raise ValueError(f"not an interval: {text!r}")
            return cls(Fraction(parts[0].strip()), Fraction(parts[1].strip()))
        return cls(Fraction(body))

    @classmethod
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def pi(cls) -> Interval:
        """Return the smallest interval around ``pi``.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return _make(*elementary.acos_bounds(-1.0))

    # -- properties of the set ------------------------------------------------

    @property
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def midpoint(self) -> float:
        """Return a double inside the interval, close to its centre.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        if self.lo == -_INF or self.hi == _INF:
            if self.lo == -_INF and self.hi == _INF:
                return 0.0
            return -_LARGEST if self.lo == -_INF else _LARGEST
        middle = 0.5 * self.lo + 0.5 * self.hi
        return min(max(middle, self.lo), self.hi)

    @property
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def value(self) -> float:  # type: ignore[override]
        """Return the midpoint, which the predicates of ``admath`` read.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return self.midpoint

    @property
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def radius(self) -> float:
        """Return a bound of the distance from the midpoint to any point.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        middle = self.midpoint
        return max(_add_up(self.hi, -middle), _add_up(middle, -self.lo))

    @property
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def width(self) -> float:
        """Return ``hi - lo``, rounded upward.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return _add_up(self.hi, -self.lo)

    @property
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def magnitude(self) -> float:
        """Return the largest absolute value.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return max(-self.lo, self.hi)

    @property
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def mignitude(self) -> float:
        """Return the smallest absolute value, zero when zero is inside.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return max(0.0, self.lo, -self.hi)

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def contains(self, other: object) -> bool:
        """Tell whether a number or every point of an interval lies inside.

        A ``Fraction`` or a large ``int`` is compared exactly.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        if isinstance(other, Interval):
            return self.lo <= other.lo and other.hi <= self.hi
        if isinstance(other, int | float | Fraction):
            return bool(self.lo <= other <= self.hi)
        raise TypeError("contains needs a real number or an Interval")

    __contains__ = contains

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def interior_contains(self, other: Interval) -> bool:
        """Tell whether another interval lies inside without its bounds touching.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return (self.lo < other.lo or self.lo == -_INF) and (
            other.hi < self.hi or self.hi == _INF
        )

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def intersection(self, other: Interval) -> Interval | None:
        """Return the common points, or ``None`` when there are none.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        lo, hi = max(self.lo, other.lo), min(self.hi, other.hi)
        return _make(lo, hi) if lo <= hi else None

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def hull(self, other: object) -> Interval:
        """Return the smallest interval with all points of both operands.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        operand = _coerce(other)
        if operand is None:
            raise TypeError("hull needs a real number or an Interval")
        return _make(min(self.lo, operand.lo), max(self.hi, operand.hi))

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def bisect(self) -> tuple[Interval, Interval]:
        """Return the two halves, which share the midpoint.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        middle = self.midpoint
        return _make(self.lo, middle), _make(middle, self.hi)

    @_source("REF-RUMP-2010", where=None, relation="background")
    def inflate(self, relative: float = 0.1, absolute: float = 0.0) -> Interval:
        """Return a larger interval, as the tests of existence need it.

        Args:
            relative: Growth of each side in units of the width.
            absolute: Growth added to it; at least one step is always added.

        Raises:
            ValueError: If a number is missing.

        References:
            [REF-RUMP-2010]. No mathematical equation is evaluated.

        """
        known_number(relative, "relative")
        known_number(absolute, "absolute")
        growth = relative * self.width + absolute
        return _make(
            nextafter(_add_down(self.lo, -growth), -_INF),
            nextafter(_add_up(self.hi, growth), _INF),
        )

    # -- arithmetic -----------------------------------------------------------

    @_equation("EQ-VER-INT-001")
    def __add__(self, other: object) -> Interval:
        """Return the set of all sums.

        References:
            [EQ-VER-INT-001]. The bounds of the sum are evaluated.

        """
        if other.__class__ is not Interval:
            other = _coerce(other)
            if other is None:
                return NotImplemented
        right = other
        return _make(_add_down(self.lo, right.lo), _add_up(self.hi, right.hi))

    __radd__ = __add__

    @_equation("EQ-VER-INT-001")
    def __neg__(self) -> Interval:
        """Return the set of all negatives.

        References:
            [EQ-VER-INT-001]. The bounds are exchanged.

        """
        return _make(-self.hi, -self.lo)

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __pos__(self) -> Interval:
        """Return the interval itself.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return self

    @_equation("EQ-VER-INT-001")
    def __sub__(self, other: object) -> Interval:
        """Return the set of all differences.

        References:
            [EQ-VER-INT-001]. The bounds of the difference are evaluated.

        """
        if other.__class__ is not Interval:
            other = _coerce(other)
            if other is None:
                return NotImplemented
        right = other
        return _make(_add_down(self.lo, -right.hi), _add_up(self.hi, -right.lo))

    @_equation("EQ-VER-INT-001")
    def __rsub__(self, other: object) -> Interval:
        """Return the set of all differences ``other - self``.

        References:
            [EQ-VER-INT-001]. The bounds of the difference are evaluated.

        """
        left = _coerce(other)
        return NotImplemented if left is None else left - self

    @_equation("EQ-VER-INT-001")
    def __mul__(self, other: object) -> Interval:
        """Return the set of all products.

        References:
            [EQ-VER-INT-001]. The bounds of the product are evaluated.

        """
        if other.__class__ is not Interval:
            other = _coerce(other)
            if other is None:
                return NotImplemented
        right = other
        a, b, c, d = self.lo, self.hi, right.lo, right.hi
        if a >= 0.0:
            if c >= 0.0:
                lo, hi = a * c, b * d
            elif d <= 0.0:
                lo, hi = b * c, a * d
            else:
                lo, hi = b * c, b * d
        elif b <= 0.0:
            if c >= 0.0:
                lo, hi = a * d, b * c
            elif d <= 0.0:
                lo, hi = b * d, a * c
            else:
                lo, hi = a * d, a * c
        elif c >= 0.0:
            lo, hi = a * d, b * d
        elif d <= 0.0:
            lo, hi = b * c, a * c
        else:
            lo, hi = min(a * d, b * c), max(a * c, b * d)
        if lo == 0.0 or hi == 0.0 or lo != lo or hi != hi:
            return _make(*_product_bounds(a, b, c, d))
        return _make(nextafter(lo, -_INF), nextafter(hi, _INF))

    __rmul__ = __mul__

    @_equation("EQ-VER-INT-001")
    def __truediv__(self, other: object) -> Interval:
        """Return the set of all quotients.

        Raises:
            ZeroDivisionError: If the divisor contains zero; see
                :func:`extended_quotient`.

        References:
            [EQ-VER-INT-001]. The bounds of the quotient are evaluated.

        """
        right = _coerce(other)
        if right is None:
            return NotImplemented
        a, b, c, d = self.lo, self.hi, right.lo, right.hi
        if c <= 0.0 <= d:
            raise ZeroDivisionError(f"division by an interval with zero: {right}")
        if d < 0.0:
            a, b, c, d = -b, -a, -d, -c
        lo = 0.0 if a == 0.0 else nextafter(a / (d if a > 0.0 else c), -_INF)
        hi = 0.0 if b == 0.0 else nextafter(b / (c if b > 0.0 else d), _INF)
        if lo != lo:  # infinite over infinite
            lo = 0.0 if a > 0.0 else -_INF
        if hi != hi:
            hi = 0.0 if b < 0.0 else _INF
        return _make(lo, hi)

    @_equation("EQ-VER-INT-001")
    def __rtruediv__(self, other: object) -> Interval:
        """Return the set of all quotients ``other / self``.

        References:
            [EQ-VER-INT-001]. The bounds of the quotient are evaluated.

        """
        left = _coerce(other)
        return NotImplemented if left is None else left / self

    @_equation("EQ-VER-INT-001")
    def square(self) -> Interval:
        """Return the set of all squares, which is never negative.

        References:
            [EQ-VER-INT-001]. The bounds of the square are evaluated.

        """
        small, large = self.mignitude, self.magnitude
        lo = nextafter(small * small, 0.0) if small else 0.0
        return _make(lo, nextafter(large * large, _INF) if large else 0.0)

    @_equation("EQ-VER-INT-001")
    def __pow__(self, exponent: object) -> Interval:
        """Return the set of all powers.

        An integer exponent accepts every base; a real exponent needs a base
        that is not negative, and a base that is positive when the exponent is
        negative.

        Raises:
            ValueError: If the base leaves the domain of the power.
            ZeroDivisionError: If the exponent is negative and the base
                contains zero.

        References:
            [EQ-VER-INT-001]. The bounds of the power are evaluated.

        """
        if isinstance(exponent, float) and exponent.is_integer():
            exponent = int(exponent)
        if isinstance(exponent, int) and not isinstance(exponent, bool):
            return _integer_power(self, exponent)
        if isinstance(exponent, float):
            return _real_power(self, exponent)
        power = _coerce(exponent)
        if power is None:
            return NotImplemented
        return _exponential(power * _logarithm(self))

    @_equation("EQ-VER-INT-001")
    def __rpow__(self, base: object) -> Interval:
        """Return the set of all powers ``base**self`` for a positive base.

        References:
            [EQ-VER-INT-001]. The bounds of the power are evaluated.

        """
        left = _coerce(base)
        if left is None:
            return NotImplemented
        return _exponential(self * _logarithm(left))

    @_equation("EQ-VER-INT-001")
    def __abs__(self) -> Interval:
        """Return the set of all absolute values.

        References:
            [EQ-VER-INT-001]. The bounds are the mignitude and the magnitude.

        """
        return _make(self.mignitude, self.magnitude)

    @_equation("EQ-VER-INT-001")
    def sign(self) -> Interval:
        """Return the hull of the signs; ``[-1, 1]`` when zero is inside.

        This is the slope of ``abs``, for which every value between the two
        one-sided slopes has to be kept at zero.

        References:
            [EQ-VER-INT-001]. The bounds of the sign are evaluated.

        """
        if self.lo > 0.0:
            return _make(1.0, 1.0)
        if self.hi < 0.0:
            return _make(-1.0, -1.0)
        return _make(-1.0, 1.0)

    @_equation("EQ-VER-INT-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Evaluate ``admath.<name>(*arguments)`` on intervals.

        Raises:
            AutodiffUnsupportedError: For a function without an enclosure
                (``lgamma``, ``digamma``, ``trigamma``).
            ValueError: If an argument leaves the domain of the function.

        References:
            [EQ-VER-INT-001]. The bounds of the function are evaluated.

        """
        operands = []
        for argument in arguments:
            operand = _coerce(argument)
            if operand is None:
                raise AutodiffUnsupportedError(
                    f"admath.{name} cannot combine an Interval with "
                    f"{type(argument).__name__}"
                )
            operands.append(operand)
        rule = _RULES.get(name)
        if rule is not None:
            return rule(operands[0])
        if name == "atan2":
            return _angle(operands[0], operands[1])
        if name == "fsum":
            return _total(operands)
        if name == "hypot":
            return _root(_total([v.square() for v in operands]))
        raise AutodiffUnsupportedError(f"admath.{name} has no interval enclosure")

    # -- comparisons ----------------------------------------------------------

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def _decide(self, other: object, strict: bool) -> bool:
        """Return ``self < other`` (or ``<=``) when all points agree.

        Raises:
            UndecidedComparisonError: If some points satisfy the comparison
                and others do not.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        right = _coerce(other)
        if right is None:
            raise TypeError(f"cannot compare an Interval with {type(other).__name__}")
        if self.hi < right.lo or (not strict and self.hi == right.lo):
            return True
        if self.lo > right.hi or (strict and self.lo == right.hi):
            return False
        raise UndecidedComparisonError(f"{self} and {right} overlap")

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __lt__(self, other: object) -> bool:
        """Return whether every point is smaller; raise when undecided.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return self._decide(other, True)

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __le__(self, other: object) -> bool:
        """Return whether no point is larger; raise when undecided.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return self._decide(other, False)

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __gt__(self, other: object) -> bool:
        """Return whether every point is larger; raise when undecided.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return not self._decide(other, False)

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __ge__(self, other: object) -> bool:
        """Return whether no point is smaller; raise when undecided.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return not self._decide(other, True)

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __eq__(self, other: object) -> bool:
        """Compare two intervals as sets, or the one point with a number.

        Raises:
            UndecidedComparisonError: If a number lies inside an interval with
                more than one point.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        if isinstance(other, Interval):
            return self.lo == other.lo and self.hi == other.hi
        if isinstance(other, int | float | Fraction):
            if not self.lo <= other <= self.hi:
                return False
            if self.lo == self.hi:
                return True
            raise UndecidedComparisonError(f"{other} lies inside {self}")
        return NotImplemented

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __hash__(self) -> int:
        """Hash the two bounds.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return hash((self.lo, self.hi))

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __float__(self) -> float:
        """Refuse a conversion that would drop the width.

        Raises:
            TypeError: Always; use ``midpoint``.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        raise TypeError(
            "float() of an Interval would drop its width; use .midpoint, and "
            "admath instead of math in functions evaluated on intervals"
        )

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __repr__(self) -> str:
        """Return ``Interval(lo, hi)``.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return f"Interval({self.lo!r}, {self.hi!r})"

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __str__(self) -> str:
        """Return ``[lo, hi]``.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        return f"[{self.lo!r}, {self.hi!r}]"


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------


@_equation("EQ-VER-INT-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _inverse_power(x: float, n: int) -> tuple[float, float]:
    """Return doubles around ``x**(-n)`` for ``x > 0`` from an exact quotient.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-RUMP-2010].

    """
    if x == _INF:
        return 0.0, 0.0
    m, e = elementary._split(x)
    power = m**n
    shift = power.bit_length() + 64
    quotient = (1 << shift) // power
    exponent = -e * n - shift
    return (
        elementary.round_down(quotient, exponent),
        elementary.round_up(quotient + 1, exponent),
    )


@_equation("EQ-VER-INT-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _integer_power(x: Interval, n: int) -> Interval:
    """Return ``x**n`` for an integer ``n``, with exact integer powers inside.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    if n == 0:
        return _make(1.0, 1.0)
    if n < 0:
        if x.contains(0.0):
            raise ZeroDivisionError(f"a negative power of an interval with zero: {x}")
        if n % 2 == 0:
            x = abs(x)
        elif x.hi < 0.0:
            return -_integer_power(-x, n)
        if -n <= 64:
            low = _inverse_power(x.hi, -n)[0]
            return _make(low, _inverse_power(x.lo, -n)[1])
        half = _integer_power(x, -(-n // 2))
        return half * half / x if n % 2 else half.square()
    if n == 1:
        return x
    if n == 2:
        return x.square()
    if n % 2 == 0:
        x = abs(x)
    if n > 64 or math.isinf(x.lo) or math.isinf(x.hi):
        half = _integer_power(x, n // 2)
        return half * half * x if n % 2 else half.square()
    m, e = elementary._split(x.lo)
    lo = elementary.round_down(m**n, e * n)
    m, e = elementary._split(x.hi)
    return _make(lo, elementary.round_up(m**n, e * n))


@_equation("EQ-VER-INT-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _real_power(x: Interval, y: float) -> Interval:
    """Return ``x**y`` for a real ``y``; the power is monotone in ``x``.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    if x.lo < 0.0:
        raise ValueError(f"a real power needs a base that is not negative, got {x}")
    if y == 0.5:
        return _root(x)
    if y < 0.0 and x.lo == 0.0:
        raise ZeroDivisionError(f"a negative power of an interval with zero: {x}")
    low = elementary.power_bounds(x.lo, y) if x.lo > 0.0 else (0.0, 0.0)
    if x.hi == _INF:
        high = (_LARGEST, _INF) if y > 0.0 else (0.0, 0.0)
    else:
        high = elementary.power_bounds(x.hi, y) if x.hi > 0.0 else (0.0, 0.0)
    return _make(low[0], high[1]) if y > 0.0 else _make(high[0], low[1])


@_equation("EQ-VER-INT-001")
def _root(x: Interval) -> Interval:
    """Return the square root.

    Raises:
        ValueError: If the interval has negative points.

    References:
        [EQ-VER-INT-001]. The bounds of the root are evaluated.

    """
    if x.lo < 0.0:
        raise ValueError(f"sqrt needs an argument that is not negative, got {x}")
    hi = _INF if x.hi == _INF else elementary.sqrt_bounds(x.hi)[1]
    return _make(elementary.sqrt_bounds(x.lo)[0], hi)


@_equation("EQ-VER-INT-001")
def _logarithm(x: Interval, name: str = "log") -> Interval:
    """Return the logarithm to the base e, 2 or 10.

    Raises:
        ValueError: If the interval has a point that is not positive.

    References:
        [EQ-VER-INT-001]. The bounds of the logarithm are evaluated.

    """
    if x.lo <= 0.0:
        raise ValueError(f"{name} needs a positive argument, got {x}")
    hi = _INF if x.hi == _INF else elementary.log_bounds(x.hi)[1]
    result = _make(elementary.log_bounds(x.lo)[0], hi)
    if name == "log":
        return result
    return result / _logarithm(_make(float(name[3:]), float(name[3:])))


@_equation("EQ-VER-INT-001")
def _increasing(name: str) -> Callable[[Interval], Interval]:
    """Return the enclosure of an increasing function defined everywhere.

    References:
        [EQ-VER-INT-001]. The function is evaluated at the two bounds.

    """
    bounds = elementary.INCREASING[name]
    limits = {
        "exp": (0.0, _INF),
        "expm1": (-1.0, _INF),
        "sinh": (-_INF, _INF),
        "tanh": (-1.0, 1.0),
        "erf": (-1.0, 1.0),
    }

    @_equation("EQ-VER-INT-001")
    def enclosure(x: Interval) -> Interval:
        """Return the image of an interval.

        References:
            [EQ-VER-INT-001]. The function is evaluated at the two bounds.

        """
        if name == "atan" or (x.lo != -_INF and x.hi != _INF):
            return _make(bounds(x.lo)[0], bounds(x.hi)[1])
        lo = limits[name][0] if x.lo == -_INF else bounds(x.lo)[0]
        hi = limits[name][1] if x.hi == _INF else bounds(x.hi)[1]
        return _make(lo, hi)

    return enclosure


_exponential = _increasing("exp")


@_equation("EQ-VER-INT-001")
def _log1p(x: Interval) -> Interval:
    """Return ``log(1 + x)``.

    Raises:
        ValueError: If ``1 + x`` has a point that is not positive.

    References:
        [EQ-VER-INT-001]. The bounds of the logarithm are evaluated.

    """
    if x.lo <= -1.0:
        raise ValueError(f"log1p needs an argument above -1, got {x}")
    hi = _INF if x.hi == _INF else elementary.log1p_bounds(x.hi)[1]
    return _make(elementary.log1p_bounds(x.lo)[0], hi)


@_equation("EQ-VER-INT-001")
def _arc(name: str) -> Callable[[Interval], Interval]:
    """Return the enclosure of the inverse sine or cosine.

    References:
        [EQ-VER-INT-001]. The function is evaluated at the two bounds.

    """

    @_equation("EQ-VER-INT-001")
    def enclosure(x: Interval) -> Interval:
        """Return the image of an interval inside ``[-1, 1]``.

        Raises:
            ValueError: If a point lies outside.

        References:
            [EQ-VER-INT-001]. The function is evaluated at the two bounds.

        """
        if x.lo < -1.0 or x.hi > 1.0:
            raise ValueError(f"{name} needs an argument in [-1, 1], got {x}")
        if name == "asin":
            ends = elementary.asin_bounds(x.lo), elementary.asin_bounds(x.hi)
            return _make(ends[0][0], ends[1][1])
        return _make(elementary.acos_bounds(x.hi)[0], elementary.acos_bounds(x.lo)[1])

    return enclosure


@_equation("EQ-VER-INT-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _wave(name: str) -> Callable[[Interval], Interval]:
    """Return the enclosure of sine or cosine.

    The bounds are those at the two ends, or one where the interval holds a
    multiple of ``pi/2`` at which the function is extreme.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    bounds = elementary.sin_bounds if name == "sin" else elementary.cos_bounds
    highest = 1 if name == "sin" else 0

    @_equation("EQ-VER-INT-001")
    def enclosure(x: Interval) -> Interval:
        """Return the image of an interval.

        References:
            [EQ-VER-INT-001]. The bounds of the function are evaluated.

        """
        if x.lo == x.hi:
            return _make(*bounds(x.lo))
        if not x.hi - x.lo < 6.2831853:
            return _make(-1.0, 1.0)
        first, last = elementary.quadrant(x.lo), elementary.quadrant(x.hi)
        low, high = bounds(x.lo), bounds(x.hi)
        lo, hi = min(low[0], high[0]), max(low[1], high[1])
        # The multiples j pi/2 with first < j <= last lie inside.
        if (last - highest) // 4 > (first - highest) // 4:
            hi = 1.0
        if (last - highest - 2) // 4 > (first - highest - 2) // 4:
            lo = -1.0
        return _make(lo, hi)

    return enclosure


@_equation("EQ-VER-INT-001")
def _tangent(x: Interval) -> Interval:
    """Return the tangent between two of its poles.

    Raises:
        ValueError: If a pole may lie in the interval.

    References:
        [EQ-VER-INT-001]. The function is evaluated at the two bounds.

    """
    if math.isfinite(x.lo) and math.isfinite(x.hi):
        first, last = elementary.quadrant(x.lo), elementary.quadrant(x.hi)
        if (first + 1) // 2 == (last + 1) // 2:
            return _make(elementary.tan_bounds(x.lo)[0], elementary.tan_bounds(x.hi)[1])
    raise ValueError(f"tan has a pole in {x}")


@_equation("EQ-VER-INT-001")
def _cosh(x: Interval) -> Interval:
    """Return the hyperbolic cosine, which is even.

    References:
        [EQ-VER-INT-001]. The bounds of the function are evaluated.

    """
    hi = _INF if math.isinf(x.magnitude) else elementary.cosh_bounds(x.magnitude)[1]
    return _make(elementary.cosh_bounds(x.mignitude)[0], hi)


@_equation("EQ-VER-INT-001")
def _erfc(x: Interval) -> Interval:
    """Return the complementary error function, which decreases.

    References:
        [EQ-VER-INT-001]. The function is evaluated at the two bounds.

    """
    lo = 0.0 if x.hi == _INF else elementary.erfc_bounds(x.hi)[0]
    return _make(lo, 2.0 if x.lo == -_INF else elementary.erfc_bounds(x.lo)[1])


@_equation("EQ-VER-INT-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _angle(y: Interval, x: Interval) -> Interval:
    """Return the angles of all points of a rectangle.

    Along each side the angle is monotone, so its extremes are at corners.

    Raises:
        ValueError: If the rectangle holds the origin or crosses the negative
            axis, where the angle jumps.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    if x.lo <= 0.0 and y.lo <= 0.0 <= y.hi and (y.lo < 0.0 or x.hi >= 0.0):
        raise ValueError(f"atan2 is not continuous on y = {y}, x = {x}")
    corners = [
        elementary.atan2_bounds(b, a) for a in (x.lo, x.hi) for b in (y.lo, y.hi)
    ]
    return _make(min(c[0] for c in corners), max(c[1] for c in corners))


@_equation("EQ-VER-INT-001")
def _total(values: Iterable[Interval]) -> Interval:
    """Return the sum of intervals.

    References:
        [EQ-VER-INT-001]. The bounds of the sum are evaluated.

    """
    result = _make(0.0, 0.0)
    for value in values:
        result = result + value
    return result


_RULES: Final[dict[str, Callable[[Interval], Interval]]] = {
    **{k: _increasing(k) for k in ("exp", "expm1", "atan", "sinh", "tanh", "erf")},
    "log": _logarithm,
    "log2": lambda x: _logarithm(x, "log2"),
    "log10": lambda x: _logarithm(x, "log10"),
    "log1p": _log1p,
    "sqrt": _root,
    "asin": _arc("asin"),
    "acos": _arc("acos"),
    "sin": _wave("sin"),
    "cos": _wave("cos"),
    "tan": _tangent,
    "cosh": _cosh,
    "erfc": _erfc,
    "fabs": abs,
}


@_equation("EQ-VER-INT-002")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def extended_quotient(numerator: Interval, denominator: Interval) -> list[Interval]:
    """Return the quotient by an interval that may contain zero.

    The set of all ``t`` with ``t d = n`` for some ``n`` and ``d`` of the
    operands is empty, one interval, or two unbounded ones around a gap. The gap
    is what lets an interval Newton step split a box between two zeros.

    Args:
        numerator: The interval ``n``.
        denominator: The interval ``d``.

    Returns:
        Zero, one or two intervals in increasing order.

    Equation:
        [EQ-VER-INT-002].

    References:
        [EQ-VER-INT-002], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    c, d = denominator.lo, denominator.hi
    if not c <= 0.0 <= d:
        return [numerator / denominator]
    if numerator.contains(0.0):
        return [_make(-_INF, _INF)]
    if c == d:
        return []
    if numerator.hi < 0.0:
        numerator, c, d = -numerator, -d, -c
    # Now n > 0: the quotients are n/d upward and n/c downward.
    parts = []
    if c < 0.0:
        parts.append(_make(-_INF, nextafter(numerator.lo / c, _INF)))
    if d > 0.0:
        parts.append(_make(nextafter(numerator.lo / d, -_INF), _INF))
    return parts


@_equation("EQ-VER-INT-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def evaluate_enclosure(
    function: Callable[[tuple[Any, ...]], Any], box: Sequence[object]
) -> Any:
    """Evaluate a function on a box and return an enclosure of its values.

    Args:
        function: Written with operators, ``abs`` and
            :class:`~uncertis.numerics.admath`; it returns one value or a
            sequence.
        box: One interval, number or ``(lo, hi)`` pair per variable.

    Returns:
        What the function returns, with intervals in place of numbers.

    Raises:
        TypeError: If an entry of the box is not an interval or a number.
        ValueError: If the box leaves the domain of an operation.

    Equation:
        [EQ-VER-INT-001].

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    result = function(as_box(box))
    if isinstance(result, Sequence):
        return tuple(_coerce(v) or v for v in result)
    return _coerce(result) or result


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def as_box(box: Sequence[object], name: str = "box") -> tuple[Interval, ...]:
    """Return a sequence of intervals, numbers or pairs as intervals.

    Raises:
        TypeError: If an entry has another type.
        ValueError: If the sequence is empty or a pair is reversed.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No mathematical equation is evaluated.

    """
    if isinstance(box, str | bytes) or not isinstance(box, Sequence):
        raise TypeError(f"{name} must be a sequence of intervals")
    result = []
    for i, entry in enumerate(box):
        if isinstance(entry, Sequence) and len(entry) == 2:
            result.append(Interval(entry[0], entry[1]))
            continue
        interval = _coerce(entry)
        if interval is None:
            raise TypeError(f"{name}[{i}] must be an interval, a number or a pair")
        result.append(interval)
    if not result:
        raise ValueError(f"{name} must not be empty")
    return tuple(result)


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def enclose_constant(value: Any) -> Interval:
    """Return a constant of a recorded program as an interval.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No mathematical equation is evaluated.

    """
    result = _coerce(value)
    if result is None:
        raise TypeError(f"{type(value).__name__} constant has no interval enclosure")
    return result
