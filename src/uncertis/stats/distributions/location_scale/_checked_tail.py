"""Opt-in checked upper tail of the standard normal law (provisional).

``normal_upper_tail_checked`` returns ``P(Z > z)`` for a standard normal
``Z`` together with a rigorous enclosure from ``decimal`` interval
arithmetic under directed rounding. The result fills
:class:`~uncertis.numerics.evidence.NumericalEvidence`. The modes are those
of :mod:`uncertis.numerics.checked`.

References:
    [REF-NIST-DLMF], [REF-PYTHON-DECIMAL].

"""

from __future__ import annotations

import decimal
import functools
import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real
from uncertis.numerics.checked import (
    _SMALLEST_SUBNORMAL,
    _require_count,
    _require_mode,
    _require_tolerance,
)
from uncertis.numerics.evidence import NumericalEvidence, PrecisionStep
from uncertis.stats.distributions.location_scale.normal import Normal

_SCOPE_TAIL = (
    "The upper tail of the standard normal law at the binary64 argument as given."
)


@dataclass(frozen=True)
class CheckedTail:
    """Standard normal upper tail with an enclosure (provisional).

    Args:
        value: The double returned for ``P(Z > z)`` (the library's own kernel,
            unless ``mode="reference"`` replaced it by the correctly rounded
            value).
        lower: A double not above the true value (rounded down); equals
            ``value`` in ``standard`` mode.
        upper: A double not below the true value (rounded up); equals
            ``value`` in ``standard`` mode.
        error_bound: Upper bound of ``|value - Q(z)|`` or ``None``.
        evidence: The evidence record.

    References:
        [REF-NIST-DLMF]. No equation is evaluated.

    """

    value: float
    lower: float
    upper: float
    error_bound: float | None
    evidence: NumericalEvidence


_EMAX = decimal.MAX_EMAX
_EMIN = decimal.MIN_EMIN
_LADDER = (30, 50, 80, 120)
# Series terms of Phi - 1/2 and continued-fraction depth that are tried at most.
_SERIES_CAP = 20000
_CF_DEPTH_CAP = 65536
_ASYMPTOTIC_CUTOFF = 1000
_WIDE = decimal.Context(
    prec=5000, rounding=decimal.ROUND_HALF_EVEN, Emin=_EMIN, Emax=_EMAX
)


@_equation("EQ-DIST-NORM-002")
@_source(
    "REF-NIST-DLMF",
    where="Section 7.1 and Eq. 7.2.2",
    review="locator_checked",
    relation="background",
)
def _upper_tail_kernel(z: float) -> float:
    """Return the library double for ``P(Z > z)``, ``Z`` standard normal.

    Args:
        z: Finite argument.

    Returns:
        ``Normal(0, 1).sf(z)``.

    References:
        [REF-NIST-DLMF]. The function evaluated is [EQ-DIST-NORM-002].

    """
    return float(Normal(0.0, 1.0).sf(z))


@_source(
    "REF-PYTHON-DECIMAL",
    where=(
        "Python 3.12 decimal: decimal.Context, decimal.DivisionByZero, "
        "decimal.InvalidOperation, decimal.Overflow"
    ),
    review="locator_checked",
    relation="background",
)
def _context(precision: int, rounding: str) -> decimal.Context:
    """Return a decimal context with an effectively unbounded exponent range.

    Args:
        precision: Significant digits.
        rounding: A ``decimal`` rounding mode.

    Returns:
        A context that traps invalid operations, division by zero and overflow.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """
    return decimal.Context(
        prec=precision,
        rounding=rounding,
        Emin=_EMIN,
        Emax=_EMAX,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
    )


@dataclass(frozen=True)
class _Interval:
    """A closed interval ``[lo, hi]`` of decimals.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """

    lo: Decimal
    hi: Decimal


@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal",
    review="locator_checked",
    relation="background",
)
def _point(value: Decimal | int | str) -> _Interval:
    """Return the degenerate interval ``[value, value]``.

    Args:
        value: An exactly represented number.

    Returns:
        The interval with equal endpoints.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """
    number = Decimal(value)
    return _Interval(number, number)


@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _width(interval: _Interval) -> Decimal:
    """Return ``hi - lo`` at 5000 digits (used only for stopping decisions).

    Args:
        interval: An interval.

    Returns:
        The width, rounded to the wide context.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """
    return _WIDE.subtract(interval.hi, interval.lo)


@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _hull(first: _Interval, second: _Interval) -> _Interval:
    """Return the smallest interval containing both arguments.

    Args:
        first: An interval.
        second: An interval.

    Returns:
        The hull.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """
    return _Interval(min(first.lo, second.lo), max(first.hi, second.hi))


class _Arithmetic:
    """Interval operations at ``precision`` digits with directed rounding.

    Each lower endpoint is computed in a ``ROUND_FLOOR`` context and each upper
    endpoint in a ``ROUND_CEILING`` context, so the result contains every
    value of the exact operation on the operands. Operands are used exactly.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """

    @_source(
        "REF-PYTHON-DECIMAL",
        where=(
            "Python 3.12 decimal: decimal.ROUND_CEILING, decimal.ROUND_FLOOR, "
            "decimal.ROUND_HALF_EVEN"
        ),
        review="locator_checked",
        relation="background",
    )
    def __init__(self, precision: int) -> None:
        """Create the three contexts.

        Args:
            precision: Significant digits of every operation.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        self.precision = precision
        self.down = _context(precision, decimal.ROUND_FLOOR)
        self.up = _context(precision, decimal.ROUND_CEILING)
        self.near = _context(precision, decimal.ROUND_HALF_EVEN)

    @_source(
        "REF-PYTHON-DECIMAL",
        where="Python 3.12 decimal, Context objects: Context.add",
        review="locator_checked",
        relation="background",
    )
    def add(self, a: _Interval, b: _Interval) -> _Interval:
        """Return an enclosure of ``a + b``.

        Args:
            a: Left operand.
            b: Right operand.

        Returns:
            The enclosure.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        return _Interval(self.down.add(a.lo, b.lo), self.up.add(a.hi, b.hi))

    @_source(
        "REF-PYTHON-DECIMAL",
        where="Python 3.12 decimal, Context objects: Context.subtract",
        review="locator_checked",
        relation="background",
    )
    def sub(self, a: _Interval, b: _Interval) -> _Interval:
        """Return an enclosure of ``a - b``.

        Args:
            a: Left operand.
            b: Right operand.

        Returns:
            The enclosure.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        return _Interval(self.down.subtract(a.lo, b.hi), self.up.subtract(a.hi, b.lo))

    @_source(
        "REF-PYTHON-DECIMAL",
        where="Python 3.12 decimal, Decimal objects: Decimal.copy_negate",
        review="locator_checked",
        relation="background",
    )
    def neg(self, a: _Interval) -> _Interval:
        """Return ``-a`` exactly.

        Args:
            a: An interval.

        Returns:
            ``[-hi, -lo]``.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        return _Interval(a.hi.copy_negate(), a.lo.copy_negate())

    @_source(
        "REF-PYTHON-DECIMAL",
        where="Python 3.12 decimal, Context objects: Context.multiply",
        review="locator_checked",
        relation="background",
    )
    def mul(self, a: _Interval, b: _Interval) -> _Interval:
        """Return an enclosure of ``a * b`` using all four endpoint products.

        Args:
            a: Left operand.
            b: Right operand.

        Returns:
            The enclosure.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        if a.lo >= 0 and b.lo >= 0:
            return _Interval(
                self.down.multiply(a.lo, b.lo), self.up.multiply(a.hi, b.hi)
            )
        corners = ((a.lo, b.lo), (a.lo, b.hi), (a.hi, b.lo), (a.hi, b.hi))
        return _Interval(
            min(self.down.multiply(p, q) for p, q in corners),
            max(self.up.multiply(p, q) for p, q in corners),
        )

    @_source(
        "REF-PYTHON-DECIMAL",
        where="Python 3.12 decimal, Context objects: Context.divide",
        review="locator_checked",
        relation="background",
    )
    def div(self, a: _Interval, b: _Interval) -> _Interval:
        """Return an enclosure of ``a / b`` for a divisor that excludes zero.

        Args:
            a: Dividend.
            b: Divisor with ``b.lo > 0`` or ``b.hi < 0``.

        Returns:
            The enclosure from all four endpoint quotients.

        Raises:
            ValueError: If the divisor contains zero.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        if not (b.lo > 0 or b.hi < 0):
            raise ValueError("the divisor interval contains zero")
        if a.lo >= 0 and b.lo > 0:
            return _Interval(self.down.divide(a.lo, b.hi), self.up.divide(a.hi, b.lo))
        corners = ((a.lo, b.lo), (a.lo, b.hi), (a.hi, b.lo), (a.hi, b.hi))
        return _Interval(
            min(self.down.divide(p, q) for p, q in corners),
            max(self.up.divide(p, q) for p, q in corners),
        )

    @_source(
        "REF-PYTHON-DECIMAL",
        where="Python 3.12 decimal, Context objects: Context.exp",
        review="locator_checked",
        relation="background",
    )
    def exp(self, a: _Interval) -> _Interval:
        """Return an enclosure of ``exp(a)`` from the documented rounding.

        ``Decimal.exp`` is documented as correctly rounded, so the true value
        lies within one unit in the last place of the returned value; the
        function is increasing, so the lower endpoint comes from ``a.lo``.

        Args:
            a: An interval.

        Returns:
            The enclosure.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        return _Interval(
            self.near.exp(a.lo).next_minus(self.near),
            self.near.exp(a.hi).next_plus(self.near),
        )

    @_source(
        "REF-PYTHON-DECIMAL",
        where="Python 3.12 decimal, Context objects: Context.sqrt",
        review="locator_checked",
        relation="background",
    )
    def sqrt(self, a: _Interval) -> _Interval:
        """Return an enclosure of ``sqrt(a)`` from the documented rounding.

        Args:
            a: A non-negative interval.

        Returns:
            The enclosure, one unit in the last place wide on each side.

        References:
            [REF-PYTHON-DECIMAL]. No equation is evaluated.

        """
        return _Interval(
            self.near.sqrt(a.lo).next_minus(self.near),
            self.near.sqrt(a.hi).next_plus(self.near),
        )


@_source(
    "REF-NIST-DLMF-ELEMENTARY",
    where="Section 4.24(i), Eq. 4.24.3",
    review="locator_checked",
    relation="background",
)
@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _atan_of_inverse(arith: _Arithmetic, m: int) -> _Interval:
    """Enclose ``atan(1/m)`` by its alternating series.

    The terms ``1 / ((2k + 1) m^(2k+1))`` decrease to zero, so the limit lies
    between two consecutive partial sums; both are formed in interval
    arithmetic and their hull is returned once a term is below the precision.

    Args:
        arith: The interval arithmetic.
        m: A positive integer larger than one.

    Returns:
        The enclosure.

    References:
        [REF-NIST-DLMF-ELEMENTARY], [REF-PYTHON-DECIMAL].

    """
    cutoff = 10 ** (arith.precision + 2)
    total = _point(0)
    k = 0
    while True:
        denominator = (2 * k + 1) * m ** (2 * k + 1)
        term = arith.div(_point(1), _point(denominator))
        updated = arith.add(total, term) if k % 2 == 0 else arith.sub(total, term)
        if denominator > cutoff:
            return _hull(total, updated)
        total = updated
        k += 1


@functools.cache
@_source(
    "REF-NIST-DLMF-ELEMENTARY",
    where="Section 4.24(i), Eq. 4.24.3 (arctangent series)",
    review="locator_checked",
    relation="background",
)
@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _pi_interval(precision: int) -> _Interval:
    """Enclose ``pi`` by Machin's formula ``16 atan(1/5) - 4 atan(1/239)``.

    Args:
        precision: Significant digits.

    Returns:
        The enclosure.

    References:
        [REF-NIST-DLMF-ELEMENTARY], [REF-PYTHON-DECIMAL].

    """
    arith = _Arithmetic(precision)
    return arith.sub(
        arith.mul(_point(16), _atan_of_inverse(arith, 5)),
        arith.mul(_point(4), _atan_of_inverse(arith, 239)),
    )


@functools.cache
@_source("REF-NIST-DLMF-ELEMENTARY", where=None, relation="background")
@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _root_two_pi(precision: int) -> _Interval:
    """Enclose ``sqrt(2 pi)``.

    Args:
        precision: Significant digits.

    Returns:
        The enclosure.

    References:
        [REF-NIST-DLMF-ELEMENTARY], [REF-PYTHON-DECIMAL].

    """
    arith = _Arithmetic(precision)
    return arith.sqrt(arith.mul(_point(2), _pi_interval(precision)))


@_source(
    "REF-NIST-DLMF",
    where="Section 7.1 and Eq. 7.2.2",
    review="locator_checked",
    relation="background",
)
@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _density(arith: _Arithmetic, w: Decimal) -> _Interval:
    """Enclose the standard normal density ``exp(-w^2 / 2) / sqrt(2 pi)``.

    Args:
        arith: The interval arithmetic.
        w: An exact decimal.

    Returns:
        The enclosure.

    References:
        [REF-NIST-DLMF], [REF-PYTHON-DECIMAL].

    """
    square = arith.mul(_point(w), _point(w))
    half = arith.div(square, _point(2))
    return arith.div(arith.exp(arith.neg(half)), _root_two_pi(arith.precision))


@_source(
    "REF-NIST-DLMF",
    where="Section 7.6, Eq. 7.6.2",
    review="locator_checked",
    relation="background",
)
@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal",
    review="locator_checked",
    relation="background",
)
def _series_sum(arith: _Arithmetic, w: Decimal) -> tuple[_Interval, int]:
    """Enclose ``S(w) = sum_{k>=0} w^(2k+1) / (1 * 3 * ... * (2k+1))`` for ``w >= 0``.

    All terms are positive and the ratio of consecutive terms is
    ``w^2 / (2k + 3)``. Once ``q = w^2 / (2K + 3) < 1`` the sum after term
    ``K`` is at most ``term_K q / (1 - q)``; the partial sum and that bound
    enclose ``S``.

    Args:
        arith: The interval arithmetic.
        w: A non-negative exact decimal.

    Returns:
        The enclosure and the number of terms used.

    References:
        [REF-NIST-DLMF], [REF-PYTHON-DECIMAL].

    """
    base = _point(w)
    square = arith.mul(base, base)
    term = base
    total = base
    stop = Decimal(1).scaleb(-(arith.precision + 3))
    for k in range(_SERIES_CAP):
        q = arith.div(square, _point(2 * k + 3))
        if q.hi < 1:
            tail = arith.mul(term, arith.div(q, arith.sub(_point(1), q)))
            enough = tail.hi <= arith.near.multiply(total.lo, stop)
            if enough or k == _SERIES_CAP - 1:
                return _Interval(total.lo, arith.add(total, tail).hi), k + 1
        term = arith.mul(term, q)
        total = arith.add(total, term)
    raise ValueError("the series did not reach the stopping rule")


@_source("REF-NIST-DLMF", where="Section 7.9", relation="background")
@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _mills_convergent(arith: _Arithmetic, w: _Interval, depth: int) -> _Interval:
    """Evaluate the ``depth``-th convergent of the Mills-ratio continued fraction.

    The continued fraction is ``1/(w + 1/(w + 2/(w + 3/(w + ...))))``;
    the evaluation runs from the innermost level outwards, in interval
    arithmetic.

    Args:
        arith: The interval arithmetic.
        w: A positive interval.
        depth: Number of levels (at least one).

    Returns:
        The enclosure of the convergent.

    References:
        [REF-NIST-DLMF] (Section 7.9, continued fraction of the complementary
        error function), [REF-PYTHON-DECIMAL].

    """
    level = w
    for k in range(depth - 1, 0, -1):
        level = arith.add(w, arith.div(_point(k), level))
    return arith.div(_point(1), level)


@_source(
    "REF-NIST-DLMF",
    where="Section 7.9, Eq. 7.9.1",
    review="locator_checked",
    relation="background",
)
@_source("REF-PYTHON-DECIMAL", where=None, relation="background")
def _mills_ratio(
    arith: _Arithmetic, w: Decimal, relative_width: Decimal
) -> tuple[_Interval, int]:
    """Enclose the Mills ratio ``M(w) = Q(w) / phi(w)`` for ``w > 0``.

    For ``w > 0`` the convergents of the continued fraction alternate about
    its limit, so two consecutive convergents enclose ``M``. The depth doubles
    from 16 until the enclosure is relatively narrower than
    ``relative_width`` or the depth cap is reached.

    Args:
        arith: The interval arithmetic.
        w: A positive exact decimal.
        relative_width: Target relative width.

    Returns:
        The enclosure and the depth of its shallower convergent.

    References:
        [REF-NIST-DLMF], [REF-PYTHON-DECIMAL].

    """
    point = _point(w)
    depth = 16
    while True:
        enclosure = _hull(
            _mills_convergent(arith, point, depth),
            _mills_convergent(arith, point, depth + 1),
        )
        narrow = _width(enclosure) <= arith.near.multiply(enclosure.lo, relative_width)
        if narrow or depth >= _CF_DEPTH_CAP:
            return enclosure, depth
        depth *= 2


@_source(
    "REF-NIST-DLMF",
    where="Section 7.1 and Eqs. 7.2.2, 7.6.2 and 7.9.1",
    review="locator_checked",
    relation="background",
)
@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal",
    review="locator_checked",
    relation="background",
)
def _tail_enclosure(
    z: float, precision: int, relative_width: Decimal
) -> tuple[_Interval, int, tuple[str, ...]]:
    """Enclose ``Q(z) = P(Z > z)`` at ``precision`` digits.

    ``|z| <= 3``: ``Q(z) = 1/2 - phi(z) S(z)`` for ``z >= 0`` and
    ``1/2 + phi(|z|) S(|z|)`` for ``z < 0``. ``3 < |z| <= 1000``:
    ``Q(w) = phi(w) M(w)`` and ``Q(-w) = 1 - Q(w)``. Beyond 1000 the bounds
    ``0 < Q(w) <= exp(-w^2 / 2) / 2 < 10^-200000`` are used.

    Args:
        z: Finite binary64 argument, taken as exact.
        precision: Significant digits of the interval arithmetic.
        relative_width: Target relative width of the Mills-ratio enclosure.

    Returns:
        The enclosure (clipped to ``[0, 1]``), the number of series terms or
        continued-fraction levels used, and the assumptions that this branch
        relies on.

    References:
        [REF-NIST-DLMF], [REF-PYTHON-DECIMAL].

    """
    arith = _Arithmetic(precision)
    exact = Decimal(z)
    w = exact.copy_abs()
    base = ("decimal exp and sqrt are correctly rounded, as documented",)
    used: tuple[str, ...]
    if w <= 3:
        phi = _density(arith, w)
        series, terms = _series_sum(arith, w)
        product = arith.mul(phi, series)
        half = _point("0.5")
        enclosure = arith.sub(half, product) if exact >= 0 else arith.add(half, product)
        used = base + ("the Taylor series of Phi - 1/2 with a geometric tail bound",)
    else:
        if w <= _ASYMPTOTIC_CUTOFF:
            ratio, terms = _mills_ratio(arith, w, relative_width)
            positive = arith.mul(_density(arith, w), ratio)
            used = base + (
                "convergents of the Mills-ratio continued fraction bracket its "
                "limit for w > 0",
            )
        else:
            positive = _Interval(Decimal(0), Decimal(1).scaleb(-200000))
            terms = 0
            used = ("Q(w) <= exp(-w^2 / 2) / 2 for w >= 0",)
        enclosure = positive if exact > 0 else arith.sub(_point(1), positive)
    low = max(enclosure.lo, Decimal(0))
    high = min(enclosure.hi, Decimal(1))
    return _Interval(low, high), terms, used


@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal",
    review="locator_checked",
    relation="background",
)
def _float_down(value: Decimal) -> float:
    """Return the largest double that is at most ``value``.

    Args:
        value: A decimal of magnitude at most one.

    Returns:
        The double, stepped down when the nearest one lies above ``value``.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """
    result = float(value)
    if Decimal(result) > value:
        result = math.nextafter(result, -math.inf)
    return result


@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal",
    review="locator_checked",
    relation="background",
)
def _float_up(value: Decimal) -> float:
    """Return the smallest double that is at least ``value``.

    Args:
        value: A decimal of magnitude at most one.

    Returns:
        The double, stepped up when the nearest one lies below ``value``.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """
    result = float(value)
    if Decimal(result) < value:
        result = math.nextafter(result, math.inf)
    return result


@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal, decimal.ROUND_CEILING",
    review="locator_checked",
    relation="background",
)
def _deviation_up(value: float, enclosure: _Interval, precision: int) -> float:
    """Return a double at least ``max(|value - lo|, |value - hi|)``.

    Args:
        value: The double under test.
        enclosure: The enclosure of the true value.
        precision: Digits of the upward-rounded subtraction.

    Returns:
        The bound, rounded up.

    References:
        [REF-PYTHON-DECIMAL]. No equation is evaluated.

    """
    up = _context(precision, decimal.ROUND_CEILING)
    exact = Decimal(value)
    # max(|v - lo|, |v - hi|) = max(v - lo, hi - v) because lo <= hi. Both
    # differences are rounded up as signed numbers; taking the absolute value
    # of an upward-rounded negative difference would round it down.
    worst = max(up.subtract(exact, enclosure.lo), up.subtract(enclosure.hi, exact))
    return _float_up(worst)


@_source("REF-HIGHAM-2002", where="Chapter 2", relation="background")
@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal",
    review="locator_checked",
    relation="background",
)
def _correctly_rounded(enclosure: _Interval) -> float | None:
    """Return the double that rounds every point of the enclosure, if there is one.

    The candidate is the double nearest to the midpoint. It is returned only
    if no rounding boundary (the midpoint between it and either neighbour)
    lies inside the closed enclosure.

    Args:
        enclosure: Enclosure of the true value.

    Returns:
        The correctly rounded double, or ``None``.

    References:
        [REF-PYTHON-DECIMAL], [REF-HIGHAM-2002, Chapter 2].

    """
    middle = _WIDE.divide(_WIDE.add(enclosure.lo, enclosure.hi), Decimal(2))
    candidate = float(middle)
    exact = Decimal(candidate)
    below = Decimal(math.nextafter(candidate, -math.inf))
    above = Decimal(math.nextafter(candidate, math.inf))
    lower_boundary = _WIDE.divide(_WIDE.add(exact, below), Decimal(2))
    upper_boundary = _WIDE.divide(_WIDE.add(exact, above), Decimal(2))
    if enclosure.lo > lower_boundary and enclosure.hi < upper_boundary:
        return candidate
    return None


@_equation("EQ-DIST-NORM-002")
@_source("REF-HIGHAM-2002", where="Chapter 2", relation="background")
@_source(
    "REF-NIST-DLMF",
    where="Eqs. (7.2.2), (7.9.1), (7.12.1)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the tail function, continued fraction and asymptotic expansion. "
        "Directed-rounding enclosure and branch validation are "
        "library-specific."
    ),
)
@_source(
    "REF-PYTHON-DECIMAL",
    where="Python 3.12 decimal: decimal.Decimal",
    review="locator_checked",
    relation="background",
)
def normal_upper_tail_checked(
    z: float,
    *,
    tolerance: float | None = None,
    mode: str = "checked",
    max_digits: int = 120,
) -> CheckedTail:
    """Return ``P(Z > z)`` for a standard normal ``Z`` with a rigorous enclosure.

    Provisional. ``value`` is the library double
    ``Normal(0, 1).sf(z)``. In ``standard`` mode nothing more is computed
    (``error_kind="not_available"``, ``status="estimated"``).

    In ``checked`` and ``reference`` mode the true ``Q(z)`` for the binary64
    ``z`` exactly as given is enclosed by ``decimal`` interval arithmetic:
    every lower endpoint is computed under ``ROUND_FLOOR`` and every upper
    endpoint under ``ROUND_CEILING`` at ``p`` significant digits.
    ``exp`` and ``sqrt`` of ``decimal`` are documented as correctly rounded,
    so each is enclosed by one unit in the last place on both sides; this
    documented behaviour is listed in ``assumptions_checked``. ``pi`` comes
    from Machin's formula with alternating series. For ``|z| <= 3``:
    ``Q(z) = 1/2 - phi(z) S(z)`` with the positive series ``S`` and a
    geometric tail bound (``Q(z) = 1/2 + phi(|z|) S(|z|)`` for ``z < 0``).
    For ``3 < z <= 1000``: ``Q(z) = phi(z) M(z)`` with the continued fraction
    of Mills' ratio, whose consecutive convergents enclose the limit for
    ``z > 0``; the depth doubles from 16 up to 65536. For ``z > 1000`` the
    bounds ``0 < Q(z) <= exp(-z^2 / 2) / 2`` are used, and
    ``Q(z) = 1 - Q(-z)`` for ``z < -3``.

    The precision ladder is ``p`` in ``(30, 50, 80, 120)`` up to
    ``max_digits``; it stops at the first ``p`` with
    ``hi - lo <= 1e-3 * (tolerance or 2**-53) * max(lo, 5e-324)``. Each rung is
    a step of the history. ``lower`` is ``lo`` rounded down and ``upper`` is
    ``hi`` rounded up to doubles; ``error_bound`` is
    ``max(|value - lo|, |value - hi|)`` rounded up. The status is ``bounded``
    when no tolerance was requested or ``error_bound <= tolerance * lower``;
    otherwise ``limit_reached`` with the measured bound: this is how a caller
    learns that the double kernel is off by more than asked. ``checked`` mode
    never replaces ``value``.

    In ``reference`` mode ``value`` becomes the double that rounds every point
    of the enclosure (no rounding boundary lies inside it, which is stricter
    than an enclosure narrower than half a unit in the last place), with
    ``fallback="decimal interval enclosure"``; if no such double exists the
    result is that of ``checked`` mode.

    Args:
        z: Finite argument.
        tolerance: Relative tolerance on ``P(Z > z)``, or ``None``.
        mode: ``"standard"``, ``"checked"`` or ``"reference"``.
        max_digits: Largest working precision of the ladder, at least 30.

    Returns:
        :class:`CheckedTail`.

    Raises:
        ValueError: If ``z`` is not finite, the mode, tolerance or
            ``max_digits`` is invalid.

    Equation:
        [EQ-DIST-NORM-002].

    References:
        [REF-NIST-DLMF], [REF-PYTHON-DECIMAL], [REF-HIGHAM-2002, Chapter 2].

    """
    mode = _require_mode(mode)
    tol = _require_tolerance(tolerance)
    digits = _require_count(max_digits, "max_digits", 30)
    try:
        point = require_finite_real(z, name="z")
    except TypeError as error:
        raise ValueError("z must be a finite real number") from error
    value = _upper_tail_kernel(point)
    if mode == "standard":
        evidence = NumericalEvidence(
            method="library normal survival function; no error claim",
            implementation="uncertis.stats.distributions.normal_upper_tail_checked",
            dtype="binary64",
            requested_tolerance=tol,
            output_scale=abs(value),
            assumptions_checked=(),
            status="estimated",
            error_kind="not_available",
            error_value=None,
            residual=None,
            condition_estimate=None,
            rank=None,
            convergence_reason=None,
            precision_history=(),
            fallback=None,
            counts={"kernel_calls": 1},
            warnings=(),
            scope=_SCOPE_TAIL,
        )
        return CheckedTail(value, value, value, None, evidence)
    rungs = [p for p in _LADDER if p <= digits]
    target = Decimal(tol if tol is not None else 2.0**-53) * Decimal("0.001")
    best: _Interval | None = None
    best_digits = 0
    best_terms = 0
    best_used: tuple[str, ...] = ()
    history: list[PrecisionStep] = []
    for p in rungs:
        stage = max(target, Decimal(1).scaleb(-(p - 3)))
        enclosure, terms, used = _tail_enclosure(point, p, stage)
        width = _width(enclosure)
        improved = best is None or width < _width(best)
        history.append(
            PrecisionStep(
                f"decimal {p} digits interval enclosure",
                p,
                _deviation_up(value, enclosure, p),
                "rigorous_bound",
                improved,
            )
        )
        if improved:
            best, best_digits, best_terms, best_used = enclosure, p, terms, used
        reference_level = max(enclosure.lo, Decimal(str(_SMALLEST_SUBNORMAL)))
        if width <= _WIDE.multiply(target, reference_level):
            break
    assert best is not None
    notes: list[str] = []
    fallback = None
    if mode == "reference":
        rounded = _correctly_rounded(best)
        if rounded is not None:
            if rounded != value:
                notes.append(
                    "the library double differed from the correctly rounded value "
                    "and was replaced"
                )
            value = rounded
            fallback = "decimal interval enclosure"
        else:
            notes.append(
                "the enclosure straddles a rounding boundary, so the correctly "
                "rounded double is not decided; the library value is kept"
            )
    lower = _float_down(best.lo)
    upper = _float_up(best.hi)
    bound = _deviation_up(value, best, best_digits)
    meets = tol is None or (
        bound <= tol * lower and Fraction(bound) <= Fraction(tol) * Fraction(lower)
    )
    if not meets:
        notes.append(
            "the enclosure does not show that the double value meets the requested "
            "relative tolerance; the error bound is the measured one"
        )
    evidence = NumericalEvidence(
        method="decimal interval arithmetic with directed rounding",
        implementation="uncertis.stats.distributions.normal_upper_tail_checked",
        dtype="binary64",
        requested_tolerance=tol,
        output_scale=lower,
        assumptions_checked=("the binary64 argument is taken as exact", *best_used),
        status="bounded" if meets else "limit_reached",
        error_kind="rigorous_bound",
        error_value=bound,
        residual=None,
        condition_estimate=None,
        rank=None,
        convergence_reason=None,
        precision_history=tuple(history),
        fallback=fallback,
        counts={"kernel_calls": 1, "rungs": len(history), "terms": best_terms},
        warnings=tuple(notes),
        scope=_SCOPE_TAIL,
    )
    return CheckedTail(value, lower, upper, bound, evidence)
