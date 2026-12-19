"""Internal numerical helpers shared by the continuous distribution families.

The helpers cover three needs that recur across families:

* tail-accurate quantile inversion by a bracketed Brent iteration on a
  log-probability residual in a transformed coordinate;
* log-space standard-normal tails that stay finite far beyond ``erfc``
  underflow; and
* call-local variate generators (open-interval uniforms and Marsaglia-Tsang
  gamma variates in log form).
"""

from __future__ import annotations

import math
import random
import struct
import sys
from collections.abc import Callable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.special._double_double import (
    INV_SQRT_TWO,
    LOG_SQRT_TWO_PI,
    DoubleDouble,
    erfc_double_double,
    two_product,
    two_sum,
)

_EPSILON = math.ulp(1.0)
_RESIDUAL_CLAMP = 1e200
_MAX_BRENT_ITERATIONS = 300
_MAX_BRACKET_EXPANSIONS = 64
_LOG_SQRT_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_SQRT_TWO = math.sqrt(2.0)
# Standardized points below this magnitude skip the double-double correction.
_COMPENSATION_START = 0.7
_SPLITTER = 134217729.0  # 2^27 + 1 (Veltkamp)
_INV_SQRT_TWO_HIGH = (_SPLITTER * INV_SQRT_TWO[0]) - (
    _SPLITTER * INV_SQRT_TWO[0] - INV_SQRT_TWO[0]
)
_INV_SQRT_TWO_LOW = INV_SQRT_TWO[0] - _INV_SQRT_TWO_HIGH

LOG_MIN = -744.0
LOG_MAX = 709.0
SINH_LIMIT = 710.0
LOGIT_LIMIT = 744.0


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def safe_log(value: float) -> float:
    """Return ``log(value)`` with ``log(0) = -inf``.

    Args:
        value: Non-negative probability or density value.

    Returns:
        Natural logarithm, negative infinity at zero.

    References:
        [REF-PYTHON-MATH]. No probability equation is evaluated.

    """
    return math.log(value) if value > 0.0 else -math.inf


@_equation("EQ-DIST-LOGIS-002")
@_source("REF-JKB-1995", where="Chapter 23", relation="background")
def expit(t: float) -> float:
    """Return the logistic function ``1/(1+exp(-t))`` without overflow.

    Args:
        t: Finite real argument.

    Returns:
        Value in ``[0, 1]`` with full relative accuracy for negative ``t``.

    Equation:
        [EQ-DIST-LOGIS-002].

    References:
        [REF-JKB-1995, Chapter 23].

    """
    if t >= 0.0:
        return 1.0 / (1.0 + math.exp(-t))
    exponential = math.exp(t)
    return exponential / (1.0 + exponential)


@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def _clamped(value: float) -> float:
    """Map a possibly infinite residual into a large finite range.

    Args:
        value: Residual value, possibly infinite.

    Returns:
        The residual clipped to ``[-1e200, 1e200]``.

    References:
        [REF-BRENT-1973, Chapter 4]. This is a floating-point guard only.

    """
    if value != value:
        raise ArithmeticError("quantile residual evaluated to NaN")
    return max(-_RESIDUAL_CLAMP, min(_RESIDUAL_CLAMP, value))


@_equation("EQ-DIST-INV-001")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def brent_increasing(
    residual: Callable[[float], float],
    low: float,
    high: float,
    residual_low: float,
    residual_high: float,
) -> float:
    """Locate a root of a non-decreasing residual inside a sign-change bracket.

    This is Brent's zeroin combination of bisection, secant, and inverse
    quadratic interpolation with tolerance ``2 eps |t| + 5e-31``.

    Args:
        residual: Non-decreasing residual function of the coordinate ``t``.
        low: Bracket end with non-positive residual.
        high: Bracket end with non-negative residual.
        residual_low: Residual at ``low``.
        residual_high: Residual at ``high``.

    Returns:
        Coordinate ``t`` with a near-zero residual.

    Equation:
        [EQ-DIST-INV-001].

    References:
        [REF-BRENT-1973, Chapter 4].

    """
    a, b = low, high
    fa, fb = _clamped(residual_low), _clamped(residual_high)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    c, fc = b, fb
    d = e = b - a
    for _ in range(_MAX_BRENT_ITERATIONS):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tolerance = 2.0 * _EPSILON * abs(b) + 0.5e-30
        midpoint = 0.5 * (c - b)
        if abs(midpoint) <= tolerance or fb == 0.0:
            return b
        if abs(e) >= tolerance and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * midpoint * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * midpoint * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            limit = min(3.0 * midpoint * q - abs(tolerance * q), abs(e * q))
            if 2.0 * p < limit:
                e = d
                d = p / q
            else:
                d = midpoint
                e = d
        else:
            d = midpoint
            e = d
        a, fa = b, fb
        if abs(d) > tolerance:
            b += d
        else:
            b += math.copysign(tolerance, midpoint)
        fb = _clamped(residual(b))
    return b


@_equation("EQ-DIST-INV-001")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def invert_increasing(
    residual: Callable[[float], float],
    start: float,
    minimum: float,
    maximum: float,
) -> float:
    """Bracket and solve ``residual(t) = 0`` for a non-decreasing residual.

    The bracket grows geometrically from ``start`` until the residual changes
    sign or a coordinate limit is reached; Brent's method then refines it.

    Args:
        residual: Non-decreasing residual of the coordinate ``t``.
        start: Initial coordinate guess.
        minimum: Finite lower coordinate limit.
        maximum: Finite upper coordinate limit.

    Returns:
        Root coordinate. When the residual keeps one sign up to a coordinate
        limit, the root lies beyond the representable range and ``inf``
        (residual still negative at ``maximum``) or ``-inf`` (still positive
        at ``minimum``) is returned, so callers map it to the true limit of
        their support (for example ``inf`` or ``0``) instead of a finite but
        wrong boundary value.

    Equation:
        [EQ-DIST-INV-001].

    References:
        [REF-BRENT-1973, Chapter 4].

    """
    origin = min(max(start, minimum), maximum)
    value = _clamped(residual(origin))
    if value == 0.0:
        return origin
    step = 1.0
    if value < 0.0:
        low, value_low = origin, value
        for _ in range(_MAX_BRACKET_EXPANSIONS):
            high = min(origin + step, maximum)
            value_high = _clamped(residual(high))
            if value_high >= 0.0:
                return brent_increasing(residual, low, high, value_low, value_high)
            if high >= maximum:
                return math.inf
            low, value_low = high, value_high
            step *= 2.0
        return low
    high, value_high = origin, value
    for _ in range(_MAX_BRACKET_EXPANSIONS):
        low = max(origin - step, minimum)
        value_low = _clamped(residual(low))
        if value_low <= 0.0:
            return brent_increasing(residual, low, high, value_low, value_high)
        if low <= minimum:
            return -math.inf
        high, value_high = low, value_low
        step *= 2.0
    return high


@_equation("EQ-DIST-INV-001")
@_equation("EQ-DIST-ISF-001")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
@_source("REF-NIST-DLMF-GAMMA", where="Section 8.10", relation="background")
def solve_tail_quantile(
    lower_probability: float,
    upper_probability: float,
    *,
    log_cdf: Callable[[float], float],
    log_sf: Callable[[float], float],
    to_x: Callable[[float], float],
    start: float,
    minimum: float,
    maximum: float,
) -> float:
    """Invert whichever tail carries the smaller probability, in log space.

    ``lower_probability`` and ``upper_probability`` must sum to one
    mathematically. The smaller one is matched through ``log F(x) = log p``
    or ``log S(x) = log q``, so far-tail quantiles keep relative accuracy.

    Args:
        lower_probability: Target ``p = F(x)`` in ``(0, 1)``.
        upper_probability: Target ``q = S(x)`` in ``(0, 1)``.
        log_cdf: Log cumulative distribution function of ``x``.
        log_sf: Log survival function of ``x``.
        to_x: Increasing map from coordinate ``t`` to the support.
        start: Initial coordinate guess.
        minimum: Finite lower coordinate limit.
        maximum: Finite upper coordinate limit.

    Returns:
        Quantile ``x`` in the distribution support. ``to_x`` is evaluated at
        ``+-inf`` when the quantile lies beyond the coordinate limits, so it
        must map infinite coordinates to the support limits (``sinh``,
        :func:`expit`, and :func:`bounded_exp` do).

    Equation:
        [EQ-DIST-INV-001], [EQ-DIST-ISF-001].

    References:
        [REF-BRENT-1973, Chapter 4], [REF-NIST-DLMF-GAMMA, Section 8.10].

    """
    if lower_probability <= upper_probability:
        target = math.log(lower_probability)

        def residual(t: float) -> float:
            """Return ``log F(x(t)) - log p``, with infinite ``x`` as limits.

            References:
                [EQ-DIST-INV-001], [REF-BRENT-1973].

            """
            point = to_x(t)
            if point == math.inf:
                return -target
            if point == -math.inf:
                return -math.inf
            return log_cdf(point) - target

    else:
        target = math.log(upper_probability)

        def residual(t: float) -> float:
            """Return ``log q - log S(x(t))``, with infinite ``x`` as limits.

            References:
                [EQ-DIST-INV-001], [REF-BRENT-1973].

            """
            point = to_x(t)
            if point == math.inf:
                return math.inf
            if point == -math.inf:
                return target
            return target - log_sf(point)

    return to_x(invert_increasing(residual, start, minimum, maximum))


@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def _double_index(value: float) -> int:
    """Return the order-preserving integer index of a non-negative double.

    Args:
        value: Finite or infinite non-negative double.

    Returns:
        The IEEE 754 bit pattern read as an integer; adjacent doubles have
        adjacent indices and the order of the integers is the order of the
        doubles.

    References:
        [REF-BRENT-1973, Chapter 4]. This is a floating-point guard only.

    """
    return int(struct.unpack("<q", struct.pack("<d", value))[0])


@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def _double_at(index: int) -> float:
    """Return the non-negative double whose index is ``index``.

    Args:
        index: Integer produced by :func:`_double_index`.

    Returns:
        The double with that bit pattern.

    References:
        [REF-BRENT-1973, Chapter 4]. This is a floating-point guard only.

    """
    return float(struct.unpack("<d", struct.pack("<q", index))[0])


@_equation("EQ-DIST-INV-001")
@_equation("EQ-DIST-ISF-001")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def snap_to_double_grid(
    point: float,
    lower_probability: float,
    upper_probability: float,
    *,
    log_cdf: Callable[[float], float],
    log_sf: Callable[[float], float],
    small: float,
    large: float,
    top: float,
    beyond: float,
) -> float:
    """Return the grid inverse ``min{x : F(x) >= p}`` near an end of the range.

    Where the quantile coordinate saturates (``expit`` rounds to one, ``exp``
    underflows into the subnormals or overflows), one double step of ``x``
    changes ``F`` by a finite amount and a smooth-coordinate solver can stop one
    double short of the answer or on the wrong side of a jump. This routine
    replaces the solver's point, only when it lies in one of the two end
    windows ``[0, small)`` or ``[large, inf]``, by the smallest double ``x``
    with ``F(x) >= p`` (equivalently ``S(x) <= q``), found by bisection on the
    integer index of the doubles. The comparison uses the smaller of the two
    tail probabilities in log space, so ``isf(q)`` never goes through ``1 - q``.
    The bisection range is at most the span of the window, so at most 64 tail
    evaluations are made, plus the two end checks.

    Args:
        point: Solver result in ``[0, inf]``.
        lower_probability: Target ``p = F(x)`` in ``(0, 1)``.
        upper_probability: Complementary target ``q = S(x)`` in ``(0, 1)``.
        log_cdf: Log cumulative distribution function on positive doubles.
        log_sf: Log survival function on positive doubles.
        small: Smallest double outside the lower window (``F(0) = 0`` is
            taken as below any positive target, so zero is never returned
            for a positive target the window can reach).
        large: Smallest double of the upper window.
        top: Largest double the support allows (``1.0`` or the largest
            finite double).
        beyond: Value returned when even ``top`` does not reach the target
            (``top`` itself for a closed support, ``inf`` otherwise).

    Returns:
        ``point`` unchanged outside the windows or when the window does not
        contain the crossing; otherwise the grid inverse.

    Equation:
        [EQ-DIST-INV-001], [EQ-DIST-ISF-001].

    References:
        [REF-BRENT-1973, Chapter 4].

    """
    if lower_probability <= upper_probability:
        target = math.log(lower_probability)

        def accepts(x: float) -> bool:
            """Tell whether ``log F(x) >= log p``.

            References:
                [EQ-DIST-INV-001], [REF-BRENT-1973].

            """
            return log_cdf(x) >= target

    else:
        target = math.log(upper_probability)

        def accepts(x: float) -> bool:
            """Tell whether ``log S(x) <= log q``.

            References:
                [EQ-DIST-ISF-001], [REF-BRENT-1973].

            """
            return log_sf(x) <= target

    if small <= point < large:
        return point
    if point < small:
        low, high = 0.0, small
        if not accepts(high):
            return point
    else:
        low, high = large, top
        if accepts(low):
            return point
        if not accepts(high):
            return beyond
    first, last = _double_index(low), _double_index(high)
    while last - first > 1:
        middle = (first + last) // 2
        if accepts(_double_at(middle)):
            last = middle
        else:
            first = middle
    return _double_at(last)


_LOG_FLOAT_MAX = math.log(sys.float_info.max)
_LOG_DENSITY_UNDERFLOW = -745.2


@_equation("EQ-DIST-BASE-005")
@_source("REF-HIGHAM-2002", where="Section 2.1", relation="background")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.exp",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def density_from_log(log_density: float) -> float:
    """Return ``exp(log f)`` saturating at the ends of the float range.

    A density above the largest float (an integrable singularity approached
    closely, or a scale near the smallest normal float) is ``inf`` rather than
    an ``OverflowError``; one below the smallest subnormal is ``0``.

    Args:
        log_density: Natural logarithm of a density, possibly ``+-inf``.

    Returns:
        Non-negative density value (NaN propagates unchanged).

    Equation:
        [EQ-DIST-BASE-005].

    References:
        [REF-HIGHAM-2002, Section 2.1], [REF-PYTHON-MATH].

    """
    if log_density > _LOG_FLOAT_MAX:
        return math.inf
    if log_density < _LOG_DENSITY_UNDERFLOW:
        return 0.0
    return math.exp(log_density)


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.exp",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def bounded_exp(t: float) -> float:
    """Return ``exp(t)`` for a coordinate limited to the finite float range.

    Args:
        t: Coordinate in ``[LOG_MIN, LOG_MAX]``, or ``+-inf`` for the limits
            reported by :func:`invert_increasing`.

    Returns:
        Positive value ``exp(t)``; ``inf`` at ``t = inf`` and ``0`` at
        ``t = -inf``.

    References:
        [REF-PYTHON-MATH]. No probability equation is evaluated.

    """
    if t == math.inf:
        return math.inf
    if t == -math.inf:
        return 0.0
    return math.exp(min(max(t, LOG_MIN), LOG_MAX))


@_equation("EQ-DIST-NORM-007")
@_equation("EQ-NUM-DD-001")
@_source("REF-DEKKER-1971", where=None, relation="background")
def standardized_double_double(x: float, mu: float, sigma: float) -> DoubleDouble:
    """Return ``z = (x - mu)/sigma`` as a double-double ``hi + lo``.

    ``x - mu`` is split exactly by ``two_sum``; the quotient's remainder
    ``x - mu - hi sigma`` is formed exactly by ``two_product`` and divided by
    ``sigma`` once more. A rounded ``z`` would perturb ``Phi(z)`` by a
    relative ``z^2 2^-53`` in the tails; the double-double ``z`` leaves
    ``2^-106 z^2``.

    Args:
        x: Finite point.
        mu: Finite location.
        sigma: Finite positive scale.

    Returns:
        ``(hi, lo)`` with ``hi = fl(fl(x - mu)/sigma)``; ``lo = 0`` when
        ``|hi| < 0.7`` (where it cannot matter) or ``hi`` is not finite. A
        quotient that overflows gives ``hi`` equal to the infinity with the
        sign of ``x - mu`` and ``lo = 0``.

    Equation:
        [EQ-NUM-DD-001], [EQ-DIST-NORM-007].

    References:
        [REF-DEKKER-1971].

    """
    difference, difference_low = two_sum(x, -mu)
    high = difference / sigma
    if (
        abs(high) < _COMPENSATION_START
        or not math.isfinite(difference_low)
        or not math.isfinite(high)
    ):
        # |z| < 0.7: Phi is well conditioned (relative condition below 0.5),
        # so the trailing part changes no result by more than half an ulp.
        # A quotient that overflows is the signed infinity with no trailing
        # part; the compensation below would turn it into NaN.
        return high, 0.0
    product, error = two_product(high, sigma)
    remainder = ((difference - product) - error) + difference_low
    low = remainder / sigma
    total = high + low
    return total, low - (total - high)


@_equation("EQ-DIST-NORM-007")
@_source("REF-DEKKER-1971", where=None, relation="background")
@_source("REF-NIST-DLMF", where="Sections 7.2 and 7.10", relation="background")
def standard_normal_sf_dd(z: DoubleDouble) -> float:
    """Return ``1 - Phi(z) = erfc(z/sqrt 2)/2`` for a double-double ``z``.

    ``z/sqrt 2`` is formed in double-double arithmetic and passed to
    :func:`~uncertis.numerics.special._double_double.erfc_double_double`, so neither
    the rounding of ``z`` nor that of the division by ``sqrt 2`` is
    amplified by the conditioning ``~ z^2`` of the tail. The result carries
    the error of ``math.erfc`` at an exact float argument (measured at most
    2.04 ulp on CPython 3.12, Windows) plus two roundings.

    Args:
        z: Double-double standardized point.

    Returns:
        Upper-tail probability.

    Equation:
        [EQ-DIST-NORM-007].

    References:
        [REF-NIST-DLMF, Sections 7.2 and 7.10], [REF-DEKKER-1971].

    """
    high, low = z
    argument = high * INV_SQRT_TWO[0]
    if abs(argument) < _COMPENSATION_START * INV_SQRT_TWO[0] or abs(high) > 1e300:
        return 0.5 * math.erfc(argument)
    # Inlined two_product(high, 1/sqrt 2) with the constant split once.
    scaled = _SPLITTER * high
    high_part = scaled - (scaled - high)
    low_part = high - high_part
    error = (
        (high_part * _INV_SQRT_TWO_HIGH - argument)
        + high_part * _INV_SQRT_TWO_LOW
        + low_part * _INV_SQRT_TWO_HIGH
    ) + low_part * _INV_SQRT_TWO_LOW
    trailing = error + high * INV_SQRT_TWO[1] + low * INV_SQRT_TWO[0]
    return 0.5 * erfc_double_double((argument, trailing))


@_equation("EQ-DIST-NORM-007")
@_equation("EQ-DIST-TN-004")
@_source("REF-DEKKER-1971", where=None, relation="background")
@_source("REF-NIST-DLMF", where="Sections 7.2 and 7.9", relation="background")
def log_standard_normal_sf(z: float, z_low: float = 0.0) -> float:
    """Return ``log(1 - Phi(z))`` beyond the underflow point of ``erfc``.

    The argument may be a double-double ``z + z_low``. For ``0 <= z < 35``
    the value is the logarithm of :func:`standard_normal_sf_dd`; for
    ``z < 0`` it is ``log1p(-Phi(z))`` with ``Phi(z) <= 1/2`` from the same
    function, so the logarithm keeps full relative accuracy where it is
    close to zero (``log(1 - Phi(z))`` of a rounded ``1 - Phi(z)`` lost up
    to ``1 - Phi(z)``'s ulp, about ``1e-16`` absolute, for every ``z < 0``
    above ``-5``). Further out the Mills ratio ``R(z) = (1 - Phi(z))/phi(z)``
    is evaluated by its continued fraction ``1/(z+1/(z+2/(z+3/(z+...))))``
    and ``z^2`` is formed exactly.

    Args:
        z: Real argument, possibly infinite.
        z_low: Trailing part of a double-double argument (default zero).

    Returns:
        Natural logarithm of the standard-normal upper tail.

    Equation:
        [EQ-DIST-TN-004], [EQ-DIST-NORM-007].

    References:
        [REF-NIST-DLMF, Sections 7.2 and 7.9], [REF-DEKKER-1971].

    """
    if z == math.inf:
        return -math.inf
    if z == -math.inf:
        return 0.0
    if z < 35.0:
        if z < 0.0:
            return math.log1p(-standard_normal_sf_dd((-z, -z_low)))
        return math.log(standard_normal_sf_dd((z, z_low)))
    fraction = z
    for index in range(40, 0, -1):
        fraction = z + index / fraction
    square, square_low = two_product(z, z)
    tail = (
        -0.5 * square_low
        - z * z_low
        - LOG_SQRT_TWO_PI[0]
        - math.log(fraction)
    )
    return -0.5 * square + tail


@_equation("EQ-DIST-NORM-007")
@_equation("EQ-DIST-TN-004")
@_source("REF-NIST-DLMF", where="Sections 7.2 and 7.9", relation="background")
def log_standard_normal_cdf(z: float, z_low: float = 0.0) -> float:
    """Return ``log Phi(z)`` with full accuracy in both tails.

    Args:
        z: Real argument, possibly infinite.
        z_low: Trailing part of a double-double argument (default zero).

    Returns:
        Natural logarithm of the standard-normal CDF.

    Equation:
        [EQ-DIST-TN-004], [EQ-DIST-NORM-007].

    References:
        [REF-NIST-DLMF, Sections 7.2 and 7.9].

    """
    return log_standard_normal_sf(-z, -z_low)


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.exp, math.expm1, math.log, math.log1p",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def log_diff_exp(larger: float, smaller: float) -> float:
    """Return ``log(exp(larger) - exp(smaller))`` for ``larger >= smaller``.

    Args:
        larger: Larger logarithm, finite or ``-inf``.
        smaller: Smaller logarithm, possibly ``-inf``.

    Returns:
        Log of the positive difference, ``-inf`` when the two coincide.

    References:
        [REF-PYTHON-MATH]. No probability equation is evaluated.

    """
    if larger == -math.inf or smaller >= larger:
        return -math.inf
    if smaller == -math.inf:
        return larger
    gap = smaller - larger
    if gap > -math.log(2.0):
        return larger + math.log(-math.expm1(gap))
    return larger + math.log1p(-math.exp(gap))


@_equation("EQ-DIST-TN-002")
@_equation("EQ-DIST-TN-004")
@_source("REF-NIST-DLMF", where="Sections 7.2 and 7.9", relation="background")
def log_normal_interval_mass(lower: float, upper: float) -> float:
    """Return ``log(Phi(upper) - Phi(lower))`` without tail cancellation.

    Intervals in one half-line subtract the smaller tail in log space; an
    interval containing zero uses ``erf``, whose two terms have opposite signs.

    Args:
        lower: Lower standardized endpoint, possibly ``-inf``.
        upper: Upper standardized endpoint, possibly ``inf``.

    Returns:
        Log standard-normal probability of ``[lower, upper]``.

    Equation:
        [EQ-DIST-TN-002], [EQ-DIST-TN-004].

    References:
        [REF-NIST-DLMF, Sections 7.2 and 7.9].

    """
    if upper <= lower:
        return -math.inf
    if lower >= 0.0:
        return log_diff_exp(
            log_standard_normal_sf(lower), log_standard_normal_sf(upper)
        )
    if upper <= 0.0:
        return log_diff_exp(
            log_standard_normal_cdf(upper), log_standard_normal_cdf(lower)
        )
    high = 1.0 if upper == math.inf else math.erf(upper / _SQRT_TWO)
    low = -1.0 if lower == -math.inf else math.erf(lower / _SQRT_TWO)
    return math.log(0.5 * (high - low))


@_equation("EQ-DIST-TN-005")
@_source("REF-JKB-1994", where="Chapter 13", relation="background")
@_source("REF-NIST-DLMF", where="Section 7.2", relation="background")
def log_normal_short_mass(anchor: float, width: float) -> float:
    """Return ``log(Phi(anchor + width) - Phi(anchor))`` for a short interval.

    The integrand ``phi(anchor) exp(-anchor s - s^2/2)`` is expanded in its
    Taylor series ``sum c_n s^n`` with ``c_0 = 1``, ``c_1 = -anchor`` and
    ``(n+1) c_(n+1) = -anchor c_n - c_(n-1)``, then integrated termwise. The
    width enters directly, so no difference of nearly equal standardized
    points is formed. Intended for ``width (|anchor| + width) <= 1/2``.

    Args:
        anchor: Finite standardized interval start.
        width: Positive standardized interval width.

    Returns:
        Log standard-normal probability of ``[anchor, anchor + width]``.

    Equation:
        [EQ-DIST-TN-005].

    References:
        [REF-NIST-DLMF, Section 7.2], [REF-JKB-1994, Chapter 13].

    """
    previous, current = 0.0, 1.0
    power = width
    total = width
    small_terms = 0
    for order in range(1, 200):
        following = (-anchor * current - previous) / order
        power *= width
        term = following * power / (order + 1)
        total += term
        previous, current = current, following
        small_terms = small_terms + 1 if abs(term) <= 1e-17 * abs(total) else 0
        if small_terms >= 2:
            break
    return -0.5 * anchor * anchor - _LOG_SQRT_TWO_PI + math.log(total)


@_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
@_source("REF-MATSUMOTO-NISHIMURA-1998", where=None, relation="background")
def open_unit(generator: random.Random) -> float:
    """Draw a uniform variate strictly inside ``(0, 1)``.

    Args:
        generator: Call-local pseudo-random generator.

    Returns:
        Uniform value excluding both endpoints.

    References:
        [REF-DEVROYE-1986, Chapter II], [REF-MATSUMOTO-NISHIMURA-1998].

    """
    while True:
        value = generator.random()
        if value > 0.0:
            return value


@_equation("EQ-DIST-GAM-005")
@_source("REF-MARSAGLIA-TSANG-2000", where=None, relation="background")
def log_standard_gamma_variate(shape: float, generator: random.Random) -> float:
    """Draw ``log G`` for ``G ~ Gamma(shape, 1)`` by Marsaglia-Tsang.

    For ``shape >= 1`` the squeeze-and-reject method with ``d = shape - 1/3``
    and ``c = 1/sqrt(9 d)`` returns ``d v``. For ``shape < 1`` the boost
    ``G = G' U^(1/shape)`` with ``G' ~ Gamma(shape + 1, 1)`` is applied in log
    space so tiny variates do not underflow before the caller combines them.

    Args:
        shape: Finite positive shape.
        generator: Call-local pseudo-random generator.

    Returns:
        Natural logarithm of one gamma variate.

    Equation:
        [EQ-DIST-GAM-005].

    References:
        [REF-MARSAGLIA-TSANG-2000].

    """
    if shape < 1.0:
        boosted = log_standard_gamma_variate(shape + 1.0, generator)
        return boosted + math.log(open_unit(generator)) / shape
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        x = generator.gauss(0.0, 1.0)
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v = v * v * v
        u = open_unit(generator)
        squared = x * x
        if u < 1.0 - 0.0331 * squared * squared:
            return math.log(d * v)
        if math.log(u) < 0.5 * squared + d * (1.0 - v + math.log(v)):
            return math.log(d * v)
