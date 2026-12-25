"""Elementary functions of a double with a proved enclosure.

The C library does not promise how accurate ``exp`` or ``sin`` is, so a proof
cannot rest on it. Each function here returns two doubles ``lo <= f(x) <= hi``
that follow from integer arithmetic alone [EQ-VER-FIX-001].

A double is an integer times a power of two, so the argument enters without
error. All later quantities are integers ``n`` that stand for ``n / 2**p``. A
floor division loses less than one unit, a constant (``pi``, ``log 2``) is known
to one unit, and the series are cut where the remaining terms are below one
unit. The sum of these errors is a small number of units that is computed or
bounded in each routine and is added to the result before it is rounded
outward to a double. With 128 bits after the point (more for small arguments,
large arguments of the trigonometric functions and small values of ``erfc``)
the two doubles are neighbours, or equal when the value is exact, except when
the value lies within about ``2**-60`` relative of a double.

References:
    [EQ-VER-FIX-001], [REF-MOORE-KEARFOTT-CLOUD-2009], [REF-RUMP-2010].

"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from fractions import Fraction
from functools import lru_cache
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

Bounds = tuple[float, float]
#: An integer with a bound of its error, both in units of ``2**-p``.
Fixed = tuple[int, int]

_BITS: Final = 128
#: Below these sizes the first omitted term of the series at zero is less than
#: one step of the result: ``x^3/3`` and ``x^2/2`` respectively.
_CUBIC: Final = 2.0**-27
_QUADRATIC: Final = 2.0**-54
_LARGEST: Final = sys.float_info.max
_SMALLEST: Final = 5e-324
#: Searches over boxes ask for the same end points again and again.
_REMEMBERED: Final = 2**14


@_source("REF-RUMP-2010", where=None, relation="background")
def round_down(n: int, exponent: int) -> float:
    """Return the largest double that is at most ``n 2**exponent``.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    if n == 0:
        return 0.0
    length = abs(n).bit_length()
    # The last bit of the result: 53 bits, or the subnormal spacing.
    last = max(exponent + length - 53, -1074)
    shift = last - exponent
    kept = n >> shift if shift > 0 else n << -shift
    try:
        return math.ldexp(kept, last)
    except OverflowError:
        return _LARGEST if n > 0 else -math.inf


@_source("REF-RUMP-2010", where=None, relation="background")
def round_up(n: int, exponent: int) -> float:
    """Return the smallest double that is at least ``n 2**exponent``.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    return -round_down(-n, exponent)


@_source("REF-RUMP-2010", where=None, relation="background")
def fraction_bounds(value: Fraction) -> Bounds:
    """Return the two doubles around a rational number (equal when exact).

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    top, bottom = value.numerator, value.denominator
    # 64 bits of the quotient decide both roundings together with the remainder.
    shift = max(0, 64 - abs(top).bit_length() + bottom.bit_length())
    quotient, remainder = divmod(top << shift, bottom)
    return (
        round_down(quotient, -shift),
        round_up(quotient + (remainder != 0), -shift),
    )


@_source("REF-RUMP-2010", where=None, relation="background")
def _split(x: float) -> tuple[int, int]:
    """Return integers ``(m, e)`` with ``x = m 2**e`` exactly.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    mantissa, exponent = math.frexp(x)
    return int(mantissa * 9007199254740992.0), exponent - 53


@_source("REF-RUMP-2010", where=None, relation="background")
def _shift(n: int, amount: int) -> Fixed:
    """Return ``n 2**amount`` as an integer with its error in units.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    if amount >= 0:
        return n << amount, 0
    return n >> -amount, 1


@_source("REF-RUMP-2010", where=None, relation="background")
def _outward(value: Fixed, exponent: int) -> Bounds:
    """Round ``(n +- e) 2**exponent`` outward to doubles.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    n, error = value
    return round_down(n - error, exponent), round_up(n + error, exponent)


@_source("REF-RUMP-2010", where=None, relation="background")
def _guard(x: float) -> int:
    """Return the fraction bits for a function that vanishes like ``x`` at zero.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    return _BITS + max(0, -math.frexp(x)[1])


@_source("REF-RUMP-2010", where=None, relation="background")
def _beside(x: float, larger: bool) -> Bounds:
    """Return ``x`` and its neighbour above or below in absolute value.

    For a function with ``|x| < |f(x)| < |x| (1 + 2**-53)`` (``larger``) or
    ``|x| (1 - 2**-53) < |f(x)| < |x|``: two neighbouring doubles differ by at
    least ``2**-53`` relative.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    other = math.nextafter(x, math.copysign(math.inf, x) if larger else 0.0)
    return (x, other) if x < other else (other, x)


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _arctan_series(z: int, error: int, p: int, sign: int) -> Fixed:
    """Sum ``z + s z^3/3 + z^5/5 + s z^7/7 + ...`` for ``|z| <= 1/4``.

    ``sign = -1`` gives the arctangent, ``sign = 1`` the inverse hyperbolic
    tangent. With an error ``E`` of the argument the powers carry at most
    ``E`` and then ``0.19 E + 1.5`` units, each division adds one, and the cut
    tail is below one unit: at most ``2 E + 2 K + 4`` units after ``K`` terms.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    square = z * z >> p
    total = power = z
    k = 1
    while power not in (0, -1):
        power = power * square >> p
        k += 2
        term = power // k
        total += -term if sign < 0 and k % 4 == 3 else term
    return total, 2 * error + k + 6


@lru_cache(maxsize=64)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def fixed_pi(p: int) -> int:
    """Return ``pi 2**p`` with an error below one unit.

    Machin's formula ``pi = 16 atan(1/5) - 4 atan(1/239)`` with 32 more bits.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    q = p + 32
    fifth, e1 = _arctan_series((1 << q) // 5, 1, q, -1)
    other, e2 = _arctan_series((1 << q) // 239, 1, q, -1)
    value = 16 * fifth - 4 * other
    assert 16 * e1 + 4 * e2 < 1 << 30
    # Rounding to nearest leaves half a unit for the error above.
    return (value + (1 << 31)) >> 32


@lru_cache(maxsize=64)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def fixed_log2(p: int) -> int:
    """Return ``log(2) 2**p`` with an error below one unit.

    ``log 2 = 4 atanh(1/7) + 2 atanh(1/17)``, which is the logarithm of
    ``(4/3)^2 (9/8)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    q = p + 32
    seventh, e1 = _arctan_series((1 << q) // 7, 1, q, 1)
    other, e2 = _arctan_series((1 << q) // 17, 1, q, 1)
    value = 4 * seventh + 2 * other
    assert 4 * e1 + 2 * e2 < 1 << 30
    return (value + (1 << 31)) >> 32


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _exponential(argument: Fixed, p: int) -> tuple[int, int, int]:
    """Return ``(n, e, k)`` with ``exp(x) = (n +- e) 2**(k - p)``.

    The argument is reduced by a multiple of ``log 2`` to ``|r| <= 0.36``. In
    the series for ``exp(r)`` the errors ``d_k`` of the terms satisfy ``d_1 <=
    E + 2`` and ``d_k <= d_(k-1)/2 + E T_(k-1)/k + 3/2``, whose sum over ``K``
    terms is at most ``4 E + 3 K + 1``; the tail is below seven units.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    x, error = argument
    log2 = fixed_log2(p)
    k = (2 * x + log2) // (2 * log2)
    r = x - k * log2
    error += abs(k)
    total = term = 1 << p
    count = 0
    while term not in (0, -1):
        count += 1
        term = (term * r >> p) // count
        total += term
    return total, 4 * error + 3 * count + 8, k


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _sine_cosine(r: int, error: int, p: int) -> tuple[Fixed, Fixed]:
    """Return sine and cosine of a fixed-point number with ``|r| <= 0.8``.

    The terms are divided by at least two, so the bound of
    :func:`_exponential` covers both series.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    square = r * r >> p
    results = []
    for term, start in ((r, 2), (1 << p, 1)):
        total, k = term, start
        while term not in (0, -1):
            term = -(term * square >> p) // (k * (k + 1))
            total += term
            k += 2
        results.append((total, 4 * error + 2 * k + 8))
    return results[0], results[1]


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _logarithm(x: float) -> tuple[Fixed, int]:
    """Return ``log x`` in fixed point with the number of fraction bits.

    ``x = 2**k (a / b)`` with ``a / b`` between about ``0.7`` and ``1.42``, and
    ``log(a/b) = 2 atanh((a - b)/(a + b))``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    mantissa, k = math.frexp(x)
    if mantissa < 0.7071:
        mantissa *= 2.0
        k -= 1
    a, b = int(mantissa * 9007199254740992.0), 1 << 53
    p = _BITS + 64
    if a == b:
        return (k * fixed_log2(p), abs(k)), p
    total, error = _arctan_series(((a - b) << p) // (a + b), 1, p, 1)
    return (2 * total + k * fixed_log2(p), 2 * error + abs(k)), p


@lru_cache(maxsize=512)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _arctan_node(i: int, p: int) -> Fixed:
    """Return ``atan(i/8)`` for ``i = 0, ..., 8``, summed over steps of 1/8.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if i == 0:
        return 0, 0
    before, error = _arctan_node(i - 1, p)
    # atan(u) - atan(v) = atan((u - v)/(1 + u v)) with u = i/8, v = (i - 1)/8.
    step, extra = _arctan_series((8 << p) // (64 + i * (i - 1)), 1, p, -1)
    return before + step, error + extra


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _arctan_ratio(a: int, b: int, p: int) -> Fixed:
    """Return ``atan(a/b)`` for integers ``a >= 0`` and ``b > 0``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if a > b:
        value, error = _arctan_ratio(b, a, p)
        return (fixed_pi(p + 1) >> 2) - value, error + 2
    i = (16 * a + b) // (2 * b)
    node, error = _arctan_node(i, p)
    z = ((8 * a - i * b) << p) // (8 * b + i * a)
    value, extra = _arctan_series(z, 1, p, -1)
    return node + value, error + extra


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _reduced(x: float) -> tuple[int, int, int, int]:
    """Return ``(n, r, e, p)`` with ``x = n pi/2 + r`` and ``|r| <= pi/4``.

    The fraction bits grow with the exponent of ``x``, so that the error of
    ``n`` times ``pi/2`` stays below ``2**-120``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    m, e = _split(x)
    p = _BITS + abs(math.frexp(x)[1])
    scaled, error = _shift(m, e + p)
    quarter = fixed_pi(p - 1)
    n = (2 * scaled + quarter) // (2 * quarter)
    r = scaled - n * quarter
    error += abs(n)
    surplus = p - 2 * _BITS
    if surplus > 0:  # a large argument: the bits below 2**-256 are not needed
        r, error, p = r >> surplus, (error >> surplus) + 2, 2 * _BITS
    return n, r, error, p


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def quadrant(x: float) -> int:
    """Return ``floor(x / (pi/2))``.

    ``x`` is rational and ``pi`` is not, so ``x`` differs from every multiple of
    ``pi/2`` except zero, and enough bits decide the floor.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 0.0:
        return 0
    m, e = _split(x)
    p = _BITS + abs(math.frexp(x)[1])
    while True:
        scaled, error = _shift(m, e + p)
        quarter = fixed_pi(p - 1)
        n, rest = divmod(scaled, quarter)
        error += abs(n) + 1
        if error < rest < quarter - error:
            return n
        p *= 2


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def exp_bounds(x: float) -> Bounds:
    """Return doubles around ``exp(x)`` for a finite ``x``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 0.0:
        return 1.0, 1.0
    if x > 710.0:
        return _LARGEST, math.inf
    if x < -746.0:
        return 0.0, _SMALLEST
    if abs(x) < _QUADRATIC:
        return _beside(1.0, x > 0.0)
    m, e = _split(x)
    n, error, k = _exponential(_shift(m, e + _BITS), _BITS)
    return _outward((n, error), k - _BITS)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def expm1_bounds(x: float) -> Bounds:
    """Return doubles around ``exp(x) - 1``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 0.0:
        return 0.0, 0.0
    if x > 710.0:
        return _LARGEST, math.inf
    if x < -746.0:
        return -1.0, math.nextafter(-1.0, 0.0)
    if abs(x) < _QUADRATIC:  # x < exp(x) - 1
        return x, math.nextafter(x, math.inf)
    p = _guard(x)
    m, e = _split(x)
    n, error, k = _exponential(_shift(m, e + p), p)
    if k >= 0:
        return _outward(((n << k) - (1 << p), error << k), -p)
    return _outward((n - (1 << p - k), error), k - p)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def log_bounds(x: float) -> Bounds:
    """Return doubles around ``log(x)`` for ``x > 0``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 1.0:
        return 0.0, 0.0
    value, p = _logarithm(x)
    return _outward(value, -p)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def log1p_bounds(x: float) -> Bounds:
    """Return doubles around ``log(1 + x)`` for ``x > -1``.

    ``1 + x`` is formed exactly as a ratio of integers.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 0.0:
        return 0.0, 0.0
    if abs(x) < _QUADRATIC:  # log(1 + x) < x
        return math.nextafter(x, -math.inf), x
    m, e = _split(x)
    if e >= 0:
        a, b = (m << e) + 1, 1
    else:
        a, b = m + (1 << -e), 1 << -e
    p = _guard(x) + 8
    k = a.bit_length() - b.bit_length()
    if k > 1 or k < -1:
        if k > 0:
            b <<= k
        else:
            a <<= -k
    else:
        k = 0
    # a/b lies in (1/4, 4); two halvings by the exact ratio 3/2 bring the
    # argument of the series below one quarter.
    total, error = k * fixed_log2(p), abs(k)
    while 5 * a > 8 * b:
        a *= 2
        b *= 3
        total, error = total + _log_three_halves(p), error + 2
    while 8 * a < 5 * b:
        a *= 3
        b *= 2
        total, error = total - _log_three_halves(p), error + 2
    z = ((a - b) << p) // (a + b)
    value, extra = _arctan_series(z, 1, p, 1)
    return _outward((2 * value + total, 2 * extra + error), -p)


@lru_cache(maxsize=64)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _log_three_halves(p: int) -> int:
    """Return ``log(3/2) 2**p`` with an error below one unit.

    ``log(3/2) = 2 atanh(1/5)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    q = p + 32
    value, error = _arctan_series((1 << q) // 5, 1, q, 1)
    assert 2 * error < 1 << 30
    return (2 * value + (1 << 31)) >> 32


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _trigonometric(x: float, shift: int) -> Bounds:
    """Return doubles around ``sin(x + shift pi/2)`` for ``x != 0``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    n, r, error, p = _reduced(x)
    pair = _sine_cosine(r, error, p)
    turn = (n + shift) % 4
    value, bound = pair[turn % 2]
    lo, hi = _outward((-value if turn >= 2 else value, bound), -p)
    return max(lo, -1.0), min(hi, 1.0)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
def sin_bounds(x: float) -> Bounds:
    """Return doubles around ``sin(x)``.

    References:
        [EQ-VER-FIX-001]. The bounds of the enclosure are evaluated.

    """
    if abs(x) < _CUBIC:
        return _beside(x, False) if x else (0.0, 0.0)
    return _trigonometric(x, 0)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
def cos_bounds(x: float) -> Bounds:
    """Return doubles around ``cos(x)``.

    References:
        [EQ-VER-FIX-001]. The bounds of the enclosure are evaluated.

    """
    if abs(x) < _CUBIC:
        return _beside(1.0, False) if x else (1.0, 1.0)
    return _trigonometric(x, 1)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def tan_bounds(x: float) -> Bounds:
    """Return doubles around ``tan(x)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if abs(x) < _CUBIC:
        return _beside(x, True) if x else (0.0, 0.0)
    n, r, error, p = _reduced(x)
    (s, e1), (c, e2) = _sine_cosine(r, error, p)
    if n % 2:
        s, e1, c, e2 = c, e2, -s, e1
    return _ratio_bounds((s, e1), (c, e2))


@_source("REF-RUMP-2010", where=None, relation="background")
def _ratio_bounds(top: Fixed, bottom: Fixed) -> Bounds:
    """Return doubles around a quotient of two fixed-point numbers.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    n, e1 = top
    d, e2 = bottom
    if d < 0:
        n, d = -n, -d
    corners = [
        fraction_bounds(Fraction(a, b))
        for a in (n - e1, n + e1)
        for b in (d - e2, d + e2)
    ]
    return min(c[0] for c in corners), max(c[1] for c in corners)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def atan_bounds(x: float) -> Bounds:
    """Return doubles around ``atan(x)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if abs(x) < _CUBIC:
        return _beside(x, False) if x else (0.0, 0.0)
    if math.isinf(x):
        lo, hi = round_down(fixed_pi(127) - 1, -128), round_up(fixed_pi(127) + 1, -128)
        return (lo, hi) if x > 0 else (-hi, -lo)
    m, e = _split(abs(x))
    p = _guard(x)
    ratio = (m << e, 1) if e >= 0 else (m, 1 << -e)
    lo, hi = _outward(_arctan_ratio(*ratio, p), -p)
    return (lo, hi) if x > 0 else (-hi, -lo)


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def atan2_bounds(y: float, x: float) -> Bounds:
    """Return doubles around the angle of the point ``(x, y)``, not the origin.

    The angle lies in ``(-pi, pi]``. ``|y| / |x|`` is an exact ratio of
    integers, so no quotient is rounded.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if y == 0.0:
        return (0.0, 0.0) if x > 0.0 else acos_bounds(-1.0)
    top, scale = abs(y).as_integer_ratio()
    base, other = abs(x).as_integer_ratio()
    a, b = top * other, base * scale
    p = _BITS + max(0, b.bit_length() - a.bit_length())
    value, error = (
        (fixed_pi(p - 1), 1) if base == 0 else _arctan_ratio(a, b, p)
    )
    if x < 0.0:
        value, error = fixed_pi(p) - value, error + 1
    lo, hi = _outward((value, error), -p)
    return (lo, hi) if y > 0.0 else (-hi, -lo)


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _arctan_of_root(top: int, bottom: int, p: int) -> tuple[Fixed, Fixed]:
    """Return bounds of ``atan(sqrt(top/bottom))`` from an integer square root.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    # q bits of the root beyond the leading one of the ratio.
    q = 2 * p + max(0, bottom.bit_length() - top.bit_length()) + 2
    root = math.isqrt((top << 2 * q) // bottom)
    return _arctan_ratio(root, 1 << q, p), _arctan_ratio(root + 1, 1 << q, p)


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def asin_bounds(x: float) -> Bounds:
    """Return doubles around ``asin(x)`` for ``|x| <= 1``.

    ``asin(x) = atan(sqrt(x^2 / (1 - x^2)))`` for ``x > 0``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if abs(x) < _CUBIC:
        return _beside(x, True) if x else (0.0, 0.0)
    if abs(x) == 1.0:
        return atan_bounds(math.copysign(math.inf, x))
    top, bottom = abs(x).as_integer_ratio()
    p = _guard(x)
    low, high = _arctan_of_root(top * top, bottom * bottom - top * top, p)
    lo, hi = _outward(low, -p)[0], _outward(high, -p)[1]
    return (lo, hi) if x > 0 else (-hi, -lo)


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def acos_bounds(x: float) -> Bounds:
    """Return doubles around ``acos(x)`` for ``|x| <= 1``.

    ``acos(x) = 2 atan(sqrt((1 - x) / (1 + x)))``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 1.0:
        return 0.0, 0.0
    if x == -1.0:
        return round_down(fixed_pi(128) - 1, -128), round_up(fixed_pi(128) + 1, -128)
    top, bottom = x.as_integer_ratio()
    p = _BITS + 32
    low, high = _arctan_of_root(bottom - top, bottom + top, p)
    return _outward(low, 1 - p)[0], _outward(high, 1 - p)[1]


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _exponential_pair(x: float) -> tuple[Fixed, Fixed, int]:
    """Return ``exp(x)`` and ``exp(-x)`` for ``x > 0`` on one scale.

    The values are the fixed-point numbers times ``2**-s`` with the returned
    ``s``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    p = _guard(x)
    m, e = _split(x)
    argument, error = _shift(m, e + p)
    n1, e1, k1 = _exponential((argument, error), p)
    n2, e2, k2 = _exponential((-argument, error), p)
    # Both on the scale 2**(k2 - p), where k2 <= k1.
    return (n1 << (k1 - k2), e1 << (k1 - k2)), (n2, e2), p - k2


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def sinh_bounds(x: float) -> Bounds:
    """Return doubles around ``sinh(x)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if abs(x) < _CUBIC:
        return _beside(x, True) if x else (0.0, 0.0)
    if abs(x) > 711.0:
        return (_LARGEST, math.inf) if x > 0 else (-math.inf, -_LARGEST)
    (a, e1), (b, e2), s = _exponential_pair(abs(x))
    lo, hi = _outward((a - b, e1 + e2), -s - 1)
    return (lo, hi) if x > 0 else (-hi, -lo)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def cosh_bounds(x: float) -> Bounds:
    """Return doubles around ``cosh(x)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if abs(x) < _CUBIC:
        return _beside(1.0, True) if x else (1.0, 1.0)
    if abs(x) > 711.0:
        return _LARGEST, math.inf
    (a, e1), (b, e2), s = _exponential_pair(abs(x))
    lo, hi = _outward((a + b, e1 + e2), -s - 1)
    return max(lo, 1.0), hi


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def tanh_bounds(x: float) -> Bounds:
    """Return doubles around ``tanh(x)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if abs(x) < _CUBIC:
        return _beside(x, False) if x else (0.0, 0.0)
    if abs(x) > 30.0:
        below = math.nextafter(1.0, 0.0)
        return (below, 1.0) if x > 0 else (-1.0, -below)
    (a, e1), (b, e2), _ = _exponential_pair(abs(x))
    lo, hi = _ratio_bounds((a - b, e1 + e2), (a + b, e1 + e2))
    lo, hi = max(lo, 0.0), min(hi, 1.0)
    return (lo, hi) if x > 0 else (-hi, -lo)


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def sqrt_bounds(x: float) -> Bounds:
    """Return doubles around ``sqrt(x)`` for ``x >= 0``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 0.0:
        return 0.0, 0.0
    m, e = _split(x)
    if e % 2:
        m, e = 2 * m, e - 1
    m <<= 64
    root = math.isqrt(m)
    return (
        round_down(root, e // 2 - 32),
        round_up(root + (root * root != m), e // 2 - 32),
    )


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def power_bounds(x: float, exponent: float) -> Bounds:
    """Return doubles around ``x**exponent`` for ``x > 0``.

    ``x**y = exp(y log x)`` with a logarithm of 192 fraction bits and more for
    a large ``y``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 1.0 or exponent == 0.0:
        return 1.0, 1.0
    (value, error), p = _logarithm(x)
    m, e = _split(exponent)
    # y log x to about 50 bits, enough to see that the result is out of range.
    estimate = exponent * math.ldexp(value >> (p - 60), -60)
    if estimate > 710.0:
        return _LARGEST, math.inf
    if estimate < -747.0:
        return 0.0, _SMALLEST
    product, cut = _shift(value * m, e)
    spread, more = _shift(error * abs(m), e)
    n, bound, k = _exponential((product, spread + cut + more), p)
    return _outward((n, bound), k - p)


@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def _error_function(x: float, p: int) -> Fixed:
    """Return ``erf(x)`` for ``x > 0`` in fixed point.

    ``erf(x) = 2 pi^(-1/2) exp(-x^2) (x + 2 x^3/3 + 4 x^5/15 + ...)``. All
    terms are positive; their errors are carried along with them.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    m, e = _split(x)
    term, bound = _shift(m, e + p)
    double_square = _shift(2 * m * m, 2 * e + p)[0]
    total, error, d = term, bound, 1
    while term > 0 or d < 4.0 * x * x + 4.0:
        d += 2
        bound = ((bound * (double_square + 1) + term) >> p) // d + 2
        term = (term * double_square >> p) // d
        total += term
        error += bound
    error += 2 * bound + 2
    n, slack, k = _exponential(_shift(-m * m, 2 * e + p), p)
    # 2 / sqrt(pi) = sqrt(4 / pi).
    root = math.isqrt((4 << 3 * p) // fixed_pi(p))
    product = total * n
    spread = total * slack + error * (n + slack)
    result = product * root >> p
    width = (spread * (root + 4) + product * 4 >> p) + 1
    shift = p - k
    return result >> shift, (width >> shift) + 2


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def erf_bounds(x: float) -> Bounds:
    """Return doubles around ``erf(x)``.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 0.0:
        return 0.0, 0.0
    size = abs(x)
    if size > 6.0:  # 1 - erf(6) < 2.2e-17
        lo, hi = math.nextafter(1.0, 0.0), 1.0
    elif size < 2.0**-40:  # 2 x / sqrt(pi) (1 - x^2/3) < erf(x) < 2 x / sqrt(pi)
        m, e = _split(size)
        value = m * math.isqrt((4 << 3 * _BITS) // fixed_pi(_BITS))
        lo = round_down(value - 4 * m - (value >> 80), e - _BITS)
        hi = round_up(value + 4 * m, e - _BITS)
    else:
        p = _guard(x) + 8
        lo, hi = _outward(_error_function(size, p), -p)
        hi = min(hi, 1.0)
    return (lo, hi) if x > 0 else (-hi, -lo)


@lru_cache(maxsize=_REMEMBERED)
@_equation("EQ-VER-FIX-001")
@_source("REF-RUMP-2010", where=None, relation="background")
def erfc_bounds(x: float) -> Bounds:
    """Return doubles around ``erfc(x) = 1 - erf(x)``.

    The fraction bits grow with ``x^2``, so the small value for a large ``x`` is
    known to full relative accuracy.

    Equation:
        [EQ-VER-FIX-001].

    References:
        [EQ-VER-FIX-001], [REF-RUMP-2010].

    """
    if x == 0.0:
        return 1.0, 1.0
    if x > 28.0:  # erfc(x) < exp(-x^2) < 2**-1074
        return 0.0, _SMALLEST
    if x < -6.0:
        return math.nextafter(2.0, 0.0), 2.0
    if abs(x) < _QUADRATIC / 2.0:
        return _beside(1.0, x < 0.0)
    p = _BITS + 16 + (int(1.45 * x * x) + 8 if x > 0 else 0)
    value, error = _error_function(abs(x), p)
    one = 1 << p
    lo, hi = _outward((one - value if x > 0 else one + value, error), -p)
    return max(lo, 0.0), min(hi, 2.0)


#: Increasing functions and the bounds of their values.
INCREASING: Final[dict[str, Callable[[float], Bounds]]] = {
    "exp": exp_bounds,
    "expm1": expm1_bounds,
    "log": log_bounds,
    "log1p": log1p_bounds,
    "sqrt": sqrt_bounds,
    "asin": asin_bounds,
    "atan": atan_bounds,
    "sinh": sinh_bounds,
    "tanh": tanh_bounds,
    "erf": erf_bounds,
}
