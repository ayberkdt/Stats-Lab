"""The function that takes the place of the exponential in equations with memory.

References:
    [EQ-FRAC-ML-001], [REF-GARRAPPA-2015].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Iterable
from fractions import Fraction
from typing import overload

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real

__all__ = ["mittag_leffler"]

# Logarithm of the size that the parts left out may have, relative to the integrand.
_REACH = 40.0
# The contours that are tried cross the real axis at these places.
_CROSSINGS = tuple(0.06 * 1.19**k for k in range(40))


@overload
def mittag_leffler(  # noqa: D418 - the documentation contract needs one
    argument: float, order: float, second: float = 1.0
) -> float:
    """Return a real number for a real argument.

    References:
        [EQ-FRAC-ML-001]. The implementation holds the documentation.

    """


@overload
def mittag_leffler(  # noqa: D418 - the documentation contract needs one
    argument: complex, order: float, second: float = 1.0
) -> float | complex:
    """Return a complex number for a complex argument.

    References:
        [EQ-FRAC-ML-001]. The implementation holds the documentation.

    """


@_equation("EQ-FRAC-ML-001")
@_source("REF-GARRAPPA-2015", where=None, relation="background")
def mittag_leffler(
    argument: complex, order: float, second: float = 1.0
) -> float | complex:
    """Return ``E(z) = sum_k z^k / Gamma(a k + b)``.

    ``E(-c t^a)`` is the relaxation of a material with memory: it starts like a
    stretched exponential and ends like a power of the time. For ``a = b = 1`` it is
    ``exp(z)``.

    Args:
        argument: The real or complex number ``z``.
        order: The number ``a``, above zero and at most two.
        second: The number ``b``, positive.

    Returns:
        A real number for a real argument. The error is a few units in the last place of
        the largest term, so it is small relative to the result unless ``z`` is close to
        a zero of the function.

    Raises:
        ValueError: If a parameter is out of range.
        OverflowError: If the result is too large for a double.

    References:
        [EQ-FRAC-ML-001], [REF-GARRAPPA-2015]. An integral along a parabola and the
        residues to its right.

    """
    z = complex(argument)
    a, b = finite_real(order, "order"), finite_real(second, "second")
    if not 0.0 < a <= 2.0:
        raise ValueError("order must be above zero and at most two")
    if not b > 0.0:
        raise ValueError("second must be positive")
    if not cmath.isfinite(z):
        raise ValueError("argument must be finite")
    try:
        found = _value(z, a, b)
    except OverflowError:
        raise OverflowError("the result is too large for a double") from None
    return found if isinstance(argument, complex) else found.real


@_equation("EQ-FRAC-ML-001")
def reciprocal_gamma(x: float) -> float:
    """Return ``1/Gamma(x)``, which is zero at zero and at the negative integers.

    References:
        [EQ-FRAC-ML-001]. No other equation is evaluated.

    """
    if x <= 0.0 and x == math.floor(x):
        return 0.0
    return math.exp(-math.lgamma(x)) if x > 170.0 else 1.0 / math.gamma(x)


@_equation("EQ-FRAC-ML-001")
@_source("REF-GARRAPPA-2015", where=None, relation="background")
def _value(z: complex, a: float, b: float) -> complex:
    """Return the function also for ``b <= 0``.

    References:
        [EQ-FRAC-ML-001], [REF-GARRAPPA-2015]. If ``1/Gamma(b - a)`` is zero, the
        leading term for large arguments vanishes, and ``E_b(z) = E_(b - a)(z)/z`` keeps
        the digits.

    """
    if z == 0.0:
        return complex(reciprocal_gamma(b))
    poles = sorted(_poles(z, a), key=_height)
    # For whole numbers the function is a sum of exponentials, such as the cosine.
    plain = a == math.floor(a) and b == math.floor(b) <= a
    if not plain and abs(z) > 1.0 and b - a == math.floor(b - a) <= 0.0:
        return _value(z, a, b - a) / z
    if plain and (a == 1.0 or abs(z) > 1.0):
        return _sum(cmath.exp(p) * p ** int(1.0 - b) / a for p in poles)
    levels = [0.0, *(max(_height(p), 0.0) for p in poles), math.inf]
    found = _contour(z, a, b, levels)
    if found is None:
        raise ArithmeticError("no contour is accurate for these parameters")
    m, h, count, inside = found

    @_equation("EQ-FRAC-ML-001")
    def part(u: float) -> complex:
        """Return the integrand on the parabola ``m (1 + i u)^2``.

        References:
            [EQ-FRAC-ML-001]. No other equation is evaluated.

        """
        s = m * (1.0 + 1j * u) ** 2
        return cmath.exp(s) * s ** (a - b) / (s**a - z) * (1.0 + 1j * u)

    parts = [part(k * h) * (h * m / math.pi) for k in range(-count, count + 1)]
    parts += [cmath.exp(p) * p ** (1.0 - b) / a for p in poles[inside:]]
    return _sum(parts)


@_equation("EQ-FRAC-ML-001")
def _sum(parts: Iterable[complex]) -> complex:
    """Return the sum of complex numbers without errors of the additions.

    References:
        [EQ-FRAC-ML-001]. No other equation is evaluated.

    """
    found = list(parts)
    return complex(math.fsum(v.real for v in found), math.fsum(v.imag for v in found))


@_equation("EQ-FRAC-ML-001")
def _poles(z: complex, a: float) -> Iterable[complex]:
    """Yield all ``s`` with ``s^a = z`` on the main sheet.

    References:
        [EQ-FRAC-ML-001]. No other equation is evaluated.

    """
    angle, height, power = cmath.phase(z), math.log(abs(z)), 1.0 / a
    # Far to the left the exponential is zero, whatever the size is.
    size = math.exp(600.0)
    if height * power < 600.0:
        # A large root multiplies the rounding error of ``1/a``, so this is taken out.
        rest = float(1 - Fraction(a) * Fraction(power)) / a
        size = abs(z) ** power * (1.0 + rest * height)
    for k in (-1, 0, 1):
        turn = (angle + 2.0 * math.pi * k) / a
        if -math.pi < turn <= math.pi:
            yield size * cmath.exp(1j * turn)


@_equation("EQ-FRAC-ML-001")
def _height(s: complex) -> float:
    """Return the place where the parabola through ``s`` crosses the real axis.

    References:
        [EQ-FRAC-ML-001]. No other equation is evaluated.

    """
    return 0.5 * (abs(s) + s.real)


@_equation("EQ-FRAC-ML-001")
@_source("REF-GARRAPPA-2015", where=None, relation="background")
def _contour(
    z: complex, a: float, b: float, levels: list[float]
) -> tuple[float, float, int, int] | None:
    """Return crossing, step, number of steps, and how many poles are to the left.

    The line in the plane of ``u`` can be moved up until it meets the singularity below
    the crossing, and down until it meets the next one. The error of the sum with the
    step ``h`` is ``exp(-2 pi c/h)`` times the integrand on the line moved by ``c``.

    References:
        [EQ-FRAC-ML-001], [REF-GARRAPPA-2015]. The contour with the smallest integrand
        among those with few steps.

    """

    @_equation("EQ-FRAC-ML-001")
    def size(s: float) -> float:
        """Return the logarithm of the integrand at a point of the real axis.

        References:
            [EQ-FRAC-ML-001]. No other equation is evaluated.

        """
        gap = max(abs(s**a - z), 1e-300)
        return s + (a - b + 0.5) * math.log(s) - math.log(gap)

    @_equation("EQ-FRAC-ML-001")
    def step(m: float, reach: float) -> float:
        """Return the largest step whose error is small enough on one side.

        References:
            [EQ-FRAC-ML-001]. No other equation is evaluated.

        """
        best, here = 0.0, size(m)
        for k in range(1, 9):
            c = reach * k / 8.0
            need = max(_REACH + size(m * (1.0 - c) ** 2) - here, 1.0)
            best = max(best, 2.0 * math.pi * abs(c) / need)
        return best

    best: tuple[float, float, float, int, int] | None = None
    for inside, (low, high) in enumerate(zip(levels, levels[1:], strict=False)):
        for m in _CROSSINGS:
            if not low < m < high:
                continue
            left = 0.93 * (1.0 - math.sqrt(low / m))
            right = min(
                0.93 * (math.sqrt(high / m) - 1.0), 1.3 * math.sqrt(1.0 + _REACH / m)
            )
            if min(left, right) < 0.02:
                continue
            h = min(step(m, left), step(m, -right))
            count = math.ceil(math.sqrt(1.0 + (_REACH + 2.0) / m) / h)
            cost = size(m) + 0.5 * math.log(m) + 0.01 * count
            if count <= 300 and (best is None or cost < best[0]):
                best = (cost, m, h, count, inside)
    return None if best is None else best[1:]
