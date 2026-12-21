"""Digamma and trigamma functions for positive real arguments.

The module also holds the Euler-Mascheroni constant ``EULER_GAMMA``, the one
definition shared by every package that needs it (ADR-0089).
"""

from __future__ import annotations

import math
import sys

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real

#: The Euler-Mascheroni constant ``gamma = lim_(n->inf) (1 + 1/2 + ... + 1/n
#: - log n) = -psi(1)`` (DLMF 5.2.3), correctly rounded to a float.
#: [REF-NIST-DLMF-GAMMA, Section 5.2]
EULER_GAMMA = 0.57721566490153286060651209008240243
_ASYMPTOTIC_START = 10.0
# B_(2k) / (2k) for k = 1..6: coefficients of x^(-2k) in log x - psi(x) - 1/(2x).
_DIGAMMA_COEFFICIENTS = (
    1.0 / 12.0,
    -1.0 / 120.0,
    1.0 / 252.0,
    -1.0 / 240.0,
    1.0 / 132.0,
    -691.0 / 32760.0,
)
# B_(2k) for k = 1..6: coefficients of x^(-2k-1) in psi'(x) - 1/x - 1/(2x^2).
_TRIGAMMA_COEFFICIENTS = (
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
)


@_source("REF-PYTHON-MATH", where=None, relation="background")
def _validated_positive(value: object, *, name: str) -> float:
    """Return a finite positive float or raise.

    Args:
        value: Candidate argument.
        name: Argument name for error messages.

    Returns:
        Validated positive float.

    Raises:
        TypeError: If ``value`` is not real.
        ValueError: If ``value`` is non-finite or not positive.

    References:
        [REF-PYTHON-MATH]. No mathematical equation is evaluated.

    """
    checked = require_finite_real(value, name=name)
    if checked <= 0.0:
        raise ValueError(f"{name} must be positive")
    return checked


@_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
def _even_power_series(coefficients: tuple[float, ...], inverse_square: float) -> float:
    """Return ``sum_k c_k u^k`` for ``u = x^-2`` by Horner's rule (``k >= 1``).

    Args:
        coefficients: Series coefficients ``c_1, c_2, ...``.
        inverse_square: ``u = 1/x^2``.

    Returns:
        Truncated series value.

    References:
        [REF-NIST-DLMF-GAMMA, Section 5.11].

    """
    total = 0.0
    for coefficient in reversed(coefficients):
        total = (total + coefficient) * inverse_square
    return total


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="Sections 5.5(i) and 5.11(i), Eqs. (5.5.2), (5.11.2)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the digamma recurrence and the Bernoulli asymptotic expansion, "
        "which can be evaluated after cancelling the leading logarithm."
    ),
)
@_scientific_method(
    "uncertis.log_minus_digamma", operation="numerics.special.digamma_difference"
)
def log_minus_digamma(x: float) -> float:
    """Return ``log x - psi(x)`` without cancellation for large ``x``.

    For ``x >= 10`` the asymptotic series
    ``1/(2x) + sum_(k=1..6) B_(2k)/(2k x^(2k))`` is summed directly; smaller
    arguments first apply ``psi(x) = psi(x + 1) - 1/x``.

    Args:
        x: Finite positive argument.

    Returns:
        Positive value ``log x - psi(x)``.

    Raises:
        TypeError: If ``x`` is not real.
        ValueError: If ``x`` is non-finite or not positive.

    Equation:
        [EQ-NUM-DIGAMMA-001].

    References:
        [REF-NIST-DLMF-GAMMA, Sections 5.5 and 5.11].

    """
    value = _validated_positive(x, name="x")
    if value < _ASYMPTOTIC_START:
        return math.log(value) - digamma(value)
    return 0.5 / value + _even_power_series(
        _DIGAMMA_COEFFICIENTS, 1.0 / (value * value)
    )


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.2.2, 5.5.2 and 5.11.2",
    review="equation_read",
    relation="background",
    note="Definition, shift recurrence and asymptotic form.",
)
@_scientific_method(
    "uncertis.digamma", operation="numerics.special.log_gamma_derivative"
)
def digamma(x: float) -> float:
    """Return ``psi(x) = d/dx log Gamma(x)`` for ``x > 0``.

    The recurrence ``psi(x) = psi(x + 1) - 1/x`` lifts the argument to at
    least 10, where the asymptotic series
    ``log x - 1/(2x) - sum B_(2k)/(2k x^(2k))`` is truncated after ``k = 6``.

    Args:
        x: Finite positive argument.

    Returns:
        Digamma value.

    Raises:
        TypeError: If ``x`` is not real.
        ValueError: If ``x`` is non-finite or not positive.

    Equation:
        [EQ-NUM-DIGAMMA-001].

    References:
        [REF-NIST-DLMF-GAMMA, Sections 5.5 and 5.11].

    """
    value = _validated_positive(x, name="x")
    shift = 0.0
    while value < _ASYMPTOTIC_START:
        shift += 1.0 / value
        value += 1.0
    return math.log(value) - log_minus_digamma(value) - shift


@_equation("EQ-NUM-DIGAMMA-001")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.15.5 and 5.15.8",
    review="equation_read",
    relation="background",
    note="Shift recurrence and asymptotic form.",
)
@_scientific_method(
    "uncertis.trigamma", operation="numerics.special.polygamma_function"
)
def trigamma(x: float) -> float:
    """Return ``psi'(x)`` for ``x > 0``.

    The recurrence ``psi'(x) = psi'(x + 1) + 1/x^2`` lifts the argument to at
    least 10, where ``1/x + 1/(2x^2) + sum B_(2k)/x^(2k+1)`` is truncated
    after ``k = 6``.

    Args:
        x: Finite positive argument.

    Returns:
        Trigamma value.

    Raises:
        TypeError: If ``x`` is not real.
        ValueError: If ``x`` is non-finite or not positive.
        OverflowError: If ``psi'(x) ~ 1/x^2`` exceeds the largest float,
            which happens for ``x`` below about ``7.5e-155``. (Squaring ``x``
            first used to underflow to zero and raise ``ZeroDivisionError``.)

    Equation:
        [EQ-NUM-DIGAMMA-001].

    References:
        [REF-NIST-DLMF-GAMMA, Sections 5.11 and 5.15].

    """
    value = _validated_positive(x, name="x")
    shift = 0.0
    while value < _ASYMPTOTIC_START:
        square = value * value
        if square >= sys.float_info.min:
            shift += 1.0 / square
        else:
            # x^2 is subnormal or zero: square the reciprocal instead.
            reciprocal = 1.0 / value
            shift += reciprocal * reciprocal
        if shift == math.inf:
            raise OverflowError(
                "trigamma(x) exceeds the floating-point range for x < ~7.5e-155"
            )
        value += 1.0
    inverse = 1.0 / value
    inverse_square = inverse * inverse
    series = inverse * _even_power_series(_TRIGAMMA_COEFFICIENTS, inverse_square)
    return inverse + 0.5 * inverse_square + series + shift
