"""Logarithms of tail probabilities that underflow in double precision.

``log F(x)`` and ``log S(x)`` are ordinary doubles long after ``F`` or ``S``
itself has underflowed (``log S`` of an exponential law at ``x = 1000`` is
``-1000``, while ``S`` is below the smallest subnormal number). The generic
``log_cdf`` and ``log_sf`` of the families take the logarithm of ``cdf`` or
``sf``. At or above :data:`LOG_TAIL_SWITCH` (``1e-314``, a subnormal number)
the old value is returned bit for bit. Below it the value has lost its digits
(one bit at ``5e-324``), so the family's
``_log_cdf_deep`` and ``_log_sf_deep`` hooks (see
:mod:`uncertis.stats.distributions._base`) call the functions of this module
instead. Every function here works with logarithms from start to end, so no
intermediate quantity underflows.

* :func:`log1pexp` and :func:`log_one_minus_exp_neg` are the two elementary
  stable forms used by the closed-form families.
* :func:`log_gamma_lower_tail` and :func:`log_gamma_upper_tail` give
  ``log P(a, rate x)`` and ``log Q(a, rate x)`` from the convergent series and
  the modified-Lentz continued fraction of the incomplete gamma function, with
  the prefactor ``x^a e^-x / Gamma(a)`` formed as a logarithm.
* :func:`log_beta_tail` gives ``log I_x(a, b)`` from the continued fraction of
  the incomplete beta function, with ``x`` given through ``log x`` and
  ``log(1 - x)``.
* :func:`guarded_log_tail` returns the old value where a log-space routine
  fails. The count laws use the gamma and beta routines through the identities
  ``F_Poisson(k) = Q(k+1, lambda)``, ``F_Binomial(k) = I_(1-p)(n-k, k+1)`` and
  ``F_NegBinomial(k) = I_p(r, k+1)``, so that no sum over the masses (with its
  absolute error in ``log_pmf`` at large parameters) is needed.

The formulas are classical and were not read from a source in this change;
the evidence for them is the comparison with 50-digit references in
``tests/test_distribution_tail_parity.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.stats.distributions._special import (
    LARGE_SHAPE,
    beta_continued_fraction,
    gamma_continued_fraction,
    gamma_series_sum,
    log_beta_function,
    log_beta_kernel,
    log_gamma_kernel,
)

LOG_TAIL_SWITCH = 1e-314
"""Probability below which the log-space route replaces ``log(cdf)``.

At or above it the old value ``log(cdf)`` is returned bit for bit. The value
lies in the subnormal range (the smallest normal double is
2.2250738585072014e-308), where doubles are spaced by ``4.9e-324``, so ``log``
of a probability ``p`` carries an absolute error of at most ``2.5e-324/p``:
2.5e-15 at ``1e-309``, 2.5e-12 at ``1e-312`` and 2.5e-10 at the switch, and
the old value is ``-inf`` below ``5e-324``. Measured against 50-digit
references below ``1e-314``, the log-space route was at least as accurate as
the old value at 61 of 61 count-law points of a first sample and at every
Student t point tried (90 points, ``nu`` from 1e5 to 1e9). A second check
found 13 of 232 binomial points where it was worse, by up to 1.9 digits: all
in the corner of ``n`` from 1e10 to 1e12 with ``p`` within about 1e-5 of 0
or 1, at probabilities from about 7e-315 to 1.2e-315 (none of the 148 points
below that). The continued fraction there has a nearly constant absolute
error of 4e-9 to 8e-9, so the crossover moves deeper as the parameters grow;
no switch makes "at least as accurate" a guarantee. Between ``1e-314`` and
``1e-312`` the route was worse at 12 of 140 count-law points (by up to 2.8
digits, for the incomplete beta function with a huge shape and its argument
near one) and for Student's ``t`` with ``nu >= 1e7`` (up to 190 units in the
last place), so the old value is kept there; the switch is not at the
smallest normal double for that reason.
"""


@_equation("EQ-DIST-BASE-006")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.exp, math.log1p",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def log1pexp(t: float) -> float:
    """Return ``log(1 + exp(t))`` without overflow or cancellation.

    Args:
        t: Finite real argument.

    Returns:
        The softplus value; ``t`` itself for large ``t`` and ``exp(t)`` for
        very negative ``t``.

    Equation:
        [EQ-DIST-BASE-006].

    References:
        [REF-PYTHON-MATH].

    """
    if t > 0.0:
        return t + math.log1p(math.exp(-t))
    return math.log1p(math.exp(t))


@_equation("EQ-DIST-BASE-006")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.exp, math.expm1, math.log",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def log_one_minus_exp_neg(log_h: float) -> float:
    """Return ``log(1 - exp(-h))`` for ``h = exp(log_h) > 0``.

    The cumulative hazard ``h`` is passed through its logarithm so that a
    value below the smallest subnormal number is still represented: then
    ``1 - exp(-h) = h`` to double precision and the result is ``log_h``.

    Args:
        log_h: Logarithm of the cumulative hazard.

    Returns:
        ``log(-expm1(-h))``, finite for every finite ``log_h``.

    Equation:
        [EQ-DIST-BASE-006].

    References:
        [REF-PYTHON-MATH].

    """
    if log_h < -700.0:
        return log_h
    if log_h > 700.0:
        return 0.0
    return math.log(-math.expm1(-math.exp(log_h)))


@_equation("EQ-NUM-GAMMA-001")
@_equation("EQ-NUM-LOGTAIL-001")
def log_gamma_lower_tail(a: float, x: float, rate: float = 1.0) -> float:
    """Return ``log P(a, y)`` with ``y = rate x``, for the small lower tail.

    ``P(a, y) = y^a e^-y / Gamma(a) * sum_n y^n / (a (a+1) ... (a+n))``; the
    logarithm of the prefactor comes from
    :func:`~uncertis.stats.distributions._special.log_gamma_kernel` and the series is
    summed by :func:`~uncertis.stats.distributions._special.gamma_series_sum`, so
    nothing underflows although ``P`` may be far below ``1e-308``.

    Args:
        a: Finite positive shape.
        x: Finite positive point.
        rate: Finite positive multiplier; ``rate x`` may underflow.

    Returns:
        ``log P(a, rate x)``.

    Raises:
        ArithmeticError: If the series does not converge (it does for every
            ``y`` well below ``a``, where the lower tail is small).

    Equation:
        [EQ-NUM-LOGTAIL-001].

    References:
        [EQ-NUM-GAMMA-001].

    """
    return log_gamma_kernel(a, x, rate) + math.log(gamma_series_sum(a, rate * x))


@_equation("EQ-NUM-GAMMA-001")
@_equation("EQ-NUM-LOGTAIL-001")
def log_gamma_upper_tail(a: float, x: float, rate: float = 1.0) -> float:
    """Return ``log Q(a, y)`` with ``y = rate x``, for the small upper tail.

    ``Q(a, y) = y^a e^-y / Gamma(a) * K(a, y)`` with ``K`` the continued
    fraction evaluated by
    :func:`~uncertis.stats.distributions._special.gamma_continued_fraction`; the
    prefactor stays in log space.

    Args:
        a: Finite positive shape.
        x: Finite positive point.
        rate: Finite positive multiplier.

    Returns:
        ``log Q(a, rate x)``; ``-inf`` when ``rate x`` overflows (the exact
        value, about ``-rate x``, is then not a double).

    Raises:
        ArithmeticError: If the continued fraction does not converge.

    Equation:
        [EQ-NUM-LOGTAIL-001].

    References:
        [EQ-NUM-GAMMA-001].

    """
    scaled = rate * x
    if scaled == math.inf:
        return -math.inf
    return log_gamma_kernel(a, x, rate) + math.log(gamma_continued_fraction(a, scaled))


@_equation("EQ-NUM-BETA-001")
@_equation("EQ-NUM-LOGTAIL-002")
def log_beta_tail(
    a: float,
    b: float,
    log_x: float,
    log_complement: float,
    offset: Fraction | None = None,
) -> float:
    """Return ``log I_x(a, b)`` for the small tail ``x < (a+1)/(a+b+2)``.

    ``I_x(a, b) = x^a (1-x)^b / (a B(a, b)) * K(a, b, x)`` with ``K`` the
    continued fraction of
    :func:`~uncertis.stats.distributions._special.beta_continued_fraction`. The point
    is given through ``log x`` and ``log(1 - x)``, each formed by the caller
    without cancellation, so a point whose value underflows (``x`` below
    ``1e-308``) is still valid: the fraction is one there. For large shapes,
    when both ``x`` and ``1 - x`` are ordinary doubles, the prefactor is the
    Stirling-difference kernel
    :func:`~uncertis.stats.distributions._special.log_beta_kernel`.

    Args:
        a: Finite positive first shape.
        b: Finite positive second shape.
        log_x: Logarithm of ``x``.
        log_complement: Logarithm of ``1 - x``.
        offset: Optional exact value of ``x (a + b) - a``, for callers that know
            ``x`` only as a rounded ratio of exact inputs (the ``F`` and
            Student ``t`` laws); it removes the cancellation in the kernel.

    Returns:
        ``log I_x(a, b)``, or ``nan`` when ``x`` is not below the split point
        ``(a+1)/(a+b+2)`` (the direct fraction is then not the small tail).

    Raises:
        ArithmeticError: If the continued fraction does not converge.

    Equation:
        [EQ-NUM-LOGTAIL-002].

    References:
        [EQ-NUM-BETA-001].

    """
    point = math.exp(log_x)
    other = math.exp(log_complement)
    if not point < (a + 1.0) / (a + b + 2.0):
        return math.nan
    if max(a, b) >= LARGE_SHAPE and point >= 1e-280 and other >= 1e-280:
        kernel = log_beta_kernel(a, b, point, other, offset)
    else:
        # log B(a, b) by Stirling differences: the three lgamma values of the
        # direct form cancel to an absolute error of about 1e-16 a log a when
        # one shape is large and the point is too small for the kernel.
        kernel = a * log_x + b * log_complement - log_beta_function(a, b)
    complement = other if point > 0.5 else None
    return kernel + math.log(beta_continued_fraction(a, b, point, complement) / a)


@_equation("EQ-DIST-BASE-007")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isnan, math.log",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def guarded_log_tail(compute: Callable[[], float], value: float) -> float:
    """Return ``compute()``, or the old value ``log(value)`` if it is unusable.

    The log-space routines are used below the switch only where they give a
    result. A routine that does not converge (it raises ``ArithmeticError``),
    that overflows, or that declines the point (it returns ``nan`` because the
    point is not in the small tail it handles) leaves the answer the code gave
    before this module existed: the logarithm of ``value``, which is ``-inf``
    when the probability underflowed. So the log-space route never turns a
    result into an exception.

    Only failures are caught: an exception of type ``ArithmeticError`` (which
    includes ``OverflowError`` and ``ZeroDivisionError``), a ``nan`` or a
    positive result. A wrong finite value is returned as it is, and any other
    exception (a ``ValueError`` or ``TypeError`` from a hook) is a bug and
    propagates.

    Args:
        compute: Zero-argument callable returning the log-space result.
        value: The family's own probability, below the switch.

    Returns:
        The log-space result when it is a number not above zero, else
        ``log(value)`` (``-inf`` for zero).

    Equation:
        [EQ-DIST-BASE-007].

    References:
        [REF-PYTHON-MATH].

    """
    try:
        result = compute()
    except ArithmeticError:
        return math.log(value) if value > 0.0 else -math.inf
    if math.isnan(result) or result > 0.0:
        return math.log(value) if value > 0.0 else -math.inf
    return result


@_equation("EQ-NUM-LOGTAIL-002")
@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.log, math.log1p",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def log_unit_pair(x: float) -> tuple[float, float]:
    """Return ``(log x, log(1 - x))`` for ``x`` strictly inside ``(0, 1)``.

    The logarithm of the smaller of ``x`` and ``1 - x`` is taken directly and
    that of the larger through ``log1p`` of the smaller, so neither loses
    digits to the subtraction ``1 - x``.

    Args:
        x: Point strictly between zero and one.

    Returns:
        The two logarithms.

    Equation:
        [EQ-NUM-LOGTAIL-002].

    References:
        [REF-PYTHON-MATH].

    """
    complement = 1.0 - x
    log_point = math.log(x) if x <= 0.5 else math.log1p(-complement)
    log_other = math.log(complement) if complement <= 0.5 else math.log1p(-x)
    return log_point, log_other
