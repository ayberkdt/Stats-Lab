"""Logarithms of tail probabilities that underflow in double precision.

``log F(x)`` and ``log S(x)`` are ordinary doubles long after ``F`` or ``S``
itself has underflowed (``log S`` of an exponential law at ``x = 1000`` is
``-1000``, while ``S`` is below the smallest subnormal number). The generic
``log_cdf`` and ``log_sf`` of the families take the logarithm of ``cdf`` or
``sf``; below :data:`LOG_TAIL_SWITCH` that value has lost its digits, so the
family's ``_log_cdf_deep`` and ``_log_sf_deep`` hooks (see
:mod:`probstat.distributions._base`) call the functions of this module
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
* :func:`log_tail_sum` sums the masses of a discrete tail in log space, with
  a geometric remainder bound and a cap on the number of terms.

The formulas are classical and were not read from a source in this change;
the evidence for them is the comparison with 50-digit references in
``tests/test_distribution_tail_parity.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from ._special import (
    LARGE_SHAPE,
    beta_continued_fraction,
    gamma_continued_fraction,
    gamma_series_sum,
    log_beta_kernel,
    log_gamma_kernel,
)

LOG_TAIL_SWITCH = 1e-280
"""Probability below which the log-space route replaces ``log(cdf)``."""

MAX_TAIL_TERMS = 100_000
"""Largest number of terms :func:`log_tail_sum` adds before it raises."""

_TERM_FLOOR = 1e-17
_RESCALE_ABOVE = 1e200
_LOG_RESCALE = math.log(_RESCALE_ABOVE)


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


def log_gamma_lower_tail(a: float, x: float, rate: float = 1.0) -> float:
    """Return ``log P(a, y)`` with ``y = rate x``, for the small lower tail.

    ``P(a, y) = y^a e^-y / Gamma(a) * sum_n y^n / (a (a+1) ... (a+n))``; the
    logarithm of the prefactor comes from
    :func:`~probstat.distributions._special.log_gamma_kernel` and the series is
    summed by :func:`~probstat.distributions._special.gamma_series_sum`, so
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


def log_gamma_upper_tail(a: float, x: float, rate: float = 1.0) -> float:
    """Return ``log Q(a, y)`` with ``y = rate x``, for the small upper tail.

    ``Q(a, y) = y^a e^-y / Gamma(a) * K(a, y)`` with ``K`` the continued
    fraction evaluated by
    :func:`~probstat.distributions._special.gamma_continued_fraction`; the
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


def log_beta_tail(a: float, b: float, log_x: float, log_complement: float) -> float:
    """Return ``log I_x(a, b)`` for the small tail ``x < (a+1)/(a+b+2)``.

    ``I_x(a, b) = x^a (1-x)^b / (a B(a, b)) * K(a, b, x)`` with ``K`` the
    continued fraction of
    :func:`~probstat.distributions._special.beta_continued_fraction`. The point
    is given through ``log x`` and ``log(1 - x)``, each formed by the caller
    without cancellation, so a point whose value underflows (``x`` below
    ``1e-308``) is still valid: the fraction is one there. For large shapes,
    when both ``x`` and ``1 - x`` are ordinary doubles, the prefactor is the
    Stirling-difference kernel
    :func:`~probstat.distributions._special.log_beta_kernel`.

    Args:
        a: Finite positive first shape.
        b: Finite positive second shape.
        log_x: Logarithm of ``x``.
        log_complement: Logarithm of ``1 - x``.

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
        kernel = log_beta_kernel(a, b, point, other)
    else:
        kernel = (
            math.lgamma(a + b)
            - math.lgamma(a)
            - math.lgamma(b)
            + a * log_x
            + b * log_complement
        )
    return kernel + math.log(beta_continued_fraction(a, b, point) / a)


def log_tail_sum(
    log_first: float,
    start: int,
    step: int,
    ratio: Callable[[int], float],
    bound: Callable[[int], float],
) -> float:
    """Return the logarithm of a discrete tail ``t_0 + t_1 + ...`` of masses.

    The terms are ``t_0 = exp(log_first)`` at index ``start`` and
    ``t_(i+1) = t_i ratio(j_i)`` with ``j_i = start + i step``; they are summed
    relative to ``t_0`` so that nothing underflows. The sum stops when the
    next terms cannot matter: with ``b = bound(j)`` the largest ratio from
    index ``j`` onward, the remainder is at most ``t b / (1 - b)`` for the
    last term ``t``, and the loop ends once that is below ``1e-17`` of the
    running total (``b < 1`` is required). It also ends when ``ratio`` is zero
    (the support ends) or the term underflows.

    Args:
        log_first: Logarithm of the first (boundary) mass; ``-inf`` gives
            ``-inf``.
        start: Integer index of the first term.
        step: ``+1`` for an upper tail, ``-1`` for a lower tail.
        ratio: ``ratio(j)`` is the mass at ``j + step`` divided by the mass at
            ``j`` (zero at the end of the support).
        bound: ``bound(j)`` is an upper bound of ``ratio(i)`` for every index
            ``i`` from ``j`` onward in the direction of ``step``.

    Returns:
        The logarithm of the sum.

    Raises:
        ArithmeticError: If the stopping rule is not met within
            :data:`MAX_TAIL_TERMS` terms. The work is capped rather than the
            sum truncated: a result is either accurate or an error.

    Equation:
        [EQ-DIST-BASE-007].

    References:
        [REF-ROSS-2019, Chapter 4].

    """
    if log_first == -math.inf:
        return -math.inf
    total = 1.0
    term = 1.0
    shift = 0.0
    index = start
    for _ in range(MAX_TAIL_TERMS):
        factor = ratio(index)
        if factor == 0.0:
            break
        term *= factor
        index += step
        total += term
        if total > _RESCALE_ABOVE:
            total /= _RESCALE_ABOVE
            term /= _RESCALE_ABOVE
            shift += _LOG_RESCALE
        if term == 0.0:
            break
        limit = bound(index)
        if limit < 1.0 and term * limit <= _TERM_FLOOR * total * (1.0 - limit):
            break
    else:
        raise ArithmeticError(
            f"tail sum not settled within {MAX_TAIL_TERMS} terms; the "
            "probability is not representable by this route"
        )
    return log_first + shift + math.log(total)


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
