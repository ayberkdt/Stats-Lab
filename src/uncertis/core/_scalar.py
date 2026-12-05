"""Scalar special functions and summaries shared across domains."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction


def fsum_mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean computed with ``math.fsum``.

    Args:
        values: Non-empty sequence.

    Returns:
        The mean.

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992]. No mathematical equation is
        evaluated beyond the sample mean.

    """
    return math.fsum(values) / len(values)


def log_beta(a: float, b: float) -> float:
    """Return ``ln B(a, b)``.

    Args:
        a: First shape.
        b: Second shape.

    Returns:
        The log of the beta function.

    References:
        [REF-JKB-1995, Chapter 25].

    """
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def logistic(value: float) -> float:
    """Return ``1 / (1 + exp(-value))`` without overflow.

    References:
        [EQ-MCMC-PCN-002], [REF-ANDRIEU-THOMS-2008]. No new equation is
        introduced.

    """
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def logit(p: float) -> float:
    """Return the logit of a probability in the open unit interval.

    Args:
        p: Probability strictly between 0 and 1.

    Returns:
        ``log(p / (1 - p))``.

    References:
        [EQ-MEAS-TRC-112]. Classical logit function (not read).

    """
    return math.log(p / (1.0 - p))


def logsumexp(values: Sequence[float]) -> float:
    """Return ``log(sum(exp(values)))`` without overflow.

    References:
        [EQ-INV-OLX-005].

    """
    peak = max(values)
    if peak == -math.inf:
        return -math.inf
    return peak + math.log(math.fsum(math.exp(v - peak) for v in values))


def normal_cdf(z: float) -> float:
    """Return the standard normal distribution function.

    Args:
        z: Argument.

    Returns:
        ``Phi(z)``.

    References:
        [EQ-MEAS-QC-012]. Evaluates ``Phi(z) = erfc(-z / sqrt 2) / 2``.

    """
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def softplus(value: float) -> float:
    """Return ``log(1 + exp(value))`` without overflow.

    References:
        [EQ-INV-OBSLAW-003].

    """
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def sorted_quantile(sorted_values: Sequence[float], probability: float) -> float:
    """Return the type-7 sample quantile of sorted values.

    References:
        [EQ-INV-APP-COSMO-013].

    """
    position = probability * (len(sorted_values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (position - low) * (
        sorted_values[high] - sorted_values[low]
    )


def zero_failure_size(confidence: float, violation_level: float) -> int:
    """Return the smallest ``n`` with ``(1 - violation_level)^n <= 1 - confidence``.

    No argument is validated: both must be floats strictly between 0 and 1.
    ``n = ceil(ln(alpha) / ln(1 - p))`` with ``alpha = 1 - confidence``,
    evaluated with ``log1p`` and then checked against both neighbours. Within
    a relative ``1e-9`` of a tie and for ``n <= 4096`` the inequality is
    decided in exact rational arithmetic on the two floats. From ``n = 2^53``
    on the ceiling of the quotient is returned without a neighbour search.

    Args:
        confidence: One-sided confidence level in ``(0, 1)``.
        violation_level: Violation probability in ``(0, 1)``.

    Returns:
        The smallest positive integer.

    References:
        [EQ-INF-CI-ZERO-001].

    """
    log_alpha = math.log1p(-confidence)
    log_survival = math.log1p(-violation_level)
    exact_survival = Fraction(1) - Fraction(violation_level)
    exact_alpha = Fraction(1) - Fraction(confidence)

    def meets(n: int) -> bool:
        """Return whether ``n`` zero-failure trials reach the violation level.

        References:
            [EQ-INF-CI-ZERO-001]. No new equation.

        """
        product = n * log_survival
        if n <= 4096 and abs(product - log_alpha) <= 1e-9 * abs(log_alpha):
            return exact_survival**n <= exact_alpha
        return product <= log_alpha

    n = max(1, math.ceil(log_alpha / log_survival))
    if n >= 2**53:
        return n
    while n > 1 and meets(n - 1):
        n -= 1
    while not meets(n):
        n += 1
    return n
