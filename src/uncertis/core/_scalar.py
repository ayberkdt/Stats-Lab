"""Scalar special functions and summaries shared across domains."""

from __future__ import annotations

import math
from collections.abc import Sequence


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
