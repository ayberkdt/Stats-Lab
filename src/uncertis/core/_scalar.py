"""Scalar special functions and summaries shared across domains."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source


@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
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


# Below this larger argument the three-term log-gamma formula is used; from it
# on the Stirling-series difference is. Chosen by a sweep against an
# arbitrary-precision reference.
_LOG_BETA_STIRLING_MIN = 8.0

_LOG_SQRT_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@_source("REF-DIDONATO-MORRIS-1992", where=None, relation="background")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.11.1 and Section 5.11(ii)",
    review="equation_read",
    relation="background",
    note="Stirling series and positive-real remainder.",
)
def _stirling_remainder(value: float) -> float:
    """Return ``lgamma(z) - ((z - 1/2) ln z - z + ln(2 pi) / 2)`` for ``z >= 8``.

    The asymptotic series ``1/(12 z) - 1/(360 z^3) + 1/(1260 z^5) - ...`` is
    summed through ``z^-15`` (truncation error below ``1e-16`` at ``z = 8``)
    by Horner's rule in ``1 / z^2``, which neither overflows nor loses the
    limit ``0`` at an infinite argument.

    Args:
        value: Argument ``z`` of at least eight, possibly infinite.

    Returns:
        The Stirling remainder, a positive number below ``1 / 120``.

    References:
        [REF-DIDONATO-MORRIS-1992], [REF-NIST-DLMF-GAMMA, Section 5.11].

    """
    inverse = 1.0 / value
    square = inverse * inverse
    series = 1.0 / 12.0 - square * (
        1.0 / 360.0
        - square
        * (
            1.0 / 1260.0
            - square
            * (
                1.0 / 1680.0
                - square
                * (
                    1.0 / 1188.0
                    - square
                    * (
                        691.0 / 360360.0
                        - square * (1.0 / 156.0 - square * 3617.0 / 122400.0)
                    )
                )
            )
        )
    )
    return inverse * series


@_source("REF-DIDONATO-MORRIS-1992", where=None, relation="background")
@_source("REF-JKB-1995", where="Chapter 25", relation="background")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="DLMF 5.12.1 and 5.11.1",
    review="equation_read",
    relation="background",
    note="Beta-gamma identity and log-gamma asymptotic form.",
)
def log_beta(a: float, b: float) -> float:
    """Return ``ln B(a, b)``.

    With ``x = max(a, b)`` and ``y = min(a, b)``: below ``x = 8`` the value is
    ``lgamma(a) + lgamma(b) - lgamma(a + b)``. From there on the log-gamma
    values are replaced by their Stirling form
    ``lgamma(z) = (z - 1/2) ln z - z + ln(2 pi) / 2 + c(z)`` and the three
    large terms are combined analytically, so that no two huge numbers are
    subtracted. For ``y < 8`` the result is
    ``lgamma(y) + y - y ln(x + y) + (x - 1/2) ln(x / (x + y)) + c(x) - c(x + y)``
    and for ``y >= 8``, with ``r = y / x``,
    ``y (ln r - log1p(r)) - x log1p(r) + (log1p(r) - ln y) / 2
    + ln(2 pi) / 2 + c(x) + c(y) - c(x + y)``,
    in which every large term is negative. Arguments up to the float limit
    are accepted. Arguments that are not finite and positive take the plain
    three-term formula (and its errors).

    Args:
        a: First shape.
        b: Second shape.

    Returns:
        The log of the beta function.

    References:
        [REF-JKB-1995, Chapter 25], [REF-DIDONATO-MORRIS-1992] (the
        ``algdiv`` and ``bcorr`` evaluation), [REF-NIST-DLMF-GAMMA,
        Section 5.11].

    """
    if not (0.0 < a < math.inf and 0.0 < b < math.inf):
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    large, small = (a, b) if a >= b else (b, a)
    if large < _LOG_BETA_STIRLING_MIN:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    ratio = small / large
    if small < _LOG_BETA_STIRLING_MIN:
        total = large + small
        return (
            math.lgamma(small)
            + small
            - small * math.log(total)
            - (large - 0.5) * math.log1p(ratio)
            + _stirling_remainder(large)
            - _stirling_remainder(total)
        )
    log_one_plus = math.log1p(ratio)
    return (
        small * (math.log(ratio) - log_one_plus)
        - large * log_one_plus
        + 0.5 * (log_one_plus - math.log(small))
        + _LOG_SQRT_TWO_PI
        + _stirling_remainder(large)
        + _stirling_remainder(small)
        - _stirling_remainder(large + small)
    )


@_equation("EQ-MCMC-PCN-002")
@_source("REF-ANDRIEU-THOMS-2008", where=None, relation="background")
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


@_equation("EQ-MEAS-TRC-112")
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


@_equation("EQ-INV-OLX-005")
def logsumexp(values: Sequence[float]) -> float:
    """Return ``log(sum(exp(values)))`` without overflow.

    References:
        [EQ-INV-OLX-005].

    """
    peak = max(values)
    if peak == -math.inf:
        return -math.inf
    return peak + math.log(math.fsum(math.exp(v - peak) for v in values))


# ``1 / sqrt 2`` as the double ``_INV_SQRT2_HIGH`` plus the double
# ``_INV_SQRT2_LOW`` (``|_INV_SQRT2_LOW| < 2^-54 * _INV_SQRT2_HIGH``); the
# high part is itself split once more (Veltkamp, factor ``2^27 + 1``) so that
# ``x * _INV_SQRT2_HIGH`` is formed with its exact rounding error.
_INV_SQRT2_HIGH = 0.7071067811865476
_INV_SQRT2_LOW = -4.833646656726457e-17
_VELTKAMP = 134217729.0
_INV_SQRT2_HIGH_HEAD = _VELTKAMP * _INV_SQRT2_HIGH - (
    _VELTKAMP * _INV_SQRT2_HIGH - _INV_SQRT2_HIGH
)
_INV_SQRT2_HIGH_TAIL = _INV_SQRT2_HIGH - _INV_SQRT2_HIGH_HEAD
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
# Beyond this magnitude the Veltkamp split could overflow, and ``erfc`` is
# already 0 or 2 to double precision.
_TWO_SUM_LIMIT = 1.0e150


@_equation("EQ-MEAS-QC-012")
def normal_cdf(z: float) -> float:
    """Return the standard normal distribution function.

    The argument ``u = -z / sqrt 2`` of the complementary error function is
    formed as an unevaluated sum ``p + d`` of a rounded product and its exact
    rounding error (Dekker's product with a two-part ``1 / sqrt 2``). Because
    ``d erfc / du = -(2 / sqrt pi) exp(-u^2)``, the rounding of ``u`` changes
    ``erfc(u)`` by a relative amount of about ``2 u^2`` units of the rounding
    error, i.e. ``1e-13`` at ``z = -30``; the first-order term
    ``(2 / sqrt pi) exp(-p^2) d`` removes it, leaving the error of ``erfc``
    itself.

    Args:
        z: Argument.

    Returns:
        ``Phi(z)``.

    References:
        [EQ-MEAS-QC-012]. Evaluates ``Phi(z) = erfc(-z / sqrt 2) / 2``.

    """
    if not math.isfinite(z):
        return 0.5 * math.erfc(-z / math.sqrt(2.0))
    x = -z
    product = x * _INV_SQRT2_HIGH
    if abs(product) < _TWO_SUM_LIMIT:
        x_high = _VELTKAMP * x - (_VELTKAMP * x - x)
        x_low = x - x_high
        rounding = (
            (x_high * _INV_SQRT2_HIGH_HEAD - product)
            + x_high * _INV_SQRT2_HIGH_TAIL
            + x_low * _INV_SQRT2_HIGH_HEAD
            + x_low * _INV_SQRT2_HIGH_TAIL
        )
        offset = rounding + x * _INV_SQRT2_LOW
        value = math.erfc(product)
        if value > 0.0:
            value -= _TWO_OVER_SQRT_PI * math.exp(-product * product) * offset
        return 0.5 * value
    return 0.5 * math.erfc(product)


@_equation("EQ-INV-OBSLAW-003")
def softplus(value: float) -> float:
    """Return ``log(1 + exp(value))`` without overflow.

    References:
        [EQ-INV-OBSLAW-003].

    """
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


@_equation("EQ-INV-APP-COSMO-013")
def sorted_quantile(sorted_values: Sequence[float], probability: float) -> float:
    """Return the type-7 sample quantile of sorted values.

    The probability is not validated: the caller passes a value in ``[0, 1]``.
    Neighbouring values whose difference overflows are interpolated as
    ``(1 - f) lo + f hi``, so finite inputs always give a finite result; a
    zero fraction returns the lower neighbour exactly.

    References:
        [EQ-INV-APP-COSMO-013].

    """
    position = probability * (len(sorted_values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    lower = sorted_values[low]
    if fraction == 0.0:
        return lower
    upper = sorted_values[high]
    spread = upper - lower
    if math.isinf(spread) and math.isfinite(lower) and math.isfinite(upper):
        return (1.0 - fraction) * lower + fraction * upper
    return lower + fraction * spread


@_equation("EQ-INF-CI-ZERO-001")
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
