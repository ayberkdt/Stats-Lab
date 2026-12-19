"""Saddle-point (deviance) kernels for count-distribution masses.

The Poisson, binomial, negative binomial and hypergeometric masses are
products of factorials and powers. Writing every factorial through Stirling's
formula, ``log n! = (n + 1/2) log n - n + log sqrt(2 pi) + delta(n)``, the
large logarithms combine into the deviance
``D0(x, m) = x log(x / m) + m - x``, which is evaluated without cancellation
near ``x = m``. The resulting log-mass has an absolute error of a few units in
the last place for counts up to the float range, where a difference of
``lgamma`` values loses digits in proportion to the count.

References:
    [REF-LOADER-2000], [REF-NIST-DLMF-GAMMA, Section 5.11].

"""

from __future__ import annotations

import math

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._scalar import _stirling_remainder

_LOG_TWO_PI = math.log(2.0 * math.pi)
_LOG_SQRT_TWO_PI = 0.5 * _LOG_TWO_PI

# Smallest argument handled by the asymptotic series of ``_stirling_remainder``.
_SERIES_MIN = 8.0

# ``delta(n)`` for the integers 1..7 (50-digit reference values rounded to
# double precision): the defining difference is accurate to about 1e-15 only.
_DELTA_TABLE = (
    0.0810614667953272582,
    0.0413406959554092941,
    0.0276779256849983391,
    0.0207906721037650931,
    0.0166446911898211922,
    0.0138761288230707480,
    0.0118967099458917701,
)

# Below this ``|v|`` the deviance uses its odd-power series; at and above it
# the direct formula, whose cancellation costs a factor ``1 / v^2`` only.
_DEVIANCE_SERIES_V = 0.25
_DEVIANCE_SERIES_TERMS = 40
_STEP_TERMS = 40


@_equation("EQ-NUM-STIRLING-001")
@_source("REF-LOADER-2000", where="Equation 4", relation="background")
@_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
def stirling_error(n: float) -> float:
    """Return ``delta(n) = log(n!) - [(n + 1/2) log n - n + log sqrt(2 pi)]``.

    For ``n >= 8`` the asymptotic series
    ``1/(12 n) - 1/(360 n^3) + 1/(1260 n^5) - ...`` is used (the same
    quantity as the remainder ``lgamma(z) - [(z - 1/2) log z - z +
    log sqrt(2 pi)]`` at ``z = n``). The integers ``1..7`` come from a table.
    Other arguments from one to eight are shifted upward by the recurrence
    ``delta(n) = delta(n + 1) + [(n + 1/2) log(1 + 1/n) - 1]``, whose bracket
    is summed as a series; arguments below one use the defining difference,
    accurate to about ``1e-15``.

    Args:
        n: Positive finite argument.

    Returns:
        The Stirling error, positive and below ``0.0811`` for ``n >= 1``.

    Raises:
        ValueError: If ``n`` is not positive and finite.

    Equation:
        [EQ-NUM-STIRLING-001].

    References:
        [REF-LOADER-2000, Equation 4], [REF-NIST-DLMF-GAMMA, Section 5.11].

    """
    if not 0.0 < n < math.inf:
        raise ValueError("n must be positive and finite")
    if n >= _SERIES_MIN:
        return _stirling_remainder(n)
    if n == math.floor(n) and n <= 7.0:
        return _DELTA_TABLE[int(n) - 1]
    if n < 1.0:
        return math.lgamma(n + 1.0) - ((n + 0.5) * math.log(n) - n + _LOG_SQRT_TWO_PI)
    # delta(n) = delta(n + 1) + [(n + 1/2) log(1 + 1/n) - 1] and, with
    # w = 1 / (2 n + 1), the bracket is w^2/3 + w^4/5 + ... (no cancellation).
    steps = []
    while n < _SERIES_MIN:
        w2 = 1.0 / ((2.0 * n + 1.0) ** 2)
        power = w2
        step = 0.0
        for index in range(_STEP_TERMS):
            term = power / (2 * index + 3)
            step += term
            if term < 1e-18 * step:
                break
            power *= w2
        steps.append(step)
        n += 1.0
    return math.fsum([_stirling_remainder(n), *steps])


@_equation("EQ-NUM-STIRLING-001")
@_source("REF-LOADER-2000", where="Equation 6", relation="background")
def deviance_term(x: float, m: float, difference: float | None = None) -> float:
    """Return ``D0(x, m) = x log(x / m) + m - x`` for ``x >= 0`` and ``m > 0``.

    With ``v = (x - m) / (x + m)`` the identity
    ``D0 = (x - m) v + 2 x (v^3/3 + v^5/5 + ...)`` is summed for ``|v| < 1/4``,
    which has no cancellation; at and beyond that the direct formula
    ``x log(x / m) - (x - m)`` loses at most a factor ``1 / v^2 <= 16`` of
    relative accuracy. At ``x = 0`` the value is ``m``.

    Args:
        x: Non-negative count.
        m: Positive mean.
        difference: The exact value of ``x - m`` when the caller can form it
            without rounding (for example from integer arithmetic); by
            default ``x - m`` in floating point.

    Returns:
        The non-negative deviance term.

    Equation:
        [EQ-NUM-STIRLING-001].

    References:
        [REF-LOADER-2000, Equation 6].

    """
    if x == 0.0:
        return m
    gap = x - m if difference is None else difference
    total = x + m
    v = gap / total
    if abs(v) < _DEVIANCE_SERIES_V:
        square = v * v
        power = v * square
        series = 0.0
        for index in range(_DEVIANCE_SERIES_TERMS):
            term = power / (2 * index + 3)
            series += term
            if abs(term) < 1e-18 * abs(series):
                break
            power *= square
        return gap * v + 2.0 * x * series
    ratio = x / m
    if ratio == 0.0 or ratio == math.inf:
        logarithm = math.log(x) - math.log(m)
    else:
        logarithm = math.log(ratio)
    return x * logarithm - gap


@_source("REF-LOADER-2000", where="Section 2", relation="background")
def _log_unit_power(count: int, numerator: int, denominator: int) -> float:
    """Return ``count * log(p)`` for ``p = numerator / denominator`` in ``(0, 1]``.

    The logarithm of a probability above one half goes through ``log1p`` of
    the exact complement.

    References:
        [REF-LOADER-2000, Section 2]. No new equation.

    """
    probability = numerator / denominator
    if probability <= 0.5:
        return count * math.log(probability)
    return count * math.log1p(-((denominator - numerator) / denominator))


@_equation("EQ-DIST-POIS-001")
@_source("REF-LOADER-2000", where="Section 2", relation="background")
def poisson_log_mass(k: int, rate: float) -> float:
    """Return ``log(exp(-rate) rate^k / k!)`` for ``k >= 0`` and ``rate > 0``.

    For ``k > 0`` this is ``-delta(k) - D0(k, rate) - log(2 pi k) / 2``.

    Args:
        k: Non-negative integer count.
        rate: Positive finite rate.

    Returns:
        The log mass.

    Equation:
        [EQ-DIST-POIS-001].

    References:
        [REF-LOADER-2000, Section 2].

    """
    if k == 0:
        return -rate
    count = float(k)
    return -math.fsum(
        (
            stirling_error(count),
            deviance_term(count, rate),
            0.5 * (_LOG_TWO_PI + math.log(count)),
        )
    )


@_equation("EQ-DIST-BIN-001")
@_source("REF-LOADER-2000", where="Equation 2", relation="background")
def binomial_log_mass(k: int, trials: int, numerator: int, denominator: int) -> float:
    """Return ``log`` of the binomial mass ``C(n, k) p^k (1 - p)^(n - k)``.

    For ``0 < k < trials`` the saddle-point form
    ``delta(n) - delta(k) - delta(n - k) - D0(k, n p) - D0(n - k, n q)
    + log(n / (2 pi k (n - k))) / 2`` is used, with ``k - n p`` formed exactly
    in integer arithmetic. The edges ``k = 0`` and ``k = n`` are
    ``n log q`` and ``n log p``.

    Args:
        k: Integer count in ``[0, trials]``.
        trials: Non-negative integer trial count.
        numerator: Numerator of the success probability, ``0 < p < 1``.
        denominator: Positive denominator, larger than ``numerator``.

    Returns:
        The log mass.

    Equation:
        [EQ-DIST-BIN-001].

    References:
        [REF-LOADER-2000, Equation 2].

    """
    if trials == 0:
        return 0.0
    if k == 0:
        return _log_unit_power(trials, denominator - numerator, denominator)
    if k == trials:
        return _log_unit_power(trials, numerator, denominator)
    other = trials - k
    gap = (k * denominator - trials * numerator) / denominator
    mean_success = trials * numerator / denominator
    mean_failure = trials * (denominator - numerator) / denominator
    successes = float(k)
    failures = float(other)
    total = float(trials)
    return math.fsum(
        (
            stirling_error(total),
            -stirling_error(successes),
            -stirling_error(failures),
            -deviance_term(successes, mean_success, gap),
            -deviance_term(failures, mean_failure, -gap),
            0.5 * (math.log(total / successes / failures) - _LOG_TWO_PI),
        )
    )
