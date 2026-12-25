r"""Universal-inference e-processes for Poisson and exponential rates.

:mod:`uncertis.measurement.design.universal_inference.one_sided` builds the running
likelihood-ratio e-process of universal inference (classical, not read) for a
normal mean and a Bernoulli rate. This module builds the same construction for
a **Poisson rate** (counts ``X_i`` over given exposures ``t_i``) and an
**exponential rate** (waiting times ``X_i``), each with a simple null
``lambda = lambda_0`` or a one-sided null ``lambda <= lambda_0`` (alternative
``"greater"``) or ``lambda >= lambda_0`` (alternative ``"less"``). Everything
below is derived here; nothing was taken from a source.

**One kernel for both models** [EQ-MEAS-PLAN-110]. A Poisson reading with
count ``x`` over exposure ``t`` has probability ``(t^x / x!) lambda^x
exp(-lambda t)`` and an exponential waiting time ``x`` has density
``lambda exp(-lambda x)``, which is the same kernel ``lambda^k
exp(-lambda t)`` with ``(k, t) = (x, t)`` for the count and ``(k, t) = (1,
x)`` for the waiting time. The factor ``t^x / x!`` does not depend on
``lambda`` and cancels between numerator and denominator, so one routine
serves both models. With ``K_n = sum k_i`` and ``T_n = sum t_i`` the
log e-value is

``log E_n = A_n - (K_n log q - q T_n)``,

with ``q = lambda_0`` (simple null), ``min(K_n / T_n, lambda_0)`` (null
``lambda <= lambda_0``) or ``max(K_n / T_n, lambda_0)`` (null ``lambda >=
lambda_0``), the maximiser of the null likelihood. The numerator ``A_n`` is
one of two predictable choices (``numerator``):

* ``"plugin"``: ``A_n = sum_i [k_i log l_{i-1} - l_{i-1} t_i]`` with the plug-in
  rate ``l_j = (a + K_j) / (b + T_j)``, the mean of the Gamma(shape ``a``, rate
  ``b``) posterior after ``j`` readings. This is the construction of the normal
  and Bernoulli modules. It depends on the whole path, not only on ``(n,
  S_n)``, because the Poisson density with the posterior-mean rate is not the
  posterior predictive law.
* ``"mixture"``: the Gamma mixture ``A_n = a log b + log Gamma(a + K_n) - log
  Gamma(a) - (a + K_n) log(b + T_n)``, the product of the posterior
  predictive laws (negative binomial counts, Lomax waiting times). It is a
  function of ``(K_n, T_n)`` alone, which is what the exact recursion of
  :func:`poisson_exact_crossing` needs.

Both numerators are products of predictable conditional laws, and the
maximised null likelihood is at least the likelihood at the true rate of the
null, so ``E_n <= M_n``, a nonnegative martingale with mean one, and Ville's
inequality gives ``P(E_n >= 1/alpha for some n) <= alpha`` for every rate of
the null. The tests do not prove this bound: they check it by seeded
simulation (the type I error over a horizon below ``alpha`` within Monte Carlo
standard errors, including at the boundary of a one-sided null) and, for the
Poisson mixture, by an exact recursion. Pathwise the one-sided value never
exceeds the two-sided value and equals it where the running estimate is on
the alternative side of ``lambda_0``.

**Exact crossing probability** [EQ-MEAS-PLAN-111]. For unit exposures and the
mixture numerator ``E_n`` depends on the readings only through ``(n, S_n)``,
so the probability of crossing ``1/alpha`` by a horizon follows from a
recursion over the running sum. The Poisson law has infinite support, so each
step's pmf is truncated where its upper tail falls below ``tail_mass`` divided
by the horizon; the mass of the omitted paths is accounted for and reported
(``omitted_mass``), and the true probability lies between the reported value
and the reported value plus ``omitted_mass``. The tests compare it with a
brute-force enumeration of all count paths with counts capped where the
omitted mass is below ``1e-12``. The exponential model has continuous
readings, so no recursion is offered for it.

**Confidence sequence** [EQ-MEAS-PLAN-112]. The set of rates not rejected by
the simple-null process, ``C_n = {lambda : E_n(lambda) < 1/alpha}``, holds the
true rate at all ``n`` simultaneously with probability at least ``1 - alpha``.
``log E_n(lambda) = A_n - K_n log lambda + lambda T_n`` is convex in
``lambda``, so ``C_n`` is an interval; its ends are found by bisection from
the grid points (and the running estimate ``K_n / T_n``) that bracket them. A
grid that does not contain an accepted point at some ``n`` gives ``nan`` there.
Intersecting the sets over time keeps the guarantee (``running_lower`` and
``running_upper``). The tests check by seeded simulation that the coverage
is not below ``1 - alpha`` by more than four standard errors, and that the
number of covered sequences equals the number of sequences with ``E_n(lambda)
< 1/alpha`` for all ``n`` on a separately coded stream of the same draws.

**Studies** [EQ-MEAS-PLAN-113]. :func:`simulate_rate_study` and
:func:`simulate_rate_coverage` draw readings from ``random.Random(seed)`` and
report rates with their binomial standard errors.

Not provided: a projection of the plug-in rate onto the alternative side (the
``restrict_estimate`` option of the Bernoulli process), an exact recursion for
non-unit exposures or for the plug-in numerator, and any bound beyond Ville's
inequality.

References:
    [EQ-MEAS-PLAN-110], [EQ-MEAS-PLAN-111], [EQ-MEAS-PLAN-112],
    [EQ-MEAS-PLAN-113], [EQ-MEAS-PLAN-091].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import positive_real as _positive
from uncertis.core._checks import seeded_generator
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha
from uncertis.measurement.design.universal_inference.one_sided import (
    UniversalProcess,
    _alternative,
    _process,
    _summary,
    _xlogy,
)

__all__ = [
    "PoissonExactCrossing",
    "RateConfidenceSequence",
    "RateCoverageStudy",
    "RateStudy",
    "exponential_e_process",
    "exponential_log_e_process",
    "exponential_log_numerator",
    "poisson_e_process",
    "poisson_exact_crossing",
    "poisson_log_e_process",
    "poisson_log_numerator",
    "rate_confidence_sequence",
    "rate_log_grid",
    "simulate_rate_coverage",
    "simulate_rate_study",
]

_NUMERATORS = ("plugin", "mixture")
_MODELS = ("poisson", "exponential")
_MAX_REPLICATIONS = 1_000_000
_MAX_HORIZON = 400
_MAX_MEAN = 500.0
_BISECTION_STEPS = 60


@_equation("EQ-MEAS-PLAN-110")
def _numerator_kind(value: str) -> str:
    """Validate the kind of predictable numerator.

    Args:
        value: Candidate kind.

    Returns:
        The kind.

    Raises:
        ValueError: If it is not ``"plugin"`` or ``"mixture"``.

    References:
        [EQ-MEAS-PLAN-110]. No mathematical equation is evaluated.

    """
    if value not in _NUMERATORS:
        raise ValueError(f"numerator must be one of {_NUMERATORS}")
    return value


@_equation("EQ-MEAS-PLAN-110")
def _model_name(value: str) -> str:
    """Validate the model name.

    Args:
        value: Candidate name.

    Returns:
        The name.

    Raises:
        ValueError: If it is not ``"poisson"`` or ``"exponential"``.

    References:
        [EQ-MEAS-PLAN-110]. No mathematical equation is evaluated.

    """
    if value not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}")
    return value


@_equation("EQ-MEAS-PLAN-110")
def _gamma_prior(shape: float, rate: float) -> tuple[float, float]:
    """Validate the Gamma prior of the plug-in rate.

    Args:
        shape: Prior shape ``a``, positive.
        rate: Prior rate ``b``, positive.

    Returns:
        The pair as floats.

    Raises:
        ValueError: If a parameter is not positive.

    References:
        [EQ-MEAS-PLAN-110]. No mathematical equation is evaluated.

    """
    return _positive(shape, "prior_shape"), _positive(rate, "prior_rate")


@_equation("EQ-MEAS-PLAN-110")
def _poisson_inputs(
    counts: Sequence[float], exposures: Sequence[float] | None
) -> tuple[list[int], list[float]]:
    """Validate Poisson counts and their exposures.

    Args:
        counts: Non-negative integer counts, at least one.
        exposures: Positive exposure of each count, or ``None`` for ones.

    Returns:
        The counts and the exposures.

    Raises:
        ValueError: If a count is not a non-negative integer, an exposure is
            not positive or the lengths differ.

    References:
        [EQ-MEAS-PLAN-110]. No mathematical equation is evaluated.

    """
    events: list[int] = []
    for x in counts:
        v = require_finite_real(x, name="count")
        if v < 0.0 or v != math.floor(v):
            raise ValueError("counts must be non-negative integers")
        events.append(int(v))
    if not events:
        raise ValueError("at least one count is required")
    if exposures is None:
        return events, [1.0] * len(events)
    times = [_positive(t, "exposure") for t in exposures]
    if len(times) != len(events):
        raise ValueError("exposures must have the length of counts")
    return events, times


@_equation("EQ-MEAS-PLAN-110")
def _exponential_inputs(waits: Sequence[float]) -> tuple[list[int], list[float]]:
    """Validate exponential waiting times.

    Args:
        waits: Positive waiting times, at least one.

    Returns:
        The unit event counts and the waiting times.

    Raises:
        ValueError: If there are none or one is not positive.

    References:
        [EQ-MEAS-PLAN-110]. No mathematical equation is evaluated.

    """
    times = [_positive(w, "waiting time") for w in waits]
    if not times:
        raise ValueError("at least one waiting time is required")
    return [1] * len(times), times


@_equation("EQ-MEAS-PLAN-110")
def _positive_rate(value: float, name: str) -> float:
    """Validate a positive finite rate.

    Args:
        value: Candidate rate.
        name: Argument name for the error message.

    Returns:
        The rate as a float.

    Raises:
        ValueError: If it is not positive.

    References:
        [EQ-MEAS-PLAN-110]. No mathematical equation is evaluated.

    """
    return _positive(value, name)


@_equation("EQ-MEAS-PLAN-110")
def _log_numerator_core(
    events: Sequence[int],
    times: Sequence[float],
    a: float,
    b: float,
    numerator: str,
) -> tuple[list[float], list[int], list[float]]:
    """Return ``A_n`` with the running totals ``K_n`` and ``T_n``.

    Args:
        events: Event count ``k_i`` of each reading.
        times: Exposure ``t_i`` of each reading.
        a: Prior shape.
        b: Prior rate.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``A_n`` for each ``n``, the running event counts and the running
        exposures.

    References:
        [EQ-MEAS-PLAN-110].

    """
    out: list[float] = []
    totals_k: list[int] = []
    totals_t: list[float] = []
    k_run = 0
    t_run = 0.0
    acc = 0.0
    for k, t in zip(events, times, strict=True):
        if numerator == "plugin":
            lam = (a + k_run) / (b + t_run)
            acc += k * math.log(lam) - lam * t
        k_run += k
        t_run += t
        if numerator == "mixture":
            acc = (
                a * math.log(b)
                + math.lgamma(a + k_run)
                - math.lgamma(a)
                - (a + k_run) * math.log(b + t_run)
            )
        out.append(acc)
        totals_k.append(k_run)
        totals_t.append(t_run)
    return out, totals_k, totals_t


@_equation("EQ-MEAS-PLAN-110")
def _log_null_max(k: int, t: float, null: float, alternative: str) -> float:
    """Return the log of the kernel maximised over the null.

    Args:
        k: Running event count ``K_n``.
        t: Running exposure ``T_n``.
        null: Null rate boundary.
        alternative: The direction of the alternative.

    Returns:
        ``K log q - q T`` at ``q = null`` (two-sided), ``min(K / T, null)``
        (``"greater"``) or ``max(K / T, null)`` (``"less"``).

    References:
        [EQ-MEAS-PLAN-110].

    """
    q = null
    if alternative == "greater":
        q = min(k / t, null)
    elif alternative == "less":
        q = max(k / t, null)
    return _xlogy(k, q) - q * t


@_equation("EQ-MEAS-PLAN-110")
def _log_e_core(
    events: Sequence[int],
    times: Sequence[float],
    null: float,
    side: str,
    a: float,
    b: float,
    numerator: str,
) -> tuple[float, ...]:
    """Return ``log E_n`` for a validated kernel record.

    Args:
        events: Event count ``k_i`` of each reading.
        times: Exposure ``t_i`` of each reading.
        null: Null rate boundary.
        side: The direction of the alternative.
        a: Prior shape.
        b: Prior rate.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``log E_1, ..., log E_n``.

    References:
        [EQ-MEAS-PLAN-110].

    """
    nums, ks, ts = _log_numerator_core(events, times, a, b, numerator)
    return tuple(
        a_n - _log_null_max(k, t, null, side)
        for a_n, k, t in zip(nums, ks, ts, strict=True)
    )


@_equation("EQ-MEAS-PLAN-110")
@_scientific_method(
    "uncertis.poisson_log_numerator", operation="measurement.rate.predictable_numerator"
)
def poisson_log_numerator(
    counts: Sequence[float],
    *,
    exposures: Sequence[float] | None = None,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return the log predictable numerator of the Poisson e-process.

    The value is the log of the product of predictable conditional laws up to
    the factor ``prod_i t_i^{x_i} / x_i!``, which the denominator shares:
    ``sum_i [x_i log l_{i-1} - l_{i-1} t_i]`` with ``l_j = (a + S_j) / (b +
    T_j)`` (``"plugin"``) or the Gamma mixture ``a log b + log Gamma(a + S_n)
    - log Gamma(a) - (a + S_n) log(b + T_n)`` (``"mixture"``)
    [EQ-MEAS-PLAN-110].

    Args:
        counts: Non-negative integer counts, at least one.
        exposures: Positive exposure of each count, or ``None`` for ones.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``A_1, ..., A_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-110].

    """
    events, times = _poisson_inputs(counts, exposures)
    a, b = _gamma_prior(prior_shape, prior_rate)
    return tuple(
        _log_numerator_core(events, times, a, b, _numerator_kind(numerator))[0]
    )


@_equation("EQ-MEAS-PLAN-110")
@_scientific_method(
    "uncertis.poisson_log_e_process", operation="measurement.rate.log_e_process"
)
def poisson_log_e_process(
    counts: Sequence[float],
    null_rate: float,
    *,
    exposures: Sequence[float] | None = None,
    alternative: str = "two-sided",
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return ``log E_n`` of the Poisson universal-inference e-process.

    ``log E_n = A_n - (S_n log q - q T_n)`` with ``q = lambda_0``
    (``"two-sided"``), ``min(S_n / T_n, lambda_0)`` (``"greater"``, null
    ``lambda <= lambda_0``) or ``max(S_n / T_n, lambda_0)`` (``"less"``, null
    ``lambda >= lambda_0``) [EQ-MEAS-PLAN-110] (derived here).

    Args:
        counts: Non-negative integer counts, at least one.
        null_rate: Null rate boundary, positive.
        exposures: Positive exposure of each count, or ``None`` for ones.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``log E_1, ..., log E_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-110].

    """
    events, times = _poisson_inputs(counts, exposures)
    a, b = _gamma_prior(prior_shape, prior_rate)
    null = _positive_rate(null_rate, "null_rate")
    return _log_e_core(
        events,
        times,
        null,
        _alternative(alternative),
        a,
        b,
        _numerator_kind(numerator),
    )


@_equation("EQ-MEAS-PLAN-110")
@_scientific_method(
    "uncertis.poisson_e_process", operation="measurement.rate.sequential_test"
)
def poisson_e_process(
    counts: Sequence[float],
    *,
    null_rate: float,
    exposures: Sequence[float] | None = None,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> UniversalProcess:
    """Return the Poisson e-process, its stopping index and p-value.

    Args:
        counts: Non-negative integer counts, at least one.
        null_rate: Null rate boundary, positive.
        exposures: Positive exposure of each count, or ``None`` for ones.
        alternative: ``"two-sided"``, ``"greater"`` (null ``lambda <=
            lambda_0``) or ``"less"`` (null ``lambda >= lambda_0``).
        alpha: Level in ``(0, 1)``.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        The log e-values, the stopping index and the anytime p-value.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-110].

    """
    level = _open_alpha(alpha)
    side = _alternative(alternative)
    logs = poisson_log_e_process(
        counts,
        null_rate,
        exposures=exposures,
        alternative=side,
        prior_shape=prior_shape,
        prior_rate=prior_rate,
        numerator=numerator,
    )
    return _process(logs, null_rate, side, level)


@_equation("EQ-MEAS-PLAN-110")
@_scientific_method(
    "uncertis.exponential_log_numerator",
    operation="measurement.rate.predictable_numerator",
)
def exponential_log_numerator(
    waiting_times: Sequence[float],
    *,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return the log predictable numerator of the exponential e-process.

    ``sum_i [log l_{i-1} - l_{i-1} x_i]`` with ``l_j = (a + j) / (b + T_j)``
    (``"plugin"``), the log of the product of the plug-in exponential
    densities, or ``a log b + log Gamma(a + n) - log Gamma(a) - (a + n)
    log(b + T_n)`` (``"mixture"``), the log of the product of the Lomax
    posterior predictive densities [EQ-MEAS-PLAN-110].

    Args:
        waiting_times: Positive waiting times, at least one.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``A_1, ..., A_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-110].

    """
    events, times = _exponential_inputs(waiting_times)
    a, b = _gamma_prior(prior_shape, prior_rate)
    return tuple(
        _log_numerator_core(events, times, a, b, _numerator_kind(numerator))[0]
    )


@_equation("EQ-MEAS-PLAN-110")
@_scientific_method(
    "uncertis.exponential_log_e_process", operation="measurement.rate.log_e_process"
)
def exponential_log_e_process(
    waiting_times: Sequence[float],
    null_rate: float,
    *,
    alternative: str = "two-sided",
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return ``log E_n`` of the exponential universal-inference e-process.

    ``log E_n = A_n - (n log q - q T_n)`` with ``T_n`` the sum of the waiting
    times and ``q = lambda_0`` (``"two-sided"``), ``min(n / T_n, lambda_0)``
    (``"greater"``) or ``max(n / T_n, lambda_0)`` (``"less"``)
    [EQ-MEAS-PLAN-110] (derived here).

    Args:
        waiting_times: Positive waiting times, at least one.
        null_rate: Null rate boundary, positive.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``log E_1, ..., log E_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-110].

    """
    events, times = _exponential_inputs(waiting_times)
    a, b = _gamma_prior(prior_shape, prior_rate)
    null = _positive_rate(null_rate, "null_rate")
    return _log_e_core(
        events,
        times,
        null,
        _alternative(alternative),
        a,
        b,
        _numerator_kind(numerator),
    )


@_equation("EQ-MEAS-PLAN-110")
@_scientific_method(
    "uncertis.exponential_e_process", operation="measurement.rate.sequential_test"
)
def exponential_e_process(
    waiting_times: Sequence[float],
    *,
    null_rate: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> UniversalProcess:
    """Return the exponential e-process, its stopping index and p-value.

    Args:
        waiting_times: Positive waiting times, at least one.
        null_rate: Null rate boundary, positive.
        alternative: ``"two-sided"``, ``"greater"`` (null ``lambda <=
            lambda_0``) or ``"less"`` (null ``lambda >= lambda_0``).
        alpha: Level in ``(0, 1)``.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        The log e-values, the stopping index and the anytime p-value.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-110].

    """
    level = _open_alpha(alpha)
    side = _alternative(alternative)
    logs = exponential_log_e_process(
        waiting_times,
        null_rate,
        alternative=side,
        prior_shape=prior_shape,
        prior_rate=prior_rate,
        numerator=numerator,
    )
    return _process(logs, null_rate, side, level)


@dataclass(frozen=True)
class PoissonExactCrossing:
    """Exact crossing probability of the Poisson mixture e-process.

    Args:
        true_rate: Poisson mean of each unit-exposure count.
        null_rate: Null rate boundary.
        alternative: The direction of the alternative.
        alpha: Level of the stopping rule.
        horizon: Number of readings.
        crossing_probability: ``P(E_k >= 1/alpha for some k <= horizon)``
            over the retained paths, the type I error when ``true_rate`` is
            in the null and the power otherwise.
        crossing_by_time: ``P(first crossing <= k)`` over the retained paths
            for ``k = 1, ..., horizon``.
        omitted_mass: Upper bound on the probability of the paths removed by
            the truncation of the count law; the true crossing probability
            lies in ``[crossing_probability, crossing_probability +
            omitted_mass]``.
        mean_stop: Mean first crossing time given a crossing over the
            retained paths, or ``nan`` when no path crosses.

    References:
        [EQ-MEAS-PLAN-111].

    """

    true_rate: float
    null_rate: float
    alternative: str
    alpha: float
    horizon: int
    crossing_probability: float
    crossing_by_time: tuple[float, ...]
    omitted_mass: float
    mean_stop: float


@_equation("EQ-MEAS-PLAN-111")
def _poisson_pmf(mean: float, tail: float) -> tuple[tuple[float, ...], int, float]:
    """Return the central part of the Poisson pmf and the mass cut away.

    Args:
        mean: Poisson mean, positive.
        tail: Largest mass allowed to be cut from each end.

    Returns:
        The pmf at ``lo, ..., hi``, the offset ``lo`` and the mass cut from
        both ends. ``lo`` is the largest point with ``P(X < lo) <= tail`` and
        ``hi`` the smallest point at or above ``lo`` with ``P(X > hi) <=
        tail``; the pmf is evaluated up to ``mean + 40 sqrt(mean) + 60``,
        beyond which the mass is far below ``1e-100``.

    References:
        [EQ-MEAS-PLAN-111].

    """
    k_max = int(mean + 40.0 * math.sqrt(mean) + 60.0)
    log_mean = math.log(mean)
    pmf = [
        math.exp(k * log_mean - mean - math.lgamma(k + 1.0)) for k in range(k_max + 1)
    ]
    lo = 0
    lower = 0.0
    while lo < k_max and lower + pmf[lo] <= tail:
        lower += pmf[lo]
        lo += 1
    upper = 0.0
    hi = k_max
    while hi > lo and upper + pmf[hi] <= tail:
        upper += pmf[hi]
        hi -= 1
    return tuple(pmf[lo : hi + 1]), lo, lower + upper


@_equation("EQ-MEAS-PLAN-111")
@_scientific_method(
    "uncertis.poisson_exact_crossing",
    operation="measurement.rate.sequential_test_crossing",
)
def poisson_exact_crossing(
    true_rate: float,
    null_rate: float,
    horizon: int,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    tail_mass: float = 1e-12,
    max_work: int = 20_000_000,
) -> PoissonExactCrossing:
    """Return the exact crossing probability by recursion over the sum.

    With unit exposures and the mixture numerator ``E_n`` is a function of
    ``(n, S_n)``. The mass of the paths that have not crossed is carried over
    the values of ``S_n`` and updated by one Poisson step. Each step's pmf is
    cut at both ends where the mass cut from an end is at most ``tail_mass /
    horizon``, and the alive mass times the mass cut is added to
    ``omitted_mass``. After each step the states whose mass is below
    ``tail_mass / (1e4 horizon)`` are dropped and their mass is also added to
    ``omitted_mass``, so the bracket ``[crossing_probability,
    crossing_probability + omitted_mass]`` holds with the pruning
    [EQ-MEAS-PLAN-111] (derived here). The work is the number of (state,
    count) pairs visited; a call that would exceed ``max_work`` is refused
    before the step that would exceed it.

    Args:
        true_rate: Mean of each count, positive and at most 500.
        null_rate: Null rate boundary, positive.
        horizon: Number of readings, 1 to 400.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        alpha: Level in ``(0, 1)``.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        tail_mass: Total tail mass allowed to be cut, in ``(0, 0.1]``.
        max_work: Largest number of (state, count) pairs to visit, at least
            1.

    Returns:
        The probabilities with the bound on the omitted mass.

    Raises:
        ValueError: If an argument is outside its domain or the work would
            exceed ``max_work``.

    References:
        [EQ-MEAS-PLAN-111].

    """
    mu = _positive(true_rate, "true_rate")
    if mu > _MAX_MEAN:
        raise ValueError(f"true_rate must be at most {_MAX_MEAN}")
    null = _positive_rate(null_rate, "null_rate")
    side = _alternative(alternative)
    level = _open_alpha(alpha)
    a, b = _gamma_prior(prior_shape, prior_rate)
    n_max = _count(horizon, "horizon", 1)
    if n_max > _MAX_HORIZON:
        raise ValueError(f"horizon must be at most {_MAX_HORIZON}")
    cut = _positive(tail_mass, "tail_mass")
    if cut > 0.1:
        raise ValueError("tail_mass must be at most 0.1")
    budget = _count(max_work, "max_work", 1)
    threshold = math.log(1.0 / level)
    pmf, offset, cut_mass = _poisson_pmf(mu, cut / n_max)
    state_cut = cut / (1e4 * n_max)
    work = 0
    constant = a * math.log(b) - math.lgamma(a)

    def _log_e(n: int, s: int) -> float:
        """Return ``log E_n`` of the mixture numerator for sum ``s``.

        Args:
            n: Number of unit-exposure counts.
            s: Their sum.

        Returns:
            The log mixture numerator minus the log maximised null kernel.

        References:
            [EQ-MEAS-PLAN-110].

        """
        num = constant + math.lgamma(a + s) - (a + s) * math.log(b + n)
        return num - _log_null_max(s, float(n), null, side)

    alive = {0: 1.0}
    cumulative = 0.0
    weighted = 0.0
    omitted = 0.0
    by_time: list[float] = []
    for n in range(1, n_max + 1):
        work += len(alive) * len(pmf)
        if work > budget:
            raise ValueError(
                f"the recursion needs more than max_work={budget} "
                f"(state, count) pairs by reading {n}; reduce horizon or "
                "true_rate, raise tail_mass or raise max_work"
            )
        omitted += math.fsum(alive.values()) * cut_mass
        crossed = 0.0
        nxt: dict[int, float] = {}
        seen: dict[int, bool] = {}
        for s, mass in alive.items():
            for x, p_x in enumerate(pmf, start=offset):
                s2 = s + x
                if s2 not in seen:
                    seen[s2] = _log_e(n, s2) >= threshold
                if seen[s2]:
                    crossed += mass * p_x
                else:
                    nxt[s2] = nxt.get(s2, 0.0) + mass * p_x
        alive = {s: m for s, m in nxt.items() if m >= state_cut}
        omitted += math.fsum(m for m in nxt.values() if m < state_cut)
        cumulative += crossed
        weighted += n * crossed
        by_time.append(cumulative)
    mean_stop = weighted / cumulative if cumulative > 0.0 else math.nan
    return PoissonExactCrossing(
        mu, null, side, level, n_max, cumulative, tuple(by_time), omitted, mean_stop
    )


@_equation("EQ-MEAS-PLAN-112")
@_scientific_method("uncertis.rate_log_grid", operation="numerics.grid.geometric_grid")
def rate_log_grid(low: float, high: float, size: int) -> tuple[float, ...]:
    """Return a geometric grid of rates.

    Args:
        low: Smallest rate, positive.
        high: Largest rate, above ``low``.
        size: Number of points, at least two.

    Returns:
        ``low (high / low)^(j / (size - 1))`` for ``j = 0, ..., size - 1``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-112]. No mathematical equation is evaluated beyond the
        geometric spacing.

    """
    lo = _positive(low, "low")
    hi = _positive(high, "high")
    if hi <= lo:
        raise ValueError("high must exceed low")
    n = _count(size, "size", 2)
    ratio = hi / lo
    points = [lo * ratio ** (j / (n - 1)) for j in range(n)]
    points[-1] = hi
    return tuple(points)


@dataclass(frozen=True)
class RateConfidenceSequence:
    """Confidence sequence of a rate from the simple-null e-process.

    Args:
        model: ``"poisson"`` or ``"exponential"``.
        alpha: One minus the nominal time-uniform coverage.
        grid: The strictly increasing rates that were inverted.
        lower: Lower end of ``{lambda : E_n(lambda) < 1/alpha}`` for each
            ``n``, ``nan`` when no point of the grid and no running estimate
            inside the grid is accepted.
        upper: Upper end of the same set.
        lower_clipped: ``True`` where the set reaches the first grid point,
            so that ``lower`` is the grid end and not a boundary of the set.
        upper_clipped: ``True`` where the set reaches the last grid point.
        running_lower: Running maximum of ``lower``.
        running_upper: Running minimum of ``upper``.
        running_empty: ``True`` from the first ``n`` at which the running
            intersection is empty (``running_lower > running_upper``, so no
            rate is accepted at every ``n``) or undefined because an earlier
            set was empty on the grid; ``running_lower`` and
            ``running_upper`` are ``nan`` there and stay ``nan``.

    References:
        [EQ-MEAS-PLAN-112].

    """

    model: str
    alpha: float
    grid: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    lower_clipped: tuple[bool, ...]
    upper_clipped: tuple[bool, ...]
    running_lower: tuple[float, ...]
    running_upper: tuple[float, ...]
    running_empty: tuple[bool, ...]


@_equation("EQ-MEAS-PLAN-112")
def _bisect_edge(
    log_e: Callable[[float], float], inside: float, outside: float, threshold: float
) -> float:
    """Return the point between an accepted and a rejected rate.

    Args:
        log_e: ``log E_n(lambda)`` as a function of the rate.
        inside: A rate with ``log_e(inside) < threshold``.
        outside: A rate with ``log_e(outside) >= threshold``.
        threshold: ``log(1 / alpha)``.

    Returns:
        The boundary of the accepted set after 60 bisections.

    References:
        [EQ-MEAS-PLAN-112].

    """
    lo, hi = inside, outside
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if log_e(mid) < threshold:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@_equation("EQ-MEAS-PLAN-112")
def _confidence_arrays(
    nums: Sequence[float],
    ks: Sequence[int],
    ts: Sequence[float],
    grid: Sequence[float],
    level: float,
) -> tuple[list[float], list[float], list[bool], list[bool]]:
    """Return the ends of the accepted set at every ``n``.

    Args:
        nums: ``A_n`` for each ``n``.
        ks: Running event counts.
        ts: Running exposures.
        grid: Strictly increasing rates.
        level: Level ``alpha``.

    Returns:
        Lower ends, upper ends and the two clipping flags.

    References:
        [EQ-MEAS-PLAN-112].

    """
    threshold = math.log(1.0 / level)
    lows: list[float] = []
    highs: list[float] = []
    low_clip: list[bool] = []
    high_clip: list[bool] = []
    for a_n, k, t in zip(nums, ks, ts, strict=True):

        def _log_e(lam: float, a_n: float = a_n, k: int = k, t: float = t) -> float:
            """Return ``log E_n(lambda)`` of the simple null at one rate.

            Args:
                lam: Rate, positive.
                a_n: Log numerator at this ``n``.
                k: Running event count.
                t: Running exposure.

            Returns:
                ``A_n - (K log lambda - lambda T)``.

            References:
                [EQ-MEAS-PLAN-110].

            """
            return a_n - (k * math.log(lam) - lam * t)

        points = list(grid)
        mle = k / t
        if grid[0] <= mle <= grid[-1]:
            points = sorted([*points, mle])
        accepted = [j for j, lam in enumerate(points) if _log_e(lam) < threshold]
        if not accepted:
            lows.append(math.nan)
            highs.append(math.nan)
            low_clip.append(False)
            high_clip.append(False)
            continue
        first, last = accepted[0], accepted[-1]
        if first == 0:
            lows.append(points[0])
            low_clip.append(True)
        else:
            lows.append(
                _bisect_edge(_log_e, points[first], points[first - 1], threshold)
            )
            low_clip.append(False)
        if last == len(points) - 1:
            highs.append(points[-1])
            high_clip.append(True)
        else:
            highs.append(
                _bisect_edge(_log_e, points[last], points[last + 1], threshold)
            )
            high_clip.append(False)
    return lows, highs, low_clip, high_clip


@_equation("EQ-MEAS-PLAN-112")
def _running(
    lows: Sequence[float], highs: Sequence[float]
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[bool, ...]]:
    """Return the running intersection of the intervals.

    Args:
        lows: Lower ends, ``nan`` where the set is empty on the grid.
        highs: Upper ends.

    Returns:
        The running maximum of the lower ends, the running minimum of the
        upper ends and the flag that the intersection is empty or undefined;
        the ends are ``nan`` from the first empty or undefined one on.

    References:
        [EQ-MEAS-PLAN-112]. No mathematical equation is evaluated.

    """
    run_lo: list[float] = []
    run_hi: list[float] = []
    empty: list[bool] = []
    lo = -math.inf
    hi = math.inf
    for low, high in zip(lows, highs, strict=True):
        if math.isnan(low) or math.isnan(lo):
            lo = hi = math.nan
        else:
            lo = max(lo, low)
            hi = min(hi, high)
            if lo > hi:
                lo = hi = math.nan
        run_lo.append(lo)
        run_hi.append(hi)
        empty.append(math.isnan(lo))
    return tuple(run_lo), tuple(run_hi), tuple(empty)


@_equation("EQ-MEAS-PLAN-112")
@_scientific_method(
    "uncertis.rate_confidence_sequence",
    operation="measurement.rate.confidence_sequence",
)
def rate_confidence_sequence(
    model: str,
    observations: Sequence[float],
    grid: Sequence[float],
    *,
    exposures: Sequence[float] | None = None,
    alpha: float = 0.05,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> RateConfidenceSequence:
    """Return the confidence sequence of a rate by inverting the e-process.

    At each ``n`` the set ``{lambda : E_n(lambda) < 1/alpha}`` of the
    simple-null process of :func:`poisson_log_e_process` or
    :func:`exponential_log_e_process` is an interval (``log E_n`` is convex in
    ``lambda``); its ends are located on the grid, with the running estimate
    ``K_n / T_n`` added as a point when it lies inside the grid, and refined by
    bisection. The sets hold the true rate at all ``n`` with probability at
    least ``1 - alpha`` by Ville's inequality [EQ-MEAS-PLAN-112] (derived
    here).

    Args:
        model: ``"poisson"`` (counts) or ``"exponential"`` (waiting times).
        observations: The counts or the waiting times.
        grid: Strictly increasing positive rates, at least two.
        exposures: Exposures of the counts (Poisson only), or ``None``.
        alpha: Level in ``(0, 1)``.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        The interval ends at each ``n`` and their running intersection.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-112].

    """
    name = _model_name(model)
    level = _open_alpha(alpha)
    a, b = _gamma_prior(prior_shape, prior_rate)
    kind = _numerator_kind(numerator)
    if name == "poisson":
        events, times = _poisson_inputs(observations, exposures)
    else:
        if exposures is not None:
            raise ValueError("exposures apply to the Poisson model only")
        events, times = _exponential_inputs(observations)
    points = [_positive_rate(g, "grid point") for g in grid]
    if len(points) < 2 or any(y <= x for x, y in pairwise(points)):
        raise ValueError("grid must be strictly increasing with two points")
    nums, ks, ts = _log_numerator_core(events, times, a, b, kind)
    lows, highs, low_clip, high_clip = _confidence_arrays(nums, ks, ts, points, level)
    run_lo, run_hi, run_empty = _running(lows, highs)
    return RateConfidenceSequence(
        name,
        level,
        tuple(points),
        tuple(lows),
        tuple(highs),
        tuple(low_clip),
        tuple(high_clip),
        run_lo,
        run_hi,
        run_empty,
    )


@dataclass(frozen=True)
class RateStudy:
    """Seeded rejection study of a rate e-process.

    Args:
        model: ``"poisson"`` or ``"exponential"``.
        true_rate: Rate of the simulated readings.
        null_rate: Null rate boundary.
        alternative: The direction of the alternative.
        horizon: Readings per replication.
        replications: Number of simulated sequences.
        alpha: Level.
        seed: Seed of the generator.
        numerator: ``"plugin"`` or ``"mixture"``.
        rejection_rate: Share of sequences whose e-process reached
            ``1/alpha`` by the horizon (type I error when the true rate is
            in the null, power otherwise).
        rejection_mcse: Binomial standard error of ``rejection_rate``.
        mean_stop: Mean first crossing time over the crossing sequences, or
            ``nan``.
        two_sided_rejection_rate: The same rate for the two-sided process on
            the same draws.
        exact_rejection: The exact probability of
            :func:`poisson_exact_crossing` (retained paths), computed only
            when ``exact=True`` was requested, the readings are Poisson with
            unit exposures and the mixture numerator, and the horizon is at
            most 400; otherwise ``nan``.

    References:
        [EQ-MEAS-PLAN-113].

    """

    model: str
    true_rate: float
    null_rate: float
    alternative: str
    horizon: int
    replications: int
    alpha: float
    seed: int
    numerator: str
    rejection_rate: float
    rejection_mcse: float
    mean_stop: float
    two_sided_rejection_rate: float
    exact_rejection: float


@_equation("EQ-MEAS-PLAN-113")
def _poisson_draw(rng: random.Random, mean: float) -> int:
    """Draw a Poisson count by inversion of one uniform.

    Args:
        rng: Seeded generator.
        mean: Poisson mean, positive and at most 500.

    Returns:
        The smallest ``k`` whose cdf reaches the uniform draw.

    References:
        [EQ-MEAS-PLAN-113].

    """
    u = rng.random()
    pk = math.exp(-mean)
    cdf = pk
    k = 0
    while u > cdf and k < 100_000:
        k += 1
        pk *= mean / k
        cdf += pk
    return k


@_equation("EQ-MEAS-PLAN-113")
def _draw_record(
    rng: random.Random,
    model: str,
    rate: float,
    n: int,
    exposures: Sequence[float] | None,
) -> list[float]:
    """Draw one record of readings.

    Args:
        rng: Seeded generator.
        model: ``"poisson"`` or ``"exponential"``.
        rate: True rate.
        n: Number of readings.
        exposures: Poisson exposures, or ``None`` for ones.

    Returns:
        ``n`` counts or waiting times.

    References:
        [EQ-MEAS-PLAN-113].

    """
    if model == "exponential":
        return [rng.expovariate(rate) for _ in range(n)]
    scale = [1.0] * n if exposures is None else list(exposures)
    return [float(_poisson_draw(rng, rate * t)) for t in scale]


@_equation("EQ-MEAS-PLAN-113")
def _checked_replications(value: int) -> int:
    """Validate the number of replications.

    Args:
        value: Candidate count.

    Returns:
        The count.

    Raises:
        ValueError: If it is not an integer from 10 to 1000000.

    References:
        [EQ-MEAS-PLAN-113]. No mathematical equation is evaluated.

    """
    reps = _count(value, "replications", 10)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must be at most {_MAX_REPLICATIONS}")
    return reps


@_equation("EQ-MEAS-PLAN-113")
def _study_exposures(
    model: str, exposures: Sequence[float] | None, n: int, rate: float
) -> list[float] | None:
    """Validate the exposures of a study.

    Args:
        model: ``"poisson"`` or ``"exponential"``.
        exposures: Exposures of the Poisson counts, or ``None``.
        n: Horizon.
        rate: True rate.

    Returns:
        The validated exposures, or ``None``.

    Raises:
        ValueError: If they are given for the exponential model, have the
            wrong length or make a Poisson mean exceed 500.

    References:
        [EQ-MEAS-PLAN-113]. No mathematical equation is evaluated.

    """
    if exposures is None:
        if model == "poisson" and rate > _MAX_MEAN:
            raise ValueError(f"the Poisson mean must be at most {_MAX_MEAN}")
        return None
    if model != "poisson":
        raise ValueError("exposures apply to the Poisson model only")
    times = [_positive(t, "exposure") for t in exposures]
    if len(times) != n:
        raise ValueError("exposures must have one value per reading")
    if any(rate * t > _MAX_MEAN for t in times):
        raise ValueError(f"the Poisson mean must be at most {_MAX_MEAN}")
    return times


@_equation("EQ-MEAS-PLAN-110")
@_equation("EQ-MEAS-PLAN-113")
@_scientific_method(
    "uncertis.simulate_rate_study",
    operation="measurement.rate.sequential_test_simulation",
)
def simulate_rate_study(
    model: str,
    true_rate: float,
    null_rate: float,
    horizon: int,
    *,
    alternative: str = "greater",
    alpha: float = 0.05,
    replications: int = 1000,
    seed: int = 0,
    exposures: Sequence[float] | None = None,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
    exact: bool = False,
) -> RateStudy:
    """Simulate a rate e-process against a given true rate.

    Each replication draws ``horizon`` counts (Poisson, by inversion of one
    uniform each) or waiting times (``expovariate``) from
    ``random.Random(seed)`` and records whether the process and the two-sided
    process crossed ``1/alpha``. With ``true_rate`` in the null the rate
    estimates the type I error, which Ville's inequality bounds by ``alpha``
    [EQ-MEAS-PLAN-113].

    Args:
        model: ``"poisson"`` or ``"exponential"``.
        true_rate: Rate of the readings, positive.
        null_rate: Null rate boundary, positive.
        horizon: Readings per replication, at least two.
        alternative: ``"greater"``, ``"less"`` or ``"two-sided"``.
        alpha: Level in ``(0, 1)``.
        replications: Number of sequences, 10 to 1000000.
        seed: Seed of the generator.
        exposures: Exposure of each Poisson count, or ``None`` for ones.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.
        exact: Also compute ``exact_rejection`` by
            :func:`poisson_exact_crossing` with its default work limit
            (Poisson, unit exposures, mixture numerator, horizon at most 400
            only; otherwise it stays ``nan``). Off by default because the
            recursion can cost far more than the simulation.

    Returns:
        The rejection rate with its standard error and the comparator.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-113], [EQ-MEAS-PLAN-110].

    """
    exact_probability = exact
    name = _model_name(model)
    lam = _positive_rate(true_rate, "true_rate")
    null = _positive_rate(null_rate, "null_rate")
    n = _count(horizon, "horizon", 2)
    side = _alternative(alternative)
    level = _open_alpha(alpha)
    reps = _checked_replications(replications)
    a, b = _gamma_prior(prior_shape, prior_rate)
    kind = _numerator_kind(numerator)
    scale = _study_exposures(name, exposures, n, lam)
    threshold = math.log(1.0 / level)
    rng = seeded_generator(seed)
    stops: list[int | None] = []
    two_sided = 0
    for _ in range(reps):
        x = _draw_record(rng, name, lam, n, scale)
        if name == "poisson":
            events, times = _poisson_inputs(x, scale)
        else:
            events, times = _exponential_inputs(x)
        one = _log_e_core(events, times, null, side, a, b, kind)
        stops.append(next((k for k, v in enumerate(one, 1) if v >= threshold), None))
        both = _log_e_core(events, times, null, "two-sided", a, b, kind)
        two_sided += any(v >= threshold for v in both)
    rate, mcse, mean_stop, cmp_rate = _summary(stops, two_sided, reps)
    exact_value = math.nan
    if (
        exact_probability
        and name == "poisson"
        and scale is None
        and kind == "mixture"
        and n <= _MAX_HORIZON
    ):
        exact_value = poisson_exact_crossing(
            lam,
            null,
            n,
            alternative=side,
            alpha=level,
            prior_shape=a,
            prior_rate=b,
        ).crossing_probability
    return RateStudy(
        name,
        lam,
        null,
        side,
        n,
        reps,
        level,
        seed,
        kind,
        rate,
        mcse,
        mean_stop,
        cmp_rate,
        exact_value,
    )


@dataclass(frozen=True)
class RateCoverageStudy:
    """Seeded time-uniform coverage of a rate confidence sequence.

    Args:
        model: ``"poisson"`` or ``"exponential"``.
        true_rate: Rate of the simulated readings.
        horizon: Readings per replication.
        replications: Number of simulated sequences.
        alpha: One minus the nominal coverage.
        seed: Seed of the generator.
        numerator: ``"plugin"`` or ``"mixture"``.
        coverage: Share of sequences whose sets held ``true_rate`` at every
            ``n`` up to the horizon.
        coverage_mcse: Binomial standard error of ``coverage``.
        running_coverage: The same share for the running intersections.
        mean_width: Mean of ``upper - lower`` at the horizon over the
            sequences without an empty set whose set at the horizon reaches
            neither end of the grid.
        empty_sets: Number of sequences with an empty set at some ``n`` (a grid
            too narrow for the readings); they count as not covering.

    References:
        [EQ-MEAS-PLAN-113].

    """

    model: str
    true_rate: float
    horizon: int
    replications: int
    alpha: float
    seed: int
    numerator: str
    coverage: float
    coverage_mcse: float
    running_coverage: float
    mean_width: float
    empty_sets: int


@_equation("EQ-MEAS-PLAN-112")
@_equation("EQ-MEAS-PLAN-113")
@_scientific_method(
    "uncertis.simulate_rate_coverage",
    operation="measurement.rate.sequential_test_simulation",
)
def simulate_rate_coverage(
    model: str,
    true_rate: float,
    grid: Sequence[float],
    horizon: int,
    *,
    alpha: float = 0.05,
    replications: int = 500,
    seed: int = 0,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> RateCoverageStudy:
    """Simulate the time-uniform coverage of the confidence sequence.

    Each replication draws ``horizon`` unit-exposure counts or waiting times
    from ``random.Random(seed)`` and checks whether ``lower_n <= true_rate <=
    upper_n`` of :func:`rate_confidence_sequence` for every ``n``. A clipped
    end counts as covering only if the true rate lies inside the grid
    [EQ-MEAS-PLAN-113].

    Args:
        model: ``"poisson"`` or ``"exponential"``.
        true_rate: Rate of the readings, positive.
        grid: Strictly increasing rates to invert, at least two.
        horizon: Readings per replication, at least two.
        alpha: Level in ``(0, 1)``.
        replications: Number of sequences, 10 to 1000000.
        seed: Seed of the generator.
        prior_shape: Gamma prior shape ``a``, positive.
        prior_rate: Gamma prior rate ``b``, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        The coverage with its standard error.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-113], [EQ-MEAS-PLAN-112].

    """
    name = _model_name(model)
    lam = _positive_rate(true_rate, "true_rate")
    n = _count(horizon, "horizon", 2)
    level = _open_alpha(alpha)
    reps = _checked_replications(replications)
    kind = _numerator_kind(numerator)
    rng = seeded_generator(seed)
    scale = _study_exposures(name, None, n, lam)
    held = 0
    held_running = 0
    widths: list[float] = []
    empty = 0
    for _ in range(reps):
        x = _draw_record(rng, name, lam, n, scale)
        seq = rate_confidence_sequence(
            name,
            x,
            grid,
            alpha=level,
            prior_shape=prior_shape,
            prior_rate=prior_rate,
            numerator=kind,
        )
        ok = all(lo <= lam <= hi for lo, hi in zip(seq.lower, seq.upper, strict=True))
        held += ok
        held_running += all(
            lo <= lam <= hi
            for lo, hi in zip(seq.running_lower, seq.running_upper, strict=True)
        )
        if any(math.isnan(v) for v in seq.lower):
            empty += 1
        elif not (seq.lower_clipped[-1] or seq.upper_clipped[-1]):
            widths.append(seq.upper[-1] - seq.lower[-1])
    cover = held / reps
    return RateCoverageStudy(
        name,
        lam,
        n,
        reps,
        level,
        seed,
        kind,
        cover,
        math.sqrt(cover * (1.0 - cover) / reps),
        held_running / reps,
        math.fsum(widths) / len(widths) if widths else math.nan,
        empty,
    )
