r"""Universal-inference e-processes for a gamma rate and a negative binomial mean.

:mod:`uncertis.measurement.design.universal_inference.rates` builds the running
likelihood-ratio e-process of universal inference (classical, not read) for a
Poisson rate and an exponential rate. This module builds the same
construction for two further one-parameter families with a known nuisance
parameter, each with a simple null and the two one-sided nulls. Everything
below is derived here; nothing was taken from a source, and the construction
itself is classical and was not read.

**A gamma rate with known shape** [EQ-MEAS-PLAN-120]. A reading ``x_i > 0``
has density ``lambda^k x^(k-1) exp(-lambda x) / Gamma(k)`` with a known shape
``k > 0``. The factor ``x^(k-1) / Gamma(k)`` does not depend on ``lambda`` and
cancels between numerator and denominator, leaving the kernel ``lambda^k
exp(-lambda x)``. This is the kernel ``lambda^(k_i) exp(-lambda t_i)`` of the
Poisson and exponential module with ``(k_i, t_i) = (k, x_i)`` (the
exponential reading is the case ``k = 1``). The kernel code of that module
uses the event count only in real arithmetic (products, quotients, sums,
``lgamma(a + K_n)`` and ``x log y``) and never as an index or a factorial, so
its numerator routine is called unchanged with the real count ``k`` per
reading; the denominator is coded here in a form that cannot overflow.
With ``K_n = k n`` and ``T_n = sum x_i`` the log e-value is

``log E_n = A_n - (K_n log q - q T_n)``,

with ``q = lambda_0`` (simple null), ``min(K_n / T_n, lambda_0)`` (null
``lambda <= lambda_0``, alternative ``"greater"``) or ``max(K_n / T_n,
lambda_0)`` (null ``lambda >= lambda_0``, alternative ``"less"``). The
numerator is the plug-in product ``A_n = sum_i [k log l_(i-1) - l_(i-1)
x_i]`` with ``l_j = (a + k j) / (b + T_j)``, the mean of the Gamma(``a``,
``b``) posterior of the rate (conjugate prior), or the Gamma mixture ``A_n =
a log b + log Gamma(a + K_n) - log Gamma(a) - (a + K_n) log(b + T_n)``. The
mixture is the log of the product of the posterior predictive densities
``x^(k-1) / Gamma(k) * b'^(a') Gamma(a' + k) / Gamma(a') / (b' + x)^(a' + k)``
(``a' = a + k (i - 1)``, ``b' = b + T_(i-1)``) with the factor ``x^(k-1) /
Gamma(k)`` removed.

**A negative binomial mean with known size** [EQ-MEAS-PLAN-121]. A reading
``x_i`` in ``0, 1, 2, ...`` is the number of failures before the ``r``-th
success, with success probability ``p`` and a known real size ``r > 0``: ``P(X
= x) = Gamma(x + r) / (x! Gamma(r)) p^r (1 - p)^x`` and mean ``mu = r (1 - p)
/ p``. The combinatorial factor does not depend on ``p`` and cancels, leaving
the kernel ``p^r (1 - p)^x``, which is the Bernoulli kernel with ``r`` successes
and ``x`` failures per reading. The mean ``mu`` is a decreasing function of
``p``, so the null ``mu <= mu_0`` (alternative ``"greater"``) is ``p >= p_0``
with ``p_0 = r / (r + mu_0)``. With ``S_n = sum x_i`` the kernel is ``p^(r n)
(1 - p)^(S_n)``, maximised over all ``p`` at ``r n / (r n + S_n)``, so the
maximiser over the null is ``q = p_0`` (simple null), ``max(r n / (r n +
S_n), p_0)`` (null ``mu <= mu_0``) or ``min(r n / (r n + S_n), p_0)`` (null
``mu >= mu_0``), and

``log E_n = A_n - (r n log q + S_n log(1 - q))``.

The numerator is the plug-in product ``A_n = sum_i [r log p_(i-1) + x_i log(1
- p_(i-1))]`` with ``p_j = (a + r j) / (a + b + r j + S_j)``, the mean of the
Beta(``a``, ``b``) posterior of the success probability, or the Beta mixture
``A_n = log B(a + r n, b + S_n) - log B(a, b)``, the log of the product of the
beta negative binomial predictive laws with the combinatorial factor removed.

**Validity.** Both numerators are products of predictable conditional laws
and the maximised null kernel is at least the kernel at the true parameter of
the null, so ``E_n`` is bounded by a nonnegative martingale with mean one and
Ville's inequality bounds ``P(E_n >= 1/alpha for some n)`` by ``alpha`` for
every parameter of the null. The tests do not prove the bound: they check it
by simulation at the boundary of the null, and they check by quadrature or
enumeration that each numerator is a probability law (the product of its
conditional laws has total mass one) and that the e-value has expectation one
under the simple null and at most one under a one-sided null for short paths.

**Studies** [EQ-MEAS-PLAN-122]. :func:`simulate_gamma_nb_study` draws readings
from ``random.Random(seed)`` and reports the crossing rate with its binomial
standard error and the distribution of the first crossing time.

What each test checks is listed in the docstring of the test module
``tests/test_design_universal_inference_gamma_nb.py``: direct products of
densities and probabilities, the equalities with the exponential module (shape
1), the exponential module on split readings (integer shape, mixture
numerator, at the ends of the blocks) and the Bernoulli module (size 1,
mixture numerator, at the ends of the blocks), a grid over the null for the
maximiser, enumeration and quadrature for expectations, seeded simulation for
type I error and power, and the refusals.

Not provided: an exact crossing recursion (the negative binomial mixture
process depends only on ``(n, S_n)``, but no recursion is coded), a
confidence sequence by inversion, an unknown shape or size, and any bound
beyond Ville's inequality.

References:
    [EQ-MEAS-PLAN-120], [EQ-MEAS-PLAN-121], [EQ-MEAS-PLAN-122],
    [EQ-MEAS-PLAN-110], [EQ-MEAS-PLAN-091].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.design.power.sample_size import _positive
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha
from uncertis.measurement.design.universal_inference.one_sided import (
    UniversalProcess,
    _alternative,
    _process,
    _xlogy,
)
from uncertis.measurement.design.universal_inference.rates import (
    _exponential_inputs,
    _log_numerator_core,
    _numerator_kind,
    _poisson_inputs,
)

__all__ = [
    "GammaNbStudy",
    "gamma_rate_e_process",
    "gamma_rate_log_e_process",
    "gamma_rate_log_numerator",
    "negative_binomial_e_process",
    "negative_binomial_log_e_process",
    "negative_binomial_log_numerator",
    "simulate_gamma_nb_study",
]

_MODELS = ("gamma", "negative-binomial")
_MAX_REPLICATIONS = 1_000_000
_MAX_MEAN = 500.0
_MAX_DRAW = 1_000_000
_MAX_MIXTURE_MASS = 1.0e8
_MIN_SIZE = 0.01
_DEFAULT_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)


@_equation("EQ-MEAS-PLAN-122")
def _model_name(value: str) -> str:
    """Validate the model name.

    Args:
        value: Candidate name.

    Returns:
        The name.

    Raises:
        ValueError: If it is not ``"gamma"`` or ``"negative-binomial"``.

    References:
        [EQ-MEAS-PLAN-122]. No mathematical equation is evaluated.

    """
    if value not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}")
    return value


@_equation("EQ-MEAS-PLAN-120")
def _gamma_inputs(waits: Sequence[float], shape: float) -> tuple[list[float], float]:
    """Validate gamma readings and the known shape.

    Args:
        waits: Positive readings, at least one.
        shape: Known shape ``k``, positive.

    Returns:
        The readings and the shape.

    Raises:
        ValueError: If there are no readings, one is not positive and finite,
            the shape is not positive and finite, or the shape times the
            number of readings overflows.

    References:
        [EQ-MEAS-PLAN-120]. No mathematical equation is evaluated.

    """
    times = _exponential_inputs(waits)[1]
    k = _positive(shape, "shape")
    if not math.isfinite(k * len(times)):
        raise ValueError("shape times the number of readings must be finite")
    return times, k


@_equation("EQ-MEAS-PLAN-121")
def _nb_inputs(counts: Sequence[float], size: float) -> tuple[list[int], float]:
    """Validate negative binomial counts and the known size.

    Args:
        counts: Non-negative integer counts, at least one.
        size: Known size ``r``, positive.

    Returns:
        The counts and the size.

    Raises:
        ValueError: If there are no counts, one is not a non-negative integer,
            or the size is not positive and finite.

    References:
        [EQ-MEAS-PLAN-121]. No mathematical equation is evaluated.

    """
    events = _poisson_inputs(counts, None)[0]
    return events, _positive(size, "size")


@_equation("EQ-MEAS-PLAN-120")
def _gamma_numerator(
    times: Sequence[float], shape: float, a: float, b: float, kind: str
) -> list[float]:
    """Return ``A_n`` of the gamma process through the kernel code path.

    Args:
        times: Validated readings.
        shape: Known shape ``k``.
        a: Gamma prior shape.
        b: Gamma prior rate.
        kind: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``A_1, ..., A_n``.

    References:
        [EQ-MEAS-PLAN-120].

    """
    return _log_numerator_core(_shape_counts(shape, len(times)), times, a, b, kind)[0]


@_equation("EQ-MEAS-PLAN-120")
def _shape_counts(shape: float, n: int) -> Sequence[int]:
    """Return the shape repeated as the event count of each reading.

    The kernel code uses the count only in real arithmetic (products,
    quotients, sums, ``lgamma`` of a sum and ``x log y``) and never as an
    index, so a real count is passed under the integer annotation.

    Args:
        shape: Known shape ``k``.
        n: Number of readings.

    Returns:
        ``n`` copies of ``k``.

    References:
        [EQ-MEAS-PLAN-120]. No mathematical equation is evaluated.

    """
    return cast("Sequence[int]", [shape] * n)


@_equation("EQ-MEAS-PLAN-120")
def _gamma_log_null_max(
    k_total: float, t_total: float, null: float, side: str
) -> float:
    """Return the log of the gamma kernel maximised over the null.

    Args:
        k_total: ``K_n = k n``.
        t_total: ``T_n``, positive.
        null: Null rate boundary.
        side: The direction of the alternative.

    Returns:
        ``K log q - q T`` at ``q = lambda_0`` (two-sided), ``min(K / T,
        lambda_0)`` (``"greater"``) or ``max(K / T, lambda_0)`` (``"less"``).
        When ``K / T`` exceeds ``lambda_0`` for ``"less"`` the value is
        written as ``K (log K - log T) - K`` so that a ``T`` near the
        smallest float does not overflow ``K / T``.

    References:
        [EQ-MEAS-PLAN-120].

    """
    ratio = k_total / t_total
    if side == "less" and ratio > null:
        return k_total * (math.log(k_total) - math.log(t_total)) - k_total
    q = min(ratio, null) if side == "greater" else null
    return _xlogy(k_total, q) - q * t_total


@_equation("EQ-MEAS-PLAN-120")
@_scientific_method(
    "uncertis.gamma_rate_log_numerator", operation="stats.inference.e_process_numerator"
)
def gamma_rate_log_numerator(
    waiting_times: Sequence[float],
    *,
    shape: float,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return the log predictable numerator of the gamma-rate e-process.

    The value is the log of the product of predictable conditional densities
    up to the factor ``prod_i x_i^(k-1) / Gamma(k)``, which the denominator
    shares: ``sum_i [k log l_(i-1) - l_(i-1) x_i]`` with ``l_j = (a + k j) /
    (b + T_j)`` (``"plugin"``) or ``a log b + log Gamma(a + k n) - log
    Gamma(a) - (a + k n) log(b + T_n)`` (``"mixture"``) [EQ-MEAS-PLAN-120].

    Args:
        waiting_times: Positive readings, at least one.
        shape: Known gamma shape ``k``, positive.
        prior_shape: Gamma prior shape ``a`` of the rate, positive.
        prior_rate: Gamma prior rate ``b`` of the rate, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``A_1, ..., A_n``.

    Raises:
        ValueError: If an argument is outside its domain, or if the shape
            times the number of readings overflows or a log e-value is not
            finite.

    References:
        [EQ-MEAS-PLAN-120].

    """
    times, k = _gamma_inputs(waiting_times, shape)
    a = _positive(prior_shape, "prior_shape")
    b = _positive(prior_rate, "prior_rate")
    return tuple(_gamma_numerator(times, k, a, b, _numerator_kind(numerator)))


@_equation("EQ-MEAS-PLAN-120")
@_scientific_method(
    "uncertis.gamma_rate_log_e_process", operation="stats.inference.e_value"
)
def gamma_rate_log_e_process(
    waiting_times: Sequence[float],
    null_rate: float,
    *,
    shape: float,
    alternative: str = "two-sided",
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return ``log E_n`` of the gamma-rate universal-inference e-process.

    ``log E_n = A_n - (k n log q - q T_n)`` with ``T_n`` the sum of the
    readings and ``q = lambda_0`` (``"two-sided"``), ``min(k n / T_n,
    lambda_0)`` (``"greater"``, null ``lambda <= lambda_0``) or ``max(k n /
    T_n, lambda_0)`` (``"less"``, null ``lambda >= lambda_0``)
    [EQ-MEAS-PLAN-120] (derived here). The numerator is the numerator routine
    of :func:`uncertis.measurement.design.poisson_log_e_process` with the real event
    count ``k`` per reading, so shape 1 gives the exponential process; the
    denominator is the same kernel maximised over the null, written in log
    form where ``k n / T_n`` would overflow.

    Args:
        waiting_times: Positive readings, at least one.
        null_rate: Null rate boundary, positive.
        shape: Known gamma shape ``k``, positive.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        prior_shape: Gamma prior shape ``a`` of the rate, positive.
        prior_rate: Gamma prior rate ``b`` of the rate, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``log E_1, ..., log E_n``.

    Raises:
        ValueError: If an argument is outside its domain, or if the shape
            times the number of readings overflows or a log e-value is not
            finite.

    References:
        [EQ-MEAS-PLAN-120].

    """
    times, k = _gamma_inputs(waiting_times, shape)
    a = _positive(prior_shape, "prior_shape")
    b = _positive(prior_rate, "prior_rate")
    null = _positive(null_rate, "null_rate")
    side = _alternative(alternative)
    nums, totals_k, totals_t = _log_numerator_core(
        _shape_counts(k, len(times)), times, a, b, _numerator_kind(numerator)
    )
    return _finite_logs(
        [
            a_n - _gamma_log_null_max(float(kn), tn, null, side)
            for a_n, kn, tn in zip(nums, totals_k, totals_t, strict=True)
        ]
    )


@_equation("EQ-MEAS-PLAN-120")
@_scientific_method(
    "uncertis.gamma_rate_e_process", operation="stats.inference.e_process_test"
)
def gamma_rate_e_process(
    waiting_times: Sequence[float],
    *,
    shape: float,
    null_rate: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    prior_shape: float = 1.0,
    prior_rate: float = 1.0,
    numerator: str = "plugin",
) -> UniversalProcess:
    """Return the gamma-rate e-process, its stopping index and p-value.

    Args:
        waiting_times: Positive readings, at least one.
        shape: Known gamma shape ``k``, positive.
        null_rate: Null rate boundary, positive.
        alternative: ``"two-sided"``, ``"greater"`` (null ``lambda <=
            lambda_0``) or ``"less"`` (null ``lambda >= lambda_0``).
        alpha: Level in ``(0, 1)``.
        prior_shape: Gamma prior shape ``a`` of the rate, positive.
        prior_rate: Gamma prior rate ``b`` of the rate, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        The log e-values, the stopping index and the anytime p-value.

    Raises:
        ValueError: If an argument is outside its domain, or if the shape
            times the number of readings overflows or a log e-value is not
            finite.

    References:
        [EQ-MEAS-PLAN-120].

    """
    level = _open_alpha(alpha)
    side = _alternative(alternative)
    logs = gamma_rate_log_e_process(
        waiting_times,
        null_rate,
        shape=shape,
        alternative=side,
        prior_shape=prior_shape,
        prior_rate=prior_rate,
        numerator=numerator,
    )
    return _process(logs, null_rate, side, level)


@_equation("EQ-MEAS-PLAN-120")
@_equation("EQ-MEAS-PLAN-121")
def _finite_logs(values: Sequence[float]) -> tuple[float, ...]:
    """Return the log e-values after checking that they are finite.

    Args:
        values: ``log E_n`` for each ``n``.

    Returns:
        The values as a tuple.

    Raises:
        ValueError: If a value is NaN or infinite (inputs too extreme).

    References:
        [EQ-MEAS-PLAN-120], [EQ-MEAS-PLAN-121]. No mathematical equation is
        evaluated.

    """
    if not all(math.isfinite(v) for v in values):
        raise ValueError("the log e-value is not finite for these inputs")
    return tuple(values)


@_equation("EQ-MEAS-PLAN-121")
def _log_beta(x: float, y: float) -> float:
    """Return the log Beta function.

    Args:
        x: First argument, positive.
        y: Second argument, positive.

    Returns:
        ``log Gamma(x) + log Gamma(y) - log Gamma(x + y)``.

    References:
        [EQ-MEAS-PLAN-121].

    """
    return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)


@_equation("EQ-MEAS-PLAN-121")
def _nb_numerator(
    counts: Sequence[int], size: float, a: float, b: float, kind: str
) -> tuple[list[float], list[int]]:
    """Return ``A_n`` of the negative binomial process and the running sums.

    Args:
        counts: Validated counts.
        size: Known size ``r``.
        a: Beta prior parameter of the success probability (successes).
        b: Beta prior parameter of the success probability (failures).
        kind: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``A_n`` for each ``n`` and the running sums ``S_n``.

    References:
        [EQ-MEAS-PLAN-121].

    """
    if kind == "mixture" and size * len(counts) > _MAX_MIXTURE_MASS:
        raise ValueError(
            "the mixture numerator needs size times readings of at most "
            f"{_MAX_MIXTURE_MASS:g} (lgamma cancels); use the plug-in numerator"
        )
    out: list[float] = []
    sums: list[int] = []
    acc = 0.0
    total = 0
    log_prior = _log_beta(a, b)
    for i, x in enumerate(counts):
        if kind == "plugin":
            successes = a + size * i
            failures = b + total
            # log(s / w) = -log1p(f / s) and log(f / w) = -log1p(s / f) are
            # accurate for any ratio of the two Beta parameters
            acc -= size * math.log1p(failures / successes)
            acc -= x * math.log1p(successes / failures)
        total += x
        if kind == "mixture":
            acc = _log_beta(a + size * (i + 1), b + total) - log_prior
        out.append(acc)
        sums.append(total)
    return out, sums


@_equation("EQ-MEAS-PLAN-121")
def _nb_prior(a: float, b: float) -> tuple[float, float]:
    """Validate the Beta prior of the success probability.

    Args:
        a: Prior parameter for successes, positive.
        b: Prior parameter for failures, positive.

    Returns:
        The pair as floats.

    Raises:
        ValueError: If a parameter is not positive.

    References:
        [EQ-MEAS-PLAN-121]. No mathematical equation is evaluated.

    """
    return _positive(a, "prior_a"), _positive(b, "prior_b")


@_equation("EQ-MEAS-PLAN-121")
def _nb_log_null_max(
    n: int, total: int, size: float, mu0: float, alternative: str
) -> float:
    """Return the log of the kernel maximised over the null.

    The kernel ``r n log q + S_n log(1 - q)`` is evaluated from the mean
    ``m`` of the maximiser through ``log q = -log1p(m / r)`` and ``log(1 - q)
    = log m - log r - log1p(m / r)``, so a very large size stays finite.

    Args:
        n: Number of readings.
        total: Running sum ``S_n``.
        size: Known size ``r``.
        mu0: Null mean boundary.
        alternative: The direction of the alternative.

    Returns:
        The kernel at the mean ``mu_0`` (two-sided), ``min(S_n / n, mu_0)``
        (``"greater"``, null mean at most ``mu_0``) or ``max(S_n / n,
        mu_0)`` (``"less"``); ``q = r / (r + m)`` is ``max(r n / (r n +
        S_n), p_0)`` or ``min(...)`` in the success probability.

    References:
        [EQ-MEAS-PLAN-121].

    """
    m = mu0
    if alternative == "greater":
        m = min(total / n, mu0)
    elif alternative == "less":
        m = max(total / n, mu0)
    shift = math.log1p(m / size)
    out = -size * n * shift
    if total:
        out += total * (math.log(m) - math.log(size) - shift)
    return out


@_equation("EQ-MEAS-PLAN-121")
@_scientific_method(
    "uncertis.negative_binomial_log_numerator",
    operation="stats.inference.e_process_numerator",
)
def negative_binomial_log_numerator(
    counts: Sequence[float],
    *,
    size: float,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return the log predictable numerator of the negative binomial process.

    The value is the log of the product of predictable conditional laws up to
    the factor ``prod_i Gamma(x_i + r) / (x_i! Gamma(r))``, which the
    denominator shares: ``sum_i [r log p_(i-1) + x_i log(1 - p_(i-1))]`` with
    ``p_j = (a + r j) / (a + b + r j + S_j)`` (``"plugin"``) or ``log B(a + r
    n, b + S_n) - log B(a, b)`` (``"mixture"``) [EQ-MEAS-PLAN-121].

    Args:
        counts: Non-negative integer counts, at least one.
        size: Known size ``r``, positive.
        prior_a: Beta prior parameter of the success probability for
            successes, positive.
        prior_b: Beta prior parameter for failures, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``A_1, ..., A_n``.

    Raises:
        ValueError: If an argument is outside its domain, or if the mixture
            numerator is asked for with size times the number of readings
            above 1e8 (the ``lgamma`` differences cancel; use the plug-in).

    References:
        [EQ-MEAS-PLAN-121].

    """
    events, r = _nb_inputs(counts, size)
    a, b = _nb_prior(prior_a, prior_b)
    return tuple(_nb_numerator(events, r, a, b, _numerator_kind(numerator))[0])


@_equation("EQ-MEAS-PLAN-121")
@_scientific_method(
    "uncertis.negative_binomial_log_e_process",
    operation="stats.inference.log_e_process",
)
def negative_binomial_log_e_process(
    counts: Sequence[float],
    null_mean: float,
    *,
    size: float,
    alternative: str = "two-sided",
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    numerator: str = "plugin",
) -> tuple[float, ...]:
    """Return ``log E_n`` of the negative binomial e-process.

    ``log E_n = A_n - (r n log q + S_n log(1 - q))`` with ``q = p_0 = r / (r +
    mu_0)`` (``"two-sided"``), ``max(r n / (r n + S_n), p_0)`` (``"greater"``,
    null ``mu <= mu_0``) or ``min(r n / (r n + S_n), p_0)`` (``"less"``, null
    ``mu >= mu_0``) [EQ-MEAS-PLAN-121] (derived here).

    Args:
        counts: Non-negative integer counts, at least one.
        null_mean: Null mean boundary ``mu_0``, positive.
        size: Known size ``r``, positive.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        prior_a: Beta prior parameter of the success probability for
            successes, positive.
        prior_b: Beta prior parameter for failures, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``log E_1, ..., log E_n``.

    Raises:
        ValueError: If an argument is outside its domain, or if the mixture
            numerator is asked for with size times the number of readings
            above 1e8 (the ``lgamma`` differences cancel; use the plug-in).

    References:
        [EQ-MEAS-PLAN-121].

    """
    events, r = _nb_inputs(counts, size)
    a, b = _nb_prior(prior_a, prior_b)
    mu0 = _positive(null_mean, "null_mean")
    side = _alternative(alternative)
    nums, sums = _nb_numerator(events, r, a, b, _numerator_kind(numerator))
    return _finite_logs(
        [
            a_n - _nb_log_null_max(n, s, r, mu0, side)
            for n, (a_n, s) in enumerate(zip(nums, sums, strict=True), start=1)
        ]
    )


@_equation("EQ-MEAS-PLAN-121")
@_scientific_method(
    "uncertis.negative_binomial_e_process", operation="stats.inference.e_process_test"
)
def negative_binomial_e_process(
    counts: Sequence[float],
    *,
    size: float,
    null_mean: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    numerator: str = "plugin",
) -> UniversalProcess:
    """Return the negative binomial e-process, its stopping index and p-value.

    Args:
        counts: Non-negative integer counts, at least one.
        size: Known size ``r``, positive.
        null_mean: Null mean boundary ``mu_0``, positive.
        alternative: ``"two-sided"``, ``"greater"`` (null ``mu <= mu_0``) or
            ``"less"`` (null ``mu >= mu_0``).
        alpha: Level in ``(0, 1)``.
        prior_a: Beta prior parameter of the success probability for
            successes, positive.
        prior_b: Beta prior parameter for failures, positive.
        numerator: ``"plugin"`` or ``"mixture"``.

    Returns:
        The log e-values, the stopping index and the anytime p-value.

    Raises:
        ValueError: If an argument is outside its domain, or if the mixture
            numerator is asked for with size times the number of readings
            above 1e8 (the ``lgamma`` differences cancel; use the plug-in).

    References:
        [EQ-MEAS-PLAN-121].

    """
    level = _open_alpha(alpha)
    side = _alternative(alternative)
    logs = negative_binomial_log_e_process(
        counts,
        null_mean,
        size=size,
        alternative=side,
        prior_a=prior_a,
        prior_b=prior_b,
        numerator=numerator,
    )
    return _process(logs, null_mean, side, level)


@dataclass(frozen=True)
class GammaNbStudy:
    """Seeded rejection study of a gamma-rate or negative binomial e-process.

    Args:
        model: ``"gamma"`` or ``"negative-binomial"``.
        known: The known shape ``k`` or size ``r``.
        true_value: True rate (gamma) or mean (negative binomial).
        null_value: Null rate or mean boundary.
        alternative: The direction of the alternative.
        horizon: Readings per replication.
        replications: Number of simulated sequences.
        alpha: Level.
        seed: Seed of the generator.
        numerator: ``"plugin"`` or ``"mixture"``.
        rejection_rate: Share of sequences whose e-process reached
            ``1/alpha`` by the horizon (type I error when the true value is
            in the null, power otherwise).
        rejection_mcse: Binomial standard error of ``rejection_rate``.
        mean_stop: Mean first crossing time over the crossing sequences, or
            ``nan``.
        checkpoints: Reading counts at which the cumulative share is given.
        cumulative_rejection: Share of all sequences that crossed ``1/alpha``
            at or before each checkpoint.
        levels: Shares of all sequences for which a stopping time is given.
        stop_quantiles: For each level, the smallest ``n`` by which that
            share of all sequences had crossed, or ``nan`` when fewer than
            that share crossed by the horizon.

    References:
        [EQ-MEAS-PLAN-122].

    """

    model: str
    known: float
    true_value: float
    null_value: float
    alternative: str
    horizon: int
    replications: int
    alpha: float
    seed: int
    numerator: str
    rejection_rate: float
    rejection_mcse: float
    mean_stop: float
    checkpoints: tuple[int, ...]
    cumulative_rejection: tuple[float, ...]
    levels: tuple[float, ...]
    stop_quantiles: tuple[float, ...]


@_equation("EQ-MEAS-PLAN-122")
def _checked_replications(value: int) -> int:
    """Validate the number of replications.

    Args:
        value: Candidate count.

    Returns:
        The count.

    Raises:
        ValueError: If it is not an integer from 10 to 1000000.

    References:
        [EQ-MEAS-PLAN-122]. No mathematical equation is evaluated.

    """
    reps = _count(value, "replications", 10)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must be at most {_MAX_REPLICATIONS}")
    return reps


@_equation("EQ-MEAS-PLAN-122")
def _checked_levels(levels: Sequence[float]) -> tuple[float, ...]:
    """Validate the shares for which stopping times are reported.

    Args:
        levels: Shares in ``(0, 1]``, increasing.

    Returns:
        The shares.

    Raises:
        ValueError: If one is outside ``(0, 1]`` or they do not increase.

    References:
        [EQ-MEAS-PLAN-122]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(v, name="level") for v in levels)
    if any(not 0.0 < v <= 1.0 for v in out):
        raise ValueError("levels must lie in (0, 1]")
    if any(y <= x for x, y in zip(out, out[1:], strict=False)):
        raise ValueError("levels must be strictly increasing")
    return out


@_equation("EQ-MEAS-PLAN-122")
def _checked_checkpoints(
    checkpoints: Sequence[int] | None, horizon: int
) -> tuple[int, ...]:
    """Validate the reading counts of the cumulative table.

    Args:
        checkpoints: Strictly increasing counts in ``1..horizon``, or
            ``None`` for eighths of the horizon.
        horizon: Readings per replication.

    Returns:
        The checkpoints.

    Raises:
        ValueError: If a count is outside ``1..horizon`` or they do not
            increase.

    References:
        [EQ-MEAS-PLAN-122]. No mathematical equation is evaluated.

    """
    if checkpoints is None:
        return tuple(sorted({max(1, horizon * j // 8) for j in range(1, 9)}))
    out = tuple(_count(c, "checkpoint", 1) for c in checkpoints)
    if any(c > horizon for c in out):
        raise ValueError("checkpoints must not exceed the horizon")
    if any(y <= x for x, y in zip(out, out[1:], strict=False)):
        raise ValueError("checkpoints must be strictly increasing")
    return out


@_equation("EQ-MEAS-PLAN-122")
def _nb_draw(rng: random.Random, size: float, q: float, log_p0: float) -> int:
    """Draw a negative binomial count by inversion of one uniform.

    The loop stops once the geometric bound on the remaining mass cannot move
    the cdf any more.

    Args:
        rng: Seeded generator.
        size: Size ``r``.
        q: Failure probability ``1 - p = mu / (r + mu)``, formed from the mean
            so that a huge size keeps its accuracy.
        log_p0: ``r log p = -r log1p(mu / r)``, at least ``-500`` (the mean
            is at most 500).

    Returns:
        The smallest ``x`` whose cdf reaches the uniform draw.

    Raises:
        RuntimeError: If the probabilities do not add up to one (the cdf
            stalls below one) or the draw exceeds 1000000.

    References:
        [EQ-MEAS-PLAN-122].

    """
    u = rng.random()
    pk = math.exp(log_p0)
    cdf = pk
    x = 0
    while u > cdf:
        ratio = (x + size) / (x + 1.0) * q
        bound = max(ratio, q)
        if ratio < 1.0 and cdf + pk * bound / (1.0 - bound) == cdf:
            if cdf < 1.0 - 1e-9:
                raise RuntimeError("negative binomial probabilities lose mass")
            break
        if x >= _MAX_DRAW:
            raise RuntimeError("negative binomial draw exceeded the step cap")
        pk *= ratio
        x += 1
        cdf += pk
    return x


@_equation("EQ-MEAS-PLAN-122")
def _study_parameters(
    name: str, known: float, truth: float, null: float
) -> tuple[float, float, float]:
    """Validate the known parameter, the true value and the null value.

    Args:
        name: ``"gamma"`` or ``"negative-binomial"``.
        known: Known shape or size.
        truth: True rate or mean.
        null: Null rate or mean boundary.

    Returns:
        The three values as floats.

    Raises:
        ValueError: If one is not positive, or the true negative binomial
            mean exceeds 500 (so that ``p^r >= exp(-500)`` does not
            underflow) or the negative binomial size is below 0.01 (the
            draw would exceed the step cap with non-negligible probability).

    References:
        [EQ-MEAS-PLAN-122]. No mathematical equation is evaluated.

    """
    k = _positive(known, "known")
    lam = _positive(truth, "true_value")
    null_value = _positive(null, "null_value")
    if name == "negative-binomial":
        if lam > _MAX_MEAN:
            raise ValueError(f"the negative binomial mean must be at most {_MAX_MEAN}")
        if k < _MIN_SIZE:
            raise ValueError(f"the negative binomial size must be at least {_MIN_SIZE}")
    return k, lam, null_value


@_equation("EQ-MEAS-PLAN-120")
@_equation("EQ-MEAS-PLAN-121")
def _record_log_e(
    name: str,
    x: Sequence[float],
    known: float,
    null: float,
    side: str,
    prior: tuple[float, float],
    kind: str,
) -> tuple[float, ...]:
    """Return ``log E_n`` of one simulated record.

    Args:
        name: ``"gamma"`` or ``"negative-binomial"``.
        x: The readings.
        known: Known shape or size.
        null: Null rate or mean boundary.
        side: The direction of the alternative.
        prior: The two prior parameters.
        kind: ``"plugin"`` or ``"mixture"``.

    Returns:
        ``log E_1, ..., log E_n``.

    References:
        [EQ-MEAS-PLAN-120], [EQ-MEAS-PLAN-121].

    """
    if name == "gamma":
        return gamma_rate_log_e_process(
            x,
            null,
            shape=known,
            alternative=side,
            prior_shape=prior[0],
            prior_rate=prior[1],
            numerator=kind,
        )
    return negative_binomial_log_e_process(
        x,
        null,
        size=known,
        alternative=side,
        prior_a=prior[0],
        prior_b=prior[1],
        numerator=kind,
    )


@_equation("EQ-MEAS-PLAN-122")
def _stop_table(
    stops: Sequence[int | None],
    checkpoints: Sequence[int],
    levels: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the cumulative crossing shares and the stopping-time quantiles.

    Args:
        stops: First crossing of each replication, or ``None``.
        checkpoints: Reading counts of the cumulative table.
        levels: Shares of all replications.

    Returns:
        The cumulative share at each checkpoint and, for each level, the
        smallest ``n`` by which that share had crossed (``nan`` if none).

    References:
        [EQ-MEAS-PLAN-122].

    """
    reps = len(stops)
    hits = sorted(s for s in stops if s is not None)
    cumulative = tuple(sum(1 for s in hits if s <= c) / reps for c in checkpoints)
    quantiles: list[float] = []
    for level in levels:
        need = math.ceil(level * reps - 1e-9)
        quantiles.append(float(hits[need - 1]) if need <= len(hits) else math.nan)
    return cumulative, tuple(quantiles)


@_equation("EQ-MEAS-PLAN-120")
@_equation("EQ-MEAS-PLAN-121")
@_equation("EQ-MEAS-PLAN-122")
@_scientific_method(
    "uncertis.simulate_gamma_nb_study", operation="stats.inference.e_process_simulation"
)
def simulate_gamma_nb_study(
    model: str,
    known: float,
    true_value: float,
    null_value: float,
    horizon: int,
    *,
    alternative: str = "greater",
    alpha: float = 0.05,
    replications: int = 1000,
    seed: int = 0,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    numerator: str = "plugin",
    checkpoints: Sequence[int] | None = None,
    levels: Sequence[float] = _DEFAULT_LEVELS,
) -> GammaNbStudy:
    """Simulate a gamma-rate or negative binomial e-process.

    Each replication draws ``horizon`` readings from ``random.Random(seed)``
    (gamma by ``gammavariate``, negative binomial counts by inversion of one
    uniform each) and records the first time the process reached ``1/alpha``.
    With the true value in the null the rate estimates the type I error,
    which Ville's inequality bounds by ``alpha``; otherwise it is the power by
    the horizon, and the table of cumulative shares and the quantiles give the
    stopping-time distribution [EQ-MEAS-PLAN-122].

    Args:
        model: ``"gamma"`` or ``"negative-binomial"``.
        known: Known gamma shape ``k`` or known negative binomial size ``r``,
            positive.
        true_value: True rate (gamma) or mean (negative binomial), positive.
        null_value: Null rate or mean boundary, positive.
        horizon: Readings per replication, at least two.
        alternative: ``"greater"``, ``"less"`` or ``"two-sided"``.
        alpha: Level in ``(0, 1)``.
        replications: Number of sequences, 10 to 1000000.
        seed: Seed of the generator.
        prior_a: Gamma prior shape of the rate (gamma) or Beta prior
            parameter for successes (negative binomial), positive.
        prior_b: Gamma prior rate (gamma) or Beta prior parameter for
            failures (negative binomial), positive.
        numerator: ``"plugin"`` or ``"mixture"``.
        checkpoints: Strictly increasing reading counts of the cumulative
            table, at most ``horizon``; ``None`` gives eighths of the
            horizon.
        levels: Increasing shares in ``(0, 1]`` of all sequences for which a
            stopping time is reported.

    Returns:
        The rejection rate with its standard error and the stopping-time
        distribution.

    Raises:
        ValueError: If an argument is outside its domain, including a
            negative binomial size below 0.01 or a mean above 500, or a
            mixture numerator with size times horizon above 1e8.
        RuntimeError: If a negative binomial draw fails to terminate (the
            probabilities lose mass or the draw exceeds 1000000), which
            indicates a defect rather than bad input.

    References:
        [EQ-MEAS-PLAN-122], [EQ-MEAS-PLAN-120], [EQ-MEAS-PLAN-121].

    """
    name = _model_name(model)
    k, truth, null = _study_parameters(name, known, true_value, null_value)
    n = _count(horizon, "horizon", 2)
    side = _alternative(alternative)
    level = _open_alpha(alpha)
    reps = _checked_replications(replications)
    prior = (_positive(prior_a, "prior_a"), _positive(prior_b, "prior_b"))
    kind = _numerator_kind(numerator)
    marks = _checked_checkpoints(checkpoints, n)
    shares = _checked_levels(levels)
    threshold = math.log(1.0 / level)
    rng = random.Random(seed)
    q_true = truth / (k + truth)
    log_p0 = -k * math.log1p(truth / k)
    stops: list[int | None] = []
    for _ in range(reps):
        if name == "gamma":
            # a tiny shape can underflow to 0.0; the kernel needs a positive reading
            x = [max(rng.gammavariate(k, 1.0 / truth), math.ulp(0.0)) for _ in range(n)]
        else:
            x = [float(_nb_draw(rng, k, q_true, log_p0)) for _ in range(n)]
        logs = _record_log_e(name, x, k, null, side, prior, kind)
        stops.append(next((j for j, v in enumerate(logs, 1) if v >= threshold), None))
    hits = [s for s in stops if s is not None]
    rate = len(hits) / reps
    mean_stop = math.fsum(hits) / len(hits) if hits else math.nan
    cumulative, quantiles = _stop_table(stops, marks, shares)
    return GammaNbStudy(
        name,
        k,
        truth,
        null,
        side,
        n,
        reps,
        level,
        seed,
        kind,
        rate,
        math.sqrt(rate * (1.0 - rate) / reps),
        mean_stop,
        marks,
        cumulative,
        shares,
        quantiles,
    )
