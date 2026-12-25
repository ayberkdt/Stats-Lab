"""One-sided normal and Bernoulli universal-inference e-processes.

:mod:`uncertis.measurement.design.universal_inference.normal_mean` tests the simple null
``mu = mu_0`` of a normal mean with unknown variance. This module extends the same
running likelihood-ratio construction of universal inference (classical, not read) in
two directions, both derived here.

**A one-sided null for the normal mean** (null ``mu <= mu_0`` or ``mu >=
mu_0``, ``sigma`` unknown) [EQ-MEAS-PLAN-090]. The numerator is the product of
predictable plug-in normal densities of the two-sided process. The
denominator is the likelihood maximised over the whole null, ``sup_{mu <=
mu_0, sigma > 0}``. The maximiser has ``mu = min(xbar_n, mu_0)`` and
``sigma^2 = V_n / n`` with ``V_n = SS_n + n max(xbar_n - mu_0, 0)^2``, so

``log E_n = A_n + (n/2) log(2 pi e V_n / n)``.

For any null law the maximised null likelihood is at least the likelihood at
the true parameter, so ``E_n`` is bounded by a nonnegative martingale with
mean one and Ville's inequality gives a time-uniform type I error of at most
``alpha`` over the whole composite null. Pathwise ``E_n`` never exceeds the
two-sided value and equals it whenever the running mean is on the alternative
side of ``mu_0``.

**A Bernoulli rate**, one-sided or two-sided [EQ-MEAS-PLAN-091]. With the
plug-in ``p_k = (a + S_k) / (a + b + k)`` (the mean of the Beta(a, b) posterior
after ``k`` readings with sum ``S_k``) the numerator is
``A_n = log B(a + S_n, b + n - S_n) - log B(a, b)``, which depends on the
readings only through ``(n, S_n)``, and the denominator is ``q^S (1 -
q)^(n - S)`` at the restricted maximiser ``q = p_0`` (two-sided), ``min(S_n /
n, p_0)`` (null ``p <= p_0``) or ``max(S_n / n, p_0)`` (null ``p >= p_0``).
Because ``E_n`` is a function of ``(n, S_n)`` alone, the exact probability that
the process reaches ``1/alpha`` by a horizon, the exact expected e-value and
the exact power against a shifted rate follow from a recursion over the
number of successes [EQ-MEAS-PLAN-092]; the tests check it against the sum
over all ``2^n`` paths.

The optional ``restrict_estimate`` projects the predictable estimate onto the
alternative side of the null value; any predictable estimate keeps the
guarantee, so the projection changes power and never validity. It breaks the
dependence on ``(n, S_n)`` alone, so the exact recursion is offered for the
unrestricted Bernoulli process only.

References:
    [EQ-MEAS-PLAN-090], [EQ-MEAS-PLAN-091], [EQ-MEAS-PLAN-092],
    [EQ-MEAS-PLAN-082].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import known_number, seeded_generator
from uncertis.core._checks import positive_real as _positive
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha
from uncertis.measurement.design.universal_inference.normal_mean import (
    _estimates,
    _prior,
    _readings,
    universal_t_log_e_process,
)

__all__ = [
    "BernoulliExactCrossing",
    "OneSidedStudy",
    "UniversalProcess",
    "bernoulli_e_process",
    "bernoulli_exact_crossing",
    "bernoulli_log_e_process",
    "bernoulli_log_numerator",
    "one_sided_t_e_process",
    "one_sided_t_log_e_process",
    "simulate_bernoulli_study",
    "simulate_one_sided_t_study",
]

_ALTERNATIVES = ("two-sided", "greater", "less")
_LOG_2PI = math.log(2.0 * math.pi)
_LOG_2PIE = _LOG_2PI + 1.0
_MAX_REPLICATIONS = 1_000_000
_MAX_HORIZON = 5000


@dataclass(frozen=True)
class UniversalProcess:
    """An e-process with its Ville stopping decision.

    Args:
        null_value: The null mean or null rate.
        alternative: ``"two-sided"``, ``"greater"`` (null ``<=``) or
            ``"less"`` (null ``>=``).
        alpha: Level of the stopping rule ``E_n >= 1/alpha``.
        log_e_values: ``log E_n`` for ``n = 1, ..., N``.
        stop_index: First ``n`` with ``E_n >= 1/alpha`` (1-based) or
            ``None``.
        anytime_p_value: ``min(1, 1 / max_k E_k)``.

    References:
        [EQ-MEAS-PLAN-090], [EQ-MEAS-PLAN-091].

    """

    null_value: float
    alternative: str
    alpha: float
    log_e_values: tuple[float, ...]
    stop_index: int | None
    anytime_p_value: float

    @property
    @_equation("EQ-MEAS-PLAN-090")
    def rejects(self) -> bool:
        """Return whether the null was rejected at some ``n``.

        Returns:
            ``True`` when ``stop_index`` is set.

        References:
            [EQ-MEAS-PLAN-090]. No mathematical equation is evaluated.

        """
        return self.stop_index is not None


@_equation("EQ-MEAS-PLAN-090")
def _alternative(value: str) -> str:
    """Validate the direction of the alternative.

    Args:
        value: Candidate direction.

    Returns:
        The direction.

    Raises:
        ValueError: If it is not ``"two-sided"``, ``"greater"`` or ``"less"``.

    References:
        [EQ-MEAS-PLAN-090]. No mathematical equation is evaluated.

    """
    if value not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}")
    return value


@_equation("EQ-MEAS-PLAN-090")
def _process(
    logs: Sequence[float], null_value: float, alternative: str, level: float
) -> UniversalProcess:
    """Return the stopping decision of a log e-process.

    Args:
        logs: ``log E_n`` in time order.
        null_value: The null mean or rate.
        alternative: The direction of the alternative.
        level: Level in ``(0, 1)``.

    Returns:
        The process with its first crossing and anytime p-value.

    References:
        [EQ-MEAS-PLAN-090]. The p-value is ``min(1, exp(-max_k log E_k))``.

    """
    threshold = math.log(1.0 / level)
    stop = next((n for n, v in enumerate(logs, start=1) if v >= threshold), None)
    top = max(logs)
    p_value = 1.0 if top <= 0.0 else min(1.0, math.exp(-top))
    return UniversalProcess(
        float(null_value), alternative, level, tuple(logs), stop, p_value
    )


@_equation("EQ-MEAS-PLAN-090")
def _project(value: float, centre: float, alternative: str) -> float:
    """Move an estimate onto the alternative side of the null value.

    Args:
        value: Predictable estimate.
        centre: Null mean or rate.
        alternative: The direction of the alternative.

    Returns:
        ``max(value, centre)`` for ``"greater"``, ``min(value, centre)`` for
        ``"less"`` and ``value`` otherwise.

    References:
        [EQ-MEAS-PLAN-090]. No mathematical equation is evaluated.

    """
    if alternative == "greater":
        return max(value, centre)
    if alternative == "less":
        return min(value, centre)
    return value


@_equation("EQ-MEAS-PLAN-090")
@_scientific_method(
    "uncertis.one_sided_t_log_e_process", operation="stats.inference.log_e_process"
)
def one_sided_t_log_e_process(
    observations: Sequence[float],
    mu0: float = 0.0,
    *,
    alternative: str = "greater",
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
    restrict_estimate: bool = False,
) -> tuple[float, ...]:
    """Return ``log E_n`` of the one-sided universal-inference e-process.

    ``log E_n = A_n + (n/2) log(2 pi e V_n / n)`` with ``V_n = SS_n + n
    max(xbar_n - mu_0, 0)^2`` for the null ``mu <= mu_0`` (``alternative=
    "greater"``) and ``V_n = SS_n + n max(mu_0 - xbar_n, 0)^2`` for the null
    ``mu >= mu_0`` (``"less"``); ``"two-sided"`` is the process of
    :func:`uncertis.measurement.design.universal_t_log_e_process`. It is ``-inf`` when
    ``V_n = 0``. Under every normal law in the null,
    ``E[E_n] <= 1`` and ``P(E_n >= 1/alpha for some n) <= alpha``
    [EQ-MEAS-PLAN-090] (derived here).

    Args:
        observations: Readings in time order, at least one.
        mu0: Null mean boundary.
        alternative: ``"greater"``, ``"less"`` or ``"two-sided"``.
        prior_mean: Prior mean of the readings.
        prior_scale: Prior standard deviation, positive.
        prior_weight: Weight of the prior mean in readings, positive.
        prior_df: Degrees of freedom of the prior variance, positive.
        restrict_estimate: Project the predictable mean onto the alternative
            side of ``mu_0`` (ignored for ``"two-sided"``).

    Returns:
        ``log E_1, ..., log E_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-090].

    """
    side = _alternative(alternative)
    if side == "two-sided":
        return universal_t_log_e_process(
            observations,
            mu0,
            prior_mean=prior_mean,
            prior_scale=prior_scale,
            prior_weight=prior_weight,
            prior_df=prior_df,
        )
    values = _readings(observations)
    centre = require_finite_real(mu0, name="mu0")
    prior = _prior(prior_mean, prior_scale, prior_weight, prior_df)
    sign = 1.0 if side == "greater" else -1.0
    out: list[float] = []
    acc = 0.0
    mean = 0.0
    ss = 0.0
    for n, (x, (m, s2)) in enumerate(
        zip(values, _estimates(values, prior), strict=True), start=1
    ):
        if restrict_estimate:
            m = _project(m, centre, side)
        acc += -0.5 * (_LOG_2PI + math.log(s2)) - (x - m) ** 2 / (2.0 * s2)
        delta = x - mean
        mean += delta / n
        ss += delta * (x - mean)
        excess = max(sign * (mean - centre), 0.0)
        v = ss + n * excess * excess
        out.append(
            -math.inf if v <= 0.0 else acc + 0.5 * n * (_LOG_2PIE + math.log(v / n))
        )
    return tuple(out)


@_equation("EQ-MEAS-PLAN-090")
@_scientific_method(
    "uncertis.one_sided_t_e_process", operation="stats.inference.e_process_test"
)
def one_sided_t_e_process(
    observations: Sequence[float],
    *,
    null_mean: float,
    alternative: str = "greater",
    alpha: float = 0.05,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
    restrict_estimate: bool = False,
) -> UniversalProcess:
    """Return the one-sided e-process, its Ville stopping index and p-value.

    Stopping at the first ``n`` with ``E_n >= 1/alpha`` has type I error at
    most ``alpha`` at any stopping time under every normal law of the null,
    and ``min(1, 1/max_k E_k)`` is an anytime-valid p-value
    [EQ-MEAS-PLAN-090].

    Args:
        observations: Readings in time order, at least one.
        null_mean: Null mean boundary ``mu_0``.
        alternative: ``"greater"`` (null ``mu <= mu_0``), ``"less"`` (null
            ``mu >= mu_0``) or ``"two-sided"``.
        alpha: Level in ``(0, 1)``.
        prior_mean: Prior mean of the readings.
        prior_scale: Prior standard deviation, positive.
        prior_weight: Weight of the prior mean in readings, positive.
        prior_df: Degrees of freedom of the prior variance, positive.
        restrict_estimate: Project the predictable mean onto the alternative
            side.

    Returns:
        The log e-values, the stopping index and the anytime p-value.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-090].

    """
    level = _open_alpha(alpha)
    side = _alternative(alternative)
    logs = one_sided_t_log_e_process(
        observations,
        null_mean,
        alternative=side,
        prior_mean=prior_mean,
        prior_scale=prior_scale,
        prior_weight=prior_weight,
        prior_df=prior_df,
        restrict_estimate=restrict_estimate,
    )
    return _process(logs, null_mean, side, level)


@_equation("EQ-MEAS-PLAN-091")
def _bits(observations: Sequence[float]) -> list[int]:
    """Return the readings as zeros and ones.

    Args:
        observations: Readings equal to 0 or 1 (booleans allowed).

    Returns:
        The readings as integers.

    Raises:
        ValueError: If there are none or one is not 0 or 1.

    References:
        [EQ-MEAS-PLAN-091]. No mathematical equation is evaluated.

    """
    out: list[int] = []
    for x in observations:
        v = require_finite_real(x, name="observation")
        if v not in (0.0, 1.0):
            raise ValueError("observations must be 0 or 1")
        out.append(int(v))
    if not out:
        raise ValueError("at least one observation is required")
    return out


@_equation("EQ-MEAS-PLAN-091")
def _open_rate(value: float, name: str) -> float:
    """Validate a rate in the open unit interval.

    Args:
        value: Candidate rate.
        name: Argument name for the error message.

    Returns:
        The rate as a float.

    Raises:
        ValueError: If it is not strictly between 0 and 1.

    References:
        [EQ-MEAS-PLAN-091]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name=name)
    if not 0.0 < v < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return v


@_equation("EQ-MEAS-PLAN-091")
def _xlogy(x: float, y: float) -> float:
    """Return ``x log y`` with the convention ``0 log y = 0``.

    Args:
        x: Multiplier, non-negative.
        y: Argument, positive when ``x > 0``.

    Returns:
        The product.

    References:
        [EQ-MEAS-PLAN-091].

    """
    return 0.0 if x == 0.0 else x * math.log(y)


@_equation("EQ-MEAS-PLAN-091")
def _log_null_max(n: int, s: int, p0: float, alternative: str) -> float:
    """Return the log of the likelihood maximised over the null.

    Args:
        n: Number of readings.
        s: Number of successes.
        p0: Null rate boundary.
        alternative: The direction of the alternative.

    Returns:
        ``s log q + (n - s) log(1 - q)`` at ``q = p0`` (two-sided),
        ``min(s/n, p0)`` (``"greater"``) or ``max(s/n, p0)`` (``"less"``).

    References:
        [EQ-MEAS-PLAN-091].

    """
    q = p0
    if alternative == "greater":
        q = min(s / n, p0)
    elif alternative == "less":
        q = max(s / n, p0)
    return _xlogy(s, q) + _xlogy(n - s, 1.0 - q)


@_equation("EQ-MEAS-PLAN-091")
def _log_marginal(n: int, s: int, a: float, b: float) -> float:
    """Return ``log B(a + s, b + n - s) - log B(a, b)``.

    Args:
        n: Number of readings.
        s: Number of successes.
        a: Beta prior parameter for successes.
        b: Beta prior parameter for failures.

    Returns:
        The log numerator of the Bernoulli e-process.

    References:
        [EQ-MEAS-PLAN-091].

    """

    def _lbeta(x: float, y: float) -> float:
        """Return ``log B(x, y)``.

        Args:
            x: First parameter.
            y: Second parameter.

        Returns:
            ``lgamma(x) + lgamma(y) - lgamma(x + y)``.

        References:
            [EQ-MEAS-PLAN-091].

        """
        return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)

    return _lbeta(a + s, b + n - s) - _lbeta(a, b)


@_equation("EQ-MEAS-PLAN-091")
def _beta_prior(a: float, b: float) -> tuple[float, float]:
    """Validate the Beta prior of the plug-in estimate.

    Args:
        a: Prior parameter for successes, positive.
        b: Prior parameter for failures, positive.

    Returns:
        The pair as floats.

    Raises:
        ValueError: If a parameter is not positive.

    References:
        [EQ-MEAS-PLAN-091]. No mathematical equation is evaluated.

    """
    return _positive(a, "prior_a"), _positive(b, "prior_b")


@_equation("EQ-MEAS-PLAN-091")
@_scientific_method(
    "uncertis.bernoulli_log_numerator", operation="stats.inference.log_numerator"
)
def bernoulli_log_numerator(
    observations: Sequence[float],
    *,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    null_rate: float | None = None,
    alternative: str = "two-sided",
    restrict_estimate: bool = False,
) -> tuple[float, ...]:
    """Return the log predictable plug-in likelihood after each reading.

    ``A_n = sum_{i<=n} log p_{i-1}^{X_i} (1 - p_{i-1})^{1 - X_i}`` with
    ``p_k = (a + S_k) / (a + b + k)``; without a restriction it equals
    ``log B(a + S_n, b + n - S_n) - log B(a, b)`` [EQ-MEAS-PLAN-091].

    Args:
        observations: Readings equal to 0 or 1, at least one.
        prior_a: Beta prior parameter for successes, positive.
        prior_b: Beta prior parameter for failures, positive.
        null_rate: Null rate, needed only with ``restrict_estimate``.
        alternative: Direction used by ``restrict_estimate``.
        restrict_estimate: Project the plug-in rate onto the alternative side
            of ``null_rate``.

    Returns:
        ``A_1, ..., A_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-091].

    """
    if null_rate is not None:
        known_number(null_rate, "null_rate")
    bits = _bits(observations)
    a, b = _beta_prior(prior_a, prior_b)
    side = _alternative(alternative)
    centre = None
    if restrict_estimate:
        if null_rate is None:
            raise ValueError("null_rate is required with restrict_estimate")
        centre = _open_rate(null_rate, "null_rate")
    out: list[float] = []
    acc = 0.0
    successes = 0
    for k, x in enumerate(bits):
        p = (a + successes) / (a + b + k)
        if centre is not None:
            p = _project(p, centre, side)
        acc += math.log(p) if x else math.log(1.0 - p)
        successes += x
        out.append(acc)
    return tuple(out)


@_equation("EQ-MEAS-PLAN-091")
@_scientific_method(
    "uncertis.bernoulli_log_e_process", operation="stats.inference.log_e_process"
)
def bernoulli_log_e_process(
    observations: Sequence[float],
    p0: float,
    *,
    alternative: str = "two-sided",
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    restrict_estimate: bool = False,
) -> tuple[float, ...]:
    """Return ``log E_n`` of the Bernoulli universal-inference e-process.

    ``log E_n = A_n - [S_n log q + (n - S_n) log(1 - q)]`` with ``q = p_0``
    (``"two-sided"``, the simple null), ``min(S_n / n, p_0)`` (``"greater"``,
    null ``p <= p_0``) or ``max(S_n / n, p_0)`` (``"less"``, null ``p >=
    p_0``). Under every rate of the null ``E[E_n] <= 1`` and ``P(E_n >=
    1/alpha for some n) <= alpha`` [EQ-MEAS-PLAN-091] (derived here).

    Args:
        observations: Readings equal to 0 or 1, at least one.
        p0: Null rate boundary in ``(0, 1)``.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        prior_a: Beta prior parameter for successes, positive.
        prior_b: Beta prior parameter for failures, positive.
        restrict_estimate: Project the plug-in rate onto the alternative side
            of ``p_0``.

    Returns:
        ``log E_1, ..., log E_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-091].

    """
    bits = _bits(observations)
    centre = _open_rate(p0, "p0")
    side = _alternative(alternative)
    numer = bernoulli_log_numerator(
        bits,
        prior_a=prior_a,
        prior_b=prior_b,
        null_rate=centre,
        alternative=side,
        restrict_estimate=restrict_estimate,
    )
    out: list[float] = []
    successes = 0
    for n, (x, a_n) in enumerate(zip(bits, numer, strict=True), start=1):
        successes += x
        out.append(a_n - _log_null_max(n, successes, centre, side))
    return tuple(out)


@_equation("EQ-MEAS-PLAN-091")
@_scientific_method(
    "uncertis.bernoulli_e_process", operation="stats.inference.e_process_test"
)
def bernoulli_e_process(
    observations: Sequence[float],
    *,
    null_rate: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    restrict_estimate: bool = False,
) -> UniversalProcess:
    """Return the Bernoulli e-process, its stopping index and p-value.

    Args:
        observations: Readings equal to 0 or 1, at least one.
        null_rate: Null rate boundary in ``(0, 1)``.
        alternative: ``"two-sided"``, ``"greater"`` (null ``p <= p_0``) or
            ``"less"`` (null ``p >= p_0``).
        alpha: Level in ``(0, 1)``.
        prior_a: Beta prior parameter for successes, positive.
        prior_b: Beta prior parameter for failures, positive.
        restrict_estimate: Project the plug-in rate onto the alternative side.

    Returns:
        The log e-values, the stopping index and the anytime p-value.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-091].

    """
    level = _open_alpha(alpha)
    side = _alternative(alternative)
    logs = bernoulli_log_e_process(
        observations,
        null_rate,
        alternative=side,
        prior_a=prior_a,
        prior_b=prior_b,
        restrict_estimate=restrict_estimate,
    )
    return _process(logs, null_rate, side, level)


@dataclass(frozen=True)
class BernoulliExactCrossing:
    """Exact crossing probability of the unrestricted Bernoulli e-process.

    Args:
        true_rate: Success probability of the readings.
        null_rate: Null rate boundary.
        alternative: The direction of the alternative.
        alpha: Level of the stopping rule.
        horizon: Number of readings.
        crossing_probability: ``P(E_k >= 1/alpha for some k <= horizon)``,
            the type I error when ``true_rate`` is in the null and the power
            otherwise.
        crossing_by_time: ``P(first crossing <= k)`` for ``k = 1, ...,
            horizon``.
        expected_e_value: ``E[E_horizon]`` without stopping.
        mean_stop: Mean first crossing time given that a crossing occurs, or
            ``nan`` when the probability is zero.

    References:
        [EQ-MEAS-PLAN-092].

    """

    true_rate: float
    null_rate: float
    alternative: str
    alpha: float
    horizon: int
    crossing_probability: float
    crossing_by_time: tuple[float, ...]
    expected_e_value: float
    mean_stop: float


@_equation("EQ-MEAS-PLAN-092")
@_scientific_method(
    "uncertis.bernoulli_exact_crossing",
    operation="stats.inference.exact_crossing_probability",
)
def bernoulli_exact_crossing(
    true_rate: float,
    null_rate: float,
    horizon: int,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
) -> BernoulliExactCrossing:
    """Return the exact crossing probability by recursion over successes.

    ``E_n`` depends on the readings only through ``(n, S_n)``, so the
    probability of the paths that have not crossed by ``n`` is carried over
    the values of ``S_n`` and updated by one Bernoulli step; the cost is
    ``O(horizon^2)``. The expectation of ``E_horizon`` without stopping is the
    binomial sum ``sum_s Binom(s; n, p) E(n, s)`` [EQ-MEAS-PLAN-092] (derived
    here).

    Args:
        true_rate: Success probability of the readings in ``(0, 1)``.
        null_rate: Null rate boundary in ``(0, 1)``.
        horizon: Number of readings, 1 to 5000.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        alpha: Level in ``(0, 1)``.
        prior_a: Beta prior parameter for successes, positive.
        prior_b: Beta prior parameter for failures, positive.

    Returns:
        The exact probabilities and expectation.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-092].

    """
    p = _open_rate(true_rate, "true_rate")
    p0 = _open_rate(null_rate, "null_rate")
    side = _alternative(alternative)
    level = _open_alpha(alpha)
    a, b = _beta_prior(prior_a, prior_b)
    n_max = _count(horizon, "horizon", 1)
    if n_max > _MAX_HORIZON:
        raise ValueError(f"horizon must be at most {_MAX_HORIZON}")
    threshold = math.log(1.0 / level)

    def _log_e(n: int, s: int) -> float:
        """Return ``log E_n`` for ``s`` successes among ``n`` readings.

        Args:
            n: Number of readings.
            s: Number of successes.

        Returns:
            The log numerator minus the log maximised null likelihood.

        References:
            [EQ-MEAS-PLAN-091].

        """
        return _log_marginal(n, s, a, b) - _log_null_max(n, s, p0, side)

    alive = {0: 1.0}
    cumulative = 0.0
    by_time: list[float] = []
    weighted = 0.0
    for n in range(1, n_max + 1):
        crossed = 0.0
        nxt: dict[int, float] = {}
        for s, mass in alive.items():
            for x, prob in ((1, p), (0, 1.0 - p)):
                new_mass = mass * prob
                if _log_e(n, s + x) >= threshold:
                    crossed += new_mass
                else:
                    nxt[s + x] = nxt.get(s + x, 0.0) + new_mass
        alive = nxt
        cumulative += crossed
        weighted += n * crossed
        by_time.append(cumulative)
    log_p, log_q = math.log(p), math.log(1.0 - p)
    terms: list[float] = []
    for s in range(n_max + 1):
        log_pmf = (
            math.lgamma(n_max + 1)
            - math.lgamma(s + 1)
            - math.lgamma(n_max - s + 1)
            + s * log_p
            + (n_max - s) * log_q
        )
        terms.append(math.exp(log_pmf + _log_e(n_max, s)))
    mean_stop = weighted / cumulative if cumulative > 0.0 else math.nan
    return BernoulliExactCrossing(
        p,
        p0,
        side,
        level,
        n_max,
        cumulative,
        tuple(by_time),
        math.fsum(terms),
        mean_stop,
    )


@dataclass(frozen=True)
class OneSidedStudy:
    """Seeded rejection study of a one-sided e-process.

    Args:
        model: ``"normal"`` or ``"bernoulli"``.
        true_value: True mean or rate of the simulated readings.
        null_value: Null mean or rate boundary.
        alternative: The direction of the alternative.
        horizon: Readings per replication.
        replications: Number of simulated sequences.
        alpha: Level.
        seed: Seed of the generator.
        rejection_rate: Share of sequences whose e-process reached
            ``1/alpha`` by the horizon (type I error when the true value is
            in the null, power otherwise).
        rejection_mcse: Binomial standard error of ``rejection_rate``.
        mean_stop: Mean first crossing time over the crossing sequences, or
            ``nan``.
        two_sided_rejection_rate: The same rate for the two-sided process on
            the same draws.
        exact_rejection: The exact probability for the unrestricted
            Bernoulli process, or ``nan``.

    References:
        [EQ-MEAS-PLAN-092].

    """

    model: str
    true_value: float
    null_value: float
    alternative: str
    horizon: int
    replications: int
    alpha: float
    seed: int
    rejection_rate: float
    rejection_mcse: float
    mean_stop: float
    two_sided_rejection_rate: float
    exact_rejection: float


@_equation("EQ-MEAS-PLAN-092")
def _summary(
    stops: Sequence[int | None], two_sided: int, reps: int
) -> tuple[float, float, float, float]:
    """Return the rate, its standard error, the mean stop and the comparator.

    Args:
        stops: First crossing of each replication, or ``None``.
        two_sided: Number of crossings of the two-sided process.
        reps: Number of replications.

    Returns:
        ``(rate, mcse, mean_stop, two_sided_rate)``.

    References:
        [EQ-MEAS-PLAN-092].

    """
    hits = [s for s in stops if s is not None]
    rate = len(hits) / reps
    mean_stop = math.fsum(hits) / len(hits) if hits else math.nan
    return rate, math.sqrt(rate * (1.0 - rate) / reps), mean_stop, two_sided / reps


@_equation("EQ-MEAS-PLAN-090")
@_equation("EQ-MEAS-PLAN-092")
@_scientific_method(
    "uncertis.simulate_one_sided_t_study",
    operation="stats.inference.e_process_simulation",
)
def simulate_one_sided_t_study(
    true_mean: float,
    null_mean: float,
    sigma: float,
    horizon: int,
    *,
    alternative: str = "greater",
    alpha: float = 0.05,
    replications: int = 1000,
    seed: int = 0,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
    restrict_estimate: bool = False,
) -> OneSidedStudy:
    """Simulate the one-sided normal e-process against a shifted law.

    Each replication draws ``horizon`` readings from ``N(true_mean, sigma^2)`` with
    ``random.Random(seed)`` and records whether the one-sided process and the two-sided
    process of :func:`uncertis.measurement.design.universal_t_log_e_process` crossed
    ``1/alpha`` for the null mean. With ``true_mean`` in the null the rate estimates the
    type I error, which Ville's inequality bounds by ``alpha`` [EQ-MEAS-PLAN-092].

    Args:
        true_mean: Mean of the readings.
        null_mean: Null mean boundary.
        sigma: Standard deviation of the readings, positive.
        horizon: Readings per replication, at least two.
        alternative: ``"greater"``, ``"less"`` or ``"two-sided"``.
        alpha: Level in ``(0, 1)``.
        replications: Number of sequences, 10 to 1000000.
        seed: Seed of the generator.
        prior_mean: Prior mean of the plug-in estimate.
        prior_scale: Prior standard deviation of the plug-in estimate.
        prior_weight: Prior weight of the plug-in estimate.
        prior_df: Prior degrees of freedom of the plug-in estimate.
        restrict_estimate: Project the predictable mean onto the alternative
            side.

    Returns:
        The rejection rate with its standard error and the comparator.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-092], [EQ-MEAS-PLAN-090].

    """
    mu = require_finite_real(true_mean, name="true_mean")
    mu0 = require_finite_real(null_mean, name="null_mean")
    sd = _positive(sigma, "sigma")
    n = _count(horizon, "horizon", 2)
    side = _alternative(alternative)
    level = _open_alpha(alpha)
    reps = _count(replications, "replications", 10)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must be at most {_MAX_REPLICATIONS}")
    prior = _prior(prior_mean, prior_scale, prior_weight, prior_df)
    threshold = math.log(1.0 / level)
    rng = seeded_generator(seed)
    stops: list[int | None] = []
    two_sided = 0
    for _ in range(reps):
        x = [rng.gauss(mu, sd) for _ in range(n)]
        one = one_sided_t_log_e_process(
            x,
            mu0,
            alternative=side,
            prior_mean=prior.mean,
            prior_scale=prior.scale,
            prior_weight=prior.weight,
            prior_df=prior.df,
            restrict_estimate=restrict_estimate,
        )
        stops.append(next((k for k, v in enumerate(one, 1) if v >= threshold), None))
        both = universal_t_log_e_process(
            x,
            mu0,
            prior_mean=prior.mean,
            prior_scale=prior.scale,
            prior_weight=prior.weight,
            prior_df=prior.df,
        )
        two_sided += any(v >= threshold for v in both)
    rate, mcse, mean_stop, cmp_rate = _summary(stops, two_sided, reps)
    return OneSidedStudy(
        "normal",
        mu,
        mu0,
        side,
        n,
        reps,
        level,
        seed,
        rate,
        mcse,
        mean_stop,
        cmp_rate,
        math.nan,
    )


@_equation("EQ-MEAS-PLAN-091")
@_equation("EQ-MEAS-PLAN-092")
@_scientific_method(
    "uncertis.simulate_bernoulli_study",
    operation="stats.inference.e_process_simulation",
)
def simulate_bernoulli_study(
    true_rate: float,
    null_rate: float,
    horizon: int,
    *,
    alternative: str = "greater",
    alpha: float = 0.05,
    replications: int = 1000,
    seed: int = 0,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    restrict_estimate: bool = False,
) -> OneSidedStudy:
    """Simulate the Bernoulli e-process against a shifted rate.

    Each replication draws ``horizon`` readings with ``random.Random(seed)``
    (a reading is one when the next uniform draw is below ``true_rate``) and
    records whether the process and the two-sided process crossed ``1/alpha``.
    For the unrestricted process the exact probability of
    :func:`bernoulli_exact_crossing` is reported beside the simulated rate
    [EQ-MEAS-PLAN-092].

    Args:
        true_rate: Success probability of the readings in ``(0, 1)``.
        null_rate: Null rate boundary in ``(0, 1)``.
        horizon: Readings per replication, at least two.
        alternative: ``"greater"``, ``"less"`` or ``"two-sided"``.
        alpha: Level in ``(0, 1)``.
        replications: Number of sequences, 10 to 1000000.
        seed: Seed of the generator.
        prior_a: Beta prior parameter for successes, positive.
        prior_b: Beta prior parameter for failures, positive.
        restrict_estimate: Project the plug-in rate onto the alternative side
            (the exact probability is then not reported).

    Returns:
        The rejection rate with its standard error and the comparator.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-092], [EQ-MEAS-PLAN-091].

    """
    p = _open_rate(true_rate, "true_rate")
    p0 = _open_rate(null_rate, "null_rate")
    n = _count(horizon, "horizon", 2)
    side = _alternative(alternative)
    level = _open_alpha(alpha)
    reps = _count(replications, "replications", 10)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must be at most {_MAX_REPLICATIONS}")
    a, b = _beta_prior(prior_a, prior_b)
    threshold = math.log(1.0 / level)
    rng = seeded_generator(seed)
    stops: list[int | None] = []
    two_sided = 0
    for _ in range(reps):
        x = [1 if rng.random() < p else 0 for _ in range(n)]
        one = bernoulli_log_e_process(
            x,
            p0,
            alternative=side,
            prior_a=a,
            prior_b=b,
            restrict_estimate=restrict_estimate,
        )
        stops.append(next((k for k, v in enumerate(one, 1) if v >= threshold), None))
        both = bernoulli_log_e_process(x, p0, prior_a=a, prior_b=b)
        two_sided += any(v >= threshold for v in both)
    rate, mcse, mean_stop, cmp_rate = _summary(stops, two_sided, reps)
    exact = math.nan
    if not restrict_estimate:
        exact = bernoulli_exact_crossing(
            p, p0, n, alternative=side, alpha=level, prior_a=a, prior_b=b
        ).crossing_probability
    return OneSidedStudy(
        "bernoulli",
        p,
        p0,
        side,
        n,
        reps,
        level,
        seed,
        rate,
        mcse,
        mean_stop,
        cmp_rate,
        exact,
    )
