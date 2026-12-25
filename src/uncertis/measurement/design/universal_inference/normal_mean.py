"""A universal-inference e-process for a normal mean with unknown variance.

For readings ``X_1, X_2, ...`` from ``N(mu, sigma^2)`` with ``sigma`` unknown
and the null ``mu = mu_0``, the running likelihood-ratio construction of
universal inference (classical, not read) gives the e-value

``E_n = prod_{i<=n} p(X_i; m_{i-1}, s2_{i-1}) / sup_{sigma>0} prod_{i<=n}
p(X_i; mu_0, sigma^2)``

with a numerator density at an estimate ``(m_{i-1}, s2_{i-1})`` computed
from ``X_1, ..., X_{i-1}`` only (predictable) and the likelihood maximised
over the null in the denominator. Because the maximised null likelihood is
at least the likelihood at the true ``sigma``, ``E_n`` is bounded by the
product of likelihood ratios at the true parameter, a nonnegative
martingale with mean one, so ``E[E_n] <= 1`` and, by Ville's inequality,
``P(E_n >= 1/alpha for some n) <= alpha`` [EQ-MEAS-PLAN-082] (derived here
for the normal model; the construction is the classical one).

Two closed forms follow for the normal model (derived here):

- the maximised null likelihood is ``(2 pi e V_n / n)^(-n/2)`` with
  ``V_n = sum (X_i - mu_0)^2``, so ``log E_n = A_n + (n/2) log(2 pi e V_n /
  n)`` with ``A_n`` the log of the numerator, which does not depend on
  ``mu_0`` [EQ-MEAS-PLAN-082];
- ``V_n = SS_n + n (xbar_n - mu_0)^2`` is quadratic in ``mu_0``, so the set
  ``{mu_0 : E_n < 1/alpha}`` is the interval ``xbar_n +- sqrt((B_n - SS_n) /
  n)`` with ``B_n = n exp((2/n)(log(1/alpha) - A_n)) / (2 pi e)``, which
  contains ``xbar_n`` because the numerator never exceeds the full maximum
  likelihood. Its running intersection is an anytime-valid confidence
  sequence for any unknown variance [EQ-MEAS-PLAN-083].

The predictable estimate is a shrinkage choice (derived here, any
predictable choice is valid): ``m_k = (w mu_p + S_k) / (w + k)`` and
``s2_k = (nu sigma_p^2 + SS_k) / (nu + k)`` with ``S_k`` and ``SS_k`` the sum
and the sum of squares about the mean of the first ``k`` readings and the
prior mean ``mu_p``, scale ``sigma_p``, weight ``w`` and degrees of freedom
``nu`` declared before the data.

The seeded study compares the sequence with the scale-invariant t-test
martingale and confidence sequence of
:mod:`uncertis.measurement.design.sequential.betting` [EQ-MEAS-PLAN-084].

References:
    [EQ-MEAS-PLAN-082], [EQ-MEAS-PLAN-083], [EQ-MEAS-PLAN-084],
    [EQ-MEAS-PLAN-033], [EQ-MEAS-PLAN-034].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import positive_real as _positive
from uncertis.core._checks import seeded_generator
from uncertis.measurement.design.sequential.betting import (
    BettingSequence,
    _scaled_deviations,
    gaussian_t_confidence_sequence,
    gaussian_t_log_e_process,
)
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha

__all__ = [
    "UniversalTProcess",
    "UniversalTStudy",
    "predictable_normal_estimates",
    "simulate_universal_t_study",
    "universal_t_confidence_sequence",
    "universal_t_e_process",
    "universal_t_log_e_process",
    "universal_t_log_numerator",
]

_LOG_2PI = math.log(2.0 * math.pi)
_LOG_2PIE = _LOG_2PI + 1.0
_MAX_REPLICATIONS = 1_000_000


@dataclass(frozen=True)
class _Prior:
    """Declared shrinkage of the predictable estimate.

    Args:
        mean: Prior mean ``mu_p``.
        scale: Prior standard deviation ``sigma_p`` of the readings.
        weight: Weight ``w`` of the prior mean in readings.
        df: Degrees of freedom ``nu`` given to the prior variance.

    References:
        [EQ-MEAS-PLAN-082].

    """

    mean: float
    scale: float
    weight: float
    df: float


@_equation("EQ-MEAS-PLAN-082")
def _prior(mean: float, scale: float, weight: float, df: float) -> _Prior:
    """Validate and bundle the prior of the predictable estimate.

    Args:
        mean: Prior mean.
        scale: Prior standard deviation, positive.
        weight: Prior weight in readings, positive.
        df: Prior degrees of freedom of the variance, positive.

    Returns:
        The validated prior.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-082]. No mathematical equation is evaluated.

    """
    return _Prior(
        require_finite_real(mean, name="prior_mean"),
        _positive(scale, "prior_scale"),
        _positive(weight, "prior_weight"),
        _positive(df, "prior_df"),
    )


@_equation("EQ-MEAS-PLAN-082")
def _readings(observations: Sequence[float]) -> list[float]:
    """Return the readings as floats, rejecting an empty or non-finite input.

    Args:
        observations: Readings in time order.

    Returns:
        The readings.

    Raises:
        ValueError: If there are none or one is not finite.

    References:
        [EQ-MEAS-PLAN-082]. No mathematical equation is evaluated.

    """
    values = [require_finite_real(x, name="observation") for x in observations]
    if not values:
        raise ValueError("at least one observation is required")
    return values


@_equation("EQ-MEAS-PLAN-082")
def _centred_estimates(
    values: Sequence[float], prior: _Prior
) -> list[tuple[float, float]]:
    """Return ``(m_{i-1} - mu_p, s2_{i-1})`` before each reading.

    The mean is kept as its distance from the prior mean,
    ``sum (X_j - mu_p) / (w + k)``, and the sum of squares is updated from
    the deviations about the first reading, so that neither depends on the
    origin of the readings except through their distance from the prior
    mean.

    Args:
        values: Readings.
        prior: The declared prior.

    Returns:
        One pair per reading, computed from the earlier readings only.

    Raises:
        ValueError: If a deviation or a sum of squares is not representable.

    References:
        [EQ-MEAS-PLAN-082].

    """
    out: list[tuple[float, float]] = []
    distance = 0.0
    reference = values[0]
    mean = 0.0
    ss = 0.0
    for k, x in enumerate(values):
        out.append(
            (
                distance / (prior.weight + k),
                (prior.df * prior.scale**2 + ss) / (prior.df + k),
            )
        )
        distance += x - prior.mean
        dev = x - reference
        delta = dev - mean
        mean += delta / (k + 1)
        ss += delta * (dev - mean)
        if not (math.isfinite(distance) and math.isfinite(ss)):
            raise ValueError(
                "the readings are too large for their sums of squares to be "
                "represented; express them in a smaller unit"
            )
    return out


@_equation("EQ-MEAS-PLAN-082")
def _estimates(values: Sequence[float], prior: _Prior) -> list[tuple[float, float]]:
    """Return ``(m_{i-1}, s2_{i-1})`` before each reading.

    Args:
        values: Readings.
        prior: The declared prior.

    Returns:
        One pair per reading, computed from the earlier readings only.

    Raises:
        ValueError: If a deviation or a sum of squares is not representable.

    References:
        [EQ-MEAS-PLAN-082].

    """
    return [(prior.mean + shift, s2) for shift, s2 in _centred_estimates(values, prior)]


@_equation("EQ-MEAS-PLAN-082")
@_scientific_method(
    "uncertis.predictable_normal_estimates",
    operation="stats.inference.predictable_estimates",
)
def predictable_normal_estimates(
    observations: Sequence[float],
    *,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
) -> tuple[tuple[float, float], ...]:
    """Return the predictable ``(mean, variance)`` used before each reading.

    ``m_k = (w mu_p + S_k) / (w + k)`` and ``s2_k = (nu sigma_p^2 + SS_k) /
    (nu + k)`` where ``k = i - 1`` readings precede reading ``i`` (derived
    here); the first pair is the prior ``(mu_p, sigma_p^2)``.

    Args:
        observations: Readings in time order, at least one.
        prior_mean: Prior mean ``mu_p`` of the readings.
        prior_scale: Prior standard deviation ``sigma_p``, positive.
        prior_weight: Weight ``w`` of the prior mean in readings, positive.
        prior_df: Degrees of freedom ``nu`` of the prior variance, positive.

    Returns:
        One ``(mean, variance)`` pair per reading.

    Raises:
        ValueError: If an argument is outside its domain, or a sum of
            squares of the readings is not representable as a float.

    References:
        [EQ-MEAS-PLAN-082].

    """
    values = _readings(observations)
    prior = _prior(prior_mean, prior_scale, prior_weight, prior_df)
    return tuple(_estimates(values, prior))


@_equation("EQ-MEAS-PLAN-082")
def _log_numerators(values: Sequence[float], prior: _Prior) -> list[float]:
    """Return ``A_n``, the log of the predictable plug-in likelihood.

    Args:
        values: Readings.
        prior: The declared prior.

    Returns:
        ``A_1, ..., A_n`` with ``A_n = sum_i log N(X_i; m_{i-1}, s2_{i-1})``;
        the residual ``X_i - m_{i-1}`` is formed from deviations, not from
        the rounded ``m_{i-1}``.

    Raises:
        ValueError: If a sum is not representable as a float.

    References:
        [EQ-MEAS-PLAN-082].

    """
    out: list[float] = []
    acc = 0.0
    for x, (shift, s2) in zip(values, _centred_estimates(values, prior), strict=True):
        residual = (x - prior.mean) - shift
        acc += -0.5 * (_LOG_2PI + math.log(s2)) - residual * residual / (2.0 * s2)
        if not math.isfinite(acc):
            raise ValueError(
                "the log-likelihood of a reading is not representable; express "
                "the readings and the prior in a smaller unit"
            )
        out.append(acc)
    return out


@_equation("EQ-MEAS-PLAN-082")
@_scientific_method(
    "uncertis.universal_t_log_numerator",
    operation="stats.inference.e_process_numerator",
)
def universal_t_log_numerator(
    observations: Sequence[float],
    *,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
) -> tuple[float, ...]:
    """Return the log predictable plug-in likelihood after each reading.

    ``A_n = sum_{i<=n} log N(X_i; m_{i-1}, s2_{i-1})``, the numerator of the
    e-value, which does not depend on the null mean [EQ-MEAS-PLAN-082].

    Args:
        observations: Readings in time order, at least one.
        prior_mean: Prior mean of the readings.
        prior_scale: Prior standard deviation, positive.
        prior_weight: Weight of the prior mean in readings, positive.
        prior_df: Degrees of freedom of the prior variance, positive.

    Returns:
        ``A_1, ..., A_n``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-082].

    """
    values = _readings(observations)
    prior = _prior(prior_mean, prior_scale, prior_weight, prior_df)
    return tuple(_log_numerators(values, prior))


@_equation("EQ-MEAS-PLAN-082")
@_scientific_method(
    "uncertis.universal_t_log_e_process", operation="stats.inference.log_e_process"
)
def universal_t_log_e_process(
    observations: Sequence[float],
    mu0: float = 0.0,
    *,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
) -> tuple[float, ...]:
    """Return ``log E_n`` of the universal-inference e-process.

    ``log E_n = A_n + (n/2) log(2 pi e V_n / n)`` with ``V_n = sum (X_i -
    mu_0)^2``; it is ``-inf`` when every reading equals ``mu_0`` (the
    maximised null likelihood is then infinite). Under ``N(mu_0, sigma^2)``
    for any ``sigma > 0``, ``E[E_n] <= 1`` and ``P(E_n >= 1/alpha for some
    n) <= alpha`` [EQ-MEAS-PLAN-082] (derived here).

    Args:
        observations: Readings in time order, at least one.
        mu0: Null mean.
        prior_mean: Prior mean of the readings.
        prior_scale: Prior standard deviation, positive.
        prior_weight: Weight of the prior mean in readings, positive.
        prior_df: Degrees of freedom of the prior variance, positive.

    Returns:
        ``log E_1, ..., log E_n``.

    Raises:
        ValueError: If an argument is outside its domain, or a deviation,
            a sum of squares or a log-likelihood is not representable as a
            float (readings of magnitude beyond about ``1e150``).

    References:
        [EQ-MEAS-PLAN-082].

    """
    values = _readings(observations)
    centre = require_finite_real(mu0, name="mu0")
    prior = _prior(prior_mean, prior_scale, prior_weight, prior_df)
    scaled, exponent = _scaled_deviations(values, centre)
    shift_log = 2.0 * exponent * math.log(2.0)
    out: list[float] = []
    v = 0.0
    differs = False
    for n, (x, d, a) in enumerate(
        zip(values, scaled, _log_numerators(values, prior), strict=True), start=1
    ):
        v += d * d
        differs = differs or x != centre
        if not differs:
            out.append(-math.inf)
        elif v <= 0.0:
            raise ValueError(
                "the readings before the first deviation from mu0 are too small "
                "compared with the later ones to be scaled together with them"
            )
        else:
            out.append(a + 0.5 * n * (_LOG_2PIE + math.log(v / n) + shift_log))
    return tuple(out)


@dataclass(frozen=True)
class UniversalTProcess:
    """The universal-inference e-process with its stopping decision.

    Args:
        null_mean: The null mean ``mu_0``.
        alpha: Level of the stopping rule ``E_n >= 1/alpha``.
        log_e_values: ``log E_n`` for ``n = 1, ..., N``.
        stop_index: First ``n`` with ``E_n >= 1/alpha`` (1-based), or
            ``None`` if the threshold was never reached.
        anytime_p_value: ``min(1, 1 / max_k E_k)``, an anytime-valid p-value.

    References:
        [EQ-MEAS-PLAN-082].

    """

    null_mean: float
    alpha: float
    log_e_values: tuple[float, ...]
    stop_index: int | None
    anytime_p_value: float

    @property
    @_equation("EQ-MEAS-PLAN-082")
    def rejects(self) -> bool:
        """Return whether the null was rejected at some ``n``.

        Returns:
            ``True`` when ``stop_index`` is set.

        References:
            [EQ-MEAS-PLAN-082]. No mathematical equation is evaluated.

        """
        return self.stop_index is not None


@_equation("EQ-MEAS-PLAN-082")
@_scientific_method(
    "uncertis.universal_t_e_process", operation="stats.inference.e_process_test"
)
def universal_t_e_process(
    observations: Sequence[float],
    *,
    null_mean: float,
    alpha: float = 0.05,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
) -> UniversalTProcess:
    """Return the e-process, its Ville stopping index and p-value.

    Stopping at the first ``n`` with ``E_n >= 1/alpha`` has type I error at
    most ``alpha`` at any stopping time, for any unknown variance, and
    ``min(1, 1/max_k E_k)`` is an anytime-valid p-value (Ville's inequality
    applied to the dominating martingale of [EQ-MEAS-PLAN-082]).

    Args:
        observations: Readings in time order, at least one.
        null_mean: Null mean ``mu_0``.
        alpha: Level in ``(0, 1)``.
        prior_mean: Prior mean of the readings.
        prior_scale: Prior standard deviation, positive.
        prior_weight: Weight of the prior mean in readings, positive.
        prior_df: Degrees of freedom of the prior variance, positive.

    Returns:
        The log e-values, the stopping index and the anytime p-value.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-082].

    """
    level = _open_alpha(alpha)
    logs = universal_t_log_e_process(
        observations,
        null_mean,
        prior_mean=prior_mean,
        prior_scale=prior_scale,
        prior_weight=prior_weight,
        prior_df=prior_df,
    )
    threshold = math.log(1.0 / level)
    stop = next((n for n, v in enumerate(logs, start=1) if v >= threshold), None)
    top = max(logs)
    p_value = 1.0 if top <= 0.0 else min(1.0, math.exp(-top))
    return UniversalTProcess(float(null_mean), level, logs, stop, p_value)


@_equation("EQ-MEAS-PLAN-083")
@_scientific_method(
    "uncertis.universal_t_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def universal_t_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    *,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the closed-form confidence sequence of the e-process.

    ``{mu_0 : E_n(mu_0) < 1/alpha} = xbar_n +- sqrt((B_n - SS_n) / n)`` with
    ``SS_n = sum (X_i - xbar_n)^2`` and ``B_n = n exp((2/n)(log(1/alpha) -
    A_n)) / (2 pi e)`` (derived here, [EQ-MEAS-PLAN-083]). It covers the mean
    at all times with probability at least ``1 - alpha`` for any unknown
    variance. The result is a :class:`BettingSequence` so that it can be
    compared with :func:`gaussian_t_confidence_sequence`. The mean and the
    sum of squares are updated from deviations about the first reading, so
    the bounds follow an offset of the readings (with the prior mean moved
    by the same amount) to the rounding of the bounds themselves.

    Args:
        observations: Readings in time order, at least one.
        alpha: Level in ``(0, 1)``.
        prior_mean: Prior mean of the readings (not the null mean).
        prior_scale: Prior standard deviation, positive.
        prior_weight: Weight of the prior mean in readings, positive.
        prior_df: Degrees of freedom of the prior variance, positive.
        running_intersection: Intersect the intervals over time.

    Returns:
        The confidence sequence.

    Raises:
        ValueError: If an argument is outside its domain, or a deviation,
            a sum of squares or a log-likelihood is not representable as a
            float (readings of magnitude beyond about ``1e150``).

    References:
        [EQ-MEAS-PLAN-083].

    """
    level = _open_alpha(alpha)
    values = _readings(observations)
    prior = _prior(prior_mean, prior_scale, prior_weight, prior_df)
    log_a = _log_numerators(values, prior)
    lows: list[float] = []
    ups: list[float] = []
    lo_run = -math.inf
    up_run = math.inf
    reference = values[0]
    mean_dev = 0.0
    ss = 0.0
    for n, (x, a) in enumerate(zip(values, log_a, strict=True), start=1):
        dev = x - reference
        delta = dev - mean_dev
        mean_dev += delta / n
        ss += delta * (dev - mean_dev)
        mean = reference + mean_dev
        log_b = math.log(n) - _LOG_2PIE + (2.0 / n) * (math.log(1.0 / level) - a)
        radius = math.inf
        if log_b < 700.0:
            gap = math.exp(log_b) - ss
            radius = math.sqrt(max(gap, 0.0) / n)
        lo, up = mean - radius, mean + radius
        if running_intersection:
            lo_run = max(lo_run, lo)
            up_run = min(up_run, up)
            lo, up = lo_run, up_run
        lows.append(lo)
        ups.append(up)
    return BettingSequence(
        "universal-inference-t",
        level,
        tuple(lows),
        tuple(ups),
        (),
        None,
        running_intersection,
    )


@dataclass(frozen=True)
class UniversalTStudy:
    """Seeded comparison of the universal-inference and the t sequences.

    Args:
        true_mean: Mean of the simulated readings.
        null_mean: Null mean ``mu_0``.
        sigma: Standard deviation of the readings.
        horizon: Readings per replication.
        replications: Number of simulated sequences.
        alpha: Level.
        seed: Seed of the generator.
        universal_rejection_rate: Share of sequences whose universal
            e-process reached ``1/alpha`` by ``horizon`` (type I error when
            ``true_mean == null_mean``, power otherwise).
        t_rejection_rate: The same for the scale-invariant t martingale.
        rejection_mcse: Largest binomial standard error of the two rates.
        universal_coverage: Share of sequences whose confidence sequence
            contained ``true_mean`` at every time up to ``horizon``.
        t_coverage: The same for the t confidence sequence.
        coverage_mcse: Largest binomial standard error of the two coverages.
        universal_mean_stop: Mean first crossing time over the sequences
            that crossed, or ``nan``.
        t_mean_stop: The same for the t martingale.
        universal_mean_width: Mean width of the universal sequence at
            ``horizon`` (over finite widths).
        t_mean_width: Mean width of the t sequence at ``horizon``.

    References:
        [EQ-MEAS-PLAN-084].

    """

    true_mean: float
    null_mean: float
    sigma: float
    horizon: int
    replications: int
    alpha: float
    seed: int
    universal_rejection_rate: float
    t_rejection_rate: float
    rejection_mcse: float
    universal_coverage: float
    t_coverage: float
    coverage_mcse: float
    universal_mean_stop: float
    t_mean_stop: float
    universal_mean_width: float
    t_mean_width: float


@_equation("EQ-MEAS-PLAN-084")
def _mean_or_nan(values: Sequence[float]) -> float:
    """Return the mean of ``values`` or ``nan`` when empty.

    Args:
        values: The sample.

    Returns:
        The mean.

    References:
        [EQ-MEAS-PLAN-084]. No mathematical equation is evaluated.

    """
    return math.fsum(values) / len(values) if values else math.nan


@_equation("EQ-MEAS-PLAN-082")
@_equation("EQ-MEAS-PLAN-083")
@_equation("EQ-MEAS-PLAN-084")
@_scientific_method(
    "uncertis.simulate_universal_t_study",
    operation="stats.inference.sequential_test_study",
)
def simulate_universal_t_study(
    true_mean: float,
    null_mean: float,
    sigma: float,
    horizon: int,
    *,
    alpha: float = 0.05,
    replications: int = 1000,
    seed: int = 0,
    prior_mean: float = 0.0,
    prior_scale: float = 1.0,
    prior_weight: float = 1.0,
    prior_df: float = 1.0,
) -> UniversalTStudy:
    """Simulate both sequences on normal readings and compare them.

    Each replication draws ``horizon`` readings from ``N(true_mean,
    sigma^2)`` from ``random.Random(seed)`` and records whether the
    universal-inference e-process and the t martingale of
    :func:`gaussian_t_log_e_process` (scale ``c = 1``) crossed ``1/alpha`` for
    the null mean, whether each confidence sequence kept the true mean in
    all of its intervals, the first crossing times and the final widths.
    With ``true_mean == null_mean`` the rejection rates estimate the type I
    error, which Ville's inequality bounds by ``alpha`` for both.

    Args:
        true_mean: Mean of the readings.
        null_mean: Null mean ``mu_0``.
        sigma: Standard deviation of the readings, positive.
        horizon: Readings per replication, at least two.
        alpha: Level in ``(0, 1)``.
        replications: Number of sequences, at least 10.
        seed: Seed of the generator.
        prior_mean: Prior mean of the universal estimate.
        prior_scale: Prior standard deviation of the universal estimate.
        prior_weight: Prior weight of the universal estimate.
        prior_df: Prior degrees of freedom of the universal estimate.

    Returns:
        The rates, coverages, crossing times and widths.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-084], [EQ-MEAS-PLAN-082], [EQ-MEAS-PLAN-083].

    """
    mu = require_finite_real(true_mean, name="true_mean")
    mu0 = require_finite_real(null_mean, name="null_mean")
    sd = _positive(sigma, "sigma")
    n = _count(horizon, "horizon", 2)
    level = _open_alpha(alpha)
    reps = _count(replications, "replications", 10)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must be at most {_MAX_REPLICATIONS}")
    prior = _prior(prior_mean, prior_scale, prior_weight, prior_df)
    threshold = math.log(1.0 / level)
    rng = seeded_generator(seed)
    u_rej = t_rej = u_cov = t_cov = 0
    u_stops: list[float] = []
    t_stops: list[float] = []
    u_widths: list[float] = []
    t_widths: list[float] = []
    for _ in range(reps):
        x = [rng.gauss(mu, sd) for _ in range(n)]
        logs = universal_t_log_e_process(
            x,
            mu0,
            prior_mean=prior.mean,
            prior_scale=prior.scale,
            prior_weight=prior.weight,
            prior_df=prior.df,
        )
        stop = next((k for k, v in enumerate(logs, start=1) if v >= threshold), None)
        if stop is not None:
            u_rej += 1
            u_stops.append(float(stop))
        t_logs = gaussian_t_log_e_process(x, mu0)
        t_stop = next(
            (k for k, v in enumerate(t_logs, start=1) if v >= threshold), None
        )
        if t_stop is not None:
            t_rej += 1
            t_stops.append(float(t_stop))
        u_cs = universal_t_confidence_sequence(
            x,
            level,
            prior_mean=prior.mean,
            prior_scale=prior.scale,
            prior_weight=prior.weight,
            prior_df=prior.df,
        )
        t_cs = gaussian_t_confidence_sequence(x, level)
        u_cov += u_cs.covers(mu)
        t_cov += t_cs.covers(mu)
        width_u = u_cs.widths[-1]
        width_t = t_cs.widths[-1]
        if math.isfinite(width_u):
            u_widths.append(width_u)
        if math.isfinite(width_t):
            t_widths.append(width_t)

    def _se(p: float) -> float:
        """Return the binomial standard error at proportion ``p``.

        Args:
            p: Proportion.

        Returns:
            ``sqrt(p (1 - p) / reps)``.

        References:
            [EQ-MEAS-PLAN-010].

        """
        return math.sqrt(p * (1.0 - p) / reps)

    rates = (u_rej / reps, t_rej / reps)
    covers = (u_cov / reps, t_cov / reps)
    return UniversalTStudy(
        mu,
        mu0,
        sd,
        n,
        reps,
        level,
        seed,
        rates[0],
        rates[1],
        max(_se(rates[0]), _se(rates[1])),
        covers[0],
        covers[1],
        max(_se(covers[0]), _se(covers[1])),
        _mean_or_nan(u_stops),
        _mean_or_nan(t_stops),
        _mean_or_nan(u_widths),
        _mean_or_nan(t_widths),
    )
