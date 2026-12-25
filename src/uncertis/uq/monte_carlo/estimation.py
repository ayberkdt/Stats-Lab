"""Basic Monte Carlo estimators with uncertainty and cost metadata."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import coerce_finite_sample
from uncertis.core._checks import integer_at_least, seeded_generator
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_finite_real,
    require_non_negative_integer,
    require_probability,
)
from uncertis.stats.descriptive.streaming import (
    ExceedanceCounter,
    RunningMoments,
    run_until,
)
from uncertis.stats.inference import (
    ConfidenceInterval,
    normal_mean_confidence_interval,
    wilson_score_interval,
)


@dataclass(frozen=True, slots=True)
class MonteCarloEstimate:
    """A sample-mean estimate with sampling uncertainty and work count.

    Args:
        estimate: Finite sample mean or scaled integral estimate.
        sample_variance: Non-negative unbiased variance of sampled contributions.
        standard_error: Non-negative estimated standard deviation of the mean.
        confidence_interval: Two-sided normal-approximation interval.
        sample_size: Number of independent sampled contributions.
        evaluations: Number of integrand or model evaluations charged.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4].

    """

    estimate: float
    sample_variance: float
    standard_error: float
    confidence_interval: ConfidenceInterval
    sample_size: int
    evaluations: int

    @_equation("EQ-MC-MEAN-001")
    @_equation("EQ-MC-SE-001")
    @_source("REF-ROBERT-CASELLA-2004", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate estimate, uncertainty, sample-size, and cost invariants.

        Raises:
            TypeError: If a field has an invalid type.
            ValueError: If a numerical field has an invalid domain.

        References:
            [EQ-MC-MEAN-001], [EQ-MC-SE-001], [REF-ROBERT-CASELLA-2004].

        """
        estimate = require_finite_real(self.estimate, name="estimate")
        variance = require_non_negative_finite_real(
            self.sample_variance, name="sample_variance"
        )
        standard_error = require_non_negative_finite_real(
            self.standard_error, name="standard_error"
        )
        sample_size = require_non_negative_integer(
            self.sample_size, name="sample_size"
        )
        evaluations = require_non_negative_integer(
            self.evaluations, name="evaluations"
        )
        if sample_size < 2:
            raise ValueError("sample_size must be at least two")
        if evaluations < sample_size:
            raise ValueError("evaluations must not be below sample_size")
        if not isinstance(self.confidence_interval, ConfidenceInterval):
            raise TypeError("confidence_interval must be a ConfidenceInterval")
        object.__setattr__(self, "estimate", estimate)
        object.__setattr__(self, "sample_variance", variance)
        object.__setattr__(self, "standard_error", standard_error)
        object.__setattr__(self, "sample_size", sample_size)
        object.__setattr__(self, "evaluations", evaluations)


@dataclass(frozen=True, slots=True)
class ProbabilityEstimate:
    """A Bernoulli-event probability estimate with Wilson uncertainty.

    Args:
        probability: Empirical success proportion.
        standard_error: Plug-in Bernoulli standard error.
        confidence_interval: Wilson score interval.
        successes: Number of observed events.
        trials: Positive total sample count.
        evaluations: Number of event/model evaluations charged.

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3], [REF-WILSON-1927].

    """

    probability: float
    standard_error: float
    confidence_interval: ConfidenceInterval
    successes: int
    trials: int
    evaluations: int

    @_equation("EQ-MC-PROB-001")
    @_source("REF-WILSON-1927", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the probability estimate and count invariants.

        Raises:
            TypeError: If a field has an invalid type.
            ValueError: If probabilities, errors, or counts are invalid.

        References:
            [EQ-MC-PROB-001], [REF-WILSON-1927].

        """
        probability = require_probability(self.probability, name="probability")
        standard_error = require_non_negative_finite_real(
            self.standard_error, name="standard_error"
        )
        successes = require_non_negative_integer(self.successes, name="successes")
        trials = require_non_negative_integer(self.trials, name="trials")
        evaluations = require_non_negative_integer(
            self.evaluations, name="evaluations"
        )
        if trials == 0:
            raise ValueError("trials must be positive")
        if successes > trials:
            raise ValueError("successes must not exceed trials")
        if evaluations < trials:
            raise ValueError("evaluations must not be below trials")
        if not isinstance(self.confidence_interval, ConfidenceInterval):
            raise TypeError("confidence_interval must be a ConfidenceInterval")
        object.__setattr__(self, "probability", probability)
        object.__setattr__(self, "standard_error", standard_error)
        object.__setattr__(self, "successes", successes)
        object.__setattr__(self, "trials", trials)
        object.__setattr__(self, "evaluations", evaluations)


@_equation("EQ-MC-MEAN-001")
@_equation("EQ-MC-SE-001")
@_equation("EQ-MC-VAR-001")
@_source("REF-ROBERT-CASELLA-2004", where="Chapters 3-4", relation="background")
@_scientific_method("uncertis.estimate_mean", operation="uq.monte_carlo.mean_estimate")
def estimate_mean(
    values: Iterable[object], *, confidence: float = 0.95
) -> MonteCarloEstimate:
    """Estimate an expectation by a sample mean.

    Args:
        values: At least two finite sampled contributions.
        confidence: Nominal normal-approximation confidence in ``(0, 1)``.

    Returns:
        Mean, unbiased sample variance, standard error, interval, and cost.

    Raises:
        TypeError: If observations or confidence have invalid types.
        ValueError: If the sample, variation, or confidence is invalid.

    Equation:
        [EQ-MC-MEAN-001], [EQ-MC-VAR-001], [EQ-MC-SE-001].

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4].

    """
    sample = coerce_finite_sample(values)
    if len(sample) < 2:
        raise ValueError("Monte Carlo estimation requires at least two values")
    variance = statistics.variance(sample)
    if variance == 0.0:
        center = math.fsum(sample) / len(sample)
        checked_confidence = require_probability(confidence, name="confidence")
        if checked_confidence in (0.0, 1.0):
            raise ValueError("confidence must be strictly between zero and one")
        interval = ConfidenceInterval(
            center,
            center,
            checked_confidence,
            "degenerate Monte Carlo mean",
        )
    else:
        interval = normal_mean_confidence_interval(
            sample,
            confidence=confidence,
        )
    estimate = math.fsum(sample) / len(sample)
    standard_error = math.sqrt(variance / len(sample))
    return MonteCarloEstimate(
        estimate,
        variance,
        standard_error,
        interval,
        len(sample),
        len(sample),
    )


@_equation("EQ-MC-PROB-001")
@_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
@_source(
    "REF-WILSON-1927",
    where="pp. 209–210 (improved probable inference)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.estimate_probability", operation="uq.monte_carlo.probability_estimate"
)
def estimate_probability(
    events: Iterable[bool], *, confidence: float = 0.95
) -> ProbabilityEstimate:
    """Estimate an event probability from Bernoulli indicators.

    The indicators are counted in one pass and never stored, so ``events``
    may be a long generator.

    Args:
        events: Non-empty iterable containing exact Boolean indicators.
        confidence: Nominal Wilson-interval confidence in ``(0, 1)``.

    Returns:
        Empirical probability, plug-in standard error, Wilson interval, and cost.

    Raises:
        TypeError: If an item is not exactly Boolean.
        ValueError: If the iterable is empty or confidence is invalid.

    Equation:
        [EQ-MC-PROB-001].

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3], [REF-WILSON-1927].

    """
    counter = ExceedanceCounter()
    for index, event in enumerate(events):
        if not isinstance(event, bool):
            raise TypeError(f"events[{index}] must be Boolean")
        counter.push(event)
    if counter.trials == 0:
        raise ValueError("events must contain at least one indicator")
    trials = counter.trials
    successes = counter.events
    probability = successes / trials
    standard_error = math.sqrt(probability * (1.0 - probability) / trials)
    return ProbabilityEstimate(
        probability,
        standard_error,
        wilson_score_interval(successes, trials, confidence=confidence),
        successes,
        trials,
        trials,
    )


@_equation("EQ-MC-MEAN-001")
@_equation("EQ-MC-SE-001")
@_equation("EQ-STAT-STREAM-001")
@_equation("EQ-STAT-STREAM-007")
@_source("REF-ROBERT-CASELLA-2004", where="Chapters 3-4", relation="background")
@_source("REF-WELFORD-1962", where=None, relation="background")
@_scientific_method(
    "uncertis.estimate_mean_streaming", operation="uq.mc.streaming_mean_estimate"
)
def estimate_mean_streaming(
    source: Iterable[float] | Callable[[], float],
    *,
    max_samples: int,
    target_relative_error: float | None = None,
    min_samples: int = 100,
    check_every: int = 100,
    confidence: float = 0.95,
) -> MonteCarloEstimate:
    """Estimate an expectation in one pass without storing the samples.

    Draws from a zero-argument sampler or an iterable into a
    :class:`uncertis.stats.descriptive.RunningMoments` accumulator. Without a
    target exactly ``max_samples`` draws are made (fewer if an iterable ends);
    with ``target_relative_error`` sampling stops at the first check where
    ``SE / |mean|`` meets the target (see :func:`uncertis.stats.descriptive.run_until`
    for the stopping rule and its slight optimism). The interval is the normal
    approximation ``mean +- z SE``.

    Args:
        source: Zero-argument sampler or iterable of finite real samples.
        max_samples: Maximum number of draws, at least ``min_samples``.
        target_relative_error: Optional positive relative standard-error target.
        min_samples: Draws before the first stopping check, at least two.
        check_every: Positive number of draws between stopping checks.
        confidence: Nominal normal-approximation confidence in ``(0, 1)``.

    Returns:
        Mean, unbiased variance, standard error, interval, and work count.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If arguments have invalid domains or fewer than two
            samples were available.

    Equation:
        [EQ-MC-MEAN-001], [EQ-MC-SE-001], [EQ-STAT-STREAM-001],
        [EQ-STAT-STREAM-007].

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4], [REF-WELFORD-1962].

    """
    integer_at_least(min_samples, "min_samples", 0)
    integer_at_least(check_every, "check_every", 0)
    checked_confidence = require_probability(confidence, name="confidence")
    if checked_confidence in (0.0, 1.0):
        raise ValueError("confidence must be strictly between zero and one")
    if target_relative_error is None:
        maximum = require_non_negative_integer(max_samples, name="max_samples")
        if maximum < 2:
            raise ValueError("max_samples must be at least two")
        moments = RunningMoments()
        if callable(source):
            for _ in range(maximum):
                moments.push(source())
        else:
            for value in source:
                moments.push(value)
                if moments.count >= maximum:
                    break
        if moments.count < 2:
            raise ValueError("source yielded fewer than two samples")
    else:
        moments = run_until(
            source,
            target_relative_error=target_relative_error,
            max_samples=max_samples,
            min_samples=min_samples,
            check_every=check_every,
        ).moments
    center = moments.mean
    standard_error = moments.standard_error()
    critical = statistics.NormalDist().inv_cdf(0.5 + 0.5 * checked_confidence)
    half_width = critical * standard_error
    interval = ConfidenceInterval(
        center - half_width,
        center + half_width,
        checked_confidence,
        "streaming normal approximation with estimated standard deviation",
    )
    return MonteCarloEstimate(
        center,
        moments.variance(ddof=1),
        standard_error,
        interval,
        moments.count,
        moments.count,
    )


@_equation("EQ-MC-INT-001")
@_source("REF-ROBERT-CASELLA-2004", where="Chapter 3", relation="background")
@_scientific_method(
    "uncertis.estimate_uniform_integral",
    operation="numerics.quadrature.interval_integral",
)
def estimate_uniform_integral(
    function: Callable[[float], float],
    lower: float,
    upper: float,
    *,
    sample_size: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> MonteCarloEstimate:
    """Estimate a finite-interval integral using uniform Monte Carlo.

    Args:
        function: Scalar integrand returning finite real values.
        lower: Finite lower integration bound.
        upper: Finite upper bound greater than ``lower``.
        sample_size: Number of independent uniform evaluations, at least two.
        seed: Optional seed for a call-local pseudo-random generator.
        confidence: Nominal normal-approximation confidence in ``(0, 1)``.

    Returns:
        Integral estimate with contribution variance, standard error, and cost.

    Raises:
        TypeError: If arguments or integrand results have invalid types.
        ValueError: If bounds, sample size, values, or confidence are invalid.

    Equation:
        [EQ-MC-INT-001].

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3].

    """
    if not callable(function):
        raise TypeError("function must be callable")
    checked_lower = require_finite_real(lower, name="lower")
    checked_upper = require_finite_real(upper, name="upper")
    checked_size = require_non_negative_integer(sample_size, name="sample_size")
    if checked_upper <= checked_lower:
        raise ValueError("upper must be greater than lower")
    if checked_size < 2:
        raise ValueError("sample_size must be at least two")
    width = checked_upper - checked_lower
    generator = seeded_generator(seed)
    contributions = tuple(
        width
        * require_finite_real(
            function(generator.uniform(checked_lower, checked_upper)),
            name=f"function(sample {index})",
        )
        for index in range(checked_size)
    )
    return estimate_mean(contributions, confidence=confidence)


@_equation("EQ-MC-ROOTN-001")
@_source("REF-ROBERT-CASELLA-2004", where="Chapters 3-4", relation="background")
@_scientific_method(
    "uncertis.convergence_trace", operation="uq.mc.convergence_monitoring"
)
def convergence_trace(
    values: Iterable[object],
    checkpoints: Iterable[int],
    *,
    confidence: float = 0.95,
) -> tuple[MonteCarloEstimate, ...]:
    """Compute nested-prefix Monte Carlo estimates at explicit checkpoints.

    Args:
        values: Finite sampled contributions materialized once.
        checkpoints: Strictly increasing sample sizes, each at least two and no
            greater than the available number of values.
        confidence: Nominal normal-approximation confidence in ``(0, 1)``.

    Returns:
        Estimate sequence whose work counts equal the requested checkpoints.

    Raises:
        TypeError: If values or checkpoints have invalid types.
        ValueError: If checkpoints are empty, unordered, or outside bounds.

    Equation:
        [EQ-MC-ROOTN-001].

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4].

    """
    sample = coerce_finite_sample(values)
    checked: list[int] = []
    for index, checkpoint in enumerate(checkpoints):
        value = require_non_negative_integer(
            checkpoint, name=f"checkpoints[{index}]"
        )
        if value < 2:
            raise ValueError("each checkpoint must be at least two")
        if checked and value <= checked[-1]:
            raise ValueError("checkpoints must be strictly increasing")
        if value > len(sample):
            raise ValueError("checkpoint exceeds available sample size")
        checked.append(value)
    if not checked:
        raise ValueError("checkpoints must not be empty")
    return tuple(
        estimate_mean(sample[:checkpoint], confidence=confidence)
        for checkpoint in checked
    )
