"""Explicit confidence-interval procedures with named assumptions."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import coerce_finite_sample
from uncertis.core._checks import confidence_probability as _confidence_level
from uncertis.core._scalar import zero_failure_size
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
    require_probability,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions._special import regularized_beta
from uncertis.stats.distributions.location_scale.normal import Normal
from uncertis.stats.inference.testing._hypothesis import t_critical

_STANDARD_NORMAL = Normal(0.0, 1.0)


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """A two-sided numerical confidence interval and its construction label.

    Args:
        lower: Finite lower endpoint.
        upper: Finite upper endpoint not below ``lower``.
        confidence: Nominal confidence level strictly between zero and one.
        method: Non-empty method label describing the interval construction.

    References:
        [REF-CASELLA-BERGER-2002, Chapter 9].

    """

    lower: float
    upper: float
    confidence: float
    method: str

    @_source("REF-CASELLA-BERGER-2002", where="Chapter 9", relation="background")
    def __post_init__(self) -> None:
        """Validate endpoints, confidence level, and method label.

        Raises:
            TypeError: If fields have invalid types.
            ValueError: If endpoints, confidence, or label have invalid domains.

        References:
            [REF-CASELLA-BERGER-2002, Chapter 9]. No equation is evaluated.

        """
        lower = require_finite_real(self.lower, name="lower")
        upper = require_finite_real(self.upper, name="upper")
        confidence = _confidence_level(self.confidence)
        if upper < lower:
            raise ValueError("upper must not be below lower")
        if not isinstance(self.method, str):
            raise TypeError("method must be a string")
        if not self.method.strip():
            raise ValueError("method must not be empty")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "confidence", confidence)


@_equation("EQ-INF-CI-NMEAN-001")
@_source(
    "REF-CASELLA-BERGER-2002",
    where="Section 9.2.1, Example 9.2.1, p. 420",
    review="equation_read",
    relation="background",
    note=(
        "Gives the known-variance normal mean confidence interval by inversion "
        "of its z test."
    ),
)
@_scientific_method(
    "uncertis.normal_mean_confidence_interval",
    operation="stats.inference.mean_confidence_interval",
)
def normal_mean_confidence_interval(
    values: Iterable[object],
    *,
    confidence: float = 0.95,
    known_sigma: float | None = None,
) -> ConfidenceInterval:
    """Construct a z interval for a mean under explicit normal assumptions.

    When ``known_sigma`` is omitted, the sample standard deviation is inserted
    and the result is a large-sample normal approximation, not an exact
    Student-t interval.

    Args:
        values: Non-empty iterable of finite real observations.
        confidence: Nominal two-sided confidence level in ``(0, 1)``.
        known_sigma: Optional finite positive population standard deviation.

    Returns:
        Symmetric confidence interval around the sample mean.

    Raises:
        TypeError: If inputs have invalid types.
        ValueError: If sample, confidence, or scale domains are invalid.

    Equation:
        [EQ-INF-CI-NMEAN-001].

    References:
        [REF-CASELLA-BERGER-2002, Sections 9.2-9.3].

    """
    sample = coerce_finite_sample(values)
    checked_confidence = _confidence_level(confidence)
    if known_sigma is None:
        if len(sample) < 2:
            raise ValueError("estimated-scale interval requires at least two values")
        scale = statistics.stdev(sample)
        if scale == 0.0:
            raise ValueError("estimated-scale interval requires positive variation")
        method = "normal approximation with estimated standard deviation"
    else:
        scale = require_finite_real(known_sigma, name="known_sigma")
        if scale <= 0.0:
            raise ValueError("known_sigma must be positive")
        method = "normal z interval with known standard deviation"
    center = math.fsum(sample) / len(sample)
    critical = _STANDARD_NORMAL.isf(0.5 * (1.0 - checked_confidence))
    half_width = critical * scale / math.sqrt(len(sample))
    return ConfidenceInterval(
        center - half_width,
        center + half_width,
        checked_confidence,
        method,
    )


@_equation("EQ-INF-CI-WILSON-001")
@_source(
    "REF-WILSON-1927",
    where="pp. 209–210 (improved probable inference)",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.wilson_score_interval", operation="stats.inference.confidence_interval"
)
def wilson_score_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Construct a Wilson score interval for a binomial probability.

    Args:
        successes: Observed successes from zero through ``trials``.
        trials: Positive number of Bernoulli trials.
        confidence: Nominal two-sided confidence level in ``(0, 1)``.

    Returns:
        Wilson interval clipped to the probability domain.

    Raises:
        TypeError: If counts or confidence have invalid types.
        ValueError: If count or confidence domains are invalid.

    Equation:
        [EQ-INF-CI-WILSON-001].

    References:
        [REF-WILSON-1927].

    """
    checked_successes = require_non_negative_integer(successes, name="successes")
    checked_trials = require_non_negative_integer(trials, name="trials")
    checked_confidence = _confidence_level(confidence)
    if checked_trials == 0:
        raise ValueError("trials must be positive")
    if checked_successes > checked_trials:
        raise ValueError("successes must not exceed trials")
    estimate = checked_successes / checked_trials
    critical = _STANDARD_NORMAL.isf(0.5 * (1.0 - checked_confidence))
    squared = critical**2
    denominator = 1.0 + squared / checked_trials
    center = (estimate + squared / (2.0 * checked_trials)) / denominator
    half_width = (
        critical
        * math.sqrt(
            estimate * (1.0 - estimate) / checked_trials
            + squared / (4.0 * checked_trials**2)
        )
        / denominator
    )
    lower = 0.0 if checked_successes == 0 else max(0.0, center - half_width)
    upper = (
        1.0 if checked_successes == checked_trials else min(1.0, center + half_width)
    )
    return ConfidenceInterval(
        lower,
        upper,
        checked_confidence,
        "Wilson score interval",
    )


@_equation("EQ-DIST-T-001")
@_equation("EQ-INF-CI-TMEAN-001")
@_source(
    "REF-CASELLA-BERGER-2002",
    where="Section 9.2.2, Example 9.2.10, pp. 429-430",
    review="equation_read",
    relation="background",
    note=(
        "Gives the normal sample mean pivot with unknown variance and its "
        "inversion to the Student-t interval."
    ),
)
@_source("REF-STUDENT-1908", where=None, relation="background")
@_scientific_method(
    "uncertis.student_t_mean_confidence_interval",
    operation="stats.inference.confidence_interval",
)
def student_t_mean_confidence_interval(
    values: Iterable[object],
    *,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Construct the exact Student-t confidence interval for a normal mean.

    Unlike the estimated-scale branch of
    :func:`normal_mean_confidence_interval`, this interval uses the
    ``t_{n-1}`` critical value, so its coverage is exact for independent
    normal observations of any size ``n >= 2``. The confidence level is a
    property of the procedure over repeated samples; it is not the
    probability that this particular interval contains the mean.

    Args:
        values: Iterable of at least two finite real observations.
        confidence: Nominal two-sided confidence level in ``(0, 1)``.

    Returns:
        Interval ``x_bar +- t_{n-1, 1-alpha/2} s / sqrt(n)``.

    Raises:
        TypeError: If inputs have invalid types.
        ValueError: If fewer than two values, zero variation, or an invalid
            confidence level is supplied.

    Equation:
        [EQ-INF-CI-TMEAN-001], [EQ-DIST-T-001].

    References:
        [REF-STUDENT-1908], [REF-CASELLA-BERGER-2002, Chapter 9].

    """
    sample = coerce_finite_sample(values)
    checked_confidence = _confidence_level(confidence)
    if len(sample) < 2:
        raise ValueError("Student-t interval requires at least two values")
    scale = statistics.stdev(sample)
    if scale == 0.0:
        raise ValueError("Student-t interval requires positive variation")
    center = math.fsum(sample) / len(sample)
    critical = -t_critical(0.5 * (1.0 - checked_confidence), len(sample) - 1)
    half_width = critical * scale / math.sqrt(len(sample))
    return ConfidenceInterval(
        center - half_width,
        center + half_width,
        checked_confidence,
        "Student-t interval for a normal mean",
    )


@_equation("EQ-INF-CI-CP-001")
@_equation("EQ-NUM-BETA-001")
@_source("REF-AGRESTI-2013", where="Chapter 1", relation="background")
@_source(
    "REF-CLOPPER-PEARSON-1934",
    where="Section (1), pp. 405-407, Eqs. (4)-(5) and p. 407, item (2)",
    review="equation_read",
    relation="background",
    note=(
        "Gives central confidence limits by inversion of the two inclusive "
        "binomial tails."
    ),
)
@_scientific_method(
    "uncertis.clopper_pearson_interval",
    operation="stats.inference.binomial_proportion_interval",
)
def clopper_pearson_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Construct the Clopper-Pearson exact interval for a binomial probability.

    The interval inverts two one-sided exact binomial tests, so its coverage
    is at least the nominal level for every true probability (it is
    conservative because the binomial law is discrete).

    Args:
        successes: Observed successes from zero through ``trials``.
        trials: Positive number of Bernoulli trials.
        confidence: Nominal two-sided confidence level in ``(0, 1)``.

    Returns:
        ``[B(alpha/2; x, n-x+1), B(1-alpha/2; x+1, n-x)]`` with beta quantiles
        ``B``, using ``0`` for ``x = 0`` and ``1`` for ``x = n``.

    Raises:
        TypeError: If counts or confidence have invalid types.
        ValueError: If count or confidence domains are invalid.

    Equation:
        [EQ-INF-CI-CP-001], [EQ-NUM-BETA-001].

    References:
        [REF-CLOPPER-PEARSON-1934], [REF-AGRESTI-2013, Chapter 1].

    """
    checked_successes = require_non_negative_integer(successes, name="successes")
    checked_trials = require_non_negative_integer(trials, name="trials")
    checked_confidence = _confidence_level(confidence)
    if checked_trials == 0:
        raise ValueError("trials must be positive")
    if checked_successes > checked_trials:
        raise ValueError("successes must not exceed trials")
    alpha = 1.0 - checked_confidence
    if checked_successes == 0:
        lower = 0.0
    else:
        lower = _beta_quantile(
            0.5 * alpha,
            float(checked_successes),
            float(checked_trials - checked_successes + 1),
        )
    if checked_successes == checked_trials:
        upper = 1.0
    else:
        upper = _beta_quantile(
            1.0 - 0.5 * alpha,
            float(checked_successes + 1),
            float(checked_trials - checked_successes),
        )
    return ConfidenceInterval(
        lower, max(lower, upper), checked_confidence, "Clopper-Pearson exact interval"
    )


@_equation("EQ-INF-CI-CP-002")
@_equation("EQ-NUM-BETA-001")
@_source("REF-AGRESTI-2013", where="Chapter 1", relation="background")
@_source(
    "REF-CLOPPER-PEARSON-1934",
    where="Section (1), p. 406, Eqs. (4)-(5) and p. 407, item (2)",
    review="equation_read",
    relation="background",
    note=(
        "Gives two tail inversions, either of which can be used alone at the "
        "requested one-sided significance level."
    ),
)
@_scientific_method(
    "uncertis.clopper_pearson_bound",
    operation="stats.inference.binomial_one_sided_bound",
)
def clopper_pearson_bound(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
    side: Literal["upper", "lower"] = "upper",
) -> float:
    """Return the exact one-sided Clopper-Pearson limit of a binomial probability.

    The upper limit ``U`` satisfies ``P(X <= x; U) = 1 - confidence`` and the
    lower limit ``L`` satisfies ``P(X >= x; L) = 1 - confidence``, so
    ``P(p <= U) >= confidence`` and ``P(p >= L) >= confidence`` for every true
    probability (conservative because the binomial law is discrete). For
    ``confidence`` above one half the bound equals the endpoint of
    ``clopper_pearson_interval`` at the two-sided level
    ``2 * confidence - 1`` up to the root-search tolerance of the interval
    (the interval still uses the root search at the edges, so the relative
    gap there is about 9.7e-9 at ``n = 1e9`` and 3.2e-5 at ``n = 1e12``;
    the bound is the accurate one); at or below one half that interval does not exist
    while the bound does.

    The statement holds for ``trials`` independent identically distributed
    Bernoulli draws. It is not valid for weighted (importance-sampling) draws
    or for dependent draws such as the levels of a subset simulation.

    Args:
        successes: Observed successes from zero through ``trials``.
        trials: Positive number of Bernoulli trials.
        confidence: One-sided confidence level in ``(0, 1)``.
        side: ``"upper"`` for a limit that the probability stays below, or
            ``"lower"`` for a limit that it stays above.

    Returns:
        The beta quantile ``B(confidence; x + 1, n - x)`` for ``"upper"``
        (``1`` at ``x = n``) or ``B(1 - confidence; x, n - x + 1)`` for
        ``"lower"`` (``0`` at ``x = 0``). With no successes the upper limit
        is ``1 - (1 - confidence)^(1 / n)``; with all successes the lower
        limit is ``(1 - confidence)^(1 / n)``; these two closed forms are
        returned directly (through ``expm1`` and ``log1p``), so they keep
        full relative accuracy for very large ``n``. Other limits use a
        root search with an absolute tolerance of ``1e-15`` on the
        probability scale.

    Raises:
        TypeError: If counts or confidence have invalid types.
        ValueError: If count or confidence domains are invalid, ``trials`` is
            zero, or ``side`` is not ``"upper"`` or ``"lower"``.

    Equation:
        [EQ-INF-CI-CP-002], [EQ-NUM-BETA-001].

    References:
        [REF-CLOPPER-PEARSON-1934], [REF-AGRESTI-2013, Chapter 1].

    """
    checked_successes = require_non_negative_integer(successes, name="successes")
    checked_trials = require_non_negative_integer(trials, name="trials")
    checked_confidence = _confidence_level(confidence)
    if side not in ("upper", "lower"):
        raise ValueError("side must be 'upper' or 'lower'")
    if checked_trials == 0:
        raise ValueError("trials must be positive")
    if checked_successes > checked_trials:
        raise ValueError("successes must not exceed trials")
    log_alpha = math.log1p(-checked_confidence)
    if side == "upper":
        if checked_successes == checked_trials:
            return 1.0
        if checked_successes == 0:
            return -math.expm1(log_alpha / checked_trials)
        return _beta_quantile(
            checked_confidence,
            float(checked_successes + 1),
            float(checked_trials - checked_successes),
        )
    if checked_successes == 0:
        return 0.0
    if checked_successes == checked_trials:
        return math.exp(log_alpha / checked_trials)
    return _beta_quantile(
        1.0 - checked_confidence,
        float(checked_successes),
        float(checked_trials - checked_successes + 1),
    )


@_equation("EQ-INF-CI-ZERO-001")
@_source(
    "REF-CLOPPER-PEARSON-1934",
    where="Section (1), pp. 406-407, Eq. (4) and p. 407, item (2)",
    review="locator_checked",
    relation="background",
    note=(
        "At a count of zero the inversion reduces to a single binomial mass. "
        "The minimum sample-size calculation follows by rearrangement."
    ),
)
@_scientific_method(
    "uncertis.zero_failure_sample_size",
    operation="stats.testing.zero_failure_sample_planning",
)
def zero_failure_sample_size(confidence: float, violation_level: float) -> int:
    """Return the smallest ``n`` whose zero-failure upper bound is at most ``eps``.

    With no failures among ``n`` independent identically distributed Bernoulli
    trials, the one-sided Clopper-Pearson upper limit at confidence ``c`` is
    ``U(n) = 1 - (1 - c)^(1 / n)`` (see :func:`clopper_pearson_bound`). It
    decreases in ``n``, and ``U(n) <= eps`` if and only if
    ``n log(1 - eps) <= log(1 - c)``, that is
    ``n >= log(1 - c) / log(1 - eps)``. The function returns the smallest
    integer ``n`` satisfying this, evaluated with ``log1p`` so that a tiny
    ``eps`` or a confidence near one loses no precision; the integer found by
    the ceiling is then checked against both neighbours with the same
    inequality. When the product is within ``1e-9`` (relative) of ``log(1 -
    c)`` and ``n`` is at most 4096, the inequality ``(1 - eps)^n <= 1 - c`` is
    decided in exact rational arithmetic on the two floats, so an exact tie
    (for example ``eps = 1/4`` and ``c = 1 - 27/64``, which gives ``n = 3``) is
    accepted as the definition says. From ``n = 2^53`` on the floating-point
    product no longer separates consecutive integers: the ceiling of the
    quotient is returned without a neighbour search, and it is the answer to
    float resolution only (the result is then an approximation within a
    relative ``1e-15``).

    Observing no failure in ``n`` trials never shows that the failure
    probability is zero, only that it is at most ``U(n)`` with confidence
    ``c``. The statement needs independent identically distributed trials that
    were not used to choose or tune the design; with importance weights,
    adaptive stopping, or dependent draws it does not apply.
    :func:`~uncertis.engineering.reliability.success_run_sample_size` with reliability
    ``1 - eps`` returns the same ``n`` for ordinary ``eps``; it forms ``1 -
    eps`` in floating point first and so loses accuracy for very small ``eps``
    (at ``c = 0.999999``, ``eps = 1e-9`` it returns 13815510942 where the exact
    count is 13815510552). This function takes the violation level directly.

    Args:
        confidence: One-sided confidence level ``c`` in ``(0, 1)``.
        violation_level: Target violation probability ``eps`` in ``(0, 1)``.

    Returns:
        The smallest positive integer ``n``.

    Raises:
        TypeError: If an argument is not real.
        ValueError: If an argument is outside ``(0, 1)`` or not finite.

    Equation:
        [EQ-INF-CI-ZERO-001].

    References:
        [REF-CLOPPER-PEARSON-1934]; the inequality is derived here from the
        closed form of the zero-success upper limit.

    """
    level = _confidence_level(confidence)
    epsilon = require_probability(violation_level, name="violation_level")
    if epsilon in (0.0, 1.0):
        raise ValueError("violation_level must be strictly between zero and one")
    return zero_failure_size(level, epsilon)


@_equation("EQ-NUM-BETA-001")
@_equation("EQ-OPT-BRENT-001")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def _beta_quantile(probability: float, a: float, b: float) -> float:
    """Invert the regularized incomplete beta function by Brent's method.

    Args:
        probability: Target level strictly inside ``(0, 1)``.
        a: Positive first shape.
        b: Positive second shape.

    Returns:
        ``x`` with ``I_x(a, b) = probability``.

    References:
        [EQ-NUM-BETA-001], [EQ-OPT-BRENT-001], [REF-BRENT-1973, Chapter 4].

    """

    def excess(x: float) -> float:
        """Return ``I_x(a, b) - probability`` for the root search.

        References:
            [EQ-NUM-BETA-001]. No new equation is introduced.

        """
        return regularized_beta(x, a, b) - probability

    return brent_root(excess, 0.0, 1.0, tolerance=1e-15).root
