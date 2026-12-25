"""Conformity decisions and the value of the next measurement.

A specification is the acceptable set of the measurand; a decision rule is
an acceptance region for the result. They are different objects. For a
measurand whose state of knowledge is normal with mean ``m`` and standard
deviation ``s``, the conformance probability for limits ``L`` and ``U`` is
``Phi((U - m)/s) - Phi((L - m)/s)`` [EQ-MEAS-CONF-001]. Accepting carries
the specific consumer's risk ``1 - p_c``; rejecting carries the specific
producer's risk ``p_c``. :func:`decide_conformity` needs explicit
probability thresholds and returns an inconclusive state between them; no
universal threshold is assumed.

:func:`normal_value_of_information` gives EVPI and EVSI for the choice
between accepting with value ``q - break_even`` and rejecting with value
zero, under a normal prior and a normal observation with known noise
variance [EQ-MEAS-VOI-001]. :func:`effective_noise_variance` combines
repeats that share an offset with independent calibrations of that offset
[EQ-MEAS-VOI-002]: repeats cannot reduce a shared offset, a calibration can.

References:
    [REF-JCGM-106-2012, Section 3.3], [REF-HOWARD-1966],
    [REF-RAIFFA-SCHLAIFER-1961], [REF-ADES-LU-CLAXTON-2004].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import finite_real
from uncertis.numerics import integrate
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions._continuous import (
    log_normal_interval_mass,
    log_standard_normal_cdf,
)

_STANDARD = NormalDist()


@_equation("EQ-MEAS-CONF-001")
@_source(
    "REF-JCGM-106-2012",
    where="Section 7.4, Eq. (11)",
    review="equation_read",
    relation="background",
    note=(
        "The two-sided normal conformance probability is the difference of two "
        "standardized CDFs."
    ),
)
@_scientific_method(
    "uncertis.conformance_probability",
    operation="engineering.conformity.tolerance_coverage_probability",
)
def conformance_probability(
    mean: float,
    standard_deviation: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    """Return ``P(L <= q <= U)`` for a normal state of knowledge of ``q``.

    Args:
        mean: Mean of the distribution of the measurand.
        standard_deviation: Non-negative standard deviation; zero gives a
            deterministic answer with inclusive limits.
        lower: Lower tolerance limit, or ``None`` for none.
        upper: Upper tolerance limit, or ``None`` for none.

    Returns:
        The conformance probability.

    Raises:
        ValueError: If no limit is given, ``lower > upper``, or a value is
            not finite or negative where it must not be.

    References:
        [EQ-MEAS-CONF-001], [REF-JCGM-106-2012].

    """
    m = require_finite_real(mean, name="mean")
    s = require_finite_real(standard_deviation, name="standard_deviation")
    if s < 0.0:
        raise ValueError("standard_deviation must be non-negative")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else require_finite_real(lower, name="lower")
    hi = math.inf if upper is None else require_finite_real(upper, name="upper")
    if lo > hi:
        raise ValueError("lower must not exceed upper")
    return _conformance_split(m, s, lo, hi)[0]


@_equation("EQ-MEAS-CONF-001")
def _standard_tails(z: float) -> tuple[float, float]:
    """Return ``(Phi(z), 1 - Phi(z))`` with each tail accurate on its own side.

    Args:
        z: A real number or an infinity.

    Returns:
        The lower and the upper tail probability of the standard normal law,
        both from ``erfc`` so that neither is formed as one minus the other.

    References:
        [EQ-MEAS-CONF-001].

    """
    return 0.5 * math.erfc(-z / math.sqrt(2.0)), 0.5 * math.erfc(z / math.sqrt(2.0))


@_equation("EQ-MEAS-CONF-001")
def _interval_split(z_low: float, z_high: float) -> tuple[float, float]:
    """Return the probability of ``[z_low, z_high]`` and of its complement.

    Both numbers are sums or differences of tail probabilities taken on the
    side where they are small: ``sf(z_low) - sf(z_high)`` for an interval
    above the mean, ``cdf(z_high) - cdf(z_low)`` below it and, for an interval
    that straddles the mean, ``erf`` terms of one sign for the interval and
    ``cdf(z_low) + sf(z_high)`` for the complement, so that no risk below
    ``1e-16`` is lost to the subtraction ``1 - p`` [EQ-MEAS-CONF-001].

    Args:
        z_low: Lower standardized limit, ``-inf`` allowed.
        z_high: Upper standardized limit, ``inf`` allowed, not below
            ``z_low``.

    Returns:
        ``(inside, outside)`` of the standard normal law.

    References:
        [EQ-MEAS-CONF-001].

    """
    cdf_low, sf_low = _standard_tails(z_low)
    cdf_high, sf_high = _standard_tails(z_high)
    outside = cdf_low + sf_high
    if z_low >= 0.0:
        inside = sf_low - sf_high
    elif z_high <= 0.0:
        inside = cdf_high - cdf_low
    else:
        root = math.sqrt(2.0)
        inside = 0.5 * (math.erf(z_high / root) - math.erf(z_low / root))
    return max(inside, 0.0), min(outside, 1.0)


@_equation("EQ-MEAS-CONF-001")
def _conformance_split(
    mean: float, sd: float, lower: float, upper: float
) -> tuple[float, float]:
    """Return ``P(L <= q <= U)`` and ``P(q outside [L, U])`` for a normal ``q``.

    Args:
        mean: Mean of the normal law.
        sd: Non-negative standard deviation; zero gives a deterministic
            answer with inclusive limits.
        lower: Lower limit, ``-inf`` for none.
        upper: Upper limit, ``inf`` for none.

    Returns:
        ``(conformance probability, probability of non-conformance)``; the
        second is not obtained as one minus the first.

    References:
        [EQ-MEAS-CONF-001].

    """
    if sd == 0.0:
        return (1.0, 0.0) if lower <= mean <= upper else (0.0, 1.0)
    z_low = -math.inf if math.isinf(lower) else (lower - mean) / sd
    z_high = math.inf if math.isinf(upper) else (upper - mean) / sd
    return _interval_split(z_low, z_high)


class ConformityDecision(StrEnum):
    """Outcome of a conformity decision rule.

    References:
        [REF-JCGM-106-2012, entry 3.3.12]. No mathematical equation is
        evaluated.

    """

    ACCEPT = "accept"
    REJECT = "reject"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ConformityResult:
    """A conformity decision with its probabilities and rule.

    Args:
        decision: Accept, reject or inconclusive.
        conformance_probability: ``P(q in S | data)``.
        specific_risk: For accept, ``1 - p_c`` (specific consumer's risk);
            for reject, ``p_c`` (specific producer's risk); for
            inconclusive, ``None``.
        accept_threshold: Minimum ``p_c`` that accepts.
        reject_threshold: Maximum ``p_c`` that rejects.
        interpretation: How the probability is to be read.

    References:
        [REF-JCGM-106-2012, entry 3.3.13]. No mathematical
        equation is evaluated.

    """

    decision: ConformityDecision
    conformance_probability: float
    specific_risk: float | None
    accept_threshold: float
    reject_threshold: float
    interpretation: str


@_equation("EQ-MEAS-CONF-001")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1 and 8.3.2-8.3.3",
    review="locator_checked",
    relation="background",
    note=(
        "Supports decisions from posterior conformance mass; the two "
        "probability thresholds are local."
    ),
)
@_scientific_method(
    "uncertis.decide_conformity", operation="engineering.conformity.conformity_decision"
)
def decide_conformity(
    mean: float,
    standard_deviation: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    accept_threshold: float,
    reject_threshold: float,
) -> ConformityResult:
    """Apply a probability decision rule with an inconclusive region.

    Accept when ``p_c >= accept_threshold``, reject when
    ``p_c <= reject_threshold`` and report inconclusive otherwise. The
    thresholds are the user's rule; none is assumed.

    Args:
        mean: Mean of the normal state of knowledge of the measurand.
        standard_deviation: Its non-negative standard deviation.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        accept_threshold: Probability in ``(0, 1]``.
        reject_threshold: Probability in ``[0, accept_threshold)``.

    Returns:
        The decision with its specific risk.

    Raises:
        ValueError: If the thresholds are invalid or the limits are.

    References:
        [EQ-MEAS-CONF-001], [REF-JCGM-106-2012, Sections 7.1 and 8.3.2-8.3.3; entry
        3.3.12].

    """
    acc = require_probability(accept_threshold, name="accept_threshold")
    rej = require_probability(reject_threshold, name="reject_threshold")
    if not rej < acc or acc == 0.0:
        raise ValueError(
            "thresholds need 0 <= reject_threshold < accept_threshold <= 1"
        )
    m = require_finite_real(mean, name="mean")
    s = require_finite_real(standard_deviation, name="standard_deviation")
    if s < 0.0:
        raise ValueError("standard_deviation must be non-negative")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else require_finite_real(lower, name="lower")
    hi = math.inf if upper is None else require_finite_real(upper, name="upper")
    if lo > hi:
        raise ValueError("lower must not exceed upper")
    p, complement = _conformance_split(m, s, lo, hi)
    if p >= acc:
        decision, risk = ConformityDecision.ACCEPT, complement
    elif p <= rej:
        decision, risk = ConformityDecision.REJECT, p
    else:
        decision, risk = ConformityDecision.INCONCLUSIVE, None
    return ConformityResult(
        decision,
        p,
        risk,
        acc,
        rej,
        "probability under a normal state of knowledge of the measurand "
        "(GUM or Bayesian), not a frequentist confidence level",
    )


@dataclass(frozen=True)
class NormalValueOfInformation:
    """EVPI and EVSI of one normal observation for an accept/reject choice.

    Args:
        prior_value: ``max(mu0 - c, 0)``, value of the best action now.
        evpi: Expected value of perfect information.
        evsi: Expected value of sample information (``0 <= evsi <= evpi``).
        preposterior_sd: Standard deviation of the posterior mean before
            the observation is made, ``v0 / sqrt(v0 + r)``.
        net_value: ``evsi - cost``.
        cost: Cost of the observation in the units of the values.

    References:
        [EQ-MEAS-VOI-001], [REF-RAIFFA-SCHLAIFER-1961].

    """

    prior_value: float
    evpi: float
    evsi: float
    preposterior_sd: float
    net_value: float
    cost: float


@_equation("EQ-MEAS-VOI-001")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
def _expected_positive_part(mean: float, sd: float) -> float:
    """Return ``E[max(Y, 0)]`` for ``Y ~ N(mean, sd^2)``.

    Args:
        mean: Mean of ``Y``.
        sd: Non-negative standard deviation of ``Y``.

    Returns:
        ``mean Phi(mean/sd) + sd phi(mean/sd)``, or ``max(mean, 0)`` when
        ``sd`` is zero.

    References:
        [EQ-MEAS-VOI-001], [REF-RAIFFA-SCHLAIFER-1961].

    """
    if sd == 0.0:
        return max(mean, 0.0)
    t = mean / sd
    return mean * _STANDARD.cdf(t) + sd * _STANDARD.pdf(t)


@_equation("EQ-MEAS-VOI-001")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_value_of_information",
    operation="engineering.decision.value_of_information",
)
def normal_value_of_information(
    prior_mean: float,
    prior_variance: float,
    noise_variance: float,
    *,
    break_even: float = 0.0,
    cost: float = 0.0,
) -> NormalValueOfInformation:
    """Return EVPI and EVSI for accepting (value ``q - c``) or rejecting (0).

    With prior ``q ~ N(mu0, v0)`` and an observation ``y = q + e``,
    ``e ~ N(0, r)``, the posterior mean is normal before the observation
    with variance ``s^2 = v0^2 / (v0 + r)``. Then
    ``EVSI = E[max(m - c, 0)] - max(mu0 - c, 0)`` and EVPI is the same with
    ``s^2 = v0`` [EQ-MEAS-VOI-001].

    Args:
        prior_mean: ``mu0``.
        prior_variance: Positive ``v0``.
        noise_variance: Non-negative ``r`` (zero is perfect information;
            ``math.inf`` a useless observation).
        break_even: ``c``, the value of ``q`` at which both actions are
            equally good.
        cost: Non-negative cost of the observation.

    Returns:
        The value of information and the net value ``EVSI - cost``.

    Raises:
        ValueError: If a variance or the cost is out of range.

    References:
        [EQ-MEAS-VOI-001], [REF-HOWARD-1966], [REF-RAIFFA-SCHLAIFER-1961],
        [REF-ADES-LU-CLAXTON-2004].

    """
    mu = require_finite_real(prior_mean, name="prior_mean") - require_finite_real(
        break_even, name="break_even"
    )
    v0 = require_finite_real(prior_variance, name="prior_variance")
    if v0 <= 0.0:
        raise ValueError("prior_variance must be positive")
    r = float(noise_variance)
    if math.isnan(r) or r < 0.0:
        raise ValueError("noise_variance must be non-negative")
    c = require_finite_real(cost, name="cost")
    if c < 0.0:
        raise ValueError("cost must be non-negative")
    now = max(mu, 0.0)
    evpi = _expected_positive_part(mu, math.sqrt(v0)) - now
    s = 0.0 if math.isinf(r) else v0 / math.sqrt(v0 + r)
    evsi = _expected_positive_part(mu, s) - now
    return NormalValueOfInformation(now, evpi, evsi, s, evsi - c, c)


@_equation("EQ-MEAS-VOI-002")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 4.2.3 and 5.2.4",
    review="locator_checked",
    relation="background",
    note=(
        "Uses variance of an average and a shared uncertainty component; the "
        "common-offset formula is local."
    ),
)
@_scientific_method(
    "uncertis.effective_noise_variance",
    operation="measurement.uncertainty.averaged_noise_variance",
)
def effective_noise_variance(
    repeats: int,
    repeat_variance: float,
    shared_offset_variance: float,
    *,
    calibrations: int = 0,
    calibration_variance: float | None = None,
) -> float:
    """Return the noise variance of a mean of repeats with a shared offset.

    ``r_eff = sigma^2 / n + v_offset_post`` where the offset's variance after
    ``k`` independent calibrations of noise variance ``sigma_c^2`` is
    ``1 / (1 / v_offset + k / sigma_c^2)`` [EQ-MEAS-VOI-002]; with ``k = 0``
    it stays ``v_offset``, the floor that no number of repeats removes.

    Args:
        repeats: Positive number of repeats.
        repeat_variance: Non-negative variance of one repeat.
        shared_offset_variance: Non-negative variance of the shared offset.
        calibrations: Non-negative number of calibrations of the offset.
        calibration_variance: Positive noise variance of one calibration;
            required when ``calibrations > 0``.

    Returns:
        The effective noise variance.

    Raises:
        ValueError: If a count or variance is out of range.

    References:
        [EQ-MEAS-VOI-002], [REF-JCGM-100-2008].

    """
    if calibration_variance is not None:
        finite_real(calibration_variance, "calibration_variance")
    for name, value in (("repeats", repeats), ("calibrations", calibrations)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if repeats < 1 or calibrations < 0:
        raise ValueError("repeats must be positive and calibrations non-negative")
    s2 = require_finite_real(repeat_variance, name="repeat_variance")
    vo = require_finite_real(shared_offset_variance, name="shared_offset_variance")
    if s2 < 0.0 or vo < 0.0:
        raise ValueError("variances must be non-negative")
    if calibrations == 0:
        return s2 / repeats + vo
    if calibration_variance is None:
        raise ValueError("calibration_variance is required when calibrations > 0")
    sc = require_finite_real(calibration_variance, name="calibration_variance")
    if sc <= 0.0:
        raise ValueError("calibration_variance must be positive")
    posterior = 0.0 if vo == 0.0 else 1.0 / (1.0 / vo + calibrations / sc)
    return s2 / repeats + posterior


@dataclass(frozen=True)
class GlobalConformityRisks:
    """Global risks of an acceptance rule over a normal production process.

    Args:
        consumer_risk: ``P(accept and q outside the tolerance)``, a joint
            probability.
        producer_risk: ``P(reject and q inside the tolerance)``, a joint
            probability.
        probability_accept: ``P(accept)``.
        probability_conforming: ``P(q inside the tolerance)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``.

    References:
        [EQ-MEAS-CONF-002], [REF-JCGM-106-2012].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_conforming: float
    conditional_consumer_risk: float


_PEAK_DROP = 45.0
_LADDER_RATIO = 3.0
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_ROUNDOFF = 50.0 * 2.220446049250313e-16


@_equation("EQ-MEAS-CONF-002")
def _concave_peak(
    log_f: Callable[[float], float], a: float, b: float, resolution: float
) -> float:
    """Return the maximiser of a concave function on ``[a, b]`` to a resolution.

    Golden-section search keeps the bracket of a concave function, whose
    maximum cannot lie outside the interval between the neighbours of the
    larger probe. Values of ``-inf`` rank below every finite value.

    Args:
        log_f: Concave function with values in ``[-inf, inf)``.
        a: Lower end of the search interval.
        b: Upper end, above ``a``.
        resolution: Bracket width at which the search stops.

    Returns:
        The best of the final probes and the two ends.

    References:
        [EQ-MEAS-CONF-002].

    """
    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    best_x, best_v = a, log_f(a)
    end_v = log_f(b)
    if end_v > best_v:
        best_x, best_v = b, end_v
    x1 = b - ratio * (b - a)
    x2 = a + ratio * (b - a)
    f1, f2 = log_f(x1), log_f(x2)
    for _ in range(300):
        if f1 > best_v:
            best_x, best_v = x1, f1
        if f2 > best_v:
            best_x, best_v = x2, f2
        if b - a <= resolution:
            break
        if f1 < f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + ratio * (b - a)
            f2 = log_f(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = b - ratio * (b - a)
            f1 = log_f(x1)
    return best_x


@_equation("EQ-MEAS-CONF-002")
def _log_concave_integral(
    log_f: Callable[[float], float], a: float, b: float, scale: float
) -> tuple[float, float]:
    """Return ``int_a^b exp(log_f)`` and its error for a concave ``log_f``.

    A log-concave integrand has one peak, and its mass lies within the range
    where the logarithm stays within 45 of the maximum. The maximiser is
    located first, the range is cut at the points where the logarithm has
    dropped by 45 and split at the maximiser and at geometrically spaced
    points on both sides, so that every piece is smooth and none can be
    sampled without seeing its mass. Each piece integrates the integrand
    scaled by its maximum; the result is multiplied back by ``exp`` of the
    maximal logarithm, so a risk far below one is formed without a loss of
    relative accuracy and underflows only when it is not a double.

    Args:
        log_f: Concave logarithm of the integrand, ``-inf`` where it is zero.
        a: Finite lower limit.
        b: Finite upper limit.
        scale: Length of the first piece next to the maximiser, a fraction of
            the narrowest width of the integrand.

    Returns:
        The integral and an estimate of its absolute error, which includes the
        rounding of the scaled sum.

    Raises:
        ValueError: If a piece was not resolved to a relative ``1e-9`` of the
            integral or showed no mass at all.

    References:
        [EQ-MEAS-CONF-002].

    """
    if not a < b:
        return 0.0, 0.0
    peak = _concave_peak(log_f, a, b, 1e-3 * scale)
    top = log_f(peak)
    if top == -math.inf:
        return 0.0, 0.0
    points = [peak]
    for sign, end in ((1.0, b), (-1.0, a)):
        side: list[float] = []
        reach = scale
        x = peak
        while sign * (end - x) > 0.0:
            x = peak + sign * reach
            if sign * (end - x) <= 0.0:
                x = end
            side.append(x)
            if log_f(x) < top - _PEAK_DROP:
                break
            reach *= _LADDER_RATIO
        points = side[::-1] + points if sign < 0.0 else points + side
    pieces = list(zip(points[:-1], points[1:], strict=True))

    def scaled(q: float) -> float:
        """Return the integrand divided by its maximum.

        References:
            [EQ-MEAS-CONF-002].

        """
        return math.exp(log_f(q) - top)

    results = [integrate(scaled, p, q, rel_tol=1e-11) for p, q in pieces]
    total = math.fsum(r.value for r in results)
    for index, ((p, q), r) in enumerate(zip(pieces, results, strict=True)):
        if not r.converged:
            results[index] = integrate(
                scaled, p, q, abs_tol=1e-13 * total, rel_tol=1e-11
            )
    total = math.fsum(r.value for r in results)
    error = math.fsum(r.error_estimate for r in results) + _ROUNDOFF * total
    if any(r.nonzero_samples == 0 for r in results):
        raise ValueError(
            "the integrand of a global risk showed no mass on a piece next to "
            "its peak; the risk cannot be resolved"
        )
    if not all(r.converged for r in results) or error > 1e-9 * total:
        raise ValueError(
            "the integral of a global risk did not converge to a relative "
            "1e-9; the limits and standard deviations are too extreme"
        )
    weight = math.exp(top)
    return total * weight, error * weight


@_equation("EQ-MEAS-CONF-002")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.3.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
def _global_risk_parts(
    mu: float,
    sp: float,
    um: float,
    lo: float,
    hi: float,
    alo: float,
    ahi: float,
    *,
    with_joint: bool = False,
) -> tuple[float, float, float, float, float, float]:
    """Return the joint risks of a normal item as integrals of positive terms.

    With the process density ``f`` of ``N(mu, sp^2)`` and the acceptance
    probability ``a(q) = Phi((ahi - q)/um) - Phi((alo - q)/um)`` of a true
    value ``q``, the consumer's risk is ``int_{q outside [lo, hi]} f a``, the
    producer's risk ``int_{lo}^{hi} f (1 - a)`` and the probability of
    accepting a conforming item ``int_{lo}^{hi} f a``. The rejection
    probability is the sum of two normal tails, each evaluated as a tail, so
    no integrand is a difference of nearly equal numbers; every integrand is
    log-concave and is integrated by :func:`_log_concave_integral` against its
    own peak [EQ-MEAS-CONF-002].

    Args:
        mu: Process mean.
        sp: Positive process standard deviation.
        um: Positive measurement standard deviation.
        lo: Lower tolerance limit, possibly ``-inf``.
        hi: Upper tolerance limit, possibly ``inf``.
        alo: Lower acceptance limit, possibly ``-inf``.
        ahi: Upper acceptance limit, possibly ``inf``.
        with_joint: Also integrate the accepted-and-conforming probability.

    Returns:
        The consumer's risk, the producer's risk, the accepted-and-conforming
        probability (``nan`` unless requested) and the three error estimates.

    Raises:
        ValueError: If an integral cannot be resolved.

    References:
        [EQ-MEAS-CONF-002], [REF-JCGM-106-2012, Section 9.5.3.2].

    """
    log_norm = -_LOG_SQRT_2PI - math.log(sp)
    scale = 1e-2 * sp * um / math.hypot(sp, um)
    reach = 40.0 * sp

    def log_density(q: float) -> float:
        """Return the logarithm of the process density.

        References:
            [EQ-MEAS-CONF-002].

        """
        z = (q - mu) / sp
        return log_norm - 0.5 * z * z

    def log_accept(q: float) -> float:
        """Return the logarithm of the acceptance probability of ``q``.

        References:
            [EQ-MEAS-CONF-002].

        """
        return log_normal_interval_mass(
            -math.inf if math.isinf(alo) else (alo - q) / um,
            math.inf if math.isinf(ahi) else (ahi - q) / um,
        )

    def log_below(q: float) -> float:
        """Return the logarithm of the probability of reading below ``alo``.

        References:
            [EQ-MEAS-CONF-002].

        """
        return log_standard_normal_cdf((alo - q) / um)

    def log_above(q: float) -> float:
        """Return the logarithm of the probability of reading above ``ahi``.

        References:
            [EQ-MEAS-CONF-002].

        """
        return log_standard_normal_cdf((q - ahi) / um)

    def weighted(
        log_term: Callable[[float], float], a: float, b: float
    ) -> tuple[float, float]:
        """Return the integral of the density times a factor over ``[a, b]``.

        References:
            [EQ-MEAS-CONF-002].

        """
        return _log_concave_integral(
            lambda q: log_density(q) + log_term(q), a, b, scale
        )

    consumer = err_consumer = 0.0
    if not math.isinf(lo):
        c, e = weighted(log_accept, min(lo, mu) - reach, lo)
        consumer, err_consumer = consumer + c, err_consumer + e
    if not math.isinf(hi):
        c, e = weighted(log_accept, hi, max(hi, mu) + reach)
        consumer, err_consumer = consumer + c, err_consumer + e
    inner_lo = lo if not math.isinf(lo) else min(mu, hi) - reach
    inner_hi = hi if not math.isinf(hi) else max(mu, lo) + reach
    producer = err_producer = 0.0
    if not math.isinf(alo):
        c, e = weighted(log_below, inner_lo, inner_hi)
        producer, err_producer = producer + c, err_producer + e
    if not math.isinf(ahi):
        c, e = weighted(log_above, inner_lo, inner_hi)
        producer, err_producer = producer + c, err_producer + e
    joint = err_joint = math.nan
    if with_joint:
        joint, err_joint = weighted(log_accept, inner_lo, inner_hi)
    return consumer, producer, joint, err_consumer, err_producer, err_joint


_DIRECT_FLOOR = 1e-7
"""Smallest risk that the plain adaptive integration of a risk is kept for.

The plain integration has an absolute tolerance of ``1e-15``; on 1000 risks
between ``1e-40`` and ``1`` its relative error stays below ``1.4e-10`` for
risks of ``1e-7`` or more and grows to ``1e-7`` near ``1e-11``.
"""


@_equation("EQ-MEAS-CONF-002")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
def _direct_global_risks(
    mu: float, sp: float, um: float, lo: float, hi: float, alo: float, ahi: float
) -> GlobalConformityRisks:
    """Return the global risks from plain adaptive integration of the two sets.

    The risks are integrals of ``P(accept | q)`` (or its complement) against
    the process density over the two sets; the acceptance probability is
    ``consumer + (P(conform) - producer)``. The integration has an absolute
    tolerance of ``1e-15``, so it is the fast route for risks that are not
    small [EQ-MEAS-CONF-002].

    Args:
        mu: Process mean.
        sp: Positive process standard deviation.
        um: Positive measurement standard deviation.
        lo: Lower tolerance limit, ``-inf`` for none.
        hi: Upper tolerance limit, ``inf`` for none.
        alo: Lower acceptance limit.
        ahi: Upper acceptance limit.

    Returns:
        The risks, the acceptance and conformance probabilities and the
        conditional consumer's risk.

    References:
        [EQ-MEAS-CONF-002], [REF-JCGM-106-2012, Section 9.5.2.2].

    """

    def accept(q: float) -> float:
        """Return the acceptance probability for a true value ``q``.

        References:
            [EQ-MEAS-CONF-002].

        """
        p_hi = 1.0 if math.isinf(ahi) else _STANDARD.cdf((ahi - q) / um)
        p_lo = 0.0 if math.isinf(alo) else _STANDARD.cdf((alo - q) / um)
        return max(p_hi - p_lo, 0.0)

    def density(q: float) -> float:
        """Return the normal process density at ``q``.

        References:
            [EQ-MEAS-CONF-002].

        """
        return _STANDARD.pdf((q - mu) / sp) / sp

    def joint(a: float, b: float, reject: bool) -> float:
        """Return the joint probability of a decision and a true value in ``(a, b)``.

        References:
            [EQ-MEAS-CONF-002].

        """
        if not a < b:
            return 0.0

        def f(q: float) -> float:
            """Return the integrand of the joint probability.

            References:
                [EQ-MEAS-CONF-002].

            """
            p = accept(q)
            return density(q) * ((1.0 - p) if reject else p)

        return integrate(f, a, b, abs_tol=1e-15, rel_tol=1e-12).value

    consumer = joint(-math.inf, lo, False) + joint(hi, math.inf, False)
    producer = joint(lo, hi, True)
    p_conf = (1.0 if math.isinf(hi) else _STANDARD.cdf((hi - mu) / sp)) - (
        0.0 if math.isinf(lo) else _STANDARD.cdf((lo - mu) / sp)
    )
    p_acc = consumer + (p_conf - producer)
    conditional = consumer / p_acc if p_acc > 0.0 else math.nan
    return GlobalConformityRisks(consumer, producer, p_acc, p_conf, conditional)


@_equation("EQ-MEAS-CONF-002")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 9.5.2.2 and 9.5.3.1, Eqs. (17)-(20)",
    review="equation_read",
    relation="background",
    note=(
        "The integrals describe unconditional false acceptance and false "
        "rejection."
    ),
)
@_scientific_method(
    "uncertis.global_conformity_risks", operation="engineering.conformity.global_risks"
)
def global_conformity_risks(
    process_mean: float,
    process_sd: float,
    measurement_sd: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    accept_lower: float | None = None,
    accept_upper: float | None = None,
) -> GlobalConformityRisks:
    """Return the global consumer's and producer's risks of an acceptance rule.

    Items have true values ``q ~ N(mu_p, s_p^2)``; a measured value is
    ``q + e`` with ``e ~ N(0, u_m^2)``. An item is accepted when the measured
    value lies in the acceptance interval. The risks integrate
    ``P(accept | q)`` against the process density over the non-conforming
    and conforming sets [EQ-MEAS-CONF-002]. A guard band narrows the
    acceptance interval inside the tolerance: consumer risk falls, producer
    risk rises. The risks are first integrated plainly (absolute tolerance
    ``1e-15``), which is accurate to ``1e-9`` relative when both are at least
    ``1e-7``. When either is smaller, both are integrated again as positive
    log-concave integrands whose acceptance and rejection probabilities are
    normal tails, each to a relative accuracy of about ``1e-10`` from its own
    peak, so a risk of ``1e-30`` is as accurate as one of ``1e-2``; a risk
    below the smallest double is returned as ``0.0``, and
    ``probability_accept`` and ``probability_conforming`` are then closed
    forms.

    Args:
        process_mean: ``mu_p``.
        process_sd: Positive ``s_p``.
        measurement_sd: Positive ``u_m``.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.

    Returns:
        The joint risks, the acceptance and conformance probabilities and the
        conditional consumer's risk.

    Raises:
        ValueError: If no tolerance limit is given, a limit pair is
            reversed, a standard deviation is not positive, or a risk cannot
            be integrated to a relative ``1e-9`` (the integrand showed no
            mass or the rules did not converge).

    References:
        [EQ-MEAS-CONF-002], [REF-JCGM-106-2012].

    """
    mu = require_finite_real(process_mean, name="process_mean")
    sp = require_finite_real(process_sd, name="process_sd")
    um = require_finite_real(measurement_sd, name="measurement_sd")
    if sp <= 0.0 or um <= 0.0:
        raise ValueError("process_sd and measurement_sd must be positive")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else require_finite_real(lower, name="lower")
    hi = math.inf if upper is None else require_finite_real(upper, name="upper")
    alo = (
        lo
        if accept_lower is None
        else require_finite_real(accept_lower, name="accept_lower")
    )
    ahi = (
        hi
        if accept_upper is None
        else require_finite_real(accept_upper, name="accept_upper")
    )
    if lo >= hi or alo >= ahi:
        raise ValueError("limits must satisfy lower < upper")

    plain = _direct_global_risks(mu, sp, um, lo, hi, alo, ahi)
    if min(plain.consumer_risk, plain.producer_risk) >= _DIRECT_FLOOR:
        return plain
    consumer, producer, _, _, _, _ = _global_risk_parts(mu, sp, um, lo, hi, alo, ahi)
    spread = math.hypot(sp, um)
    p_acc = math.exp(
        log_normal_interval_mass(
            -math.inf if math.isinf(alo) else (alo - mu) / spread,
            math.inf if math.isinf(ahi) else (ahi - mu) / spread,
        )
    )
    p_conf = math.exp(
        log_normal_interval_mass(
            -math.inf if math.isinf(lo) else (lo - mu) / sp,
            math.inf if math.isinf(hi) else (hi - mu) / sp,
        )
    )
    conditional = consumer / p_acc if p_acc > 0.0 else math.nan
    return GlobalConformityRisks(consumer, producer, p_acc, p_conf, conditional)


@dataclass(frozen=True)
class PriorConformityRisks:
    """Global risks of an upper acceptance limit under a population prior.

    Args:
        consumer_risk: ``P(measured <= A_U and true value > T_U)``.
        producer_risk: ``P(measured > A_U and true value <= T_U)``.
        normalizing_constant: The constant ``C`` that normalizes the joint
            density; it differs from one because the standard deviation of
            the likelihood scales with the measured value.

    References:
        [EQ-MEAS-CONF-003], [REF-JCGM-GUM-5-2026], [REF-JCGM-106-2012].

    """

    consumer_risk: float
    producer_risk: float
    normalizing_constant: float


@lru_cache(maxsize=4)
@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _legendre_rule(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss-Legendre nodes and weights on ``[-1, 1]``.

    Args:
        order: Number of nodes.

    Returns:
        Nodes and weights, found by Newton iteration on ``P_n``.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    nodes, weights = [], []
    for i in range(order):
        x = math.cos(math.pi * (i + 0.75) / (order + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for n in range(2, order + 1):
                p0, p1 = p1, ((2 * n - 1) * x * p1 - (n - 1) * p0) / n
            dp = order * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-16:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return tuple(nodes), tuple(weights)


@_equation("EQ-MEAS-CONF-003")
def _noise_ratio_cdf(w: float, relative_sd: float) -> float:
    """Return ``int_0^w exp(-(1 - s)^2 / (2 k^2)) / (k s sqrt(2 pi)) ds``.

    With ``w = q / m`` the likelihood ``N(m; q, (k m)^2)`` of a measured value
    ``m`` becomes this density of ``w`` whatever the true value ``q`` is, so
    the mass of a range of ``m`` is a difference of this function at
    ``q / m``. The integrand peaks at ``s = 1``; it is integrated by a
    48-node Gauss-Legendre rule on each side of the peak, over
    ``|s - 1| <= 12 k`` (the rest carries less than ``1e-30`` of the mass).

    Args:
        w: Upper limit, possibly ``math.inf``.
        relative_sd: The relative standard deviation ``k``, at most ``0.08``
            so that the integration range stays positive.

    Returns:
        The integral.

    References:
        [EQ-MEAS-CONF-003].

    """
    k = relative_sd
    low, high = 1.0 - 12.0 * k, 1.0 + 12.0 * k
    if w <= low:
        return 0.0
    nodes, weights = _legendre_rule(48)
    norm = 1.0 / (k * math.sqrt(2.0 * math.pi))

    def piece(a: float, b: float) -> float:
        """Integrate the density of the ratio over ``[a, b]``.

        References:
            [EQ-MEAS-CONF-003].

        """
        half, mid = 0.5 * (b - a), 0.5 * (a + b)
        return half * math.fsum(
            wt * norm * math.exp(-0.5 * ((1.0 - s) / k) ** 2) / s
            for wt, s in (
                (wt, mid + half * x) for x, wt in zip(nodes, weights, strict=True)
            )
        )

    total = piece(low, min(w, 1.0))
    if w > 1.0:
        total += piece(1.0, min(w, high))
    return total


@_equation("EQ-MEAS-CONF-003")
@_source(
    "REF-JCGM-106-2012",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Section 7.7.3 notes proportional uncertainty but does not give the "
        "normalized measured-value-dependent joint kernel used here."
    ),
)
@_source(
    "REF-JCGM-GUM-5-2026",
    where="Section 10.6.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
@_scientific_method(
    "uncertis.global_conformity_risks_relative_noise",
    operation="engineering.risk.global_conformity_risks",
)
def global_conformity_risks_relative_noise(
    prior_density: Callable[[float], float],
    relative_sd: float,
    tolerance_upper: float,
    acceptance_upper: float,
    support_upper: float,
) -> PriorConformityRisks:
    """Return the global risks for a positive measurand with relative noise.

    The population of true values has density ``f`` on ``(0, inf)``; a
    measured value ``m`` has density ``N(m; q, (k m)^2)`` given the true value
    ``q``, so the noise scale is proportional to the *measured* value. The
    product ``f(q) N(m; q, (k m)^2)`` is not a normalized generative model in
    ``m``; it is normalized numerically by ``C`` over both variables. The
    consumer's risk is the mass with ``q > T_U`` and ``m <= A_U``, the
    producer's risk the mass with ``q <= T_U`` and ``m > A_U``
    [EQ-MEAS-CONF-003].

    Args:
        prior_density: Density of the true value on ``(0, inf)``.
        relative_sd: Relative standard deviation ``k`` of the measurement.
        tolerance_upper: Upper tolerance limit ``T_U > 0``.
        acceptance_upper: Upper acceptance limit ``A_U > 0``.
        support_upper: Largest true and measured value considered; the prior
            mass above it is neglected and must be negligible.

    Returns:
        The two joint risks and the normalizing constant.

    Raises:
        ValueError: If a parameter is not positive.

    References:
        [EQ-MEAS-CONF-003], [REF-JCGM-GUM-5-2026, Section 10.6.3], [REF-JCGM-106-2012].

    """
    k = require_finite_real(relative_sd, name="relative_sd")
    t_u = require_finite_real(tolerance_upper, name="tolerance_upper")
    a_u = require_finite_real(acceptance_upper, name="acceptance_upper")
    top = require_finite_real(support_upper, name="support_upper")
    if not 0.0 < k <= 0.08 or t_u <= 0.0 or a_u <= 0.0 or top <= max(t_u, a_u):
        raise ValueError(
            "relative_sd must lie in (0, 0.08]; the limits must be positive and "
            "below support_upper"
        )

    def mass(q_lo: float, q_hi: float, m_lo: float, m_hi: float) -> float:
        """Return the unnormalised mass of a rectangle in ``(q, m)``.

        References:
            [EQ-MEAS-CONF-003].

        """

        def inner(q: float) -> float:
            """Return ``f(q)`` times the likelihood mass over the m-range.

            References:
                [EQ-MEAS-CONF-003].

            """
            w_hi = math.inf if m_lo <= 0.0 else q / m_lo
            return prior_density(q) * (
                _noise_ratio_cdf(w_hi, k) - _noise_ratio_cdf(q / m_hi, k)
            )

        return integrate(inner, q_lo, q_hi, abs_tol=1e-16, rel_tol=1e-10).value

    c = mass(0.0, top, 0.0, top)
    consumer = mass(t_u, top, 0.0, a_u) / c
    producer = mass(0.0, t_u, a_u, top) / c
    return PriorConformityRisks(consumer, producer, c)


@dataclass(frozen=True)
class PriorSpecificRisks:
    """Specific risks at one measured value under a population prior.

    Args:
        measured: The measured value ``m``.
        consumer_risk: ``P(q > T_U | m)``, the risk of accepting.
        producer_risk: ``P(q <= T_U | m)``, the risk of rejecting.

    References:
        [EQ-MEAS-CONF-003], [REF-JCGM-106-2012].

    """

    measured: float
    consumer_risk: float
    producer_risk: float


@_equation("EQ-MEAS-CONF-003")
@_source(
    "REF-JCGM-106-2012",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Section 7.7.3 mentions proportional uncertainty; a matching posterior "
        "for the local relative-noise kernel was not located."
    ),
)
@_scientific_method(
    "uncertis.specific_conformity_risks_relative_noise",
    operation="engineering.conformity.specific_risks",
)
def specific_conformity_risks_relative_noise(
    prior_density: Callable[[float], float],
    relative_sd: float,
    tolerance_upper: float,
    measured: float,
    support_upper: float,
) -> PriorSpecificRisks:
    """Return the specific risks at a measured value with relative noise.

    The posterior of the true value is proportional to
    ``f(q) N(m; q, (k m)^2)`` for the fixed measured value ``m``
    [EQ-MEAS-CONF-003].

    Args:
        prior_density: Density of the true value on ``(0, inf)``.
        relative_sd: Relative standard deviation ``k``.
        tolerance_upper: Upper tolerance limit ``T_U``.
        measured: The measured value ``m > 0``.
        support_upper: Largest true value considered.

    Returns:
        The probabilities of being above and at or below the limit.

    Raises:
        ValueError: If a parameter is not positive.

    References:
        [EQ-MEAS-CONF-003], [REF-JCGM-106-2012].

    """
    k = require_finite_real(relative_sd, name="relative_sd")
    t_u = require_finite_real(tolerance_upper, name="tolerance_upper")
    m = require_finite_real(measured, name="measured")
    if k <= 0.0 or t_u <= 0.0 or m <= 0.0:
        raise ValueError(
            "relative_sd, the limit and the measured value must be positive"
        )
    s = k * m

    def post(q: float) -> float:
        """Return the unnormalised posterior density of the true value.

        References:
            [EQ-MEAS-CONF-003].

        """
        return prior_density(q) * math.exp(-0.5 * ((m - q) / s) ** 2)

    def mass(a: float, b: float) -> float:
        """Integrate the unnormalised posterior, split at the measured value.

        References:
            [EQ-MEAS-CONF-003].

        """
        cuts = [a, b]
        if a < m < b:
            cuts = [a, m, b]
        return math.fsum(
            integrate(post, lo, hi, abs_tol=1e-300, rel_tol=1e-11).value
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)
        )

    below = mass(0.0, t_u)
    above = mass(t_u, require_finite_real(support_upper, name="support_upper"))
    total = below + above
    return PriorSpecificRisks(m, above / total, below / total)


@_equation("EQ-MEAS-CONF-003")
@_source(
    "REF-JCGM-GUM-5-2026",
    where="Section 10.6.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
@_scientific_method(
    "uncertis.acceptance_limit_for_producer_risk",
    operation="engineering.conformity.acceptance_limit",
)
def acceptance_limit_for_producer_risk(
    prior_density: Callable[[float], float],
    relative_sd: float,
    tolerance_upper: float,
    target: float,
    bracket: tuple[float, float],
    support_upper: float,
) -> float:
    """Return the upper acceptance limit whose global producer risk is ``target``.

    The producer's risk falls as ``A_U`` rises, so the limit is the root of
    ``R_P(A_U) - target`` in a bracket.

    Args:
        prior_density: Density of the true value on ``(0, inf)``.
        relative_sd: Relative standard deviation ``k``.
        tolerance_upper: Upper tolerance limit ``T_U``.
        target: Target producer risk in ``(0, 1)``.
        bracket: ``(low, high)`` acceptance limits whose risks straddle it.
        support_upper: Largest true and measured value considered.

    Returns:
        The acceptance limit.

    Raises:
        ValueError: If the target is invalid or the bracket does not
            straddle it.

    References:
        [EQ-MEAS-CONF-003], [REF-JCGM-GUM-5-2026, Section 10.6.3].

    """
    goal = require_probability(target, name="target")

    def gap(a_u: float) -> float:
        """Return the producer risk minus the target at ``a_u``.

        References:
            [EQ-MEAS-CONF-003].

        """
        risks = global_conformity_risks_relative_noise(
            prior_density, relative_sd, tolerance_upper, a_u, support_upper
        )
        return risks.producer_risk - goal

    return brent_root(gap, bracket[0], bracket[1], tolerance=1e-10).root
