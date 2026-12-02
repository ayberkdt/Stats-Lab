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
from dataclasses import dataclass
from enum import StrEnum
from statistics import NormalDist

from probstat.foundations import require_finite_real, require_probability
from probstat.numerics import integrate

_STANDARD = NormalDist()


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
    if s == 0.0:
        return 1.0 if lo <= m <= hi else 0.0
    p_hi = 1.0 if math.isinf(hi) else _STANDARD.cdf((hi - m) / s)
    p_lo = 0.0 if math.isinf(lo) else _STANDARD.cdf((lo - m) / s)
    return max(p_hi - p_lo, 0.0)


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
        [EQ-MEAS-CONF-001], [REF-JCGM-106-2012, entry 3.3.12].

    """
    acc = require_probability(accept_threshold, name="accept_threshold")
    rej = require_probability(reject_threshold, name="reject_threshold")
    if not rej < acc or acc == 0.0:
        raise ValueError(
            "thresholds need 0 <= reject_threshold < accept_threshold <= 1"
        )
    p = conformance_probability(mean, standard_deviation, lower=lower, upper=upper)
    if p >= acc:
        decision, risk = ConformityDecision.ACCEPT, 1.0 - p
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
    risk rises.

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
            reversed, or a standard deviation is not positive.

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
