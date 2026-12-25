"""Two-sided conformity: printed JCGM 106 results, a retest and correlated items.

Three groups of results build on :mod:`uncertis.engineering.risk.conformity.scalar`.

*JCGM 106 as printed.* The measurement capability index
``C_m = T / (4 u_m)`` and the conformance probability of a normal result in
terms of ``y = (m - T_L) / T`` and ``C_m`` [EQ-MEAS-CONF-010]; the four
outcomes of an inspection with a binary decision rule and the shares
printed for the resistor example [EQ-MEAS-CONF-011]; global risks for a
non-normal prior density such as the gamma prior of the ball-bearing example
and the acceptance limit for a target consumer's risk [EQ-MEAS-CONF-012].

*A retest of a two-sided specification (derived here).* After a first
reading the posterior of the measurand is normal; the better of accept and
reject is chosen, or one more independent reading is bought first. The
expected cost of the optional retest policy and the set of first readings
for which buying it pays are exact apart from one quadrature
[EQ-MEAS-CONF-013].

*Correlated errors of two items (derived here).* The posterior of two true
values read with correlated errors, their joint conformance probability by
the bivariate normal distribution, and the global risks of a lot accepted
only when both readings are acceptable [EQ-MEAS-CONF-014]. Correlation does
not change the risk of one item taken alone; it changes the risks of the
pair.

References:
    [REF-JCGM-106-2012, Sections 7.6, 7.7, 9.5.2 to 9.5.6 and Annex A.5],
    [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least
from uncertis.engineering.reliability import bivariate_normal_cdf
from uncertis.engineering.risk.conformity._shared import after_sd as _after_sd
from uncertis.engineering.risk.conformity.scalar import (
    _conformance_split,
    _interval_split,
    _legendre_rule,
    global_conformity_risks,
)
from uncertis.numerics import integrate
from uncertis.numerics.optimize import brent_root

__all__ = [
    "InspectionOutcomes",
    "PairConformance",
    "PairGlobalRisks",
    "PairModel",
    "PairPosterior",
    "PriorDensityRisks",
    "TwoSidedDecision",
    "TwoSidedRetestValue",
    "TwoSidedSpec",
    "acceptance_upper_for_consumer_risk",
    "capability_conformance_probability",
    "central_fraction_for_conformance",
    "global_risks_for_prior_density",
    "inspection_outcomes",
    "measurement_capability_index",
    "pair_conformance_probabilities",
    "pair_global_risks",
    "pair_posterior",
    "two_sided_decision",
    "two_sided_retest_gain",
    "two_sided_retest_value",
]

_STANDARD = NormalDist()


# --------------------------------------------- capability index (JCGM 106)


@_equation("EQ-MEAS-CONF-010")
@_source(
    "REF-JCGM-106-2012",
    where="Section 7.6.2, Eq. (12)",
    review="equation_read",
    relation="background",
    note=(
        "The index is the tolerance width divided by four standard "
        "uncertainties."
    ),
)
@_scientific_method(
    "uncertis.measurement_capability_index",
    operation="engineering.risk.capability_ratio",
)
def measurement_capability_index(
    lower: float, upper: float, standard_uncertainty: float
) -> float:
    """Return ``C_m = (T_U - T_L) / (4 u_m)``.

    Args:
        lower: Lower tolerance limit.
        upper: Upper tolerance limit, above ``lower``.
        standard_uncertainty: Positive standard uncertainty ``u_m`` of the
            measurement result.

    Returns:
        The measurement capability index; ``C_m >= 4`` means
        ``u_m <= T / 16``.

    Raises:
        ValueError: If the limits are reversed or ``u_m`` is not positive.

    References:
        [EQ-MEAS-CONF-010], [REF-JCGM-106-2012, Section 7.6.2, expression (12)].

    """
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    u = require_finite_real(standard_uncertainty, name="standard_uncertainty")
    if not lo < hi:
        raise ValueError("lower must be below upper")
    if u <= 0.0:
        raise ValueError("standard_uncertainty must be positive")
    return (hi - lo) / (4.0 * u)


@_equation("EQ-MEAS-CONF-010")
@_source(
    "REF-JCGM-106-2012",
    where="Section 7.7.2, Eq. (14)",
    review="equation_read",
    relation="background",
    note=(
        "Both standardized normal CDF terms and their capability-index scaling "
        "match."
    ),
)
@_scientific_method(
    "uncertis.capability_conformance_probability",
    operation="engineering.risk.capability_conformance",
)
def capability_conformance_probability(
    relative_position: float, capability_index: float
) -> float:
    """Return ``p_c = Phi(4 C_m (1 - y)) - Phi(-4 C_m y)``.

    Here ``y = (m - T_L) / T`` is the position of the measured value in the
    tolerance interval and the post-measurement density is normal with
    standard deviation ``T / (4 C_m)``.

    Args:
        relative_position: ``y``; values outside ``[0, 1]`` lie outside the
            tolerance interval and are allowed.
        capability_index: Positive ``C_m``.

    Returns:
        The conformance probability.

    Raises:
        ValueError: If ``C_m`` is not positive.

    References:
        [EQ-MEAS-CONF-010], [REF-JCGM-106-2012, Section 7.7.2, expression
        (14)].

    """
    y = require_finite_real(relative_position, name="relative_position")
    cm = require_finite_real(capability_index, name="capability_index")
    if cm <= 0.0:
        raise ValueError("capability_index must be positive")
    return _interval_split(-4.0 * cm * y, 4.0 * cm * (1.0 - y))[0]


@_equation("EQ-MEAS-CONF-010")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.7.4-7.7.5, Fig. 7",
    review="locator_checked",
    relation="background",
    note=(
        "The worked example locates a central interval exceeding a conformance "
        "threshold; the general solver is local."
    ),
)
@_scientific_method(
    "uncertis.central_fraction_for_conformance",
    operation="engineering.conformity.central_interval",
)
def central_fraction_for_conformance(
    capability_index: float, probability: float
) -> tuple[float, float] | None:
    """Return the positions ``y`` whose conformance probability is at least ``p``.

    The conformance probability of expression (14) is symmetric about
    ``y = 1/2`` and falls away from it, so the set is a central interval.

    Args:
        capability_index: Positive ``C_m``.
        probability: Required conformance probability in ``[0.5, 1)``.

    Returns:
        ``(y_low, 1 - y_low)``, or ``None`` when even the centre does not
        reach the probability.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-CONF-010], [REF-JCGM-106-2012, Section 7.7.5].

    """
    cm = require_finite_real(capability_index, name="capability_index")
    p = require_finite_real(probability, name="probability")
    if cm <= 0.0 or not 0.5 <= p < 1.0:
        raise ValueError("need capability_index > 0 and 0.5 <= probability < 1")
    if capability_conformance_probability(0.5, cm) < p:
        return None

    def gap(y: float) -> float:
        """Return the conformance probability at ``y`` minus the target.

        References:
            [EQ-MEAS-CONF-010].

        """
        return capability_conformance_probability(y, cm) - p

    low = brent_root(gap, 0.0, 0.5, tolerance=1e-14).root
    return low, 1.0 - low


# ------------------------------------------------ four outcomes of inspection


@dataclass(frozen=True)
class InspectionOutcomes:
    """The four joint outcomes of an inspection with a binary decision rule.

    Args:
        accept_conforming: ``P(accept and conforming)``.
        reject_conforming: ``P(reject and conforming)``, the global
            producer's risk.
        accept_nonconforming: ``P(accept and nonconforming)``, the global
            consumer's risk.
        reject_nonconforming: ``P(reject and nonconforming)``.
        conforming_among_accepted: ``P(conforming | accept)``.
        conforming_among_rejected: ``P(conforming | reject)``.

    References:
        [EQ-MEAS-CONF-011], [REF-JCGM-106-2012, Section 9.3].

    """

    accept_conforming: float
    reject_conforming: float
    accept_nonconforming: float
    reject_nonconforming: float
    conforming_among_accepted: float
    conforming_among_rejected: float

    @_equation("EQ-MEAS-CONF-011")
    def per_hundred(self) -> tuple[float, float, float, float]:
        """Return the four joint probabilities as counts per 100 items.

        Returns:
            ``(accept_conforming, reject_conforming, accept_nonconforming,
            reject_nonconforming)`` times 100, unrounded.

        References:
            [EQ-MEAS-CONF-011]. No further equation is evaluated.

        """
        return (
            100.0 * self.accept_conforming,
            100.0 * self.reject_conforming,
            100.0 * self.accept_nonconforming,
            100.0 * self.reject_nonconforming,
        )


@_equation("EQ-MEAS-CONF-011")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 9.3.2 and 9.5.2.1",
    review="locator_checked",
    relation="background",
    note=(
        "Both sections describe the four joint truth-and-decision events "
        "tabulated by this routine."
    ),
)
@_scientific_method(
    "uncertis.inspection_outcomes", operation="engineering.risk.conformity_inspection"
)
def inspection_outcomes(
    process_mean: float,
    process_sd: float,
    measurement_sd: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    accept_lower: float | None = None,
    accept_upper: float | None = None,
) -> InspectionOutcomes:
    """Return the four outcome probabilities of a normal inspection.

    Built on
    :func:`uncertis.engineering.risk.conformity.scalar.global_conformity_risks`: the
    global risks and the probabilities of acceptance and of conformity determine all
    four joint probabilities [EQ-MEAS-CONF-011].

    Args:
        process_mean: Mean of the process density.
        process_sd: Positive standard deviation of the process density.
        measurement_sd: Positive standard uncertainty of the measuring
            system.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.

    Returns:
        The four joint probabilities and the two conditional shares.

    Raises:
        ValueError: As :func:`global_conformity_risks`; also if nothing is
            accepted or nothing is rejected, when a conditional share is
            undefined.

    References:
        [EQ-MEAS-CONF-011], [REF-JCGM-106-2012, Sections 9.3.2 and 9.5.2.1].

    """
    r = global_conformity_risks(
        process_mean,
        process_sd,
        measurement_sd,
        lower=lower,
        upper=upper,
        accept_lower=accept_lower,
        accept_upper=accept_upper,
    )
    accept_ok = r.probability_accept - r.consumer_risk
    lo = -math.inf if lower is None else lower
    hi = math.inf if upper is None else upper
    nonconforming = _conformance_split(process_mean, process_sd, lo, hi)[1]
    reject_nc = nonconforming - r.consumer_risk
    rejected = 1.0 - r.probability_accept
    if r.probability_accept <= 0.0 or rejected <= 0.0:
        raise ValueError("a conditional share needs both accepted and rejected items")
    return InspectionOutcomes(
        accept_ok,
        r.producer_risk,
        r.consumer_risk,
        reject_nc,
        accept_ok / r.probability_accept,
        r.producer_risk / rejected,
    )


# ------------------------------------------- global risks for any prior density


@dataclass(frozen=True)
class PriorDensityRisks:
    """Global risks for a normal measurement error and any prior density.

    Args:
        consumer_risk: ``P(accepted and nonconforming)``.
        producer_risk: ``P(rejected and conforming)``.
        probability_nonconforming: Prior mass outside the tolerance interval
            within the support.

    References:
        [EQ-MEAS-CONF-012], [REF-JCGM-106-2012, Section 9.5.4].

    """

    consumer_risk: float
    producer_risk: float
    probability_nonconforming: float


@_equation("EQ-MEAS-CONF-012")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18); Section 9.5.4",
    review="equation_read",
    relation="background",
    note=(
        "The general prior-density integral is in 9.5.2; 9.5.4 supplies a "
        "worked specialization."
    ),
)
@_scientific_method(
    "uncertis.global_risks_for_prior_density",
    operation="engineering.risk.global_conformity_risks",
)
def global_risks_for_prior_density(
    prior_density: Callable[[float], float],
    measurement_sd: float,
    *,
    lower: float,
    upper: float,
    accept_lower: float,
    accept_upper: float,
    support_lower: float = -math.inf,
    support_upper: float = math.inf,
) -> PriorDensityRisks:
    """Return the global risks for a prior density and normal error.

    ``R_C = int_{nonconforming} g0(t) P_A(t) dt`` and
    ``R_P = int_{conforming} g0(t) (1 - P_A(t)) dt`` with
    ``P_A(t) = Phi((A_U - t) / u_m) - Phi((A_L - t) / u_m)``, the measured
    value being ``t`` plus a normal error; the measured value may leave the
    support [EQ-MEAS-CONF-012].

    Args:
        prior_density: Density ``g0`` of the true value on the support.
        measurement_sd: Positive standard deviation ``u_m``.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit.
        accept_lower: Lower acceptance limit, ``-inf`` for none.
        accept_upper: Upper acceptance limit, ``inf`` for none.
        support_lower: Lower end of the support of ``g0``.
        support_upper: Upper end of the support (may be infinite).

    Returns:
        The two joint risks and the prior non-conformance probability.

    Raises:
        ValueError: If a limit pair or the support is reversed or ``u_m`` is
            not positive.

    References:
        [EQ-MEAS-CONF-012], [REF-JCGM-106-2012, Section 9.5.4, expressions
        (23) and (24)].

    """
    um = require_finite_real(measurement_sd, name="measurement_sd")
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    alo, ahi = float(accept_lower), float(accept_upper)
    if math.isnan(alo) or math.isnan(ahi):
        raise ValueError("the acceptance limits must not be NaN")
    if um <= 0.0 or not (lo < hi and alo < ahi and support_lower < support_upper):
        raise ValueError("need u_m > 0 and ordered limits and support")

    def accept(t: float) -> float:
        """Return the probability that the measured value is accepted.

        References:
            [EQ-MEAS-CONF-012].

        """
        return max(_STANDARD.cdf((ahi - t) / um) - _STANDARD.cdf((alo - t) / um), 0.0)

    def piece(a: float, b: float, reject: bool) -> float:
        """Integrate the risk integrand over ``(a, b)`` inside the support.

        References:
            [EQ-MEAS-CONF-012].

        """
        a, b = max(a, support_lower), min(b, support_upper)
        if not a < b:
            return 0.0

        def f(t: float) -> float:
            """Return the density times the (rejection) probability.

            References:
                [EQ-MEAS-CONF-012].

            """
            p = accept(t)
            return prior_density(t) * ((1.0 - p) if reject else p)

        return integrate(f, a, b, abs_tol=1e-16, rel_tol=1e-12).value

    def mass(a: float, b: float) -> float:
        """Return the prior mass of ``(a, b)`` inside the support.

        References:
            [EQ-MEAS-CONF-012].

        """
        a, b = max(a, support_lower), min(b, support_upper)
        if not a < b:
            return 0.0
        return integrate(prior_density, a, b, abs_tol=1e-16, rel_tol=1e-12).value

    consumer = piece(-math.inf, lo, False) + piece(hi, math.inf, False)
    producer = piece(lo, hi, True)
    nonconforming = mass(-math.inf, lo) + mass(hi, math.inf)
    return PriorDensityRisks(consumer, producer, nonconforming)


@_equation("EQ-MEAS-CONF-012")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.4",
    review="locator_checked",
    relation="background",
    note=(
        "This section varies the acceptance limit to achieve a target global "
        "consumer risk."
    ),
)
@_scientific_method(
    "uncertis.acceptance_upper_for_consumer_risk",
    operation="engineering.conformity.acceptance_limit",
)
def acceptance_upper_for_consumer_risk(
    prior_density: Callable[[float], float],
    measurement_sd: float,
    *,
    lower: float,
    upper: float,
    accept_lower: float,
    target: float,
    bracket: tuple[float, float],
    support_lower: float = -math.inf,
    support_upper: float = math.inf,
) -> float:
    """Return the upper acceptance limit with global consumer's risk ``target``.

    The consumer's risk rises with the acceptance limit, so the limit is the
    root of ``R_C(A_U) - target`` in the bracket [EQ-MEAS-CONF-012].

    Args:
        prior_density: Density of the true value on the support.
        measurement_sd: Positive ``u_m``.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit.
        accept_lower: Lower acceptance limit (held fixed).
        target: Target consumer's risk in ``(0, 1)``.
        bracket: ``(low, high)`` acceptance limits whose risks straddle it.
        support_lower: Lower end of the support.
        support_upper: Upper end of the support.

    Returns:
        The acceptance limit ``A_U``.

    Raises:
        ValueError: If the target is invalid or the bracket does not
            straddle it.

    References:
        [EQ-MEAS-CONF-012], [REF-JCGM-106-2012, Section 9.5.4].

    """
    goal = require_finite_real(target, name="target")
    if not 0.0 < goal < 1.0:
        raise ValueError("target must lie in (0, 1)")

    def gap(a_u: float) -> float:
        """Return the consumer's risk at ``a_u`` minus the target.

        References:
            [EQ-MEAS-CONF-012].

        """
        r = global_risks_for_prior_density(
            prior_density,
            measurement_sd,
            lower=lower,
            upper=upper,
            accept_lower=accept_lower,
            accept_upper=a_u,
            support_lower=support_lower,
            support_upper=support_upper,
        )
        return r.consumer_risk - goal

    return brent_root(gap, bracket[0], bracket[1], tolerance=1e-12).root


# ------------------------------------------------ retest, two-sided (derived)


@dataclass(frozen=True)
class TwoSidedSpec:
    """Tolerance interval, decision losses and retest cost.

    Accepting a nonconforming item costs ``false_accept_loss``; rejecting a
    conforming one costs ``false_reject_loss``; correct decisions cost
    nothing. A retest costs ``retest_cost`` in the same unit.

    Args:
        lower: Lower tolerance limit.
        upper: Upper tolerance limit, above ``lower``.
        false_accept_loss: Positive loss of a false accept.
        false_reject_loss: Positive loss of a false reject.
        retest_cost: Non-negative cost of the second reading.

    Raises:
        ValueError: If a value is out of range.

    References:
        [EQ-MEAS-CONF-013], [REF-RAIFFA-SCHLAIFER-1961].

    """

    lower: float
    upper: float
    false_accept_loss: float
    false_reject_loss: float
    retest_cost: float = 0.0

    @_equation("EQ-MEAS-CONF-013")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a value is out of range.

        References:
            [EQ-MEAS-CONF-013]. No mathematical equation is evaluated.

        """
        for name in ("lower", "upper", "false_accept_loss", "false_reject_loss"):
            require_finite_real(getattr(self, name), name=name)
        require_finite_real(self.retest_cost, name="retest_cost")
        if not self.lower < self.upper:
            raise ValueError("lower must be below upper")
        if self.false_accept_loss <= 0.0 or self.false_reject_loss <= 0.0:
            raise ValueError("the losses must be positive")
        if self.retest_cost < 0.0:
            raise ValueError("retest_cost must be non-negative")


@dataclass(frozen=True)
class TwoSidedDecision:
    """The Bayes decision at a normal posterior.

    Args:
        action: ``"accept"`` or ``"reject"``.
        expected_loss: Posterior expected loss of that action.
        nonconformance_probability: ``P(q outside [T_L, T_U])``.

    References:
        [EQ-MEAS-CONF-013].

    """

    action: str
    expected_loss: float
    nonconformance_probability: float


@_equation("EQ-MEAS-CONF-001")
def _conformance(mean: float, sd: float, spec: TwoSidedSpec) -> float:
    """Return ``P(T_L <= q <= T_U)`` for ``q ~ N(mean, sd^2)``.

    Args:
        mean: Posterior mean.
        sd: Positive posterior standard deviation.
        spec: Tolerance limits.

    Returns:
        The conformance probability.

    References:
        [EQ-MEAS-CONF-001].

    """
    return max(
        _STANDARD.cdf((spec.upper - mean) / sd)
        - _STANDARD.cdf((spec.lower - mean) / sd),
        0.0,
    )


@_equation("EQ-MEAS-CONF-013")
@_source(
    "REF-JCGM-106-2012",
    where="Section 3.3",
    review="pending",
    relation="background",
    note=(
        "The guide defines the false-decision events, but the"
        " expected-loss minimization rule used here was not located."
    ),
)
@_scientific_method(
    "uncertis.two_sided_decision", operation="engineering.risk.conformity_decision"
)
def two_sided_decision(
    posterior_mean: float, posterior_sd: float, spec: TwoSidedSpec
) -> TwoSidedDecision:
    """Return the accept or reject action with the smaller expected loss.

    Accepting costs ``false_accept_loss * P(nonconforming)``; rejecting
    costs ``false_reject_loss * P(conforming)``; a tie accepts
    [EQ-MEAS-CONF-013].

    Args:
        posterior_mean: Mean of the normal posterior of the measurand.
        posterior_sd: Its positive standard deviation.
        spec: Limits and losses.

    Returns:
        The action, its expected loss and the non-conformance probability.

    Raises:
        ValueError: If the standard deviation is not positive.

    References:
        [EQ-MEAS-CONF-013], [REF-JCGM-106-2012, Section 3.3].

    """
    m = require_finite_real(posterior_mean, name="posterior_mean")
    s = require_finite_real(posterior_sd, name="posterior_sd")
    if s <= 0.0:
        raise ValueError("posterior_sd must be positive")
    pc = _conformance(m, s, spec)
    accept = spec.false_accept_loss * (1.0 - pc)
    reject = spec.false_reject_loss * pc
    if accept <= reject:
        return TwoSidedDecision("accept", accept, 1.0 - pc)
    return TwoSidedDecision("reject", reject, 1.0 - pc)


@_equation("EQ-MEAS-CONF-013")
def _accept_half_width(sd: float, spec: TwoSidedSpec) -> float | None:
    """Return ``h`` with acceptance exactly for ``|m - centre| <= h``.

    The conformance probability is largest at the centre of the tolerance
    interval and falls symmetrically, so the accepting posterior means form
    a centred interval.

    Args:
        sd: Positive posterior standard deviation.
        spec: Limits and losses.

    Returns:
        The half-width, or ``None`` when no posterior mean is accepted.

    References:
        [EQ-MEAS-CONF-013].

    """
    centre = 0.5 * (spec.lower + spec.upper)
    # accept iff fa (1 - pc) <= fr pc, i.e. pc >= fa / (fa + fr)
    threshold = spec.false_accept_loss / (
        spec.false_accept_loss + spec.false_reject_loss
    )
    if _conformance(centre, sd, spec) < threshold:
        return None

    def gap(h: float) -> float:
        """Return the conformance probability at ``centre + h`` minus the bar.

        References:
            [EQ-MEAS-CONF-013].

        """
        return _conformance(centre + h, sd, spec) - threshold

    reach = 0.5 * (spec.upper - spec.lower) + 12.0 * sd
    return brent_root(gap, 0.0, reach, tolerance=1e-14).root


@_equation("EQ-MEAS-CONF-013")
def _expected_loss_after(
    mean: float, sd_now: float, sd_after: float, spec: TwoSidedSpec
) -> float:
    """Return the expected Bayes loss after a reading that sharpens the posterior.

    The current posterior is ``q ~ N(mean, sd_now^2)``. A further reading
    moves the posterior mean to ``m' ~ N(mean, tau^2)`` with
    ``tau^2 = sd_now^2 - sd_after^2`` and leaves the standard deviation
    ``sd_after``. With ``I`` the set of accepted ``m'``,
    ``E loss = fa (P(m' in I) - E[p_c; I]) + fr (E p_c - E[p_c; I])``, and
    ``E[p_c(m'); m' <= b]`` is a bivariate normal probability with
    correlation ``tau / sd_now`` [EQ-MEAS-CONF-013].

    Args:
        mean: Current posterior mean.
        sd_now: Current posterior standard deviation.
        sd_after: Posterior standard deviation after the reading, at most
            ``sd_now``.
        spec: Limits and losses.

    Returns:
        The expected loss; the terminal loss at ``mean`` if nothing is
        learned.

    References:
        [EQ-MEAS-CONF-013].

    """
    if sd_after >= sd_now:
        return two_sided_decision(mean, sd_now, spec).expected_loss
    tau = math.sqrt(sd_now * sd_now - sd_after * sd_after)
    rho = tau / sd_now
    pc_all = _conformance(mean, sd_now, spec)
    half = _accept_half_width(sd_after, spec)
    if half is None:
        return spec.false_reject_loss * pc_all
    centre = 0.5 * (spec.lower + spec.upper)
    za, zb = (centre - half - mean) / tau, (centre + half - mean) / tau
    z_up = (spec.upper - mean) / sd_now
    z_lo = (spec.lower - mean) / sd_now

    def accepted_part(z: float) -> float:
        """Return ``P(q <= z sd + mean, m' in I)``.

        References:
            [EQ-MEAS-CONF-013].

        """
        return bivariate_normal_cdf(
            z, zb, rho, relative_tail=False
        ) - bivariate_normal_cdf(z, za, rho, relative_tail=False)

    pc_i = accepted_part(z_up) - accepted_part(z_lo)
    p_i = _STANDARD.cdf(zb) - _STANDARD.cdf(za)
    return spec.false_accept_loss * (p_i - pc_i) + spec.false_reject_loss * (
        pc_all - pc_i
    )


@_equation("EQ-MEAS-CONF-013")
@_scientific_method(
    "uncertis.two_sided_retest_gain", operation="engineering.risk.retest_value"
)
def two_sided_retest_gain(
    reading_mean: float,
    posterior_sd: float,
    retest_noise_sd: float,
    spec: TwoSidedSpec,
) -> float:
    """Return the gain of one more reading at a given posterior.

    ``gain = loss_now - (E loss after the retest + retest_cost)``; positive
    when buying the reading lowers the expected total cost
    [EQ-MEAS-CONF-013].

    Args:
        reading_mean: Posterior mean after the first reading.
        posterior_sd: Positive posterior standard deviation.
        retest_noise_sd: Positive standard deviation of the second reading.
        spec: Limits, losses and retest cost.

    Returns:
        The expected reduction in total cost.

    Raises:
        ValueError: If a standard deviation is not positive.

    References:
        [EQ-MEAS-CONF-013].

    """
    m = require_finite_real(reading_mean, name="reading_mean")
    s = require_finite_real(posterior_sd, name="posterior_sd")
    sn = require_finite_real(retest_noise_sd, name="retest_noise_sd")
    if s <= 0.0 or sn <= 0.0:
        raise ValueError("posterior_sd and retest_noise_sd must be positive")
    now = two_sided_decision(m, s, spec).expected_loss
    after = _expected_loss_after(m, s, _after_sd(s, sn), spec)
    return now - after - spec.retest_cost


@dataclass(frozen=True)
class TwoSidedRetestValue:
    """Expected cost with one reading and with an optional second reading.

    Args:
        expected_cost_one_reading: Expected loss of deciding after the first
            reading.
        expected_cost_optional_retest: Expected loss plus retest cost when
            the second reading is bought exactly where it pays.
        value_of_option: The difference, never negative.
        probability_retest: Probability that the first reading falls where
            the retest is bought.
        retest_intervals: Intervals of the first posterior mean where the
            retest is bought.
        first_accept_interval: Posterior means accepted after one reading,
            or ``None``.
        first_posterior_sd: Posterior standard deviation after one reading.
        second_posterior_sd: Posterior standard deviation after two.

    References:
        [EQ-MEAS-CONF-013].

    """

    expected_cost_one_reading: float
    expected_cost_optional_retest: float
    value_of_option: float
    probability_retest: float
    retest_intervals: tuple[tuple[float, float], ...]
    first_accept_interval: tuple[float, float] | None
    first_posterior_sd: float
    second_posterior_sd: float


@_equation("EQ-MEAS-CONF-013")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.two_sided_retest_value", operation="engineering.risk.retest_value"
)
def two_sided_retest_value(
    prior_mean: float,
    prior_sd: float,
    first_noise_sd: float,
    retest_noise_sd: float,
    spec: TwoSidedSpec,
    *,
    grid_points: int = 401,
) -> TwoSidedRetestValue:
    """Value an optional second reading for a two-sided specification.

    The measurand has the normal prior ``N(prior_mean, prior_sd^2)``. A
    first reading with noise ``first_noise_sd`` is always taken; then the
    better of accept and reject is chosen, or a second independent reading
    with noise ``retest_noise_sd`` is bought first. The set of first
    posterior means where buying pays is located on a grid and its end
    points refined by Brent's method; the expected gain over that set is
    integrated, split at the accept and reject boundary of the first stage
    [EQ-MEAS-CONF-013]. A tolerance interval narrower than the grid spacing
    of the first posterior mean can hide a retest interval; raise
    ``grid_points`` then.

    Args:
        prior_mean: Prior mean of the measurand.
        prior_sd: Positive prior standard deviation.
        first_noise_sd: Positive noise standard deviation of reading one.
        retest_noise_sd: Positive noise standard deviation of reading two.
        spec: Limits, losses and retest cost.
        grid_points: Number of grid points of the scan, at least 21.

    Returns:
        The two expected costs, their difference and the retest region.

    Raises:
        ValueError: If a standard deviation is not positive or the grid is
            too small.

    References:
        [EQ-MEAS-CONF-013], [REF-RAIFFA-SCHLAIFER-1961].

    """
    integer_at_least(grid_points, "grid_points", 0)
    mu = require_finite_real(prior_mean, name="prior_mean")
    s0 = require_finite_real(prior_sd, name="prior_sd")
    n1 = require_finite_real(first_noise_sd, name="first_noise_sd")
    n2 = require_finite_real(retest_noise_sd, name="retest_noise_sd")
    if s0 <= 0.0 or n1 <= 0.0 or n2 <= 0.0:
        raise ValueError("the standard deviations must be positive")
    if grid_points < 21:
        raise ValueError("grid_points must be at least 21")
    s1 = _after_sd(s0, n1)
    s2 = _after_sd(s1, n2)
    spread = math.sqrt(s0 * s0 - s1 * s1)
    one = _expected_loss_after(mu, s0, s1, spec)
    h1 = _accept_half_width(s1, spec)
    centre = 0.5 * (spec.lower + spec.upper)
    accept = None if h1 is None else (centre - h1, centre + h1)

    def gain(m: float) -> float:
        """Return the retest gain at a first posterior mean.

        References:
            [EQ-MEAS-CONF-013].

        """
        return two_sided_retest_gain(m, s1, n2, spec)

    lo_w, hi_w = mu - 9.0 * spread, mu + 9.0 * spread
    if spec.retest_cost == 0.0:
        intervals: list[tuple[float, float]] = [(-math.inf, math.inf)]
    else:
        xs = [lo_w + (hi_w - lo_w) * i / (grid_points - 1) for i in range(grid_points)]
        gs = [gain(x) for x in xs]
        intervals = []
        start: float | None = xs[0] if gs[0] > 0.0 else None
        for i in range(1, grid_points):
            if (gs[i - 1] > 0.0) == (gs[i] > 0.0):
                continue
            root = brent_root(gain, xs[i - 1], xs[i], tolerance=1e-13).root
            if gs[i] > 0.0:
                start = root
            elif start is not None:
                intervals.append((start, root))
                start = None
        if start is not None:
            intervals.append((start, math.inf))

    def density(m: float) -> float:
        """Return the density of the first posterior mean.

        References:
            [EQ-MEAS-CONF-013].

        """
        return _STANDARD.pdf((m - mu) / spread) / spread

    total_gain = 0.0
    probability = 0.0
    for a, b in intervals:
        probability += _STANDARD.cdf((b - mu) / spread) - _STANDARD.cdf(
            (a - mu) / spread
        )
        cuts = [a, b]
        if accept is not None:
            cuts = [a, *[c for c in accept if a < c < b], b]
        for x, y in zip(cuts[:-1], cuts[1:], strict=True):
            total_gain += integrate(
                lambda m: gain(m) * density(m), x, y, abs_tol=1e-16, rel_tol=1e-11
            ).value
    return TwoSidedRetestValue(
        one,
        one - total_gain,
        total_gain,
        probability,
        tuple(intervals),
        accept,
        s1,
        s2,
    )


# --------------------------------------- two items with correlated errors


@dataclass(frozen=True)
class PairModel:
    """Two items with a bivariate normal process and correlated errors.

    The true values are ``q ~ N(mean, Sigma_q)``; the readings are
    ``y = q + e`` with ``e ~ N(0, Sigma_e)`` independent of ``q``.

    Args:
        process_mean: ``(mu_1, mu_2)``.
        process_sd: Positive ``(sigma_1, sigma_2)`` of the process.
        process_correlation: Correlation of the true values in ``[-1, 1]``.
        error_sd: Positive ``(u_1, u_2)`` of the measurement errors.
        error_correlation: Correlation of the errors in ``[-1, 1]``, for
            example from a shared calibration.

    Raises:
        ValueError: If a value is out of range or the covariance of the
            readings is singular.

    References:
        [EQ-MEAS-CONF-014].

    """

    process_mean: tuple[float, float]
    process_sd: tuple[float, float]
    process_correlation: float
    error_sd: tuple[float, float]
    error_correlation: float

    @_equation("EQ-MEAS-CONF-014")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a value is out of range or ``Sigma_q + Sigma_e``
                is singular.

        References:
            [EQ-MEAS-CONF-014]. No mathematical equation is evaluated.

        """
        for v in (*self.process_mean, *self.process_sd, *self.error_sd):
            require_finite_real(v, name="model value")
        if min(*self.process_sd, *self.error_sd) <= 0.0:
            raise ValueError("the standard deviations must be positive")
        for rho in (self.process_correlation, self.error_correlation):
            if not -1.0 <= require_finite_real(rho, name="correlation") <= 1.0:
                raise ValueError("correlations must lie in [-1, 1]")
        s11, s12, s22 = self.reading_covariance
        if s11 * s22 - s12 * s12 <= 0.0:
            raise ValueError("the covariance of the readings is singular")

    @property
    @_equation("EQ-MEAS-CONF-014")
    def process_covariance(self) -> tuple[float, float, float]:
        """Return ``(var_1, cov_12, var_2)`` of the true values.

        Returns:
            The three distinct entries of ``Sigma_q``.

        References:
            [EQ-MEAS-CONF-014]. No mathematical equation is evaluated.

        """
        a, b = self.process_sd
        return a * a, self.process_correlation * a * b, b * b

    @property
    @_equation("EQ-MEAS-CONF-014")
    def reading_covariance(self) -> tuple[float, float, float]:
        """Return ``(var_1, cov_12, var_2)`` of the readings ``y``.

        Returns:
            The entries of ``Sigma_q + Sigma_e``.

        References:
            [EQ-MEAS-CONF-014]. No mathematical equation is evaluated.

        """
        a, b = self.error_sd
        q11, q12, q22 = self.process_covariance
        return (
            q11 + a * a,
            q12 + self.error_correlation * a * b,
            q22 + b * b,
        )


@dataclass(frozen=True)
class PairPosterior:
    """Bivariate normal posterior of two true values.

    Args:
        mean: Posterior means.
        sd: Posterior standard deviations.
        correlation: Posterior correlation.

    References:
        [EQ-MEAS-CONF-014].

    """

    mean: tuple[float, float]
    sd: tuple[float, float]
    correlation: float


@_equation("EQ-MEAS-CONF-014")
@_scientific_method(
    "uncertis.pair_posterior", operation="engineering.risk.correlated_pair_inference"
)
def pair_posterior(model: PairModel, readings: tuple[float, float]) -> PairPosterior:
    """Return the posterior of the two true values given both readings.

    With ``S = Sigma_q + Sigma_e`` the posterior is normal with mean
    ``mu + Sigma_q S^{-1} (y - mu)`` and covariance
    ``Sigma_q - Sigma_q S^{-1} Sigma_q`` [EQ-MEAS-CONF-014].

    Args:
        model: Process and error model.
        readings: The two readings.

    Returns:
        The posterior means, standard deviations and correlation.

    Raises:
        ValueError: If a reading is not finite.

    References:
        [EQ-MEAS-CONF-014].

    """
    y1 = require_finite_real(readings[0], name="reading 1")
    y2 = require_finite_real(readings[1], name="reading 2")
    q11, q12, q22 = model.process_covariance
    s11, s12, s22 = model.reading_covariance
    det = s11 * s22 - s12 * s12
    i11, i12, i22 = s22 / det, -s12 / det, s11 / det
    # gain K = Sigma_q S^{-1}
    k11, k12 = q11 * i11 + q12 * i12, q11 * i12 + q12 * i22
    k21, k22 = q12 * i11 + q22 * i12, q12 * i12 + q22 * i22
    d1, d2 = y1 - model.process_mean[0], y2 - model.process_mean[1]
    mean = (
        model.process_mean[0] + k11 * d1 + k12 * d2,
        model.process_mean[1] + k21 * d1 + k22 * d2,
    )
    # covariance Sigma_q - K Sigma_q
    c11 = q11 - (k11 * q11 + k12 * q12)
    c12 = q12 - (k11 * q12 + k12 * q22)
    c22 = q22 - (k21 * q12 + k22 * q22)
    sd1, sd2 = math.sqrt(max(c11, 0.0)), math.sqrt(max(c22, 0.0))
    rho = 0.0 if sd1 * sd2 == 0.0 else max(-1.0, min(1.0, c12 / (sd1 * sd2)))
    return PairPosterior(mean, (sd1, sd2), rho)


@_equation("EQ-MEAS-CONF-014")
@_equation("EQ-REL-BVN-001")
def _rectangle(
    mean: tuple[float, float],
    sd: tuple[float, float],
    rho: float,
    lower: tuple[float, float],
    upper: tuple[float, float],
) -> float:
    """Return the probability of a rectangle under a bivariate normal law.

    Args:
        mean: Means.
        sd: Positive standard deviations.
        rho: Correlation.
        lower: Lower corner (may be ``-inf``).
        upper: Upper corner (may be ``inf``).

    Returns:
        ``P(lower_1 <= X_1 <= upper_1, lower_2 <= X_2 <= upper_2)`` by
        inclusion and exclusion of four bivariate distribution functions.

    References:
        [EQ-MEAS-CONF-014], [EQ-REL-BVN-001].

    """
    a1, a2 = ((lower[i] - mean[i]) / sd[i] for i in (0, 1))
    b1, b2 = ((upper[i] - mean[i]) / sd[i] for i in (0, 1))
    value = (
        bivariate_normal_cdf(b1, b2, rho, relative_tail=False)
        - bivariate_normal_cdf(a1, b2, rho, relative_tail=False)
        - bivariate_normal_cdf(b1, a2, rho, relative_tail=False)
        + bivariate_normal_cdf(a1, a2, rho, relative_tail=False)
    )
    return min(max(value, 0.0), 1.0)


@_equation("EQ-MEAS-CONF-014")
def _limits(
    value: float | tuple[float, float] | None, default: float
) -> tuple[float, float]:
    """Return a per-item limit pair from a scalar, a pair or ``None``.

    Args:
        value: One limit for both items, a pair, or ``None`` for ``default``.
        default: The limit used for ``None``.

    Returns:
        The two limits.

    References:
        [EQ-MEAS-CONF-014]. No mathematical equation is evaluated.

    """
    if value is None:
        return default, default
    if isinstance(value, tuple):
        return value
    return value, value


@dataclass(frozen=True)
class PairConformance:
    """Conformance probabilities of two items from their joint posterior.

    Args:
        first: ``P(item 1 conforms)``.
        second: ``P(item 2 conforms)``.
        both: ``P(both conform)``.
        independent_both: ``first * second``, what independence would give.

    References:
        [EQ-MEAS-CONF-014].

    """

    first: float
    second: float
    both: float
    independent_both: float


@_equation("EQ-MEAS-CONF-014")
@_source(
    "REF-JCGM-106-2012",
    where="Section 7.1.1, Eq. (4)",
    review="equation_read",
    relation="background",
    note=(
        "The source defines conformance mass for one item; joint mass for a "
        "pair extends that event."
    ),
)
@_scientific_method(
    "uncertis.pair_conformance_probabilities",
    operation="engineering.conformity.tolerance_coverage_probability",
)
def pair_conformance_probabilities(
    posterior: PairPosterior,
    *,
    lower: float | tuple[float, float] | None = None,
    upper: float | tuple[float, float] | None = None,
) -> PairConformance:
    """Return the marginal and joint conformance probabilities of two items.

    The joint probability is a bivariate normal rectangle probability with
    the posterior correlation [EQ-MEAS-CONF-014].

    Args:
        posterior: Joint posterior of the two true values.
        lower: Lower tolerance limit, one value or one per item; ``None`` for
            no lower limit.
        upper: Upper tolerance limit, one value or one per item; ``None`` for
            no upper limit.

    Returns:
        The two marginal probabilities, the joint one and the product.

    Raises:
        ValueError: If no limit is given or a limit pair is reversed.

    References:
        [EQ-MEAS-CONF-014], [REF-JCGM-106-2012, Section 7.1.1, Eq. (4)].

    """
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = _limits(lower, -math.inf)
    hi = _limits(upper, math.inf)
    if lo[0] >= hi[0] or lo[1] >= hi[1]:
        raise ValueError("each lower limit must be below its upper limit")
    mean, sd, rho = posterior.mean, posterior.sd, posterior.correlation
    inf = math.inf
    first = _rectangle(mean, sd, rho, (lo[0], -inf), (hi[0], inf))
    second = _rectangle(mean, sd, rho, (-inf, lo[1]), (inf, hi[1]))
    both = _rectangle(mean, sd, rho, lo, hi)
    return PairConformance(first, second, both, first * second)


@dataclass(frozen=True)
class PairGlobalRisks:
    """Global risks of accepting a pair only when both readings are accepted.

    Args:
        consumer_risk: ``P(accept pair and not both conform)``.
        producer_risk: ``P(reject pair and both conform)``.
        probability_accept: ``P(both readings in their acceptance intervals)``.
        probability_both_conforming: ``P(both true values conform)``.
        accept_and_both_conforming: ``P(accept pair and both conform)``.

    References:
        [EQ-MEAS-CONF-014].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_both_conforming: float
    accept_and_both_conforming: float


@_equation("EQ-MEAS-CONF-014")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The event definitions are reused for a pair; their bivariate "
        "dependence and integration are local."
    ),
)
@_scientific_method(
    "uncertis.pair_global_risks", operation="engineering.conformity.global_risks"
)
def pair_global_risks(
    model: PairModel,
    *,
    lower: float | tuple[float, float],
    upper: float | tuple[float, float],
    accept_lower: float | tuple[float, float] | None = None,
    accept_upper: float | tuple[float, float] | None = None,
    order: int = 64,
) -> PairGlobalRisks:
    """Return the global risks of a lot decided by both readings.

    The pair is accepted when reading ``i`` lies in ``[A_L_i, A_U_i]`` for
    both items. With the readings ``y ~ N(mu, S)``,
    ``P(accept and both conform) = int_{A} f_y(y) P(q in T | y) dy``, a
    smooth integral over a finite rectangle evaluated by a tensor
    Gauss-Legendre rule with ``P(q in T | y)`` from
    :func:`pair_conformance_probabilities`. The consumer's risk is
    ``P(accept) - P(accept and both conform)`` and the producer's risk
    ``P(both conform) - P(accept and both conform)`` [EQ-MEAS-CONF-014].
    A positive error correlation raises the chance that both readings err the
    same way, which raises both risks for a positively correlated process.

    Args:
        model: Process and error model.
        lower: Lower tolerance limit, one value or one per item.
        upper: Upper tolerance limit, one value or one per item.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.
        order: Gauss-Legendre nodes per axis.

    Returns:
        The lot's consumer's and producer's risks and their parts.

    Raises:
        ValueError: If a limit pair is reversed, an acceptance limit is not
            finite or ``order`` is below 8.

    References:
        [EQ-MEAS-CONF-014], [REF-JCGM-106-2012, Section 9.5.2].

    """
    if order < 8:
        raise ValueError("order must be at least 8")
    lo, hi = _limits(lower, -math.inf), _limits(upper, math.inf)
    alo = _limits(accept_lower, 0.0) if accept_lower is not None else lo
    ahi = _limits(accept_upper, 0.0) if accept_upper is not None else hi
    if not all(math.isfinite(v) for v in (*alo, *ahi)):
        raise ValueError("the acceptance limits must be finite")
    if lo[0] >= hi[0] or lo[1] >= hi[1] or alo[0] >= ahi[0] or alo[1] >= ahi[1]:
        raise ValueError("each lower limit must be below its upper limit")
    s11, s12, s22 = model.reading_covariance
    sd_y = (math.sqrt(s11), math.sqrt(s22))
    rho_y = s12 / (sd_y[0] * sd_y[1])
    p_accept = _rectangle(model.process_mean, sd_y, rho_y, alo, ahi)
    q11, q12, q22 = model.process_covariance
    sd_q = (math.sqrt(q11), math.sqrt(q22))
    p_both = _rectangle(model.process_mean, sd_q, q12 / (sd_q[0] * sd_q[1]), lo, hi)
    nodes, weights = _legendre_rule(order)
    half = [0.5 * (ahi[i] - alo[i]) for i in (0, 1)]
    mid = [0.5 * (ahi[i] + alo[i]) for i in (0, 1)]
    det_y = 1.0 - rho_y * rho_y
    norm = 1.0 / (2.0 * math.pi * sd_y[0] * sd_y[1] * math.sqrt(det_y))
    joint = 0.0
    for xi, wi in zip(nodes, weights, strict=True):
        y1 = mid[0] + half[0] * xi
        z1 = (y1 - model.process_mean[0]) / sd_y[0]
        for xj, wj in zip(nodes, weights, strict=True):
            y2 = mid[1] + half[1] * xj
            z2 = (y2 - model.process_mean[1]) / sd_y[1]
            quad = (z1 * z1 - 2.0 * rho_y * z1 * z2 + z2 * z2) / det_y
            post = pair_posterior(model, (y1, y2))
            p_ok = _rectangle(post.mean, post.sd, post.correlation, lo, hi)
            joint += wi * wj * norm * math.exp(-0.5 * quad) * p_ok
    joint *= half[0] * half[1]
    return PairGlobalRisks(p_accept - joint, p_both - joint, p_accept, p_both, joint)
