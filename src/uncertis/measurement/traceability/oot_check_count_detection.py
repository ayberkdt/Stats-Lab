"""Checks whose detection probability depends on how many checks a failure has passed.

An extension of :mod:`uncertis.measurement.traceability.oot_frailty_imperfect` and
:mod:`uncertis.measurement.traceability.oot_age_detection_piecewise` for the time to
out-of-tolerance of an instrument. The instrument is checked at
``tau, 2 tau, ...``. A failure that happened at ``X`` in the cell
``((i - 1) tau, i tau]`` meets the checks ``i, i + 1, ...``; at its ``n``-th
check (``n = 1, 2, ...``, counted from the first check after the failure) it
is found, independently of the earlier checks, with probability ``p_n``. So
the probability depends on the number ``n - 1`` of earlier checks the failure
has survived undetected, and not on the calendar index of the check or on the
time since the failure (that is the model of
:mod:`uncertis.measurement.traceability.oot_age_detection_piecewise`). Two parts.

Part A, the policy. The instrument is replaced when a failure is found or at
the age ``T`` and a replacement takes a downtime, as in
:func:`uncertis.measurement.traceability.oot_frailty_imperfect.imperfect_checked_cycle`:

- :class:`CheckCountDetection` is the table ``p_1, ..., p_J`` with the last
  value held for ``n > J``, with the constant table and two stated families
  (``p_n = 1 - (1 - p_1) rho^(n-1)`` and ``p_n = p_1 rho^(n-1)``, truncated at
  a stated length and then held) [EQ-MEAS-TRC-110];
- :func:`check_count_cycle` gives the expected length of a cycle, the
  expected undetected time, the probabilities of failure and of detection and
  the expected cost, from a forward recursion over the checks whose state is
  the number of checks that the undetected failures have passed
  [EQ-MEAS-TRC-110];
- :func:`check_count_cost_rate` is the long-run cost rate by the
  renewal-reward theorem and :func:`optimal_check_count_age` its minimizer
  over the age [EQ-MEAS-TRC-111]; with a constant table they are
  :func:`uncertis.measurement.traceability.oot_frailty_imperfect.imperfect_checked_cost_rate`
  and
  :func:`uncertis.measurement.traceability.oot_frailty_imperfect.optimal_imperfect_checked_age`;
- :func:`simulate_check_count_replacement` is a seeded renewal simulation used
  as a check, never as an expected value.

Part B, estimation from check histories. A history of an item is the number
``k`` of checks made before it left (found at the check ``k``, or replaced
without a find after ``k`` checks); the failure time is never seen.
:class:`CheckHistory`, :func:`simulate_check_histories`,
:func:`check_history_loglikelihood`, :func:`fit_check_count_detection`,
:func:`fit_fading_detection` and :func:`detection_trend_test`:

- the probability of a history is a sum over the cell of the failure and the
  count at which it was found, with the Weibull cell probabilities
  ``S((i - 1) tau) - S(i tau)`` [EQ-MEAS-TRC-112];
- the maximum is found by a damped Newton iteration on central differences of
  the log-likelihood from five starts (three for the fading model), with the
  inverse observed
  information as covariance; parameters that the histories cannot identify
  are refused [EQ-MEAS-TRC-112], [EQ-MEAS-TRC-113];
- a likelihood-ratio test of a constant probability against a fading one
  [EQ-MEAS-TRC-113].

What is derived here, what is classical and not read, and what the tests check.
    Derived here: the recursion of Part A over the number of checks passed, its
    closed tail for an age that is infinite, the identity
    ``E[U] = L - E[min(X, T)]`` for the undetected time, the probability of a
    check history, the order conditions of identifiability and the fact that
    one check only identifies the product ``F(tau) p_1``. Classical and not
    read: the renewal-reward theorem, Weibull survival, maximum likelihood
    with the inverse observed information as asymptotic covariance, and the
    null law ``(chi2_0 + chi2_1) / 2`` of the likelihood-ratio statistic for a
    parameter on the boundary of its range. The tests check Part A against
    the constant-probability policy of ``oot_frailty_imperfect`` (relative
    1e-10), a double sum over the failure cell and the count, an exhaustive
    scan and seeded renewal simulations; the likelihood against a brute-force
    sum over the failure interval and the detection index and a seeded
    simulation of histories; the estimates against the truth in standard
    errors over seeded records and the empirical SD against the reported
    standard errors; the likelihood-ratio level over seeded records under a
    constant probability. No published method is implemented under its name.

Assumptions:
    A Weibull time to failure, checks at a known fixed interval that find a
    failure independently with a probability that depends only on the number
    of checks it has passed, a failure that does not stop the use of the
    instrument until it is found, renewal to an as-good-as-new instrument,
    independent items, and a replacement without a find that does not depend
    on the unobserved failure time (the number of checks made is given).

Common pitfalls:
    - Only the index of the check that finds the failure is seen, so the
      lifetime law and the detection probabilities are separated only by the
      parametric form of the lifetime (a Weibull law) and by the shape of the
      distribution of the index. With one check per item only the product
      ``F(tau) p_1`` is identified; with ``M`` checks per item at most ``M``
      numbers (the probabilities of being found at the checks ``1..M``) are
      identified, so a model with more than ``M`` parameters is refused.
    - Even when the order condition holds the likelihood can be nearly flat
      along a ridge (a long lifetime with a high detection against a short
      one with a low detection); a singular information matrix is refused and
      not replaced by a guess, and a detection probability driven to 1 is
      reported at the boundary of the search range with no covariance.
    - A table ``p_1, ..., p_J`` with the last value held is a model of the
      counts ``1..J``; a probability for a count that no history reaches is
      not estimated and the table is refused when it is longer than the
      number of parameters allows.
    - With a detection probability that falls with the count a failure may
      never be found, so an age of infinity is refused when the held value is
      below 1e-12.
    - The cost rate is not smooth in the age: it has a kink at every multiple
      of the check interval and its minimum can sit at a check.
    - The likelihood-ratio statistic of a constant against a fading
      probability has a boundary null (the fading factor is at its largest
      value); the p-value of :func:`detection_trend_test` uses the classical
      mixture law, which is asymptotic and is checked here only by a seeded
      level study of 50 records (weak evidence: it cannot detect a level
      below about 0.14); the fading factor is searched up to 0.99909 and not 1, so
      the statistic is floored at zero.

References:
    [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-072], [EQ-MEAS-TRC-073],
    [EQ-MEAS-TRC-110], [EQ-MEAS-TRC-111], [EQ-MEAS-TRC-112],
    [EQ-MEAS-TRC-113].

"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import positive_real as _positive
from uncertis.core._checks import seeded_generator
from uncertis.core._scalar import logistic as _expit
from uncertis.core._scalar import logit as _logit
from uncertis.measurement.traceability.oot_covariates_modes import _covariance
from uncertis.measurement.traceability.oot_cure_checked import (
    _golden,
    _mean_min,
    _survival,
)
from uncertis.measurement.traceability.oot_frailty_imperfect import (
    ImperfectCheckCosts,
    ImperfectCheckedCycle,
    OptimalImperfectCheckedAge,
    _probability,
)
from uncertis.measurement.traceability.oot_noisy_replacement import (
    ReplacementSimulation,
)
from uncertis.numerics.linalg import solve_spd

__all__ = [
    "CheckCountDetection",
    "CheckCountFit",
    "CheckHistory",
    "DetectionTrendTest",
    "check_count_cost_rate",
    "check_count_cycle",
    "check_history_loglikelihood",
    "detection_trend_test",
    "fit_check_count_detection",
    "fit_fading_detection",
    "optimal_check_count_age",
    "simulate_check_count_replacement",
    "simulate_check_histories",
]

_MAX_CHECKS = 20000
_MAX_TABLE = 1500
_GRID_CHECKS = 1500
_LOGIT_LIMIT = 12.0
_BOUNDARY_LOGIT = 9.0
_RHO_LOGIT_LIMIT = 7.0
_RHO_BOUNDARY_LOGIT = 6.0
_LOG_ETA_BOUNDARY = 25.0
_LOG_BETA_BOUNDARY = 3.5
_MAX_FREE = 20
_MIN_HELD = 1e-12

Matrix = tuple[tuple[float, ...], ...]


# ------------------------------------------------------ detection table


@dataclass(frozen=True)
class CheckCountDetection:
    """Probability that a check finds a failure, by the number of checks passed.

    Args:
        probabilities: The table ``p_1, ..., p_J``: ``p_n`` is the probability
            that the ``n``-th check after the failure (``n = 1`` is the first
            check after it) finds it. The last value is held for ``n > J``.
            Each value lies in ``[0, 1]`` and there are at most 1500.

    Raises:
        ValueError: If the table is empty, too long, or a value is not a
            probability.

    References:
        [EQ-MEAS-TRC-110]. No mathematical equation is evaluated.

    """

    probabilities: tuple[float, ...]

    @_equation("EQ-MEAS-TRC-110")
    def __post_init__(self) -> None:
        """Validate the table.

        Raises:
            ValueError: If the table is empty, too long, or a value is not a
                probability.

        References:
            [EQ-MEAS-TRC-110]. No mathematical equation is evaluated.

        """
        values = tuple(
            _probability(p, f"probabilities[{i}]")
            for i, p in enumerate(self.probabilities)
        )
        if not values:
            raise ValueError("probabilities must not be empty")
        if len(values) > _MAX_TABLE:
            raise ValueError(f"at most {_MAX_TABLE} probabilities are allowed")
        object.__setattr__(self, "probabilities", values)

    @property
    @_equation("EQ-MEAS-TRC-110")
    def last(self) -> float:
        """Return the held value, the probability for every count beyond the table.

        Returns:
            ``p_J``.

        References:
            [EQ-MEAS-TRC-110]. No mathematical equation is evaluated.

        """
        return self.probabilities[-1]

    @_equation("EQ-MEAS-TRC-110")
    def probability(self, count: int) -> float:
        """Return ``p_n`` for the ``n``-th check after the failure.

        Args:
            count: The count ``n``, at least 1.

        Returns:
            ``p_n``, with the last table value for ``n`` beyond the table.

        Raises:
            ValueError: If ``count`` is below 1.

        References:
            [EQ-MEAS-TRC-110]. No mathematical equation is evaluated.

        """
        if count < 1:
            raise ValueError("count must be at least 1")
        return self.probabilities[min(count, len(self.probabilities)) - 1]

    @classmethod
    @_equation("EQ-MEAS-TRC-110")
    def constant(cls, probability: float) -> CheckCountDetection:
        """Return the table of one value, the same probability at every check.

        Args:
            probability: The probability ``p`` in ``[0, 1]``.

        Returns:
            The constant detection, the model of
            :func:`uncertis.measurement.traceability.oot_frailty_imperfect.imperfect_checked_cycle`.

        References:
            [EQ-MEAS-TRC-110]. No mathematical equation is evaluated.

        """
        return cls((probability,))

    @classmethod
    @_equation("EQ-MEAS-TRC-110")
    def rising(cls, first: float, rho: float, length: int) -> CheckCountDetection:
        """Return ``p_n = 1 - (1 - p_1) rho^(n-1)`` for ``n <= length``, then held.

        The probability of missing a failure shrinks by the factor ``rho`` at
        every check it has passed, so the detection probability rises from
        ``p_1`` towards 1 when ``rho < 1``. The table is truncated at
        ``length`` and its last value is held, which is exact only for
        ``rho = 0`` or ``rho = 1`` or when the cycle has no more checks than
        ``length``.

        Args:
            first: The probability ``p_1`` in ``[0, 1]``.
            rho: The factor ``rho`` in ``[0, 1]``.
            length: Number of table values, between 1 and 1500.

        Returns:
            The detection table.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-TRC-110].

        """
        p1 = _probability(first, "first")
        r = _probability(rho, "rho")
        if not 1 <= length <= _MAX_TABLE:
            raise ValueError(f"length must lie in [1, {_MAX_TABLE}]")
        return cls(tuple(1.0 - (1.0 - p1) * r ** (n - 1) for n in range(1, length + 1)))

    @classmethod
    @_equation("EQ-MEAS-TRC-110")
    def fading(cls, first: float, rho: float, length: int) -> CheckCountDetection:
        """Return ``p_n = p_1 rho^(n-1)`` for ``n <= length``, then held.

        The detection probability falls by the factor ``rho`` at every check
        the failure has passed (for example a failure that hides itself or an
        operator who stops looking). The table is truncated at ``length`` and
        its last value is held.

        Args:
            first: The probability ``p_1`` in ``[0, 1]``.
            rho: The factor ``rho`` in ``[0, 1]``.
            length: Number of table values, between 1 and 1500.

        Returns:
            The detection table.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-MEAS-TRC-110].

        """
        p1 = _probability(first, "first")
        r = _probability(rho, "rho")
        if not 1 <= length <= _MAX_TABLE:
            raise ValueError(f"length must lie in [1, {_MAX_TABLE}]")
        return cls(tuple(p1 * r ** (n - 1) for n in range(1, length + 1)))


# ------------------------------------------------- the forward recursion


@_equation("EQ-MEAS-TRC-110")
def _forward(
    tau: float,
    eta: float,
    beta: float,
    table: Sequence[float],
    checks: int,
    entries: int,
) -> tuple[list[float], list[float]]:
    """Return the probabilities of being found at the checks and the final state.

    Let ``c_i = S((i - 1) tau) - S(i tau)`` be the probability that the
    failure lies in the cell ``i`` and ``v_s`` (``s = 0, ..., J - 1``) the
    probability that a failure has happened, has not been found and meets its
    ``s + 1``-th check at the check ``j`` about to be made (the state ``J - 1``
    stands for ``J`` or more checks, where the held value ``p_J`` applies). At
    the check ``j`` the failures of the cell ``j`` enter the state 0,
    ``v_0 += c_j``; the failure is found with probability
    ``f_j = sum_s v_s p_{s+1}``; and the survivors ``v_s (1 - p_{s+1})`` move
    to the state ``min(s + 1, J - 1)`` (derived here).

    Args:
        tau: Check interval.
        eta: Weibull scale.
        beta: Weibull shape.
        table: The probabilities ``p_1, ..., p_J``.
        checks: Number of checks made.
        entries: Number of leading cells whose failures enter (``entries <=
            checks``); the later checks only continue the survivors.

    Returns:
        ``(f, v)``: ``f[j - 1]`` is the probability that the failure is found
        at the check ``j`` and ``v`` is the state after the last check; its sum
        is the probability that a failure has happened by the check ``entries``
        and is still undetected after the check ``checks``.

    References:
        [EQ-MEAS-TRC-110].

    """
    n_states = len(table)
    keep = [1.0 - p for p in table]
    v = [0.0] * n_states
    found: list[float] = []
    h_prev = 0.0
    for j in range(1, checks + 1):
        if j <= entries:
            h_now = ((j * tau) / eta) ** beta
            v[0] += math.exp(-h_prev) * -math.expm1(-(h_now - h_prev))
            h_prev = h_now
        found.append(math.fsum(a * b for a, b in zip(v, table, strict=True)))
        w = [0.0] * n_states
        for s in range(n_states):
            w[min(s + 1, n_states - 1)] += v[s] * keep[s]
        v = w
    return found, v


@_equation("EQ-MEAS-TRC-110")
def _operating(
    age: float, tau: float, table: Sequence[float], eta: float, beta: float
) -> tuple[float, float]:
    """Return the expected operating time of a cycle and ``P(detected)``.

    With ``f_j`` of :func:`_forward` for ``m = floor(T / tau)`` checks the
    operating length is ``L = sum_{j<=m} j tau f_j + T [S(m tau) + R_m]`` with
    ``R_m`` the probability of an undetected failure after the check ``m``,
    and ``P_d = sum_j f_j`` (derived here). For ``T = inf`` the failures of the
    cells up to the horizon where ``S`` is below ``1e-26`` enter, the
    recursion continues until the survivors all sit in the last state, and the
    tail ``sum_{k>=1} (m' + k) tau r^(k-1) p R = tau R (m' + 1 / p)`` with
    ``r = 1 - p``, ``p = p_J`` and ``R`` the probability of an undetected
    failure after the check ``m'`` is added to ``L`` and ``R`` to ``P_d``
    (derived here).

    Args:
        age: Age ``T``, positive (``inf`` allowed when ``p_J > 0``).
        tau: Check interval.
        table: The probabilities ``p_1, ..., p_J``.
        eta: Weibull scale.
        beta: Weibull shape.

    Returns:
        ``(L, P(detected before the age))``.

    Raises:
        ValueError: If there would be more than 20000 checks.

    References:
        [EQ-MEAS-TRC-110].

    """
    n_states = len(table)
    if math.isinf(age):
        horizon = int(eta * 60.0 ** (1.0 / beta) / tau) + 2
        total = horizon + n_states
        if total > _MAX_CHECKS:
            raise ValueError("too many checks; use a larger interval")
        found, v = _forward(tau, eta, beta, table, total, horizon)
        rest = math.fsum(v)
        p_last = table[-1]
        length = math.fsum(j * tau * f for j, f in enumerate(found, start=1))
        length += tau * rest * (total + 1.0 / p_last)
        return length, min(math.fsum(found) + rest, 1.0)
    m = int(age / tau)
    if m > _MAX_CHECKS:
        raise ValueError("too many checks; use a larger interval")
    if m == 0:
        return age, 0.0
    found, v = _forward(tau, eta, beta, table, m, m)
    s_m = _survival(m * tau, eta, beta)
    length = math.fsum(j * tau * f for j, f in enumerate(found, start=1))
    length += age * (s_m + math.fsum(v))
    return length, math.fsum(found)


@_equation("EQ-MEAS-TRC-110")
@_scientific_method(
    "uncertis.check_count_cycle",
    operation="measurement.traceability.checked_replacement_cycle",
)
def check_count_cycle(
    age: float,
    interval: float,
    detection: CheckCountDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
) -> ImperfectCheckedCycle:
    """Return the expected cycle of replacement with count-dependent detection.

    The instrument is checked at ``tau, 2 tau, ...``; a failure meets the
    checks after it and is found at its ``n``-th check with probability
    ``p_n`` and the instrument is replaced then or at the age ``T``, whichever
    is first. The operating length ``L`` and the probability ``P_d`` that the
    cycle ends at a check are given by the forward recursion of
    :func:`_operating`; the expected undetected time of a failed instrument is
    ``E[U] = L - E[min(X, T)]`` (derived here, the same identity as for a
    constant probability) and the downtime is ``d_d`` after a detected failure
    and ``d_p`` after the replacement at the age. The expected cost of the
    cycle is ``c_r + c_o F(T) + c_u E[U] + c_d (d_d P_d + d_p (1 - P_d))``
    [EQ-MEAS-TRC-110].

    Args:
        age: Replacement age ``T``, positive; ``inf`` means run until the
            failure is found (then the held probability must be at least 1e-12).
        interval: Time ``tau`` between checks, positive.
        detection: The detection probabilities by count.
        eta: Weibull scale of the time to failure.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        The expected cycle.

    Raises:
        ValueError: If an argument is invalid, ``age`` is infinite with a held
            probability of zero, or there would be more than 20000 checks.

    References:
        [EQ-MEAS-TRC-110].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _positive(interval, "interval")
    t = float(age)
    if math.isnan(t) or t <= 0.0:
        raise ValueError("age must be positive")
    if math.isinf(t) and detection.last < _MIN_HELD:
        raise ValueError(
            "a failure is never found, or its expected time to be found "
            "overflows, with a held probability below 1e-12; use a finite age"
        )
    length_op, found = _operating(t, tau, detection.probabilities, scale, shape)
    fail = 1.0 if math.isinf(t) else -math.expm1(-((t / scale) ** shape))
    undetected = max(length_op - _mean_min(t, scale, shape), 0.0)
    down = costs.downtime_detected * found
    down += costs.downtime_preventive * (1.0 - found)
    cost = (
        costs.replacement_cost
        + costs.failure_cost * fail
        + costs.undetected_cost_rate * undetected
        + costs.downtime_cost_rate * down
    )
    return ImperfectCheckedCycle(
        operating_length=length_op,
        length=length_op + down,
        undetected=undetected,
        failure_probability=fail,
        detected_probability=found,
        expected_cost=cost,
    )


@_equation("EQ-MEAS-TRC-111")
@_scientific_method(
    "uncertis.check_count_cost_rate",
    operation="measurement.traceability.count_policy_cost_rate",
)
def check_count_cost_rate(
    age: float,
    interval: float,
    detection: CheckCountDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
) -> float:
    """Return the long-run cost per unit time with count-dependent detection.

    The cost rate is the expected cost of a cycle over its expected length
    including the downtime (renewal-reward theorem, classical and not read
    here, checked by simulation) [EQ-MEAS-TRC-111].

    Args:
        age: Replacement age, positive (``inf`` for run until found).
        interval: Time between checks, positive.
        detection: The detection probabilities by count.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        The cost rate.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-111].

    """
    cyc = check_count_cycle(age, interval, detection, eta, beta, costs)
    return cyc.expected_cost / cyc.length


@_equation("EQ-MEAS-TRC-110")
def _horizon_checks(tau: float, eta: float, beta: float, n_states: int) -> int:
    """Return the number of checks that a run to detection needs.

    Args:
        tau: Check interval.
        eta: Weibull scale.
        beta: Weibull shape.
        n_states: Length of the detection table.

    Returns:
        The checks up to the horizon where ``S`` is below ``1e-26`` plus the
        length of the table, as used by :func:`_operating`.

    References:
        [EQ-MEAS-TRC-110]. No mathematical equation is evaluated.

    """
    return int(eta * 60.0 ** (1.0 / beta) / tau) + 2 + n_states


@_equation("EQ-MEAS-TRC-111")
@_scientific_method(
    "uncertis.optimal_check_count_age",
    operation="measurement.traceability.optimal_checked_replacement_age",
)
def optimal_check_count_age(
    interval: float,
    detection: CheckCountDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
    *,
    max_age: float | None = None,
) -> OptimalImperfectCheckedAge:
    """Find the replacement age that minimizes the cost rate.

    The cost rate is evaluated on 300 ages with ``(T / eta)^beta`` log-spaced
    between ``1e-12`` and ``50`` (limited to 1500 checks) together with the
    multiples of the interval in that range, compared with the rate of running
    until a failure is found (when the held probability is at least 1e-12 and the
    horizon needs at most 1500 checks), and the best point is refined between
    its neighbours by the multiples of the interval inside that bracket and a
    golden-section minimum on the cell around the best of them. The rate has a
    kink at every multiple of the interval and jumps there when the two
    downtimes differ, so the minimizer can be the limit from the left, an age a
    hair below a check, which is then reported with ``at_check`` true. A second
    local minimum between points is not excluded [EQ-MEAS-TRC-111].

    Args:
        interval: Time between checks, positive.
        detection: The detection probabilities by count.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        max_age: Policy maximum age, positive, or ``None``.

    Returns:
        The recommendation for a person to review; ``run_to_detection_rate``
        is ``inf`` when run to detection is not available.

    Raises:
        ValueError: If an argument is invalid or no finite age is available
            because the held probability is zero and the rate falls
            monotonically.

    References:
        [EQ-MEAS-TRC-111].

    """
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    tau = _positive(interval, "interval")
    cap = None if max_age is None else _positive(max_age, "max_age")
    n_states = len(detection.probabilities)

    def rate(t: float) -> float:
        """Return the cost rate at an age.

        Args:
            t: Replacement age.

        Returns:
            The cost rate of the policy.

        References:
            [EQ-MEAS-TRC-111].

        """
        return check_count_cost_rate(t, tau, detection, scale, shape, costs)

    can_run = (
        detection.last >= _MIN_HELD
        and _horizon_checks(tau, scale, shape, n_states) <= _GRID_CHECKS
    )
    rtf = rate(math.inf) if can_run else math.inf
    n_grid = 300
    lx0, lx1 = math.log(1e-12), math.log(50.0)
    top_age = (_GRID_CHECKS + 0.999) * tau
    ages = {
        scale * math.exp((lx0 + (lx1 - lx0) * i / (n_grid - 1)) / shape)
        for i in range(n_grid)
    }
    ages = {a for a in ages if a <= top_age}
    top = max(ages)
    if top / tau <= 4000.0:
        ages.update(j * tau for j in range(1, min(int(top / tau), _GRID_CHECKS) + 1))
    grid = sorted(ages)
    values = [rate(a) for a in grid]
    i_best = min(range(len(grid)), key=lambda i: values[i])
    finite = i_best < len(grid) - 1 and values[i_best] < rtf
    best_age, best_rate = grid[i_best], values[i_best]
    if finite:
        lo = grid[max(i_best - 1, 0)]
        hi = grid[i_best + 1]
        pts = {lo, hi, best_age}
        first = int(lo / tau) + 1
        last = int(hi / tau)
        if 0 < last - first + 1 <= 2000:
            pts.update(j * tau for j in range(first, last + 1))
        sub = sorted(pts)
        sub_vals = [rate(a) for a in sub]
        j_best = min(range(len(sub)), key=lambda j: sub_vals[j])
        best_age, best_rate = sub[j_best], sub_vals[j_best]
        a = sub[max(j_best - 1, 0)]
        b = sub[min(j_best + 1, len(sub) - 1)]
        if b > a:
            arg, val = _golden(rate, a, b, 1e-14 * b)
            if val < best_rate:
                best_age, best_rate = arg, val
    chosen = best_age if finite else math.inf
    capped = False
    if cap is not None and chosen > cap:
        chosen = cap
        capped = True
    if math.isinf(chosen) and not can_run:
        raise ValueError(
            "no finite age minimizes the rate and a run to detection is not "
            "available (held probability zero or too many checks)"
        )
    final = rate(chosen)
    fail = 1.0 if math.isinf(chosen) else -math.expm1(-((chosen / scale) ** shape))
    at_check = False
    if not math.isinf(chosen):
        ratio = chosen / tau
        at_check = abs(ratio - round(ratio)) < 1e-9 * max(1.0, ratio)
    return OptimalImperfectCheckedAge(
        age=chosen,
        cost_rate=final,
        failure_probability=fail,
        run_to_detection_rate=rtf,
        finite_minimum=finite,
        at_check=at_check,
        capped=capped,
    )


@_equation("EQ-MEAS-TRC-111")
@_scientific_method(
    "uncertis.simulate_check_count_replacement",
    operation="measurement.traceability.count_policy_simulation",
)
def simulate_check_count_replacement(
    age: float,
    interval: float,
    detection: CheckCountDetection,
    eta: float,
    beta: float,
    costs: ImperfectCheckCosts,
    *,
    n_cycles: int,
    seed: int,
) -> ReplacementSimulation:
    """Simulate the renewal process with count-dependent detection.

    Each cycle draws a Weibull time to failure ``X`` by inversion. If
    ``X > m tau`` with ``m = floor(T / tau)`` no check finds it and the cycle
    ends at ``T`` with the preventive downtime. Otherwise the failure meets
    the checks ``ceil(X / tau), ..., m``; its ``n``-th check finds it with a
    Bernoulli draw of probability ``p_n``; the cycle ends at the first check
    that finds it (detected downtime) or, if none does, at ``T``.

    Args:
        age: Replacement age, positive and finite.
        interval: Time between checks, positive.
        detection: The detection probabilities by count.
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.
        n_cycles: Number of cycles, at least 2.
        seed: Seed of the random source.

    Returns:
        The simulated cost rate with a delta-method standard error.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-111] (a check, never an expected value).

    """
    t = _positive(age, "age")
    tau = _positive(interval, "interval")
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    if n_cycles < 2:
        raise ValueError("n_cycles must be at least 2")
    rng = seeded_generator(seed)
    m = math.floor(t / tau)
    sum_c = sum_l = sum_cc = sum_ll = sum_cl = 0.0
    fails = 0
    for _ in range(n_cycles):
        x = scale * (-math.log(1.0 - rng.random())) ** (1.0 / shape)
        end = t
        found = False
        if x <= m * tau:
            first = max(math.ceil(x / tau), 1)
            for j in range(first, m + 1):
                if rng.random() < detection.probability(j - first + 1):
                    end = j * tau
                    found = True
                    break
        down = costs.downtime_detected if found else costs.downtime_preventive
        c = costs.replacement_cost + costs.downtime_cost_rate * down
        if x <= t:
            c += costs.failure_cost + costs.undetected_cost_rate * (end - x)
            fails += 1
        length = end + down
        sum_c += c
        sum_l += length
        sum_cc += c * c
        sum_ll += length * length
        sum_cl += c * length
    n = float(n_cycles)
    mc, ml = sum_c / n, sum_l / n
    rate = mc / ml
    var_c = (sum_cc / n - mc * mc) * n / (n - 1.0)
    var_l = (sum_ll / n - ml * ml) * n / (n - 1.0)
    cov = (sum_cl / n - mc * ml) * n / (n - 1.0)
    var_rate = (var_c - 2.0 * rate * cov + rate * rate * var_l) / (n * ml * ml)
    return ReplacementSimulation(
        cost_rate=rate,
        standard_error=math.sqrt(max(var_rate, 0.0)),
        failure_fraction=fails / n,
        n_cycles=n_cycles,
    )


# --------------------------------------------------- check histories


@dataclass(frozen=True)
class CheckHistory:
    """What the checks of one item showed.

    Args:
        checks: Number ``k`` of checks made before the item left, at least 1:
            the check that found the failure (when ``found``) or the checks
            made up to the replacement without a find.
        found: Whether the check ``k`` found a failure. If not, the item was
            replaced after ``k`` checks without a find (the failure, if any,
            was missed or has not happened).

    Raises:
        ValueError: If ``checks`` is not an integer of at least 1.

    References:
        [EQ-MEAS-TRC-112]. No mathematical equation is evaluated.

    """

    checks: int
    found: bool

    @_equation("EQ-MEAS-TRC-112")
    def __post_init__(self) -> None:
        """Validate the history.

        Raises:
            ValueError: If ``checks`` is not an integer of at least 1 or is
                above 1500.

        References:
            [EQ-MEAS-TRC-112]. No mathematical equation is evaluated.

        """
        if isinstance(self.checks, bool) or not isinstance(self.checks, int):
            raise ValueError("checks must be an integer")
        if not 1 <= self.checks <= _MAX_TABLE:
            raise ValueError(f"checks must lie in [1, {_MAX_TABLE}]")
        object.__setattr__(self, "found", bool(self.found))


@_equation("EQ-MEAS-TRC-112")
@_scientific_method(
    "uncertis.simulate_check_histories",
    operation="measurement.traceability.check_history_simulation",
)
def simulate_check_histories(
    n_items: int,
    interval: float,
    detection: CheckCountDetection,
    eta: float,
    beta: float,
    max_checks: Sequence[int],
    *,
    seed: int,
) -> list[CheckHistory]:
    """Simulate the check histories of items replaced after at most some checks.

    Item ``i`` is replaced without a find after ``max_checks[i mod len]``
    checks. A Weibull failure time ``X`` is drawn by inversion; a failure in
    the cell ``ceil(X / tau)`` meets the checks from that cell on and is found
    at its ``n``-th check with probability ``p_n`` (a seeded generator, a
    check of the likelihood and never an expected value).

    Args:
        n_items: Number of items, at least 1.
        interval: Check interval, positive.
        detection: The detection probabilities by count.
        eta: Weibull scale.
        beta: Weibull shape.
        max_checks: Numbers of checks at replacement, cycled over the items,
            each between 1 and 1500.
        seed: Seed of the random source.

    Returns:
        The histories.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-112] (a check, never an expected value).

    """
    tau = _positive(interval, "interval")
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    if n_items < 1:
        raise ValueError("n_items must be at least 1")
    if len(max_checks) == 0:
        raise ValueError("max_checks must not be empty")
    rng = seeded_generator(seed)
    out: list[CheckHistory] = []
    for i in range(n_items):
        m = max_checks[i % len(max_checks)]
        x = scale * (-math.log(1.0 - rng.random())) ** (1.0 / shape)
        history = CheckHistory(m, False)
        if x <= m * tau:
            first = max(math.ceil(x / tau), 1)
            for j in range(first, m + 1):
                if rng.random() < detection.probability(j - first + 1):
                    history = CheckHistory(j, True)
                    break
        out.append(history)
    return out


@_equation("EQ-MEAS-TRC-112")
def _grouped(
    histories: Sequence[CheckHistory],
) -> tuple[dict[int, int], dict[int, int], int]:
    """Return the counts of finds and of replacements without a find.

    Args:
        histories: The check histories.

    Returns:
        ``(found, censored, m_max)``: the number of histories found at each
        check index, the number replaced without a find after each number of
        checks, and the largest number of checks.

    Raises:
        ValueError: If there are no histories.

    References:
        [EQ-MEAS-TRC-112]. No mathematical equation is evaluated.

    """
    if len(histories) == 0:
        raise ValueError("histories must not be empty")
    found = Counter(h.checks for h in histories if h.found)
    censored = Counter(h.checks for h in histories if not h.found)
    m_max = max(h.checks for h in histories)
    return dict(found), dict(censored), m_max


@_equation("EQ-MEAS-TRC-112")
def _loglik(
    tau: float,
    eta: float,
    beta: float,
    table: Sequence[float],
    found: dict[int, int],
    censored: dict[int, int],
    m_max: int,
) -> float:
    """Return the log-likelihood of grouped check histories.

    A history found at the check ``k`` has probability ``f_k`` and one
    replaced without a find after ``m`` checks has probability
    ``S(m tau) + R_m`` (derived here: the failure is in the cell ``i <= k``
    and is found at its ``k - i + 1``-th check, or it is after the check ``m``
    or was missed at all its checks up to ``m``). With one table value the
    probabilities come from a scalar recursion, with several from the
    convolutions ``f_k = sum_i c_i g_{k-i+1}`` and
    ``R_m = sum_i c_i q_{m-i+1}`` of the cell probabilities ``c_i`` with
    ``g_n = q_{n-1} p_n`` and ``q_n = prod_{l<=n} (1 - p_l)``; both equal the
    recursion of :func:`_forward`.

    Args:
        tau: Check interval.
        eta: Weibull scale.
        beta: Weibull shape.
        table: The probabilities ``p_1, ..., p_J``.
        found: Number of histories found at each check index.
        censored: Number of histories replaced without a find, by checks.
        m_max: Largest number of checks.

    Returns:
        The log-likelihood, ``-inf`` if a probability of a seen history is not
        positive.

    References:
        [EQ-MEAS-TRC-112].

    """
    n_states = len(table)
    keep = [1.0 - p for p in table]
    h_prev = 0.0
    total = 0.0
    if n_states == 1:
        # one state: the same recursion with scalars (the held constant table)
        carry = 0.0
        p_one, keep_one = table[0], keep[0]
        for j in range(1, m_max + 1):
            h_now = ((j * tau) / eta) ** beta
            carry += math.exp(-h_prev) * -math.expm1(-(h_now - h_prev))
            h_prev = h_now
            f_one = carry * p_one
            carry *= keep_one
            n_f = found.get(j, 0)
            if n_f:
                if not f_one > 0.0:
                    return -math.inf
                total += n_f * math.log(f_one)
            n_c = censored.get(j, 0)
            if n_c:
                prob = math.exp(-h_now) + carry
                if not prob > 0.0:
                    return -math.inf
                total += n_c * math.log(prob)
        return total
    # several states: the convolution of the cell probabilities with the law
    # of the number of checks a failure needs, g_n = q_{n-1} p_n, and with the
    # probability q_n of being missed at n checks
    cells: list[float] = []
    for j in range(1, m_max + 1):
        h_now = ((j * tau) / eta) ** beta
        cells.append(math.exp(-h_prev) * -math.expm1(-(h_now - h_prev)))
        h_prev = h_now
    g_law: list[float] = []
    q_miss: list[float] = []
    q_run = 1.0
    for n in range(1, m_max + 1):
        p_n = table[min(n, n_states) - 1]
        g_law.append(q_run * p_n)
        q_run *= 1.0 - p_n
        q_miss.append(q_run)
    for k in range(1, m_max + 1):
        n_f = found.get(k, 0)
        if n_f:
            f = sum(map(mul, cells[:k], g_law[k - 1 :: -1]))
            if not f > 0.0:
                return -math.inf
            total += n_f * math.log(f)
        n_c = censored.get(k, 0)
        if n_c:
            rest = sum(map(mul, cells[:k], q_miss[k - 1 :: -1]))
            prob = math.exp(-(((k * tau) / eta) ** beta)) + rest
            if not prob > 0.0:
                return -math.inf
            total += n_c * math.log(prob)
    return total


@_equation("EQ-MEAS-TRC-112")
@_scientific_method(
    "uncertis.check_history_loglikelihood",
    operation="measurement.traceability.check_detection_likelihood",
)
def check_history_loglikelihood(
    histories: Sequence[CheckHistory],
    interval: float,
    detection: CheckCountDetection,
    eta: float,
    beta: float,
) -> float:
    """Return the log-likelihood of check histories.

    The failure time is Weibull and never seen. A history found at the check
    ``k`` has probability ``sum_{i<=k} c_i q_{k-i} p_{k-i+1}`` with
    ``c_i = S((i - 1) tau) - S(i tau)`` and ``q_n = prod_{l<=n} (1 - p_l)``
    (the failure is in the cell ``i`` and is missed at its first ``k - i``
    checks and found at the next one); one replaced without a find after ``m``
    checks has probability ``S(m tau) + sum_{i<=m} c_i q_{m-i+1}``. The
    likelihood is the product over the items, computed by the recursion of
    :func:`_forward` (derived here) [EQ-MEAS-TRC-112].

    Args:
        histories: The check histories, at least one.
        interval: Check interval, positive.
        detection: The detection probabilities by count.
        eta: Weibull scale.
        beta: Weibull shape.

    Returns:
        The log-likelihood (``-inf`` if a seen history has probability zero).

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-TRC-112].

    """
    tau = _positive(interval, "interval")
    scale = _positive(eta, "eta")
    shape = _positive(beta, "beta")
    found, censored, m_max = _grouped(histories)
    return _loglik(tau, scale, shape, detection.probabilities, found, censored, m_max)


# --------------------------------------------------- the maximization


@_equation("EQ-MEAS-TRC-113")
def _gradient(
    f: Callable[[Sequence[float]], float],
    x: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> list[float]:
    """Return central differences of a function inside a box.

    Args:
        f: Function of a vector.
        x: Point inside the box.
        lower: Lower bounds of the components.
        upper: Upper bounds of the components.

    Returns:
        ``(f(x + h e_i) - f(x - h e_i)) / (2 h)`` with ``h = 1e-6``; where
        ``x_i + h`` would leave the box the one-sided second-order difference
        ``(3 f(x) - 4 f(x - h e_i) + f(x - 2 h e_i)) / (2 h)`` is used (and
        the mirror image at the lower bound).

    References:
        [EQ-MEAS-TRC-113]. Numerical differentiation.

    """
    h = 1e-6
    out: list[float] = []
    f0 = f(x)
    for i in range(len(x)):
        up = list(x)
        dn = list(x)
        if x[i] + h > upper[i]:
            up[i] -= h
            dn[i] -= 2.0 * h
            out.append((3.0 * f0 - 4.0 * f(up) + f(dn)) / (2.0 * h))
        elif x[i] - h < lower[i]:
            up[i] += h
            dn[i] += 2.0 * h
            out.append((-3.0 * f0 + 4.0 * f(up) - f(dn)) / (2.0 * h))
        else:
            up[i] += h
            dn[i] -= h
            out.append((f(up) - f(dn)) / (2.0 * h))
    return out


@_equation("EQ-MEAS-TRC-113")
def _hessian(
    f: Callable[[Sequence[float]], float], x: Sequence[float], *, fast: bool = False
) -> Matrix:
    """Return second differences of a function.

    Args:
        f: Function of a vector.
        x: Point.
        fast: If true, the off-diagonal entries use the one-sided stencil
            ``(f(x + h e_i + h e_j) - f(x + h e_i) - f(x + h e_j) + f(x)) / h^2``
            (error of order ``h``, used for the Newton direction); if false
            they use the four-point central stencil (error of order ``h^2``,
            used for the covariance).

    Returns:
        The symmetric matrix of second differences with step ``1e-4``.

    References:
        [EQ-MEAS-TRC-113]. Numerical differentiation.

    """
    h = 1e-4
    n = len(x)
    f0 = f(x)
    rows = [[0.0] * n for _ in range(n)]
    plus: list[float] = []
    for i in range(n):
        up = list(x)
        dn = list(x)
        up[i] += h
        dn[i] -= h
        f_up = f(up)
        plus.append(f_up)
        rows[i][i] = (f_up - 2.0 * f0 + f(dn)) / (h * h)
    for i in range(n):
        for j in range(i + 1, n):
            if fast:
                z = list(x)
                z[i] += h
                z[j] += h
                rows[i][j] = rows[j][i] = (f(z) - plus[i] - plus[j] + f0) / (h * h)
                continue
            vals = []
            for si in (1.0, -1.0):
                for sj in (1.0, -1.0):
                    z = list(x)
                    z[i] += si * h
                    z[j] += sj * h
                    vals.append(si * sj * f(z))
            rows[i][j] = rows[j][i] = sum(vals) / (4.0 * h * h)
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-TRC-113")
def _newton(
    f: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> tuple[list[float], float, float, bool]:
    """Maximize a function in a box by a damped Newton iteration.

    Args:
        f: Function to maximize; ``-inf`` outside its domain.
        x0: Starting vector inside the box.
        lower: Lower bounds of the components.
        upper: Upper bounds of the components.

    Returns:
        ``(x, f(x), largest free gradient component, converged)``. A component
        that sits on a bound with the gradient pointing out of the box is
        held (active set); the step on the others solves minus the Hessian of
        second differences against the gradient, with a multiple of the
        identity added (a Levenberg-Marquardt ridge, from 1e-4 of the largest
        diagonal element and multiplied by 10 until the matrix is positive
        definite) when it is not positive definite, is clipped to the box and
        halved until the function does not fall, and no component moves by
        more than 3. It stops when the Newton decrement is below ``1e-9`` and
        the free gradient below ``gtol = max(1e-4, 1e-9 (1 + |f|))`` (the
        noise floor of central differences of step ``1e-6`` is about
        ``2e-10 |f|``, so the tolerance grows with the size of the
        log-likelihood), or when the step is below ``1e-9``,
        or after 150 steps.

    References:
        [EQ-MEAS-TRC-113]. Projected damped Newton iteration (classical, not
        read).

    """
    n = len(x0)
    x = list(x0)
    fx = f(x)

    def free_set(point: Sequence[float], grad: Sequence[float]) -> list[int]:
        """Return the components that are not held on a bound.

        Args:
            point: Current point.
            grad: Gradient at the point.

        Returns:
            Indices whose component is inside the box or whose gradient points
            into it.

        References:
            [EQ-MEAS-TRC-113]. No mathematical equation is evaluated.

        """
        return [
            i
            for i in range(n)
            if not (point[i] <= lower[i] + 1e-12 and grad[i] < 0.0)
            and not (point[i] >= upper[i] - 1e-12 and grad[i] > 0.0)
        ]

    converged = False
    for _ in range(150):
        gtol = max(1e-4, 1e-9 * (1.0 + abs(fx)))
        g = _gradient(f, x, lower, upper)
        free = free_set(x, g)
        if not free:
            converged = True
            break
        hess = _hessian(f, x, fast=True)
        neg = tuple(tuple(-hess[i][j] for j in free) for i in free)
        g_free = tuple(g[i] for i in free)
        ridge = 0.0
        scale = max(abs(neg[i][i]) for i in range(len(free))) + 1.0
        sol = [0.1 * a / (1.0 + abs(a)) for a in g_free]
        finite = all(math.isfinite(v) for row in neg for v in row)
        for attempt in range(40 if finite else 0):
            shifted = tuple(
                tuple(v + (ridge if i == j else 0.0) for j, v in enumerate(row))
                for i, row in enumerate(neg)
            )
            try:
                sol = list(solve_spd(shifted, g_free))
                break
            except ValueError:
                ridge = 1e-4 * scale * 10.0**attempt if attempt else 1e-4 * scale
        direction = [0.0] * n
        for k, i in enumerate(free):
            direction[i] = sol[k]
        decrement = sum(a * d for a, d in zip(g, direction, strict=True))
        if 0.0 <= decrement < 1e-9 and max(abs(g[i]) for i in free) < gtol:
            converged = True
            break
        big = max(abs(d) for d in direction)
        if big > 3.0:
            direction = [d * 3.0 / big for d in direction]
        step = 1.0
        accepted = False
        cand = x
        fc = fx
        for _ in range(60):
            cand = [
                min(max(a + step * d, lo), hi)
                for a, d, lo, hi in zip(x, direction, lower, upper, strict=True)
            ]
            fc = f(cand)
            if math.isfinite(fc) and fc >= fx - 1e-13 * (1.0 + abs(fx)):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = max(abs(g[i]) for i in free) < gtol
            break
        moved = max(abs(a - b) for a, b in zip(cand, x, strict=True))
        x, fx = cand, fc
        if moved < 1e-9:
            g_now = _gradient(f, x, lower, upper)
            free_now = free_set(x, g_now)
            converged = max((abs(g_now[i]) for i in free_now), default=0.0) < gtol
            break
    g_end = _gradient(f, x, lower, upper)
    free_end = free_set(x, g_end)
    norm = max((abs(g_end[i]) for i in free_end), default=0.0)
    return x, fx, norm, converged


@dataclass(frozen=True)
class CheckCountFit:
    """Maximum-likelihood fit of a lifetime law and a count-dependent detection.

    Args:
        model: ``"table"`` (free probabilities ``p_1, ..., p_J``, the last
            held) or ``"fading"`` (``p_n = p_1 rho^(n-1)``).
        eta: Weibull scale.
        beta: Weibull shape.
        detection: The fitted detection probabilities by count (for the
            fading model the table up to the largest number of checks).
        parameter_names: Names of the natural parameters in the order of
            ``estimates`` and ``standard_errors``: ``eta``, ``beta``,
            ``p1`` ... ``pJ`` for the table and ``eta``, ``beta``, ``p1``,
            ``rho`` for the fading model.
        estimates: The natural parameters.
        covariance: Inverse observed information in ``(log eta, log beta,
            logit p_1, ...)`` (``logit rho`` last for the fading model), or
            ``None`` when it is not positive definite.
        standard_errors: Delta-method standard errors of ``estimates``
            (``None`` entries when the covariance is ``None``).
        loglik: Log-likelihood at the solution.
        n_histories: Number of histories.
        n_found: Number of histories that ended with a find.
        converged: Whether the iteration converged.
        gradient_norm: Largest absolute central-difference score at the
            solution.
        at_boundary: Whether a parameter has reached the edge of the search
            range: a probability with a logit beyond 9 in magnitude, for the
            fading model a logit of ``rho`` beyond 6, ``|log eta|`` beyond 25
            or ``|log beta|`` beyond 3.5 (a shape above about 33 or below
            0.03, as for a lifetime that is nearly a point mass). The covariance is
            then ``None``. The maximum is the best of a few local searches and
            is not certified global.

    References:
        [EQ-MEAS-TRC-113]. No mathematical equation is evaluated.

    """

    model: str
    eta: float
    beta: float
    detection: CheckCountDetection
    parameter_names: tuple[str, ...]
    estimates: tuple[float, ...]
    covariance: Matrix | None
    standard_errors: tuple[float | None, ...]
    loglik: float
    n_histories: int
    n_found: int
    converged: bool
    gradient_norm: float
    at_boundary: bool


@_equation("EQ-MEAS-TRC-112")
def _require_identified(histories: Sequence[CheckHistory], n_parameters: int) -> None:
    """Refuse histories from which the parameters cannot be identified.

    The probabilities ``f_k`` of being found at the checks ``k = 1, ..., M``
    (``M`` the largest number of checks) are the only distinct numbers the
    histories carry, because the probability of replacement without a find
    after ``m`` checks is ``1 - sum_{k<=m} f_k`` (derived here); a model with
    more than ``M`` parameters is therefore not identified (a necessary
    condition: a model that passes it may still be unidentified). Fewer finds
    than parameters is not an identifiability condition but a minimum-sample
    rule, applied here because the fit is then unstable. With one check per item only
    ``f_1 = F(tau) p_1`` is seen (the two cannot be separated) and with no
    find nothing is.

    Args:
        histories: The check histories.
        n_parameters: Number of parameters of the model.

    Raises:
        ValueError: If there is no find, fewer finds than parameters, or fewer
            checks than parameters.

    References:
        [EQ-MEAS-TRC-112].

    """
    n_found = sum(1 for h in histories if h.found)
    m_max = max(h.checks for h in histories)
    if n_found == 0:
        raise ValueError(
            "no check found a failure: the detection probabilities and the "
            "lifetime law are not identified"
        )
    if m_max < n_parameters:
        raise ValueError(
            f"the model has {n_parameters} parameters but no item has more than "
            f"{m_max} checks: only the probabilities of being found at the "
            "checks 1..M are identified, so the parameters are not identified"
        )
    if n_found < n_parameters:
        raise ValueError(
            f"too few finds for the number of parameters: only {n_found} "
            f"failures were found for {n_parameters} parameters (a "
            "minimum-sample rule)"
        )


@_equation("EQ-MEAS-TRC-113")
def _starts(
    histories: Sequence[CheckHistory], tau: float
) -> list[tuple[float, float, float]]:
    """Return starting values ``(log eta, log beta, p)`` for the search.

    Args:
        histories: The check histories.
        tau: Check interval.

    Returns:
        Five starts built from the median check index of the finds, with shapes
        1.5, 3, 2.2, 8 (a peaked lifetime) and 0.7 (a heavy one).

    References:
        [EQ-MEAS-TRC-113]. No mathematical equation is evaluated.

    """
    idx = sorted(h.checks for h in histories if h.found)
    med = idx[len(idx) // 2]
    eta0 = tau * (med + 0.5)
    out = []
    for beta0, p0 in ((1.5, 0.5), (3.0, 0.85), (2.2, 0.7), (8.0, 0.3), (0.7, 0.6)):
        out.append((math.log(eta0), math.log(beta0), p0))
    return out


@_equation("EQ-MEAS-TRC-112")
@_equation("EQ-MEAS-TRC-113")
def _fit(
    histories: Sequence[CheckHistory], tau: float, model: str, n_free: int
) -> CheckCountFit:
    """Maximize the likelihood of the table or the fading model.

    Args:
        histories: The check histories.
        tau: Check interval.
        model: ``"table"`` or ``"fading"``.
        n_free: Number of free probabilities of the table (1 for fading).

    Returns:
        The fit.

    Raises:
        ValueError: If the parameters are not identified from the histories
            or the information is singular away from the boundary.

    References:
        [EQ-MEAS-TRC-112], [EQ-MEAS-TRC-113].

    """
    fading = model == "fading"
    n_theta = 4 if fading else 2 + n_free
    _require_identified(histories, n_theta)
    found, censored, m_max = _grouped(histories)

    def table_of(theta: Sequence[float]) -> list[float]:
        """Return the detection table of a parameter vector.

        Args:
            theta: ``(log eta, log beta, logit p...)`` (``logit rho`` last
                for the fading model).

        Returns:
            The probabilities ``p_1, ...``.

        References:
            [EQ-MEAS-TRC-113].

        """
        if fading:
            p1 = _expit(theta[2])
            r = _expit(theta[3])
            return [p1 * r ** (n - 1) for n in range(1, m_max + 1)]
        return [_expit(x) for x in theta[2:]]

    def objective(theta: Sequence[float]) -> float:
        """Return the log-likelihood of a parameter vector.

        Args:
            theta: As in ``table_of``.

        Returns:
            The log-likelihood, ``-inf`` outside the search range.

        References:
            [EQ-MEAS-TRC-112].

        """
        if any(abs(x) > _LOGIT_LIMIT for x in theta[2:]):
            return -math.inf
        if fading and abs(theta[3]) > _RHO_LOGIT_LIMIT:
            return -math.inf
        if abs(theta[0]) > 30.0 or abs(theta[1]) > 8.0:
            return -math.inf
        try:
            return _loglik(
                tau,
                math.exp(theta[0]),
                math.exp(theta[1]),
                table_of(theta),
                found,
                censored,
                m_max,
            )
        except OverflowError:
            return -math.inf

    lower = [-30.0, -8.0] + [-_LOGIT_LIMIT] * (1 if fading else n_free)
    upper = [30.0, 8.0] + [_LOGIT_LIMIT] * (1 if fading else n_free)
    if fading:
        lower.append(-_RHO_LOGIT_LIMIT)
        upper.append(_RHO_LOGIT_LIMIT)
    best: tuple[list[float], float, float, bool] | None = None
    rho_starts = (0.9, 0.6)
    all_starts = _starts(histories, tau)
    for k, (mu, rho_b, p0) in enumerate(all_starts[: 3 if fading else 5]):
        r0 = rho_starts[k % 2]
        start = [mu, rho_b] + [_logit(p0)] * (1 if fading else n_free)
        if fading:
            start.append(_logit(r0))
        if not math.isfinite(objective(start)):
            continue
        cand = _newton(objective, start, lower, upper)
        if math.isfinite(cand[1]) and (best is None or cand[1] > best[1]):
            best = cand
    if best is None:
        raise ValueError("the likelihood cannot be evaluated at the starts")
    theta, ell, grad, ok = best
    at_boundary = any(abs(x) > _BOUNDARY_LOGIT for x in theta[2:])
    if abs(theta[0]) > _LOG_ETA_BOUNDARY or abs(theta[1]) > _LOG_BETA_BOUNDARY:
        at_boundary = True
    if fading and abs(theta[3]) > _RHO_BOUNDARY_LOGIT:
        at_boundary = True
    cov = None if at_boundary else _covariance(_hessian(objective, theta))
    if cov is None and not at_boundary:
        raise ValueError(
            "the observed information is singular: the parameters are not "
            "identified from these histories (or the lifetime shape is far "
            "beyond the usual range, beta above about 33)"
        )
    eta_hat = math.exp(theta[0])
    beta_hat = math.exp(theta[1])
    probs = [_expit(x) for x in theta[2:]]
    natural = [eta_hat, beta_hat, *probs]
    scales = [eta_hat, beta_hat] + [p * (1.0 - p) for p in probs]
    ses: tuple[float | None, ...]
    if cov is None:
        ses = tuple(None for _ in natural)
    else:
        ses = tuple(sc * math.sqrt(max(cov[i][i], 0.0)) for i, sc in enumerate(scales))
    names = ["eta", "beta"]
    if fading:
        names += ["p1", "rho"]
    else:
        names += [f"p{i + 1}" for i in range(n_free)]
    return CheckCountFit(
        model=model,
        eta=eta_hat,
        beta=beta_hat,
        detection=CheckCountDetection(tuple(table_of(theta))),
        parameter_names=tuple(names),
        estimates=tuple(natural),
        covariance=cov,
        standard_errors=ses,
        loglik=ell,
        n_histories=len(histories),
        n_found=sum(found.values()),
        converged=ok,
        gradient_norm=grad,
        at_boundary=at_boundary,
    )


@_equation("EQ-MEAS-TRC-112")
@_equation("EQ-MEAS-TRC-113")
@_scientific_method(
    "uncertis.fit_check_count_detection",
    operation="measurement.traceability.check_detection_fit",
)
def fit_check_count_detection(
    histories: Sequence[CheckHistory], interval: float, *, n_free: int = 1
) -> CheckCountFit:
    """Fit a Weibull lifetime and a table of detection probabilities.

    The log-likelihood of :func:`check_history_loglikelihood` is maximized in
    ``(log eta, log beta, logit p_1, ..., logit p_J)`` with ``J = n_free`` by a
    damped Newton iteration on central differences started from five points
    (shape and probability 1.5 and 0.5, 3 and 0.85, 2.2 and 0.7, 8 and 0.3,
    0.7 and 0.6, scale from the median check index of the finds); the best end
    point is kept and is not certified global. The
    probabilities are ``p_1, ..., p_J`` with ``p_J`` held for later counts, so
    ``n_free = 1`` is a constant probability. The covariance is the inverse
    of minus the matrix of second differences. Parameters that the histories
    cannot identify are refused: no find, fewer finds than parameters, or no
    item with at least as many checks as parameters (derived here, see
    :func:`_require_identified`; the last is a necessary condition and the
    finds rule is a minimum-sample rule, so passing them does not
    guarantee identification), and a singular information away from the
    boundary; a parameter at the edge of its search box (including the scale
    and the shape) is reported with ``at_boundary`` and no covariance
    [EQ-MEAS-TRC-112],
    [EQ-MEAS-TRC-113].

    Args:
        histories: The check histories.
        interval: Check interval, positive.
        n_free: Number ``J`` of free probabilities, between 1 and 20 (the
            second differences cost of the order ``J^2`` likelihood
            evaluations per step).

    Returns:
        The fit.

    Raises:
        ValueError: If an argument is invalid or the parameters are not
            identified.

    References:
        [EQ-MEAS-TRC-112], [EQ-MEAS-TRC-113].

    """
    tau = _positive(interval, "interval")
    if not 1 <= n_free <= _MAX_FREE:
        raise ValueError(f"n_free must lie in [1, {_MAX_FREE}]")
    return _fit(histories, tau, "table", n_free)


@_equation("EQ-MEAS-TRC-112")
@_equation("EQ-MEAS-TRC-113")
@_scientific_method(
    "uncertis.fit_fading_detection",
    operation="measurement.traceability.check_detection_fit",
)
def fit_fading_detection(
    histories: Sequence[CheckHistory], interval: float
) -> CheckCountFit:
    """Fit a Weibull lifetime and a detection probability ``p_1 rho^(n-1)``.

    Four parameters ``(eta, beta, p_1, rho)`` with ``rho`` in ``(0, 1)``,
    maximized as in :func:`fit_check_count_detection` (from three starts, with
    ``rho`` 0.9, 0.6 and 0.9) over ``(log eta, log beta, logit p_1, logit rho)``.
    The constant model is the limit ``rho -> 1``, so a ``rho`` near 1 reports
    a constant probability (``rho`` is searched in ``[0.00091, 0.99909]``,
    the logit of ``rho`` within 7, and a logit beyond 6 is reported as
    ``at_boundary``)
    [EQ-MEAS-TRC-113].

    Args:
        histories: The check histories.
        interval: Check interval, positive.

    Returns:
        The fit.

    Raises:
        ValueError: If an argument is invalid or the parameters are not
            identified.

    References:
        [EQ-MEAS-TRC-112], [EQ-MEAS-TRC-113].

    """
    tau = _positive(interval, "interval")
    return _fit(histories, tau, "fading", 1)


@dataclass(frozen=True)
class DetectionTrendTest:
    """Likelihood-ratio test of a constant detection probability against a fading one.

    Args:
        statistic: ``2 (loglik_fading - loglik_constant)``, not below zero.
        p_value: ``P(chi2_1 > statistic) / 2`` for a positive statistic and 1
            for zero (the classical boundary law, see
            :func:`detection_trend_test`).
        constant: The fit with a constant probability.
        fading: The fit with ``p_n = p_1 rho^(n-1)``.

    References:
        [EQ-MEAS-TRC-113]. No mathematical equation is evaluated.

    """

    statistic: float
    p_value: float
    constant: CheckCountFit
    fading: CheckCountFit


@_equation("EQ-MEAS-TRC-113")
@_scientific_method(
    "uncertis.detection_trend_test",
    operation="measurement.traceability.check_detection_trend_test",
)
def detection_trend_test(
    histories: Sequence[CheckHistory], interval: float
) -> DetectionTrendTest:
    """Test a constant detection probability against ``p_n = p_1 rho^(n-1)``.

    The constant model is the fading model at ``rho = 1``, the edge of the
    range ``rho <= 1``. The statistic is ``2 (loglik_fading - loglik_constant)``
    and, when the true ``rho`` is 1, it is asymptotically distributed as the
    mixture ``(chi2_0 + chi2_1) / 2`` (classical, not read), so the p-value is
    ``P(chi2_1 > stat) / 2 = erfc(sqrt(stat / 2)) / 2`` for a positive
    statistic and 1 for zero. Both fits come from the generic search of
    :func:`fit_check_count_detection` and :func:`fit_fading_detection`; as
    ``rho`` is searched only up to 0.99909 the fading maximum can lie a
    little below the constant one, and the statistic is then floored at zero
    (the supremum over ``rho <= 1`` is not below the constant fit). The
    seeded level of this test is measured in the tests and not assumed
    [EQ-MEAS-TRC-113].

    Args:
        histories: The check histories.
        interval: Check interval, positive.

    Returns:
        The two fits, the statistic and the p-value.

    Raises:
        ValueError: If an argument is invalid or either model is not
            identified from the histories (the constant model can sit on a
            flat ridge of the lifetime law: a seeded record with a shape of
            about 21 has a smallest curvature near ``2e-4`` there, and its
            observed information is positive definite on one platform and not
            on another).

    References:
        [EQ-MEAS-TRC-113].

    """
    tau = _positive(interval, "interval")
    const = _fit(histories, tau, "table", 1)
    fade = _fit(histories, tau, "fading", 1)
    stat = max(2.0 * (fade.loglik - const.loglik), 0.0)
    p_value = 1.0 if stat == 0.0 else 0.5 * math.erfc(math.sqrt(stat / 2.0))
    return DetectionTrendTest(
        statistic=stat, p_value=p_value, constant=const, fading=fade
    )
