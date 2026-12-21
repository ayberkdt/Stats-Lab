"""Wald sequential tests, their exact operating curves and a futility plan.

This module adds to the planning tools of
:mod:`uncertis.measurement.design.power.sample_size` and
:mod:`uncertis.measurement.design.sequential.futility`:

- the **item-by-item binomial sequential sampling plan** of the NIST/SEMATECH
  handbook: two parallel limit lines ``x_a = -h1 + s n`` and
  ``x_r = h2 + s n`` from ``p1``, ``alpha``, ``p2`` and ``beta``, the integer
  acceptance and rejection numbers and the table of a plan
  [EQ-MEAS-PLAN-040];
- **exact operating characteristics of the truncated binomial test**: the
  acceptance and rejection probabilities at the boundary, at truncation, and
  the average sample number, by dynamic programming over the number of
  defectives (an enumeration of all paths) [EQ-MEAS-PLAN-041];
- **Wald's approximations** of the operating characteristic and of the
  average sample number from the identity ``E[exp(h Z)] = 1``, for the
  binomial proportion and for a normal mean with known variance
  [EQ-MEAS-PLAN-042];
- **exact operating characteristics of the truncated normal-mean test** by
  recursive numerical integration of the log-likelihood-ratio process over
  the continuation interval [EQ-MEAS-PLAN-043];
- a **one-sided group-sequential plan with a futility boundary** set by the
  conditional power of the final look, with its exact stopping
  probabilities from the recursive integral of
  :func:`uncertis.measurement.design.group_sequential_operating_characteristics`
  [EQ-MEAS-PLAN-044].

Assumptions:
    Observations are independent. The binomial plan treats each item as an
    independent defective with probability ``p``; the normal plan has a known
    standard deviation. Boundaries are fixed before any data are seen.
    Truncation decides an undecided test by the midline of the two limits;
    that rule is a choice of this library, not of the handbook.

Common pitfalls:
    - The approximations of Wald ignore the overshoot of the boundary. They
      are good for small steps; with large steps (a big ratio ``p2 / p1`` or
      ``|mu1 - mu0| / sigma``) the exact curves of the truncated test
      differ visibly and should be preferred.
    - The nominal ``alpha`` and ``beta`` are bounds on the error rates of
      the untruncated test up to the factors ``1 / (1 - beta)`` and
      ``1 / (1 - alpha)``; a truncated test decided by the midline has
      different error rates, which the exact functions report.
    - The conditional power of the futility rule is that of the final look
      only; with efficacy boundaries at interim looks, the chance of
      rejecting later is at least that large.

References:
    [REF-NIST-SEMATECH-SEQUENTIAL], [REF-LAN-DEMETS-1983],
    [EQ-MEAS-PLAN-012].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.design.power.sample_size import _NORMAL, _panel_nodes
from uncertis.measurement.design.sequential.futility import (
    OperatingCharacteristics,
    group_sequential_operating_characteristics,
)
from uncertis.numerics.optimize import brent_root

__all__ = [
    "BinomialSequentialPlan",
    "FutilityPlan",
    "NormalSequentialPlan",
    "PlanRow",
    "SequentialDecision",
    "SequentialOutcome",
    "WaldApproximation",
    "binomial_sequential_decide",
    "binomial_sequential_exact",
    "binomial_sequential_plan",
    "binomial_wald_approximation",
    "conditional_power",
    "conditional_power_futility_boundaries",
    "normal_sequential_decide",
    "normal_sequential_exact",
    "normal_sequential_plan",
    "normal_wald_approximation",
    "one_sided_futility_plan",
    "sequential_plan_table",
]

_TOLERANCE = 1e-9
_EXP_LIMIT = 700.0


@_equation("EQ-MEAS-PLAN-040")
def _unit_interval(value: float, name: str) -> float:
    """Validate a probability strictly between zero and one.

    Args:
        value: Candidate.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not in the open unit interval.

    References:
        [EQ-MEAS-PLAN-040]. No mathematical equation is evaluated.

    """
    p = require_probability(value, name=name)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return p


@_equation("EQ-MEAS-PLAN-040")
def _error_pair(alpha: float, beta: float) -> tuple[float, float]:
    """Validate the two error rates of a sequential test.

    Args:
        alpha: Probability of rejecting the first hypothesis when true.
        beta: Probability of accepting it when the second is true.

    Returns:
        ``(alpha, beta)`` as floats.

    Raises:
        ValueError: If either is outside ``(0, 1)`` or ``alpha + beta >= 1``.

    References:
        [EQ-MEAS-PLAN-040]. No mathematical equation is evaluated.

    """
    a = _unit_interval(alpha, "alpha")
    b = _unit_interval(beta, "beta")
    if a + b >= 1.0:
        raise ValueError("alpha + beta must be below 1")
    return a, b


# ------------------------------------------------- binomial plan (NIST)


@dataclass(frozen=True)
class BinomialSequentialPlan:
    """Item-by-item binomial sequential sampling plan.

    The cumulative number of defectives after ``n`` items is compared with the
    two parallel lines ``x_a = -h1 + s n`` and ``x_r = h2 + s n``: the lot is
    accepted when it is on or below ``x_a`` and rejected when it is on or
    above ``x_r``.

    Args:
        p1: Acceptable defect rate.
        p2: Rejectable defect rate, above ``p1``.
        alpha: Risk of rejecting a lot with rate ``p1``.
        beta: Risk of accepting a lot with rate ``p2``.
        k: ``log[p2 (1 - p1) / (p1 (1 - p2))]``.
        h1: ``log[(1 - alpha) / beta] / k``.
        h2: ``log[(1 - beta) / alpha] / k``.
        s: ``log[(1 - p1) / (1 - p2)] / k``.

    References:
        [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

    """

    p1: float
    p2: float
    alpha: float
    beta: float
    k: float
    h1: float
    h2: float
    s: float

    @_equation("EQ-MEAS-PLAN-040")
    @_source(
        "REF-NIST-SEMATECH-SEQUENTIAL",
        where="Section 6.2.6",
        relation="background",
    )
    def accept_line(self, n: float) -> float:
        """Return the acceptance line ``x_a = -h1 + s n``.

        Args:
            n: Number of items inspected.

        Returns:
            The cumulative number of defectives on the lower line.

        References:
            [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

        """
        return -self.h1 + self.s * n

    @_equation("EQ-MEAS-PLAN-040")
    @_source(
        "REF-NIST-SEMATECH-SEQUENTIAL",
        where="Section 6.2.6",
        relation="background",
    )
    def reject_line(self, n: float) -> float:
        """Return the rejection line ``x_r = h2 + s n``.

        Args:
            n: Number of items inspected.

        Returns:
            The cumulative number of defectives on the upper line.

        References:
            [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

        """
        return self.h2 + self.s * n

    @_equation("EQ-MEAS-PLAN-040")
    @_source(
        "REF-NIST-SEMATECH-SEQUENTIAL",
        where="Section 6.2.6",
        relation="background",
    )
    def accept_number(self, n: int) -> int | None:
        """Return the acceptance number after ``n`` items.

        It is the largest integer not above ``x_a``; ``None`` when that is
        negative, because acceptance is then impossible.

        Args:
            n: Number of items inspected.

        Returns:
            The acceptance number or ``None``.

        References:
            [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

        """
        value = math.floor(self.accept_line(n) + _TOLERANCE)
        return value if value >= 0 else None

    @_equation("EQ-MEAS-PLAN-040")
    @_source(
        "REF-NIST-SEMATECH-SEQUENTIAL",
        where="Section 6.2.6",
        relation="background",
    )
    def reject_number(self, n: int) -> int | None:
        """Return the rejection number after ``n`` items.

        It is the smallest integer not below ``x_r``; ``None`` when that
        exceeds ``n``, because rejection is then impossible.

        Args:
            n: Number of items inspected.

        Returns:
            The rejection number or ``None``.

        References:
            [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

        """
        value = math.ceil(self.reject_line(n) - _TOLERANCE)
        return value if value <= n else None

    @property
    @_equation("EQ-MEAS-PLAN-042")
    def log_upper(self) -> float:
        """Return ``log[(1 - beta) / alpha]``, the upper log-likelihood limit.

        References:
            [EQ-MEAS-PLAN-042]. No mathematical equation is evaluated beyond
            the definition.

        """
        return math.log((1.0 - self.beta) / self.alpha)

    @property
    @_equation("EQ-MEAS-PLAN-042")
    def log_lower(self) -> float:
        """Return ``log[beta / (1 - alpha)]``, the lower log-likelihood limit.

        References:
            [EQ-MEAS-PLAN-042]. No mathematical equation is evaluated beyond
            the definition.

        """
        return math.log(self.beta / (1.0 - self.alpha))


@_equation("EQ-MEAS-PLAN-040")
@_source("REF-NIST-SEMATECH-SEQUENTIAL", where="Section 6.2.6", relation="background")
@_scientific_method(
    "uncertis.binomial_sequential_plan",
    operation="stats.inference.sequential_test_design",
)
def binomial_sequential_plan(
    p1: float, p2: float, alpha: float, beta: float
) -> BinomialSequentialPlan:
    """Return the item-by-item binomial sequential plan.

    Args:
        p1: Acceptable defect rate in ``(0, 1)``.
        p2: Rejectable defect rate with ``p1 < p2 < 1``.
        alpha: Risk of rejecting a lot of rate ``p1``.
        beta: Risk of accepting a lot of rate ``p2``; ``alpha + beta < 1``.

    Returns:
        The constants ``k``, ``h1``, ``h2`` and ``s`` of the plan.

    Raises:
        ValueError: If the rates or risks are not admissible.

    References:
        [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

    """
    q1 = _unit_interval(p1, "p1")
    q2 = _unit_interval(p2, "p2")
    if q2 <= q1:
        raise ValueError("p2 must exceed p1")
    a, b = _error_pair(alpha, beta)
    k = math.log(q2 * (1.0 - q1) / (q1 * (1.0 - q2)))
    h1 = math.log((1.0 - a) / b) / k
    h2 = math.log((1.0 - b) / a) / k
    s = math.log((1.0 - q1) / (1.0 - q2)) / k
    return BinomialSequentialPlan(q1, q2, a, b, k, h1, h2, s)


@dataclass(frozen=True)
class PlanRow:
    """One row of the table of a binomial sequential plan.

    Args:
        n: Items inspected.
        accept: Acceptance number or ``None`` when acceptance is impossible
            (printed as ``x`` in the handbook).
        reject: Rejection number or ``None`` when rejection is impossible.

    References:
        [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

    """

    n: int
    accept: int | None
    reject: int | None


@_equation("EQ-MEAS-PLAN-040")
@_source("REF-NIST-SEMATECH-SEQUENTIAL", where="Section 6.2.6", relation="background")
@_scientific_method(
    "uncertis.sequential_plan_table", operation="stats.inference.sequential_test_design"
)
def sequential_plan_table(
    plan: BinomialSequentialPlan, n_max: int, n_min: int = 1
) -> tuple[PlanRow, ...]:
    """Return the acceptance and rejection numbers for ``n_min..n_max``.

    Args:
        plan: A plan from :func:`binomial_sequential_plan`.
        n_max: Last sample size of the table.
        n_min: First sample size of the table.

    Returns:
        One :class:`PlanRow` per sample size.

    Raises:
        ValueError: If the range is empty or not positive.

    References:
        [EQ-MEAS-PLAN-040], [REF-NIST-SEMATECH-SEQUENTIAL].

    """
    low = _count(n_min, "n_min", 1)
    high = _count(n_max, "n_max", low)
    return tuple(
        PlanRow(n, plan.accept_number(n), plan.reject_number(n))
        for n in range(low, high + 1)
    )


# ------------------------------------------------- exact outcomes


@dataclass(frozen=True)
class SequentialOutcome:
    """Exact outcome probabilities of a truncated sequential test.

    Args:
        parameter: The true proportion or mean.
        truncation: Largest sample size.
        accept_at_boundary: Probability of accepting on the lower limit.
        reject_at_boundary: Probability of rejecting on the upper limit.
        accept_at_truncation: Probability of reaching the truncation size
            undecided and then accepting by the midline rule.
        reject_at_truncation: The same for rejecting.
        expected_sample_size: Exact average sample number.
        undecided_before_truncation: Probability that the test has not
            stopped before the truncation size; equals the sum of the two
            truncation probabilities.

    References:
        [EQ-MEAS-PLAN-041], [EQ-MEAS-PLAN-043].

    """

    parameter: float
    truncation: int
    accept_at_boundary: float
    reject_at_boundary: float
    accept_at_truncation: float
    reject_at_truncation: float
    expected_sample_size: float
    undecided_before_truncation: float

    @property
    @_equation("EQ-MEAS-PLAN-041")
    def p_accept(self) -> float:
        """Return the probability of accepting, truncation included.

        References:
            [EQ-MEAS-PLAN-041]. No mathematical equation is evaluated beyond
            the sum.

        """
        return self.accept_at_boundary + self.accept_at_truncation

    @property
    @_equation("EQ-MEAS-PLAN-041")
    def p_reject(self) -> float:
        """Return the probability of rejecting, truncation included.

        References:
            [EQ-MEAS-PLAN-041]. No mathematical equation is evaluated beyond
            the sum.

        """
        return self.reject_at_boundary + self.reject_at_truncation


@_equation("EQ-MEAS-PLAN-041")
@_scientific_method(
    "uncertis.binomial_sequential_exact",
    operation="stats.inference.sequential_test_outcome",
)
def binomial_sequential_exact(
    plan: BinomialSequentialPlan, p: float, truncation: int
) -> SequentialOutcome:
    """Return the exact outcome law of the truncated binomial test.

    The number of defectives ``d`` after ``n`` items is propagated over all
    paths: a continuing state ``(n, d)`` has ``d`` strictly between the
    acceptance number and the rejection number; it moves to ``(n + 1, d)``
    with probability ``1 - p`` and to ``(n + 1, d + 1)`` with probability
    ``p``. A path that reaches the truncation size undecided is accepted if
    ``d`` is at most the midline ``(x_a + x_r) / 2`` and rejected otherwise.

    Args:
        plan: A plan from :func:`binomial_sequential_plan`.
        p: True defect rate in ``(0, 1)``.
        truncation: Largest number of items inspected.

    Returns:
        The boundary and truncation probabilities and the exact average
        sample number.

    Raises:
        ValueError: If ``p`` or ``truncation`` is invalid.

    References:
        [EQ-MEAS-PLAN-041].

    """
    rate = _unit_interval(p, "p")
    n_max = _count(truncation, "truncation", 1)
    mass = [1.0]
    accept = reject = 0.0
    asn = 0.0
    for n in range(1, n_max + 1):
        nxt = [0.0] * (n + 1)
        for d, m in enumerate(mass):
            if m == 0.0:
                continue
            nxt[d] += m * (1.0 - rate)
            nxt[d + 1] += m * rate
        low = math.floor(plan.accept_line(n) + _TOLERANCE)
        high = math.ceil(plan.reject_line(n) - _TOLERANCE)
        stopped_a = math.fsum(m for d, m in enumerate(nxt) if d <= low)
        stopped_r = math.fsum(m for d, m in enumerate(nxt) if d >= high)
        accept += stopped_a
        reject += stopped_r
        asn += n * (stopped_a + stopped_r)
        mass = [m if low < d < high else 0.0 for d, m in enumerate(nxt)]
    midline = 0.5 * (plan.accept_line(n_max) + plan.reject_line(n_max))
    trunc_a = math.fsum(m for d, m in enumerate(mass) if d <= midline)
    trunc_r = math.fsum(m for d, m in enumerate(mass) if d > midline)
    asn += n_max * (trunc_a + trunc_r)
    return SequentialOutcome(
        rate, n_max, accept, reject, trunc_a, trunc_r, asn, trunc_a + trunc_r
    )


# ------------------------------------------------- Wald approximations


@dataclass(frozen=True)
class WaldApproximation:
    """Wald's approximate operating characteristic and sample number.

    Args:
        parameter: The true proportion or mean.
        h: The non-zero root of ``E[exp(h Z)] = 1`` (zero is the limiting
            case where ``E[Z] = 0``).
        p_accept: Approximate probability of accepting the first hypothesis.
        expected_sample_size: Approximate average sample number.

    References:
        [EQ-MEAS-PLAN-042].

    """

    parameter: float
    h: float
    p_accept: float
    expected_sample_size: float


@_equation("EQ-MEAS-PLAN-042")
def _wald_summary(
    parameter: float,
    h: float,
    mean_z: float,
    second_moment_z: float,
    log_upper: float,
    log_lower: float,
) -> WaldApproximation:
    """Return Wald's operating characteristic and sample number.

    With ``L = (e^{h log A} - 1) / (e^{h log A} - e^{h log B})`` the
    probability of accepting and ``E[N] = (L log B + (1 - L) log A) / E[Z]``;
    for ``h = 0`` the limits ``L = log A / (log A - log B)`` and
    ``E[N] = -log A log B / E[Z^2]``.

    Args:
        parameter: The true parameter, carried to the result.
        h: Root of the identity (zero for the limiting case).
        mean_z: ``E[Z]`` of one log-likelihood-ratio increment.
        second_moment_z: ``E[Z^2]`` of one increment.
        log_upper: ``log A`` of the rejection limit.
        log_lower: ``log B`` of the acceptance limit.

    Returns:
        The approximation.

    References:
        [EQ-MEAS-PLAN-042].

    """
    if h == 0.0:
        accept = log_upper / (log_upper - log_lower)
        asn = -log_upper * log_lower / second_moment_z
        return WaldApproximation(parameter, 0.0, accept, asn)
    up = math.expm1(h * log_upper)
    low = math.expm1(h * log_lower)
    accept = up / (up - low)
    asn = (accept * log_lower + (1.0 - accept) * log_upper) / mean_z
    return WaldApproximation(parameter, h, accept, asn)


@_equation("EQ-MEAS-PLAN-042")
@_scientific_method(
    "uncertis.binomial_wald_approximation",
    operation="measurement.design.wald_approximation",
)
def binomial_wald_approximation(
    plan: BinomialSequentialPlan, p: float
) -> WaldApproximation:
    """Return Wald's approximations for the binomial plan at rate ``p``.

    The increment of the log-likelihood ratio is ``log(p2 / p1)`` for a
    defective and ``log[(1 - p2) / (1 - p1)]`` for a good item. The root
    ``h`` of ``p a^h + (1 - p) b^h = 1`` is found from the closed form
    ``p(h) = (1 - b^h) / (a^h - b^h)`` by Brent's method; ``p = s`` gives
    ``h = 0``. The results are approximations: the overshoot of the limits
    is ignored.

    Args:
        plan: A plan from :func:`binomial_sequential_plan`.
        p: True defect rate in ``(0, 1)``.

    Returns:
        The root ``h``, the approximate acceptance probability and the
        approximate average sample number.

    Raises:
        ValueError: If ``p`` is invalid or the root cannot be bracketed.

    References:
        [EQ-MEAS-PLAN-042].

    """
    rate = _unit_interval(p, "p")
    la = math.log(plan.p2 / plan.p1)
    lb = math.log((1.0 - plan.p2) / (1.0 - plan.p1))
    mean_z = rate * la + (1.0 - rate) * lb
    second = rate * la * la + (1.0 - rate) * lb * lb
    if abs(rate - plan.s) < 1e-13:
        return _wald_summary(rate, 0.0, mean_z, second, plan.log_upper, plan.log_lower)

    def p_of_h(h: float) -> float:
        """Return the rate whose identity root is ``h``.

        Args:
            h: Exponent.

        Returns:
            ``(1 - b^h) / (a^h - b^h)``, decreasing in ``h``.

        References:
            [EQ-MEAS-PLAN-042].

        """
        if h == 0.0:
            return plan.s
        num = -math.expm1(h * lb)
        return num / (math.expm1(h * la) - math.expm1(h * lb))

    limit = _EXP_LIMIT / max(abs(la), abs(lb))
    step = 1.0
    while step < limit and p_of_h(step) > rate:
        step *= 2.0
    upper = min(step, limit)
    step = 1.0
    while step < limit and p_of_h(-step) < rate:
        step *= 2.0
    lower = -min(step, limit)
    if not p_of_h(upper) <= rate <= p_of_h(lower):
        raise ValueError("the root of Wald's identity could not be bracketed")

    def gap(h: float) -> float:
        """Return ``p(h) - p``, zero at the root of the identity.

        Args:
            h: Exponent.

        Returns:
            The difference.

        References:
            [EQ-MEAS-PLAN-042].

        """
        return p_of_h(h) - rate

    h = brent_root(gap, lower, upper, tolerance=1e-14).root
    return _wald_summary(rate, h, mean_z, second, plan.log_upper, plan.log_lower)


# ------------------------------------------------- normal-mean plan


@dataclass(frozen=True)
class NormalSequentialPlan:
    """Wald test of ``mu0`` against ``mu1`` for a normal mean, known sigma.

    The log-likelihood ratio after ``n`` readings is
    ``S_n = (mu1 - mu0) / sigma^2 * sum (x_i - (mu0 + mu1) / 2)``; the test
    continues while ``log B < S_n < log A`` with ``A = (1 - beta) / alpha``
    and ``B = beta / (1 - alpha)``.

    Args:
        mu0: Mean under the first hypothesis (accepted at the lower limit).
        mu1: Mean under the second hypothesis, different from ``mu0``.
        sigma: Known standard deviation.
        alpha: Risk of rejecting when the mean is ``mu0``.
        beta: Risk of accepting when the mean is ``mu1``.
        log_upper: ``log A``.
        log_lower: ``log B``.

    References:
        [EQ-MEAS-PLAN-042], [EQ-MEAS-PLAN-043].

    """

    mu0: float
    mu1: float
    sigma: float
    alpha: float
    beta: float
    log_upper: float
    log_lower: float

    @_equation("EQ-MEAS-PLAN-042")
    def increment_mean(self, mu: float) -> float:
        """Return ``E[Z]`` of one increment when the mean is ``mu``.

        Args:
            mu: True mean.

        Returns:
            ``(mu1 - mu0)(mu - (mu0 + mu1)/2) / sigma^2``.

        References:
            [EQ-MEAS-PLAN-042].

        """
        centre = 0.5 * (self.mu0 + self.mu1)
        return (self.mu1 - self.mu0) * (mu - centre) / self.sigma**2

    @_equation("EQ-MEAS-PLAN-042")
    def increment_variance(self) -> float:
        """Return ``Var[Z] = (mu1 - mu0)^2 / sigma^2`` of one increment.

        References:
            [EQ-MEAS-PLAN-042].

        """
        return ((self.mu1 - self.mu0) / self.sigma) ** 2


@_equation("EQ-MEAS-PLAN-042")
@_scientific_method(
    "uncertis.normal_sequential_plan",
    operation="measurement.design.sequential_test_plan",
)
def normal_sequential_plan(
    mu0: float, mu1: float, sigma: float, alpha: float, beta: float
) -> NormalSequentialPlan:
    """Return Wald's test for a normal mean with known variance.

    Args:
        mu0: Mean under the first hypothesis.
        mu1: Mean under the second hypothesis.
        sigma: Known standard deviation, positive.
        alpha: Risk of rejecting under ``mu0``.
        beta: Risk of accepting under ``mu1``; ``alpha + beta < 1``.

    Returns:
        The plan with its two log limits.

    Raises:
        ValueError: If the means coincide, ``sigma`` is not positive or the
            risks are not admissible.

    References:
        [EQ-MEAS-PLAN-042].

    """
    m0 = require_finite_real(mu0, name="mu0")
    m1 = require_finite_real(mu1, name="mu1")
    sd = require_finite_real(sigma, name="sigma")
    if m0 == m1:
        raise ValueError("mu0 and mu1 must differ")
    if sd <= 0.0:
        raise ValueError("sigma must be positive")
    a, b = _error_pair(alpha, beta)
    return NormalSequentialPlan(
        m0, m1, sd, a, b, math.log((1.0 - b) / a), math.log(b / (1.0 - a))
    )


@_equation("EQ-MEAS-PLAN-042")
@_scientific_method(
    "uncertis.normal_wald_approximation",
    operation="measurement.design.wald_approximation",
)
def normal_wald_approximation(
    plan: NormalSequentialPlan, mu: float
) -> WaldApproximation:
    """Return Wald's approximations for the normal-mean test at mean ``mu``.

    The identity ``E[exp(h Z)] = 1`` has the root
    ``h = (mu0 + mu1 - 2 mu) / (mu1 - mu0)`` because ``Z`` is normal; the
    overshoot of the limits is ignored, so the results are approximations.

    Args:
        plan: A plan from :func:`normal_sequential_plan`.
        mu: True mean.

    Returns:
        The root ``h``, the approximate acceptance probability and the
        approximate average sample number.

    References:
        [EQ-MEAS-PLAN-042].

    """
    m = require_finite_real(mu, name="mu")
    h = (plan.mu0 + plan.mu1 - 2.0 * m) / (plan.mu1 - plan.mu0)
    mean_z = plan.increment_mean(m)
    second = plan.increment_variance() + mean_z * mean_z
    if abs(h) < 1e-13:
        h = 0.0
    return _wald_summary(m, h, mean_z, second, plan.log_upper, plan.log_lower)


@_equation("EQ-MEAS-PLAN-043")
@_scientific_method(
    "uncertis.normal_sequential_exact",
    operation="stats.inference.sequential_test_outcome",
)
def normal_sequential_exact(
    plan: NormalSequentialPlan,
    mu: float,
    truncation: int,
    *,
    panels: int | None = None,
) -> SequentialOutcome:
    """Return the exact outcome law of the truncated normal-mean test.

    The density of ``S_n`` on the continuation interval ``(log B, log A)`` is
    propagated reading by reading: ``S_n`` given ``S_{n-1}`` is normal with
    mean ``S_{n-1} + m`` and variance ``v`` (the increment moments). The
    integral over the interval uses composite Gauss-Legendre quadrature and
    the stopping masses are normal-cdf tails, so no boundary is discretised.
    At the truncation size the remaining mass is split at the midpoint of
    the interval: below it the test accepts, above it rejects.

    Args:
        plan: A plan from :func:`normal_sequential_plan`.
        mu: True mean.
        truncation: Largest number of readings.
        panels: Quadrature panels of 24 nodes; ``None`` takes about two per
            increment standard deviation of the interval width (at least 6,
            at most 64).

    Returns:
        The boundary and truncation probabilities and the average sample
        number.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-PLAN-043].

    """
    m_true = require_finite_real(mu, name="mu")
    n_max = _count(truncation, "truncation", 1)
    low, high = plan.log_lower, plan.log_upper
    mid = 0.5 * (low + high)
    mean = plan.increment_mean(m_true)
    sd = math.sqrt(plan.increment_variance())
    if panels is None:
        n_panels = min(64, max(6, math.ceil(2.0 * (high - low) / sd)))
    else:
        n_panels = _count(panels, "panels", 2)
    nodes, weights = _panel_nodes(low, high, n_panels)
    norm = 1.0 / (sd * math.sqrt(2.0 * math.pi))
    kernel = [
        [norm * math.exp(-0.5 * ((y - x - mean) / sd) ** 2) for x in nodes]
        for y in nodes
    ]
    cdf_low = [_NORMAL.cdf((low - x - mean) / sd) for x in nodes]
    cdf_mid = [_NORMAL.cdf((mid - x - mean) / sd) for x in nodes]
    cdf_high = [_NORMAL.cdf((high - x - mean) / sd) for x in nodes]
    # Step one starts at the point mass S_0 = 0 (mass one at the origin).
    start = (
        _NORMAL.cdf((low - mean) / sd),
        _NORMAL.cdf((mid - mean) / sd),
        _NORMAL.cdf((high - mean) / sd),
    )
    accept = start[0]
    reject = 1.0 - start[2]
    asn = accept + reject
    trunc_a = trunc_r = 0.0
    if n_max == 1:
        trunc_a = start[1] - start[0]
        trunc_r = start[2] - start[1]
        asn += trunc_a + trunc_r
    else:
        dens = [norm * math.exp(-0.5 * ((y - mean) / sd) ** 2) for y in nodes]
        for n in range(2, n_max + 1):
            fw = [d * w for d, w in zip(dens, weights, strict=True)]
            stop_a = math.fsum(f * c for f, c in zip(fw, cdf_low, strict=True))
            stop_r = math.fsum(f * (1.0 - c) for f, c in zip(fw, cdf_high, strict=True))
            accept += stop_a
            reject += stop_r
            asn += n * (stop_a + stop_r)
            if n == n_max:
                trunc_a = math.fsum(
                    f * (cm - cl)
                    for f, cm, cl in zip(fw, cdf_mid, cdf_low, strict=True)
                )
                trunc_r = math.fsum(
                    f * (ch - cm)
                    for f, ch, cm in zip(fw, cdf_high, cdf_mid, strict=True)
                )
                asn += n_max * (trunc_a + trunc_r)
            else:
                dens = [sum(map(mul, row, fw)) for row in kernel]
    return SequentialOutcome(
        m_true, n_max, accept, reject, trunc_a, trunc_r, asn, trunc_a + trunc_r
    )


# ------------------------------------------------- running a test


@dataclass(frozen=True)
class SequentialDecision:
    """Result of running a sequential test along observed data.

    Args:
        decision: ``"accept"``, ``"reject"`` or ``"continue"`` (no limit was
            reached and the truncation size was not reached).
        n: Number of observations used.
        truncated: Whether the decision was forced at the truncation size.

    References:
        [EQ-MEAS-PLAN-041], [EQ-MEAS-PLAN-043].

    """

    decision: Literal["accept", "reject", "continue"]
    n: int
    truncated: bool


@_equation("EQ-MEAS-PLAN-041")
@_scientific_method(
    "uncertis.binomial_sequential_decide",
    operation="measurement.design.sequential_decision",
)
def binomial_sequential_decide(
    plan: BinomialSequentialPlan,
    outcomes: Sequence[int],
    truncation: int | None = None,
) -> SequentialDecision:
    """Run the binomial plan along a sequence of 0/1 outcomes.

    Args:
        plan: A plan from :func:`binomial_sequential_plan`.
        outcomes: Item results, 1 for a defective and 0 for a good item.
        truncation: Size at which an undecided test is decided by the
            midline; ``None`` for no truncation.

    Returns:
        The decision, the number of items used and whether truncation
        forced it.

    Raises:
        ValueError: If an outcome is not 0 or 1.

    References:
        [EQ-MEAS-PLAN-041].

    """
    limit = None if truncation is None else _count(truncation, "truncation", 1)
    defects = 0
    for n, value in enumerate(outcomes, start=1):
        if value not in (0, 1):
            raise ValueError("outcomes must be 0 or 1")
        defects += int(value)
        if defects <= math.floor(plan.accept_line(n) + _TOLERANCE):
            return SequentialDecision("accept", n, False)
        if defects >= math.ceil(plan.reject_line(n) - _TOLERANCE):
            return SequentialDecision("reject", n, False)
        if limit is not None and n == limit:
            midline = 0.5 * (plan.accept_line(n) + plan.reject_line(n))
            return SequentialDecision(
                "accept" if defects <= midline else "reject", n, True
            )
    return SequentialDecision("continue", len(outcomes), False)


@_equation("EQ-MEAS-PLAN-043")
@_scientific_method(
    "uncertis.normal_sequential_decide",
    operation="stats.inference.sequential_test_decision",
)
def normal_sequential_decide(
    plan: NormalSequentialPlan,
    readings: Sequence[float],
    truncation: int | None = None,
) -> SequentialDecision:
    """Run the normal-mean test along a sequence of readings.

    Args:
        plan: A plan from :func:`normal_sequential_plan`.
        readings: Observations in time order.
        truncation: Size at which an undecided test is decided by the
            midpoint of the interval; ``None`` for no truncation.

    Returns:
        The decision, the number of readings used and whether truncation
        forced it.

    References:
        [EQ-MEAS-PLAN-043].

    """
    limit = None if truncation is None else _count(truncation, "truncation", 1)
    centre = 0.5 * (plan.mu0 + plan.mu1)
    scale = (plan.mu1 - plan.mu0) / plan.sigma**2
    mid = 0.5 * (plan.log_lower + plan.log_upper)
    score = 0.0
    for n, x in enumerate(readings, start=1):
        score += scale * (x - centre)
        if score <= plan.log_lower:
            return SequentialDecision("accept", n, False)
        if score >= plan.log_upper:
            return SequentialDecision("reject", n, False)
        if limit is not None and n == limit:
            return SequentialDecision("accept" if score <= mid else "reject", n, True)
    return SequentialDecision("continue", len(readings), False)


# ------------------------------------------------- futility plan


@_equation("EQ-MEAS-PLAN-044")
@_scientific_method(
    "uncertis.conditional_power", operation="stats.inference.futility_conditional_power"
)
def conditional_power(
    score: float, t: float, final_critical: float, drift: float
) -> float:
    """Return the probability of rejecting at the final look given the score.

    With ``B(t) = score`` and drift ``theta`` per unit information,
    ``B(1) - B(t)`` is normal with mean ``theta (1 - t)`` and variance
    ``1 - t``; the final look rejects when ``B(1) >= c_K``, so the
    conditional power is ``1 - Phi((c_K - score - theta (1 - t)) /
    sqrt(1 - t))``.

    Args:
        score: Observed ``B(t) = sqrt(t) Z_t``.
        t: Information fraction in ``(0, 1)``.
        final_critical: Critical value ``c_K`` of the final look.
        drift: Assumed drift ``theta``.

    Returns:
        The conditional power of the final look.

    Raises:
        ValueError: If ``t`` is not in ``(0, 1)``.

    References:
        [EQ-MEAS-PLAN-044].

    """
    b = require_finite_real(score, name="score")
    frac = require_finite_real(t, name="t")
    if not 0.0 < frac < 1.0:
        raise ValueError("t must lie in (0, 1)")
    c = require_finite_real(final_critical, name="final_critical")
    theta = require_finite_real(drift, name="drift")
    rest = 1.0 - frac
    return 1.0 - _NORMAL.cdf((c - b - theta * rest) / math.sqrt(rest))


@_equation("EQ-MEAS-PLAN-044")
@_scientific_method(
    "uncertis.conditional_power_futility_boundaries",
    operation="stats.inference.futility_conditional_power",
)
def conditional_power_futility_boundaries(
    final_critical: float,
    information_fractions: Sequence[float],
    drift: float,
    threshold: float,
) -> tuple[float, ...]:
    """Return the Z-scale futility boundaries of a conditional-power rule.

    The test stops for futility at look ``k < K`` when the conditional power
    of the final look under the drift ``theta`` is at most ``gamma``:
    ``B_k <= c_K - theta (1 - t_k) - z_{1-gamma} sqrt(1 - t_k)``. On the Z
    scale the boundary is that value divided by ``sqrt(t_k)``. The entry of
    the last look is the final critical value itself, so every path ends.

    Args:
        final_critical: Critical value of the final look.
        information_fractions: Increasing looks ending at 1.
        drift: Drift ``theta`` under which the conditional power is taken.
        threshold: ``gamma`` in ``(0, 1)``.

    Returns:
        One boundary per look.

    Raises:
        ValueError: If the looks do not increase to 1 or ``gamma`` is not
            in ``(0, 1)``.

    References:
        [EQ-MEAS-PLAN-044].

    """
    c = require_finite_real(final_critical, name="final_critical")
    theta = require_finite_real(drift, name="drift")
    gamma = _unit_interval(threshold, "threshold")
    t = tuple(float(v) for v in information_fractions)
    if not t or t[-1] != 1.0 or any(b <= a for a, b in zip(t, t[1:], strict=False)):
        raise ValueError("information fractions must increase and end at 1")
    if t[0] <= 0.0:
        raise ValueError("information fractions must be positive")
    z_gamma = _NORMAL.inv_cdf(1.0 - gamma)
    out = [
        (c - theta * (1.0 - tk) - z_gamma * math.sqrt(1.0 - tk)) / math.sqrt(tk)
        for tk in t[:-1]
    ]
    out.append(c)
    return tuple(out)


@dataclass(frozen=True)
class FutilityPlan:
    """One-sided group-sequential plan with a conditional-power futility rule.

    Args:
        information_fractions: Look times.
        efficacy_boundaries: Efficacy boundaries on the Z scale.
        futility_boundaries: Futility boundaries on the Z scale; the last
            equals the last efficacy boundary.
        threshold: Conditional-power threshold ``gamma``.
        drift: Drift ``theta`` of the conditional power and of the
            alternative.
        null: Exact stopping probabilities under zero drift.
        alternative: Exact stopping probabilities under ``drift``.
        type_i_error: Rejection probability under zero drift.
        type_i_error_without_futility: The same when the futility boundary
            is ignored.
        power: Rejection probability under ``drift``.
        power_without_futility: The same when the futility boundary is
            ignored.

    References:
        [EQ-MEAS-PLAN-044].

    """

    information_fractions: tuple[float, ...]
    efficacy_boundaries: tuple[float, ...]
    futility_boundaries: tuple[float, ...]
    threshold: float
    drift: float
    null: OperatingCharacteristics
    alternative: OperatingCharacteristics
    type_i_error: float
    type_i_error_without_futility: float
    power: float
    power_without_futility: float


@_equation("EQ-MEAS-PLAN-012")
@_equation("EQ-MEAS-PLAN-044")
@_scientific_method(
    "uncertis.one_sided_futility_plan",
    operation="measurement.design.sequential_futility_plan",
)
def one_sided_futility_plan(
    efficacy_boundaries: Sequence[float],
    information_fractions: Sequence[float],
    *,
    drift: float,
    threshold: float,
    panels: int = 8,
) -> FutilityPlan:
    """Return a one-sided plan with a conditional-power futility boundary.

    The futility boundaries come from
    :func:`conditional_power_futility_boundaries` with the final efficacy
    boundary as critical value; the exact stopping probabilities come from
    the recursive integral of
    :func:`uncertis.measurement.design.group_sequential_operating_characteristics`
    under zero drift and under ``drift``.

    Args:
        efficacy_boundaries: Positive one-sided boundaries, one per look.
        information_fractions: Increasing looks ending at 1.
        drift: Drift ``theta`` of the alternative, positive.
        threshold: Conditional-power threshold ``gamma`` in ``(0, 1)``.
        panels: Quadrature panels of 24 nodes per look.

    Returns:
        The plan with its exact operating characteristics.

    Raises:
        ValueError: If the inputs are inconsistent or a futility boundary
            is not below its efficacy boundary (empty continuation region).

    References:
        [EQ-MEAS-PLAN-044], [EQ-MEAS-PLAN-012].

    """
    eff = tuple(float(c) for c in efficacy_boundaries)
    t = tuple(float(v) for v in information_fractions)
    if len(eff) != len(t) or not eff:
        raise ValueError("one efficacy boundary per look is required")
    theta = require_finite_real(drift, name="drift")
    if theta <= 0.0:
        raise ValueError("drift must be positive")
    fut = conditional_power_futility_boundaries(eff[-1], t, theta, threshold)
    if any(a >= c for a, c in zip(fut[:-1], eff[:-1], strict=True)):
        raise ValueError("a futility boundary reaches its efficacy boundary")
    futility: list[float | None] = list(fut)
    null = group_sequential_operating_characteristics(
        eff, t, futility_boundaries=futility, drift=0.0, sides=1, panels=panels
    )
    alt = group_sequential_operating_characteristics(
        eff, t, futility_boundaries=futility, drift=theta, sides=1, panels=panels
    )
    null_free = group_sequential_operating_characteristics(
        eff, t, drift=0.0, sides=1, panels=panels
    )
    alt_free = group_sequential_operating_characteristics(
        eff, t, drift=theta, sides=1, panels=panels
    )
    return FutilityPlan(
        t,
        eff,
        fut,
        float(threshold),
        theta,
        null,
        alt,
        null.rejection_probability,
        null_free.rejection_probability,
        alt.rejection_probability,
        alt_free.rejection_probability,
    )
