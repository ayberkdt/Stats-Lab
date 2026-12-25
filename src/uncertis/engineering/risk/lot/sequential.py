"""A sequential stopping rule for the acceptance of a lot of inspected items.

A lot of ``N`` items has an unknown nonconforming fraction ``p`` with a
``Beta(a, b)`` prior; the items are exchangeable, so the number ``D`` of
nonconforming items in the lot is beta-binomial. The lot conforms when
``D <= c``. Items are measured one at a time and every measurement flags the
item as nonconforming or not with a measurement error: a nonconforming item is
flagged with probability ``s`` (detection) and a conforming one with
probability ``f < s`` (false alarm); for a Gaussian reading these are
probabilities of the readings falling outside the acceptance interval and are
computed by the caller (derived here).

*Posterior of the lot.* After ``n`` items with ``j`` flags the number ``m`` of
nonconforming items among the measured ones has the joint weight
``P(m, j) = BB(m; n, a, b) P(j | m)``, where ``P(j | m)`` is the convolution
of ``Bin(m, s)`` and ``Bin(n - m, f)`` and the flags depend on the statuses
only; given ``m`` the remaining ``N - n`` items hold a beta-binomial number of
nonconforming items with parameters ``(a + m, b + n - m)``. The posterior
probability that the lot conforms is
``P_conf(n, j) = sum_m P(m | n, j) P(m + D_rest <= c | m)`` [EQ-MEAS-CONF-083].

*Stopping rule.* The lot is accepted as soon as ``P_conf(n, j)`` reaches an
upper bound, rejected as soon as it falls to a lower bound, and when ``n_max``
items have been read it is accepted when ``P_conf >= final_cutoff``. With no
early bounds this is the fixed-sample rule of ``n_max`` items. Because
``P_conf`` is a function of ``(n, j)`` only, the walk of ``(n, j)`` is a
Markov chain and the probabilities of acceptance and rejection, the expected
number of items and the global risks follow from one forward recursion
[EQ-MEAS-CONF-084].

References:
    [EQ-MEAS-CONF-083], [EQ-MEAS-CONF-084], [REF-JCGM-106-2012, Section 9.5].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least, known_number
from uncertis.engineering.risk.decision.value_of_information import (
    _log_beta_binomial_mass as _log_beta_binomial,
)

__all__ = [
    "LotInspectionModel",
    "LotStoppingOutcome",
    "LotStoppingPlan",
    "LotStoppingTable",
    "lot_conformance_probability",
    "lot_stopping_analysis",
    "lot_stopping_operating_characteristic",
    "lot_stopping_table",
]


@dataclass(frozen=True)
class LotInspectionModel:
    """A lot with a beta prior on its nonconforming fraction and flagged readings.

    Args:
        lot_size: Number of items ``N`` in the lot.
        max_nonconforming: Largest number ``c`` of nonconforming items for
            which the lot conforms, ``0 <= c < N``.
        prior_a: First parameter ``a > 0`` of the beta prior of ``p``.
        prior_b: Second parameter ``b > 0``.
        detection: Probability ``s`` that a nonconforming item is flagged,
            in ``(0, 1]``.
        false_alarm: Probability ``f`` that a conforming item is flagged,
            in ``[0, s)``.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-CONF-083].

    """

    lot_size: int
    max_nonconforming: int
    prior_a: float
    prior_b: float
    detection: float
    false_alarm: float

    @_equation("EQ-MEAS-CONF-083")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is out of range.

        References:
            [EQ-MEAS-CONF-083]. No mathematical equation is evaluated.

        """
        if self.lot_size < 1:
            raise ValueError("lot_size must be at least 1")
        if not 0 <= self.max_nonconforming < self.lot_size:
            raise ValueError("max_nonconforming must lie in [0, lot_size)")
        for name, v in (("prior_a", self.prior_a), ("prior_b", self.prior_b)):
            if not require_finite_real(v, name=name) > 0.0:
                raise ValueError(f"{name} must be positive")
        s = require_finite_real(self.detection, name="detection")
        f = require_finite_real(self.false_alarm, name="false_alarm")
        if not 0.0 < s <= 1.0 or not 0.0 <= f < s:
            raise ValueError("need 0 < detection <= 1 and 0 <= false_alarm < detection")


@dataclass(frozen=True)
class LotStoppingPlan:
    """A sequential rule with early bounds and a forced decision at the end.

    Args:
        model: The lot model.
        max_items: Largest number of items read, ``1 <= n_max <= lot_size``.
        accept_above: Accept as soon as ``P_conf`` reaches this value, or
            ``None`` for no early acceptance.
        reject_below: Reject as soon as ``P_conf`` falls to this value, or
            ``None`` for no early rejection.
        final_cutoff: After ``max_items`` items accept when ``P_conf`` is at
            least this value.
        min_items: No early decision before this many items.

    Raises:
        ValueError: If a field is out of range or the bounds are not ordered
            ``reject_below < accept_above``.

    References:
        [EQ-MEAS-CONF-084].

    """

    model: LotInspectionModel
    max_items: int
    accept_above: float | None = None
    reject_below: float | None = None
    final_cutoff: float = 0.5
    min_items: int = 0

    @_equation("EQ-MEAS-CONF-084")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-CONF-084]. No mathematical equation is evaluated.

        """
        if not 1 <= self.max_items <= self.model.lot_size:
            raise ValueError("max_items must lie in [1, lot_size]")
        if not 0 <= self.min_items <= self.max_items:
            raise ValueError("min_items must lie in [0, max_items]")
        if not 0.0 <= self.final_cutoff <= 1.0:
            raise ValueError("final_cutoff must lie in [0, 1]")
        hi, lo = self.accept_above, self.reject_below
        if hi is not None and not 0.0 < hi <= 1.0:
            raise ValueError("accept_above must lie in (0, 1]")
        if lo is not None and not 0.0 <= lo < 1.0:
            raise ValueError("reject_below must lie in [0, 1)")
        if hi is not None and lo is not None and not lo < hi:
            raise ValueError("reject_below must be below accept_above")

    @_equation("EQ-MEAS-CONF-084")
    def action(self, n: int, p_conf: float) -> str:
        """Return the action at ``n`` items with posterior probability ``p_conf``.

        Args:
            n: Number of items read.
            p_conf: Posterior probability that the lot conforms.

        Returns:
            ``"accept"``, ``"reject"`` or ``"continue"``.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-CONF-084]. No mathematical equation of the registry is
            evaluated beyond the comparison with the bounds.

        """
        integer_at_least(n, "n", 0)
        known_number(p_conf, "p_conf")
        if n >= self.max_items:
            return "accept" if p_conf >= self.final_cutoff else "reject"
        if n < self.min_items:
            return "continue"
        if self.accept_above is not None and p_conf >= self.accept_above:
            return "accept"
        if self.reject_below is not None and p_conf <= self.reject_below:
            return "reject"
        return "continue"


@_equation("EQ-MEAS-CONF-083")
def _beta_binomial_cdf(upto: int, n: int, a: float, b: float) -> float:
    """Return ``P(BB(n, a, b) <= upto)``.

    Args:
        upto: Largest count included (negative gives zero).
        n: Number of trials.
        a: First beta parameter.
        b: Second beta parameter.

    Returns:
        The sum of the probabilities up to ``upto``.

    References:
        [EQ-MEAS-CONF-083].

    """
    if upto < 0:
        return 0.0
    if upto >= n:
        return 1.0
    return min(
        1.0,
        math.fsum(math.exp(_log_beta_binomial(m, n, a, b)) for m in range(upto + 1)),
    )


@dataclass(frozen=True)
class _Tables:
    """Joint weights and conformance tables up to ``n_max`` items.

    References:
        [EQ-MEAS-CONF-083].

    """

    weights: tuple[tuple[tuple[float, ...], ...], ...]
    conform_given_m: tuple[tuple[float, ...], ...]
    p_conf: tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-CONF-083")
def _step_probabilities(
    model: LotInspectionModel, n: int, m: int
) -> tuple[float, float]:
    """Return the predictive probabilities that item ``n + 1`` is nonconforming.

    Args:
        model: The lot model.
        n: Items read.
        m: Nonconforming items among them.

    Returns:
        ``((a + m) / (a + b + n), (b + n - m) / (a + b + n))``.

    References:
        [EQ-MEAS-CONF-083]. The Beta-Bernoulli predictive probability is
        classical and was not read for this work.

    """
    den = model.prior_a + model.prior_b + n
    return (model.prior_a + m) / den, (model.prior_b + n - m) / den


@lru_cache(maxsize=16)
@_equation("EQ-MEAS-CONF-083")
def _tables(model: LotInspectionModel, n_max: int) -> _Tables:
    """Return the joint weights ``P(m, j)``, ``P(conform | m)`` and ``P_conf``.

    Args:
        model: The lot model.
        n_max: Largest number of items.

    Returns:
        For each ``n`` the weights ``G_n[m][j]``, the probabilities
        ``W(n, m) = P(m + D_rest <= c)`` and the posterior ``P_conf(n, j)``.

    References:
        [EQ-MEAS-CONF-083].

    """
    s, f = model.detection, model.false_alarm
    weights: list[tuple[tuple[float, ...], ...]] = []
    conform: list[tuple[float, ...]] = []
    p_conf: list[tuple[float, ...]] = []
    current = [[1.0]]
    for n in range(n_max + 1):
        w_row = tuple(
            _beta_binomial_cdf(
                model.max_nonconforming - m,
                model.lot_size - n,
                model.prior_a + m,
                model.prior_b + n - m,
            )
            if m <= model.max_nonconforming
            else 0.0
            for m in range(n + 1)
        )
        post = []
        for j in range(n + 1):
            tot = math.fsum(current[m][j] for m in range(n + 1))
            num = math.fsum(current[m][j] * w_row[m] for m in range(n + 1))
            post.append(num / tot if tot > 0.0 else math.nan)
        weights.append(tuple(tuple(r) for r in current))
        conform.append(w_row)
        p_conf.append(tuple(post))
        if n == n_max:
            break
        nxt = [[0.0] * (n + 2) for _ in range(n + 2)]
        for m in range(n + 1):
            pd, pg = _step_probabilities(model, n, m)
            for j in range(n + 1):
                g = current[m][j]
                if g == 0.0:
                    continue
                nxt[m + 1][j + 1] += g * pd * s
                nxt[m + 1][j] += g * pd * (1.0 - s)
                nxt[m][j + 1] += g * pg * f
                nxt[m][j] += g * pg * (1.0 - f)
        current = nxt
    return _Tables(tuple(weights), tuple(conform), tuple(p_conf))


@_equation("EQ-MEAS-CONF-083")
@_scientific_method(
    "uncertis.lot_conformance_probability", operation="uq.lot.sequential_inspection"
)
def lot_conformance_probability(
    model: LotInspectionModel, items: int, flagged: int
) -> float:
    """Return the posterior probability that the lot conforms.

    Args:
        model: The lot model.
        items: Number of items read, ``0 <= items <= lot_size``.
        flagged: Number of them flagged, ``0 <= flagged <= items``.

    Returns:
        ``P_conf(n, j) = sum_m P(m | n, j) P(m + D_rest <= c | m)`` of
        [EQ-MEAS-CONF-083].

    Raises:
        ValueError: If the counts are out of range or the data have zero
            probability under the model.

    References:
        [EQ-MEAS-CONF-083].

    """
    if not 0 <= items <= model.lot_size or not 0 <= flagged <= items:
        raise ValueError("need 0 <= flagged <= items <= lot_size")
    value = _tables(model, items).p_conf[items][flagged]
    if math.isnan(value):
        raise ValueError("these flags have probability zero under the model")
    return value


@dataclass(frozen=True)
class LotStoppingTable:
    """The posterior probability and the action at every state.

    Args:
        posterior: ``posterior[n][j]`` is ``P_conf(n, j)`` (``nan`` for a
            state of probability zero).
        action: ``action[n][j]`` is ``"accept"``, ``"reject"`` or
            ``"continue"``; at ``n = max_items`` it is the forced decision.

    References:
        [EQ-MEAS-CONF-083], [EQ-MEAS-CONF-084].

    """

    posterior: tuple[tuple[float, ...], ...]
    action: tuple[tuple[str, ...], ...]


@_equation("EQ-MEAS-CONF-083")
@_equation("EQ-MEAS-CONF-084")
@_scientific_method(
    "uncertis.lot_stopping_table", operation="uq.lot.sequential_inspection"
)
def lot_stopping_table(plan: LotStoppingPlan) -> LotStoppingTable:
    """Return the posterior probability and the action for every state.

    Args:
        plan: The stopping plan.

    Returns:
        The tables for ``n = 0, ..., max_items`` and ``j = 0, ..., n``.

    References:
        [EQ-MEAS-CONF-083], [EQ-MEAS-CONF-084].

    """
    tab = _tables(plan.model, plan.max_items)
    actions = tuple(
        tuple(plan.action(n, p) for p in row) for n, row in enumerate(tab.p_conf)
    )
    return LotStoppingTable(tab.p_conf, actions)


@dataclass(frozen=True)
class LotStoppingOutcome:
    """Operating characteristics of a stopping rule under the prior.

    Args:
        probability_accept: ``P(the lot is accepted)``.
        probability_reject: ``P(the lot is rejected)``.
        expected_items: Expected number of items read.
        probability_early: ``P(a decision before max_items items)``.
        probability_conform: ``P(the lot conforms)`` under the prior.
        consumer_risk: ``P(accepted and the lot does not conform)``.
        producer_risk: ``P(rejected and the lot conforms)``.
        accept_by_items: ``P(accepted after exactly n items)`` for
            ``n = 0, ..., max_items``.
        reject_by_items: The same for rejection.

    References:
        [EQ-MEAS-CONF-084].

    """

    probability_accept: float
    probability_reject: float
    expected_items: float
    probability_early: float
    probability_conform: float
    consumer_risk: float
    producer_risk: float
    accept_by_items: tuple[float, ...]
    reject_by_items: tuple[float, ...]


@_equation("EQ-MEAS-CONF-084")
@_scientific_method(
    "uncertis.lot_stopping_analysis",
    operation="engineering.risk.lot_sequential_stopping",
)
def lot_stopping_analysis(plan: LotStoppingPlan) -> LotStoppingOutcome:
    """Return the probabilities, expected sample size and risks of a rule.

    The walk of ``(n, j)`` is a Markov chain: given the true counts the next
    item is nonconforming with probability ``(a + m) / (a + b + n)`` and is
    flagged with probability ``s`` or ``f``, and the action depends on
    ``(n, j)`` only. The forward recursion on the weights ``H_n[m][j]`` of the
    surviving paths, with the columns of the stopped states removed after each
    step, gives the probability of stopping at each state; the consumer's risk
    adds ``H_n[m][j] (1 - W(n, m))`` over accepted states and the producer's
    adds ``H_n[m][j] W(n, m)`` over rejected states [EQ-MEAS-CONF-084].

    Args:
        plan: The stopping plan.

    Returns:
        The acceptance and rejection probabilities, the expected number of
        items, the risks and the stopping times.

    References:
        [EQ-MEAS-CONF-084].

    """
    model, n_max = plan.model, plan.max_items
    tab = _tables(model, n_max)
    s, f = model.detection, model.false_alarm
    acc_by, rej_by = [0.0] * (n_max + 1), [0.0] * (n_max + 1)
    consumer: list[float] = []
    producer: list[float] = []
    current = [[1.0]]
    for n in range(n_max + 1):
        w_row = tab.conform_given_m[n]
        for j in range(n + 1):
            mass = math.fsum(current[m][j] for m in range(n + 1))
            if mass == 0.0:
                continue
            act = plan.action(n, tab.p_conf[n][j])
            if act == "continue":
                continue
            if act == "accept":
                acc_by[n] += mass
                consumer.extend(current[m][j] * (1.0 - w_row[m]) for m in range(n + 1))
            else:
                rej_by[n] += mass
                producer.extend(current[m][j] * w_row[m] for m in range(n + 1))
            for m in range(n + 1):
                current[m][j] = 0.0
        if n == n_max:
            break
        nxt = [[0.0] * (n + 2) for _ in range(n + 2)]
        for m in range(n + 1):
            pd, pg = _step_probabilities(model, n, m)
            for j in range(n + 1):
                g = current[m][j]
                if g == 0.0:
                    continue
                nxt[m + 1][j + 1] += g * pd * s
                nxt[m + 1][j] += g * pd * (1.0 - s)
                nxt[m][j + 1] += g * pg * f
                nxt[m][j] += g * pg * (1.0 - f)
        current = nxt
    stop = [a + r for a, r in zip(acc_by, rej_by, strict=True)]
    return LotStoppingOutcome(
        math.fsum(acc_by),
        math.fsum(rej_by),
        math.fsum(n * p for n, p in enumerate(stop)),
        math.fsum(stop[:n_max]),
        _beta_binomial_cdf(
            model.max_nonconforming, model.lot_size, model.prior_a, model.prior_b
        ),
        math.fsum(consumer),
        math.fsum(producer),
        tuple(acc_by),
        tuple(rej_by),
    )


@_equation("EQ-MEAS-CONF-084")
@_scientific_method(
    "uncertis.lot_stopping_operating_characteristic",
    operation="engineering.risk.lot_sequential_stopping",
)
def lot_stopping_operating_characteristic(
    plan: LotStoppingPlan, fraction: float
) -> tuple[float, float, float]:
    """Return the operating characteristic of a rule at a fixed nonconforming fraction.

    For a lot drawn with nonconforming fraction ``p`` the items read are
    independent and each is flagged with probability ``theta = f + (s - f) p``;
    the walk ``(n, j)`` moves to ``(n + 1, j + 1)`` with probability
    ``theta`` and to ``(n + 1, j)`` otherwise, with the same actions as under
    the prior [EQ-MEAS-CONF-084].

    Args:
        plan: The stopping plan.
        fraction: The nonconforming fraction ``p`` in ``[0, 1]``.

    Returns:
        ``(P(accept), P(reject), expected number of items)`` at ``p``.

    Raises:
        ValueError: If ``fraction`` is outside ``[0, 1]``.

    References:
        [EQ-MEAS-CONF-084].

    """
    p = float(require_finite_real(fraction, name="fraction"))
    if not 0.0 <= p <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    model, n_max = plan.model, plan.max_items
    tab = _tables(model, n_max)
    theta = model.false_alarm + (model.detection - model.false_alarm) * p
    walk: Sequence[float] = [1.0]
    accept = reject = items = 0.0
    for n in range(n_max + 1):
        survive = list(walk)
        for j, mass in enumerate(walk):
            if mass == 0.0:
                continue
            act = plan.action(n, tab.p_conf[n][j])
            if act == "continue":
                continue
            items += n * mass
            if act == "accept":
                accept += mass
            else:
                reject += mass
            survive[j] = 0.0
        if n == n_max:
            break
        nxt = [0.0] * (n + 2)
        for j, mass in enumerate(survive):
            nxt[j + 1] += mass * theta
            nxt[j] += mass * (1.0 - theta)
        walk = nxt
    return accept, reject, items
