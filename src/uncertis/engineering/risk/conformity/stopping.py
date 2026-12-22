"""Conformity decisions with a finite reading budget, unknown noise and skew.

Three groups of results extend :mod:`uncertis.engineering.risk.conformity.nonnormal`.

*A cost-based optimal stopping rule on a finite problem (derived here).* The
true value takes finitely many values, each reading falls into one of
finitely many classes with a known likelihood, a reading costs ``c``, a
false accept ``c_A`` and a false reject ``c_R``, and at most ``N`` readings
may be taken. The state is the history of reading classes; backward
induction over the histories gives the optimal policy, its expected cost and
the expected number of readings, and a policy can be evaluated exactly or
simulated [EQ-MEAS-CONF-030]. The normal known-variance counterpart on a
grid is :func:`uncertis.engineering.risk.sequential_conformity_plan`.

*Unknown noise variance (derived here).* With a normal-inverse-gamma prior
``sigma^2 ~ IG(a, b)``, ``q | sigma^2 ~ N(m, sigma^2 / kappa)`` and readings
``N(q, sigma^2)``, the posterior stays in the family, the measurand and the
next reading are Student-t laws, and the conformity probability is a
difference of Student-t distribution functions [EQ-MEAS-CONF-031]. The
stopping problem has the two-dimensional state ``(m, b)``; backward induction
integrates the Student-t predictive of the next reading by a composite
Gauss-Legendre rule in the angle ``x = tan(theta)`` [EQ-MEAS-CONF-032]. As the
prior on ``sigma^2`` concentrates the results approach the known-variance
ones.

*Skew-normal reading errors (derived here).* The error is a skew-normal law
with mean zero, a stated standard deviation and a shape ``alpha``
[EQ-MEAS-CONF-033]. For a normal prior the posterior is a skew-normal law and
the specific risks are differences of bivariate normal distribution
functions [EQ-MEAS-CONF-034]; the global risks are one-dimensional integrals
[EQ-MEAS-CONF-035]. At ``alpha = 0`` all results equal the normal case.

References:
    [REF-JCGM-106-2012, Sections 7.4, 9.5.2], [REF-RAIFFA-SCHLAIFER-1961],
    [REF-JKB-1995, Chapter 28].

"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.engineering.reliability import bivariate_normal_cdf
from uncertis.engineering.risk.conformity.nonnormal import (
    NonNormalSpecificRisks,
    _integrate_cut,
)
from uncertis.engineering.risk.conformity.scalar import (
    GlobalConformityRisks,
    _legendre_rule,
)
from uncertis.engineering.risk.conformity.two_sided import TwoSidedSpec
from uncertis.stats.distributions import StudentT

__all__ = [
    "DiscreteConformityProblem",
    "DiscreteStoppingPlan",
    "NormalInverseGamma",
    "SimulatedCost",
    "SkewNormalError",
    "UnknownVarianceStopping",
    "concentrated_prior",
    "evaluate_discrete_policy",
    "global_risks_skew_normal",
    "optimal_stopping_discrete",
    "simulate_discrete_policy",
    "simulate_unknown_variance_policy",
    "specific_risks_skew_normal",
    "unknown_variance_stopping",
]

_STANDARD = NormalDist()
_MAX_HISTORIES = 2_000_000


# ------------------------------------------- finite cost-based stopping


@dataclass(frozen=True)
class DiscreteConformityProblem:
    """A finite conformity decision with a budget of readings.

    The true value is ``q_i`` with probability ``prior[i]`` and is
    conforming when ``conforming[i]``. Each reading is independent given
    ``q_i`` and falls into class ``j`` with probability
    ``likelihood[i][j]``. Accepting a nonconforming item costs
    ``false_accept_loss``, rejecting a conforming one ``false_reject_loss``,
    each reading ``reading_cost``, and at most ``horizon`` readings may be
    taken.

    Args:
        prior: Probabilities of the support points, summing to one.
        conforming: Whether each support point conforms.
        likelihood: Row ``i`` is the reading distribution given ``q_i``.
        reading_cost: Non-negative cost of one reading.
        false_accept_loss: Positive loss of a false accept.
        false_reject_loss: Positive loss of a false reject.
        horizon: Largest number of readings, at least zero.

    Raises:
        ValueError: If a probability vector is not a distribution, the
            shapes disagree, a cost is out of range, or the tree of reading
            histories would exceed two million nodes.

    References:
        [EQ-MEAS-CONF-030].

    """

    prior: tuple[float, ...]
    conforming: tuple[bool, ...]
    likelihood: tuple[tuple[float, ...], ...]
    reading_cost: float
    false_accept_loss: float
    false_reject_loss: float
    horizon: int

    @_equation("EQ-MEAS-CONF-030")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

        """
        n = len(self.prior)
        if n == 0 or len(self.conforming) != n or len(self.likelihood) != n:
            raise ValueError("prior, conforming and likelihood must match")
        if min(self.prior) < 0.0 or abs(sum(self.prior) - 1.0) > 1e-12:
            raise ValueError("prior must be a probability vector")
        k = len(self.likelihood[0])
        if k == 0:
            raise ValueError("the likelihood needs at least one reading class")
        for row in self.likelihood:
            if len(row) != k or min(row) < 0.0 or abs(sum(row) - 1.0) > 1e-12:
                raise ValueError("every likelihood row must be a distribution")
        for name in ("reading_cost", "false_accept_loss", "false_reject_loss"):
            require_finite_real(getattr(self, name), name=name)
        if self.reading_cost < 0.0:
            raise ValueError("reading_cost must be non-negative")
        if self.false_accept_loss <= 0.0 or self.false_reject_loss <= 0.0:
            raise ValueError("the losses must be positive")
        if self.horizon < 0:
            raise ValueError("horizon must be non-negative")
        if k**self.horizon > _MAX_HISTORIES:
            raise ValueError("too many reading histories for exhaustive search")

    @property
    @_equation("EQ-MEAS-CONF-030")
    def classes(self) -> int:
        """Return the number of reading classes.

        Returns:
            The length of a likelihood row.

        References:
            [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

        """
        return len(self.likelihood[0])

    @_equation("EQ-MEAS-CONF-030")
    def stop_losses(self, weights: Sequence[float]) -> tuple[float, float]:
        """Return the unnormalised losses of accepting and of rejecting.

        Args:
            weights: Joint weights ``P(q_i, history)`` of the support points.

        Returns:
            ``(c_A * weight of nonconforming, c_R * weight of conforming)``.

        References:
            [EQ-MEAS-CONF-030].

        """
        bad = sum(w for w, ok in zip(weights, self.conforming, strict=True) if not ok)
        good = sum(w for w, ok in zip(weights, self.conforming, strict=True) if ok)
        return self.false_accept_loss * bad, self.false_reject_loss * good


@dataclass(frozen=True)
class DiscreteStoppingPlan:
    """The optimal stopping policy of a finite conformity problem.

    Args:
        optimal_cost: Expected total cost of the optimal policy.
        no_reading_cost: Expected loss of deciding with no reading.
        expected_readings: Expected number of readings of the optimal policy.
        horizon: Largest number of readings allowed.
        policy: For each history of reading classes with positive
            probability visited by backward induction, ``"continue"``,
            ``"accept"`` or ``"reject"``. Entries below a history where the
            policy stops are the optimal actions of that subtree and are
            never reached.

    References:
        [EQ-MEAS-CONF-030].

    """

    optimal_cost: float
    no_reading_cost: float
    expected_readings: float
    horizon: int
    policy: dict[tuple[int, ...], str] = field(repr=False)

    @_equation("EQ-MEAS-CONF-030")
    def action(self, history: tuple[int, ...]) -> str:
        """Return the optimal action after a history of reading classes.

        Args:
            history: The classes of the readings taken so far.

        Returns:
            ``"continue"``, ``"accept"`` or ``"reject"``.

        Raises:
            KeyError: If the history has probability zero or is longer than
                the horizon.

        References:
            [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

        """
        return self.policy[history]

    @_equation("EQ-MEAS-CONF-030")
    def value_of_reading(self) -> float:
        """Return the saving of the optimal policy over deciding at once.

        Returns:
            ``no_reading_cost - optimal_cost``, never negative.

        References:
            [EQ-MEAS-CONF-030].

        """
        return self.no_reading_cost - self.optimal_cost


@_equation("EQ-MEAS-CONF-030")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.optimal_stopping_discrete",
    operation="engineering.decision.optimal_stopping_policy",
)
def optimal_stopping_discrete(
    problem: DiscreteConformityProblem,
) -> DiscreteStoppingPlan:
    """Return the cost-optimal stopping policy by backward induction.

    With ``w_i(h) = prior_i prod_t likelihood[i][h_t]`` the joint weight of
    history ``h`` the unnormalised value is
    ``J(h) = min(c_A sum_{i bad} w_i, c_R sum_{i good} w_i,
    c P(h) + sum_j J(h j))`` with ``P(h) = sum_i w_i`` and the last term
    absent at the horizon, so no division by a posterior probability is
    needed; the root value is the expected total cost of the optimal policy.
    The policy continues only when that is strictly cheaper than stopping
    [EQ-MEAS-CONF-030].

    Args:
        problem: The finite problem.

    Returns:
        The optimal cost, the cost of deciding at once, the expected number
        of readings and the policy for every history of positive
        probability.

    References:
        [EQ-MEAS-CONF-030], [REF-RAIFFA-SCHLAIFER-1961].

    """
    classes = problem.classes
    policy: dict[tuple[int, ...], str] = {}

    def solve(history: tuple[int, ...], weights: list[float]) -> tuple[float, float]:
        """Return the joint value and joint readings at a history.

        References:
            [EQ-MEAS-CONF-030].

        """
        mass = sum(weights)
        accept_loss, reject_loss = problem.stop_losses(weights)
        action, stop = (
            ("accept", accept_loss)
            if accept_loss <= reject_loss
            else ("reject", reject_loss)
        )
        if mass <= 0.0 or len(history) >= problem.horizon:
            policy[history] = action
            return stop, 0.0
        go = problem.reading_cost * mass
        readings = mass
        children: list[tuple[tuple[int, ...], list[float]]] = []
        for j in range(classes):
            child = [
                w * row[j] for w, row in zip(weights, problem.likelihood, strict=True)
            ]
            children.append((history + (j,), child))
        for key, child in children:
            value, reads = solve(key, child)
            go += value
            readings += reads
        if go < stop:
            policy[history] = "continue"
            return go, readings
        policy[history] = action
        return stop, 0.0

    value, reads = solve((), list(problem.prior))
    none = min(problem.stop_losses(problem.prior))
    return DiscreteStoppingPlan(value, none, reads, problem.horizon, policy)


@_equation("EQ-MEAS-CONF-030")
@_scientific_method(
    "uncertis.evaluate_discrete_policy",
    operation="engineering.decision.stopping_rule_cost",
)
def evaluate_discrete_policy(
    problem: DiscreteConformityProblem,
    rule: Callable[[tuple[int, ...]], str],
) -> tuple[float, float]:
    """Return the exact expected cost and readings of a stopping rule.

    The rule maps a history of reading classes to ``"continue"``,
    ``"accept"`` or ``"reject"``. The expected cost is the sum over the true
    values and reading sequences of probability times realised cost, found
    by walking the tree of histories [EQ-MEAS-CONF-030].

    Args:
        problem: The finite problem.
        rule: The stopping rule; it must not continue at the horizon.

    Returns:
        ``(expected total cost, expected number of readings)``.

    Raises:
        ValueError: If the rule returns an unknown action or continues at
            the horizon.

    References:
        [EQ-MEAS-CONF-030].

    """
    classes = problem.classes

    def walk(history: tuple[int, ...], weights: list[float]) -> tuple[float, float]:
        """Return the joint cost and joint readings below a history.

        References:
            [EQ-MEAS-CONF-030].

        """
        mass = sum(weights)
        if mass <= 0.0:
            return 0.0, 0.0
        action = rule(history)
        accept_loss, reject_loss = problem.stop_losses(weights)
        if action == "accept":
            return accept_loss, 0.0
        if action == "reject":
            return reject_loss, 0.0
        if action != "continue" or len(history) >= problem.horizon:
            raise ValueError("the rule must stop at the horizon with accept or reject")
        cost = problem.reading_cost * mass
        reads = mass
        for j in range(classes):
            child = [
                w * row[j] for w, row in zip(weights, problem.likelihood, strict=True)
            ]
            c, r = walk(history + (j,), child)
            cost += c
            reads += r
        return cost, reads

    return walk((), list(problem.prior))


@_equation("EQ-MEAS-CONF-030")
def _draw(cumulative: Sequence[float], rng: random.Random) -> int:
    """Return an index drawn with the probabilities behind ``cumulative``.

    Args:
        cumulative: Cumulative weights, non-decreasing.
        rng: Source of randomness.

    Returns:
        The first index whose cumulative weight exceeds a uniform draw.

    References:
        [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

    """
    index = bisect_right(cumulative, rng.random() * cumulative[-1])
    return min(index, len(cumulative) - 1)


@dataclass(frozen=True)
class SimulatedCost:
    """Mean realised cost of a simulated policy with its standard error.

    Args:
        mean: Average realised total cost.
        standard_error: Standard error of the mean.
        mean_readings: Average number of readings.
        n: Number of simulated runs.

    References:
        [EQ-MEAS-CONF-030], [EQ-MEAS-CONF-032].

    """

    mean: float
    standard_error: float
    mean_readings: float
    n: int


@_equation("EQ-MEAS-CONF-030")
@_scientific_method(
    "uncertis.simulate_discrete_policy",
    operation="engineering.risk.policy_cost_simulation",
)
def simulate_discrete_policy(
    problem: DiscreteConformityProblem,
    plan: DiscreteStoppingPlan,
    n: int,
    seed: int,
) -> SimulatedCost:
    """Simulate the realised cost of a plan on its own problem.

    Each run draws the true value from the prior, then reading classes from
    its likelihood row while the plan continues, and charges the readings
    and the loss of the final decision [EQ-MEAS-CONF-030].

    Args:
        problem: The finite problem.
        plan: A plan computed for it.
        n: Number of runs, at least 2.
        seed: Seed of the generator.

    Returns:
        The average cost with its standard error and the average readings.

    Raises:
        ValueError: If ``n`` is below 2.

    References:
        [EQ-MEAS-CONF-030].

    """
    if n < 2:
        raise ValueError("n must be at least 2")
    rng = random.Random(seed)
    prior_cum = list(accumulate(problem.prior))
    rows = [list(accumulate(row)) for row in problem.likelihood]
    total = total_sq = reads_total = 0.0
    for _ in range(n):
        i = min(
            bisect_right(prior_cum, rng.random() * prior_cum[-1]), len(prior_cum) - 1
        )
        history: tuple[int, ...] = ()
        cost = 0.0
        while True:
            action = plan.action(history)
            if action == "continue":
                cost += problem.reading_cost
                j = min(
                    bisect_right(rows[i], rng.random() * rows[i][-1]), len(rows[i]) - 1
                )
                history += (j,)
                continue
            if action == "accept" and not problem.conforming[i]:
                cost += problem.false_accept_loss
            if action == "reject" and problem.conforming[i]:
                cost += problem.false_reject_loss
            break
        total += cost
        total_sq += cost * cost
        reads_total += len(history)
    mean = total / n
    var = max(total_sq / n - mean * mean, 0.0) * n / (n - 1)
    return SimulatedCost(mean, math.sqrt(var / n), reads_total / n, n)


# --------------------------------------------- unknown noise variance


@dataclass(frozen=True)
class NormalInverseGamma:
    """A normal-inverse-gamma state of knowledge about ``(q, sigma^2)``.

    ``sigma^2 ~ IG(shape, scale)`` and ``q | sigma^2 ~ N(mean,
    sigma^2 / kappa)``; readings are ``N(q, sigma^2)``. After ``n`` readings
    ``kappa`` and ``shape`` have grown by ``n`` and ``n / 2``.

    Args:
        mean: Location ``m`` of the measurand.
        kappa: Positive prior weight of the mean, in readings.
        shape: Positive shape ``a`` of the inverse gamma.
        scale: Positive scale ``b`` of the inverse gamma (a rate of the
            precision).

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-CONF-031].

    """

    mean: float
    kappa: float
    shape: float
    scale: float

    @_equation("EQ-MEAS-CONF-031")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-CONF-031]. No mathematical equation is evaluated.

        """
        for name in ("mean", "kappa", "shape", "scale"):
            require_finite_real(getattr(self, name), name=name)
        if self.kappa <= 0.0 or self.shape <= 0.0 or self.scale <= 0.0:
            raise ValueError("kappa, shape and scale must be positive")

    @property
    @_equation("EQ-MEAS-CONF-031")
    def dof(self) -> float:
        """Return the degrees of freedom ``2 a`` of the Student-t laws.

        Returns:
            ``2 * shape``.

        References:
            [EQ-MEAS-CONF-031].

        """
        return 2.0 * self.shape

    @property
    @_equation("EQ-MEAS-CONF-031")
    def measurand_scale(self) -> float:
        """Return the scale of the Student-t law of the measurand.

        Returns:
            ``sqrt(b / (a kappa))``.

        References:
            [EQ-MEAS-CONF-031].

        """
        return math.sqrt(self.scale / (self.shape * self.kappa))

    @property
    @_equation("EQ-MEAS-CONF-031")
    def reading_scale(self) -> float:
        """Return the scale of the Student-t predictive of the next reading.

        Returns:
            ``sqrt(b (kappa + 1) / (a kappa))``.

        References:
            [EQ-MEAS-CONF-031].

        """
        return math.sqrt(self.scale * (self.kappa + 1.0) / (self.shape * self.kappa))

    @_equation("EQ-MEAS-CONF-031")
    def update(self, reading: float) -> NormalInverseGamma:
        """Return the state after one more reading.

        ``kappa' = kappa + 1``, ``m' = m + (y - m) / kappa'``,
        ``a' = a + 1/2``, ``b' = b + kappa (y - m)^2 / (2 kappa')``
        [EQ-MEAS-CONF-031].

        Args:
            reading: The new reading ``y``.

        Returns:
            The updated state.

        References:
            [EQ-MEAS-CONF-031].

        """
        y = require_finite_real(reading, name="reading")
        k1 = self.kappa + 1.0
        d = y - self.mean
        return NormalInverseGamma(
            self.mean + d / k1,
            k1,
            self.shape + 0.5,
            self.scale + 0.5 * self.kappa * d * d / k1,
        )

    @_equation("EQ-MEAS-CONF-031")
    def update_batch(self, readings: Sequence[float]) -> NormalInverseGamma:
        """Return the state after a batch of readings in one step.

        With ``n`` readings of mean ``ybar`` and sum of squares ``S``:
        ``kappa_n = kappa + n``, ``m_n = (kappa m + n ybar) / kappa_n``,
        ``a_n = a + n / 2``, ``b_n = b + S / 2 + kappa n (ybar - m)^2 /
        (2 kappa_n)`` [EQ-MEAS-CONF-031].

        Args:
            readings: At least one reading.

        Returns:
            The updated state.

        Raises:
            ValueError: If no reading is given.

        References:
            [EQ-MEAS-CONF-031].

        """
        ys = [require_finite_real(y, name="reading") for y in readings]
        n = len(ys)
        if n == 0:
            raise ValueError("at least one reading is needed")
        ybar = math.fsum(ys) / n
        ss = math.fsum((y - ybar) ** 2 for y in ys)
        kn = self.kappa + n
        return NormalInverseGamma(
            (self.kappa * self.mean + n * ybar) / kn,
            kn,
            self.shape + 0.5 * n,
            self.scale + 0.5 * ss + 0.5 * self.kappa * n * (ybar - self.mean) ** 2 / kn,
        )

    @_equation("EQ-MEAS-CONF-031")
    def conformance_probability(
        self, lower: float | None = None, upper: float | None = None
    ) -> float:
        """Return ``P(lower <= q <= upper)`` under the Student-t marginal.

        Args:
            lower: Lower limit or ``None``.
            upper: Upper limit or ``None``.

        Returns:
            ``T_nu((upper - m) / s_q) - T_nu((lower - m) / s_q)`` with
            ``nu = 2 a`` and ``s_q`` the measurand scale.

        Raises:
            ValueError: If both limits are ``None`` or they are reversed.

        References:
            [EQ-MEAS-CONF-031].

        """
        if lower is None and upper is None:
            raise ValueError("at least one limit is required")
        if lower is not None and upper is not None and not lower < upper:
            raise ValueError("lower must be below upper")
        law = _standard_t(self.dof)
        s = self.measurand_scale
        hi = 1.0 if upper is None else law.cdf((upper - self.mean) / s)
        lo = 0.0 if lower is None else law.cdf((lower - self.mean) / s)
        return min(max(hi - lo, 0.0), 1.0)


@lru_cache(maxsize=64)
@_equation("EQ-MEAS-CONF-031")
@_source("REF-JKB-1995", where="Chapter 28", relation="background")
def _standard_t(dof: float) -> StudentT:
    """Return the standard Student-t law with ``dof`` degrees of freedom.

    Args:
        dof: Positive degrees of freedom.

    Returns:
        ``StudentT(dof, 0, 1)``, cached.

    References:
        [EQ-MEAS-CONF-031], [REF-JKB-1995, Chapter 28].

    """
    return StudentT(dof, 0.0, 1.0)


@_equation("EQ-MEAS-CONF-031")
@_scientific_method(
    "uncertis.concentrated_prior",
    operation="engineering.risk.variance_prior_construction",
)
def concentrated_prior(
    mean: float, prior_sd: float, noise_sd: float, shape: float
) -> NormalInverseGamma:
    """Return a prior whose noise variance has mean ``noise_sd^2``.

    The state is ``NIG(mean, kappa = noise_sd^2 / prior_sd^2, shape,
    scale = (shape - 1) noise_sd^2)``, so ``E sigma^2 = noise_sd^2`` and
    ``q`` has prior standard deviation ``prior_sd`` at that variance. As
    ``shape`` grows the variance of ``sigma^2`` falls like ``1 / shape`` and
    the results approach those of a known noise variance
    [EQ-MEAS-CONF-031].

    Args:
        mean: Prior mean of the measurand.
        prior_sd: Positive prior standard deviation at the noise level.
        noise_sd: Positive noise standard deviation.
        shape: Shape above 1.

    Returns:
        The prior.

    Raises:
        ValueError: If a value is out of range.

    References:
        [EQ-MEAS-CONF-031].

    """
    s0 = require_finite_real(prior_sd, name="prior_sd")
    sn = require_finite_real(noise_sd, name="noise_sd")
    a = require_finite_real(shape, name="shape")
    if s0 <= 0.0 or sn <= 0.0 or a <= 1.0:
        raise ValueError("prior_sd and noise_sd must be positive and shape above 1")
    return NormalInverseGamma(mean, sn * sn / (s0 * s0), a, (a - 1.0) * sn * sn)


@lru_cache(maxsize=64)
@_equation("EQ-MEAS-CONF-032")
@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _angle_rule(dof: float, panels: int, order: int) -> tuple[tuple[float, float], ...]:
    """Return ``(x, weight)`` pairs integrating against the ``t(dof)`` law.

    The substitution ``x = tan(theta)`` maps the real line to
    ``(-pi/2, pi/2)``; a composite Gauss-Legendre rule with ``panels``
    panels of ``order`` nodes integrates ``f(x) t_nu(x) (1 + x^2)`` in
    ``theta``, so the weights sum to one up to the quadrature error.

    Args:
        dof: Positive degrees of freedom.
        panels: Number of equal panels in the angle.
        order: Gauss-Legendre nodes per panel.

    Returns:
        The nodes ``x`` and the weights including the density.

    References:
        [EQ-MEAS-CONF-032], [REF-DAVIS-RABINOWITZ-1984, Section 2.7].

    """
    nodes, weights = _legendre_rule(order)
    log_c = (
        math.lgamma(0.5 * (dof + 1.0))
        - math.lgamma(0.5 * dof)
        - 0.5 * math.log(dof * math.pi)
    )
    width = math.pi / panels
    pairs: list[tuple[float, float]] = []
    for p in range(panels):
        mid = -0.5 * math.pi + (p + 0.5) * width
        for z, w in zip(nodes, weights, strict=True):
            theta = mid + 0.5 * width * z
            x = math.tan(theta)
            log_f = log_c - 0.5 * (dof + 1.0) * math.log1p(x * x / dof)
            pairs.append((x, 0.5 * width * w * math.exp(log_f) * (1.0 + x * x)))
    return tuple(pairs)


@dataclass(frozen=True)
class UnknownVarianceStopping:
    """The optimal stopping decision at a normal-inverse-gamma state.

    Args:
        optimal_cost: Expected total cost of the optimal policy from here.
        action: ``"continue"``, ``"accept"`` or ``"reject"``.
        stop_loss: Expected loss of the better of accept and reject now.
        stop_action: The better of ``"accept"`` and ``"reject"`` now.
        continuation_cost: ``c`` plus the optimal expected cost after one
            more reading; equals ``stop_loss`` when no reading is allowed.
        expected_readings: Expected number of further readings.
        horizon: Largest number of further readings.

    References:
        [EQ-MEAS-CONF-032].

    """

    optimal_cost: float
    action: str
    stop_loss: float
    stop_action: str
    continuation_cost: float
    expected_readings: float
    horizon: int


@_equation("EQ-MEAS-CONF-032")
def _stop_now(state: NormalInverseGamma, spec: TwoSidedSpec) -> tuple[str, float]:
    """Return the better of accept and reject at ``state`` with its loss.

    Args:
        state: Current state.
        spec: Limits and losses.

    Returns:
        The action and its expected loss.

    References:
        [EQ-MEAS-CONF-032].

    """
    p = state.conformance_probability(spec.lower, spec.upper)
    accept = spec.false_accept_loss * (1.0 - p)
    reject = spec.false_reject_loss * p
    return ("accept", accept) if accept <= reject else ("reject", reject)


@_equation("EQ-MEAS-CONF-032")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.unknown_variance_stopping",
    operation="engineering.decision.optimal_stopping_policy",
)
def unknown_variance_stopping(
    state: NormalInverseGamma,
    spec: TwoSidedSpec,
    horizon: int,
    *,
    panels: int = 8,
    order: int = 12,
) -> UnknownVarianceStopping:
    """Return the optimal stopping decision when the noise variance is unknown.

    With ``l(s)`` the loss of the better of accept and reject at state ``s``
    and ``c`` the cost of a reading, ``V_0(s) = l(s)`` and
    ``V_h(s) = min(l(s), c + E V_{h-1}(s'))``. The next reading is
    ``y = m + s_y x`` with ``x ~ t(2 a)`` and ``s_y`` the reading scale, and
    the next state follows from :meth:`NormalInverseGamma.update`; the
    expectation is a composite Gauss-Legendre rule in the angle
    ``x = tan(theta)`` with ``panels * order`` nodes. The work grows like
    ``(panels * order)^horizon`` [EQ-MEAS-CONF-032].

    Args:
        state: Current state of knowledge.
        spec: Limits, losses and ``retest_cost`` as the cost of a reading.
        horizon: Largest number of further readings, at least 0.
        panels: Panels of the angle rule.
        order: Nodes per panel.

    Returns:
        The decision with its optimal expected cost.

    Raises:
        ValueError: If ``horizon`` is negative or the rule is too small.

    References:
        [EQ-MEAS-CONF-032], [REF-RAIFFA-SCHLAIFER-1961].

    """
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    if panels < 1 or order < 2:
        raise ValueError("panels must be at least 1 and order at least 2")
    c = spec.retest_cost

    def solve(s: NormalInverseGamma, left: int) -> tuple[float, float]:
        """Return the optimal cost and expected readings at ``s``.

        References:
            [EQ-MEAS-CONF-032].

        """
        _, stop = _stop_now(s, spec)
        if left == 0:
            return stop, 0.0
        go, reads = _continue(s, left)
        if go < stop:
            return go, reads
        return stop, 0.0

    def _continue(s: NormalInverseGamma, left: int) -> tuple[float, float]:
        """Return ``c + E V`` and ``1 + E readings`` after one more reading.

        References:
            [EQ-MEAS-CONF-032].

        """
        scale = s.reading_scale
        value = reads = 0.0
        for x, w in _angle_rule(s.dof, panels, order):
            v, r = solve(s.update(s.mean + scale * x), left - 1)
            value += w * v
            reads += w * r
        return c + value, 1.0 + reads

    stop_action, stop_loss = _stop_now(state, spec)
    if horizon == 0:
        return UnknownVarianceStopping(
            stop_loss, stop_action, stop_loss, stop_action, stop_loss, 0.0, 0
        )
    go, reads = _continue(state, horizon)
    if go < stop_loss:
        return UnknownVarianceStopping(
            go, "continue", stop_loss, stop_action, go, reads, horizon
        )
    return UnknownVarianceStopping(
        stop_loss, stop_action, stop_loss, stop_action, go, 0.0, horizon
    )


@_equation("EQ-MEAS-CONF-032")
@_scientific_method(
    "uncertis.simulate_unknown_variance_policy", operation="uq.simulation.policy_cost"
)
def simulate_unknown_variance_policy(
    state: NormalInverseGamma,
    spec: TwoSidedSpec,
    horizon: int,
    n: int,
    seed: int,
    *,
    panels: int = 8,
    order: int = 12,
) -> SimulatedCost:
    """Simulate the optimal policy of :func:`unknown_variance_stopping`.

    Each run draws the precision ``1 / sigma^2 ~ Gamma(a, rate b)``, the
    true value ``q ~ N(m, sigma^2 / kappa)`` and readings ``N(q, sigma^2)``,
    asks the optimal rule at each state with the remaining horizon, and
    charges the readings and the loss of the final decision
    [EQ-MEAS-CONF-032].

    Args:
        state: Prior state of knowledge.
        spec: Limits, losses and cost of a reading.
        horizon: Largest number of readings.
        n: Number of runs, at least 2.
        seed: Seed of the generator.
        panels: Panels of the angle rule used by the policy.
        order: Nodes per panel.

    Returns:
        The average realised cost with its standard error.

    Raises:
        ValueError: If ``n`` is below 2.

    References:
        [EQ-MEAS-CONF-032].

    """
    if n < 2:
        raise ValueError("n must be at least 2")
    rng = random.Random(seed)
    root = unknown_variance_stopping(state, spec, horizon, panels=panels, order=order)
    total = total_sq = reads_total = 0.0
    for _ in range(n):
        precision = rng.gammavariate(state.shape, 1.0 / state.scale)
        noise = 1.0 / math.sqrt(precision)
        q = rng.gauss(state.mean, noise / math.sqrt(state.kappa))
        current = state
        cost = 0.0
        taken = 0
        while True:
            decision = (
                root
                if taken == 0
                else unknown_variance_stopping(
                    current, spec, horizon - taken, panels=panels, order=order
                )
            )
            if decision.action == "continue":
                cost += spec.retest_cost
                taken += 1
                current = current.update(rng.gauss(q, noise))
                continue
            conform = spec.lower <= q <= spec.upper
            if decision.action == "accept" and not conform:
                cost += spec.false_accept_loss
            if decision.action == "reject" and conform:
                cost += spec.false_reject_loss
            break
        total += cost
        total_sq += cost * cost
        reads_total += taken
    mean = total / n
    var = max(total_sq / n - mean * mean, 0.0) * n / (n - 1)
    return SimulatedCost(mean, math.sqrt(var / n), reads_total / n, n)


# ------------------------------------------------ skew-normal errors


@dataclass(frozen=True)
class SkewNormalError:
    """A skew-normal reading error with mean zero and a stated sd.

    The error is ``e = xi + omega Z`` with ``Z`` standard skew-normal of
    shape ``alpha`` (density ``2 phi(z) Phi(alpha z)``), where
    ``delta = alpha / sqrt(1 + alpha^2)``, ``omega = sd / sqrt(1 - 2
    delta^2 / pi)`` and ``xi = -omega delta sqrt(2 / pi)``, which give mean
    zero and standard deviation ``sd``. ``alpha = 0`` is the normal error.
    A positive shape puts the longer tail on the positive side.

    Args:
        sd: Positive standard deviation.
        shape: Real shape ``alpha``.

    Raises:
        ValueError: If ``sd`` is not positive or a value is not finite.

    References:
        [EQ-MEAS-CONF-033].

    """

    sd: float
    shape: float

    @_equation("EQ-MEAS-CONF-033")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-CONF-033]. No mathematical equation is evaluated.

        """
        require_finite_real(self.sd, name="sd")
        require_finite_real(self.shape, name="shape")
        if self.sd <= 0.0:
            raise ValueError("sd must be positive")

    @property
    @_equation("EQ-MEAS-CONF-033")
    def delta(self) -> float:
        """Return ``alpha / sqrt(1 + alpha^2)``.

        Returns:
            The correlation parameter of the skew-normal law.

        References:
            [EQ-MEAS-CONF-033].

        """
        return self.shape / math.sqrt(1.0 + self.shape * self.shape)

    @property
    @_equation("EQ-MEAS-CONF-033")
    def omega(self) -> float:
        """Return the scale ``sd / sqrt(1 - 2 delta^2 / pi)``.

        Returns:
            The scale of the shifted skew-normal law.

        References:
            [EQ-MEAS-CONF-033].

        """
        return self.sd / math.sqrt(1.0 - 2.0 * self.delta**2 / math.pi)

    @property
    @_equation("EQ-MEAS-CONF-033")
    def xi(self) -> float:
        """Return the location ``-omega delta sqrt(2 / pi)``.

        Returns:
            The shift that makes the mean zero.

        References:
            [EQ-MEAS-CONF-033].

        """
        return -self.omega * self.delta * math.sqrt(2.0 / math.pi)

    @_equation("EQ-MEAS-CONF-033")
    def pdf(self, x: float) -> float:
        """Return the density of the error at ``x``.

        Args:
            x: Evaluation point.

        Returns:
            ``(2 / omega) phi(z) Phi(alpha z)`` with ``z = (x - xi) / omega``.

        References:
            [EQ-MEAS-CONF-033].

        """
        z = (x - self.xi) / self.omega
        return 2.0 * _STANDARD.pdf(z) * _STANDARD.cdf(self.shape * z) / self.omega

    @_equation("EQ-MEAS-CONF-033")
    def cdf(self, x: float) -> float:
        """Return ``P(e <= x)``.

        Args:
            x: Evaluation point; infinite values give 0 or 1.

        Returns:
            ``2 Phi_2(z, 0; -delta)`` with ``z = (x - xi) / omega``, the
            bivariate normal distribution function.

        References:
            [EQ-MEAS-CONF-033].

        """
        if math.isinf(x):
            return 0.0 if x < 0.0 else 1.0
        z = (x - self.xi) / self.omega
        return min(max(2.0 * bivariate_normal_cdf(z, 0.0, -self.delta), 0.0), 1.0)

    @_equation("EQ-MEAS-CONF-033")
    def draw(self, rng: random.Random) -> float:
        """Draw one error with the stochastic representation.

        Args:
            rng: Source of randomness.

        Returns:
            ``xi + omega (delta |U_0| + sqrt(1 - delta^2) U_1)`` with
            independent standard normal ``U_0`` and ``U_1``.

        References:
            [EQ-MEAS-CONF-033].

        """
        d = self.delta
        z = d * abs(rng.gauss(0.0, 1.0)) + math.sqrt(1.0 - d * d) * rng.gauss(0.0, 1.0)
        return self.xi + self.omega * z


@_equation("EQ-MEAS-CONF-034")
def _bvn_prefix(x: float, k: float, rho: float) -> float:
    """Return ``int_{-inf}^x phi(z) Phi(a + b z) dz`` in the form ``Phi_2``.

    Args:
        x: Upper limit, possibly infinite.
        k: ``a / sqrt(1 + b^2)``.
        rho: ``-b / sqrt(1 + b^2)``.

    Returns:
        ``Phi_2(x, k; rho)``.

    References:
        [EQ-MEAS-CONF-034].

    """
    return bivariate_normal_cdf(x, k, rho)


@_equation("EQ-MEAS-CONF-034")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1.1 and 9.3.2, Eq. (4)",
    review="equation_read",
    relation="background",
    note=(
        "Posterior conformance and its complement; the skew-normal likelihood "
        "is a local specialization."
    ),
)
@_scientific_method(
    "uncertis.specific_risks_skew_normal", operation="engineering.risk.specific_risks"
)
def specific_risks_skew_normal(
    reading: float,
    prior_mean: float,
    prior_sd: float,
    error: SkewNormalError,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> NonNormalSpecificRisks:
    """Return the specific risks for a skew-normal error and a normal prior.

    With ``q ~ N(mu, s^2)`` and ``y = q + e`` the posterior is proportional
    to ``phi((q - mu) / s) phi(z_e) Phi(alpha z_e)`` with
    ``z_e = (y - q - xi) / omega``. Completing the square of the two normal
    factors gives ``N(q; m*, s*^2)`` with ``1 / s*^2 = 1 / s^2 + 1 /
    omega^2`` and ``m* = s*^2 (mu / s^2 + (y - xi) / omega^2)`` times
    ``Phi(a + b z)`` with ``z = (q - m*) / s*``, ``a = alpha (y - xi - m*) /
    omega`` and ``b = -alpha s* / omega``; then ``int_{-inf}^x phi(z) Phi(a
    + b z) dz = Phi_2(x, a / sqrt(1 + b^2); -b / sqrt(1 + b^2))`` and
    ``P(q in [T_L, T_U] | y)`` is the difference at the standardised limits
    divided by ``Phi(a / sqrt(1 + b^2))``. The density of the reading is
    ``2 N(y - xi; mu, s^2 + omega^2) Phi(a / sqrt(1 + b^2))``
    [EQ-MEAS-CONF-034].

    Args:
        reading: The measured value ``y``.
        prior_mean: Prior mean of the true value.
        prior_sd: Positive prior standard deviation.
        error: The skew-normal error law.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.

    Returns:
        The posterior conformance probability, the two specific risks and the
        density of the reading.

    Raises:
        ValueError: If no limit is given, the limits are reversed, or the
            reading has numerically zero density under the model.

    References:
        [EQ-MEAS-CONF-034], [REF-JCGM-106-2012, Sections 7.1.1 and 9.3.2, Eq. (4)].

    """
    y = require_finite_real(reading, name="reading")
    mu = require_finite_real(prior_mean, name="prior_mean")
    s = require_finite_real(prior_sd, name="prior_sd")
    if s <= 0.0:
        raise ValueError("prior_sd must be positive")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else require_finite_real(lower, name="lower")
    hi = math.inf if upper is None else require_finite_real(upper, name="upper")
    if lo >= hi:
        raise ValueError("lower must be below upper")
    omega, xi, alpha = error.omega, error.xi, error.shape
    s_star = 1.0 / math.sqrt(1.0 / (s * s) + 1.0 / (omega * omega))
    m_star = s_star * s_star * (mu / (s * s) + (y - xi) / (omega * omega))
    a = alpha * (y - xi - m_star) / omega
    b = -alpha * s_star / omega
    c = math.sqrt(1.0 + b * b)
    k, rho = a / c, -b / c
    norm = _STANDARD.cdf(k)
    if norm < 1e-300:
        raise ValueError("the reading has numerically zero density under this model")
    x_hi = math.inf if math.isinf(hi) else (hi - m_star) / s_star
    x_lo = -math.inf if math.isinf(lo) else (lo - m_star) / s_star
    inside = _bvn_prefix(x_hi, k, rho) - _bvn_prefix(x_lo, k, rho)
    pc = min(max(inside / norm, 0.0), 1.0)
    var = s * s + omega * omega
    density = (
        2.0
        * math.exp(-0.5 * (y - xi - mu) ** 2 / var)
        / math.sqrt(2.0 * math.pi * var)
        * norm
    )
    return NonNormalSpecificRisks(pc, 1.0 - pc, pc, density)


@_equation("EQ-MEAS-CONF-035")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The published global-risk integrals accept a general conditional "
        "density; the skew-normal specialization is local."
    ),
)
@_scientific_method(
    "uncertis.global_risks_skew_normal", operation="engineering.conformity.global_risks"
)
def global_risks_skew_normal(
    process_mean: float,
    process_sd: float,
    error: SkewNormalError,
    *,
    lower: float | None = None,
    upper: float | None = None,
    accept_lower: float | None = None,
    accept_upper: float | None = None,
) -> GlobalConformityRisks:
    """Return the global risks of an acceptance rule for a skew-normal error.

    Items have ``q ~ N(mu_p, s_p^2)``; an item is accepted when the reading
    ``q + e`` lies in the acceptance interval, so ``P(accept | q) =
    F_e(A_U - q) - F_e(A_L - q)`` with the skew-normal distribution function
    of :meth:`SkewNormalError.cdf`; the consumer's risk is
    ``int_{q not in T} g0 P(accept | q) dq`` and the producer's
    ``int_{q in T} g0 (1 - P(accept | q)) dq`` [EQ-MEAS-CONF-035].

    Args:
        process_mean: ``mu_p``.
        process_sd: Positive ``s_p``.
        error: The skew-normal error law.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.

    Returns:
        The joint risks, the acceptance and conformance probabilities and the
        conditional consumer's risk.

    Raises:
        ValueError: If no tolerance limit is given, a limit pair is reversed,
            or ``process_sd`` is not positive.

    References:
        [EQ-MEAS-CONF-035], [REF-JCGM-106-2012, Section 9.5.2].

    """
    mu = require_finite_real(process_mean, name="process_mean")
    sp = require_finite_real(process_sd, name="process_sd")
    if sp <= 0.0:
        raise ValueError("process_sd must be positive")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else require_finite_real(lower, name="lower")
    hi = math.inf if upper is None else require_finite_real(upper, name="upper")
    alo = lo if accept_lower is None else float(accept_lower)
    ahi = hi if accept_upper is None else float(accept_upper)
    if lo >= hi or alo >= ahi:
        raise ValueError("limits must satisfy lower < upper")

    def accept(q: float) -> float:
        """Return ``P(accept | q)`` for the skew-normal error.

        References:
            [EQ-MEAS-CONF-035].

        """
        return max(error.cdf(ahi - q) - error.cdf(alo - q), 0.0)

    cuts = [mu - 10 * sp, mu, mu + 10 * sp]
    for edge in (alo, ahi):
        cuts.extend((edge - error.xi, edge))

    def joint(a: float, b: float, reject: bool) -> float:
        """Return the joint probability of a decision and ``q`` in ``(a, b)``.

        References:
            [EQ-MEAS-CONF-035].

        """

        def f(q: float) -> float:
            """Return the integrand of the joint probability.

            References:
                [EQ-MEAS-CONF-035].

            """
            p = accept(q)
            return _STANDARD.pdf((q - mu) / sp) / sp * ((1.0 - p) if reject else p)

        return _integrate_cut(f, a, b, cuts)

    consumer = joint(-math.inf, lo, False) + joint(hi, math.inf, False)
    producer = joint(lo, hi, True)
    p_conf = (1.0 if math.isinf(hi) else _STANDARD.cdf((hi - mu) / sp)) - (
        0.0 if math.isinf(lo) else _STANDARD.cdf((lo - mu) / sp)
    )
    p_acc = consumer + (p_conf - producer)
    conditional = consumer / p_acc if p_acc > 0.0 else math.nan
    return GlobalConformityRisks(consumer, producer, p_acc, p_conf, conditional)
