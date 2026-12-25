"""E-process for a normal mean, Monte Carlo assurance and sequential plans.

This module extends :mod:`uncertis.measurement.design.sequential.futility` and
:mod:`uncertis.measurement.design.power.sample_size`:

- the **normal-mixture e-process** for a mean with known variance: the
  closed form of the mixture martingale of [EQ-MEAS-PLAN-013], read as a
  running e-value, with Ville's inequality as the stopping rule
  [EQ-MEAS-PLAN-015];
- **Monte Carlo assurance** for design priors that are not normal (a normal
  mixture or a Student t), with a Monte Carlo standard error, checked
  against the closed form of :func:`uncertis.measurement.design.normal_assurance` in the
  normal limit [EQ-MEAS-PLAN-016];
- a **sequential plan** (looks, boundaries and a named boundary rule)
  that is written into the analysis statement of an
  :class:`uncertis.measurement.design.ExperimentProtocol`, so the protocol fingerprint
  changes with the plan and the plan is fixed before data
  [EQ-MEAS-PLAN-017].

Confidence sequences for a bounded mean (empirical-Bernstein and betting constructions)
are in :mod:`uncertis.measurement.design.sequential.betting`, the unknown-variance
e-process is in :mod:`uncertis.measurement.design.universal_inference.normal_mean` and
assurance with a posterior-probability, width or decision-loss success criterion is in
:mod:`uncertis.measurement.design.power.assurance`. Not implemented, because the
measurement roadmap gives no construction for it: prior sensitivity reports.

References:
    [REF-HOWARD-ETAL-2021], [REF-RAMDAS-ETAL-2023],
    [REF-OHAGAN-STEVENS-CAMPBELL-2005], [REF-LAN-DEMETS-1983].

"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import positive_real as _positive
from uncertis.core._checks import seeded_generator
from uncertis.measurement.design.blocking.protocols import (
    ExperimentProtocol,
    _canonical_json,
    _sha256,
)
from uncertis.measurement.design.power.sample_size import (
    group_sequential_boundaries,
    normal_assurance,
)
from uncertis.measurement.design.power.spending_cost import alpha_spending_boundaries
from uncertis.measurement.design.sequential.futility import (
    confidence_sequence_horizon_miscoverage,
)

__all__ = [
    "EProcess",
    "EProcessTypeIError",
    "MixtureDesignPrior",
    "MonteCarloAssurance",
    "SequentialPlan",
    "StudentTDesignPrior",
    "attach_sequential_plan",
    "mixture_assurance",
    "monte_carlo_assurance",
    "normal_mean_e_process",
    "normal_mixture_log_e_value",
    "sequential_plan",
    "sequential_plan_of",
    "simulate_e_process_type_i_error",
]

_NORMAL = NormalDist()
_MAX_REPLICATIONS = 2_000_000
_PLAN_MARKER = "Sequential plan: "
_PLAN_SCHEMA = 1
_BOUNDARY_DECIMALS = 6
_PLAN_PANELS = 4
_SPENDING_NAMES = ("obrien-fleming", "pocock")
_CONSTANT_RULES = {
    "obrien-fleming-constant": "obrien-fleming",
    "pocock-constant": "pocock",
}
_RULES = (*_SPENDING_NAMES, *_CONSTANT_RULES)


@_equation("EQ-MEAS-PLAN-015")
def _open_alpha(value: float) -> float:
    """Return a level strictly inside ``(0, 1)``.

    Args:
        value: Candidate level.

    Returns:
        The level as a float.

    Raises:
        ValueError: If the level is not strictly between 0 and 1.

    References:
        [EQ-MEAS-PLAN-015]. No mathematical equation is evaluated.

    """
    level = require_probability(value, name="alpha")
    if not 0.0 < level < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    return level


# ------------------------------------------------------------ e-process


@_equation("EQ-MEAS-PLAN-015")
@_source(
    "REF-HOWARD-ETAL-2021",
    where="arXiv:1810.08240, Section 3.2, Lemma 2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.normal_mixture_log_e_value", operation="stats.inference.e_value"
)
def normal_mixture_log_e_value(
    n: int, centered_sum: float, sigma: float, prior_count: float
) -> float:
    """Return the log of the normal-mixture e-value after ``n`` readings.

    Mixing ``exp(lambda S_n - lambda^2 n sigma^2 / 2)`` over
    ``lambda ~ N(0, 1 / (m sigma^2))`` gives
    ``E_n = sqrt(m / (n + m)) exp(S_n^2 / (2 sigma^2 (n + m)))``, where
    ``S_n`` is the sum of the readings minus the null mean
    [EQ-MEAS-PLAN-015].

    Args:
        n: Number of readings, at least one.
        centered_sum: ``S_n = sum (x_i - mu_0)``.
        sigma: Known standard deviation (or sub-Gaussian scale).
        prior_count: ``m > 0``, the mixing precision in units of readings.

    Returns:
        ``ln E_n``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-015],
        [REF-HOWARD-ETAL-2021, arXiv:1810.08240, Section 3.2, Lemma 2].

    """
    count = _count(n, "n", 1)
    s = require_finite_real(centered_sum, name="centered_sum")
    scale = _positive(sigma, "sigma")
    m = _positive(prior_count, "prior_count")
    return 0.5 * math.log(m / (count + m)) + s * s / (2.0 * scale * scale * (count + m))


@dataclass(frozen=True)
class EProcess:
    """Running e-process of a normal-mean null with its stopping decision.

    Args:
        null_mean: The null mean ``mu_0``.
        sigma: Known standard deviation.
        alpha: Level of the stopping rule ``E_n >= 1/alpha``.
        prior_count: Mixing count ``m``.
        log_e_values: ``ln E_n`` for ``n = 1, ..., N``.
        stop_index: First ``n`` with ``E_n >= 1/alpha`` (1-based), or
            ``None`` if the threshold was never reached.
        anytime_p_value: ``min(1, 1 / max_k E_k)``, an anytime-valid
            p-value.

    References:
        [EQ-MEAS-PLAN-015].

    """

    null_mean: float
    sigma: float
    alpha: float
    prior_count: float
    log_e_values: tuple[float, ...]
    stop_index: int | None
    anytime_p_value: float

    @property
    @_equation("EQ-MEAS-PLAN-015")
    def rejects(self) -> bool:
        """Return whether the null was rejected at some ``n``.

        Returns:
            ``True`` when ``stop_index`` is set.

        References:
            [EQ-MEAS-PLAN-015]. No mathematical equation is evaluated.

        """
        return self.stop_index is not None


@_equation("EQ-MEAS-PLAN-015")
@_source("REF-RAMDAS-ETAL-2023", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_mean_e_process", operation="stats.inference.e_process"
)
def normal_mean_e_process(
    observations: Sequence[float],
    *,
    null_mean: float,
    sigma: float,
    alpha: float = 0.05,
    prior_count: float = 1.0,
) -> EProcess:
    """Return the normal-mixture e-process and its Ville stopping index.

    By Ville's inequality ``P(E_n >= 1/alpha for some n) <= alpha`` under
    the null, so stopping at the first crossing of ``1/alpha`` controls the
    type I error at any stopping time [EQ-MEAS-PLAN-015]. The process is
    computed from the readings in the order given.

    Args:
        observations: Readings, at least one.
        null_mean: Null mean ``mu_0``.
        sigma: Known standard deviation.
        alpha: Level in ``(0, 1)``.
        prior_count: Mixing count ``m > 0`` declared before the data.

    Returns:
        The log e-values, the first stopping index and the anytime-valid
        p-value.

    Raises:
        ValueError: If the readings are empty or an argument is invalid.

    References:
        [EQ-MEAS-PLAN-015], [REF-RAMDAS-ETAL-2023].

    """
    if len(observations) < 1:
        raise ValueError("at least one observation is required")
    mu0 = require_finite_real(null_mean, name="null_mean")
    level = _open_alpha(alpha)
    total = 0.0
    logs: list[float] = []
    for n, x in enumerate(observations, start=1):
        total += require_finite_real(x, name="observation") - mu0
        logs.append(normal_mixture_log_e_value(n, total, sigma, prior_count))
    threshold = math.log(1.0 / level)
    stop = next((n for n, v in enumerate(logs, start=1) if v >= threshold), None)
    top = max(logs)
    p_value = 1.0 if top <= 0.0 else min(1.0, math.exp(-top))
    return EProcess(
        mu0, float(sigma), level, float(prior_count), tuple(logs), stop, p_value
    )


@dataclass(frozen=True)
class EProcessTypeIError:
    """Seeded null simulation of the e-process stopping rule.

    Args:
        horizon: Readings per replication.
        replications: Number of simulated sequences.
        alpha: Level of the rule.
        prior_count: Mixing count.
        seed: Seed of the generator.
        rejections: Sequences that reached ``1/alpha`` by ``horizon``.
        rate: ``rejections / replications``.
        mcse: Binomial Monte Carlo standard error of ``rate``.
        exact_horizon_rate: Exact crossing probability up to ``horizon`` by
            the recursive integral of EQ-MEAS-PLAN-005.

    References:
        [EQ-MEAS-PLAN-015].

    """

    horizon: int
    replications: int
    alpha: float
    prior_count: float
    seed: int
    rejections: int
    rate: float
    mcse: float
    exact_horizon_rate: float


@_equation("EQ-MEAS-PLAN-013")
@_equation("EQ-MEAS-PLAN-015")
@_scientific_method(
    "uncertis.simulate_e_process_type_i_error", operation="stats.inference.e_process"
)
def simulate_e_process_type_i_error(
    horizon: int,
    *,
    alpha: float,
    prior_count: float,
    replications: int,
    seed: int,
) -> EProcessTypeIError:
    """Simulate how often the e-process rejects a true normal-mean null.

    Args:
        horizon: Readings per replication.
        alpha: Level of the rule.
        prior_count: Mixing count ``m``.
        replications: Number of independent sequences.
        seed: Seed of the ``random.Random`` generator.

    Returns:
        The rejection rate with its binomial MCSE, next to the exact
        finite-horizon crossing probability.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-015], [EQ-MEAS-PLAN-013].

    """
    n_max = _count(horizon, "horizon", 1)
    reps = _count(replications, "replications", 1)
    level = _open_alpha(alpha)
    m = _positive(prior_count, "prior_count")
    threshold = math.log(1.0 / level)
    rng = seeded_generator(seed)
    rejections = 0
    for _ in range(reps):
        total = 0.0
        for n in range(1, n_max + 1):
            total += rng.gauss(0.0, 1.0)
            if normal_mixture_log_e_value(n, total, 1.0, m) >= threshold:
                rejections += 1
                break
    p = rejections / reps
    exact = confidence_sequence_horizon_miscoverage(n_max, alpha=level, prior_count=m)
    return EProcessTypeIError(
        n_max, reps, level, m, seed, rejections, p, math.sqrt(p * (1 - p) / reps), exact
    )


# --------------------------------------------------- Monte Carlo assurance


@dataclass(frozen=True)
class MixtureDesignPrior:
    """Design prior for the effect that is a finite mixture of normals.

    Args:
        weights: Non-negative mixture weights summing to one.
        means: Component means.
        sds: Non-negative component standard deviations.

    Raises:
        ValueError: If the lengths differ, a weight or deviation is invalid
            or the weights do not sum to one.

    References:
        [EQ-MEAS-PLAN-016], [REF-OHAGAN-STEVENS-CAMPBELL-2005].

    """

    weights: tuple[float, ...]
    means: tuple[float, ...]
    sds: tuple[float, ...]

    @_equation("EQ-MEAS-PLAN-016")
    def __post_init__(self) -> None:
        """Validate and normalize the components.

        Raises:
            ValueError: If a component is invalid.

        References:
            [EQ-MEAS-PLAN-016]. No mathematical equation is evaluated.

        """
        w = tuple(require_finite_real(v, name="weight") for v in self.weights)
        mu = tuple(require_finite_real(v, name="mean") for v in self.means)
        sd = tuple(require_finite_real(v, name="sd") for v in self.sds)
        if not w or not len(w) == len(mu) == len(sd):
            raise ValueError("weights, means and sds need the same positive length")
        if any(v < 0.0 for v in w) or any(v < 0.0 for v in sd):
            raise ValueError("weights and sds must be non-negative")
        if abs(sum(w) - 1.0) > 1e-9:
            raise ValueError("weights must sum to one")
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "means", mu)
        object.__setattr__(self, "sds", sd)

    @_equation("EQ-MEAS-PLAN-016")
    def sample(self, rng: random.Random) -> float:
        """Draw one effect from the mixture.

        Args:
            rng: Random generator.

        Returns:
            A draw of ``theta``.

        References:
            [EQ-MEAS-PLAN-016]. No mathematical equation is evaluated.

        """
        u = rng.random()
        acc = 0.0
        index = len(self.weights) - 1
        for k, w in enumerate(self.weights):
            acc += w
            if u < acc:
                index = k
                break
        return rng.gauss(self.means[index], self.sds[index])


@dataclass(frozen=True)
class StudentTDesignPrior:
    """Design prior ``theta = location + scale * T_df``.

    Args:
        location: Centre of the prior.
        scale: Positive scale.
        df: Positive degrees of freedom (any positive real).

    Raises:
        ValueError: If the scale or degrees of freedom are not positive.

    References:
        [EQ-MEAS-PLAN-016], [REF-OHAGAN-STEVENS-CAMPBELL-2005].

    """

    location: float
    scale: float
    df: float

    @_equation("EQ-MEAS-PLAN-016")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is invalid.

        References:
            [EQ-MEAS-PLAN-016]. No mathematical equation is evaluated.

        """
        require_finite_real(self.location, name="location")
        _positive(self.scale, "scale")
        _positive(self.df, "df")

    @_equation("EQ-MEAS-PLAN-016")
    def sample(self, rng: random.Random) -> float:
        """Draw one effect from the scaled Student t.

        Uses ``T = Z / sqrt(G / df)`` with ``G ~ chi-square(df)``, drawn as
        a gamma variate with shape ``df / 2`` and scale 2.

        Args:
            rng: Random generator.

        Returns:
            A draw of ``theta``.

        References:
            [EQ-MEAS-PLAN-016]. No mathematical equation is evaluated.

        """
        g = rng.gammavariate(self.df / 2.0, 2.0)
        return self.location + self.scale * rng.gauss(0.0, 1.0) / math.sqrt(g / self.df)


@_equation("EQ-MEAS-PLAN-007")
@_equation("EQ-MEAS-PLAN-016")
def _power_at(theta: float, sigma: float, n: int, critical_z: float) -> float:
    """Return the power of the one-sided z test at effect ``theta``.

    Args:
        theta: True effect.
        sigma: Standard deviation of one reading.
        n: Number of readings.
        critical_z: ``z_(1-alpha)``.

    Returns:
        ``Phi(theta sqrt(n) / sigma - z_(1-alpha))``.

    References:
        [EQ-MEAS-PLAN-016], [EQ-MEAS-PLAN-007].

    """
    return _NORMAL.cdf(theta * math.sqrt(n) / sigma - critical_z)


@_equation("EQ-MEAS-PLAN-007")
@_equation("EQ-MEAS-PLAN-016")
@_scientific_method(
    "uncertis.mixture_assurance", operation="measurement.design.assurance"
)
def mixture_assurance(
    prior: MixtureDesignPrior, sigma: float, n: int, *, alpha: float = 0.05
) -> float:
    """Return the exact assurance under a normal-mixture design prior.

    Power is linear in the prior, so the assurance is the weighted sum of
    the normal closed forms of :func:`uncertis.measurement.design.normal_assurance`
    [EQ-MEAS-PLAN-016].

    Args:
        prior: Mixture design prior.
        sigma: Standard deviation of one reading.
        n: Number of readings.
        alpha: Level of the one-sided z test.

    Returns:
        ``sum_j w_j normal_assurance(m_j, s_j, sigma, n)``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-016], [EQ-MEAS-PLAN-007].

    """
    if not isinstance(prior, MixtureDesignPrior):
        raise ValueError("prior must be a MixtureDesignPrior")
    return sum(
        w * normal_assurance(m, s, sigma, n, alpha=alpha)
        for w, m, s in zip(prior.weights, prior.means, prior.sds, strict=True)
    )


@dataclass(frozen=True)
class MonteCarloAssurance:
    """Monte Carlo assurance of the one-sided z test.

    Args:
        assurance: Mean of the power over the prior draws.
        mcse: ``sd(power) / sqrt(replications)``.
        replications: Number of prior draws.
        seed: Seed of the generator.
        n: Readings of the planned test.
        alpha: Level of the test.
        prior_description: Short text naming the design prior.

    References:
        [EQ-MEAS-PLAN-016].

    """

    assurance: float
    mcse: float
    replications: int
    seed: int
    n: int
    alpha: float
    prior_description: str


@_equation("EQ-MEAS-PLAN-016")
@_source("REF-OHAGAN-STEVENS-CAMPBELL-2005", where=None, relation="background")
@_scientific_method(
    "uncertis.monte_carlo_assurance", operation="stats.design.assurance"
)
def monte_carlo_assurance(
    prior: MixtureDesignPrior | StudentTDesignPrior,
    sigma: float,
    n: int,
    *,
    alpha: float = 0.05,
    replications: int = 20_000,
    seed: int = 0,
) -> MonteCarloAssurance:
    """Return the Monte Carlo assurance of a one-sided z test.

    The assurance is the prior expectation of the power
    ``Phi(theta sqrt(n) / sigma - z_(1-alpha))``; the effect is drawn from
    the design prior and the power is averaged, which has less variance than
    averaging simulated rejections [EQ-MEAS-PLAN-016]. The success criterion
    is the frequentist rejection of the z test; the posterior-probability,
    width and decision-loss criteria are in
    :mod:`uncertis.measurement.design.power.assurance`.

    Args:
        prior: Design prior (normal mixture or Student t).
        sigma: Standard deviation of one reading.
        n: Number of readings, at least one.
        alpha: Level of the one-sided test.
        replications: Number of prior draws, at least 2.
        seed: Seed of the ``random.Random`` generator.

    Returns:
        The assurance and its Monte Carlo standard error.

    Raises:
        ValueError: If the prior type is unsupported or an argument is out
            of range.

    References:
        [EQ-MEAS-PLAN-016], [REF-OHAGAN-STEVENS-CAMPBELL-2005].

    """
    if isinstance(prior, MixtureDesignPrior):
        label = f"normal mixture with {len(prior.weights)} components"
    elif isinstance(prior, StudentTDesignPrior):
        label = f"Student t with {prior.df:g} degrees of freedom"
    else:
        raise ValueError("prior must be a MixtureDesignPrior or StudentTDesignPrior")
    s = _positive(sigma, "sigma")
    count = _count(n, "n", 1)
    level = _open_alpha(alpha)
    reps = _count(replications, "replications", 2)
    if reps > _MAX_REPLICATIONS:
        raise ValueError(f"replications must not exceed {_MAX_REPLICATIONS}")
    z = _NORMAL.inv_cdf(1.0 - level)
    rng = seeded_generator(seed)
    total = total_sq = 0.0
    for _ in range(reps):
        p = _power_at(prior.sample(rng), s, count, z)
        total += p
        total_sq += p * p
    mean = total / reps
    variance = max(0.0, (total_sq - reps * mean * mean) / (reps - 1))
    return MonteCarloAssurance(
        mean, math.sqrt(variance / reps), reps, seed, count, level, label
    )


# ---------------------------------------------- sequential plan and protocol


@dataclass(frozen=True)
class SequentialPlan:
    """Two-sided group-sequential plan declared before data.

    Args:
        information_fractions: Look times ``0 < t_1 < ... < t_K <= 1``.
        alpha: Overall two-sided level.
        rule: ``"obrien-fleming"`` or ``"pocock"`` (alpha-spending
            functions), or ``"obrien-fleming-constant"`` or
            ``"pocock-constant"`` (the classical boundary families).
        boundaries: Critical values on the Z scale, rounded to six decimals
            as declared.
        schema_version: Version of the declared layout.

    References:
        [EQ-MEAS-PLAN-017], [EQ-MEAS-PLAN-008].

    """

    information_fractions: tuple[float, ...]
    alpha: float
    rule: str
    boundaries: tuple[float, ...]
    schema_version: int = _PLAN_SCHEMA

    @_equation("EQ-MEAS-PLAN-017")
    def to_dict(self) -> dict[str, object]:
        """Return the plan as a JSON-compatible mapping.

        Returns:
            Mapping of every declared field.

        References:
            [EQ-MEAS-PLAN-017]. No mathematical equation is evaluated.

        """
        return {
            "alpha": self.alpha,
            "boundaries": list(self.boundaries),
            "information_fractions": list(self.information_fractions),
            "schema_version": self.schema_version,
            "rule": self.rule,
        }

    @_equation("EQ-MEAS-PLAN-017")
    def canonical_json(self) -> str:
        """Return the canonical JSON of the plan.

        Returns:
            Text with sorted keys and no whitespace.

        References:
            [EQ-MEAS-PLAN-017]. No mathematical equation is evaluated.

        """
        return _canonical_json(self.to_dict())

    @_equation("EQ-MEAS-PLAN-017")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def fingerprint(self) -> str:
        """Return the SHA-256 fingerprint of the canonical JSON.

        Returns:
            Lower-case hexadecimal digest.

        References:
            [EQ-MEAS-PLAN-017], [REF-NIST-FIPS-180-4].

        """
        return _sha256(self.canonical_json())

    @_equation("EQ-MEAS-PLAN-008")
    @_equation("EQ-MEAS-PLAN-017")
    def reproduces_boundaries(self, tolerance: float = 1e-6) -> bool:
        """Check the declared boundaries against a fresh solution.

        Args:
            tolerance: Largest allowed absolute difference.

        Returns:
            Whether the rule, looks and level reproduce the
            declared boundaries.

        Raises:
            ValueError: If the tolerance is not positive.

        References:
            [EQ-MEAS-PLAN-017], [EQ-MEAS-PLAN-008].

        """
        tol = _positive(tolerance, "tolerance")
        _, fresh = _solve_rule(self.rule, self.information_fractions, self.alpha)
        return all(
            abs(a - b) <= tol for a, b in zip(fresh, self.boundaries, strict=True)
        )


@_equation("EQ-MEAS-PLAN-005")
@_equation("EQ-MEAS-PLAN-008")
@_equation("EQ-MEAS-PLAN-017")
def _solve_rule(
    rule: str, information_fractions: Sequence[float], alpha: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Solve the boundaries of a named rule.

    Args:
        rule: One of the four supported rule names.
        information_fractions: Look times.
        alpha: Overall two-sided level.

    Returns:
        The look times and the boundaries on the Z scale.

    Raises:
        ValueError: If the rule is not supported or the looks are invalid.

    References:
        [EQ-MEAS-PLAN-017], [EQ-MEAS-PLAN-005], [EQ-MEAS-PLAN-008].

    """
    if not isinstance(rule, str) or rule not in _RULES:
        raise ValueError(f"rule must be one of {_RULES}")
    if rule in _CONSTANT_RULES:
        shape = group_sequential_boundaries(
            information_fractions,
            alpha=alpha,
            kind=_CONSTANT_RULES[rule],
            panels=_PLAN_PANELS,
        )
        return shape.information_fractions, shape.boundaries
    spent = alpha_spending_boundaries(
        information_fractions, alpha=alpha, spending=rule, panels=_PLAN_PANELS
    )
    return spent.information_fractions, spent.boundaries


@_equation("EQ-MEAS-PLAN-008")
@_equation("EQ-MEAS-PLAN-017")
@_source("REF-LAN-DEMETS-1983", where=None, relation="background")
@_scientific_method(
    "uncertis.sequential_plan", operation="stats.design.group_sequential_boundaries"
)
def sequential_plan(
    information_fractions: Sequence[float],
    *,
    alpha: float = 0.05,
    rule: str = "obrien-fleming",
) -> SequentialPlan:
    """Solve and declare a two-sided group-sequential plan.

    The boundaries are those of
    :func:`uncertis.measurement.design.alpha_spending_boundaries` (spending rules) or
    :func:`uncertis.measurement.design.group_sequential_boundaries` (constant rules),
    rounded to six decimals. A callable spending function cannot be
    fingerprinted and is refused [EQ-MEAS-PLAN-017].

    Args:
        information_fractions: Increasing looks in ``(0, 1]``; the constant
            rules need the last look at 1.
        alpha: Overall two-sided level.
        rule: ``"obrien-fleming"`` or ``"pocock"`` (spending functions),
            ``"obrien-fleming-constant"`` or ``"pocock-constant"``.

    Returns:
        The declared plan.

    Raises:
        ValueError: If the rule is not a supported name or the looks are
            invalid.

    References:
        [EQ-MEAS-PLAN-017], [EQ-MEAS-PLAN-008], [REF-LAN-DEMETS-1983].

    """
    level = _open_alpha(alpha)
    fractions, bounds = _solve_rule(rule, information_fractions, level)
    return SequentialPlan(
        tuple(float(t) for t in fractions),
        level,
        rule,
        tuple(round(c, _BOUNDARY_DECIMALS) for c in bounds),
    )


@_equation("EQ-MEAS-DOE-014")
@_equation("EQ-MEAS-PLAN-017")
@_scientific_method(
    "uncertis.attach_sequential_plan", operation="stats.design.plan_declaration"
)
def attach_sequential_plan(
    protocol: ExperimentProtocol, plan: SequentialPlan
) -> ExperimentProtocol:
    """Return the protocol with the sequential plan in its analysis text.

    The canonical JSON of the plan is appended to the declared analysis, so
    the protocol fingerprint depends on the looks, boundaries and rule. The
    plan must be attached before registration; changing it afterwards is an
    amendment [EQ-MEAS-PLAN-017].

    Args:
        protocol: Protocol without a sequential plan.
        plan: Plan whose boundaries reproduce.

    Returns:
        A new protocol with the same fields except the analysis text.

    Raises:
        ValueError: If the protocol already carries a plan or the declared
            boundaries do not reproduce.

    References:
        [EQ-MEAS-PLAN-017], [EQ-MEAS-DOE-014].

    """
    if _PLAN_MARKER in protocol.analysis:
        raise ValueError("protocol already carries a sequential plan")
    if not plan.reproduces_boundaries():
        raise ValueError("declared boundaries do not reproduce from the rule")
    text = f"{protocol.analysis}\n{_PLAN_MARKER}{plan.canonical_json()}"
    return replace(protocol, analysis=text)


@_equation("EQ-MEAS-PLAN-017")
@_scientific_method(
    "uncertis.sequential_plan_of", operation="stats.design.plan_declaration"
)
def sequential_plan_of(protocol: ExperimentProtocol) -> SequentialPlan:
    """Read the sequential plan declared in a protocol.

    Args:
        protocol: Protocol made by :func:`attach_sequential_plan`.

    Returns:
        The declared plan.

    Raises:
        ValueError: If the protocol declares no plan or the text is invalid.

    References:
        [EQ-MEAS-PLAN-017]. No mathematical equation is evaluated.

    """
    _, marker, tail = protocol.analysis.partition(_PLAN_MARKER)
    if not marker:
        raise ValueError("protocol declares no sequential plan")
    try:
        data = json.loads(tail)
        plan = SequentialPlan(
            tuple(float(t) for t in data["information_fractions"]),
            float(data["alpha"]),
            str(data["rule"]),
            tuple(float(c) for c in data["boundaries"]),
            int(data["schema_version"]),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("declared sequential plan is malformed") from exc
    if plan.schema_version != _PLAN_SCHEMA:
        raise ValueError("unknown sequential plan schema version")
    if plan.canonical_json() != tail:
        raise ValueError("declared sequential plan is not canonical")
    return plan
