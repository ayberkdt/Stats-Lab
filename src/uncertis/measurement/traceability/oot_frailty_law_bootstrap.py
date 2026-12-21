"""Parametric bootstrap test between the gamma and the inverse Gaussian frailty.

:func:`uncertis.measurement.traceability.oot_frailty_inverse_gaussian.compare_frailty_laws`
lists the two maximized log-likelihoods of a Weibull model with a shared
frailty of mean one and variance ``theta``, gamma or inverse Gaussian, and
says that their difference is descriptive. This module gives that difference
a null distribution by simulation. The two laws have the same number of
parameters and are not nested, so the usual chi-square law of a likelihood
ratio does not apply; the null distribution is built by a parametric
bootstrap instead.

What is derived here (and checked), what is classical and not read, and what
each test checks:

- Derived here: the statistic ``D = l_IG - l_gamma``, the difference of the
  maximized marginal log-likelihoods of the two fits to the same records. For
  the null "the frailty is gamma" the model fitted by
  :func:`uncertis.measurement.traceability.oot_frailty_imperfect.fit_frailty_weibull` is
  used to simulate ``B`` data sets with the same groups, the same check grid
  and the same censoring (a record that is right censored at ``c`` has the
  horizon ``c``, every other record the last check); both laws are refitted
  to each, and the p-value is ``(1 + #{D_b >= D}) / (B + 1)`` (large ``D``
  speaks against gamma). For the null "the frailty is inverse Gaussian" the
  roles are swapped: the statistic is ``-D``, the simulation uses the inverse
  Gaussian fit and the p-value counts ``-D_b >= -D``. It is the parametric
  bootstrap of a likelihood-ratio type statistic [EQ-MEAS-TRC-140]. The
  p-value is exact (``P(p <= k / (B + 1)) <= k / (B + 1)``) when the
  statistic of the observed data and those of the replicates are exchangeable
  under the null, which is the case when the null parameters are known; with
  fitted parameters it is the usual approximation of a parametric bootstrap,
  and the level study below measures its size, it does not prove it.
- Derived here: a replicate whose refit fails (an error, a non-finite
  log-likelihood or a fit that reports ``converged = False``) is counted in
  ``n_failed`` and enters the p-value as if its statistic were at least the
  observed one, so ``p = (1 + n_exceed + n_failed) / (B + 1)``; the value is never
  smaller than that of the same run with the failed replicates dropped, and
  ``p_value_excluding_failed`` gives that other value
  ``(1 + n_exceed) / (B - n_failed + 1)`` [EQ-MEAS-TRC-141]. Ties count as
  exceedances (also conservative); two fits that coincide at the boundary
  ``theta = 0`` give ``D = 0`` and a large p-value (the replicates are
  simulated without frailty and many refits are again at the boundary, a tie
  that counts as an exceedance, but not all of them, so the p-value is not
  necessarily one). The failures decide more than one might expect: in the
  level study most of them were inverse Gaussian fits at the upper edge
  ``theta = 1e3`` of the search range (a maximum approached as ``theta``
  grows), not numerical breakdowns, and at a large ``theta`` with few groups
  the failure rule, not the data, often decides the outcome. Each direction
  therefore reports ``min_p_from_failures = (1 + n_failed) / (B + 1)``, the
  smallest p-value its failures allow, and a note when that exceeds 0.1.
- Derived here: if a fit to the observed records does not report convergence
  (for the inverse Gaussian law typically ``theta`` at the edge 1e3), the
  statistic, and the null model of that law, may not be those of a maximum,
  and neither direction is then computed (``computed = False``, p-value NaN)
  instead of being simulated from the edge point; the same condition counts
  as a failure in a replicate.
- Derived here: the simulator. Given a frailty ``Z`` (mean one, variance
  ``theta``) the crossing time of a record is ``T = eta (E / Z)^(1 / beta)``
  with ``E`` standard exponential, which has the conditional survival
  ``exp(-Z (t / eta)^beta)`` of the model; it is turned into the interval
  ``(c_(k-1), c_k]`` of the check grid that contains it, or ``(c_horizon,
  inf)``. The gamma frailty is ``Z ~ Gamma(1 / theta, theta)`` and the inverse
  Gaussian frailty is drawn by the following construction (derived here). For
  ``Z`` with density ``(2 pi theta z^3)^(-1/2) exp(-(z - 1)^2 / (2 theta z))``
  put ``V = (Z - 1)^2 / (theta Z)``. The map ``z -> v`` is two-to-one: for
  ``v > 0`` the roots of ``x^2 - (2 + theta v) x + 1 = 0`` are ``x2 = 1 +
  theta v / 2 + sqrt(theta^2 v^2 + 4 theta v) / 2`` and ``x1 = 1 / x2`` (their
  product is one, so no subtraction is needed). Since ``|dv/dz| = |z^2 - 1| /
  (theta z^2)``, the root ``x`` carries the weight ``f(x) / |dv/dz| = (theta /
  (2 pi))^(1/2) exp(-v / 2) x^(1/2) / |x^2 - 1|``, and the weight at ``x2 = 1 /
  x1`` is ``x1`` times the weight at ``x1``. The two weights add up to ``(2 pi
  v)^(-1/2) exp(-v / 2)``, so ``V`` is chi-square with one degree of freedom,
  and given ``V = v`` the root ``x1`` has probability ``1 / (1 + x1)``. The
  draw is therefore ``v`` = the square of a standard normal, then ``x1`` with
  probability ``1 / (1 + x1)``, else ``x2``. The repository's
  ``aerospace.health_monitoring.sample_inverse_gaussian`` is in a higher layer
  and subtracts nearly equal numbers, so it is not reused. The tests check the
  sampler by the first moments and
  by a chi-square test against the closed-form inverse Gaussian distribution
  function with a bound in Monte Carlo standard errors, and the interval
  records by their cell probabilities [EQ-MEAS-TRC-142].
- Only the parametric bootstrap is implemented. No published test between
  non-nested models is implemented or named here: none was read. A test that
  is not a parametric bootstrap, and a test among more than two laws, are not
  provided.
- The level study :func:`frailty_law_level_study` repeats the whole procedure
  on data drawn from one law and reports the rejection rates of both
  directions at a level, with their Monte Carlo standard errors, and the
  joint outcome of the two tests. A study in which every data set fails is
  refused. The tests check its bookkeeping against stubbed p-values and run it
  once on two small data sets for consistency; they do not measure size or
  power. The numbers of the larger run, in the guide and the ADR, come from a
  scratch script that calls this function with the settings stated there.

The two tests answer different questions and can disagree: both can reject
(neither law describes the data), both can fail to reject (the records cannot
tell the laws apart, which is the usual case for a small variance, because the
two laws agree to first order in ``theta``), or one can reject, which supports
the other law only in the sense that it is the one not rejected.

Assumptions:
    The model of :mod:`uncertis.measurement.traceability.oot_frailty_inverse_gaussian`:
    independent groups, conditionally independent Weibull times given a
    frailty that does not depend on the checks; a common check grid for all
    records; the bounds of every record are ``0`` or a check, a finite
    interval is one cell ``(c_(k-1), c_k]`` of the grid (an interval over
    several checks, which means missed checks, and an exact time are refused),
    and the upper bound is a check or infinite; censoring that
    does not depend on the failure time (the horizons are kept fixed).

Common pitfalls:
    - ``B`` is the number of bootstrap data sets of each direction and the
      smallest p-value is ``1 / (B + 1)``; a level of 0.05 needs ``B >= 19``
      (the minimum accepted) and a level of 0.01 needs ``B >= 99``.
    - Each replicate fits two models and the fits are slow (about 0.15 to
      0.3 s for a data set of 10 groups of 4 records on Python 3.12, and more
      when a fit runs to the edge), so ``B = 199`` costs about one minute per
      direction and ``B = 99`` 15 to 30 s.
    - The p-value is for the fitted null model: its parameters are estimated.
      With few groups a boundary fit (``theta = 0``) of both laws gives ``D =
      0`` and a large p-value, not necessarily one.
    - A replicate that fails is counted, not dropped; failures were mostly
      inverse Gaussian fits at the edge ``theta = 1e3``. When ``(1 + n_failed)
      / (B + 1)`` (``min_p_from_failures``) exceeds the level no rejection is
      possible whatever the data, and a note says so for 0.1.
    - A direction whose observed fits did not converge is not computed.

References:
    [EQ-MEAS-TRC-070], [EQ-MEAS-TRC-071], [EQ-MEAS-TRC-120],
    [EQ-MEAS-TRC-122], [EQ-MEAS-TRC-123], [EQ-MEAS-TRC-140],
    [EQ-MEAS-TRC-141], [EQ-MEAS-TRC-142], [EQ-MEAS-TRC-143].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.traceability.oot_frailty_imperfect import (
    FrailtyWeibullFit,
    fit_frailty_weibull,
)
from uncertis.measurement.traceability.oot_frailty_inverse_gaussian import (
    InverseGaussianFrailtyFit,
    fit_inverse_gaussian_frailty,
)
from uncertis.measurement.traceability.oot_interval_brownian import IntervalOotRecord

__all__ = [
    "FrailtyLawDirection",
    "FrailtyLawStudy",
    "FrailtyLawTest",
    "bootstrap_p_value",
    "draw_frailty",
    "frailty_law_bootstrap_test",
    "frailty_law_level_study",
    "simulate_frailty_groups",
]

_LAWS = ("gamma", "inverse_gaussian")
_MIN_BOOTSTRAP = 19
_MAX_BOOTSTRAP = 100_000
_THETA_MAX = 1e3
_Group = tuple[IntervalOotRecord, ...]


# ----------------------------------------------------- argument checks


@_equation("EQ-MEAS-TRC-142")
def _law(name: str) -> str:
    """Validate the name of a frailty law.

    Args:
        name: ``"gamma"`` or ``"inverse_gaussian"``.

    Returns:
        The name.

    Raises:
        ValueError: If the name is not one of the two.

    References:
        [EQ-MEAS-TRC-142]. No mathematical equation is evaluated.

    """
    if name not in _LAWS:
        raise ValueError(f"law must be one of {_LAWS}, got {name!r}")
    return name


@_equation("EQ-MEAS-TRC-141")
def _count(value: int, name: str, low: int, high: int) -> int:
    """Validate an integer count.

    Args:
        value: The candidate.
        name: Name used in the message.
        low: Smallest accepted value.
        high: Largest accepted value.

    Returns:
        The integer.

    Raises:
        ValueError: If it is not an integer (a bool is refused) or outside
            ``[low, high]``.

    References:
        [EQ-MEAS-TRC-141]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {value}")
    return value


@_equation("EQ-MEAS-TRC-142")
def _checks(checks: Sequence[float]) -> tuple[float, ...]:
    """Validate a check grid.

    Args:
        checks: Check times.

    Returns:
        The grid as a tuple.

    Raises:
        ValueError: If it is empty, or a time is NaN, infinite, not positive
            or not strictly increasing.

    References:
        [EQ-MEAS-TRC-142]. No mathematical equation is evaluated.

    """
    grid = tuple(require_finite_real(c, name="check time") for c in checks)
    if not grid:
        raise ValueError("at least one check time is required")
    if grid[0] <= 0.0 or any(b <= a for a, b in zip(grid, grid[1:], strict=False)):
        raise ValueError("check times must be positive and strictly increasing")
    return grid


@_equation("EQ-MEAS-TRC-142")
def _positive_finite(value: float, name: str) -> float:
    """Return a finite positive float.

    Args:
        value: The candidate.
        name: Name used in the message.

    Returns:
        The value.

    Raises:
        ValueError: If it is NaN, infinite or not positive.

    References:
        [EQ-MEAS-TRC-142]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-TRC-142")
def _variance(value: float) -> float:
    """Return a frailty variance in ``[0, 1e3]``.

    Args:
        value: The candidate.

    Returns:
        The variance.

    Raises:
        ValueError: If it is NaN, infinite, negative or above ``1e3``.

    References:
        [EQ-MEAS-TRC-142]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name="theta")
    if not 0.0 <= x <= _THETA_MAX:
        raise ValueError(f"theta must be in [0, {_THETA_MAX:g}]")
    return x


@_equation("EQ-MEAS-TRC-142")
def _canonical(
    groups: Sequence[Sequence[IntervalOotRecord]], grid: tuple[float, ...]
) -> list[_Group]:
    """Validate the records against the grid and put them in a fixed order.

    The records of a group are sorted by ``(lower, upper)`` and the groups
    by their sorted records, so that the data, the fits and the simulation
    do not depend on the order in which the groups or records were given.

    Args:
        groups: One sequence of records per group.
        grid: The check grid.

    Returns:
        The groups as tuples in canonical order.

    Raises:
        ValueError: If there is no group, a group is empty, an entry is not an
            interval record, a record is an exact time, or a bound is neither
            ``0`` nor a check (lower) or neither a check nor infinite (upper),
            or a finite interval is not one cell of the grid (its lower bound
            is not the grid predecessor of its upper bound).

    References:
        [EQ-MEAS-TRC-142]. No mathematical equation is evaluated.

    """
    if not groups:
        raise ValueError("at least one group is required")
    allowed = set(grid)
    previous = {c: p for c, p in zip(grid, (0.0, *grid), strict=False)}
    out: list[_Group] = []
    for index, group in enumerate(groups):
        if not group:
            raise ValueError(f"group {index} is empty")
        for rec in group:
            if not isinstance(rec, IntervalOotRecord):
                raise ValueError("every record must be an IntervalOotRecord")
            if rec.lower == rec.upper:
                raise ValueError("an exactly known time is not supported")
            if rec.lower != 0.0 and rec.lower not in allowed:
                raise ValueError(f"lower bound {rec.lower} is not on the check grid")
            if not math.isinf(rec.upper) and rec.upper not in allowed:
                raise ValueError(f"upper bound {rec.upper} is not on the check grid")
            if not math.isinf(rec.upper) and rec.lower != previous[rec.upper]:
                raise ValueError(
                    f"the interval ({rec.lower}, {rec.upper}] spans several "
                    "checks: only one cell (c_(k-1), c_k] of the grid is supported"
                )
        out.append(tuple(sorted(group, key=lambda r: (r.lower, r.upper))))
    out.sort(key=lambda g: tuple((r.lower, r.upper) for r in g))
    return out


# ------------------------------------------------------- the simulator


@_equation("EQ-MEAS-TRC-142")
@_scientific_method(
    "uncertis.draw_frailty", operation="measurement.traceability.frailty_simulation"
)
def draw_frailty(rng: random.Random, law: str, theta: float) -> float:
    """Draw a frailty of mean one and variance ``theta``.

    The gamma law is ``Gamma(1 / theta, theta)``. The inverse Gaussian law
    uses a transformation with two roots, derived here (see the module
    docstring): with ``nu`` the square of a standard normal, ``x2 = 1 + theta
    nu / 2 + sqrt(theta^2 nu^2 + 4 theta nu) / 2``, ``x1 = 1 / x2``, and
    ``x1`` is taken with probability ``1 / (1 + x1)``, else ``x2``. For
    ``theta = 0`` the frailty is one.

    Args:
        rng: Random source.
        law: ``"gamma"`` or ``"inverse_gaussian"``.
        theta: Variance in ``[0, 1000]``.

    Returns:
        A positive draw (``1.0`` for ``theta = 0``).

    Raises:
        ValueError: If the law is unknown or ``theta`` is outside ``[0,
            1000]`` or not finite.

    References:
        [EQ-MEAS-TRC-142].

    """
    name = _law(law)
    var = _variance(theta)
    if var == 0.0:
        return 1.0
    if name == "gamma":
        return rng.gammavariate(1.0 / var, var)
    nu = rng.gauss(0.0, 1.0) ** 2
    x2 = 1.0 + var * nu / 2.0 + math.sqrt(var * var * nu * nu + 4.0 * var * nu) / 2.0
    x1 = 1.0 / x2
    return x1 if rng.random() <= 1.0 / (1.0 + x1) else x2


@_equation("EQ-MEAS-TRC-142")
def _simulate_record(
    rng: random.Random,
    z: float,
    eta: float,
    beta: float,
    grid: tuple[float, ...],
    horizon: float,
) -> IntervalOotRecord:
    """Draw one interval record of an instrument with frailty ``z``.

    Args:
        rng: Random source.
        z: The frailty of the group (positive).
        eta: Conditional scale.
        beta: Conditional shape.
        grid: The check grid.
        horizon: Last check made on this record (a check of the grid).

    Returns:
        The interval of the grid that contains the crossing time, or
        ``(horizon, inf)`` when the crossing is after the horizon.

    References:
        [EQ-MEAS-TRC-142].

    """
    e = -math.log(1.0 - rng.random())
    # T = eta (E / Z)^(1 / beta); only its position on the grid matters, so a
    # value that overflows is a time beyond every check
    try:
        time = eta * (e / z) ** (1.0 / beta)
    except (OverflowError, ZeroDivisionError):
        time = math.inf
    prev = 0.0
    for c in grid:
        if c > horizon:
            break
        if time <= c:
            return IntervalOotRecord(prev, c)
        prev = c
    return IntervalOotRecord(prev, math.inf)


@_equation("EQ-MEAS-TRC-142")
@_scientific_method(
    "uncertis.simulate_frailty_groups",
    operation="stats.simulation.frailty_interval_records",
)
def simulate_frailty_groups(
    rng: random.Random,
    template: Sequence[Sequence[IntervalOotRecord]],
    checks: Sequence[float],
    law: str,
    eta: float,
    beta: float,
    theta: float,
) -> list[list[IntervalOotRecord]]:
    """Simulate interval records with the structure of a template.

    Every group of the template gets one frailty of the given law and each of
    its records one crossing time given that frailty; the time is turned into
    the interval of the check grid that contains it. A template record that is
    right censored at ``c`` (``upper = inf``) is simulated with the horizon
    ``c``, every other record with the last check, so groups, sizes and
    censoring are those of the template. The random numbers are drawn in the
    canonical order of the groups (see the module docstring).

    Args:
        rng: Random source.
        template: The groups whose structure is copied.
        checks: Strictly increasing positive check times.
        law: ``"gamma"`` or ``"inverse_gaussian"``.
        eta: Conditional Weibull scale, positive.
        beta: Conditional shape, positive.
        theta: Frailty variance in ``[0, 1000]``.

    Returns:
        New groups of interval records on the grid.

    Raises:
        ValueError: If an argument is invalid (see the checks above), a value
            is NaN or infinite, or a template bound is off the grid.

    References:
        [EQ-MEAS-TRC-142].

    """
    grid = _checks(checks)
    name = _law(law)
    scale = _positive_finite(eta, "eta")
    shape = _positive_finite(beta, "beta")
    var = _variance(theta)
    groups = _canonical(template, grid)
    out: list[list[IntervalOotRecord]] = []
    for group in groups:
        z = draw_frailty(rng, name, var)
        out.append(
            [
                _simulate_record(
                    rng,
                    z,
                    scale,
                    shape,
                    grid,
                    rec.lower if math.isinf(rec.upper) else grid[-1],
                )
                for rec in group
            ]
        )
    return out


# --------------------------------------------------------- the p-value


@_equation("EQ-MEAS-TRC-141")
@_scientific_method(
    "uncertis.bootstrap_p_value", operation="stats.inference.bootstrap_significance"
)
def bootstrap_p_value(
    observed: float, replicates: Sequence[float], n_failed: int = 0
) -> float:
    """Return the bootstrap p-value ``(1 + #{D_b >= D}) / (B + 1)``.

    The ``n_failed`` replicates whose refit failed enter as exceedances, so
    ``B = len(replicates) + n_failed`` and the value is ``(1 + n_exceed +
    n_failed) / (B + 1)``. A replicate equal to the observed statistic counts
    as an exceedance.

    Args:
        observed: The observed statistic.
        replicates: The finite statistics of the replicates that succeeded.
        n_failed: Number of replicates that failed, non-negative.

    Returns:
        A number in ``[1 / (B + 1), 1]``.

    Raises:
        ValueError: If a value is NaN or infinite, ``n_failed`` is not a
            non-negative integer, or there is no replicate at all.

    References:
        [EQ-MEAS-TRC-141].

    """
    d = require_finite_real(observed, name="observed")
    values = [require_finite_real(v, name="replicate") for v in replicates]
    failed = _count(n_failed, "n_failed", 0, _MAX_BOOTSTRAP)
    total = len(values) + failed
    if total == 0:
        raise ValueError("at least one replicate is required")
    exceed = sum(1 for v in values if v >= d)
    return (1.0 + exceed + failed) / (total + 1.0)


@dataclass(frozen=True)
class FrailtyLawDirection:
    """One direction of the test: the null is one of the two laws.

    Args:
        null_law: The law that is the null (``"gamma"`` or
            ``"inverse_gaussian"``); the other law is the alternative.
        statistic: Observed ``l_alternative - l_null``: ``D`` for the gamma
            null and ``-D`` for the inverse Gaussian null.
        p_value: ``(1 + n_exceed + n_failed) / (B + 1)``.
        p_value_excluding_failed: ``(1 + n_exceed) / (n_ok + 1)``, the value
            with the failed replicates dropped (not the reported p-value; it
            is ``1`` when every replicate failed).
        n_boot: ``B``, the number of bootstrap data sets.
        n_failed: Replicates whose refit failed.
        n_exceed: Successful replicates with a statistic at least the
            observed one.
        null_eta: Scale of the fitted null model that generated the data.
        null_beta: Shape of the fitted null model.
        null_theta: Variance of the fitted null model (``0`` at its
            boundary).
        null_converged: Whether the null fit reported convergence.
        replicates: Statistics of the successful replicates, in order.
        min_p_from_failures: ``(1 + n_failed) / (B + 1)``, the smallest
            p-value the failed replicates allow; above the level no
            rejection is possible whatever the data.
        computed: ``False`` when a fit to the observed records did not report
            convergence; nothing was simulated, the p-values are NaN and the
            counts zero.

    References:
        [EQ-MEAS-TRC-140]. No mathematical equation is evaluated.

    """

    null_law: str
    statistic: float
    p_value: float
    p_value_excluding_failed: float
    n_boot: int
    n_failed: int
    n_exceed: int
    null_eta: float
    null_beta: float
    null_theta: float
    null_converged: bool
    replicates: tuple[float, ...]
    min_p_from_failures: float
    computed: bool


@dataclass(frozen=True)
class FrailtyLawTest:
    """The two directions of the bootstrap test between the frailty laws.

    Args:
        loglik_gamma: Maximized log-likelihood of the gamma fit.
        loglik_inverse_gaussian: The same for the inverse Gaussian fit.
        difference: ``D = loglik_inverse_gaussian - loglik_gamma``.
        gamma_null: The test of the null "the frailty is gamma".
        inverse_gaussian_null: The test of the null "the frailty is inverse
            Gaussian".
        gamma_fit: The gamma fit to the observed records.
        inverse_gaussian_fit: The inverse Gaussian fit.
        n_groups: Number of groups.
        n_records: Number of records.
        notes: Plain statements a user should read.

    References:
        [EQ-MEAS-TRC-140]. No mathematical equation is evaluated.

    """

    loglik_gamma: float
    loglik_inverse_gaussian: float
    difference: float
    gamma_null: FrailtyLawDirection
    inverse_gaussian_null: FrailtyLawDirection
    gamma_fit: FrailtyWeibullFit
    inverse_gaussian_fit: InverseGaussianFrailtyFit
    n_groups: int
    n_records: int
    notes: tuple[str, ...]

    @_equation("EQ-MEAS-TRC-140")
    def outcome(self, alpha: float = 0.1) -> str:
        """Return which of the two nulls are rejected at a level.

        Args:
            alpha: Level in ``(0, 1)``; a null is rejected when its p-value
                is at most ``alpha``.

        Returns:
            ``"not computed for at least one null"`` when a direction was not
            computed, else one of ``"both rejected"``, ``"only the gamma null
            rejected"``,
            ``"only the inverse Gaussian null rejected"`` and ``"neither
            rejected"``.

        Raises:
            ValueError: If ``alpha`` is not in ``(0, 1)``.

        References:
            [EQ-MEAS-TRC-140]. No mathematical equation is evaluated.

        """
        a = require_finite_real(alpha, name="alpha")
        if not 0.0 < a < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if not (self.gamma_null.computed and self.inverse_gaussian_null.computed):
            return "not computed for at least one null"
        g = self.gamma_null.p_value <= a
        i = self.inverse_gaussian_null.p_value <= a
        if g and i:
            return "both rejected"
        if g:
            return "only the gamma null rejected"
        if i:
            return "only the inverse Gaussian null rejected"
        return "neither rejected"


# ------------------------------------------------------- the bootstrap


@_equation("EQ-MEAS-TRC-141")
def _fit_pair(
    groups: Sequence[Sequence[IntervalOotRecord]],
) -> tuple[FrailtyWeibullFit, InverseGaussianFrailtyFit] | None:
    """Fit both laws and return ``None`` when the refit fails.

    A failure is an error of either fit, a non-finite log-likelihood, or a
    fit that reports ``converged = False``.

    Args:
        groups: The data of a replicate.

    Returns:
        The two fits, or ``None``.

    References:
        [EQ-MEAS-TRC-141].

    """
    try:
        gamma = fit_frailty_weibull(groups)
        ig = fit_inverse_gaussian_frailty(groups)
    except (ValueError, ArithmeticError):
        return None
    if not (math.isfinite(gamma.loglik) and math.isfinite(ig.loglik)):
        return None
    if not (gamma.converged and ig.converged):
        return None
    return gamma, ig


@_equation("EQ-MEAS-TRC-140")
@_equation("EQ-MEAS-TRC-141")
def _direction(
    null_law: str,
    groups: list[_Group],
    grid: tuple[float, ...],
    observed: float,
    eta: float,
    beta: float,
    theta: float,
    null_converged: bool,
    n_boot: int,
    seed: int,
) -> FrailtyLawDirection:
    """Run the bootstrap of one direction.

    Args:
        null_law: The null law.
        groups: The canonical data (the template).
        grid: The check grid.
        observed: The observed statistic ``l_alternative - l_null``.
        eta: Scale of the fitted null model.
        beta: Shape of the fitted null model.
        theta: Variance of the fitted null model.
        null_converged: Whether the null fit converged.
        n_boot: Number of replicates.
        seed: Seed of the direction.

    Returns:
        The direction with its p-value.

    References:
        [EQ-MEAS-TRC-140], [EQ-MEAS-TRC-141].

    """
    master = random.Random(f"{seed}:{null_law}")
    values: list[float] = []
    failed = 0
    for _ in range(n_boot):
        rng = random.Random(master.getrandbits(64))
        data = simulate_frailty_groups(rng, groups, grid, null_law, eta, beta, theta)
        pair = _fit_pair(data)
        if pair is None:
            failed += 1
            continue
        gamma, ig = pair
        values.append(
            ig.loglik - gamma.loglik
            if null_law == "gamma"
            else gamma.loglik - ig.loglik
        )
    exceed = sum(1 for v in values if v >= observed)
    return FrailtyLawDirection(
        null_law=null_law,
        statistic=observed,
        p_value=bootstrap_p_value(observed, values, failed),
        p_value_excluding_failed=(1.0 + exceed) / (len(values) + 1.0),
        n_boot=n_boot,
        n_failed=failed,
        n_exceed=exceed,
        null_eta=eta,
        null_beta=beta,
        null_theta=theta,
        null_converged=null_converged,
        replicates=tuple(values),
        min_p_from_failures=(1.0 + failed) / (n_boot + 1.0),
        computed=True,
    )


@_equation("EQ-MEAS-TRC-141")
def _not_computed(
    null_law: str,
    observed: float,
    eta: float,
    beta: float,
    theta: float,
    converged: bool,
    n_boot: int,
) -> FrailtyLawDirection:
    """Return a direction that was not simulated.

    Args:
        null_law: The null law.
        observed: The observed statistic.
        eta: Scale of the fit.
        beta: Shape of the fit.
        theta: Variance of the fit.
        converged: Whether that fit reported convergence.
        n_boot: The bootstrap size that was asked for.

    Returns:
        A direction with NaN p-values, no replicate and ``computed = False``.

    References:
        [EQ-MEAS-TRC-141]. No mathematical equation is evaluated.

    """
    return FrailtyLawDirection(
        null_law=null_law,
        statistic=observed,
        p_value=math.nan,
        p_value_excluding_failed=math.nan,
        n_boot=n_boot,
        n_failed=0,
        n_exceed=0,
        null_eta=eta,
        null_beta=beta,
        null_theta=theta,
        null_converged=converged,
        replicates=(),
        min_p_from_failures=math.nan,
        computed=False,
    )


@_equation("EQ-MEAS-TRC-140")
@_equation("EQ-MEAS-TRC-141")
@_scientific_method(
    "uncertis.frailty_law_bootstrap_test",
    operation="stats.inference.frailty_law_bootstrap_comparison",
)
def frailty_law_bootstrap_test(
    groups: Sequence[Sequence[IntervalOotRecord]],
    checks: Sequence[float],
    *,
    n_boot: int = 99,
    seed: int = 0,
) -> FrailtyLawTest:
    """Test the gamma against the inverse Gaussian frailty by a bootstrap.

    Both laws are fitted to the records. In each of two directions the fitted
    null model simulates ``n_boot`` data sets with the groups, the check grid
    and the censoring of the data (:func:`simulate_frailty_groups`), both laws
    are refitted to each, and the p-value is ``(1 + #{D_b >= D}) / (B + 1)``
    for the statistic ``D = l_alternative - l_null`` (so ``D = l_IG -
    l_gamma`` for the gamma null and ``l_gamma - l_IG`` for the inverse
    Gaussian null). A refit that fails counts as an exceedance (see the
    module docstring). If a fit to the observed records does not report
    convergence, no direction is computed (``computed = False``, NaN
    p-values) and a note names the cause. The result does not depend on the
    order of the groups or of the records within a group; the same seed gives
    the same result.

    Args:
        groups: One sequence of interval records per group. Every bound is
            ``0`` or a check (lower) and a check or infinite (upper); a
            finite interval must be one cell of the grid and exact times are
            not supported.
        checks: Strictly increasing positive check times common to all
            records.
        n_boot: Number of bootstrap data sets of each direction, at least 19
            and at most 100000.
        seed: Integer seed; the two directions use independent streams.

    Returns:
        The test with both directions, the two fits and notes.

    Raises:
        ValueError: If an argument is invalid, a value is NaN or infinite,
            the groups are empty or off the grid, or a fit to the observed
            records fails.

    References:
        [EQ-MEAS-TRC-140], [EQ-MEAS-TRC-141].

    """
    grid = _checks(checks)
    boot = _count(n_boot, "n_boot", _MIN_BOOTSTRAP, _MAX_BOOTSTRAP)
    seed_value = _count(seed, "seed", -(2**62), 2**62)
    data = _canonical(groups, grid)
    gamma = fit_frailty_weibull(data)
    ig = fit_inverse_gaussian_frailty(data)
    diff = ig.loglik - gamma.loglik
    usable = gamma.converged and ig.converged
    gamma_null = (
        _direction(
            "gamma",
            data,
            grid,
            diff,
            gamma.eta,
            gamma.beta,
            gamma.theta,
            gamma.converged,
            boot,
            seed_value,
        )
        if usable
        else _not_computed(
            "gamma", diff, gamma.eta, gamma.beta, gamma.theta, gamma.converged, boot
        )
    )
    ig_null = (
        _direction(
            "inverse_gaussian",
            data,
            grid,
            -diff,
            ig.eta,
            ig.beta,
            ig.theta,
            ig.converged,
            boot,
            seed_value,
        )
        if usable
        else _not_computed(
            "inverse_gaussian", -diff, ig.eta, ig.beta, ig.theta, ig.converged, boot
        )
    )
    notes = [
        "the two tests are separate: both can reject, both can fail to reject, "
        "or one can reject; a null that is not rejected is not shown to be true"
    ]
    if not usable:
        notes.append(
            "no direction was computed: a fit to the observed records did not "
            "report convergence, so the statistic, and the null model of that "
            "law, may not be those of a maximum"
        )
        for name, fit in (("gamma", gamma), ("inverse_gaussian", ig)):
            if fit.converged:
                continue
            if fit.theta >= 0.99 * _THETA_MAX:
                notes.append(
                    f"the {name} fit is at the upper edge 1e3 of the search "
                    "range: simulating from that edge point would not be a "
                    "bootstrap of a fitted model"
                )
            else:
                notes.append(
                    f"the {name} fit did not report convergence and may not "
                    "be a maximum"
                )
    for direction in (gamma_null, ig_null):
        if not direction.computed:
            continue
        if direction.n_failed:
            notes.append(
                f"{direction.n_failed} of {direction.n_boot} replicates of the "
                f"{direction.null_law} null failed (an error, a non-finite "
                "log-likelihood or a fit without convergence, in the study "
                "mostly an inverse Gaussian fit at the edge theta = 1e3) and "
                "are counted as exceedances"
            )
        if direction.min_p_from_failures > 0.1:
            notes.append(
                f"the failures of the {direction.null_law} null allow no "
                f"p-value below {direction.min_p_from_failures:.3f}: no "
                "rejection at the level 0.1 is possible whatever the data"
            )
        if direction.null_theta == 0.0:
            notes.append(
                f"the {direction.null_law} fit is at the boundary theta = 0: the "
                "simulated data have no frailty"
            )
    return FrailtyLawTest(
        loglik_gamma=gamma.loglik,
        loglik_inverse_gaussian=ig.loglik,
        difference=diff,
        gamma_null=gamma_null,
        inverse_gaussian_null=ig_null,
        gamma_fit=gamma,
        inverse_gaussian_fit=ig,
        n_groups=len(data),
        n_records=sum(len(g) for g in data),
        notes=tuple(notes),
    )


# ------------------------------------------------------- the level study


@dataclass(frozen=True)
class FrailtyLawStudy:
    """Rejection rates of the bootstrap test on data from one law.

    Args:
        truth_law: The law that generated the data.
        n_data: Data sets requested.
        n_used: Data sets whose fits to the observed records did not raise.
            Only a fit that raises leaves a data set out (counted in
            ``n_observed_failed``); a fit without convergence keeps it in,
            with the directions concerned not computed and counted as not
            rejected, which lowers both the size and the power estimates.
        n_boot: Bootstrap size of each test.
        alpha: Level.
        rate_gamma_null: Fraction of used data sets in which the gamma null
            was rejected (``p <= alpha``).
        rate_inverse_gaussian_null: The same for the inverse Gaussian null.
        rate_both: Fraction in which both were rejected.
        mcse_gamma_null: Plug-in Monte Carlo standard error
            ``sqrt(r (1 - r) / n_used)`` of ``rate_gamma_null``.
        mcse_inverse_gaussian_null: The same for the other direction.
        mcse_nominal: ``sqrt(alpha (1 - alpha) / n_used)``, the scale of the
            error of a rate that equals the level (the plug-in value is zero
            when a rate is 0 or 1 and understates the scale there).
        mean_p_gamma_null: Mean p-value of the gamma null over the data sets
            where it was computed (NaN if none).
        mean_p_inverse_gaussian_null: The same for the other null.
        n_observed_failed: Data sets whose observed fit failed.
        n_failed_replicates: Replicates that failed, summed over both
            directions and all used data sets.
        n_replicates: Replicates actually run, summed over the directions that
            were computed (the denominator of the failure share).
        n_not_computed: Directions, summed over the used data sets, that were
            not computed because a fit to the observed records did not
            converge; they count as not rejected in the rates.

    References:
        [EQ-MEAS-TRC-143]. No mathematical equation is evaluated.

    """

    truth_law: str
    n_data: int
    n_used: int
    n_boot: int
    alpha: float
    rate_gamma_null: float
    rate_inverse_gaussian_null: float
    rate_both: float
    mcse_gamma_null: float
    mcse_inverse_gaussian_null: float
    mcse_nominal: float
    mean_p_gamma_null: float
    mean_p_inverse_gaussian_null: float
    n_observed_failed: int
    n_failed_replicates: int
    n_replicates: int
    n_not_computed: int


@_equation("EQ-MEAS-TRC-143")
@_scientific_method(
    "uncertis.frailty_law_level_study",
    operation="measurement.traceability.frailty_law_selection_rates",
)
def frailty_law_level_study(
    truth_law: str,
    *,
    n_groups: int,
    group_size: int,
    checks: Sequence[float],
    eta: float,
    beta: float,
    theta: float,
    n_data: int,
    n_boot: int,
    alpha: float = 0.1,
    seed: int = 0,
) -> FrailtyLawStudy:
    """Repeat the bootstrap test on data drawn from one frailty law.

    Each of ``n_data`` data sets has ``n_groups`` groups of ``group_size``
    records observed at every check of the grid, drawn from ``truth_law``
    (:func:`simulate_frailty_groups`); :func:`frailty_law_bootstrap_test` is
    applied with ``n_boot`` replicates per direction. With
    ``truth_law = "gamma"`` the rate of ``rate_gamma_null`` estimates the size
    of the gamma null at ``alpha`` and ``rate_inverse_gaussian_null`` its
    power; for the inverse Gaussian truth the roles are swapped. A data set
    whose fits to the observed records raise is counted and left out; if all
    of them do the study is refused. A data set whose fit does not converge
    stays in, both its directions are not computed and count as not rejected,
    so the rates are lowered (the size and the power alike).

    Args:
        truth_law: ``"gamma"`` or ``"inverse_gaussian"``.
        n_groups: Groups per data set, at least 1.
        group_size: Records per group, at least 1.
        checks: Strictly increasing positive check times.
        eta: True conditional scale.
        beta: True shape.
        theta: True frailty variance in ``[0, 1000]``.
        n_data: Number of data sets, at least 1.
        n_boot: Bootstrap size of each test (at least 19).
        alpha: Level in ``(0, 1)``.
        seed: Integer seed; the data sets and the tests use streams derived
            from it.

    Returns:
        The rates with their Monte Carlo standard errors.

    Raises:
        ValueError: If an argument is invalid or not finite, or every data set
            failed to fit.

    References:
        [EQ-MEAS-TRC-143].

    """
    law = _law(truth_law)
    grid = _checks(checks)
    n_g = _count(n_groups, "n_groups", 1, 10_000)
    size = _count(group_size, "group_size", 1, 16)
    n_d = _count(n_data, "n_data", 1, 1_000_000)
    boot = _count(n_boot, "n_boot", _MIN_BOOTSTRAP, _MAX_BOOTSTRAP)
    seed_value = _count(seed, "seed", -(2**62), 2**62)
    level = require_finite_real(alpha, name="alpha")
    if not 0.0 < level < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    scale = _positive_finite(eta, "eta")
    shape = _positive_finite(beta, "beta")
    var = _variance(theta)
    first = grid[-2] if len(grid) > 1 else 0.0
    template = [[IntervalOotRecord(first, grid[-1])] * size for _ in range(n_g)]
    master = random.Random(f"{seed_value}:study:{law}")
    used = rej_g = rej_i = both = 0
    sum_g = sum_i = 0.0
    n_pg = n_pi = 0
    bad = n_bad_rep = n_rep = 0
    for _ in range(n_d):
        rng = random.Random(master.getrandbits(64))
        test_seed = master.getrandbits(62)
        data = simulate_frailty_groups(rng, template, grid, law, scale, shape, var)
        try:
            result = frailty_law_bootstrap_test(data, grid, n_boot=boot, seed=test_seed)
        except (ValueError, ArithmeticError):
            bad += 1
            continue
        used += 1
        pg = result.gamma_null.p_value
        pi = result.inverse_gaussian_null.p_value
        if result.gamma_null.computed:
            sum_g += pg
            n_pg += 1
        if result.inverse_gaussian_null.computed:
            sum_i += pi
            n_pi += 1
        rej_g += pg <= level
        rej_i += pi <= level
        both += (pg <= level) and (pi <= level)
        n_bad_rep += result.gamma_null.n_failed + result.inverse_gaussian_null.n_failed
        n_rep += boot * (
            int(result.gamma_null.computed) + int(result.inverse_gaussian_null.computed)
        )
    if used == 0:
        raise ValueError(
            f"every one of the {n_d} data sets failed to fit: no rate can be given"
        )
    n = used
    r_g, r_i = rej_g / n, rej_i / n
    return FrailtyLawStudy(
        truth_law=law,
        n_data=n_d,
        n_used=used,
        n_boot=boot,
        alpha=level,
        rate_gamma_null=r_g,
        rate_inverse_gaussian_null=r_i,
        rate_both=both / n,
        mcse_gamma_null=math.sqrt(r_g * (1.0 - r_g) / n),
        mcse_inverse_gaussian_null=math.sqrt(r_i * (1.0 - r_i) / n),
        mcse_nominal=math.sqrt(level * (1.0 - level) / n),
        mean_p_gamma_null=sum_g / n_pg if n_pg else math.nan,
        mean_p_inverse_gaussian_null=sum_i / n_pi if n_pi else math.nan,
        n_observed_failed=bad,
        n_failed_replicates=n_bad_rep,
        n_replicates=n_rep,
        n_not_computed=2 * used - n_pg - n_pi,
    )
