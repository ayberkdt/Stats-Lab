"""Intervals for the components of the destructive layout with operators.

:func:`uncertis.measurement.destructive_operator_study` returns moment
estimators of the operator, batch, interaction and within components. Each is
a linear combination ``theta = sum c_i E(MS_i)`` of expected mean squares of
independent chi-square variables ``nu_i MS_i / E_i``. A Satterthwaite
interval treats the estimate as a scaled chi-square variable whose degrees of
freedom match the first two moments, as in
:func:`uncertis.measurement.satterthwaite_interval` [EQ-MEAS-MSA-030],
applied here with the coefficients of this layout [EQ-MEAS-MSA-052].
For a single mean square it is the exact chi-square interval; for a sum
with non-negative coefficients it is the classical approximation; for a difference, the
operator, batch and interaction components, it is approximate and is
reported with a conservative upper limit when the estimate is not positive.
Where all coefficients are non-negative the modified large-sample interval of
:func:`uncertis.measurement.mls_interval` is returned beside it
[EQ-MEAS-MSA-052]; seeded coverage is in [EQ-MEAS-MSA-053].

References:
    [EQ-MEAS-MSA-030], [EQ-MEAS-MSA-043], [EQ-MEAS-MSA-052],
    [EQ-MEAS-MSA-053], [REF-SATTERTHWAITE-1946].

"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.quality_control.msa_destructive_operators import (
    DestructiveOperatorStudy,
    destructive_operator_study,
)
from uncertis.measurement.quality_control.msa_intervals import (
    ComponentInterval,
    mls_interval,
)
from uncertis.measurement.quality_control.msa_nested_destructive import (
    satterthwaite_interval,
)

__all__ = [
    "DestructiveIntervalCoverage",
    "DestructiveOperatorIntervals",
    "destructive_operator_intervals",
    "simulate_destructive_interval_coverage",
]

_QUANTITIES = (
    "operator",
    "batch",
    "interaction",
    "within",
    "total",
    "operator_interaction_within",
)


@_equation("EQ-MEAS-MSA-052")
def _level(level: float) -> float:
    """Validate a coverage probability strictly inside ``(0, 1)``.

    Args:
        level: Candidate coverage probability.

    Returns:
        The level as a float.

    Raises:
        ValueError: If it is not strictly between 0 and 1.

    References:
        [EQ-MEAS-MSA-052]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return p


@_equation("EQ-MEAS-MSA-043")
@_equation("EQ-MEAS-MSA-052")
def _coefficients(o: int, b: int, n: int) -> dict[str, dict[str, float]]:
    """Return the coefficients of each quantity in the four mean squares.

    Args:
        o: Operators.
        b: Batches.
        n: Parts per cell.

    Returns:
        For each quantity, the coefficients of ``"O"``, ``"B"``, ``"OB"``
        and ``"W"`` (absent mean squares have coefficient 0).

    Equation:
        [EQ-MEAS-MSA-052].

    References:
        [EQ-MEAS-MSA-043].

    """
    return {
        "operator": {"O": 1.0 / (n * b), "OB": -1.0 / (n * b)},
        "batch": {"B": 1.0 / (n * o), "OB": -1.0 / (n * o)},
        "interaction": {"OB": 1.0 / n, "W": -1.0 / n},
        "within": {"W": 1.0},
        "total": {
            "O": 1.0 / (n * b),
            "B": 1.0 / (n * o),
            "OB": 1.0 / n - 1.0 / (n * b) - 1.0 / (n * o),
            "W": 1.0 - 1.0 / n,
        },
        "operator_interaction_within": {
            "O": 1.0 / (n * b),
            "OB": 1.0 / n - 1.0 / (n * b),
            "W": 1.0 - 1.0 / n,
        },
    }


@dataclass(frozen=True)
class DestructiveOperatorIntervals:
    """Intervals for the components of the destructive layout with operators.

    Attributes:
        study: The ANOVA fit the intervals belong to.
        level: Coverage probability.
        satterthwaite: Satterthwaite interval of ``"operator"``,
            ``"batch"``, ``"interaction"``, ``"within"``, ``"total"`` (the
            variance of a reading) and ``"operator_interaction_within"``
            (the total without the batch component).
        mls: Modified large-sample intervals of the quantities whose
            coefficients are all non-negative: ``"within"``, ``"total"``
            and ``"operator_interaction_within"``.
        coefficients: Coefficient of each mean square in each quantity.
        notes: Which intervals are approximate and which are exact.

    References:
        [EQ-MEAS-MSA-052], [EQ-MEAS-MSA-053].

    """

    study: DestructiveOperatorStudy
    level: float
    satterthwaite: dict[str, ComponentInterval]
    mls: dict[str, ComponentInterval]
    coefficients: dict[str, dict[str, float]]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-052")
@_equation("EQ-MEAS-MSA-053")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. The independent mean-square "
        "approximation used in the destructive operator layout could not be "
        "checked against the original."
    ),
)
@_scientific_method(
    "uncertis.destructive_operator_intervals",
    operation="measurement.gauge.variance_component_intervals",
)
def destructive_operator_intervals(
    study: DestructiveOperatorStudy, *, level: float = 0.95
) -> DestructiveOperatorIntervals:
    """Return intervals for the components of a destructive operator study.

    With ``o`` operators, ``b`` batches and ``n`` parts per cell the
    estimators are ``sigma_O^2 = (MS_O - MS_OB)/(n b)``, ``sigma_B^2 =
    (MS_B - MS_OB)/(n o)``, ``sigma_OB^2 = (MS_OB - MS_W)/n`` and
    ``sigma_w^2 = MS_W``; the variance of a reading is their sum, ``MS_W (1 -
    1/n) + MS_OB (1/n - 1/(n b) - 1/(n o)) + MS_O/(n b) + MS_B/(n o)``, with
    non-negative coefficients (derived here). The within interval is the
    exact chi-square interval.

    Args:
        study: Result of
            :func:`uncertis.measurement.destructive_operator_study`.
        level: Coverage probability in ``(0, 1)``.

    Returns:
        The intervals with their coefficients.

    Raises:
        ValueError: If ``level`` is not in ``(0, 1)``.

    Equation:
        [EQ-MEAS-MSA-052], [EQ-MEAS-MSA-053].

    References:
        [REF-SATTERTHWAITE-1946] (not read for this record).

    """
    p = _level(level)
    coef = _coefficients(study.operators, study.batches, study.parts_per_cell)
    sat: dict[str, ComponentInterval] = {}
    mls: dict[str, ComponentInterval] = {}
    for key in _QUANTITIES:
        names = [k for k, v in coef[key].items() if v != 0.0]
        ms = [study.mean_squares[k] for k in names]
        nu = [float(study.degrees_of_freedom[k]) for k in names]
        cc = [coef[key][k] for k in names]
        sat[key] = satterthwaite_interval(ms, nu, cc, level=p, name=key)
        if all(v >= 0.0 for v in cc):
            mls[key] = mls_interval(ms, nu, cc, level=p, name=key)
    notes = (
        "the within interval is the exact chi-square interval of one mean square",
        "operator, batch and interaction are differences of mean squares: their "
        "Satterthwaite intervals are approximate, and when the estimate is not "
        "positive only a conservative upper limit is given",
        "part and repeatability are not separated by the layout: no interval "
        "for either alone",
    )
    return DestructiveOperatorIntervals(study, p, sat, mls, coef, notes)


@dataclass(frozen=True)
class DestructiveIntervalCoverage:
    """Seeded coverage of the intervals of the destructive layout.

    Attributes:
        truth: True value of each quantity.
        level: Nominal coverage.
        replications: Data sets simulated.
        satterthwaite: Fraction of Satterthwaite intervals that cover.
        mls: Fraction of modified large-sample intervals that cover, for the
            quantities that have one.
        monte_carlo_se: Standard error of a coverage at the nominal level.
        seed: Seed of the generator.

    References:
        [EQ-MEAS-MSA-053].

    """

    truth: dict[str, float]
    level: float
    replications: int
    satterthwaite: dict[str, float]
    mls: dict[str, float]
    monte_carlo_se: float
    seed: int


@_equation("EQ-MEAS-MSA-053")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. No original passage was "
        "verified for the interval method underlying this coverage simulation."
    ),
)
@_scientific_method(
    "uncertis.simulate_destructive_interval_coverage",
    operation="measurement.quality_control.interval_coverage",
)
def simulate_destructive_interval_coverage(
    operators: int,
    batches: int,
    parts: int,
    *,
    operator: float,
    batch: float,
    interaction: float,
    within: float,
    level: float = 0.95,
    replications: int = 400,
    seed: int = 1,
) -> DestructiveIntervalCoverage:
    """Simulate the coverage of the intervals of the destructive layout.

    Args:
        operators: Number of operators ``o``.
        batches: Number of batches ``b``.
        parts: Parts per operator and batch ``n``.
        operator: ``sigma_O^2``.
        batch: ``sigma_B^2``.
        interaction: ``sigma_OB^2``.
        within: ``sigma_w^2``, part plus repeatability.
        level: Nominal coverage.
        replications: Number of simulated data sets.
        seed: Seed of ``random.Random``.

    Returns:
        The covering fractions and the Monte Carlo standard error.

    Raises:
        ValueError: If a variance is negative or the counts are too small.

    Equation:
        [EQ-MEAS-MSA-053].

    References:
        [REF-SATTERTHWAITE-1946] (not read for this record).

    """
    if replications < 2:
        raise ValueError("replications must be at least 2")
    p = _level(level)
    var = [operator, batch, interaction, within]
    if any(v < 0.0 for v in var):
        raise ValueError("variances must be non-negative")
    sd = [math.sqrt(v) for v in var]
    truth = {
        "operator": operator,
        "batch": batch,
        "interaction": interaction,
        "within": within,
        "total": operator + batch + interaction + within,
        "operator_interaction_within": operator + interaction + within,
    }
    rng = random.Random(seed)
    hits_s = dict.fromkeys(_QUANTITIES, 0)
    hits_m = {k: 0 for k in ("within", "total", "operator_interaction_within")}
    for _ in range(replications):
        eo = [rng.gauss(0.0, sd[0]) for _ in range(operators)]
        eb = [rng.gauss(0.0, sd[1]) for _ in range(batches)]
        y = []
        for i in range(operators):
            row = []
            for j in range(batches):
                shared = 5.0 + eo[i] + eb[j] + rng.gauss(0.0, sd[2])
                row.append([shared + rng.gauss(0.0, sd[3]) for _ in range(parts)])
            y.append(row)
        fit = destructive_operator_intervals(destructive_operator_study(y), level=p)
        for k, iv in fit.satterthwaite.items():
            hits_s[k] += iv.lower <= truth[k] <= iv.upper
        for k, iv in fit.mls.items():
            hits_m[k] += iv.lower <= truth[k] <= iv.upper
    se = math.sqrt(p * (1.0 - p) / replications)
    return DestructiveIntervalCoverage(
        truth,
        p,
        replications,
        {k: v / replications for k, v in hits_s.items()},
        {k: v / replications for k, v in hits_m.items()},
        se,
        seed,
    )
