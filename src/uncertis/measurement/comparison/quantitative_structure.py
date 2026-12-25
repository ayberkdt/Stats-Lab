"""Empirical checks of additive conjoint structure on a two-factor table (experimental).

Status: experimental (research direction R-F of the measurement roadmap,
ADR-0163). Every public name in this module is experimental. The checks are
diagnostics: they report evidence about whether an ordinal two-factor table is
compatible with an additive representation ``y_ij ~ phi_i + psi_j`` (and so
with interval-type structure for the two factors), never a proof.

A table has one ordinal response ``y[i][j]`` per pair of a row level ``i`` and a
column level ``j``; only the order of the responses is used. The module counts

- **independence** (single cancellation): the order of two row levels must not
  depend on the column, and likewise for columns; an instance is a pair of rows
  and a pair of columns whose comparisons disagree, either as a strict reversal
  or (with ``ties="strict"``) as a tie against a strict order
  (EQ-MEAS-QS-001);
- **monotonicity** in a declared order of the levels (EQ-MEAS-QS-001);
- **double cancellation**: for distinct rows ``a, b, c`` and distinct columns
  ``p, q, r``, ``y[a][q] >= y[b][p]`` and ``y[b][r] >= y[c][q]`` imply
  ``y[a][r] >= y[c][p]`` (EQ-MEAS-QS-002);
- the **Thomsen condition**, the same statement for equalities
  (EQ-MEAS-QS-003).

Each count comes with the number of instances it was taken over. Because real
tables carry noise, ``assess_additivity`` and ``simulate_additive_violations``
declare a noise model (additive Gaussian noise of known standard deviation on
the response scale, optionally rounded to a step) and report how many
violations noise alone produces from an exactly additive table
(EQ-MEAS-QS-004), by seeded simulation.

What a pass means. A table that passes these finitely many conditions is
consistent with additive structure; it is evidence, not proof, of interval
structure. Conditions of higher order, the solvability and Archimedean
conditions and the uniqueness of the representation cannot be established
from a finite table, and the representation theorems were not read for this
implementation. A fail with noise-sized violation counts is not evidence
against additivity, and a pass at a noise level that is too large is
uninformative.

References:
    [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971] and [REF-LUCE-TUKEY-1964] (cited,
    not read for this implementation), [REF-MICHELL-1997] (abstract only),
    [REF-JCGM-200-2012], [REF-STEVENS-1946].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, permutations
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import seeded_generator
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)

__all__ = [
    "INTERVAL_STRUCTURE_STATEMENT",
    "AdditiveFit",
    "AdditivityAssessment",
    "AxiomCount",
    "ConjointReport",
    "IndependenceReport",
    "MonotonicityReport",
    "NullViolations",
    "additive_fit",
    "conjoint_report",
    "double_cancellation_count",
    "independence_count",
    "monotonicity_count",
    "assess_additivity",
    "simulate_additive_violations",
    "thomsen_count",
]

Table = Sequence[Sequence[float]]
Ties = Literal["weak", "strict"]

INTERVAL_STRUCTURE_STATEMENT = (
    "Passing these axioms on a finite table is evidence, not proof, of "
    "interval structure; failing them at a count that noise alone produces "
    "is not evidence against it."
)
_MAX_LEVELS = 12


@_equation("EQ-MEAS-QS-001")
def _table(table: Table) -> tuple[tuple[float, ...], ...]:
    """Validate a rectangular finite table of at least two by two cells.

    Returns:
        The table as nested tuples of floats.

    Raises:
        ValueError: If the table is ragged, smaller than two by two, larger
            than twelve levels per factor, or has a non-finite entry.

    References:
        [EQ-MEAS-QS-001]. No equation is evaluated.

    """
    rows = tuple(
        tuple(require_finite_real(v, name="table entry") for v in row) for row in table
    )
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError("the table needs at least two rows and two columns")
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("the table must be rectangular")
    if len(rows) > _MAX_LEVELS or len(rows[0]) > _MAX_LEVELS:
        raise ValueError(f"at most {_MAX_LEVELS} levels per factor are supported")
    return rows


@_equation("EQ-MEAS-QS-001")
def _sign(x: float, tol: float) -> int:
    """Return the sign of ``x`` with differences within ``tol`` as ties.

    References:
        [EQ-MEAS-QS-001]. No equation is evaluated.

    """
    if abs(x) <= tol:
        return 0
    return 1 if x > 0.0 else -1


@_equation("EQ-MEAS-QS-003")
def _tolerance(value: float) -> float:
    """Validate a non-negative equality tolerance.

    References:
        [EQ-MEAS-QS-003]. No equation is evaluated.

    """
    tol = require_finite_real(value, name="tolerance")
    if tol < 0.0:
        raise ValueError("tolerance must not be negative")
    return tol


# ---------------------------------------------------------------------------
# Independence and monotonicity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndependenceReport:
    """Counts of independence (single cancellation) violations.

    Status: experimental (ADR-0163).

    Args:
        row_reversals: Row pairs and column pairs where the row order is
            strictly reversed between the two columns.
        row_tie_mismatches: Instances where the rows tie in one column and
            are strictly ordered in the other.
        column_reversals: The same for the order of the columns across rows.
        column_tie_mismatches: The same for column ties.
        n_instances: Number of instances per factor, ``C(m,2) C(n,2)``.

    Equation:
        [EQ-MEAS-QS-001].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """

    row_reversals: int
    row_tie_mismatches: int
    column_reversals: int
    column_tie_mismatches: int
    n_instances: int

    @property
    @_equation("EQ-MEAS-QS-001")
    def reversals(self) -> int:
        """Return the strict reversals over both factors.

        References:
            [EQ-MEAS-QS-001]. Sum of two counts.

        """
        return self.row_reversals + self.column_reversals


@_equation("EQ-MEAS-QS-001")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.independence_count",
    operation="measurement.comparison.additivity_violation_count",
)
def independence_count(table: Table, *, tolerance: float = 0.0) -> IndependenceReport:
    """Count the violations of independence of the two factors.

    Status: experimental (ADR-0163).

    For rows ``a < b`` and columns ``p < q`` the row comparison is
    ``sign(y[a][p] - y[b][p])`` in column ``p`` and ``sign(y[a][q] - y[b][q])``
    in column ``q``; opposite strict signs are a reversal, and a zero against
    a nonzero sign is a tie mismatch. The column factor is treated alike.

    Args:
        table: Ordinal responses, rows by columns.
        tolerance: Differences up to this size are ties.

    Returns:
        The counts of reversals and tie mismatches per factor.

    Raises:
        ValueError: If the table or tolerance is invalid.

    Equation:
        [EQ-MEAS-QS-001].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """
    y = _table(table)
    tol = _tolerance(tolerance)
    m, n = len(y), len(y[0])
    counts = {"rr": 0, "rt": 0, "cr": 0, "ct": 0}
    for a, b in combinations(range(m), 2):
        for p, q in combinations(range(n), 2):
            sp = _sign(y[a][p] - y[b][p], tol)
            sq = _sign(y[a][q] - y[b][q], tol)
            if sp * sq == -1:
                counts["rr"] += 1
            elif sp != sq and (sp == 0 or sq == 0):
                counts["rt"] += 1
            tp = _sign(y[a][p] - y[a][q], tol)
            tq = _sign(y[b][p] - y[b][q], tol)
            if tp * tq == -1:
                counts["cr"] += 1
            elif tp != tq and (tp == 0 or tq == 0):
                counts["ct"] += 1
    pairs = math.comb(m, 2) * math.comb(n, 2)
    return IndependenceReport(
        row_reversals=counts["rr"],
        row_tie_mismatches=counts["rt"],
        column_reversals=counts["cr"],
        column_tie_mismatches=counts["ct"],
        n_instances=pairs,
    )


@dataclass(frozen=True)
class MonotonicityReport:
    """Counts of violations of monotonicity in the declared level order.

    Status: experimental (ADR-0163).

    Args:
        direction: ``"increasing"`` or ``"decreasing"``.
        row_violations: Pairs of rows ``i < k`` in one column with the
            response moving against the direction.
        column_violations: The same for pairs of columns within one row.
        row_instances: ``C(m,2) n`` pairs checked along the rows.
        column_instances: ``m C(n,2)`` pairs checked along the columns.

    Equation:
        [EQ-MEAS-QS-001].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """

    direction: str
    row_violations: int
    column_violations: int
    row_instances: int
    column_instances: int


@_equation("EQ-MEAS-QS-001")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.monotonicity_count",
    operation="measurement.comparison.monotonicity_violation_count",
)
def monotonicity_count(
    table: Table,
    *,
    direction: Literal["increasing", "decreasing"] = "increasing",
    tolerance: float = 0.0,
) -> MonotonicityReport:
    """Count the violations of monotonicity in the order the levels are given.

    Status: experimental (ADR-0163).

    A violation is a pair of levels ``i < k`` of one factor, in one level of
    the other, whose responses move strictly against ``direction``.

    Args:
        table: Ordinal responses, rows by columns, levels in their declared
            order.
        direction: Expected direction of the response along both factors.
        tolerance: Differences up to this size are ties.

    Returns:
        The violation counts and the number of pairs checked.

    Raises:
        ValueError: If the table, direction or tolerance is invalid.

    Equation:
        [EQ-MEAS-QS-001].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """
    if direction not in ("increasing", "decreasing"):
        raise ValueError("direction must be 'increasing' or 'decreasing'")
    y = _table(table)
    tol = _tolerance(tolerance)
    m, n = len(y), len(y[0])
    bad = -1 if direction == "increasing" else 1
    rows = sum(
        _sign(y[k][j] - y[i][j], tol) == bad
        for i, k in combinations(range(m), 2)
        for j in range(n)
    )
    cols = sum(
        _sign(y[i][q] - y[i][p], tol) == bad
        for i in range(m)
        for p, q in combinations(range(n), 2)
    )
    return MonotonicityReport(
        direction=direction,
        row_violations=rows,
        column_violations=cols,
        row_instances=math.comb(m, 2) * n,
        column_instances=m * math.comb(n, 2),
    )


# ---------------------------------------------------------------------------
# Double cancellation and the Thomsen condition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxiomCount:
    """Counts of one cancellation axiom over all distinct level triples.

    Status: experimental (ADR-0163).

    Args:
        n_instances: Ordered triples of distinct rows times ordered triples of
            distinct columns.
        n_applicable: Instances whose two premises hold.
        n_violations: Applicable instances whose conclusion fails.
        violations: Up to ``max_listed`` violating instances as
            ``((a, b, c), (p, q, r))``.

    Equation:
        [EQ-MEAS-QS-002], [EQ-MEAS-QS-003].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """

    n_instances: int
    n_applicable: int
    n_violations: int
    violations: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]


@_equation("EQ-MEAS-QS-002")
@_equation("EQ-MEAS-QS-003")
def _cancellation(
    table: Table, *, equality: bool, tolerance: float, max_listed: int
) -> AxiomCount:
    """Count violations of double cancellation or of the Thomsen condition.

    Raises:
        ValueError: If the table has fewer than three levels per factor or an
            argument is invalid.

    References:
        [EQ-MEAS-QS-002], [EQ-MEAS-QS-003]. Exhaustive enumeration.

    """
    y = _table(table)
    tol = _tolerance(tolerance)
    listed = require_non_negative_integer(max_listed, name="max_listed")
    m, n = len(y), len(y[0])
    if m < 3 or n < 3:
        raise ValueError("cancellation conditions need three levels per factor")

    def holds(left: float, right: float) -> bool:
        """Return whether ``left`` equals or weakly exceeds ``right``.

        References:
            [EQ-MEAS-QS-002]. A comparison with the tolerance as tie width.

        """
        if equality:
            return abs(left - right) <= tol
        return left - right >= -tol

    applicable = 0
    violations: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    count = 0
    for rows in permutations(range(m), 3):
        a, b, c = rows
        for cols in permutations(range(n), 3):
            p, q, r = cols
            if holds(y[a][q], y[b][p]) and holds(y[b][r], y[c][q]):
                applicable += 1
                if not holds(y[a][r], y[c][p]):
                    count += 1
                    if len(violations) < listed:
                        violations.append((rows, cols))
    total = (m * (m - 1) * (m - 2)) * (n * (n - 1) * (n - 2))
    return AxiomCount(
        n_instances=total,
        n_applicable=applicable,
        n_violations=count,
        violations=tuple(violations),
    )


@_equation("EQ-MEAS-QS-002")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.double_cancellation_count",
    operation="measurement.comparison.cancellation_violation_count",
)
def double_cancellation_count(
    table: Table, *, tolerance: float = 0.0, max_listed: int = 20
) -> AxiomCount:
    """Count the violations of double cancellation.

    Status: experimental (ADR-0163).

    For ordered triples of distinct rows ``(a, b, c)`` and distinct columns
    ``(p, q, r)``: ``y[a][q] >= y[b][p]`` and ``y[b][r] >= y[c][q]`` must
    imply ``y[a][r] >= y[c][p]``. The enumeration is exhaustive, ``O(m^3 n^3)``.

    Args:
        table: Ordinal responses, at least three rows and three columns.
        tolerance: Differences up to this size are ties.
        max_listed: How many violating instances to list.

    Returns:
        Instances, applicable instances, violations and a list of them.

    Raises:
        ValueError: If the table is too small or an argument is invalid.

    Equation:
        [EQ-MEAS-QS-002].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """
    return _cancellation(
        table, equality=False, tolerance=tolerance, max_listed=max_listed
    )


@_equation("EQ-MEAS-QS-003")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.thomsen_count",
    operation="measurement.comparison.cancellation_violation_count",
)
def thomsen_count(
    table: Table, *, tolerance: float = 0.0, max_listed: int = 20
) -> AxiomCount:
    """Count the violations of the Thomsen condition.

    Status: experimental (ADR-0163).

    For ordered triples of distinct rows ``(a, b, c)`` and distinct columns
    ``(p, q, r)``: ``y[a][q] = y[b][p]`` and ``y[b][r] = y[c][q]`` must imply
    ``y[a][r] = y[c][p]``. It has applicable instances only where the table
    has ties, so a table of distinct values passes it vacuously.

    Args:
        table: Ordinal responses, at least three rows and three columns.
        tolerance: Differences up to this size are ties.
        max_listed: How many violating instances to list.

    Returns:
        Instances, applicable instances, violations and a list of them.

    Raises:
        ValueError: If the table is too small or an argument is invalid.

    Equation:
        [EQ-MEAS-QS-003].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """
    return _cancellation(
        table, equality=True, tolerance=tolerance, max_listed=max_listed
    )


@dataclass(frozen=True)
class ConjointReport:
    """All checks of one table, with the standing caveat.

    Status: experimental (ADR-0163).

    Args:
        shape: ``(rows, columns)``.
        independence: Independence counts.
        monotonicity: Monotonicity counts in the declared order.
        double_cancellation: Double-cancellation counts, or ``None`` for a
            table with fewer than three levels per factor.
        thomsen: Thomsen counts, or ``None`` likewise.
        statement: :data:`INTERVAL_STRUCTURE_STATEMENT`.

    Equation:
        [EQ-MEAS-QS-001], [EQ-MEAS-QS-002], [EQ-MEAS-QS-003].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """

    shape: tuple[int, int]
    independence: IndependenceReport
    monotonicity: MonotonicityReport
    double_cancellation: AxiomCount | None
    thomsen: AxiomCount | None
    statement: str


@_equation("EQ-MEAS-QS-001")
@_equation("EQ-MEAS-QS-002")
@_equation("EQ-MEAS-QS-003")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.conjoint_report",
    operation="measurement.comparison.conjoint_cancellation_checks",
)
def conjoint_report(
    table: Table,
    *,
    direction: Literal["increasing", "decreasing"] = "increasing",
    tolerance: float = 0.0,
) -> ConjointReport:
    """Run every check on one table.

    Status: experimental (ADR-0163).

    Args:
        table: Ordinal responses, rows by columns, levels in declared order.
        direction: Expected monotone direction.
        tolerance: Differences up to this size are ties.

    Returns:
        The counts of all checks and the evidence statement.

    Raises:
        ValueError: If the table or an argument is invalid.

    Equation:
        [EQ-MEAS-QS-001], [EQ-MEAS-QS-002], [EQ-MEAS-QS-003].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """
    y = _table(table)
    big = len(y) >= 3 and len(y[0]) >= 3
    return ConjointReport(
        shape=(len(y), len(y[0])),
        independence=independence_count(y, tolerance=tolerance),
        monotonicity=monotonicity_count(y, direction=direction, tolerance=tolerance),
        double_cancellation=double_cancellation_count(y, tolerance=tolerance)
        if big
        else None,
        thomsen=thomsen_count(y, tolerance=tolerance) if big else None,
        statement=INTERVAL_STRUCTURE_STATEMENT,
    )


# ---------------------------------------------------------------------------
# Noise-only violations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdditiveFit:
    """Least-squares additive fit of a table.

    Status: experimental (ADR-0163).

    Args:
        grand_mean: Mean of all cells.
        row_effects: Row means minus the grand mean.
        column_effects: Column means minus the grand mean.
        fitted: ``grand + row + column`` per cell.
        residual_rms: ``sqrt(SS_res / ((m - 1)(n - 1)))``, comparable with a
            noise standard deviation; it contains any interaction.

    Equation:
        [EQ-MEAS-QS-004].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """

    grand_mean: float
    row_effects: tuple[float, ...]
    column_effects: tuple[float, ...]
    fitted: tuple[tuple[float, ...], ...]
    residual_rms: float


@_equation("EQ-MEAS-QS-004")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.additive_fit", operation="measurement.comparison.additive_model_fit"
)
def additive_fit(table: Table) -> AdditiveFit:
    """Fit ``y_ij = mu + phi_i + psi_j`` by least squares.

    Status: experimental (ADR-0163).

    The responses are treated as numbers on the response scale; this is the
    declared noise model's scale, not a claim that the ordinal responses are
    interval-valued.

    Args:
        table: Responses, rows by columns.

    Returns:
        The effects, fitted table and the residual root mean square.

    Raises:
        ValueError: If the table is invalid.

    Equation:
        [EQ-MEAS-QS-004].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """
    y = _table(table)
    m, n = len(y), len(y[0])
    grand = math.fsum(v for row in y for v in row) / (m * n)
    rows = tuple(math.fsum(row) / n - grand for row in y)
    cols = tuple(math.fsum(y[i][j] for i in range(m)) / m - grand for j in range(n))
    fitted = tuple(tuple(grand + rows[i] + cols[j] for j in range(n)) for i in range(m))
    ss = math.fsum((y[i][j] - fitted[i][j]) ** 2 for i in range(m) for j in range(n))
    return AdditiveFit(
        grand_mean=grand,
        row_effects=rows,
        column_effects=cols,
        fitted=fitted,
        residual_rms=math.sqrt(ss / ((m - 1) * (n - 1))),
    )


@dataclass(frozen=True)
class NullViolations:
    """Violation counts of exactly additive tables observed with noise.

    Status: experimental (ADR-0163).

    Args:
        noise_sd: Declared Gaussian noise standard deviation.
        step: Rounding step of the responses, or ``None``.
        n_replications: Number of simulated tables.
        seed: Seed of the generator.
        reversals: Strict independence reversals (both factors) per table.
        double_cancellation: Double-cancellation violations per table, empty
            when a factor has fewer than three levels.
        mean_reversals: Mean of ``reversals``.
        mcse_reversals: Monte Carlo standard error of that mean.
        mean_double_cancellation: Mean of ``double_cancellation`` (``nan`` if
            empty).
        mcse_double_cancellation: Its Monte Carlo standard error.

    Equation:
        [EQ-MEAS-QS-004].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971].

    """

    noise_sd: float
    step: float | None
    n_replications: int
    seed: int
    reversals: tuple[int, ...]
    double_cancellation: tuple[int, ...]
    mean_reversals: float
    mcse_reversals: float
    mean_double_cancellation: float
    mcse_double_cancellation: float


@_equation("EQ-MEAS-QS-004")
def _mean_mcse(values: Sequence[int]) -> tuple[float, float]:
    """Return the mean of counts and its Monte Carlo standard error.

    References:
        [EQ-MEAS-QS-004]. Sample mean and ``s / sqrt(N)``.

    """
    if not values:
        return math.nan, math.nan
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return mean, math.nan
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var / n)


@_equation("EQ-MEAS-QS-004")
@_source(
    "REF-JCGM-101-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Section 9.2 treats an additive measurement model, not the simulated "
        "table inequality statistic used here."
    ),
)
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.simulate_additive_violations",
    operation="measurement.comparison.noise_violation_null_distribution",
)
def simulate_additive_violations(
    row_effects: Sequence[float],
    column_effects: Sequence[float],
    noise_sd: float,
    *,
    n_replications: int = 500,
    seed: int = 0,
    step: float | None = None,
    ties: Ties = "weak",
) -> NullViolations:
    """Simulate the violations that noise alone produces from an additive table.

    Status: experimental (ADR-0163).

    The declared noise model is ``y_ij = phi_i + psi_j + e_ij`` with
    independent ``e_ij ~ N(0, noise_sd^2)``, optionally rounded to a multiple
    of ``step`` (coarse ordinal categories). Each replicate is counted for
    independence reversals (strict reversals in both factors; with
    ``ties="strict"`` the tie mismatches are added) and for double
    cancellation.

    Args:
        row_effects: Row effects ``phi_i``, at least two.
        column_effects: Column effects ``psi_j``, at least two.
        noise_sd: Positive noise standard deviation.
        n_replications: Number of simulated tables, at least one.
        seed: Seed of the generator.
        step: Rounding step, or ``None`` for continuous responses.
        ties: ``"weak"`` counts strict reversals only, ``"strict"`` adds tie
            mismatches.

    Returns:
        The per-table counts and their means with Monte Carlo standard errors.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-QS-004].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971], [REF-JCGM-101-2008].

    """
    phi = tuple(require_finite_real(v, name="row effect") for v in row_effects)
    psi = tuple(require_finite_real(v, name="column effect") for v in column_effects)
    s = require_finite_real(noise_sd, name="noise_sd")
    if s <= 0.0:
        raise ValueError("noise_sd must be positive")
    reps = require_non_negative_integer(n_replications, name="n_replications")
    if reps < 1:
        raise ValueError("n_replications must be at least one")
    if step is not None and require_finite_real(step, name="step") <= 0.0:
        raise ValueError("step must be positive")
    if ties not in ("weak", "strict"):
        raise ValueError("ties must be 'weak' or 'strict'")
    _table([[a + b for b in psi] for a in phi])
    rng = seeded_generator(seed)
    m, n = len(phi), len(psi)
    big = m >= 3 and n >= 3
    rev: list[int] = []
    dcs: list[int] = []
    for _ in range(reps):
        sample = [
            [phi[i] + psi[j] + rng.gauss(0.0, s) for j in range(n)] for i in range(m)
        ]
        if step is not None:
            sample = [[round(v / step) * step for v in row] for row in sample]
        report = independence_count(sample)
        total = report.reversals
        if ties == "strict":
            total += report.row_tie_mismatches + report.column_tie_mismatches
        rev.append(total)
        if big:
            dcs.append(double_cancellation_count(sample, max_listed=0).n_violations)
    mean_r, se_r = _mean_mcse(rev)
    mean_d, se_d = _mean_mcse(dcs)
    return NullViolations(
        noise_sd=s,
        step=step,
        n_replications=reps,
        seed=seed,
        reversals=tuple(rev),
        double_cancellation=tuple(dcs),
        mean_reversals=mean_r,
        mcse_reversals=se_r,
        mean_double_cancellation=mean_d,
        mcse_double_cancellation=se_d,
    )


@dataclass(frozen=True)
class AdditivityAssessment:
    """Observed violations against those produced by noise alone.

    Status: experimental (ADR-0163).

    Args:
        observed_reversals: Observed independence count (strict reversals,
            plus tie mismatches when ``ties="strict"``).
        observed_double_cancellation: Observed double-cancellation
            violations, or ``None`` for a table with fewer than three levels.
        null: The simulated counts under the additive fit and noise model.
        p_reversals: ``(1 + #{null >= observed}) / (1 + N)``.
        p_double_cancellation: The same for double cancellation, or ``None``.
        residual_rms: Residual root mean square of the additive fit, to be
            read against the declared noise standard deviation.
        statement: :data:`INTERVAL_STRUCTURE_STATEMENT`.

    Equation:
        [EQ-MEAS-QS-004].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971], [REF-MICHELL-1997].

    """

    observed_reversals: int
    observed_double_cancellation: int | None
    null: NullViolations
    p_reversals: float
    p_double_cancellation: float | None
    residual_rms: float
    statement: str


@_equation("EQ-MEAS-QS-004")
@_source("REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971", where=None, relation="background")
@_source("REF-MICHELL-1997", where=None, relation="background")
@_scientific_method(
    "uncertis.assess_additivity", operation="measurement.comparison.additivity_test"
)
def assess_additivity(
    table: Table,
    noise_sd: float,
    *,
    n_replications: int = 500,
    seed: int = 0,
    step: float | None = None,
    ties: Ties = "weak",
) -> AdditivityAssessment:
    """Compare the violations of a table with those noise alone would produce.

    Status: experimental (ADR-0163).

    The null model is a parametric bootstrap: the additive fit of the
    observed table plus independent Gaussian noise of the declared standard
    deviation (optionally rounded to ``step``). The fit is made from noisy
    data, so the null is slightly optimistic about additivity; the result is
    a measure of how unusual the observed count is under the declared noise,
    and it depends on that declaration. A large p-value means the violations
    are of the size noise produces, which is consistent with additivity but
    does not establish it.

    Args:
        table: Responses, rows by columns, treated as numbers on the response
            scale for the noise model.
        noise_sd: Declared noise standard deviation on the response scale.
        n_replications: Number of simulated tables.
        seed: Seed of the generator.
        step: Rounding step of the responses, or ``None``.
        ties: Whether tie mismatches count as independence violations.

    Returns:
        The observed counts, the null distribution and the p-values.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-QS-004].

    References:
        [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971], [REF-MICHELL-1997].

    """
    y = _table(table)
    fit = additive_fit(y)
    report = independence_count(y)
    observed = report.reversals
    if ties == "strict":
        observed += report.row_tie_mismatches + report.column_tie_mismatches
    big = len(y) >= 3 and len(y[0]) >= 3
    observed_dc = (
        double_cancellation_count(y, max_listed=0).n_violations if big else None
    )
    null = simulate_additive_violations(
        fit.row_effects,
        fit.column_effects,
        noise_sd,
        n_replications=n_replications,
        seed=seed,
        step=step,
        ties=ties,
    )
    p_rev = (1 + sum(v >= observed for v in null.reversals)) / (1 + null.n_replications)
    p_dc = (
        (1 + sum(v >= observed_dc for v in null.double_cancellation))
        / (1 + null.n_replications)
        if observed_dc is not None
        else None
    )
    return AdditivityAssessment(
        observed_reversals=observed,
        observed_double_cancellation=observed_dc,
        null=null,
        p_reversals=p_rev,
        p_double_cancellation=p_dc,
        residual_rms=fit.residual_rms,
        statement=INTERVAL_STRUCTURE_STATEMENT,
    )
