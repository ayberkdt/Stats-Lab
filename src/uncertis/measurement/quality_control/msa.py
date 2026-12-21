"""Measurement system analysis: variance components of gauge studies.

How much of the observed variation comes from the measurement process and
how much from the items measured? Balanced designs have closed-form ANOVA
(method-of-moments) estimators:

- the crossed part x operator x replicate gauge study, with the gauge ratios
  derived from it [EQ-MEAS-MSA-001], [EQ-MEAS-MSA-002];
- the one-way nested layout (readings within days, replicates within
  bottles), with both evaluations of the uncertainty of the mean
  [EQ-MEAS-MSA-003];
- the two-way layout without replication, one factor fixed and one random
  [EQ-MEAS-MSA-004];
- the pooled standard deviations per level of a nested check-standard study
  and the biases between gauges [EQ-MEAS-MSA-005].

Negative moment estimates are reported as they are. A ratio that needs a
non-negative variance uses a truncated value, and the result says which
components were truncated.

References:
    [REF-SEARLE-CASELLA-MCCULLOCH-1992], [REF-NIST-SEMATECH-MPC],
    [REF-JCGM-100-2008, Annex H.5], [REF-AIAG-MSA-2010].

"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._scalar import fsum_mean as _mean
from uncertis.stats.distributions import FisherF

__all__ = [
    "CrossedGaugeStudy",
    "NestedLevels",
    "NestedReading",
    "OneWayComponents",
    "TwoWayComponents",
    "crossed_gauge_study",
    "gauge_biases",
    "nested_levels",
    "one_way_components",
    "one_way_from_summaries",
    "two_way_components",
]


@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
def _sample_variance(values: Sequence[float]) -> float:
    """Return the sample variance with divisor ``n - 1``.

    Args:
        values: At least two values.

    Returns:
        The variance.

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992]. No mathematical equation is
        evaluated beyond the sample variance.

    """
    m = _mean(values)
    return math.fsum((v - m) ** 2 for v in values) / (len(values) - 1)


@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
def _check_box(y: Sequence[Sequence[Sequence[float]]]) -> tuple[int, int, int]:
    """Validate a balanced part x operator x replicate array.

    Args:
        y: ``y[i][j][k]`` for part ``i``, operator ``j``, replicate ``k``.

    Returns:
        ``(parts, operators, replicates)``.

    Raises:
        ValueError: If the array is ragged, too small or not finite.

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992]. No mathematical equation is
        evaluated.

    """
    p = len(y)
    if p < 2:
        raise ValueError("a gauge study needs at least two parts")
    o = len(y[0])
    if o < 2:
        raise ValueError("a gauge study needs at least two operators")
    r = len(y[0][0])
    if r < 2:
        raise ValueError("a gauge study needs at least two replicates per cell")
    for part in y:
        if len(part) != o or any(len(cell) != r for cell in part):
            raise ValueError(
                "the study must be balanced: one value per part, operator and replicate"
            )
        for cell in part:
            for v in cell:
                require_finite_real(v, name="reading")
    return p, o, r


@dataclass(frozen=True)
class CrossedGaugeStudy:
    """ANOVA of a balanced crossed gauge study and its variance components.

    Args:
        parts: Number of parts ``p``.
        operators: Number of operators ``o``.
        replicates: Replicates per cell ``r``.
        sums_of_squares: ``SS`` for ``"P"``, ``"O"``, ``"PO"`` and ``"E"``.
        degrees_of_freedom: Degrees of freedom of the same terms.
        mean_squares: Mean squares of the same terms.
        components: Unconstrained method-of-moments variances
            ``"repeatability"``, ``"interaction"``, ``"operator"`` and
            ``"part"``; any of the last three may be negative.
        negative_components: Names of the components that are negative.
        grr_variance: ``repeatability + max(operator, 0) +
            max(interaction, 0)``.
        part_variance: ``max(part, 0)``.

    References:
        [EQ-MEAS-MSA-001], [EQ-MEAS-MSA-002],
        [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """

    parts: int
    operators: int
    replicates: int
    sums_of_squares: dict[str, float]
    degrees_of_freedom: dict[str, int]
    mean_squares: dict[str, float]
    components: dict[str, float]
    negative_components: tuple[str, ...]
    grr_variance: float
    part_variance: float

    @property
    @_equation("EQ-MEAS-MSA-002")
    def truncation(self) -> str:
        """State how negative components enter the gauge ratios.

        Returns:
            A sentence naming the truncated components, or ``"none"``.

        References:
            [EQ-MEAS-MSA-002]. No mathematical equation is evaluated.

        """
        if not self.negative_components:
            return "none"
        names = ", ".join(self.negative_components)
        return f"negative components set to zero in the ratios: {names}"

    @property
    @_equation("EQ-MEAS-MSA-002")
    def total_variance(self) -> float:
        """Return the gauge plus part variance used by the ratios.

        Returns:
            ``grr_variance + part_variance``.

        References:
            [EQ-MEAS-MSA-002].

        """
        return self.grr_variance + self.part_variance

    @property
    @_equation("EQ-MEAS-MSA-002")
    def percent_contribution(self) -> float:
        """Return the gauge share of the total variance, in per cent.

        Returns:
            ``100 grr_variance / total_variance``.

        References:
            [EQ-MEAS-MSA-002].

        """
        return 100.0 * self.grr_variance / self.total_variance

    @property
    @_equation("EQ-MEAS-MSA-002")
    def percent_study_variation(self) -> float:
        """Return the gauge share of the total standard deviation, in per cent.

        The ratio of standard deviations: any common multiplier (5.15 or 6
        standard deviations) cancels.

        Returns:
            ``100 sqrt(grr_variance / total_variance)``.

        References:
            [EQ-MEAS-MSA-002].

        """
        return 100.0 * math.sqrt(self.grr_variance / self.total_variance)

    @_equation("EQ-MEAS-MSA-002")
    @_source("REF-AIAG-MSA-2010", where=None, relation="background")
    def distinct_categories(self, multiplier: float = 1.41) -> float:
        """Return the number of distinct categories, unrounded.

        Args:
            multiplier: Leading factor; the default 1.41 is the convention of
                the AIAG manual (approximately ``sqrt(2)``).

        Returns:
            ``multiplier sqrt(part_variance / grr_variance)``.

        References:
            [EQ-MEAS-MSA-002], [REF-AIAG-MSA-2010] (the multiplier
            convention; the manual was not read).

        """
        m = require_finite_real(multiplier, name="multiplier")
        return m * math.sqrt(self.part_variance / self.grr_variance)

    @_equation("EQ-MEAS-MSA-002")
    def precision_to_tolerance(
        self, tolerance_width: float, coverage: float = 6.0
    ) -> float:
        """Return the precision-to-tolerance ratio.

        Args:
            tolerance_width: ``U - L``, positive.
            coverage: Number of gauge standard deviations spanned (6 by
                default; 5.15 is also in use).

        Returns:
            ``coverage sqrt(grr_variance) / tolerance_width``.

        Raises:
            ValueError: If the width or the coverage is not positive.

        References:
            [EQ-MEAS-MSA-002].

        """
        w = require_finite_real(tolerance_width, name="tolerance_width")
        k = require_finite_real(coverage, name="coverage")
        if w <= 0.0 or k <= 0.0:
            raise ValueError("tolerance_width and coverage must be positive")
        return k * math.sqrt(self.grr_variance) / w


@_equation("EQ-MEAS-MSA-001")
@_equation("EQ-MEAS-MSA-002")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.crossed_gauge_study",
    operation="measurement.msa.gauge_variance_components",
)
def crossed_gauge_study(y: Sequence[Sequence[Sequence[float]]]) -> CrossedGaugeStudy:
    """Fit the balanced crossed random-effects gauge study by ANOVA.

    The model is ``y_ijk = mu + P_i + O_j + PO_ij + e_ijk`` with independent
    random effects.

    Args:
        y: ``y[i][j][k]`` for part ``i``, operator ``j`` and replicate ``k``;
            balanced, at least two of each.

    Returns:
        The ANOVA table, the unconstrained components and the gauge ratios.

    Raises:
        ValueError: If the array is unbalanced or not finite.

    References:
        [EQ-MEAS-MSA-001], [EQ-MEAS-MSA-002],
        [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    p, o, r = _check_box(y)
    cell = [[_mean(y[i][j]) for j in range(o)] for i in range(p)]
    part_mean = [_mean(cell[i]) for i in range(p)]
    op_mean = [_mean([cell[i][j] for i in range(p)]) for j in range(o)]
    grand = _mean(part_mean)
    ss_p = o * r * math.fsum((m - grand) ** 2 for m in part_mean)
    ss_o = p * r * math.fsum((m - grand) ** 2 for m in op_mean)
    ss_po = r * math.fsum(
        (cell[i][j] - part_mean[i] - op_mean[j] + grand) ** 2
        for i in range(p)
        for j in range(o)
    )
    ss_e = math.fsum(
        (v - cell[i][j]) ** 2 for i in range(p) for j in range(o) for v in y[i][j]
    )
    df = {"P": p - 1, "O": o - 1, "PO": (p - 1) * (o - 1), "E": p * o * (r - 1)}
    ss = {"P": ss_p, "O": ss_o, "PO": ss_po, "E": ss_e}
    ms = {k: ss[k] / df[k] for k in ss}
    components = {
        "repeatability": ms["E"],
        "interaction": (ms["PO"] - ms["E"]) / r,
        "operator": (ms["O"] - ms["PO"]) / (p * r),
        "part": (ms["P"] - ms["PO"]) / (o * r),
    }
    negative = tuple(k for k, v in components.items() if v < 0.0)
    grr = (
        components["repeatability"]
        + max(components["operator"], 0.0)
        + max(components["interaction"], 0.0)
    )
    if grr <= 0.0:
        raise ValueError("the gauge variance is zero; the ratios are undefined")
    return CrossedGaugeStudy(
        parts=p,
        operators=o,
        replicates=r,
        sums_of_squares=ss,
        degrees_of_freedom=df,
        mean_squares=ms,
        components=components,
        negative_components=negative,
        grr_variance=grr,
        part_variance=max(components["part"], 0.0),
    )


@dataclass(frozen=True)
class OneWayComponents:
    """Balanced one-way random-effects ANOVA and the uncertainty of the mean.

    Args:
        groups: Number of groups ``g`` (days, bottles).
        per_group: Observations per group ``n``.
        grand_mean: Mean of all observations.
        between_mean_square: ``MS_B = n s^2(group means)``.
        within_mean_square: ``MS_W``, the pooled within-group variance.
        between_degrees_of_freedom: ``g - 1``.
        within_degrees_of_freedom: ``g (n - 1)``.
        between_variance: ``(MS_B - MS_W) / n``, unconstrained (may be
            negative).
        f_statistic: ``MS_B / MS_W``.
        p_value: ``P(F > f_statistic)`` under no group effect.
        u_mean_pooled: ``sqrt(SS_total / (N - 1) / N)``: every observation
            treated as independent (no group effect).
        u_mean_pooled_dof: ``N - 1``.
        u_mean_between: ``sqrt(MS_B / N)``, the standard deviation of the
            group means over ``sqrt(g)``.
        u_mean_between_dof: ``g - 1``.

    References:
        [EQ-MEAS-MSA-003], [REF-JCGM-100-2008, Annex H.5].

    """

    groups: int
    per_group: int
    grand_mean: float
    between_mean_square: float
    within_mean_square: float
    between_degrees_of_freedom: int
    within_degrees_of_freedom: int
    between_variance: float
    f_statistic: float
    p_value: float
    u_mean_pooled: float
    u_mean_pooled_dof: int
    u_mean_between: float
    u_mean_between_dof: int

    @_equation("EQ-MEAS-MSA-003")
    def critical_value(self, level: float = 0.95) -> float:
        """Return the ``level`` quantile of the reference F distribution.

        Args:
            level: Probability in ``(0, 1)``.

        Returns:
            ``F_(level)(g - 1, g (n - 1))``.

        References:
            [EQ-MEAS-MSA-003].

        """
        q = require_probability(level, name="level")
        dist = FisherF(self.between_degrees_of_freedom, self.within_degrees_of_freedom)
        return float(dist.quantile(q))


@_equation("EQ-MEAS-MSA-003")
@_source(
    "REF-JCGM-100-2008",
    where="Annex H.5.2.2-H.5.2.4, Eqs. (H.26a)-(H.26b)",
    review="equation_read",
    relation="background",
    note=(
        "Uses pooled within-group and between-group variance and their F ratio "
        "for a balanced layout."
    ),
)
@_scientific_method(
    "uncertis.one_way_from_summaries",
    operation="measurement.msa.one_way_anova_components",
)
def one_way_from_summaries(
    means: Sequence[float], standard_deviations: Sequence[float], per_group: int
) -> OneWayComponents:
    """Balanced one-way ANOVA from group means and standard deviations.

    Args:
        means: Mean of each group.
        standard_deviations: Sample standard deviation of each group
            (divisor ``n - 1``).
        per_group: Observations per group ``n >= 2``.

    Returns:
        The ANOVA, the unconstrained between-group variance and both
        evaluations of the uncertainty of the grand mean; which one applies
        is the user's decision, informed by ``p_value``.

    Raises:
        ValueError: If fewer than two groups are given, the lengths differ,
            or ``per_group < 2``.

    References:
        [EQ-MEAS-MSA-003], [REF-JCGM-100-2008, Annex H.5].

    """
    if isinstance(per_group, bool) or not isinstance(per_group, int) or per_group < 2:
        raise ValueError("per_group must be an integer of at least 2")
    g = len(means)
    if g < 2 or len(standard_deviations) != g:
        raise ValueError(
            "at least two groups with one standard deviation each are required"
        )
    ms_ = [require_finite_real(m, name="mean") for m in means]
    sd_ = [
        require_finite_real(s, name="standard deviation") for s in standard_deviations
    ]
    if any(s < 0.0 for s in sd_):
        raise ValueError("standard deviations must be non-negative")
    n = per_group
    grand = _mean(ms_)
    var_means = _sample_variance(ms_)
    ms_b = n * var_means
    ms_w = math.fsum(s * s for s in sd_) / g
    df_b, df_w = g - 1, g * (n - 1)
    total_n = g * n
    ss_total = ms_b * df_b + ms_w * df_w
    f_stat = ms_b / ms_w if ms_w > 0.0 else math.inf
    p_value = (
        0.0 if math.isinf(f_stat) else float(1.0 - FisherF(df_b, df_w).cdf(f_stat))
    )
    return OneWayComponents(
        groups=g,
        per_group=n,
        grand_mean=grand,
        between_mean_square=ms_b,
        within_mean_square=ms_w,
        between_degrees_of_freedom=df_b,
        within_degrees_of_freedom=df_w,
        between_variance=(ms_b - ms_w) / n,
        f_statistic=f_stat,
        p_value=p_value,
        u_mean_pooled=math.sqrt(ss_total / (total_n - 1) / total_n),
        u_mean_pooled_dof=total_n - 1,
        u_mean_between=math.sqrt(var_means / g),
        u_mean_between_dof=df_b,
    )


@_equation("EQ-MEAS-MSA-003")
@_source(
    "REF-JCGM-GUM-5-2026",
    where="Section 12.2.3, Table 12.2",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (www.bipm.org). Earlier "
        "locator: Example 12."
    ),
)
@_scientific_method(
    "uncertis.one_way_components",
    operation="measurement.quality_control.variance_components",
)
def one_way_components(groups: Sequence[Sequence[float]]) -> OneWayComponents:
    """Balanced one-way ANOVA from the raw observations of each group.

    Args:
        groups: One sequence of observations per group, all of the same
            length ``n >= 2``.

    Returns:
        As :func:`one_way_from_summaries`.

    Raises:
        ValueError: If the groups are unbalanced or too small.

    References:
        [EQ-MEAS-MSA-003], [REF-JCGM-GUM-5-2026, Section 12.2.3, Table 12.2].

    """
    if len(groups) < 2:
        raise ValueError("at least two groups are required")
    n = len(groups[0])
    if any(len(grp) != n for grp in groups):
        raise ValueError("the groups must have equal sizes")
    if n < 2:
        raise ValueError("each group needs at least two observations")
    means = [
        _mean([require_finite_real(v, name="observation") for v in grp])
        for grp in groups
    ]
    sds = [math.sqrt(_sample_variance(list(grp))) for grp in groups]
    return one_way_from_summaries(means, sds, n)


@dataclass(frozen=True)
class TwoWayComponents:
    """Two-way layout without replication: rows fixed, columns random.

    Args:
        rows: Number of rows ``a`` (fixed effects, for example items).
        columns: Number of columns ``b`` (random effects, for example
            methods or laboratories).
        row_mean_square: ``MS_rows``.
        column_mean_square: ``MS_columns``.
        residual_mean_square: ``MS_res`` with ``(a - 1)(b - 1)`` degrees of
            freedom.
        column_variance: ``(MS_columns - MS_res) / a``, unconstrained.
        residual_variance: ``MS_res``.

    References:
        [EQ-MEAS-MSA-004], [REF-POSSOLO-2015, Example E28].

    """

    rows: int
    columns: int
    row_mean_square: float
    column_mean_square: float
    residual_mean_square: float
    column_variance: float
    residual_variance: float

    @property
    @_equation("EQ-MEAS-MSA-004")
    def column_sd(self) -> float:
        """Return ``sqrt(max(column_variance, 0))``.

        Returns:
            The truncated standard deviation between columns.

        References:
            [EQ-MEAS-MSA-004].

        """
        return math.sqrt(max(self.column_variance, 0.0))

    @property
    @_equation("EQ-MEAS-MSA-004")
    def residual_sd(self) -> float:
        """Return ``sqrt(residual_variance)``.

        Returns:
            The residual standard deviation.

        References:
            [EQ-MEAS-MSA-004].

        """
        return math.sqrt(self.residual_variance)


@_equation("EQ-MEAS-MSA-004")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.two_way_components", operation="measurement.msa.two_way_anova_components"
)
def two_way_components(table: Sequence[Sequence[float]]) -> TwoWayComponents:
    """Fit a two-way layout without replication by ANOVA.

    Args:
        table: ``table[i][j]`` for row ``i`` and column ``j``; at least two
            of each, balanced.

    Returns:
        The mean squares and the column and residual variances.

    Raises:
        ValueError: If the table is ragged, too small or not finite.

    References:
        [EQ-MEAS-MSA-004], [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    a = len(table)
    if a < 2:
        raise ValueError("at least two rows are required")
    b = len(table[0])
    if b < 2 or any(len(row) != b for row in table):
        raise ValueError("at least two columns and a balanced table are required")
    t = [[require_finite_real(v, name="entry") for v in row] for row in table]
    row_mean = [_mean(row) for row in t]
    col_mean = [_mean([t[i][j] for i in range(a)]) for j in range(b)]
    grand = _mean(row_mean)
    ms_rows = b * math.fsum((m - grand) ** 2 for m in row_mean) / (a - 1)
    ms_cols = a * math.fsum((m - grand) ** 2 for m in col_mean) / (b - 1)
    ss_res = math.fsum(
        (t[i][j] - row_mean[i] - col_mean[j] + grand) ** 2
        for i in range(a)
        for j in range(b)
    )
    ms_res = ss_res / ((a - 1) * (b - 1))
    return TwoWayComponents(
        rows=a,
        columns=b,
        row_mean_square=ms_rows,
        column_mean_square=ms_cols,
        residual_mean_square=ms_res,
        column_variance=(ms_cols - ms_res) / a,
        residual_variance=ms_res,
    )


@dataclass(frozen=True)
class NestedReading:
    """One summarized reading of a nested check-standard study.

    Args:
        run: Run (the outermost time level).
        item: Check standard or wafer.
        gauge: Gauge, probe or instrument.
        average: Average of the repetitions of this reading.
        sd: Standard deviation of those repetitions (divisor ``n - 1``).

    References:
        [REF-NIST-SEMATECH-MPC]. No mathematical equation is evaluated.

    """

    run: Hashable
    item: Hashable
    gauge: Hashable
    average: float
    sd: float


@dataclass(frozen=True)
class NestedLevels:
    """Pooled standard deviations per level of a nested study.

    Args:
        level1: Pooled repeatability (root mean square of the reading
            standard deviations), per run and overall under ``"pooled"``.
        level1_dof: Degrees of freedom of the pooled level-1 value.
        level2: Pooled standard deviation of the readings' averages within
            each item and run (day-to-day), per run and pooled.
        level2_dof: Degrees of freedom of the pooled level-2 value.
        level3: Pooled standard deviation of the run averages within each
            item (run-to-run).
        level3_dof: Degrees of freedom of ``level3``.

    References:
        [EQ-MEAS-MSA-005], [REF-NIST-SEMATECH-MPC].

    """

    level1: dict[Hashable, float]
    level1_dof: int
    level2: dict[Hashable, float]
    level2_dof: int
    level3: float
    level3_dof: int


@_equation("EQ-MEAS-MSA-005")
@_source("REF-NIST-SEMATECH-MPC", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_levels", operation="measurement.msa.nested_gauge_levels"
)
def nested_levels(readings: Sequence[NestedReading], repetitions: int) -> NestedLevels:
    """Pool the standard deviations of a balanced run / item / day study.

    All readings must come from one gauge. Within each run and item the
    readings are the days; each reading summarizes ``repetitions`` values.

    Args:
        readings: Readings of one gauge.
        repetitions: Values behind each reading's average and standard
            deviation.

    Returns:
        The pooled standard deviations per level (the tabular method of the
        NIST/SEMATECH handbook).

    Raises:
        ValueError: If several gauges are mixed, the design is unbalanced, or
            a level has fewer than two members.

    References:
        [EQ-MEAS-MSA-005], [REF-NIST-SEMATECH-MPC].

    """
    if (
        isinstance(repetitions, bool)
        or not isinstance(repetitions, int)
        or repetitions < 2
    ):
        raise ValueError("repetitions must be an integer of at least 2")
    if not readings:
        raise ValueError("no readings")
    if len({rd.gauge for rd in readings}) != 1:
        raise ValueError("nested_levels takes the readings of a single gauge")
    cells: dict[tuple[Hashable, Hashable], list[NestedReading]] = defaultdict(list)
    for rd in readings:
        cells[(rd.run, rd.item)].append(rd)
    runs = list(dict.fromkeys(rd.run for rd in readings))
    items = list(dict.fromkeys(rd.item for rd in readings))
    if len(runs) < 2 or len(items) < 1:
        raise ValueError("at least two runs are required")
    days = {len(v) for v in cells.values()}
    if len(cells) != len(runs) * len(items) or len(days) != 1:
        raise ValueError("every run and item needs the same number of readings")
    d = days.pop()
    if d < 2:
        raise ValueError("at least two readings per run and item are required")
    level1: dict[Hashable, float] = {}
    level2: dict[Hashable, float] = {}
    for run in runs:
        sds = [rd.sd for item in items for rd in cells[(run, item)]]
        level1[run] = math.sqrt(math.fsum(s * s for s in sds) / len(sds))
        variances = [
            _sample_variance([rd.average for rd in cells[(run, item)]])
            for item in items
        ]
        level2[run] = math.sqrt(math.fsum(variances) / len(variances))
    level1["pooled"] = math.sqrt(
        math.fsum(level1[run] ** 2 for run in runs) / len(runs)
    )
    level2["pooled"] = math.sqrt(
        math.fsum(level2[run] ** 2 for run in runs) / len(runs)
    )
    run_vars = [
        _sample_variance(
            [_mean([rd.average for rd in cells[(run, item)]]) for run in runs]
        )
        for item in items
    ]
    return NestedLevels(
        level1=level1,
        level1_dof=len(readings) * (repetitions - 1),
        level2=level2,
        level2_dof=len(runs) * len(items) * (d - 1),
        level3=math.sqrt(math.fsum(run_vars) / len(run_vars)),
        level3_dof=len(items) * (len(runs) - 1),
    )


@_equation("EQ-MEAS-MSA-005")
@_source("REF-NIST-SEMATECH-MPC", where=None, relation="background")
@_scientific_method("uncertis.gauge_biases", operation="measurement.msa.gauge_bias")
def gauge_biases(
    readings: Sequence[NestedReading], gauge: Hashable
) -> dict[tuple[Hashable, Hashable], float]:
    """Return a gauge's bias against the mean of all gauges, per item and run.

    Args:
        readings: Readings of every gauge.
        gauge: The gauge whose bias is wanted.

    Returns:
        ``{(item, run): mean(gauge) - mean over gauges of their means}``.

    Raises:
        ValueError: If the gauge is absent or has no readings in some cell.

    References:
        [EQ-MEAS-MSA-005], [REF-NIST-SEMATECH-MPC].

    """
    cells: dict[tuple[Hashable, Hashable, Hashable], list[float]] = defaultdict(list)
    for rd in readings:
        cells[(rd.item, rd.run, rd.gauge)].append(rd.average)
    keys = list(dict.fromkeys((rd.item, rd.run) for rd in readings))
    gauges = list(dict.fromkeys(rd.gauge for rd in readings))
    if gauge not in gauges:
        raise ValueError(f"gauge {gauge!r} has no readings")
    out: dict[tuple[Hashable, Hashable], float] = {}
    for item, run in keys:
        own = cells.get((item, run, gauge))
        if not own:
            raise ValueError(
                f"gauge {gauge!r} has no reading for item {item!r}, run {run!r}"
            )
        means = [
            _mean(cells[(item, run, g)]) for g in gauges if cells.get((item, run, g))
        ]
        out[(item, run)] = _mean(own) - _mean(means)
    return out
