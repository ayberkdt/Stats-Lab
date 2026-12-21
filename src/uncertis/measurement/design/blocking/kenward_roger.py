"""Split-plot analysis with Kenward-Roger tests and second-order carryover designs.

Two groups of tools extend :mod:`uncertis.measurement.design.split_plot.layout` and
:mod:`uncertis.measurement.design.blocking.crossover`:

* a split-plot analysis for layouts that need not be balanced: the
  cell-means model with the whole plot as a random intercept is fitted by
  REML and the whole-plot factor A, the split-plot factor B and the
  interaction A:B are tested by the Kenward-Roger F approximation of
  :func:`uncertis.stats.inference.kenward_roger_test` [EQ-MEAS-DOE-050]. The
  statistic of the same contrast with the unadjusted covariance and the
  residual degrees of freedom ``n - cells`` is reported beside it. In a
  balanced layout whose whole-plot variance estimate is positive the
  Kenward-Roger test equals the classical split-plot analysis of variance
  F test, with the whole-plot error as the denominator for A and the
  split-plot error for B and A:B [EQ-MEAS-DOE-051];
* crossover designs with direct, first-order and second-order carryover
  effects, estimated by least squares in exact rational arithmetic
  [EQ-MEAS-DOE-052], the extra-period construction that repeats the last
  period, the complete design of all orders, and the counts of ordered pairs
  at lag 1 and lag 2 [EQ-MEAS-DOE-053].

Assumptions:
    Split-plot: observations in a whole plot share one level of A, every
    cell (A level, B level) is observed, whole-plot effects are independent
    normal with one variance, errors are independent normal, and the
    hypotheses are on unweighted means of the cell means (equal weights over
    the levels of the other factor). Crossover: fixed subject, period,
    direct and carryover effects, independent equal-variance errors, no
    carryover into the first period (and none of second order into the
    first two periods), no interactions, sum-to-zero reporting.

Common pitfalls:
    - A test with the residual degrees of freedom ``n - cells`` treats the
      whole-plot test as if the observations were independent; it is
      anti-conservative when the whole-plot variance is positive. The
      Kenward-Roger denominator degrees of freedom reflect the number of
      whole plots instead.
    - The Kenward-Roger test is refused when the REML whole-plot variance is
      on the boundary (zero); there is no adjusted test in that case.
    - The second-order carryover effects of a design are estimable only if
      the design has enough periods and sequences; a Williams design alone
      (as many subjects as periods) is saturated for them. Estimability is
      decided exactly, and a non-estimable design is refused.
    - An extra-period design has a treatment following itself in the last
      two periods; the lag-1 count then has a nonzero diagonal and only its
      off-diagonal is balanced.

References:
    [EQ-MEAS-DOE-050], [EQ-MEAS-DOE-051], [EQ-MEAS-DOE-052],
    [EQ-MEAS-DOE-053], [EQ-LMM-009], [REF-HALEKOH-HOJSGAARD-2014],
    [REF-MONTGOMERY-2017].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.design.blocking.crossover import (
    CrossoverDesign,
    _effect_row,
    _invert,
)
from uncertis.numerics.linalg import inverse_spd, matmul, transpose
from uncertis.stats.inference import (
    KenwardRogerTest,
    LinearMixedModelResult,
    fit_linear_mixed_model,
    kenward_roger_test,
    random_effect,
)
from uncertis.stats.inference.testing.sampling_distributions import f_sf

__all__ = [
    "ClassicalSplitPlotTest",
    "CrossoverCarryoverFit",
    "LagBalance",
    "SplitPlotEffectTest",
    "SplitPlotKRFit",
    "analyze_crossover_carryover",
    "analyze_split_plot_kr",
    "classical_split_plot_anova",
    "complete_permutation_design",
    "extra_period_design",
    "lag_balance",
]

# ======================================================================
# Split-plot analysis with Kenward-Roger tests
# ======================================================================


@dataclass(frozen=True)
class SplitPlotEffectTest:
    """Test of one split-plot effect (A, B or A:B).

    Args:
        name: ``"A"``, ``"B"`` or ``"A:B"``.
        numerator_df: Rank ``d`` of the contrast.
        statistic: Kenward-Roger F (adjusted covariance, unscaled).
        scaling: Kenward-Roger scaling factor ``lambda``.
        scaled_statistic: ``lambda F``, referred to ``F(d, m)``.
        denominator_df: Kenward-Roger ``m``.
        p_value: ``P(F(d, m) >= lambda F)``.
        naive_statistic: F of the same contrast with the unadjusted
            covariance ``Phi`` of the REML fit.
        naive_df: Residual degrees of freedom ``n - cells``.
        naive_p_value: ``P(F(d, n - cells) >= naive_statistic)``.
        kenward_roger: The full :class:`KenwardRogerTest`.

    References:
        [EQ-MEAS-DOE-050], [EQ-LMM-009].

    """

    name: str
    numerator_df: int
    statistic: float
    scaling: float
    scaled_statistic: float
    denominator_df: float
    p_value: float
    naive_statistic: float
    naive_df: int
    naive_p_value: float
    kenward_roger: KenwardRogerTest = field(repr=False)


@dataclass(frozen=True)
class SplitPlotKRFit:
    """REML fit of a split-plot layout with Kenward-Roger tests.

    Args:
        a_levels: Levels of the whole-plot factor (sorted when comparable).
        b_levels: Levels of the split-plot factor (sorted when comparable).
        cell_means: Estimated cell means ``mu[i][j]`` (GLS under the fit).
        whole_plot_variance: REML variance of the whole-plot effect.
        residual_variance: REML error variance.
        n_observations: Number of observations.
        n_whole_plots: Number of whole plots.
        tests: The tests of A, B and A:B.
        fit: The underlying mixed-model fit.

    References:
        [EQ-MEAS-DOE-050].

    """

    a_levels: tuple[Hashable, ...]
    b_levels: tuple[Hashable, ...]
    cell_means: tuple[tuple[float, ...], ...]
    whole_plot_variance: float
    residual_variance: float
    n_observations: int
    n_whole_plots: int
    tests: tuple[SplitPlotEffectTest, ...]
    fit: LinearMixedModelResult = field(repr=False)

    @_equation("EQ-MEAS-DOE-050")
    def effect(self, name: str) -> SplitPlotEffectTest:
        """Return one test by name.

        Args:
            name: ``"A"``, ``"B"`` or ``"A:B"``.

        Returns:
            The test.

        Raises:
            KeyError: If the name is unknown.

        References:
            [EQ-MEAS-DOE-050]. No mathematical equation is evaluated.

        """
        for test in self.tests:
            if test.name == name:
                return test
        raise KeyError(f"unknown effect {name!r}")


@_equation("EQ-MEAS-DOE-050")
def _levels(values: Sequence[Hashable]) -> tuple[Hashable, ...]:
    """Return the distinct values, sorted when they are comparable.

    Args:
        values: Labels.

    Returns:
        The distinct labels in sorted order, or in order of first appearance
        when they cannot be compared.

    References:
        [EQ-MEAS-DOE-050]. No mathematical equation is evaluated.

    """
    distinct = tuple(dict.fromkeys(values))
    try:
        return tuple(sorted(distinct))  # type: ignore[type-var]
    except TypeError:
        return distinct


@_equation("EQ-MEAS-DOE-050")
def _split_plot_layout(
    whole_plot: Sequence[Hashable],
    a_level: Sequence[Hashable],
    b_level: Sequence[Hashable],
    response: Sequence[float],
) -> tuple[tuple[Hashable, ...], tuple[Hashable, ...], list[tuple[int, int]]]:
    """Validate a layout and return the factor levels and cell index.

    Args:
        whole_plot: Whole-plot label of each observation.
        a_level: Level of the whole-plot factor of each observation.
        b_level: Level of the split-plot factor of each observation.
        response: Responses.

    Returns:
        The levels of A, the levels of B and, for each observation, its
        cell ``(i, j)``.

    Raises:
        ValueError: If lengths differ, a response is not finite, a whole
            plot has two levels of A, a factor has fewer than two levels, or
            a cell is empty.

    References:
        [EQ-MEAS-DOE-050]. No mathematical equation is evaluated.

    """
    n = len(response)
    if not (len(whole_plot) == len(a_level) == len(b_level) == n) or n == 0:
        raise ValueError("whole_plot, a_level, b_level and response must agree")
    if any(not math.isfinite(float(v)) for v in response):
        raise ValueError("responses must be finite")
    owner: dict[Hashable, Hashable] = {}
    for plot, level in zip(whole_plot, a_level, strict=True):
        if owner.setdefault(plot, level) != level:
            raise ValueError("a whole plot must have a single level of A")
    a_levels, b_levels = _levels(a_level), _levels(b_level)
    if len(a_levels) < 2 or len(b_levels) < 2:
        raise ValueError("both factors need at least two levels")
    cells = [
        (a_levels.index(a), b_levels.index(b))
        for a, b in zip(a_level, b_level, strict=True)
    ]
    if len(set(cells)) != len(a_levels) * len(b_levels):
        raise ValueError("every cell (A level, B level) must be observed")
    return a_levels, b_levels, cells


@_equation("EQ-MEAS-DOE-050")
def _contrast_rows(a: int, b: int) -> dict[str, list[list[float]]]:
    """Return the cell-means contrasts of A, B and A:B.

    Args:
        a: Levels of the whole-plot factor.
        b: Levels of the split-plot factor.

    Returns:
        For each effect the rows ``L`` acting on the ``a b`` cell means
        (cell ``(i, j)`` is column ``i b + j``): A compares the means over B
        of level ``i`` with level 0, B the means over A of level ``j`` with
        level 0, and A:B has the rows
        ``mu_ij - mu_i0 - mu_0j + mu_00``.

    References:
        [EQ-MEAS-DOE-050]. The hypotheses are derived here.

    """
    width = a * b
    rows_a: list[list[float]] = []
    for i in range(1, a):
        row = [0.0] * width
        for j in range(b):
            row[i * b + j] += 1.0 / b
            row[j] -= 1.0 / b
        rows_a.append(row)
    rows_b: list[list[float]] = []
    for j in range(1, b):
        row = [0.0] * width
        for i in range(a):
            row[i * b + j] += 1.0 / a
            row[i * b] -= 1.0 / a
        rows_b.append(row)
    rows_ab: list[list[float]] = []
    for i in range(1, a):
        for j in range(1, b):
            row = [0.0] * width
            row[i * b + j] += 1.0
            row[i * b] -= 1.0
            row[j] -= 1.0
            row[0] += 1.0
            rows_ab.append(row)
    return {"A": rows_a, "B": rows_b, "A:B": rows_ab}


@_equation("EQ-MEAS-DOE-050")
def _quadratic_form(matrix: Sequence[Sequence[float]], v: Sequence[float]) -> float:
    """Return ``v' M v``.

    Args:
        matrix: Square matrix.
        v: Vector.

    Returns:
        The quadratic form.

    References:
        [EQ-MEAS-DOE-050]. No named equation is needed.

    """
    return math.fsum(
        v[i] * matrix[i][j] * v[j] for i in range(len(v)) for j in range(len(v))
    )


@_equation("EQ-LMM-009")
@_equation("EQ-MEAS-DOE-050")
@_source("REF-HALEKOH-HOJSGAARD-2014", where="Appendix A.1", relation="background")
@_scientific_method(
    "uncertis.analyze_split_plot_kr",
    operation="measurement.design.split_plot_kr_analysis",
)
def analyze_split_plot_kr(
    whole_plot: Sequence[Hashable],
    a_level: Sequence[Hashable],
    b_level: Sequence[Hashable],
    response: Sequence[float],
    *,
    effects: Sequence[str] = ("A", "B", "A:B"),
    tolerance: float = 1e-9,
    max_iterations: int = 1000,
) -> SplitPlotKRFit:
    """Analyse a possibly unbalanced split-plot layout by REML and Kenward-Roger.

    The fixed part is the cell-means model with one column per cell (A
    level, B level), the random part an intercept per whole plot. The tests
    are ``L mu = 0`` for the contrasts of :func:`_contrast_rows` (A: equal
    unweighted means over B; B: equal unweighted means over A; A:B: no
    interaction), each by :func:`uncertis.stats.inference.kenward_roger_test`
    [EQ-MEAS-DOE-050]. The naive statistic uses the unadjusted covariance of
    the fit and the residual degrees of freedom ``n - cells``.

    Args:
        whole_plot: Whole-plot label of each observation.
        a_level: Level of the whole-plot factor of each observation (constant
            within a whole plot).
        b_level: Level of the split-plot factor of each observation.
        response: Finite responses.
        effects: Which of ``"A"``, ``"B"`` and ``"A:B"`` to test, in order
            (the Kenward-Roger computation dominates the run time).
        tolerance: Gradient tolerance of the REML optimizer.
        max_iterations: Optimizer iteration limit.

    Returns:
        :class:`SplitPlotKRFit`.

    Raises:
        ValueError: If the layout is invalid (see ``_split_plot_layout``),
            ``effects`` is empty or names an unknown effect, or the REML
            whole-plot variance is on the boundary so that the Kenward-Roger
            test is undefined.

    Equation:
        [EQ-MEAS-DOE-050], [EQ-LMM-009].

    References:
        [REF-HALEKOH-HOJSGAARD-2014, Appendix A.1].

    """
    y = [float(v) for v in response]
    a_levels, b_levels, cells = _split_plot_layout(whole_plot, a_level, b_level, y)
    a, b = len(a_levels), len(b_levels)
    rows = [[1.0 if i * b + j == c else 0.0 for c in range(a * b)] for i, j in cells]
    names = [f"cell({a_levels[i]},{b_levels[j]})" for i in range(a) for j in range(b)]
    fit = fit_linear_mixed_model(
        rows,
        y,
        random_effect(list(whole_plot), name="whole plot"),
        column_names=names,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    n, p = len(y), a * b
    tests: list[SplitPlotEffectTest] = []
    contrasts = _contrast_rows(a, b)
    if not effects or any(name not in contrasts for name in effects):
        raise ValueError("effects must be a non-empty subset of 'A', 'B', 'A:B'")
    for name in dict.fromkeys(effects):
        contrast = contrasts[name]
        kr = kenward_roger_test(fit, contrast)
        matrix = tuple(tuple(row) for row in contrast)
        middle = matmul(matmul(matrix, fit.covariance), transpose(matrix))
        estimate = [
            math.fsum(c * m for c, m in zip(row, fit.coefficients, strict=True))
            for row in contrast
        ]
        d = len(contrast)
        naive = _quadratic_form(inverse_spd(middle), estimate) / d
        tests.append(
            SplitPlotEffectTest(
                name=name,
                numerator_df=d,
                statistic=kr.statistic,
                scaling=kr.scaling,
                scaled_statistic=kr.scaled_statistic,
                denominator_df=kr.denominator_df,
                p_value=kr.p_value,
                naive_statistic=naive,
                naive_df=n - p,
                naive_p_value=f_sf(naive, d, n - p),
                kenward_roger=kr,
            )
        )
    means = tuple(
        tuple(fit.coefficients[i * b + j] for j in range(b)) for i in range(a)
    )
    return SplitPlotKRFit(
        a_levels=a_levels,
        b_levels=b_levels,
        cell_means=means,
        whole_plot_variance=fit.variance_components[0].covariance[0][0],
        residual_variance=fit.residual_variance,
        n_observations=n,
        n_whole_plots=len(set(whole_plot)),
        tests=tuple(tests),
        fit=fit,
    )


@dataclass(frozen=True)
class ClassicalSplitPlotTest:
    """One F test of the classical balanced split-plot analysis of variance.

    Args:
        name: ``"A"``, ``"B"`` or ``"A:B"``.
        numerator_df: Degrees of freedom of the effect.
        denominator_df: Degrees of freedom of its error stratum.
        statistic: ``MS_effect / MS_error``.
        p_value: Upper tail of ``F(numerator_df, denominator_df)``.

    References:
        [EQ-MEAS-DOE-051].

    """

    name: str
    numerator_df: int
    denominator_df: int
    statistic: float
    p_value: float


@_equation("EQ-MEAS-DOE-051")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 14.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.classical_split_plot_anova",
    operation="measurement.design.split_plot_anova",
)
def classical_split_plot_anova(
    whole_plot: Sequence[Hashable],
    a_level: Sequence[Hashable],
    b_level: Sequence[Hashable],
    response: Sequence[float],
) -> tuple[ClassicalSplitPlotTest, ...]:
    """Return the classical split-plot ANOVA F tests of a balanced layout.

    With ``a`` levels of A, ``r`` whole plots per level and ``b`` levels of
    B, each whole plot observed once at every level of B: A is tested
    against the whole-plot error (``a (r - 1)`` df), B and A:B against the
    split-plot error (``a (r - 1)(b - 1)`` df) [EQ-MEAS-DOE-051].

    Args:
        whole_plot: Whole-plot label of each observation.
        a_level: Level of A of each observation.
        b_level: Level of B of each observation.
        response: Finite responses.

    Returns:
        The tests of A, B and A:B.

    Raises:
        ValueError: If the layout is invalid, a level of A has fewer than
            two whole plots, or the layout is not balanced.

    Equation:
        [EQ-MEAS-DOE-051].

    References:
        [REF-MONTGOMERY-2017]. The sums of squares are derived here.

    """
    y = [float(v) for v in response]
    a_levels, b_levels, cells = _split_plot_layout(whole_plot, a_level, b_level, y)
    a, b = len(a_levels), len(b_levels)
    plots: dict[Hashable, dict[int, float]] = {}
    plot_a: dict[Hashable, int] = {}
    for plot, (i, j), value in zip(whole_plot, cells, y, strict=True):
        slot = plots.setdefault(plot, {})
        if j in slot:
            raise ValueError("a whole plot must hold each level of B once")
        slot[j] = value
        plot_a[plot] = i
    if any(len(slot) != b for slot in plots.values()):
        raise ValueError("a whole plot must hold every level of B")
    per_level = [sum(1 for i in plot_a.values() if i == k) for k in range(a)]
    r = per_level[0]
    if r < 2 or any(count != r for count in per_level):
        raise ValueError("balanced layout needs the same r >= 2 whole plots per A")
    grand = math.fsum(y) / len(y)
    plot_mean = {k: math.fsum(slot.values()) / b for k, slot in plots.items()}
    a_mean = [
        math.fsum(m for k, m in plot_mean.items() if plot_a[k] == i) / r
        for i in range(a)
    ]
    b_mean = [
        math.fsum(slot[j] for slot in plots.values()) / len(plots) for j in range(b)
    ]
    cell_mean = [
        [math.fsum(plots[k][j] for k in plots if plot_a[k] == i) / r for j in range(b)]
        for i in range(a)
    ]
    ss_a = b * r * math.fsum((m - grand) ** 2 for m in a_mean)
    ss_plot = b * math.fsum((plot_mean[k] - a_mean[plot_a[k]]) ** 2 for k in plots)
    ss_b = a * r * math.fsum((m - grand) ** 2 for m in b_mean)
    ss_ab = r * math.fsum(
        (cell_mean[i][j] - a_mean[i] - b_mean[j] + grand) ** 2
        for i in range(a)
        for j in range(b)
    )
    ss_e = math.fsum(
        (plots[k][j] - plot_mean[k] - cell_mean[plot_a[k]][j] + a_mean[plot_a[k]]) ** 2
        for k in plots
        for j in range(b)
    )
    df_plot, df_e = a * (r - 1), a * (r - 1) * (b - 1)
    ms_plot, ms_e = ss_plot / df_plot, ss_e / df_e
    out = []
    for name, ss, d, ms_err, df_err in (
        ("A", ss_a, a - 1, ms_plot, df_plot),
        ("B", ss_b, b - 1, ms_e, df_e),
        ("A:B", ss_ab, (a - 1) * (b - 1), ms_e, df_e),
    ):
        statistic = (ss / d) / ms_err
        out.append(
            ClassicalSplitPlotTest(
                name, d, df_err, statistic, f_sf(statistic, d, df_err)
            )
        )
    return tuple(out)


# ======================================================================
# Second-order carryover and extra-period crossover designs
# ======================================================================


@_equation("EQ-MEAS-DOE-053")
@_scientific_method(
    "uncertis.extra_period_design",
    operation="measurement.design.crossover_period_extension",
)
def extra_period_design(design: CrossoverDesign) -> CrossoverDesign:
    """Return the design with its last period repeated as an extra period.

    Args:
        design: A crossover design (for example a Williams design).

    Returns:
        A design with one more period in which every subject receives the
        treatment of the previous period.

    References:
        [EQ-MEAS-DOE-053]. No mathematical equation is evaluated.

    """
    sequences = tuple((*seq, seq[-1]) for seq in design.sequences)
    return CrossoverDesign(
        design.treatments, sequences, f"{design.name}, last period repeated"
    )


@_equation("EQ-MEAS-DOE-053")
@_scientific_method(
    "uncertis.complete_permutation_design",
    operation="measurement.design.crossover_construction",
)
def complete_permutation_design(treatments: int) -> CrossoverDesign:
    """Return the design with every order of the treatments once.

    Args:
        treatments: Number of treatments, 2 to 6.

    Returns:
        ``t!`` sequences of ``t`` periods. Every ordered pair of different
        treatments occurs ``(t - 1)!`` times at lag 1 and ``(t - 2)!`` times
        (``t >= 3``) at every larger lag, by symmetry.

    Raises:
        TypeError: If ``treatments`` is not an integer.
        ValueError: If ``treatments`` is outside 2 to 6.

    References:
        [EQ-MEAS-DOE-053]. No mathematical equation is evaluated.

    """
    if isinstance(treatments, bool) or not isinstance(treatments, int):
        raise TypeError("treatments must be an integer")
    if not 2 <= treatments <= 6:
        raise ValueError("the complete design is built for 2 to 6 treatments")
    sequences = tuple(itertools.permutations(range(treatments)))
    return CrossoverDesign(
        treatments, sequences, f"all orders of {treatments} treatments"
    )


@dataclass(frozen=True)
class LagBalance:
    """Counts of ordered treatment pairs ``lag`` periods apart.

    Args:
        lag: The distance in periods (1 or more).
        counts: ``counts[a][b]`` is the number of (subject, period) pairs in
            which treatment ``a`` is given ``lag`` periods before ``b``.
        off_diagonal_count: The common count of the ordered pairs of
            different treatments, or ``None`` when they differ.
        diagonal_counts: ``counts[a][a]`` for every treatment.
        balanced: Whether ``off_diagonal_count`` is not ``None``.

    References:
        [EQ-MEAS-DOE-053].

    """

    lag: int
    counts: tuple[tuple[int, ...], ...]
    off_diagonal_count: int | None
    diagonal_counts: tuple[int, ...]
    balanced: bool


@_equation("EQ-MEAS-DOE-030")
@_equation("EQ-MEAS-DOE-053")
@_scientific_method(
    "uncertis.lag_balance", operation="measurement.design.crossover_lag_balance"
)
def lag_balance(design: CrossoverDesign, lag: int = 1) -> LagBalance:
    """Count the ordered pairs of treatments ``lag`` periods apart.

    Args:
        design: The sequences.
        lag: Distance in periods, at least one and below the number of
            periods.

    Returns:
        The count matrix and the balance of its off-diagonal.

    Raises:
        TypeError: If ``lag`` is not an integer.
        ValueError: If ``lag`` is outside ``1 .. periods - 1``.

    Equation:
        [EQ-MEAS-DOE-053].

    References:
        [EQ-MEAS-DOE-030]. The counting is derived here.

    """
    if isinstance(lag, bool) or not isinstance(lag, int):
        raise TypeError("lag must be an integer")
    if not 1 <= lag < design.periods:
        raise ValueError("lag must lie between 1 and periods - 1")
    t = design.treatments
    counts = [[0] * t for _ in range(t)]
    for seq in design.sequences:
        for j in range(lag, len(seq)):
            counts[seq[j - lag]][seq[j]] += 1
    off = {counts[a][b] for a in range(t) for b in range(t) if a != b}
    common = next(iter(off)) if len(off) == 1 else None
    return LagBalance(
        lag=lag,
        counts=tuple(tuple(row) for row in counts),
        off_diagonal_count=common,
        diagonal_counts=tuple(counts[a][a] for a in range(t)),
        balanced=common is not None,
    )


@_equation("EQ-MEAS-DOE-052")
def _completed_factor(
    inverse: Sequence[Sequence[Fraction]], offset: int, t: int
) -> tuple[tuple[Fraction, ...], ...]:
    """Return the covariance factor of a complete sum-to-zero effect vector.

    Args:
        inverse: Inverse of the normal-equation matrix.
        offset: Column of the first free coordinate of the effect.
        t: Number of treatments.

    Returns:
        ``T C T'`` with ``T`` the sum-to-zero completion and ``C`` the
        ``(t - 1) x (t - 1)`` block of the inverse.

    References:
        [EQ-MEAS-DOE-052]. The completion is derived here.

    """
    completion = [
        [Fraction(int(i == j)) for j in range(t - 1)] for i in range(t - 1)
    ] + [[Fraction(-1)] * (t - 1)]
    block = [
        [inverse[offset + a][offset + b] for b in range(t - 1)] for a in range(t - 1)
    ]
    tc = [
        [
            sum((completion[i][k] * block[k][j] for k in range(t - 1)), Fraction(0))
            for j in range(t - 1)
        ]
        for i in range(t)
    ]
    return tuple(
        tuple(
            sum((tc[i][k] * completion[j][k] for k in range(t - 1)), Fraction(0))
            for j in range(t)
        )
        for i in range(t)
    )


@dataclass(frozen=True)
class CrossoverCarryoverFit:
    """Least-squares fit of a crossover model with carryover up to order 2.

    The model is ``y = mu + s_i + p_j + tau_d(i,j) + lambda_d(i,j-1) +
    nu_d(i,j-2) + e`` with every effect set summing to zero; the ``lambda``
    term is dropped for ``max_order < 1`` and the ``nu`` term for
    ``max_order < 2`` [EQ-MEAS-DOE-052].

    Args:
        max_order: Highest carryover order in the model (0, 1 or 2).
        mu: Overall mean.
        subject: Subject effects (sum zero).
        period: Period effects (sum zero).
        direct: Direct effects ``tau``.
        carryover1: First-order carryover effects ``lambda`` (empty for
            ``max_order = 0``).
        carryover2: Second-order carryover effects ``nu`` (empty unless
            ``max_order = 2``).
        df: Residual degrees of freedom.
        sigma2: Residual mean square, or ``None`` when ``df = 0``.
        direct_factor: Covariance factor of ``direct`` (``t x t``).
        carryover1_factor: Covariance factor of ``carryover1`` (empty when
            not in the model).
        carryover2_factor: Covariance factor of ``carryover2`` (empty when
            not in the model).
        residuals: Residuals, one row per subject.

    References:
        [EQ-MEAS-DOE-052].

    """

    max_order: int
    mu: float
    subject: tuple[float, ...]
    period: tuple[float, ...]
    direct: tuple[float, ...]
    carryover1: tuple[float, ...]
    carryover2: tuple[float, ...]
    df: int
    sigma2: float | None
    direct_factor: tuple[tuple[Fraction, ...], ...]
    carryover1_factor: tuple[tuple[Fraction, ...], ...]
    carryover2_factor: tuple[tuple[Fraction, ...], ...]
    residuals: tuple[tuple[float, ...], ...]

    @_equation("EQ-MEAS-DOE-052")
    def difference(self, kind: str, a: int, b: int) -> tuple[float, Fraction]:
        """Return the estimate of an effect difference and its variance factor.

        Args:
            kind: ``"direct"``, ``"carryover1"`` or ``"carryover2"``.
            a: First treatment.
            b: Second treatment.

        Returns:
            The estimate of ``effect_a - effect_b`` and ``v`` with
            ``Var = sigma^2 v`` (exact).

        Raises:
            ValueError: If ``kind`` is unknown, the effect is not in the
                model, or an index is out of range.

        References:
            [EQ-MEAS-DOE-052].

        """
        pools = {
            "direct": (self.direct, self.direct_factor),
            "carryover1": (self.carryover1, self.carryover1_factor),
            "carryover2": (self.carryover2, self.carryover2_factor),
        }
        if kind not in pools:
            raise ValueError("kind must be 'direct', 'carryover1' or 'carryover2'")
        values, factor = pools[kind]
        if not values:
            raise ValueError(f"{kind} is not in this model")
        if not (0 <= a < len(values) and 0 <= b < len(values)):
            raise ValueError("treatment index out of range")
        variance = factor[a][a] + factor[b][b] - 2 * factor[a][b]
        return values[a] - values[b], variance


@_equation("EQ-MEAS-DOE-031")
@_equation("EQ-MEAS-DOE-052")
@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.analyze_crossover_carryover",
    operation="measurement.design.crossover_carryover_analysis",
)
def analyze_crossover_carryover(
    design: CrossoverDesign,
    responses: Sequence[Sequence[float]],
    *,
    max_order: int = 2,
) -> CrossoverCarryoverFit:
    """Fit direct and first- and second-order carryover effects by least squares.

    Observations in period ``j`` carry the first-order carryover of the
    treatment of period ``j - 1`` (``j >= 1``) and the second-order
    carryover of the treatment of period ``j - 2`` (``j >= 2``). The
    normal-equation matrix has integer entries and is inverted in exact
    rational arithmetic, so non-estimability is detected exactly and the
    variance factors are exact [EQ-MEAS-DOE-052]. With ``max_order = 1`` the
    fit equals :func:`uncertis.measurement.design.analyze_crossover`.

    Args:
        design: Sequences of the subjects.
        responses: One row of responses per subject, one value per period.
        max_order: 0, 1 or 2.

    Returns:
        :class:`CrossoverCarryoverFit`.

    Raises:
        TypeError: If ``max_order`` is not an integer.
        ValueError: If ``max_order`` is not 0, 1 or 2, the responses do not
            match the design or are not finite, or the effects are not all
            estimable.

    Equation:
        [EQ-MEAS-DOE-052].

    References:
        [REF-MONTGOMERY-2017]. The model is the one of [EQ-MEAS-DOE-031]
        extended by a second-order term, derived here.

    """
    if isinstance(max_order, bool) or not isinstance(max_order, int):
        raise TypeError("max_order must be an integer")
    if max_order not in (0, 1, 2):
        raise ValueError("max_order must be 0, 1 or 2")
    t, n_sub, n_per = design.treatments, design.subjects, design.periods
    if len(responses) != n_sub or any(len(r) != n_per for r in responses):
        raise ValueError("responses must have one row per subject and period")
    y: list[float] = []
    rows: list[list[int]] = []
    for i, seq in enumerate(design.sequences):
        for j, treatment in enumerate(seq):
            value = float(responses[i][j])
            if not math.isfinite(value):
                raise ValueError("responses must be finite")
            row = [1, *_effect_row(i, n_sub), *_effect_row(j, n_per)]
            row += _effect_row(treatment, t)
            if max_order >= 1:
                row += _effect_row(seq[j - 1] if j >= 1 else None, t)
            if max_order >= 2:
                row += _effect_row(seq[j - 2] if j >= 2 else None, t)
            rows.append(row)
            y.append(value)
    p = len(rows[0])
    if len(rows) <= p - 1 or n_sub < 2 or n_per < 2:
        raise ValueError("too few observations for the crossover model")
    xtx = [
        [Fraction(sum(r[a] * r[b] for r in rows)) for b in range(p)] for a in range(p)
    ]
    inverse = _invert(xtx)
    if inverse is None:
        raise ValueError("the effects are not all estimable in this design")
    xty = [sum(r[a] * v for r, v in zip(rows, y, strict=True)) for a in range(p)]
    beta = [sum(float(inverse[a][b]) * xty[b] for b in range(p)) for a in range(p)]
    fitted = [sum(c * b for c, b in zip(r, beta, strict=True)) for r in rows]
    resid = [v - f for v, f in zip(y, fitted, strict=True)]
    df = len(rows) - p
    sigma2 = sum(e * e for e in resid) / df if df > 0 else None
    o_s = 1
    o_p = o_s + (n_sub - 1)
    o_d = o_p + (n_per - 1)
    o_1 = o_d + (t - 1)
    o_2 = o_1 + (t - 1) * int(max_order >= 1)
    end = o_2 + (t - 1) * int(max_order >= 2)

    def complete(first: int, last: int) -> tuple[float, ...]:
        """Complete a sum-to-zero vector from its free coordinates.

        Args:
            first: Column of the first free coordinate.
            last: Column after the last free coordinate.

        Returns:
            All coordinates, summing to zero (empty when ``first == last``).

        References:
            [EQ-MEAS-DOE-052]. No other equation is evaluated.

        """
        if first == last:
            return ()
        free = beta[first:last]
        return (*free, -sum(free))

    empty: tuple[tuple[Fraction, ...], ...] = ()
    grid = tuple(tuple(resid[i * n_per : (i + 1) * n_per]) for i in range(n_sub))
    return CrossoverCarryoverFit(
        max_order=max_order,
        mu=beta[0],
        subject=complete(o_s, o_p),
        period=complete(o_p, o_d),
        direct=complete(o_d, o_1),
        carryover1=complete(o_1, o_2),
        carryover2=complete(o_2, end),
        df=df,
        sigma2=sigma2,
        direct_factor=_completed_factor(inverse, o_d, t),
        carryover1_factor=_completed_factor(inverse, o_1, t)
        if max_order >= 1
        else empty,
        carryover2_factor=_completed_factor(inverse, o_2, t)
        if max_order >= 2
        else empty,
        residuals=grid,
    )
