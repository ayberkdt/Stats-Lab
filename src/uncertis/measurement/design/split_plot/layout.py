"""Split-plot factorial designs, their two error strata and randomization tests.

When some factors are hard to change, their settings are applied to whole
plots and the easy-to-change factors vary inside each whole plot. The plan
here is a replicated two-level full factorial in the whole-plot factors, and
inside every whole plot the full factorial in the sub-plot factors.
Randomization is restricted: the whole plots are put in random order, and the
sub-plot runs are put in random order within each whole plot.

Two error strata follow. Whole-plot effects are compared with the
whole-plot error, ``E[MS_W] = sigma^2 + m sigma_w^2`` with ``m`` sub-plot
runs per whole plot; sub-plot effects and their interactions with whole-plot
factors are compared with the sub-plot error ``E[MS_S] = sigma^2``
[EQ-MEAS-DOE-006]. A naive analysis that pools both errors understates the
whole-plot standard errors when ``sigma_w^2 > 0``. For a balanced plan the
analysis of variance estimator coincides with REML when the whole-plot
variance estimate is non-negative; :func:`split_plot_reml` fits the same
model through the mixed-model code, and the stratum degrees of freedom are
exact, so the Satterthwaite and Kenward-Roger corrections of an unbalanced
design are not needed here.

The randomization tests re-draw the restricted assignment: whole-plot effects
permute the whole-plot settings across whole plots, and effects involving a
sub-plot factor permute the sub-plot settings within whole plots
[EQ-MEAS-DOE-010].

References:
    [REF-JONES-NACHTSHEIM-2009], [REF-MONTGOMERY-2017].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core.random_streams import check_seed
from uncertis.measurement.design.factorial.two_level import (
    LETTERS,
    RandomizationTest,
    Row,
    column_randomization_test,
    effect_column,
    full_factorial,
)
from uncertis.stats.distributions import StudentT
from uncertis.stats.inference import (
    LinearMixedModelResult,
    fit_linear_mixed_model,
    random_effect,
)

__all__ = [
    "SplitPlotAnalysis",
    "SplitPlotEffect",
    "SplitPlotPlan",
    "analyze_split_plot",
    "randomized_split_plot",
    "split_plot_randomization_test",
    "split_plot_reml",
]


@dataclass(frozen=True)
class SplitPlotPlan:
    """A randomized split-plot factorial plan, runs in execution order.

    Args:
        whole_factors: Letters of the whole-plot (hard-to-change) factors.
        sub_factors: Letters of the sub-plot factors.
        replicates: Replications of the whole-plot factorial.
        rows: Coded settings of every run, whole-plot factors first.
        whole_plot: Whole-plot index of every run (numbered in standard
            order before randomization).
        whole_plot_order: Whole-plot indices in execution order.

    References:
        [EQ-MEAS-DOE-006], [REF-JONES-NACHTSHEIM-2009].

    """

    whole_factors: str
    sub_factors: str
    replicates: int
    rows: tuple[Row, ...]
    whole_plot: tuple[int, ...]
    whole_plot_order: tuple[int, ...]

    @property
    @_equation("EQ-MEAS-DOE-006")
    def factors(self) -> str:
        """Return all factor letters, whole-plot factors first.

        References:
            [EQ-MEAS-DOE-006]. No other equation is evaluated.

        """
        return self.whole_factors + self.sub_factors

    @property
    @_equation("EQ-MEAS-DOE-006")
    def n_runs(self) -> int:
        """Return the number of runs ``N``.

        References:
            [EQ-MEAS-DOE-006]. No other equation is evaluated.

        """
        return len(self.rows)

    @property
    @_equation("EQ-MEAS-DOE-006")
    def n_whole_plots(self) -> int:
        """Return the number of whole plots, the independent units of the top stratum.

        References:
            [EQ-MEAS-DOE-006]. No other equation is evaluated.

        """
        return len(self.whole_plot_order)

    @property
    @_equation("EQ-MEAS-DOE-006")
    def runs_per_whole_plot(self) -> int:
        """Return the number ``m`` of sub-plot runs in each whole plot.

        References:
            [EQ-MEAS-DOE-006]. No other equation is evaluated.

        """
        return self.n_runs // self.n_whole_plots

    @property
    @_equation("EQ-MEAS-DOE-006")
    def whole_plot_setting_changes(self) -> int:
        """Return how often the whole-plot settings are set in execution order.

        The first setting counts; a change between consecutive runs counts
        when any whole-plot factor differs, so two consecutive whole plots
        with the same setting need no reset.

        References:
            [EQ-MEAS-DOE-006]. No other equation is evaluated.

        """
        w = len(self.whole_factors)
        count = 0
        previous: Row | None = None
        for row in self.rows:
            setting = row[:w]
            if setting != previous:
                count += 1
            previous = setting
        return count


@_equation("EQ-MEAS-DOE-006")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=(
        "What Is a Split-Plot Design, pp. 340-341; Full Factorial Split-Plot "
        "Designs, p. 345"
    ),
    review="equation_read",
    relation="background",
    note=(
        "Specifies random assignment of treatments to whole plots and separate "
        "assignment of subplots within each whole plot. Seed handling is local."
    ),
)
@_scientific_method(
    "uncertis.randomized_split_plot", operation="measurement.design.split_plot_layout"
)
def randomized_split_plot(
    whole_factors: int,
    sub_factors: int,
    replicates: int,
    seed: int | RandomStream,
) -> SplitPlotPlan:
    """Generate a seeded, restricted-randomization split-plot plan.

    Args:
        whole_factors: Number of whole-plot factors ``w >= 1``.
        sub_factors: Number of sub-plot factors ``s >= 1``.
        replicates: Replications ``r >= 1`` of the whole-plot factorial.
        seed: Integer seed or stream (``None`` is refused).

    Returns:
        The plan: whole plots in random order, and inside each whole plot
        the sub-plot runs in random order.

    Raises:
        TypeError: If ``seed`` is ``None`` or a size is not an integer.
        ValueError: If a size is out of range.

    References:
        [EQ-MEAS-DOE-006], [REF-JONES-NACHTSHEIM-2009].

    """
    if seed is None:
        raise TypeError("a randomized plan needs an explicit seed")
    for label, value in (
        ("whole_factors", whole_factors),
        ("sub_factors", sub_factors),
        ("replicates", replicates),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be an integer")
        if value < 1:
            raise ValueError(f"{label} must be at least one")
    if whole_factors + sub_factors > len(LETTERS):
        raise ValueError("too many factors")
    letters = LETTERS[: whole_factors + sub_factors]
    whole_settings = full_factorial(whole_factors)
    sub_settings = full_factorial(sub_factors)
    n_whole = len(whole_settings) * replicates
    stream = resolve_stream(seed)
    order = list(range(n_whole))
    stream.child("split-plot-whole").generator().shuffle(order)
    rows: list[Row] = []
    plots: list[int] = []
    for plot in order:
        inner = list(range(len(sub_settings)))
        stream.child("split-plot-sub", plot).generator().shuffle(inner)
        setting = whole_settings[plot % len(whole_settings)]
        for index in inner:
            rows.append(setting + sub_settings[index])
            plots.append(plot)
    return SplitPlotPlan(
        letters[:whole_factors],
        letters[whole_factors:],
        replicates,
        tuple(rows),
        tuple(plots),
        tuple(order),
    )


@dataclass(frozen=True)
class SplitPlotEffect:
    """One factorial effect of a split-plot analysis.

    Args:
        word: Effect word, for example ``"AB"``.
        stratum: ``"whole-plot"`` or ``"sub-plot"``.
        effect: High-minus-low effect.
        coefficient: Regression coefficient (half the effect).
        standard_error: Standard error of the effect from its own stratum.
        degrees_of_freedom: Error degrees of freedom of that stratum.
        statistic: ``effect / standard_error``.
        p_value: Two-sided p-value of the t statistic.
        naive_standard_error: Standard error if both strata were pooled into
            one error (shown for comparison; wrong for whole-plot effects).

    References:
        [EQ-MEAS-DOE-006], [REF-JONES-NACHTSHEIM-2009].

    """

    word: str
    stratum: str
    effect: float
    coefficient: float
    standard_error: float
    degrees_of_freedom: int
    statistic: float
    p_value: float
    naive_standard_error: float


@dataclass(frozen=True)
class SplitPlotAnalysis:
    """Two-stratum analysis of a balanced split-plot factorial.

    Args:
        effects: Every factorial effect with its stratum and standard error.
        ms_whole_error: Whole-plot error mean square (per run), an estimate
            of ``sigma^2 + m sigma_w^2``.
        ms_sub_error: Sub-plot error mean square, an estimate of
            ``sigma^2``.
        df_whole: Whole-plot error degrees of freedom ``2^w (r - 1)``.
        df_sub: Sub-plot error degrees of freedom ``2^w (2^s - 1)(r - 1)``.
        variance_sub: ``sigma^2`` estimate.
        variance_whole_unclipped: ``(MS_W - MS_S) / m``, possibly negative.
        variance_whole: The same, truncated at zero.
        naive_degrees_of_freedom: Pooled error degrees of freedom.

    References:
        [EQ-MEAS-DOE-006], [REF-JONES-NACHTSHEIM-2009].

    """

    effects: tuple[SplitPlotEffect, ...]
    ms_whole_error: float
    ms_sub_error: float
    df_whole: int
    df_sub: int
    variance_sub: float
    variance_whole_unclipped: float
    variance_whole: float
    naive_degrees_of_freedom: int

    @_equation("EQ-MEAS-DOE-006")
    def effect(self, word: str) -> SplitPlotEffect:
        """Return one effect by its word.

        Args:
            word: Effect word in canonical letter order.

        Returns:
            The effect.

        Raises:
            KeyError: If the word is not an effect of the design.

        References:
            [EQ-MEAS-DOE-006]. No other equation is evaluated.

        """
        for item in self.effects:
            if item.word == word:
                return item
        raise KeyError(word)


@_equation("EQ-MEAS-DOE-001")
def _all_words(letters: str) -> list[str]:
    """List every non-empty effect word of the factors, by order then letters.

    Args:
        letters: Factor letters.

    Returns:
        Words ordered by length and then by position.

    References:
        [EQ-MEAS-DOE-001]. No other equation is evaluated.

    """
    return [
        "".join(c)
        for size in range(1, len(letters) + 1)
        for c in itertools.combinations(letters, size)
    ]


@_equation("EQ-MEAS-DOE-006")
def _check_plan(plan: SplitPlotPlan, response: Sequence[float]) -> list[float]:
    """Validate the plan balance and the response length.

    Args:
        plan: Plan to analyse.
        response: Responses in execution order.

    Returns:
        The responses as floats.

    Raises:
        ValueError: If the plan has one replicate (no whole-plot error) or
            the response length differs from the number of runs.

    References:
        [EQ-MEAS-DOE-006]. No other equation is evaluated.

    """
    if plan.replicates < 2:
        raise ValueError(
            "a split-plot analysis needs at least two replicates of the whole-plot"
            " factorial: with one there is no whole-plot error"
        )
    y = [require_finite_real(v, name="response") for v in response]
    if len(y) != plan.n_runs:
        raise ValueError("one response per run, in execution order, is required")
    return y


@_equation("EQ-MEAS-DOE-006")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Analysis of Split-Plot Experiments, Table 11 and Eq. (9), pp. 354-356",
    review="equation_read",
    relation="background",
    note=(
        "Gives appropriate error strata for fixed-effect tests and the balanced "
        "variance-component mean squares. The implementation computes these "
        "from cell and group totals."
    ),
)
@_scientific_method(
    "uncertis.analyze_split_plot", operation="measurement.design.split_plot_analysis"
)
def analyze_split_plot(
    plan: SplitPlotPlan, response: Sequence[float]
) -> SplitPlotAnalysis:
    """Analyse a balanced split-plot factorial with its two error strata.

    Effects are ``2 x^T y / N`` for the orthogonal ``+-1`` columns. A
    whole-plot effect (a word of whole-plot letters only) has variance
    ``4 E[MS_W] / N``; every other effect has variance ``4 sigma^2 / N``
    [EQ-MEAS-DOE-006]. Mean squares are computed from the whole-plot means
    (top stratum) and the within-whole-plot variation (bottom stratum).

    Args:
        plan: A plan from :func:`randomized_split_plot` (at least two
            replicates).
        response: Responses in the plan's execution order.

    Returns:
        The effects, mean squares and variance components.

    Raises:
        ValueError: On one replicate or a response of the wrong length.

    References:
        [EQ-MEAS-DOE-006], [REF-JONES-NACHTSHEIM-2009].

    """
    y = _check_plan(plan, response)
    n, m = plan.n_runs, plan.runs_per_whole_plot
    w_len = len(plan.whole_factors)
    mean = math.fsum(y) / n
    totals: dict[int, float] = {}
    for plot, value in zip(plan.whole_plot, y, strict=True):
        totals[plot] = totals.get(plot, 0.0) + value
    ss_total = math.fsum((v - mean) ** 2 for v in y)
    ss_top = m * math.fsum((t / m - mean) ** 2 for t in totals.values())
    ss_bottom = ss_total - ss_top
    coefficients: dict[str, float] = {}
    for word in _all_words(plan.factors):
        column = effect_column(plan.rows, word, plan.factors)
        coefficients[word] = (
            math.fsum(c * v for c, v in zip(column, y, strict=True)) / n
        )
    is_whole = {w: all(c in plan.whole_factors for c in w) for w in coefficients}
    explained_top = math.fsum(n * b * b for w, b in coefficients.items() if is_whole[w])
    explained_bottom = math.fsum(
        n * b * b for w, b in coefficients.items() if not is_whole[w]
    )
    r = plan.replicates
    df_whole = 2**w_len * (r - 1)
    df_sub = df_whole * (m - 1)
    sse_top = max(ss_top - explained_top, 0.0)
    sse_bottom = max(ss_bottom - explained_bottom, 0.0)
    ms_whole = sse_top / df_whole
    ms_sub = sse_bottom / df_sub
    pooled_df = df_whole + df_sub
    naive_variance = (sse_top + sse_bottom) / pooled_df
    unclipped = (ms_whole - ms_sub) / m
    effects = []
    for word, b in coefficients.items():
        whole = is_whole[word]
        variance = ms_whole if whole else ms_sub
        dof = df_whole if whole else df_sub
        effect = 2.0 * b
        se = math.sqrt(4.0 * variance / n)
        stat = effect / se if se > 0.0 else math.copysign(math.inf, effect)
        p_value = (
            2.0 * StudentT(float(dof)).sf(abs(stat)) if math.isfinite(stat) else 0.0
        )
        effects.append(
            SplitPlotEffect(
                word,
                "whole-plot" if whole else "sub-plot",
                effect,
                b,
                se,
                dof,
                stat,
                p_value,
                math.sqrt(4.0 * naive_variance / n),
            )
        )
    return SplitPlotAnalysis(
        tuple(effects),
        ms_whole,
        ms_sub,
        df_whole,
        df_sub,
        ms_sub,
        unclipped,
        max(unclipped, 0.0),
        pooled_df,
    )


@_equation("EQ-MEAS-DOE-006")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="The General Case: Restricted Maximum Likelihood Estimation, pp. 357-359",
    review="locator_checked",
    relation="background",
    note=(
        "Discusses REML for the unbalanced split-plot mixed model. Profiling "
        "and the library's numerical treatment of the boundary are separate."
    ),
)
@_source(
    "REF-PATTERSON-THOMPSON-1971",
    where="Section 3, Eq. (8)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def split_plot_reml(
    plan: SplitPlotPlan, response: Sequence[float]
) -> LinearMixedModelResult:
    """Fit the split-plot model by REML with a random whole-plot intercept.

    The fixed effects are the intercept and every factorial effect column
    (regression coefficients, half the high-minus-low effects), and the
    whole plot is the grouping factor of the random intercept
    [EQ-MEAS-DOE-006]. For a balanced plan the coefficient standard errors
    equal those of :func:`analyze_split_plot` divided by two whenever the
    whole-plot variance estimate is positive.

    Args:
        plan: A plan from :func:`randomized_split_plot` (at least two
            replicates).
        response: Responses in the plan's execution order.

    Returns:
        The mixed-model fit; coefficient names are ``(Intercept)`` and the
        effect words.

    Raises:
        ValueError: On one replicate or a response of the wrong length.

    References:
        [EQ-MEAS-DOE-006], [REF-PATTERSON-THOMPSON-1971, Section 3, Eq. (8)],
        [REF-JONES-NACHTSHEIM-2009].

    """
    y = _check_plan(plan, response)
    words = _all_words(plan.factors)
    columns = [effect_column(plan.rows, w, plan.factors) for w in words]
    design = [(1.0, *(col[i] for col in columns)) for i in range(plan.n_runs)]
    term = random_effect(plan.whole_plot, name="whole plot")
    return fit_linear_mixed_model(
        design,
        y,
        term,
        method="REML",
        column_names=["(Intercept)", *words],
        denominator_df="asymptotic",
        tolerance=1e-10,
    )


@_equation("EQ-MEAS-DOE-010")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=(
        "What Is a Split-Plot Design, pp. 340-341; Full Factorial Split-Plot "
        "Designs, p. 345"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Supports the two assignment strata used for restricted permutations. "
        "The null test and finite-sampling p-value correction are outside these "
        "design guidelines."
    ),
)
@_source("REF-PHIPSON-SMYTH-2010", where=None, relation="background")
@_scientific_method(
    "uncertis.split_plot_randomization_test",
    operation="stats.inference.randomization_test",
)
def split_plot_randomization_test(
    plan: SplitPlotPlan,
    response: Sequence[float],
    word: str,
    *,
    alternative: str = "two-sided",
    max_exact: int = 200_000,
    draws: int = 20_000,
    seed: int | RandomStream | None = None,
) -> RandomizationTest:
    """Randomization test of a split-plot effect that follows the restriction.

    For a word of whole-plot letters only, the whole-plot settings are
    permuted across whole plots and the whole-plot means are the units. For a
    word with a sub-plot letter, the column is permuted within each whole
    plot, which preserves the whole-plot effects and tests the sub-plot
    terms against the sub-plot randomization [EQ-MEAS-DOE-010]. The
    sharp null is that the factors in the word have no effect on any unit.

    Args:
        plan: A plan from :func:`randomized_split_plot`.
        response: Responses in the plan's execution order.
        word: Effect word in the plan's factor letters.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        max_exact: Largest number of arrangements to enumerate.
        draws: Number of random draws when not exact.
        seed: Integer seed or stream, required when sampling.

    Returns:
        The test result.

    Raises:
        ValueError: If the word uses letters outside the plan or the
            response length is wrong.

    References:
        [EQ-MEAS-DOE-010], [REF-PHIPSON-SMYTH-2010],
        [REF-JONES-NACHTSHEIM-2009].

    """
    check_seed(seed)
    y = [require_finite_real(v, name="response") for v in response]
    if len(y) != plan.n_runs:
        raise ValueError("one response per run, in execution order, is required")
    letters = word.replace("I", "")
    if not letters or any(c not in plan.factors for c in letters):
        raise ValueError("the word must use factors of the plan")
    canon = "".join(c for c in plan.factors if c in letters and letters.count(c) % 2)
    if not canon:
        raise ValueError("the identity is not an effect")
    column = effect_column(plan.rows, canon, plan.factors)
    if all(c in plan.whole_factors for c in canon):
        sums: dict[int, float] = {}
        first: dict[int, float] = {}
        for plot, c, v in zip(plan.whole_plot, column, y, strict=True):
            sums[plot] = sums.get(plot, 0.0) + v
            first.setdefault(plot, c)
        plots = sorted(sums)
        return column_randomization_test(
            [first[p] for p in plots],
            [sums[p] / plan.runs_per_whole_plot for p in plots],
            alternative=alternative,
            max_exact=max_exact,
            draws=draws,
            seed=seed,
            word=canon,
        )
    return column_randomization_test(
        column,
        y,
        strata=plan.whole_plot,
        alternative=alternative,
        max_exact=max_exact,
        draws=draws,
        seed=seed,
        word=canon,
    )
