"""Unbalanced gauge studies, Shewhart charts, agreement and noninferiority.

Four extensions of the measurement-system analysis in
:mod:`uncertis.measurement.quality_control.msa`:

- the crossed part x operator gauge study with unequal replicates or missing
  cells, fitted by REML with Satterthwaite-type chi-square intervals for
  every variance component [EQ-MEAS-MSA-006];
- Shewhart control charts (X-bar/R, X-bar/S, individuals/moving range) whose
  bias-correction constants ``c4``, ``d2`` and ``d3`` are computed (a gamma
  function and numerical integration of the normal range distribution),
  never tabulated [EQ-MEAS-MSA-007], [EQ-MEAS-MSA-008], with the run rules
  of Western Electric type as an option [EQ-MEAS-MSA-009];
- limits of agreement between two methods with repeated paired readings when
  the true value changes between the readings of one individual
  [EQ-MEAS-MSA-010], the sibling of the constant-true-value version in
  :mod:`uncertis.measurement.comparison.proficiency`;
- a noninferiority test of a difference of means against a predeclared
  margin [EQ-MEAS-INT-007] and a random-effects meta-analysis report with
  the between-study variance, the prediction interval and ``I^2``
  [EQ-MEAS-INT-008], built on :func:`uncertis.measurement.consensus_value`.

Not implemented here: Kenward-Roger degrees of freedom, and bootstrap and Bayesian
intervals for the variance components of an unbalanced study. Modified large-sample
(Graybill-Wang) intervals, a parametric bootstrap of the balanced crossed study, EWMA
and CUSUM monitors, Phase II charts and a confidence interval for the between-study
variance are in :mod:`uncertis.measurement.quality_control.msa_intervals`; Bayesian
variance components and run lengths of charts with estimated limits are in
:mod:`uncertis.measurement.quality_control.msa_bayes_arl`.

References:
    [REF-SATTERTHWAITE-1946], [REF-PATTERSON-THOMPSON-1971],
    [REF-SEARLE-CASELLA-MCCULLOCH-1992], [REF-SHEWHART-1931],
    [REF-WESTERN-ELECTRIC-1956], [REF-BLAND-ALTMAN-2007],
    [REF-SCHUIRMANN-1987], [REF-DERSIMONIAN-LAIRD-1986],
    [REF-HIGGINS-THOMPSON-2002], [REF-HIGGINS-THOMPSON-SPIEGELHALTER-2009].

"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._scalar import fsum_mean as _mean
from uncertis.measurement.quality_control.interlaboratory import (
    ConsensusFit,
    consensus_value,
)
from uncertis.measurement.quality_control.msa import crossed_gauge_study
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.distributions import ChiSquare, Normal, StudentT
from uncertis.stats.inference.regression.mixed_models import (
    fit_linear_mixed_model,
    random_effect,
)

__all__ = [
    "ChartConstants",
    "ChartLimits",
    "NoninferiorityResult",
    "RandomEffectsMeta",
    "RuleSignal",
    "ShewhartChart",
    "UnbalancedGaugeStudy",
    "VarianceInterval",
    "VaryingTruthAgreement",
    "c4_constant",
    "chart_constants",
    "d2_constant",
    "d3_constant",
    "individuals_chart",
    "noninferiority_from_samples",
    "noninferiority_test",
    "random_effects_meta",
    "repeated_agreement_varying_truth",
    "unbalanced_gauge_study",
    "western_electric_signals",
    "xbar_r_chart",
    "xbar_s_chart",
]

_NORMAL = Normal(0.0, 1.0)
_SQRT2 = math.sqrt(2.0)
_BOUNDARY_RATIO = 1e-4
_MAX_SUBGROUP = 200


# ----------------------------------------------------------------- helpers


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _real(value: float, name: str) -> float:
    """Validate a finite real number.

    Args:
        value: Value to validate.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return require_finite_real(value, name=name)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive(value: float, name: str) -> float:
    """Validate a finite strictly positive real number.

    Args:
        value: Value to validate.
        name: Argument name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not strictly positive.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    result = _real(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


@_equation("EQ-MEAS-MSA-008")
def _sample_variance(values: Sequence[float]) -> float:
    """Return the sample variance with divisor ``n - 1``.

    Args:
        values: At least two values.

    Returns:
        ``sum((v - mean)^2) / (n - 1)``.

    References:
        [EQ-MEAS-MSA-008].

    """
    m = _mean(values)
    return math.fsum((v - m) ** 2 for v in values) / (len(values) - 1)


# ----------------------------------------- unbalanced gauge study (REML)

_COMPONENT_NAMES = ("repeatability", "interaction", "operator", "part")


@dataclass(frozen=True)
class VarianceInterval:
    """Estimate and interval of one variance component or combination.

    Args:
        estimate: REML estimate (non-negative).
        standard_error: Square root of the diagonal element of the inverse
            REML information; ``nan`` for a boundary component.
        dof: Satterthwaite degrees of freedom
            ``2 (estimate / standard_error)^2``; ``nan`` at the boundary.
        lower: Lower limit; ``0`` for a boundary component.
        upper: Upper limit; ``nan`` when the component is at the boundary
            (no interval of this family exists there).
        level: Two-sided confidence level.
        method: Name of the interval construction.

    References:
        [EQ-MEAS-MSA-006], [REF-SATTERTHWAITE-1946].

    """

    estimate: float
    standard_error: float
    dof: float
    lower: float
    upper: float
    level: float
    method: str


@dataclass(frozen=True)
class UnbalancedGaugeStudy:
    """REML fit of a crossed part x operator study with replicates.

    Args:
        n_observations: Number of readings.
        n_parts: Number of parts.
        n_operators: Number of operators.
        n_cells: Number of part-operator cells with data.
        balanced: Whether every cell exists and has the same replicates.
        components: REML variances ``"repeatability"``, ``"interaction"``,
            ``"operator"`` and ``"part"``; REML keeps them non-negative, so
            a component whose moment estimate would be negative sits at
            zero.
        boundary: Names of the components at the boundary of the parameter
            space.
        intervals: One :class:`VarianceInterval` per component.
        grr_variance: ``repeatability + operator + interaction``.
        grr_interval: Interval for ``grr_variance``.
        part_variance: The ``part`` component.
        covariance: Inverse restricted information of the components that
            are not at the boundary, in the order of ``active``.
        active: Component names the covariance refers to.
        grand_mean: Generalized least-squares mean.
        anova_components: Unconstrained method-of-moments components of
            :func:`uncertis.measurement.crossed_gauge_study` when the design
            is balanced with at least two replicates, else ``None``.
        converged: Whether the REML optimizer met its tolerance.
        level: Confidence level of the intervals.
        notes: Statements that belong next to the result.

    References:
        [EQ-MEAS-MSA-006], [EQ-MEAS-MSA-001].

    """

    n_observations: int
    n_parts: int
    n_operators: int
    n_cells: int
    balanced: bool
    components: dict[str, float]
    boundary: tuple[str, ...]
    intervals: dict[str, VarianceInterval]
    grr_variance: float
    grr_interval: VarianceInterval
    part_variance: float
    covariance: tuple[tuple[float, ...], ...]
    active: tuple[str, ...]
    grand_mean: float
    anova_components: dict[str, float] | None
    converged: bool
    level: float
    notes: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-MSA-002")
    def percent_contribution(self) -> float:
        """Return the gauge share of the total variance, in per cent.

        Returns:
            ``100 grr_variance / (grr_variance + part_variance)``.

        References:
            [EQ-MEAS-MSA-002].

        """
        return 100.0 * self.grr_variance / (self.grr_variance + self.part_variance)

    @property
    @_equation("EQ-MEAS-MSA-002")
    def percent_study_variation(self) -> float:
        """Return the gauge share of the total standard deviation, in per cent.

        Returns:
            ``100 sqrt(grr_variance / (grr_variance + part_variance))``.

        References:
            [EQ-MEAS-MSA-002].

        """
        return 100.0 * math.sqrt(
            self.grr_variance / (self.grr_variance + self.part_variance)
        )


@_equation("EQ-MEAS-MSA-006")
def _index_labels(labels: Sequence[Hashable]) -> list[int]:
    """Index the distinct labels in order of first appearance.

    Args:
        labels: Hashable labels.

    Returns:
        One integer per label.

    References:
        [EQ-MEAS-MSA-006]. No mathematical equation is evaluated.

    """
    seen: dict[Hashable, int] = {}
    return [seen.setdefault(label, len(seen)) for label in labels]


@_equation("EQ-MEAS-MSA-006")
def _group_sums(
    matrix: Sequence[Sequence[float]],
    rows: Sequence[int],
    cols: Sequence[int],
    n_rows: int,
    n_cols: int,
) -> list[list[float]]:
    """Sum the entries of a matrix over pairs of groups.

    Args:
        matrix: Square matrix ``M``.
        rows: Group of each row.
        cols: Group of each column.
        n_rows: Number of row groups.
        n_cols: Number of column groups.

    Returns:
        The matrix ``Z_a' M Z_b`` for the indicator matrices of the groups.

    References:
        [EQ-MEAS-MSA-006].

    """
    out = [[0.0] * n_cols for _ in range(n_rows)]
    for i, row in enumerate(matrix):
        target = out[rows[i]]
        for j, value in enumerate(row):
            target[cols[j]] += value
    return out


@_equation("EQ-MEAS-MSA-006")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _reml_information(
    groups: dict[str, list[int]], variances: dict[str, float], n: int
) -> tuple[list[str], list[list[float]]]:
    """Return the REML information matrix of the variance components.

    Args:
        groups: Group index of every reading for each random term, with the
            key ``"repeatability"`` ignored (its groups are the readings).
        variances: Variance of each component to include (the residual
            under ``"repeatability"``).
        n: Number of readings.

    Returns:
        The component names in order and the matrix
        ``F_kl = 1/2 tr(P V_k P V_l)`` with ``V_k = Z_k Z_k'``.

    Raises:
        ValueError: If the marginal covariance is not positive definite.

    References:
        [EQ-MEAS-MSA-006], [REF-PATTERSON-THOMPSON-1971].

    """
    names = [name for name in _COMPONENT_NAMES if name in variances]
    covariance = [[0.0] * n for _ in range(n)]
    for name in names:
        if name == "repeatability":
            for i in range(n):
                covariance[i][i] += variances[name]
            continue
        g = groups[name]
        v = variances[name]
        for i in range(n):
            row = covariance[i]
            for j in range(n):
                if g[i] == g[j]:
                    row[j] += v
    inverse = inverse_spd(tuple(tuple(r) for r in covariance))
    w = [math.fsum(row) for row in inverse]
    total = math.fsum(w)
    m = [[inverse[i][j] - w[i] * w[j] / total for j in range(n)] for i in range(n)]
    everyone = list(range(n))
    group_of = {
        name: (everyone if name == "repeatability" else groups[name]) for name in names
    }
    sizes = {name: max(group_of[name]) + 1 for name in names}
    k = len(names)
    info = [[0.0] * k for _ in range(k)]
    for a in range(k):
        for b in range(a, k):
            na, nb = names[a], names[b]
            block = _group_sums(m, group_of[na], group_of[nb], sizes[na], sizes[nb])
            value = 0.5 * math.fsum(x * x for row in block for x in row)
            info[a][b] = value
            info[b][a] = value
    return names, info


@_equation("EQ-MEAS-MSA-006")
@_source("REF-SATTERTHWAITE-1946", where=None, relation="background")
def _satterthwaite_interval(
    estimate: float, variance: float, level: float
) -> VarianceInterval:
    """Build the chi-square interval for a variance combination.

    Args:
        estimate: Positive estimate.
        variance: Approximate variance of the estimate.
        level: Two-sided confidence level.

    Returns:
        The interval ``nu e / chi2_(1-a/2, nu)`` to ``nu e / chi2_(a/2, nu)``
        with ``nu = 2 e^2 / variance``; ``nan`` limits when the variance is
        not positive.

    References:
        [EQ-MEAS-MSA-006], [REF-SATTERTHWAITE-1946].

    """
    method = "Satterthwaite chi-square on the REML information"
    if not (variance > 0.0 and estimate > 0.0):
        return VarianceInterval(
            estimate, math.nan, math.nan, math.nan, math.nan, level, method
        )
    nu = 2.0 * estimate * estimate / variance
    dist = ChiSquare(nu)
    alpha = 1.0 - level
    lower = nu * estimate / dist.quantile(1.0 - alpha / 2.0)
    upper = nu * estimate / dist.quantile(alpha / 2.0)
    return VarianceInterval(
        estimate, math.sqrt(variance), nu, lower, upper, level, method
    )


@_equation("EQ-MEAS-MSA-006")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. No source passage was verified "
        "for this crossed unbalanced REML fit and its variance component "
        "diagnostics."
    ),
)
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.unbalanced_gauge_study",
    operation="measurement.gauge_study.crossed_reml_components",
)
def unbalanced_gauge_study(
    parts: Sequence[Hashable],
    operators: Sequence[Hashable],
    values: Sequence[float],
    *,
    level: float = 0.95,
) -> UnbalancedGaugeStudy:
    """Fit a crossed part x operator gauge study by REML, balanced or not.

    The model is ``y = mu + P_i + O_j + PO_ij + e`` with independent random
    effects and a single fixed mean. Cells may have different numbers of
    replicates or be missing. The fit reuses
    :func:`uncertis.stats.inference.fit_linear_mixed_model`; the interval for each
    component is of Satterthwaite type: the estimate is treated as a scaled
    chi-square variable whose degrees of freedom ``2 e^2 / Var(e)`` follow
    from the inverse restricted information matrix, computed here. A
    component at the boundary (estimate zero, which REML uses instead of a
    negative moment estimate) has the lower limit zero and no upper limit
    from this construction; the information is then computed without it.
    Balanced designs are also evaluated by the ANOVA of
    :func:`uncertis.measurement.crossed_gauge_study` and the two are
    compared in ``notes``. The information matrix is dense in the number of
    readings, so studies are meant to have at most a few hundred readings.

    Args:
        parts: Part label of each reading.
        operators: Operator label of each reading.
        values: The readings.
        level: Two-sided confidence level of the intervals.

    Returns:
        The REML components, their intervals and the gauge ratios.

    Raises:
        ValueError: If the lengths differ, there are fewer than two parts
            or operators, no cell has two readings, a reading is not
            finite, or the gauge variance is zero.

    Equation:
        [EQ-MEAS-MSA-006].

    References:
        [REF-SATTERTHWAITE-1946], [REF-PATTERSON-THOMPSON-1971],
        [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    conf = require_probability(level, name="level")
    y = [_real(v, "reading") for v in values]
    n = len(y)
    if len(parts) != n or len(operators) != n:
        raise ValueError("parts, operators and values must have the same length")
    p_index = _index_labels(parts)
    o_index = _index_labels(operators)
    n_parts, n_ops = max(p_index) + 1, max(o_index) + 1
    if n_parts < 2 or n_ops < 2:
        raise ValueError("at least two parts and two operators are required")
    cell_labels = list(zip(p_index, o_index, strict=True))
    c_index = _index_labels(cell_labels)
    counts = Counter(c_index)
    if max(counts.values()) < 2:
        raise ValueError("no cell has two readings: repeatability is not estimable")
    balanced = len(counts) == n_parts * n_ops and len(set(counts.values())) == 1
    fit = fit_linear_mixed_model(
        [[1.0]] * n,
        y,
        [
            random_effect(p_index, name="part"),
            random_effect(o_index, name="operator"),
            random_effect(c_index, name="interaction"),
        ],
        method="REML",
        denominator_df="asymptotic",
        tolerance=1e-10,
    )
    sd = fit.residual_sd
    components = {
        "repeatability": fit.residual_variance,
        "part": fit.variance_components[0].covariance[0][0],
        "operator": fit.variance_components[1].covariance[0][0],
        "interaction": fit.variance_components[2].covariance[0][0],
    }
    components = {name: max(components[name], 0.0) for name in _COMPONENT_NAMES}
    boundary = tuple(
        name
        for name in _COMPONENT_NAMES
        if name != "repeatability"
        and math.sqrt(components[name]) < _BOUNDARY_RATIO * sd
    )
    for name in boundary:
        components[name] = 0.0
    grr = (
        components["repeatability"] + components["operator"] + components["interaction"]
    )
    if not grr > 0.0:
        raise ValueError("the gauge variance is zero; the ratios are undefined")
    groups = {"part": p_index, "operator": o_index, "interaction": c_index}
    included = {k: v for k, v in components.items() if k not in boundary}
    names, info = _reml_information(groups, included, n)
    covariance = inverse_spd(tuple(tuple(r) for r in info))
    position = {name: i for i, name in enumerate(names)}
    intervals: dict[str, VarianceInterval] = {}
    for name in _COMPONENT_NAMES:
        if name in boundary:
            intervals[name] = VarianceInterval(
                0.0,
                math.nan,
                math.nan,
                0.0,
                math.nan,
                conf,
                "boundary: no Satterthwaite interval",
            )
        else:
            i = position[name]
            intervals[name] = _satterthwaite_interval(
                components[name], covariance[i][i], conf
            )
    in_grr = [
        position[k]
        for k in ("repeatability", "operator", "interaction")
        if k in position
    ]
    var_grr = math.fsum(covariance[i][j] for i in in_grr for j in in_grr)
    grr_interval = _satterthwaite_interval(grr, var_grr, conf)
    anova: dict[str, float] | None = None
    notes: list[str] = []
    if balanced and counts[0] >= 2:
        box: list[list[list[float]]] = [
            [[] for _ in range(n_ops)] for _ in range(n_parts)
        ]
        for pi, oi, v in zip(p_index, o_index, y, strict=True):
            box[pi][oi].append(v)
        anova = dict(crossed_gauge_study(box).components)
        negative = [k for k, v in anova.items() if v < 0.0]
        if negative:
            notes.append(
                "balanced design with a negative moment estimate ("
                + ", ".join(negative)
                + "): REML sets it to zero and the other components differ "
                "from the ANOVA estimates"
            )
        else:
            notes.append(
                "balanced design with no negative moment estimate: REML "
                "reproduces the ANOVA components"
            )
    if boundary:
        notes.append("components at the boundary: " + ", ".join(boundary))
    if not fit.converged:
        notes.append("the REML optimizer did not meet its tolerance")
    return UnbalancedGaugeStudy(
        n_observations=n,
        n_parts=n_parts,
        n_operators=n_ops,
        n_cells=len(counts),
        balanced=balanced,
        components=components,
        boundary=boundary,
        intervals=intervals,
        grr_variance=grr,
        grr_interval=grr_interval,
        part_variance=components["part"],
        covariance=tuple(tuple(r) for r in covariance),
        active=tuple(names),
        grand_mean=fit.coefficients[0],
        anova_components=anova,
        converged=fit.converged,
        level=conf,
        notes=tuple(notes),
    )


# ------------------------------------- control-chart bias-correction constants


@cache
@_equation("EQ-MEAS-MSA-007")
def _gauss_legendre(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the nodes and weights of the Gauss-Legendre rule on ``[-1, 1]``.

    Args:
        order: Number of nodes.

    Returns:
        Nodes and weights, found by Newton iteration on the Legendre
        polynomial.

    References:
        [EQ-MEAS-MSA-007]. The rule is the standard Newton construction.

    """
    nodes: list[float] = []
    weights: list[float] = []
    for i in range(order):
        x = math.cos(math.pi * (i + 0.75) / (order + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, order + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = order * (x * p1 - p0) / (x * x - 1.0)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-15:
                break
        p0, p1 = 1.0, x
        for k in range(2, order + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = order * (x * p1 - p0) / (x * x - 1.0)
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return tuple(nodes), tuple(weights)


@_equation("EQ-MEAS-MSA-007")
def _composite_gl(
    f: Callable[[float], float], lower: float, upper: float, panels: int, order: int
) -> float:
    """Integrate a smooth function by a composite Gauss-Legendre rule.

    Args:
        f: Integrand.
        lower: Lower limit.
        upper: Upper limit.
        panels: Number of equal subintervals.
        order: Nodes per subinterval.

    Returns:
        The approximate integral.

    References:
        [EQ-MEAS-MSA-007]. No other equation is evaluated.

    """
    nodes, weights = _gauss_legendre(order)
    h = (upper - lower) / panels
    total = 0.0
    for p in range(panels):
        mid = lower + (p + 0.5) * h
        half = 0.5 * h
        total += half * math.fsum(
            w * f(mid + half * x) for x, w in zip(nodes, weights, strict=True)
        )
    return total


@_equation("EQ-MEAS-MSA-007")
def _check_subgroup_size(n: int) -> int:
    """Validate a subgroup size.

    Args:
        n: Candidate size.

    Returns:
        The size as an integer.

    Raises:
        TypeError: If ``n`` is not an integer.
        ValueError: If ``n`` is outside ``[2, 200]``.

    References:
        [EQ-MEAS-MSA-007]. No mathematical equation is evaluated.

    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("the subgroup size must be an integer")
    if not 2 <= n <= _MAX_SUBGROUP:
        raise ValueError(f"the subgroup size must lie in [2, {_MAX_SUBGROUP}]")
    return n


@_equation("EQ-MEAS-MSA-007")
@_source(
    "REF-NIST-DLMF-GAMMA",
    where="Section 5.2(i), Eq. (5.2.1)",
    review="locator_checked",
    relation="background",
    note=(
        "Defines the gamma factors in the exact expectation of a normal sample "
        "standard deviation. The chi-square expectation is a statistical "
        "derivation."
    ),
)
@_scientific_method(
    "uncertis.c4_constant",
    operation="measurement.quality_control.control_chart_constant",
)
def c4_constant(n: int) -> float:
    """Return ``c4(n) = E[s] / sigma`` for normal samples of size ``n``.

    Args:
        n: Subgroup size, at least 2.

    Returns:
        ``sqrt(2 / (n - 1)) Gamma(n / 2) / Gamma((n - 1) / 2)``, evaluated
        through the log-gamma function.

    Raises:
        ValueError: If ``n`` is outside ``[2, 200]``.

    Equation:
        [EQ-MEAS-MSA-007].

    References:
        [REF-NIST-DLMF-GAMMA].

    """
    size = _check_subgroup_size(n)
    return math.sqrt(2.0 / (size - 1)) * math.exp(
        math.lgamma(size / 2.0) - math.lgamma((size - 1) / 2.0)
    )


@cache
@_equation("EQ-MEAS-MSA-007")
@_source("REF-DAVID-NAGARAJA-2003", where=None, relation="background")
def _range_moments(n: int) -> tuple[float, float]:
    """Return ``E[W]`` and ``E[W^2]`` of the range of ``n`` standard normals.

    Args:
        n: Sample size.

    Returns:
        ``(d2, E[W^2])``. ``d2`` integrates ``1 - Phi^n - (1 - Phi)^n``;
        ``E[W^2]`` integrates ``2 w (1 - F_W(w))`` with the distribution
        function ``F_W(w) = n int phi(x) [Phi(x + w) - Phi(x)]^(n - 1) dx``.

    References:
        [EQ-MEAS-MSA-007], [REF-DAVID-NAGARAJA-2003].

    """

    def tail(x: float) -> float:
        """Return ``1 - Phi(x)^n - (1 - Phi(x))^n`` for ``x >= 0``.

        Args:
            x: Non-negative abscissa.

        Returns:
            The probability that the sample straddles ``-x`` and ``x``
            incompletely, in a form without cancellation.

        References:
            [EQ-MEAS-MSA-007].

        """
        q = 0.5 * math.erfc(x / _SQRT2)
        return -math.expm1(n * math.log1p(-q)) - q**n

    d2 = 2.0 * _composite_gl(tail, 0.0, 12.0, 12, 24)

    def survival(w: float) -> float:
        """Return ``P(W > w)``, the upper tail of the range.

        Args:
            w: Non-negative range.

        Returns:
            ``1 - F_W(w)``.

        References:
            [EQ-MEAS-MSA-007].

        """

        def inner(x: float) -> float:
            """Return the integrand of ``F_W(w)`` at ``x``.

            Args:
                x: Position of the smallest observation.

            Returns:
                ``phi(x) [Phi(x + w) - Phi(x)]^(n - 1)``.

            References:
                [EQ-MEAS-MSA-007].

            """
            gap = 0.5 * (math.erfc(-(x + w) / _SQRT2) - math.erfc(-x / _SQRT2))
            return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi) * gap ** (n - 1)

        return 1.0 - n * _composite_gl(inner, -9.0, 9.0, 9, 24)

    second = 2.0 * _composite_gl(lambda w: w * survival(w), 0.0, 14.0, 14, 20)
    return d2, second


@_equation("EQ-MEAS-MSA-007")
@_source("REF-DAVID-NAGARAJA-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.d2_constant", operation="measurement.control_chart.range_constant"
)
def d2_constant(n: int) -> float:
    """Return ``d2(n) = E[R] / sigma`` for the range of ``n`` normal values.

    Args:
        n: Subgroup size, at least 2.

    Returns:
        ``int (1 - Phi(x)^n - (1 - Phi(x))^n) dx`` over the real line, by
        composite Gauss-Legendre quadrature.

    Raises:
        ValueError: If ``n`` is outside ``[2, 200]``.

    Equation:
        [EQ-MEAS-MSA-007].

    References:
        [REF-DAVID-NAGARAJA-2003].

    """
    return _range_moments(_check_subgroup_size(n))[0]


@_equation("EQ-MEAS-MSA-007")
@_source("REF-DAVID-NAGARAJA-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.d3_constant",
    operation="measurement.quality_control.control_chart_constant",
)
def d3_constant(n: int) -> float:
    """Return ``d3(n) = sd(R) / sigma`` for the range of ``n`` normal values.

    Args:
        n: Subgroup size, at least 2.

    Returns:
        ``sqrt(E[R^2] - d2^2)`` with ``E[R^2]`` integrated from the
        distribution function of the range.

    Raises:
        ValueError: If ``n`` is outside ``[2, 200]``.

    Equation:
        [EQ-MEAS-MSA-007].

    References:
        [REF-DAVID-NAGARAJA-2003].

    """
    d2, second = _range_moments(_check_subgroup_size(n))
    return math.sqrt(second - d2 * d2)


@dataclass(frozen=True)
class ChartConstants:
    """Bias-correction constants and chart factors for a subgroup size.

    Args:
        n: Subgroup size.
        sigma_multiplier: Half-width of the limits in standard errors.
        c4: ``E[s] / sigma``.
        d2: ``E[R] / sigma``.
        d3: ``sd(R) / sigma``.
        a2: ``k / (d2 sqrt(n))``, the X-bar/R factor (``A2``).
        a3: ``k / (c4 sqrt(n))``, the X-bar/S factor (``A3``).
        range_lower: ``max(0, 1 - k d3 / d2)`` (``D3``).
        range_upper: ``1 + k d3 / d2`` (``D4``).
        s_lower: ``max(0, 1 - k sqrt(1 - c4^2) / c4)`` (``B3``).
        s_upper: ``1 + k sqrt(1 - c4^2) / c4`` (``B4``).

    References:
        [EQ-MEAS-MSA-007], [EQ-MEAS-MSA-008].

    """

    n: int
    sigma_multiplier: float
    c4: float
    d2: float
    d3: float
    a2: float
    a3: float
    range_lower: float
    range_upper: float
    s_lower: float
    s_upper: float


@_equation("EQ-MEAS-MSA-007")
@_equation("EQ-MEAS-MSA-008")
@_source("REF-SHEWHART-1931", where=None, relation="background")
@_scientific_method(
    "uncertis.chart_constants",
    operation="measurement.quality_control.control_chart_constant",
)
def chart_constants(n: int, sigma_multiplier: float = 3.0) -> ChartConstants:
    """Compute ``c4``, ``d2``, ``d3`` and the chart factors for size ``n``.

    Args:
        n: Subgroup size, at least 2.
        sigma_multiplier: Positive half-width of the limits in standard
            errors (3 for the usual three-sigma limits).

    Returns:
        The constants and the factors derived from them.

    Raises:
        ValueError: If ``n`` or the multiplier is invalid.

    Equation:
        [EQ-MEAS-MSA-007], [EQ-MEAS-MSA-008].

    References:
        [REF-SHEWHART-1931].

    """
    k = _positive(sigma_multiplier, "sigma_multiplier")
    c4 = c4_constant(n)
    d2 = d2_constant(n)
    d3 = d3_constant(n)
    s_ratio = math.sqrt(1.0 - c4 * c4) / c4
    return ChartConstants(
        n=n,
        sigma_multiplier=k,
        c4=c4,
        d2=d2,
        d3=d3,
        a2=k / (d2 * math.sqrt(n)),
        a3=k / (c4 * math.sqrt(n)),
        range_lower=max(0.0, 1.0 - k * d3 / d2),
        range_upper=1.0 + k * d3 / d2,
        s_lower=max(0.0, 1.0 - k * s_ratio),
        s_upper=1.0 + k * s_ratio,
    )


# ------------------------------------------------------------ run rules


@dataclass(frozen=True)
class RuleSignal:
    """One run-rule signal.

    Args:
        rule: Rule number 1 to 4 (see :func:`western_electric_signals`).
        index: Position of the point at which the rule is satisfied.
        side: ``"above"`` or ``"below"`` the center line.

    References:
        [EQ-MEAS-MSA-009].

    """

    rule: int
    index: int
    side: str


@_equation("EQ-MEAS-MSA-009")
@_source("REF-SHEWHART-1931", where=None, relation="background")
@_source("REF-WESTERN-ELECTRIC-1956", where=None, relation="background")
@_scientific_method(
    "uncertis.western_electric_signals",
    operation="measurement.control_chart.run_rule_signals",
)
def western_electric_signals(
    values: Sequence[float],
    center: float,
    sigma: float,
    *,
    rules: Sequence[int] = (1, 2, 3, 4),
    run_length: int = 8,
) -> tuple[RuleSignal, ...]:
    """Apply run rules of Western Electric type to a sequence of points.

    Zones are measured in standard errors ``sigma`` of the plotted statistic
    from ``center``. The rules, in the form commonly stated (the handbook
    was not read), are: 1, one point beyond 3 sigma; 2, two of three
    consecutive points beyond 2 sigma on the same side; 3, four of five
    consecutive points beyond 1 sigma on the same side; 4, ``run_length``
    consecutive points on the same side of the center. A point exactly on a
    boundary does not count. The count of points that satisfy a rule is
    not an error rate: the rules together raise the false-alarm rate of the
    chart.

    Args:
        values: Plotted statistics in time order.
        center: Center line.
        sigma: Standard error of the plotted statistic, positive.
        rules: Rule numbers to apply, a subset of 1 to 4.
        run_length: Length of the one-sided run of rule 4 (8 here; other
            conventions use 7 or 9).

    Returns:
        Signals ordered by index and rule.

    Raises:
        ValueError: If ``sigma`` is not positive, a rule number is unknown
            or ``run_length`` is below 2.

    Equation:
        [EQ-MEAS-MSA-009].

    References:
        [REF-WESTERN-ELECTRIC-1956], [REF-SHEWHART-1931].

    """
    c = _real(center, "center")
    s = _positive(sigma, "sigma")
    wanted = set(rules)
    if not wanted <= {1, 2, 3, 4}:
        raise ValueError("rules must be a subset of 1, 2, 3, 4")
    if isinstance(run_length, bool) or not isinstance(run_length, int):
        raise TypeError("run_length must be an integer")
    if run_length < 2:
        raise ValueError("run_length must be at least 2")
    z = [(_real(v, "value") - c) / s for v in values]
    out: list[RuleSignal] = []
    for i in range(len(z)):
        for side, sign in (("above", 1.0), ("below", -1.0)):
            signed = [sign * v for v in z[: i + 1]]
            here = signed[-1]
            if 1 in wanted and here > 3.0:
                out.append(RuleSignal(1, i, side))
            if 2 in wanted and here > 2.0:
                if sum(1 for v in signed[-3:] if v > 2.0) >= 2:
                    out.append(RuleSignal(2, i, side))
            if 3 in wanted and here > 1.0:
                if sum(1 for v in signed[-5:] if v > 1.0) >= 4:
                    out.append(RuleSignal(3, i, side))
            if 4 in wanted and len(signed) >= run_length:
                if all(v > 0.0 for v in signed[-run_length:]):
                    out.append(RuleSignal(4, i, side))
    return tuple(sorted(out, key=lambda r: (r.index, r.rule, r.side)))


# --------------------------------------------------------- Shewhart charts


@dataclass(frozen=True)
class ChartLimits:
    """One panel of a control chart: the points, the center and the limits.

    Args:
        statistic: Name of the plotted statistic.
        values: Plotted points.
        center: Center line.
        lcl: Lower control limit (zero where the statistic is non-negative
            and the formula goes below zero).
        ucl: Upper control limit.
        sigma: One standard error of the statistic, used for the zones.
        signals: Indices of the points strictly outside the limits.

    References:
        [EQ-MEAS-MSA-008].

    """

    statistic: str
    values: tuple[float, ...]
    center: float
    lcl: float
    ucl: float
    sigma: float
    signals: tuple[int, ...]


@dataclass(frozen=True)
class ShewhartChart:
    """A Shewhart chart pair with estimated (Phase I) limits.

    Args:
        kind: ``"xbar-r"``, ``"xbar-s"`` or ``"individuals-mr"``.
        subgroup_size: Subgroup size (the span of the moving range for the
            individuals chart).
        n_subgroups: Number of plotted subgroups or individual values.
        sigma_multiplier: Half-width of the limits in standard errors.
        sigma_hat: Estimated process standard deviation.
        location: Panel of subgroup means (or individual values).
        dispersion: Panel of ranges, standard deviations or moving ranges.
        constants: The :class:`ChartConstants` used.
        rule_signals: Run-rule signals on the location panel, empty unless
            requested.

    References:
        [EQ-MEAS-MSA-008], [EQ-MEAS-MSA-009].

    """

    kind: str
    subgroup_size: int
    n_subgroups: int
    sigma_multiplier: float
    sigma_hat: float
    location: ChartLimits
    dispersion: ChartLimits
    constants: ChartConstants
    rule_signals: tuple[RuleSignal, ...]


@_equation("EQ-MEAS-MSA-008")
def _outside(values: Sequence[float], lcl: float, ucl: float) -> tuple[int, ...]:
    """Return the indices of points strictly outside the limits.

    Args:
        values: Plotted points.
        lcl: Lower limit.
        ucl: Upper limit.

    Returns:
        Indices with ``value < lcl`` or ``value > ucl``.

    References:
        [EQ-MEAS-MSA-008]. No other equation is evaluated.

    """
    return tuple(i for i, v in enumerate(values) if v < lcl or v > ucl)


@_equation("EQ-MEAS-MSA-008")
def _subgroup_matrix(subgroups: Sequence[Sequence[float]]) -> list[list[float]]:
    """Validate equal-size subgroups of finite readings.

    Args:
        subgroups: Readings of each subgroup.

    Returns:
        The subgroups as lists.

    Raises:
        ValueError: If fewer than two subgroups are given or the sizes
            differ.

    References:
        [EQ-MEAS-MSA-008]. No mathematical equation is evaluated.

    """
    rows = [[_real(v, "reading") for v in group] for group in subgroups]
    if len(rows) < 2:
        raise ValueError("at least two subgroups are required")
    size = len(rows[0])
    if any(len(r) != size for r in rows):
        raise ValueError("all subgroups must have the same size")
    _check_subgroup_size(size)
    return rows


@_equation("EQ-MEAS-MSA-008")
def _location_panel(
    means: Sequence[float],
    center: float,
    sigma: float,
    name: str,
    k: float,
) -> ChartLimits:
    """Build the location panel.

    Args:
        means: Plotted subgroup means or individual values.
        center: Center line.
        sigma: Standard error of one plotted point.
        name: Statistic name.
        k: Half-width in standard errors.

    Returns:
        The panel with its signals.

    References:
        [EQ-MEAS-MSA-008].

    """
    lcl, ucl = center - k * sigma, center + k * sigma
    return ChartLimits(
        name, tuple(means), center, lcl, ucl, sigma, _outside(means, lcl, ucl)
    )


@_equation("EQ-MEAS-MSA-008")
def _dispersion_panel(
    values: Sequence[float], center: float, sigma: float, name: str, k: float
) -> ChartLimits:
    """Build a dispersion panel with limits truncated at zero.

    Args:
        values: Plotted ranges, standard deviations or moving ranges.
        center: Center line.
        sigma: Standard deviation of one plotted point.
        name: Statistic name.
        k: Half-width in standard errors.

    Returns:
        The panel with its signals.

    References:
        [EQ-MEAS-MSA-008].

    """
    lcl, ucl = max(0.0, center - k * sigma), center + k * sigma
    return ChartLimits(
        name, tuple(values), center, lcl, ucl, sigma, _outside(values, lcl, ucl)
    )


@_equation("EQ-MEAS-MSA-008")
@_equation("EQ-MEAS-MSA-009")
@_source("REF-SHEWHART-1931", where=None, relation="background")
@_scientific_method(
    "uncertis.xbar_r_chart", operation="measurement.control_chart.shewhart_limits"
)
def xbar_r_chart(
    subgroups: Sequence[Sequence[float]],
    *,
    sigma_multiplier: float = 3.0,
    run_rules: bool = False,
    run_length: int = 8,
) -> ShewhartChart:
    """Build an X-bar and R chart from rational subgroups (Phase I).

    The process standard deviation is estimated as ``Rbar / d2`` and the
    limits of the means are ``grand mean +- k sigma_hat / sqrt(n)``; those of
    the range are ``Rbar +- k d3 sigma_hat``, cut at zero. Estimating the
    limits from the plotted data, and the uncertainty of that estimate, are
    not accounted for.

    Args:
        subgroups: Equal-size subgroups of at least two readings.
        sigma_multiplier: Half-width of the limits in standard errors.
        run_rules: Whether to also apply the run rules to the means.
        run_length: Run length of rule 4 when ``run_rules`` is set.

    Returns:
        The chart.

    Raises:
        ValueError: If the subgroups are unequal, fewer than two, or a
            range is zero for every subgroup.

    Equation:
        [EQ-MEAS-MSA-008], [EQ-MEAS-MSA-009].

    References:
        [REF-SHEWHART-1931].

    """
    k = _positive(sigma_multiplier, "sigma_multiplier")
    rows = _subgroup_matrix(subgroups)
    n = len(rows[0])
    const = chart_constants(n, k)
    means = [_mean(r) for r in rows]
    ranges = [max(r) - min(r) for r in rows]
    grand, rbar = _mean(means), _mean(ranges)
    if not rbar > 0.0:
        raise ValueError("the mean range is zero; the limits are degenerate")
    sigma_hat = rbar / const.d2
    se = sigma_hat / math.sqrt(n)
    location = _location_panel(means, grand, se, "mean", k)
    dispersion = _dispersion_panel(ranges, rbar, const.d3 * sigma_hat, "range", k)
    signals = (
        western_electric_signals(means, grand, se, run_length=run_length)
        if run_rules
        else ()
    )
    return ShewhartChart(
        "xbar-r", n, len(rows), k, sigma_hat, location, dispersion, const, signals
    )


@_equation("EQ-MEAS-MSA-008")
@_equation("EQ-MEAS-MSA-009")
@_source("REF-SHEWHART-1931", where=None, relation="background")
@_scientific_method(
    "uncertis.xbar_s_chart", operation="measurement.control_chart.shewhart_limits"
)
def xbar_s_chart(
    subgroups: Sequence[Sequence[float]],
    *,
    sigma_multiplier: float = 3.0,
    run_rules: bool = False,
    run_length: int = 8,
) -> ShewhartChart:
    """Build an X-bar and S chart from rational subgroups (Phase I).

    The process standard deviation is estimated as ``sbar / c4``; the limits
    of the means are ``grand mean +- k sbar / (c4 sqrt(n))`` and those of the
    standard deviation ``sbar +- k sbar sqrt(1 - c4^2) / c4``, cut at zero.

    Args:
        subgroups: Equal-size subgroups of at least two readings.
        sigma_multiplier: Half-width of the limits in standard errors.
        run_rules: Whether to also apply the run rules to the means.
        run_length: Run length of rule 4 when ``run_rules`` is set.

    Returns:
        The chart.

    Raises:
        ValueError: If the subgroups are unequal, fewer than two, or every
            subgroup has zero standard deviation.

    Equation:
        [EQ-MEAS-MSA-008], [EQ-MEAS-MSA-009].

    References:
        [REF-SHEWHART-1931].

    """
    k = _positive(sigma_multiplier, "sigma_multiplier")
    rows = _subgroup_matrix(subgroups)
    n = len(rows[0])
    const = chart_constants(n, k)
    means = [_mean(r) for r in rows]
    sds = [math.sqrt(_sample_variance(r)) for r in rows]
    grand, sbar = _mean(means), _mean(sds)
    if not sbar > 0.0:
        raise ValueError("the mean standard deviation is zero")
    sigma_hat = sbar / const.c4
    se = sigma_hat / math.sqrt(n)
    location = _location_panel(means, grand, se, "mean", k)
    dispersion = _dispersion_panel(
        sds, sbar, sigma_hat * math.sqrt(1.0 - const.c4**2), "standard deviation", k
    )
    signals = (
        western_electric_signals(means, grand, se, run_length=run_length)
        if run_rules
        else ()
    )
    return ShewhartChart(
        "xbar-s", n, len(rows), k, sigma_hat, location, dispersion, const, signals
    )


@_equation("EQ-MEAS-MSA-008")
@_equation("EQ-MEAS-MSA-009")
@_source("REF-SHEWHART-1931", where=None, relation="background")
@_scientific_method(
    "uncertis.individuals_chart", operation="measurement.control_chart.shewhart_limits"
)
def individuals_chart(
    values: Sequence[float],
    *,
    span: int = 2,
    sigma_multiplier: float = 3.0,
    run_rules: bool = False,
    run_length: int = 8,
) -> ShewhartChart:
    """Build an individuals and moving-range chart (Phase I).

    The moving range of span ``w`` is the range of ``w`` consecutive values;
    ``sigma_hat = MRbar / d2(w)``. The limits of the individuals are
    ``mean +- k sigma_hat`` and those of the moving range
    ``MRbar +- k d3(w) sigma_hat``, cut at zero. Consecutive moving ranges
    overlap and are dependent; the limits are the usual ones and ignore
    this. Serial correlation of the values themselves is not examined.

    Args:
        values: At least ``span + 1`` individual values in time order.
        span: Number of consecutive values in a moving range, at least 2.
        sigma_multiplier: Half-width of the limits in standard errors.
        run_rules: Whether to also apply the run rules to the values.
        run_length: Run length of rule 4 when ``run_rules`` is set.

    Returns:
        The chart; the dispersion signals index the moving ranges, which
        start at the value of index ``span - 1``.

    Raises:
        ValueError: If there are too few values or every moving range is
            zero.

    Equation:
        [EQ-MEAS-MSA-008], [EQ-MEAS-MSA-009].

    References:
        [REF-SHEWHART-1931].

    """
    k = _positive(sigma_multiplier, "sigma_multiplier")
    x = [_real(v, "value") for v in values]
    const = chart_constants(span, k)
    if len(x) < span + 1:
        raise ValueError("at least span + 1 values are required")
    moving = [
        max(x[i : i + span]) - min(x[i : i + span]) for i in range(len(x) - span + 1)
    ]
    center, mrbar = _mean(x), _mean(moving)
    if not mrbar > 0.0:
        raise ValueError("the mean moving range is zero; the limits are degenerate")
    sigma_hat = mrbar / const.d2
    location = _location_panel(x, center, sigma_hat, "individual", k)
    dispersion = _dispersion_panel(
        moving, mrbar, const.d3 * sigma_hat, "moving range", k
    )
    signals = (
        western_electric_signals(x, center, sigma_hat, run_length=run_length)
        if run_rules
        else ()
    )
    return ShewhartChart(
        "individuals-mr",
        span,
        len(x),
        k,
        sigma_hat,
        location,
        dispersion,
        const,
        signals,
    )


# ------------------ repeated-measures limits of agreement, varying truth


@dataclass(frozen=True)
class VaryingTruthAgreement:
    """Limits of agreement when the true value varies within an individual.

    Args:
        n_subjects: Number of individuals ``I``.
        n_pairs: Total number of paired readings ``N``.
        multiplier: Factor ``k`` of the limits.
        bias_weighting: ``"subject"`` (mean of the individual mean
            differences) or ``"observation"`` (mean of all differences).
        bias: Estimated bias.
        bias_se: Cluster-level standard error of the bias.
        bias_interval: Student-t interval on ``I - 1`` degrees of freedom.
        naive_bias_interval: Interval that treats all ``N`` differences as
            independent (too narrow with clustering).
        between_variance_raw: Unconstrained moment estimate of the variance
            of the individual mean differences.
        between_variance: ``max(raw, 0)``.
        within_variance: Within-individual variance of a difference.
        difference_variance: ``between + within``, the variance of one
            paired difference of a new individual.
        limits: ``bias +- k sqrt(difference_variance)``.
        level: Confidence level of the intervals.

    References:
        [EQ-MEAS-MSA-010], [REF-BLAND-ALTMAN-2007].

    """

    n_subjects: int
    n_pairs: int
    multiplier: float
    bias_weighting: str
    bias: float
    bias_se: float
    bias_interval: tuple[float, float]
    naive_bias_interval: tuple[float, float]
    between_variance_raw: float
    between_variance: float
    within_variance: float
    difference_variance: float
    limits: tuple[float, float]
    level: float


@_equation("EQ-MEAS-MSA-010")
@_source("REF-BLAND-ALTMAN-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.repeated_agreement_varying_truth",
    operation="measurement.agreement.limits_of_agreement",
)
def repeated_agreement_varying_truth(
    subjects: Sequence[Sequence[tuple[float, float]]],
    *,
    multiplier: float = 1.96,
    level: float = 0.95,
    bias_weighting: Literal["subject", "observation"] = "subject",
) -> VaryingTruthAgreement:
    """Estimate limits of agreement from repeated pairs with a moving truth.

    Each individual contributes paired readings ``(a_ij, b_ij)`` of two
    methods taken together, so that the true value may differ from pair to
    pair within the individual and cancels in ``d_ij = a_ij - b_ij``. The
    model is ``d_ij = delta + u_i + e_ij`` with ``Var(u) = sigma_u^2`` and
    ``Var(e) = sigma_e^2``; the variance components follow from the
    unbalanced one-way ANOVA of the differences. The limits describe one
    paired difference of a new individual,
    ``bias +- k sqrt(sigma_u^2 + sigma_e^2)``. The standard error of the
    bias is computed from the individual (cluster) means, not from the
    pooled pairs. For a true value that is constant within an individual
    use :func:`uncertis.measurement.repeated_bland_altman`.

    Args:
        subjects: For each individual a list of ``(a, b)`` pairs.
        multiplier: Factor of the limits, 1.96 or 2.
        level: Confidence level of the bias intervals.
        bias_weighting: ``"subject"`` weights individuals equally;
            ``"observation"`` weights each pair equally.

    Returns:
        The bias with intervals, the variance components and the limits. A
        negative moment estimate of ``sigma_u^2`` is kept raw and the
        limits use zero.

    Raises:
        ValueError: If fewer than three individuals are given, no
            individual has two pairs, the weighting is unknown or a reading
            is not finite.

    Equation:
        [EQ-MEAS-MSA-010].

    References:
        [REF-BLAND-ALTMAN-2007].

    """
    k = _positive(multiplier, "multiplier")
    conf = require_probability(level, name="level")
    if bias_weighting not in ("subject", "observation"):
        raise ValueError("bias_weighting must be 'subject' or 'observation'")
    diffs: list[list[float]] = []
    for subject in subjects:
        row = [_real(a, "reading") - _real(b, "reading") for a, b in subject]
        if not row:
            raise ValueError("each individual needs at least one pair")
        diffs.append(row)
    big_i = len(diffs)
    if big_i < 3:
        raise ValueError("at least three individuals are required")
    sizes = [len(r) for r in diffs]
    big_n = sum(sizes)
    if big_n == big_i:
        raise ValueError("at least one individual needs two pairs")
    means = [_mean(r) for r in diffs]
    overall = math.fsum(m * s for m, s in zip(means, sizes, strict=True)) / big_n
    ss_within = math.fsum(
        (v - m) ** 2 for r, m in zip(diffs, means, strict=True) for v in r
    )
    ms_within = ss_within / (big_n - big_i)
    ms_between = math.fsum(
        s * (m - overall) ** 2 for m, s in zip(means, sizes, strict=True)
    ) / (big_i - 1)
    n0 = (big_n - math.fsum(s * s for s in sizes) / big_n) / (big_i - 1)
    raw = (ms_between - ms_within) / n0
    between = max(raw, 0.0)
    total = between + ms_within
    if bias_weighting == "subject":
        bias = _mean(means)
        se = math.sqrt(_sample_variance(means) / big_i)
    else:
        bias = overall
        se = math.sqrt(
            big_i
            / (big_i - 1)
            * math.fsum(
                (s * (m - bias) / big_n) ** 2 for m, s in zip(means, sizes, strict=True)
            )
        )
    half = float(StudentT(big_i - 1).quantile(0.5 + conf / 2.0)) * se
    flat = [v for r in diffs for v in r]
    naive_se = math.sqrt(_sample_variance(flat) / big_n)
    naive_half = float(StudentT(big_n - 1).quantile(0.5 + conf / 2.0)) * naive_se
    naive_centre = _mean(flat)
    spread = k * math.sqrt(total)
    return VaryingTruthAgreement(
        n_subjects=big_i,
        n_pairs=big_n,
        multiplier=k,
        bias_weighting=bias_weighting,
        bias=bias,
        bias_se=se,
        bias_interval=(bias - half, bias + half),
        naive_bias_interval=(naive_centre - naive_half, naive_centre + naive_half),
        between_variance_raw=raw,
        between_variance=between,
        within_variance=ms_within,
        difference_variance=total,
        limits=(bias - spread, bias + spread),
        level=conf,
    )


# ------------------------------------------------------ noninferiority


@dataclass(frozen=True)
class NoninferiorityResult:
    """One-sided test of a difference of means against a margin.

    Args:
        difference: Estimated difference ``test - reference``.
        standard_error: Standard error of the difference.
        dof: Degrees of freedom of the reference t law, ``None`` for the
            normal law.
        margin: Predeclared margin ``M > 0``.
        direction: ``"higher-is-better"`` (noninferior when the difference
            exceeds ``-M``) or ``"lower-is-better"`` (when it is below
            ``M``).
        alpha: One-sided level.
        statistic: ``(d + M) / se`` or ``(M - d) / se``.
        p_value: One-sided p-value of the null hypothesis of inferiority.
        bound: One-sided ``1 - alpha`` confidence bound, lower for
            higher-is-better and upper for lower-is-better.
        noninferior: Whether the bound lies inside the margin.
        p_two_sided: p-value of the two-sided test of a zero difference,
            kept to show that it answers another question.

    References:
        [EQ-MEAS-INT-007], [REF-SCHUIRMANN-1987].

    """

    difference: float
    standard_error: float
    dof: float | None
    margin: float
    direction: str
    alpha: float
    statistic: float
    p_value: float
    bound: float
    noninferior: bool
    p_two_sided: float


@_equation("EQ-MEAS-INT-007")
@_source("REF-SCHUIRMANN-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.noninferiority_test", operation="stats.inference.margin_noninferiority"
)
def noninferiority_test(
    difference: float,
    standard_error: float,
    margin: float,
    *,
    direction: Literal["higher-is-better", "lower-is-better"] = "higher-is-better",
    alpha: float = 0.05,
    dof: float | None = None,
) -> NoninferiorityResult:
    """Test noninferiority of a difference of means against a margin.

    For ``higher-is-better`` the null hypothesis is ``Delta <= -M`` and the
    test is the lower one-sided test at level ``alpha``; equivalently the
    one-sided ``1 - alpha`` lower confidence bound must exceed ``-M``. A
    two-sided p-value above ``alpha`` is not evidence of noninferiority, and
    rejecting inferiority says nothing about superiority. The margin is a
    scientific choice made before the data are seen.

    Args:
        difference: Estimated difference ``test - reference``.
        standard_error: Standard error of the difference, positive.
        margin: Predeclared positive margin.
        direction: Which direction is better.
        alpha: One-sided level in ``(0, 0.5)``.
        dof: Degrees of freedom of a t reference; ``None`` for the normal
            law (a known or large-sample standard error).

    Returns:
        The statistic, p-value, confidence bound and decision.

    Raises:
        ValueError: If the standard error or margin is not positive,
            ``alpha`` is outside ``(0, 0.5)``, the direction is unknown or
            ``dof`` is not positive.

    Equation:
        [EQ-MEAS-INT-007].

    References:
        [REF-SCHUIRMANN-1987].

    """
    d = _real(difference, "difference")
    se = _positive(standard_error, "standard_error")
    m = _positive(margin, "margin")
    a = require_probability(alpha, name="alpha")
    if not 0.0 < a < 0.5:
        raise ValueError("alpha must lie in (0, 0.5)")
    if direction not in ("higher-is-better", "lower-is-better"):
        raise ValueError("direction must be 'higher-is-better' or 'lower-is-better'")
    law: Normal | StudentT
    if dof is None:
        law = _NORMAL
    else:
        law = StudentT(_positive(dof, "dof"))
    quantile = float(law.quantile(1.0 - a))
    if direction == "higher-is-better":
        statistic = (d + m) / se
        bound = d - quantile * se
    else:
        statistic = (m - d) / se
        bound = d + quantile * se
    p_two = min(1.0, 2.0 * float(law.sf(abs(d) / se)))
    return NoninferiorityResult(
        difference=d,
        standard_error=se,
        dof=None if dof is None else float(dof),
        margin=m,
        direction=direction,
        alpha=a,
        statistic=statistic,
        p_value=float(law.sf(statistic)),
        bound=bound,
        noninferior=statistic > quantile,
        p_two_sided=p_two,
    )


@_equation("EQ-MEAS-INT-007")
@_source("REF-SCHUIRMANN-1987", where=None, relation="background")
@_source("REF-WELCH-1947", where=None, relation="background")
@_scientific_method(
    "uncertis.noninferiority_from_samples",
    operation="measurement.inference.noninferiority_test",
)
def noninferiority_from_samples(
    test: Sequence[float],
    reference: Sequence[float],
    margin: float,
    *,
    paired: bool = False,
    direction: Literal["higher-is-better", "lower-is-better"] = "higher-is-better",
    alpha: float = 0.05,
) -> NoninferiorityResult:
    """Test noninferiority of a mean from two samples.

    Unpaired samples use the Welch standard error
    ``sqrt(s1^2 / n1 + s2^2 / n2)`` and the Welch-Satterthwaite degrees of
    freedom; paired samples use the standard error of the mean difference
    on ``n - 1`` degrees of freedom. Normality of the means, not of the
    readings, is assumed.

    Args:
        test: Readings under the test condition.
        reference: Readings under the reference condition.
        margin: Predeclared positive margin.
        paired: Whether ``test[i]`` and ``reference[i]`` are paired.
        direction: Which direction is better.
        alpha: One-sided level.

    Returns:
        The :class:`NoninferiorityResult`.

    Raises:
        ValueError: If a sample has fewer than two values, paired samples
            differ in length, or a standard error is zero.

    Equation:
        [EQ-MEAS-INT-007].

    References:
        [REF-SCHUIRMANN-1987], [REF-WELCH-1947].

    """
    a = [_real(v, "reading") for v in test]
    b = [_real(v, "reading") for v in reference]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("each sample needs at least two readings")
    if paired:
        if len(a) != len(b):
            raise ValueError("paired samples must have the same length")
        d = [x - y for x, y in zip(a, b, strict=True)]
        n = len(d)
        var = _sample_variance(d) / n
        diff, dof = _mean(d), float(n - 1)
    else:
        va, vb = _sample_variance(a) / len(a), _sample_variance(b) / len(b)
        var = va + vb
        diff = _mean(a) - _mean(b)
        dof = var * var / (va * va / (len(a) - 1) + vb * vb / (len(b) - 1))
    if not var > 0.0:
        raise ValueError("the standard error of the difference is zero")
    return noninferiority_test(
        diff, math.sqrt(var), margin, direction=direction, alpha=alpha, dof=dof
    )


# ------------------------------------------------- random-effects meta


@dataclass(frozen=True)
class RandomEffectsMeta:
    """Random-effects meta-analysis report.

    Args:
        method: Estimator of ``tau^2`` (``"DL"``, ``"PM"``, ``"ML"`` or
            ``"REML"``); it belongs to every number below.
        k: Number of studies.
        level: Confidence level.
        effect: Pooled effect.
        standard_error: Model-based standard error of the pooled effect.
        interval: Normal interval on the model-based standard error.
        knapp_hartung_interval: ``t`` interval on ``k - 1`` degrees of
            freedom with the Knapp-Hartung standard error.
        tau2: Between-study variance used (truncated at zero).
        tau2_unconstrained: Estimate before truncation.
        tau: ``sqrt(tau2)``.
        q: Cochran's ``Q``.
        q_p_value: Upper tail of chi-square on ``k - 1`` degrees of
            freedom at ``Q``.
        i2: ``max(0, (Q - (k - 1)) / Q)``.
        prediction_interval: Interval for the effect of a new study,
            ``None`` for fewer than three studies.
        prediction_dof: ``k - 2`` when the prediction interval exists.
        fit: The underlying :class:`~uncertis.measurement.ConsensusFit`.
        notes: Warnings that belong next to the result.

    References:
        [EQ-MEAS-INT-008].

    """

    method: str
    k: int
    level: float
    effect: float
    standard_error: float
    interval: tuple[float, float]
    knapp_hartung_interval: tuple[float, float]
    tau2: float
    tau2_unconstrained: float
    tau: float
    q: float
    q_p_value: float
    i2: float
    prediction_interval: tuple[float, float] | None
    prediction_dof: int | None
    fit: ConsensusFit
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-008")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
@_source("REF-HIGGINS-THOMPSON-2002", where=None, relation="background")
@_source("REF-HIGGINS-THOMPSON-SPIEGELHALTER-2009", where=None, relation="background")
@_source("REF-KNAPP-HARTUNG-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.random_effects_meta",
    operation="measurement.meta_analysis.random_effects_pooling",
)
def random_effects_meta(
    effects: Sequence[float],
    standard_errors: Sequence[float],
    *,
    method: Literal["DL", "PM", "ML", "REML"] = "DL",
    level: float = 0.95,
) -> RandomEffectsMeta:
    """Pool study effects by a random-effects model and report heterogeneity.

    The pooled effect, its standard errors and ``tau^2`` come from
    :func:`uncertis.measurement.consensus_value`. The prediction interval
    for the true effect of a new study is
    ``mu +- t_(1 - alpha/2, k - 2) sqrt(tau^2 + u(mu)^2)``; it is wider than
    the interval of the pooled effect whenever ``tau^2 > 0`` and it needs at
    least three studies. ``I^2`` is the share of the variation in the
    effects beyond what the stated standard errors explain, from the
    fixed-effect ``Q``. With few studies ``tau^2`` and ``I^2`` are very
    uncertain; no interval for ``tau^2`` is given.

    Args:
        effects: Study effects.
        standard_errors: Their standard errors, positive.
        method: Estimator of ``tau^2``.
        level: Confidence level of the intervals.

    Returns:
        The report, with the underlying fit.

    Raises:
        ValueError: If the inputs are invalid or ``method`` is unknown.

    Equation:
        [EQ-MEAS-INT-008].

    References:
        [REF-DERSIMONIAN-LAIRD-1986], [REF-HIGGINS-THOMPSON-2002],
        [REF-HIGGINS-THOMPSON-SPIEGELHALTER-2009], [REF-KNAPP-HARTUNG-2003].

    """
    conf = require_probability(level, name="level")
    if method not in ("DL", "PM", "ML", "REML"):
        raise ValueError("method must be 'DL', 'PM', 'ML' or 'REML'")
    fit = consensus_value(effects, standard_errors, method=method)
    k = fit.size
    wald = fit.interval(conf, "normal")
    kh = fit.interval(conf, "knapp-hartung")
    notes = list(fit.notes)
    prediction: tuple[float, float] | None = None
    pdof: int | None = None
    if k >= 3:
        pdof = k - 2
        half = float(StudentT(pdof).quantile(0.5 + conf / 2.0)) * math.sqrt(
            fit.tau2 + fit.u_mu**2
        )
        prediction = (fit.mu - half, fit.mu + half)
    else:
        notes.append("fewer than three studies: no prediction interval")
    return RandomEffectsMeta(
        method=method,
        k=k,
        level=conf,
        effect=fit.mu,
        standard_error=fit.u_mu,
        interval=(wald.lower, wald.upper),
        knapp_hartung_interval=(kh.lower, kh.upper),
        tau2=fit.tau2,
        tau2_unconstrained=fit.tau2_unconstrained,
        tau=fit.tau,
        q=fit.q,
        q_p_value=float(ChiSquare(fit.dof).sf(fit.q)),
        i2=fit.i2,
        prediction_interval=prediction,
        prediction_dof=pdof,
        fit=fit,
        notes=tuple(notes),
    )
