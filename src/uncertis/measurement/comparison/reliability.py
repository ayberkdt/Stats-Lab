"""Reliability and agreement coefficients for ratings.

Variance components answer how much of a continuous reading is system
noise; ratings of the same targets by several judges, and nominal or
ordinal classifications, need coefficients that say which kind of agreement
is meant:

- the six intraclass correlations of Shrout and Fleiss from the two-way mean
  squares, with F-distribution intervals [EQ-MEAS-REL-001],
  [EQ-MEAS-REL-002];
- the Spearman-Brown projection, the standard error of measurement and
  Cronbach's alpha [EQ-MEAS-REL-003];
- Cohen's kappa, linear and quadratic weighted, with a large-sample
  standard error and the prevalence and bias indices that qualify it
  [EQ-MEAS-REL-004];
- Fleiss' kappa for several raters [EQ-MEAS-REL-005];
- Krippendorff's alpha with missing ratings and the difference function
  of the scale type [EQ-MEAS-REL-006];
- the generalizability and dependability coefficients of a one-facet design
  and the number of raters a target needs [EQ-MEAS-REL-007];
- the uncertainty of a classification count that sums to a fixed total
  [EQ-MEAS-REL-008].

Every coefficient is named with its form: ``ICC(2,1)`` and ``ICC(3,1)``
differ in what they call error, and a single number without its name is not
a result.

References:
    [REF-SHROUT-FLEISS-1979], [REF-MCGRAW-WONG-1996], [REF-COHEN-1960],
    [REF-FLEISS-1971], [REF-KRIPPENDORFF-2018], [REF-CRONBACH-1951],
    [REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972], [REF-POSSOLO-2015].

"""

from __future__ import annotations

import bisect
import math
import random
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    require_probability,
    resolve_stream,
)
from uncertis.core._checks import known_labels, known_number
from uncertis.stats.distributions import FisherF

__all__ = [
    "ConstrainedCountUncertainty",
    "CohenKappa",
    "DStudy",
    "FleissKappa",
    "GeneralizabilityStudy",
    "IccEstimate",
    "IntraclassCorrelations",
    "KrippendorffAlpha",
    "cohen_kappa",
    "constrained_count_uncertainty",
    "cronbach_alpha",
    "fleiss_kappa",
    "generalizability_study",
    "intraclass_correlations",
    "krippendorff_alpha",
    "spearman_brown",
    "standard_error_of_measurement",
]

Matrix = list[list[float]]


# ------------------------------------------------------------ validation


@_equation("EQ-MEAS-REL-001")
def _rectangular(
    ratings: Sequence[Sequence[float]], *, minimum_rows: int, minimum_columns: int
) -> Matrix:
    """Validate a complete targets-by-judges matrix.

    Args:
        ratings: Rows are targets, columns are judges.
        minimum_rows: Smallest number of targets.
        minimum_columns: Smallest number of judges.

    Returns:
        The matrix as lists of floats.

    Raises:
        ValueError: If it is ragged, too small or has a non-finite value.

    References:
        [EQ-MEAS-REL-001]. No mathematical equation is evaluated.

    """
    rows = [[require_finite_real(v, name="rating") for v in r] for r in ratings]
    if len(rows) < minimum_rows:
        raise ValueError(f"at least {minimum_rows} targets are required")
    width = len(rows[0])
    if width < minimum_columns or any(len(r) != width for r in rows):
        raise ValueError(
            f"a complete matrix with at least {minimum_columns} judges is required"
        )
    return rows


@_equation("EQ-MEAS-REL-001")
@_source("REF-SHROUT-FLEISS-1979", where=None, relation="background")
def _mean_squares(rows: Matrix) -> tuple[float, float, float, float]:
    """Return the between-target, between-judge, residual and within mean squares.

    Args:
        rows: Complete targets-by-judges matrix.

    Returns:
        ``(BMS, JMS, EMS, WMS)`` of the two-way layout without replication;
        ``WMS`` pools the judge and residual sums of squares.

    References:
        [EQ-MEAS-REL-001], [REF-SHROUT-FLEISS-1979].

    """
    n = len(rows)
    k = len(rows[0])
    grand = math.fsum(math.fsum(r) for r in rows) / (n * k)
    row_means = [math.fsum(r) / k for r in rows]
    col_means = [math.fsum(rows[i][j] for i in range(n)) / n for j in range(k)]
    ss_rows = k * math.fsum((m - grand) ** 2 for m in row_means)
    ss_cols = n * math.fsum((m - grand) ** 2 for m in col_means)
    ss_total = math.fsum((v - grand) ** 2 for r in rows for v in r)
    ss_error = ss_total - ss_rows - ss_cols
    bms = ss_rows / (n - 1)
    jms = ss_cols / (k - 1)
    ems = ss_error / ((n - 1) * (k - 1))
    wms = (ss_cols + ss_error) / (n * (k - 1))
    return bms, jms, ems, wms


# ----------------------------------------------- intraclass correlations


@dataclass(frozen=True)
class IccEstimate:
    """One named intraclass correlation with its interval.

    Attributes:
        name: Form in the notation of Shrout and Fleiss, for example
            ``"ICC(2,1)"``.
        model: ``"one-way"``, ``"two-way random"`` or ``"two-way mixed"``.
        definition: ``"absolute agreement"`` or ``"consistency"``.
        average: Whether the coefficient is for the mean of ``k`` judges.
        estimate: Point estimate (may be negative).
        lower: Lower end of the interval.
        upper: Upper end of the interval.
        level: Coverage probability.

    References:
        [EQ-MEAS-REL-001], [EQ-MEAS-REL-002], [REF-SHROUT-FLEISS-1979].

    """

    name: str
    model: str
    definition: str
    average: bool
    estimate: float
    lower: float
    upper: float
    level: float


@dataclass(frozen=True)
class IntraclassCorrelations:
    """The six Shrout-Fleiss intraclass correlations of a rating matrix.

    Attributes:
        targets: Number of targets ``n``.
        judges: Number of judges ``k``.
        bms: Between-target mean square.
        jms: Between-judge mean square.
        ems: Residual mean square.
        wms: Within-target mean square.
        estimates: The six :class:`IccEstimate` in the order
            ``ICC(1,1)``, ``ICC(2,1)``, ``ICC(3,1)``, ``ICC(1,k)``,
            ``ICC(2,k)``, ``ICC(3,k)``.

    References:
        [EQ-MEAS-REL-001], [REF-SHROUT-FLEISS-1979].

    """

    targets: int
    judges: int
    bms: float
    jms: float
    ems: float
    wms: float
    estimates: tuple[IccEstimate, ...]

    @_equation("EQ-MEAS-REL-001")
    def get(self, name: str) -> IccEstimate:
        """Return the estimate with the given form name.

        Args:
            name: For example ``"ICC(3,k)"``.

        Returns:
            The matching :class:`IccEstimate`.

        Raises:
            KeyError: If no form has that name.

        References:
            [EQ-MEAS-REL-001]. No mathematical equation is evaluated.

        """
        for e in self.estimates:
            if e.name == name:
                return e
        raise KeyError(name)


@_equation("EQ-MEAS-REL-002")
def _f_quantile(probability: float, d1: float, d2: float) -> float:
    """Return a quantile of the F distribution.

    Args:
        probability: Cumulative probability.
        d1: Numerator degrees of freedom.
        d2: Denominator degrees of freedom.

    Returns:
        ``F_p(d1, d2)``.

    References:
        [EQ-MEAS-REL-002].

    """
    return float(FisherF(d1, d2).quantile(probability))


@_equation("EQ-MEAS-REL-001")
@_equation("EQ-MEAS-REL-002")
@_source("REF-MCGRAW-WONG-1996", where=None, relation="background")
@_source("REF-SHROUT-FLEISS-1979", where=None, relation="background")
@_scientific_method(
    "uncertis.intraclass_correlations",
    operation="measurement.reliability.interrater_agreement",
)
def intraclass_correlations(
    ratings: Sequence[Sequence[float]], *, level: float = 0.95
) -> IntraclassCorrelations:
    """Compute the six intraclass correlations with F-distribution intervals.

    Case 1 treats each target as rated by a different random set of judges
    (one-way); case 2 has the same randomly chosen judges for every target
    and counts judge differences as error (absolute agreement); case 3 has
    fixed judges (consistency). The ``k`` forms are for the average of the
    ``k`` judges. Intervals are the exact F intervals for cases 1 and 3 and
    the Satterthwaite-type approximation of McGraw and Wong for case 2.

    Args:
        ratings: Complete matrix, rows are targets, columns are judges.
        level: Coverage probability of the intervals.

    Returns:
        The mean squares and the six estimates.

    Raises:
        ValueError: If the matrix is ragged, has fewer than two targets or
            judges, or has a zero error mean square (exact agreement).

    Equation:
        [EQ-MEAS-REL-001], [EQ-MEAS-REL-002].

    References:
        [REF-SHROUT-FLEISS-1979], [REF-MCGRAW-WONG-1996].

    """
    p = require_probability(level, name="level")
    rows = _rectangular(ratings, minimum_rows=2, minimum_columns=2)
    n, k = len(rows), len(rows[0])
    bms, jms, ems, wms = _mean_squares(rows)
    if not (ems > 0.0 and wms > 0.0):
        raise ValueError(
            "a zero error mean square leaves the F ratio and its interval undefined"
        )
    alpha_half = 1.0 - (1.0 - p) / 2.0

    def single(b: float, e: float) -> float:
        """Return the single-measure ratio ``(B - E) / (B + (k - 1) E)``.

        Args:
            b: Between-target mean square.
            e: Error mean square of the case.

        Returns:
            The single-measure coefficient.

        References:
            [EQ-MEAS-REL-001].

        """
        return (b - e) / (b + (k - 1) * e)

    def bounds_f(f_obs: float, d_num: float, d_den: float) -> tuple[float, float]:
        """Return the exact F limits ``(F_L, F_U)`` of the variance ratio.

        Args:
            f_obs: Observed ratio of mean squares.
            d_num: Numerator degrees of freedom.
            d_den: Denominator degrees of freedom.

        Returns:
            ``F / F_q(d_num, d_den)`` and ``F F_q(d_den, d_num)``.

        References:
            [EQ-MEAS-REL-002].

        """
        return (
            f_obs / _f_quantile(alpha_half, d_num, d_den),
            f_obs * _f_quantile(alpha_half, d_den, d_num),
        )

    # case 1
    f1 = bms / wms
    fl, fu = bounds_f(f1, n - 1, n * (k - 1))
    icc11 = single(bms, wms)
    ci11 = ((fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1))
    icc1k = (bms - wms) / bms
    ci1k = (1.0 - 1.0 / fl, 1.0 - 1.0 / fu)
    # case 3
    f3 = bms / ems
    fl, fu = bounds_f(f3, n - 1, (n - 1) * (k - 1))
    icc31 = single(bms, ems)
    ci31 = ((fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1))
    icc3k = (bms - ems) / bms
    ci3k = (1.0 - 1.0 / fl, 1.0 - 1.0 / fu)
    # case 2
    icc21 = (bms - ems) / (bms + (k - 1) * ems + k * (jms - ems) / n)
    icc2k = (bms - ems) / (bms + (jms - ems) / n)
    fj = jms / ems
    rho = icc21
    a = k * rho * fj + n * (1.0 + (k - 1) * rho) - k * rho
    nu = ((k - 1) * (n - 1) * a * a) / (
        (n - 1) * (k * rho * fj) ** 2 + (n * (1.0 + (k - 1) * rho) - k * rho) ** 2
    )
    f_low = _f_quantile(alpha_half, n - 1, nu)
    f_up = _f_quantile(alpha_half, nu, n - 1)
    shared = k * jms + (k * n - k - n) * ems
    lower21 = n * (bms - f_low * ems) / (f_low * shared + n * bms)
    upper21 = n * (f_up * bms - ems) / (shared + n * f_up * bms)

    def average_of(r: float) -> float:
        """Return the Spearman-Brown projection to ``k`` judges.

        Args:
            r: Single-measure coefficient.

        Returns:
            ``k r / (1 + (k - 1) r)``.

        References:
            [EQ-MEAS-REL-003].

        """
        return k * r / (1.0 + (k - 1) * r)

    ci2k = (average_of(lower21), average_of(upper21))
    spec = (
        ("ICC(1,1)", "one-way", "absolute agreement", False, icc11, ci11),
        (
            "ICC(2,1)",
            "two-way random",
            "absolute agreement",
            False,
            icc21,
            (lower21, upper21),
        ),
        ("ICC(3,1)", "two-way mixed", "consistency", False, icc31, ci31),
        ("ICC(1,k)", "one-way", "absolute agreement", True, icc1k, ci1k),
        ("ICC(2,k)", "two-way random", "absolute agreement", True, icc2k, ci2k),
        ("ICC(3,k)", "two-way mixed", "consistency", True, icc3k, ci3k),
    )
    estimates = tuple(
        IccEstimate(name, model, definition, avg, est, lo, hi, p)
        for name, model, definition, avg, est, (lo, hi) in spec
    )
    return IntraclassCorrelations(n, k, bms, jms, ems, wms, estimates)


@_equation("EQ-MEAS-REL-003")
@_source("REF-BROWN-1910", where=None, relation="background")
@_source("REF-SPEARMAN-1910", where=None, relation="background")
@_scientific_method(
    "uncertis.spearman_brown",
    operation="measurement.reliability.reliability_projection",
)
def spearman_brown(reliability: float, factor: float) -> float:
    """Project a reliability to a measurement lengthened by ``factor``.

    Args:
        reliability: Reliability of the single measurement, ``> -1/(factor-1)``.
        factor: Ratio of the new to the original number of measurements.

    Returns:
        ``factor r / (1 + (factor - 1) r)``.

    Raises:
        ValueError: If ``factor`` is not positive or the denominator
            vanishes.

    Equation:
        [EQ-MEAS-REL-003].

    References:
        [REF-SPEARMAN-1910], [REF-BROWN-1910].

    """
    r = require_finite_real(reliability, name="reliability")
    m = require_finite_real(factor, name="factor")
    if not m > 0.0:
        raise ValueError("factor must be positive")
    denominator = 1.0 + (m - 1.0) * r
    if denominator == 0.0:
        raise ValueError("the projection is undefined for this reliability")
    return m * r / denominator


@_equation("EQ-MEAS-REL-003")
@_source("REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.standard_error_of_measurement",
    operation="measurement.reliability.measurement_error",
)
def standard_error_of_measurement(sd: float, reliability: float) -> float:
    """Return the standard error of measurement ``sd sqrt(1 - R)``.

    Args:
        sd: Standard deviation of the observed scores.
        reliability: Reliability coefficient ``R`` in ``[0, 1]``.

    Returns:
        ``sd sqrt(1 - R)``.

    Raises:
        ValueError: If ``sd`` is negative or ``R`` outside ``[0, 1]``.

    Equation:
        [EQ-MEAS-REL-003].

    References:
        [REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972].

    """
    s = require_finite_real(sd, name="sd")
    r = require_finite_real(reliability, name="reliability")
    if s < 0.0 or not 0.0 <= r <= 1.0:
        raise ValueError("sd must be non-negative and reliability in [0, 1]")
    return s * math.sqrt(1.0 - r)


@_equation("EQ-MEAS-REL-003")
@_source("REF-CRONBACH-1951", where=None, relation="background")
@_scientific_method(
    "uncertis.cronbach_alpha", operation="measurement.reliability.internal_consistency"
)
def cronbach_alpha(items: Sequence[Sequence[float]]) -> float:
    """Return Cronbach's alpha of a subjects-by-items matrix.

    With judges as items it equals the consistency intraclass correlation
    ``ICC(3,k)``. It is a lower bound to reliability when item errors are
    uncorrelated and can overestimate it when they are correlated.

    Args:
        items: Rows are subjects, columns are items.

    Returns:
        ``k / (k - 1) (1 - sum var_j / var_total)`` with sample variances.

    Raises:
        ValueError: If the matrix is ragged or the total has no variance.

    Equation:
        [EQ-MEAS-REL-003].

    References:
        [REF-CRONBACH-1951].

    """
    rows = _rectangular(items, minimum_rows=2, minimum_columns=2)
    n, k = len(rows), len(rows[0])

    def variance(values: Sequence[float]) -> float:
        """Return the sample variance of ``values``.

        Args:
            values: At least two numbers.

        Returns:
            The unbiased sample variance.

        References:
            [EQ-MEAS-REL-003].

        """
        m = math.fsum(values) / len(values)
        return math.fsum((v - m) ** 2 for v in values) / (len(values) - 1)

    total = variance([math.fsum(r) for r in rows])
    if not total > 0.0:
        raise ValueError("the total score has no variance")
    parts = math.fsum(variance([rows[i][j] for i in range(n)]) for j in range(k))
    return k / (k - 1) * (1.0 - parts / total)


# ------------------------------------------------------------------ kappa


@dataclass(frozen=True)
class CohenKappa:
    """Cohen's kappa for two raters with its qualifiers.

    Attributes:
        weights: ``"none"``, ``"linear"`` or ``"quadratic"``.
        n: Number of rated subjects.
        kappa: ``1 - sum w p / sum w r c``.
        observed: Weighted observed agreement ``1 - sum w p``.
        expected: Weighted chance agreement ``1 - sum w r c``.
        raw_agreement: Proportion of subjects on the diagonal.
        chance_agreement: ``sum r_i c_i`` (unweighted).
        standard_error: Large-sample standard error from the delta method.
        lower: Lower end of the normal interval.
        upper: Upper end.
        level: Coverage probability.
        prevalence_index: ``|p_11 - p_22|`` of a 2 x 2 table, else ``None``.
        bias_index: ``|p_12 - p_21|`` of a 2 x 2 table, else ``None``.
        pabak: ``2 p_o - 1`` of a 2 x 2 table, else ``None``; a labelled
            alternative, not a replacement.

    References:
        [EQ-MEAS-REL-004], [REF-COHEN-1960], [REF-COHEN-1968].

    """

    weights: str
    n: float
    kappa: float
    observed: float
    expected: float
    raw_agreement: float
    chance_agreement: float
    standard_error: float
    lower: float
    upper: float
    level: float
    prevalence_index: float | None
    bias_index: float | None
    pabak: float | None


@_equation("EQ-MEAS-REL-004")
@_source("REF-COHEN-1968", where=None, relation="background")
def _disagreement_weights(
    size: int, weights: Literal["none", "linear", "quadratic"]
) -> Matrix:
    """Return the disagreement weights ``w_ij``.

    Args:
        size: Number of categories.
        weights: Weighting scheme.

    Returns:
        ``1 - delta_ij``, ``|i - j| / (c - 1)`` or its square.

    Raises:
        ValueError: If the scheme is unknown.

    References:
        [EQ-MEAS-REL-004], [REF-COHEN-1968].

    """
    if weights not in ("none", "linear", "quadratic"):
        raise ValueError("weights must be 'none', 'linear' or 'quadratic'")
    out = []
    for i in range(size):
        row = []
        for j in range(size):
            if weights == "none":
                row.append(0.0 if i == j else 1.0)
            elif weights == "linear":
                row.append(abs(i - j) / (size - 1))
            else:
                row.append(((i - j) / (size - 1)) ** 2)
        out.append(row)
    return out


@_equation("EQ-MEAS-REL-004")
@_source("REF-COHEN-1960", where=None, relation="background")
@_source("REF-COHEN-1968", where=None, relation="background")
@_scientific_method(
    "uncertis.cohen_kappa", operation="measurement.reliability.interrater_agreement"
)
def cohen_kappa(
    table: Sequence[Sequence[float]],
    *,
    weights: Literal["none", "linear", "quadratic"] = "none",
    level: float = 0.95,
) -> CohenKappa:
    """Compute Cohen's (weighted) kappa with its large-sample standard error.

    The standard error is the delta-method standard deviation of kappa as a
    function of the cell proportions (multinomial sampling), which for
    unweighted kappa is the non-null variance of Fleiss, Cohen and Everitt.
    The weights assume ordered categories in the order given.

    Args:
        table: Square table of counts, rows rater A, columns rater B.
        weights: ``"none"`` (nominal), ``"linear"`` or ``"quadratic"``.
        level: Coverage probability of the normal interval.

    Returns:
        :class:`CohenKappa`; raw agreement and the prevalence and bias
        indices of a 2 x 2 table are always returned next to kappa because
        high raw agreement can coexist with a low kappa.

    Raises:
        ValueError: If the table is not square, has negative cells, fewer
            than two categories or chance disagreement of zero.

    Equation:
        [EQ-MEAS-REL-004].

    References:
        [REF-COHEN-1960], [REF-COHEN-1968].

    """
    p = require_probability(level, name="level")
    cells = [[require_finite_real(v, name="count") for v in r] for r in table]
    c = len(cells)
    if c < 2 or any(len(r) != c for r in cells):
        raise ValueError("a square table with at least two categories is required")
    if any(v < 0.0 for r in cells for v in r):
        raise ValueError("counts must be non-negative")
    n = math.fsum(math.fsum(r) for r in cells)
    if not n > 0.0:
        raise ValueError("the table is empty")
    pr = [[v / n for v in r] for r in cells]
    row = [math.fsum(r) for r in pr]
    col = [math.fsum(pr[i][j] for i in range(c)) for j in range(c)]
    w = _disagreement_weights(c, weights)
    o_w = math.fsum(w[i][j] * pr[i][j] for i in range(c) for j in range(c))
    e_w = math.fsum(w[i][j] * row[i] * col[j] for i in range(c) for j in range(c))
    if not e_w > 0.0:
        raise ValueError("chance disagreement is zero; kappa is undefined")
    kappa = 1.0 - o_w / e_w
    # delta method: gradient of kappa with respect to every cell proportion
    grad = [[0.0] * c for _ in range(c)]
    for i in range(c):
        for j in range(c):
            d_e = math.fsum(w[i][b] * col[b] for b in range(c)) + math.fsum(
                w[a][j] * row[a] for a in range(c)
            )
            grad[i][j] = -(w[i][j] * e_w - o_w * d_e) / (e_w * e_w)
    mean_g = math.fsum(pr[i][j] * grad[i][j] for i in range(c) for j in range(c))
    variance = (
        math.fsum(pr[i][j] * grad[i][j] ** 2 for i in range(c) for j in range(c))
        - mean_g**2
    ) / n
    se = math.sqrt(max(variance, 0.0))
    z = _normal_quantile(0.5 + p / 2.0)
    raw = math.fsum(pr[i][i] for i in range(c))
    prevalence = bias = pabak = None
    if c == 2:
        prevalence = abs(pr[0][0] - pr[1][1])
        bias = abs(pr[0][1] - pr[1][0])
        pabak = 2.0 * raw - 1.0
    return CohenKappa(
        weights,
        n,
        kappa,
        1.0 - o_w,
        1.0 - e_w,
        raw,
        math.fsum(row[i] * col[i] for i in range(c)),
        se,
        kappa - z * se,
        kappa + z * se,
        p,
        prevalence,
        bias,
        pabak,
    )


@_equation("EQ-MEAS-REL-004")
def _normal_quantile(probability: float) -> float:
    """Return the standard normal quantile.

    Args:
        probability: Probability in ``(0, 1)``.

    Returns:
        ``Phi^-1(probability)``.

    References:
        [EQ-MEAS-REL-004].

    """
    from statistics import NormalDist

    return NormalDist().inv_cdf(probability)


@dataclass(frozen=True)
class FleissKappa:
    """Fleiss' kappa for several raters.

    Attributes:
        subjects: Number of subjects.
        raters: Raters per subject.
        categories: Number of categories.
        mean_agreement: ``P_bar``.
        chance_agreement: ``P_e``.
        kappa: ``(P_bar - P_e) / (1 - P_e)``.
        category_proportions: ``p_j``.

    References:
        [EQ-MEAS-REL-005], [REF-FLEISS-1971].

    """

    subjects: int
    raters: int
    categories: int
    mean_agreement: float
    chance_agreement: float
    kappa: float
    category_proportions: tuple[float, ...]


@_equation("EQ-MEAS-REL-005")
@_source("REF-FLEISS-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.fleiss_kappa",
    operation="measurement.reliability.chance_corrected_agreement",
)
def fleiss_kappa(counts: Sequence[Sequence[float]]) -> FleissKappa:
    """Compute Fleiss' kappa from a subjects-by-categories count table.

    Args:
        counts: ``counts[i][j]`` is the number of raters who put subject
            ``i`` in category ``j``; every row sums to the same number of
            raters.

    Returns:
        :class:`FleissKappa`.

    Raises:
        ValueError: If a row sum differs, a count is not a non-negative
            integer or chance agreement is one.

    Equation:
        [EQ-MEAS-REL-005].

    References:
        [REF-FLEISS-1971].

    """
    rows = [[require_finite_real(v, name="count") for v in r] for r in counts]
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError("at least two subjects and two categories are required")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("every subject needs a count for every category")
    if any(v < 0.0 or v != int(v) for r in rows for v in r):
        raise ValueError("counts must be non-negative integers")
    raters = round(math.fsum(rows[0]))
    if raters < 2 or any(round(math.fsum(r)) != raters for r in rows):
        raise ValueError("every subject needs the same number (>= 2) of ratings")
    n = len(rows)
    p_i = [
        (math.fsum(v * v for v in r) - raters) / (raters * (raters - 1)) for r in rows
    ]
    p_bar = math.fsum(p_i) / n
    p_j = tuple(math.fsum(r[j] for r in rows) / (n * raters) for j in range(width))
    p_e = math.fsum(v * v for v in p_j)
    if p_e >= 1.0:
        raise ValueError("every rating is in one category; kappa is undefined")
    return FleissKappa(n, raters, width, p_bar, p_e, (p_bar - p_e) / (1.0 - p_e), p_j)


# ------------------------------------------------------------ Krippendorff


@dataclass(frozen=True)
class KrippendorffAlpha:
    """Krippendorff's alpha with the metric that defined it.

    Attributes:
        level: ``"nominal"``, ``"ordinal"``, ``"interval"`` or ``"ratio"``.
        alpha: ``1 - D_o / D_e``.
        observed_disagreement: ``D_o``.
        expected_disagreement: ``D_e``.
        pairable_values: ``n``, the number of values in units with at least
            two ratings.
        units_used: Units with at least two ratings.

    References:
        [EQ-MEAS-REL-006], [REF-KRIPPENDORFF-2018].

    """

    level: str
    alpha: float
    observed_disagreement: float
    expected_disagreement: float
    pairable_values: float
    units_used: int


@_equation("EQ-MEAS-REL-006")
@_source("REF-KRIPPENDORFF-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.krippendorff_alpha",
    operation="measurement.reliability.interrater_agreement",
)
def krippendorff_alpha(
    data: Sequence[Sequence[Hashable | None]],
    level: Literal["nominal", "ordinal", "interval", "ratio"] = "nominal",
) -> KrippendorffAlpha:
    """Compute Krippendorff's alpha from observers-by-units data.

    The coincidence matrix pools every ordered pair of values in a unit with
    weight ``1 / (m_u - 1)``. The squared difference function follows the
    scale type: nominal 0/1, ordinal by the cumulated frequencies of the
    categories in between, interval ``(c - k)^2`` and ratio
    ``((c - k) / (c + k))^2``. Units with fewer than two values carry no
    information and are dropped.

    Args:
        data: One row per observer, one column per unit; ``None`` marks a
            missing rating. Interval and ratio need numbers; ordinal needs
            values that sort.
        level: Scale type.

    Returns:
        :class:`KrippendorffAlpha`.

    Raises:
        ValueError: If the rows differ in length, no unit has two ratings
            or all expected disagreement is zero.

    Equation:
        [EQ-MEAS-REL-006].

    References:
        [REF-KRIPPENDORFF-2018].

    """
    for row in data:
        known_labels(row, "data")
    if level not in ("nominal", "ordinal", "interval", "ratio"):
        raise ValueError("level must be nominal, ordinal, interval or ratio")
    if not data or any(len(r) != len(data[0]) for r in data):
        raise ValueError("every observer needs a value or None for every unit")
    units = len(data[0])
    coincidence: dict[tuple[Hashable, Hashable], float] = defaultdict(float)
    used = 0
    for u in range(units):
        values = [r[u] for r in data if r[u] is not None]
        m = len(values)
        if m < 2:
            continue
        used += 1
        for a in range(m):
            for b in range(m):
                if a != b:
                    coincidence[(values[a], values[b])] += 1.0 / (m - 1)
    if used == 0:
        raise ValueError("no unit has two or more ratings")
    marginal: dict[Hashable, float] = defaultdict(float)
    for (c, _), v in coincidence.items():
        marginal[c] += v
    cats = sorted(marginal, key=lambda v: v)  # type: ignore[arg-type, return-value]
    total = math.fsum(marginal.values())

    def delta2(c: Hashable, k: Hashable) -> float:
        """Return the squared difference ``delta^2(c, k)`` of the scale type.

        Args:
            c: First value.
            k: Second value.

        Returns:
            The difference function for the chosen level.

        References:
            [EQ-MEAS-REL-006], [REF-KRIPPENDORFF-2018].

        """
        if c == k:
            return 0.0
        if level == "nominal":
            return 1.0
        if level == "ordinal":
            i, j = sorted((cats.index(c), cats.index(k)))
            inside = math.fsum(marginal[cats[g]] for g in range(i, j + 1))
            return (inside - (marginal[c] + marginal[k]) / 2.0) ** 2
        a, b = float(c), float(k)  # type: ignore[arg-type]
        if level == "interval":
            return (a - b) ** 2
        return ((a - b) / (a + b)) ** 2

    d_o = math.fsum(v * delta2(c, k) for (c, k), v in coincidence.items()) / total
    d_e = math.fsum(
        marginal[c] * marginal[k] * delta2(c, k) for c in cats for k in cats
    ) / (total * (total - 1.0))
    if not d_e > 0.0:
        raise ValueError("all ratings are identical; alpha is undefined")
    return KrippendorffAlpha(level, 1.0 - d_o / d_e, d_o, d_e, total, used)


# -------------------------------------------------- generalizability theory


@dataclass(frozen=True)
class DStudy:
    """Coefficients of a decision study for ``n_prime`` conditions of the facet.

    Attributes:
        n_prime: Number of conditions of the facet in the decision study.
        relative_error_variance: ``sigma_delta^2``.
        absolute_error_variance: ``sigma_Delta^2``.
        generalizability: ``E rho^2 = sigma_p^2 / (sigma_p^2 + sigma_delta^2)``.
        dependability: ``Phi = sigma_p^2 / (sigma_p^2 + sigma_Delta^2)``.

    References:
        [EQ-MEAS-REL-007], [REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972].

    """

    n_prime: float
    relative_error_variance: float
    absolute_error_variance: float
    generalizability: float
    dependability: float


@dataclass(frozen=True)
class GeneralizabilityStudy:
    """Variance components of a one-facet generalizability study.

    Attributes:
        design: ``"p x r"`` (crossed) or ``"r:p"`` (raters nested in
            targets, with no separate rater component).
        sigma2_p: Variance of the object of measurement (raw).
        sigma2_r: Variance of the facet (raw); zero and not estimable for
            ``"r:p"``.
        sigma2_residual: Interaction-with-error variance (``p x r``) or the
            nested rater-within-target variance (``r:p``).
        truncated: Names of the components that were negative and are set to
            zero in the D-study.

    References:
        [EQ-MEAS-REL-007], [REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972].

    """

    design: str
    sigma2_p: float
    sigma2_r: float
    sigma2_residual: float
    truncated: tuple[str, ...]

    @_equation("EQ-MEAS-REL-007")
    @_source(
        "REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972", where=None, relation="background"
    )
    @_scientific_method(
        "uncertis.generalizability_study.d_study",
        operation="measurement.reliability.decision_study",
    )
    def d_study(self, n_prime: float) -> DStudy:
        """Evaluate the coefficients for ``n_prime`` conditions of the facet.

        Negative raw components enter as zero, and the truncated names are
        in :attr:`truncated`.

        Args:
            n_prime: Number of raters (or conditions) in the decision study.

        Returns:
            The error variances, ``E rho^2`` and ``Phi``.

        Raises:
            ValueError: If ``n_prime`` is not positive or the denominator
                vanishes.

        Equation:
            [EQ-MEAS-REL-007].

        References:
            [REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972].

        """
        n = require_finite_real(n_prime, name="n_prime")
        if not n > 0.0:
            raise ValueError("n_prime must be positive")
        sp = max(self.sigma2_p, 0.0)
        sr = max(self.sigma2_r, 0.0)
        se = max(self.sigma2_residual, 0.0)
        relative = se / n
        absolute = (sr + se) / n
        if sp + absolute == 0.0:
            raise ValueError("all variance components are zero")
        if sp + relative == 0.0:
            # Only the facet variance is positive: Erho^2 is 0/0.
            raise ValueError("the relative-error coefficient is undefined")
        return DStudy(n, relative, absolute, sp / (sp + relative), sp / (sp + absolute))

    @_equation("EQ-MEAS-REL-007")
    @_source(
        "REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972", where=None, relation="background"
    )
    def minimum_conditions(
        self,
        target: float,
        coefficient: Literal["generalizability", "dependability"] = "generalizability",
        maximum: int = 10000,
    ) -> int | None:
        """Return the smallest integer number of conditions reaching a target.

        Args:
            target: Wanted coefficient in ``(0, 1)``.
            coefficient: ``"generalizability"`` (relative decisions) or
                ``"dependability"`` (absolute decisions).
            maximum: Largest number of conditions tried.

        Returns:
            The smallest ``n'``, or ``None`` when the coefficient cannot
            reach the target (for example ``Phi`` bounded by the rater
            variance ratio) within ``maximum``.

        Raises:
            ValueError: If ``target`` is not in ``(0, 1)`` or the
                coefficient name is unknown.

        Equation:
            [EQ-MEAS-REL-007].

        References:
            [REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972].

        """
        t = require_finite_real(target, name="target")
        if not 0.0 < t < 1.0:
            raise ValueError("target must lie in (0, 1)")
        if coefficient not in ("generalizability", "dependability"):
            raise ValueError(
                "coefficient must be 'generalizability' or 'dependability'"
            )
        for n in range(1, maximum + 1):
            d = self.d_study(n)
            value = (
                d.generalizability
                if coefficient == "generalizability"
                else d.dependability
            )
            if value >= t:
                return n
        return None


@_equation("EQ-MEAS-REL-007")
@_source("REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972", where=None, relation="background")
@_source("REF-SHROUT-FLEISS-1979", where=None, relation="background")
@_scientific_method(
    "uncertis.generalizability_study",
    operation="measurement.reliability.variance_components",
)
def generalizability_study(
    ratings: Sequence[Sequence[float]],
    *,
    design: Literal["p x r", "r:p"] = "p x r",
    facet_of_differentiation: Literal["rows", "columns"] = "rows",
) -> GeneralizabilityStudy:
    """Estimate the variance components of a one-facet G-study.

    The components are the ANOVA moment estimators of the two-way layout;
    negative values are returned raw. The symmetry principle lets any facet
    be the object of measurement: ``facet_of_differentiation="columns"``
    transposes the matrix, for example to generalize over parts and assess
    operators.

    Args:
        ratings: Complete matrix, one row per object of measurement unless
            ``facet_of_differentiation`` says otherwise.
        design: ``"p x r"`` crossed, or ``"r:p"`` nested (the rater effect
            cannot be separated from the interaction and is reported as
            part of the residual).
        facet_of_differentiation: Which axis of the matrix is the object of
            measurement.

    Returns:
        :class:`GeneralizabilityStudy`.

    Raises:
        ValueError: If the matrix or the options are invalid.

    Equation:
        [EQ-MEAS-REL-007].

    References:
        [REF-CRONBACH-GLESER-NANDA-RAJARATNAM-1972], [REF-SHROUT-FLEISS-1979].

    """
    if facet_of_differentiation not in ("rows", "columns"):
        raise ValueError("facet_of_differentiation must be 'rows' or 'columns'")
    if design not in ("p x r", "r:p"):
        raise ValueError("design must be 'p x r' or 'r:p'")
    rows = _rectangular(ratings, minimum_rows=2, minimum_columns=2)
    if facet_of_differentiation == "columns":
        rows = [list(c) for c in zip(*rows, strict=True)]
    n, k = len(rows), len(rows[0])
    bms, jms, ems, wms = _mean_squares(rows)
    if design == "p x r":
        parts = (
            ("sigma2_p", (bms - ems) / k),
            ("sigma2_r", (jms - ems) / n),
            ("sigma2_residual", ems),
        )
        sp, sr, se = (v for _, v in parts)
    else:
        sp, sr, se = (bms - wms) / k, 0.0, wms
        parts = (("sigma2_p", sp), ("sigma2_r", sr), ("sigma2_residual", se))
    truncated = tuple(name for name, v in parts if v < 0.0)
    return GeneralizabilityStudy(design, sp, sr, se, truncated)


# ------------------------------------------------- constrained count noise


@dataclass(frozen=True)
class ConstrainedCountUncertainty:
    """Uncertainty of classification counts that sum to a fixed total.

    Attributes:
        counts: Observed counts.
        total: Their sum.
        replicates: Number of Monte Carlo replicates.
        level: Coverage probability.
        lower: Lower percentile of each category (integer counts).
        upper: Upper percentile of each category.
        expanded: Half the percentile range of each category.
        mean: Mean of the replicate counts of each category.
        samples: Sorted replicate counts per category.

    References:
        [EQ-MEAS-REL-008], [REF-POSSOLO-2015, Example E24].

    """

    counts: tuple[float, ...]
    total: float
    replicates: int
    level: float
    lower: tuple[int, ...]
    upper: tuple[int, ...]
    expanded: tuple[float, ...]
    mean: tuple[float, ...]
    samples: tuple[tuple[int, ...], ...]

    @_equation("EQ-MEAS-REL-008")
    def probability_at_most(self, category: int, value: int) -> float:
        """Return the replicate fraction with count ``<= value``.

        Args:
            category: Index of the category.
            value: Count threshold.

        Returns:
            The Monte Carlo estimate of ``P(count <= value)``; an endpoint
            that sits on a probability boundary flips with the percentile
            definition and the seed.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-REL-008].

        """
        known_number(value, "value")
        s = self.samples[category]
        return bisect.bisect_right(s, value) / len(s)


@_equation("EQ-MEAS-REL-008")
@_source(
    "REF-POSSOLO-2015",
    where="Example E24, pp. 73-75",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the fixed-total count and Monte Carlo model with multinomial "
        "sampling and additional examiner variability."
    ),
)
@_scientific_method(
    "uncertis.constrained_count_uncertainty",
    operation="measurement.comparison.count_uncertainty_under_fixed_total",
)
def constrained_count_uncertainty(
    counts: Sequence[float],
    between_examiner_sd: Sequence[float],
    *,
    replicates: int = 20000,
    seed: int | RandomStream | None = 0,
    level: float = 0.95,
) -> ConstrainedCountUncertainty:
    """Propagate multinomial and examiner scatter to a fixed-total count.

    Each replicate draws multinomial counts of the observed total with the
    observed proportions, adds a Gaussian between-examiner error to each
    category, truncates at zero, rescales the sum back to the total and
    rounds to integers. A symmetric Gaussian interval would put a large
    probability below zero for a rare category, which is why the
    constrained simulation is used.

    Args:
        counts: Observed counts per category (total at least one).
        between_examiner_sd: Standard deviation of the examiner scatter of
            each category, in counts.
        replicates: Number of replicates.
        seed: Seed or random stream.
        level: Coverage probability of the percentile interval.

    Returns:
        :class:`ConstrainedCountUncertainty`. It is a Monte Carlo estimate;
        compare endpoints with a tolerance of one count.

    Raises:
        ValueError: If the inputs are inconsistent or invalid.

    Equation:
        [EQ-MEAS-REL-008].

    References:
        [REF-POSSOLO-2015, Example E24].

    """
    cs = [require_finite_real(v, name="count") for v in counts]
    sd = [
        require_finite_real(v, name="between_examiner_sd") for v in between_examiner_sd
    ]
    if len(cs) != len(sd) or len(cs) < 2:
        raise ValueError("one examiner standard deviation per category is required")
    if any(v < 0.0 or v != int(v) for v in cs) or any(v < 0.0 for v in sd):
        raise ValueError("counts are non-negative integers and sd non-negative")
    total = round(math.fsum(cs))
    if total < 1 or replicates < 100:
        raise ValueError("a positive total and at least 100 replicates are required")
    p = require_probability(level, name="level")
    rng: random.Random = resolve_stream(seed).generator()
    cumulative = []
    running = 0.0
    for v in cs:
        running += v / total
        cumulative.append(running)
    cumulative[-1] = 1.0
    c = len(cs)
    columns: list[list[int]] = [[] for _ in range(c)]
    for _ in range(replicates):
        drawn = [0] * c
        for _ in range(total):
            drawn[bisect.bisect_left(cumulative, rng.random())] += 1
        noisy = [max(0.0, drawn[i] + rng.gauss(0.0, sd[i])) for i in range(c)]
        norm = math.fsum(noisy)
        scale = total / norm if norm > 0.0 else 0.0
        for i in range(c):
            columns[i].append(round(noisy[i] * scale))
    samples = tuple(tuple(sorted(col)) for col in columns)
    lo_index = int((1.0 - p) / 2.0 * replicates)
    hi_index = min(replicates - 1, int((1.0 + p) / 2.0 * replicates))
    lower = tuple(s[lo_index] for s in samples)
    upper = tuple(s[hi_index] for s in samples)
    return ConstrainedCountUncertainty(
        tuple(cs),
        float(total),
        replicates,
        p,
        lower,
        upper,
        tuple((u - lo) / 2.0 for lo, u in zip(lower, upper, strict=True)),
        tuple(math.fsum(s) / replicates for s in samples),
        samples,
    )
