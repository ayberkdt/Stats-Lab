"""Proficiency scores, robust consensus and agreement coefficients.

Open items of work package 06 that complete the agreement and reliability
modules:

- the robust mean and standard deviation of ISO 13528 Algorithm A, an
  iterated winsorization about the current mean [EQ-MEAS-PT-001];
- the performance scores ``z``, ``z'`` and ``zeta`` with their decision
  bands [EQ-MEAS-PT-002];
- Lin's concordance correlation with a Fisher-``z`` confidence interval
  [EQ-MEAS-PT-003];
- Gwet's ``AC1`` for two raters with a linearization standard error
  [EQ-MEAS-PT-004];
- McDonald's omega from the loadings of a one-factor model
  [EQ-MEAS-PT-005];
- Bland-Altman limits of agreement with repeated measurements per
  individual when the true value is constant within an individual
  [EQ-MEAS-PT-006].

The constants of Algorithm A (the factor 1.5 and the consistency constant
1.134) and the decision bands of the scores are the values recalled from the
standard; the licensed text was not available, so they are exposed as
arguments and recorded in the result.

References:
    [REF-ISO-13528-2022], [REF-LIN-1989], [REF-LIN-2000], [REF-GWET-2008],
    [REF-MCDONALD-1999], [REF-BLAND-ALTMAN-2007], [REF-FISHER-1921].

"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from statistics import NormalDist, median
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import known_labels
from uncertis.stats.distributions import StudentT

__all__ = [
    "AlgorithmAResult",
    "ConcordanceInterval",
    "GwetAc1",
    "McDonaldOmega",
    "PerformanceScore",
    "RepeatedBlandAltman",
    "classify_score",
    "concordance_interval",
    "gwet_ac1",
    "mcdonald_omega",
    "repeated_bland_altman",
    "robust_algorithm_a",
    "z_prime_score",
    "z_score",
    "zeta_score",
]


@_equation("EQ-MEAS-PT-003")
def _normal_quantile(probability: float) -> float:
    """Return the standard normal quantile.

    Args:
        probability: Probability in ``(0, 1)``.

    Returns:
        ``Phi^-1(probability)``.

    References:
        [EQ-MEAS-PT-003].

    """
    return NormalDist().inv_cdf(probability)


@_source("REF-LIN-1989", where=None, relation="background")
def _common_unit_scaled(
    xs: list[float], ys: list[float]
) -> tuple[list[float], list[float]]:
    """Return both samples divided by one power of two near their largest reading.

    The concordance correlation is dimensionless, so a common exact power of
    two changes none of its values, but it keeps every second moment formed
    from the readings inside the double range.

    Args:
        xs: First sample.
        ys: Second sample.

    Returns:
        The two samples with the largest absolute reading in ``[0.5, 1)``;
        unchanged when every reading is zero.

    References:
        [REF-LIN-1989].

    """
    largest = max(max(abs(v) for v in xs), max(abs(v) for v in ys))
    if largest == 0.0:
        return xs, ys
    exponent = math.frexp(largest)[1]
    return (
        [math.ldexp(v, -exponent) for v in xs],
        [math.ldexp(v, -exponent) for v in ys],
    )


# ---------------------------------------------------------- Algorithm A


@dataclass(frozen=True)
class AlgorithmAResult:
    """Robust mean and standard deviation from ISO 13528 Algorithm A.

    Args:
        mean: Robust mean ``x*``.
        sd: Robust standard deviation ``s*``.
        n: Number of results.
        iterations: Number of winsorization steps taken.
        converged: Whether both values changed by at most
            ``tolerance * s*`` in the last step.
        cutoff: Factor ``c`` of the winsorization limits ``x* +- c s*``.
        consistency: Constant multiplying the winsorized standard deviation.
        u_assigned: ``1.25 s* / sqrt(n)``, the standard uncertainty usually
            attached to a robust assigned value (recalled from the
            standard, not verified).
        winsorized: Number of results moved to a limit in the last step.

    References:
        [EQ-MEAS-PT-001], [REF-ISO-13528-2022].

    """

    mean: float
    sd: float
    n: int
    iterations: int
    converged: bool
    cutoff: float
    consistency: float
    u_assigned: float
    winsorized: int


@_equation("EQ-MEAS-PT-001")
@_source("REF-ISO-13528-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.robust_algorithm_a",
    operation="measurement.comparison.robust_consensus_mean_sd",
)
def robust_algorithm_a(
    values: Sequence[float],
    *,
    cutoff: float = 1.5,
    consistency: float = 1.134,
    initial_scale: float = 1.483,
    tolerance: float = 1e-9,
    max_iterations: int = 1000,
) -> AlgorithmAResult:
    """Compute the robust mean and standard deviation of Algorithm A.

    The start is the median ``x*`` and ``s* = initial_scale * MAD``. Each
    step moves every result outside ``x* +- cutoff * s*`` to the nearest
    limit, then sets ``x*`` to the mean of the winsorized results and ``s*``
    to ``consistency`` times their standard deviation with divisor
    ``n - 1``. Outlying results are kept, with less influence; the result is
    a consensus and not the true value.

    Args:
        values: At least three finite results.
        cutoff: Winsorization factor; 1.5 as recalled from the standard.
        consistency: Consistency constant of the standard deviation; 1.134
            as recalled from the standard (the value that makes the
            winsorized deviation unbiased for normal data at the cutoff
            1.5).
        initial_scale: Factor turning the median absolute deviation into a
            standard deviation (1.483, recalled).
        tolerance: Relative change, in units of ``s*``, that ends the
            iteration.
        max_iterations: Bound on the number of steps.

    Returns:
        The robust mean and standard deviation with the iteration record.

    Raises:
        ValueError: If fewer than three results are given, a constant is not
            positive, or more than half the results are identical so that
            the median absolute deviation is zero.

    Equation:
        [EQ-MEAS-PT-001].

    References:
        [REF-ISO-13528-2022].

    """
    xs = [require_finite_real(v, name="value") for v in values]
    p = len(xs)
    if p < 3:
        raise ValueError("Algorithm A needs at least three results")
    c = require_finite_real(cutoff, name="cutoff")
    h = require_finite_real(consistency, name="consistency")
    f0 = require_finite_real(initial_scale, name="initial_scale")
    tol = require_finite_real(tolerance, name="tolerance")
    if not (c > 0.0 and h > 0.0 and f0 > 0.0 and tol > 0.0 and max_iterations > 0):
        raise ValueError("constants, tolerance and max_iterations must be positive")
    center = float(median(xs))
    scale = f0 * float(median(abs(x - center) for x in xs))
    if scale == 0.0:
        raise ValueError(
            "the median absolute deviation is zero; more than half the "
            "results are identical"
        )
    iterations = 0
    converged = False
    clipped = 0
    while iterations < max_iterations:
        delta = c * scale
        low, high = center - delta, center + delta
        wins = [min(max(x, low), high) for x in xs]
        clipped = sum(1 for x, w in zip(xs, wins, strict=True) if x != w)
        new_center = math.fsum(wins) / p
        new_scale = h * math.sqrt(
            math.fsum((w - new_center) ** 2 for w in wins) / (p - 1)
        )
        iterations += 1
        step = max(abs(new_center - center), abs(new_scale - scale))
        center, scale = new_center, new_scale
        if scale == 0.0 or step <= tol * scale:
            converged = True
            break
    return AlgorithmAResult(
        mean=center,
        sd=scale,
        n=p,
        iterations=iterations,
        converged=converged,
        cutoff=c,
        consistency=h,
        u_assigned=1.25 * scale / math.sqrt(p),
        winsorized=clipped,
    )


# ------------------------------------------------------ performance scores

Decision = Literal["satisfactory", "questionable", "unsatisfactory"]


@dataclass(frozen=True)
class PerformanceScore:
    """A performance score with its statistic name and decision band.

    Args:
        statistic: ``"z"``, ``"z'"`` or ``"zeta"``.
        value: The score.
        decision: ``"satisfactory"`` for ``|score| <= warning``,
            ``"questionable"`` above it and below ``action``,
            ``"unsatisfactory"`` at or above ``action``.
        warning: Warning limit used (2 by convention).
        action: Action limit used (3 by convention).

    References:
        [EQ-MEAS-PT-002], [REF-ISO-13528-2022].

    """

    statistic: str
    value: float
    decision: Decision
    warning: float
    action: float


@_equation("EQ-MEAS-PT-002")
@_scientific_method(
    "uncertis.classify_score",
    operation="measurement.comparison.performance_score_decision",
)
def classify_score(
    score: float, *, warning: float = 2.0, action: float = 3.0
) -> Decision:
    """Place a score in its decision band.

    Args:
        score: A ``z``, ``z'`` or ``zeta`` score.
        warning: Largest ``|score|`` that is satisfactory.
        action: Smallest ``|score|`` that is unsatisfactory.

    Returns:
        ``"satisfactory"`` if ``|score| <= warning``, ``"unsatisfactory"``
        if ``|score| >= action``, otherwise ``"questionable"``.

    Raises:
        ValueError: If the limits are not ``0 < warning < action``.

    References:
        [EQ-MEAS-PT-002].

    """
    s = require_finite_real(score, name="score")
    w = require_finite_real(warning, name="warning")
    a = require_finite_real(action, name="action")
    if not 0.0 < w < a:
        raise ValueError("limits must satisfy 0 < warning < action")
    if abs(s) <= w:
        return "satisfactory"
    if abs(s) >= a:
        return "unsatisfactory"
    return "questionable"


@_equation("EQ-MEAS-PT-002")
def _score(
    statistic: str,
    numerator: float,
    variance: float,
    warning: float,
    action: float,
) -> PerformanceScore:
    """Build a score from its numerator and denominator variance.

    Args:
        statistic: Name of the score.
        numerator: Deviation from the assigned value.
        variance: Variance in the denominator.
        warning: Warning limit.
        action: Action limit.

    Returns:
        The classified score.

    Raises:
        ValueError: If the variance is not positive.

    References:
        [EQ-MEAS-PT-002].

    """
    if not variance > 0.0:
        raise ValueError("the denominator variance must be positive")
    value = numerator / math.sqrt(variance)
    return PerformanceScore(
        statistic,
        value,
        classify_score(value, warning=warning, action=action),
        warning,
        action,
    )


@_equation("EQ-MEAS-PT-002")
@_source("REF-ISO-13528-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.z_score", operation="measurement.comparison.performance_score"
)
def z_score(
    x: float,
    x_pt: float,
    sigma_pt: float,
    *,
    warning: float = 2.0,
    action: float = 3.0,
) -> PerformanceScore:
    """Compute ``z = (x - x_pt) / sigma_pt``.

    Args:
        x: Participant's result.
        x_pt: Assigned value.
        sigma_pt: Standard deviation for proficiency assessment.
        warning: Largest ``|z|`` that is satisfactory.
        action: Smallest ``|z|`` that is unsatisfactory.

    Returns:
        The score and its band; it judges fitness for the purpose of the
        scheme and says nothing on the participant's own uncertainty.

    Raises:
        ValueError: If ``sigma_pt`` is not positive.

    Equation:
        [EQ-MEAS-PT-002].

    References:
        [REF-ISO-13528-2022].

    """
    d = require_finite_real(x, name="x") - require_finite_real(x_pt, name="x_pt")
    s = require_finite_real(sigma_pt, name="sigma_pt")
    return _score("z", d, s * s, warning, action)


@_equation("EQ-MEAS-PT-002")
@_source("REF-ISO-13528-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.z_prime_score", operation="measurement.comparison.performance_score"
)
def z_prime_score(
    x: float,
    x_pt: float,
    sigma_pt: float,
    u_pt: float,
    *,
    warning: float = 2.0,
    action: float = 3.0,
) -> PerformanceScore:
    """Compute ``z' = (x - x_pt) / sqrt(sigma_pt^2 + u(x_pt)^2)``.

    Args:
        x: Participant's result.
        x_pt: Assigned value.
        sigma_pt: Standard deviation for proficiency assessment.
        u_pt: Standard uncertainty of the assigned value.
        warning: Largest ``|z'|`` that is satisfactory.
        action: Smallest ``|z'|`` that is unsatisfactory.

    Returns:
        The score and its band; the uncertainty of the assigned value
        widens the denominator.

    Raises:
        ValueError: If ``sigma_pt`` is not positive or ``u_pt`` is negative.

    Equation:
        [EQ-MEAS-PT-002].

    References:
        [REF-ISO-13528-2022].

    """
    d = require_finite_real(x, name="x") - require_finite_real(x_pt, name="x_pt")
    s = require_finite_real(sigma_pt, name="sigma_pt")
    u = require_finite_real(u_pt, name="u_pt")
    if u < 0.0:
        raise ValueError("u_pt must not be negative")
    return _score("z'", d, s * s + u * u, warning, action)


@_equation("EQ-MEAS-PT-002")
@_source("REF-ISO-13528-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.zeta_score", operation="measurement.comparison.performance_score"
)
def zeta_score(
    x: float,
    u_x: float,
    x_pt: float,
    u_pt: float,
    *,
    warning: float = 2.0,
    action: float = 3.0,
) -> PerformanceScore:
    """Compute ``zeta = (x - x_pt) / sqrt(u(x)^2 + u(x_pt)^2)``.

    Args:
        x: Participant's result.
        u_x: Participant's standard uncertainty.
        x_pt: Assigned value.
        u_pt: Standard uncertainty of the assigned value.
        warning: Largest ``|zeta|`` that is satisfactory.
        action: Smallest ``|zeta|`` that is unsatisfactory.

    Returns:
        The score and its band; it judges whether the participant's own
        uncertainty claim covers the deviation.

    Raises:
        ValueError: If the uncertainties are negative or both zero.

    Equation:
        [EQ-MEAS-PT-002].

    References:
        [REF-ISO-13528-2022].

    """
    d = require_finite_real(x, name="x") - require_finite_real(x_pt, name="x_pt")
    ux = require_finite_real(u_x, name="u_x")
    up = require_finite_real(u_pt, name="u_pt")
    if ux < 0.0 or up < 0.0:
        raise ValueError("uncertainties must not be negative")
    return _score("zeta", d, ux * ux + up * up, warning, action)


# ------------------------------------------------- concordance interval


@dataclass(frozen=True)
class ConcordanceInterval:
    """Lin's concordance correlation with a Fisher-``z`` interval.

    Args:
        n: Number of pairs.
        ccc: Concordance correlation (divisor ``n`` moments).
        pearson: Pearson correlation ``r``.
        bias_correction: ``ccc / pearson``, the accuracy factor.
        se: Standard error of ``ccc`` by Lin's variance formula.
        z: ``atanh(ccc)``.
        se_z: Standard error of ``z``.
        interval: ``(tanh(z - q se_z), tanh(z + q se_z))``.
        level: Confidence level.

    References:
        [EQ-MEAS-PT-003], [REF-LIN-1989], [REF-LIN-2000].

    """

    n: int
    ccc: float
    pearson: float
    bias_correction: float
    se: float
    z: float
    se_z: float
    interval: tuple[float, float]
    level: float


@_equation("EQ-MEAS-PT-003")
@_source("REF-FISHER-1921", where=None, relation="background")
@_source("REF-LIN-1989", where=None, relation="background")
@_source("REF-LIN-2000", where=None, relation="background")
@_scientific_method(
    "uncertis.concordance_interval",
    operation="measurement.comparison.concordance_coefficient",
)
def concordance_interval(
    a: Sequence[float], b: Sequence[float], *, level: float = 0.95
) -> ConcordanceInterval:
    """Estimate Lin's concordance correlation with a confidence interval.

    The variance is the large-sample formula of Lin's coefficient with
    ``n - 2`` in the denominator and the interval is built on the Fisher
    ``z = atanh(ccc)`` scale. The formula is the form used by common
    software, recalled and checked here against the delta method and a
    simulation; the corrections note was not read. The coefficient is
    dimensionless: both samples are first divided by one power of two, which
    is exact, so the result does not depend on the unit of the readings as
    long as they are finite and not all zero.

    Args:
        a: First method.
        b: Second method, paired with ``a``.
        level: Confidence level of the interval.

    Returns:
        The coefficient, its standard error and the interval. With perfect
        concordance the standard error is zero and the interval a point.

    Raises:
        ValueError: If fewer than three pairs are given, a sample is
            constant, or the Pearson correlation is not positive.

    Equation:
        [EQ-MEAS-PT-003].

    References:
        [REF-LIN-1989], [REF-LIN-2000], [REF-FISHER-1921].

    """
    if len(a) != len(b):
        raise ValueError("the two methods need the same number of paired readings")
    xs = [require_finite_real(v, name="reading") for v in a]
    ys = [require_finite_real(v, name="reading") for v in b]
    n = len(xs)
    if n < 3:
        raise ValueError("at least 3 pairs are required")
    conf = require_probability(level, name="level")
    xs, ys = _common_unit_scaled(xs, ys)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs) / n
    syy = math.fsum((y - my) ** 2 for y in ys) / n
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / n
    if sxx == 0.0 or syy == 0.0:
        raise ValueError("a constant sample has no concordance interval")
    r = sxy / math.sqrt(sxx * syy)
    if not r > 0.0:
        raise ValueError("the interval needs a positive Pearson correlation")
    rc = 2.0 * sxy / (sxx + syy + (mx - my) ** 2)
    q = _normal_quantile(0.5 + conf / 2.0)
    if rc >= 1.0 - 1e-15:
        return ConcordanceInterval(n, 1.0, r, 1.0, 0.0, math.inf, 0.0, (1.0, 1.0), conf)
    u2 = (mx - my) ** 2 / math.sqrt(sxx * syy)
    variance = (
        (1.0 - r * r) * rc * rc * (1.0 - rc * rc) / (r * r)
        + 2.0 * rc**3 * (1.0 - rc) * u2 / r
        - 0.5 * rc**4 * u2 * u2 / (r * r)
    ) / (n - 2)
    se = math.sqrt(max(variance, 0.0))
    z = math.atanh(rc)
    se_z = se / (1.0 - rc * rc)
    return ConcordanceInterval(
        n=n,
        ccc=rc,
        pearson=r,
        bias_correction=rc / r,
        se=se,
        z=z,
        se_z=se_z,
        interval=(math.tanh(z - q * se_z), math.tanh(z + q * se_z)),
        level=conf,
    )


# ------------------------------------------------------------- Gwet AC1


@dataclass(frozen=True)
class GwetAc1:
    """Gwet's ``AC1`` for two raters.

    Args:
        n: Number of subjects.
        categories: Number of categories ``q`` used in the chance term.
        observed_agreement: ``p_a``.
        chance_agreement: ``p_e = sum_k pi_k (1 - pi_k) / (q - 1)``.
        ac1: ``(p_a - p_e) / (1 - p_e)``.
        se: Linearization standard error.
        interval: Normal interval ``ac1 +- q se``.
        level: Confidence level.

    References:
        [EQ-MEAS-PT-004], [REF-GWET-2008].

    """

    n: int
    categories: int
    observed_agreement: float
    chance_agreement: float
    ac1: float
    se: float
    interval: tuple[float, float]
    level: float


@_equation("EQ-MEAS-PT-004")
@_source("REF-GWET-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.gwet_ac1", operation="measurement.comparison.inter_rater_agreement"
)
def gwet_ac1(
    rater_a: Sequence[Hashable],
    rater_b: Sequence[Hashable],
    *,
    categories: Sequence[Hashable] | None = None,
    level: float = 0.95,
) -> GwetAc1:
    """Compute Gwet's ``AC1`` for two raters on nominal categories.

    ``AC1`` is a labelled alternative to Cohen's kappa that stays stable
    when one category is very frequent; it assumes chance agreement arises
    only from the part of the ratings that is not certain, giving the chance
    term ``sum_k pi_k (1 - pi_k) / (q - 1)`` with ``pi_k`` the mean of the
    two raters' marginal proportions. The standard error is the delta-method
    (linearization) value over subjects, not Gwet's finite-population form.

    Args:
        rater_a: Category assigned by the first rater to each subject.
        rater_b: Category assigned by the second rater, same subjects.
        categories: All admissible categories; defaults to the observed
            ones. The number of categories enters the chance term.
        level: Confidence level of the normal interval.

    Returns:
        The coefficient, the agreement terms and the interval. When every
        subject falls in one category the chance term is zero and ``AC1``
        equals the observed agreement.

    Raises:
        ValueError: If fewer than two subjects are given, the lists differ in
            length, fewer than two categories exist, or a rating is not an
            admissible category.

    Equation:
        [EQ-MEAS-PT-004].

    References:
        [REF-GWET-2008].

    """
    known_labels(rater_a, "rater_a")
    known_labels(rater_b, "rater_b")
    if len(rater_a) != len(rater_b):
        raise ValueError("the two raters need the same number of subjects")
    n = len(rater_a)
    if n < 2:
        raise ValueError("at least two subjects are required")
    conf = require_probability(level, name="level")
    if categories is None:
        cats = sorted(set(rater_a) | set(rater_b), key=repr)
    else:
        cats = list(dict.fromkeys(categories))
    q = len(cats)
    if q < 2:
        raise ValueError("at least two categories are required")
    known = set(cats)
    if not (set(rater_a) <= known and set(rater_b) <= known):
        raise ValueError("a rating is not in the list of categories")
    agree = [1.0 if x == y else 0.0 for x, y in zip(rater_a, rater_b, strict=True)]
    pa = math.fsum(agree) / n
    counts: dict[Hashable, float] = dict.fromkeys(cats, 0.0)
    for x, y in zip(rater_a, rater_b, strict=True):
        counts[x] += 0.5
        counts[y] += 0.5
    pi = {k: counts[k] / n for k in cats}
    pe = math.fsum(v * (1.0 - v) for v in pi.values()) / (q - 1)
    ac1 = (pa - pe) / (1.0 - pe)
    influence: list[float] = []
    for x, y, al in zip(rater_a, rater_b, agree, strict=True):
        pe_l = math.fsum(
            (0.5 * ((x == k) + (y == k))) * (1.0 - pi[k]) for k in cats
        ) / (q - 1)
        influence.append(((al - pa) - 2.0 * (1.0 - ac1) * (pe_l - pe)) / (1.0 - pe))
    se = math.sqrt(math.fsum(v * v for v in influence) / (n * (n - 1)))
    z = _normal_quantile(0.5 + conf / 2.0)
    return GwetAc1(n, q, pa, pe, ac1, se, (ac1 - z * se, ac1 + z * se), conf)


# ---------------------------------------------------------- McDonald omega


@dataclass(frozen=True)
class McDonaldOmega:
    """McDonald's omega of a one-factor model.

    Args:
        omega: ``(sum loadings)^2 / total variance of the sum score``.
        common_variance: ``(sum loadings)^2``.
        error_variance: Sum of uniquenesses plus twice the error
            covariances, when given.
        items: Number of items.

    References:
        [EQ-MEAS-PT-005], [REF-MCDONALD-1999].

    """

    omega: float
    common_variance: float
    error_variance: float
    items: int


@_equation("EQ-MEAS-PT-005")
@_source("REF-MCDONALD-1999", where=None, relation="background")
@_scientific_method(
    "uncertis.mcdonald_omega",
    operation="measurement.comparison.internal_consistency_reliability",
)
def mcdonald_omega(
    loadings: Sequence[float],
    *,
    uniquenesses: Sequence[float] | None = None,
    error_covariances: Sequence[Sequence[float]] | None = None,
) -> McDonaldOmega:
    """Compute McDonald's omega from one-factor loadings.

    Without ``uniquenesses`` the items are taken as standardized and
    ``psi_j = 1 - lambda_j^2``. An error covariance matrix (off-diagonal
    entries, symmetric) adds ``2 sum_{j<k} c_jk`` to the error variance; omega
    then is the reliability of the sum score when errors are correlated,
    which alpha overstates.

    Args:
        loadings: Factor loadings of the items on the common factor.
        uniquenesses: Error variances of the items.
        error_covariances: Square symmetric matrix of error covariances; its
            diagonal is ignored.

    Returns:
        Omega, the common variance and the error variance.

    Raises:
        ValueError: If fewer than two items are given, a uniqueness is not
            positive, a standardized loading has modulus at least one, or
            the error covariance matrix is not square and symmetric.

    Equation:
        [EQ-MEAS-PT-005].

    References:
        [REF-MCDONALD-1999].

    """
    lam = [require_finite_real(v, name="loading") for v in loadings]
    k = len(lam)
    if k < 2:
        raise ValueError("at least two items are required")
    if uniquenesses is None:
        if any(abs(v) >= 1.0 for v in lam):
            raise ValueError("standardized loadings must have modulus below 1")
        psi = [1.0 - v * v for v in lam]
    else:
        if len(uniquenesses) != k:
            raise ValueError("one uniqueness per item is required")
        psi = [require_finite_real(v, name="uniqueness") for v in uniquenesses]
        if any(v <= 0.0 for v in psi):
            raise ValueError("uniquenesses must be positive")
    off = 0.0
    if error_covariances is not None:
        cov = [
            [require_finite_real(v, name="covariance") for v in row]
            for row in error_covariances
        ]
        if len(cov) != k or any(len(row) != k for row in cov):
            raise ValueError("the error covariance matrix must be k x k")
        for i in range(k):
            for j in range(i + 1, k):
                if abs(cov[i][j] - cov[j][i]) > 1e-12 * (1.0 + abs(cov[i][j])):
                    raise ValueError("the error covariance matrix must be symmetric")
                off += 2.0 * cov[i][j]
    common = math.fsum(lam) ** 2
    error = math.fsum(psi) + off
    if not common + error > 0.0:
        raise ValueError("the total variance must be positive")
    return McDonaldOmega(common / (common + error), common, error, k)


# ------------------------------------------- repeated-measures Bland-Altman


@dataclass(frozen=True)
class RepeatedBlandAltman:
    """Limits of agreement with repeated measurements, constant true value.

    Args:
        n_subjects: Number of individuals ``N``.
        multiplier: Factor ``k`` of the limits.
        bias: Mean over individuals of ``mean(method 1) - mean(method 2)``.
        bias_se: ``sd(D_i) / sqrt(N)`` with ``D_i`` the individual
            difference of means.
        bias_interval: Student-t interval for the bias on ``N - 1`` degrees
            of freedom.
        within_variance_1: Pooled within-individual variance of method 1.
        within_variance_2: The same for method 2.
        interaction_variance_raw: Unconstrained moment estimate of the
            method-by-individual variance ``sigma_B^2``.
        interaction_variance: ``max(raw, 0)``.
        difference_variance: ``sigma_B^2 + sigma_1w^2 + sigma_2w^2``, the
            variance of the difference of two single readings.
        limits: ``bias +- k sqrt(difference_variance)``.
        level: Confidence level of ``bias_interval``.

    References:
        [EQ-MEAS-PT-006], [REF-BLAND-ALTMAN-2007].

    """

    n_subjects: int
    multiplier: float
    bias: float
    bias_se: float
    bias_interval: tuple[float, float]
    within_variance_1: float
    within_variance_2: float
    interaction_variance_raw: float
    interaction_variance: float
    difference_variance: float
    limits: tuple[float, float]
    level: float


@_equation("EQ-MEAS-PT-006")
@_source("REF-BLAND-ALTMAN-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.repeated_bland_altman",
    operation="measurement.comparison.limits_of_agreement",
)
def repeated_bland_altman(
    subjects: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    multiplier: float = 1.96,
    level: float = 0.95,
) -> RepeatedBlandAltman:
    """Estimate limits of agreement with several readings per individual.

    Implements the case where the true value of an individual is constant across its
    repeated readings (the true value varying within an individual is in
    :mod:`uncertis.measurement.quality_control.unbalanced_studies`, for paired
    readings). With ``y_kij = mu_i + a_k + b_ki + e_kij`` for method ``k``, the
    difference of individual means has variance
    ``sigma_B^2 + sigma_1w^2 / m_1i + sigma_2w^2 / m_2i``; the within variances are
    pooled over individuals and ``sigma_B^2`` follows from the moments of the
    differences. The limits describe the difference of two single readings and a naive
    analysis that pools all pairs as independent makes the bias interval too narrow.

    Args:
        subjects: For each individual the readings of method 1 and of
            method 2; each list has at least one reading.
        multiplier: Factor of the limits, 1.96 or 2.
        level: Confidence level of the bias interval.

    Returns:
        The bias with its interval, the variance components and the limits.
        A negative moment estimate of ``sigma_B^2`` is kept raw and the
        limits use zero.

    Raises:
        ValueError: If fewer than three individuals are given, a method has
            no replicated individual, or a reading is not finite.

    Equation:
        [EQ-MEAS-PT-006].

    References:
        [REF-BLAND-ALTMAN-2007].

    """
    k = require_finite_real(multiplier, name="multiplier")
    if k <= 0.0:
        raise ValueError("multiplier must be positive")
    conf = require_probability(level, name="level")
    big_n = len(subjects)
    if big_n < 3:
        raise ValueError("at least three individuals are required")
    rows: list[tuple[list[float], list[float]]] = []
    for first, second in subjects:
        f = [require_finite_real(v, name="reading") for v in first]
        s = [require_finite_real(v, name="reading") for v in second]
        if not f or not s:
            raise ValueError("each individual needs readings from both methods")
        rows.append((f, s))

    def pooled(index: int) -> float:
        """Pool the within-individual variance of one method.

        Args:
            index: 0 for method 1, 1 for method 2.

        Returns:
            Sum of squares about individual means over the degrees of
            freedom.

        References:
            [EQ-MEAS-PT-006].

        """
        ss, dof = 0.0, 0
        for row in rows:
            r = row[index]
            m = math.fsum(r) / len(r)
            ss += math.fsum((v - m) ** 2 for v in r)
            dof += len(r) - 1
        if dof == 0:
            raise ValueError("each method needs at least one replicated individual")
        return ss / dof

    s1w, s2w = pooled(0), pooled(1)
    diffs = [math.fsum(f) / len(f) - math.fsum(s) / len(s) for f, s in rows]
    bias = math.fsum(diffs) / big_n
    s_d2 = math.fsum((d - bias) ** 2 for d in diffs) / (big_n - 1)
    mean_noise = math.fsum(s1w / len(f) + s2w / len(s) for f, s in rows) / big_n
    raw = s_d2 - mean_noise
    sigma_b = max(raw, 0.0)
    total = sigma_b + s1w + s2w
    se = math.sqrt(s_d2 / big_n)
    half = float(StudentT(big_n - 1).quantile(0.5 + conf / 2.0)) * se
    spread = k * math.sqrt(total)
    return RepeatedBlandAltman(
        n_subjects=big_n,
        multiplier=k,
        bias=bias,
        bias_se=se,
        bias_interval=(bias - half, bias + half),
        within_variance_1=s1w,
        within_variance_2=s2w,
        interaction_variance_raw=raw,
        interaction_variance=sigma_b,
        difference_variance=total,
        limits=(bias - spread, bias + spread),
        level=conf,
    )
