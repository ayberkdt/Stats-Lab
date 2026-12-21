"""Score test of a ratio of two proportions against a noninferiority margin.

For a test group with response proportion ``p_T`` and a control group with
``p_C`` the claim is made on the ratio ``p_T / p_C``: with higher responses
better, ``H0: p_T / p_C <= theta0`` with ``0 < theta0 <= 1``; with lower
better (adverse events), ``H0: p_T / p_C >= theta0`` with ``theta0 >= 1``.
This module computes

- the constrained maximum-likelihood proportions under ``p_T = theta0 p_C``,
  from a quadratic equation derived here, the root chosen by the likelihood
  and the boundary candidates always tried [EQ-MEAS-INT-060];
- the score statistic ``z = (p_T_hat - theta0 p_C_hat) / sqrt(v0)`` with the
  null variance at the constrained estimates, equal to the signed square root
  of the Rao score statistic of the two-binomial model [EQ-MEAS-INT-061];
- the exact size of the test for small samples, by enumeration of the
  rejection region and of the binomial probabilities over a grid of true
  proportions in the null hypothesis [EQ-MEAS-INT-062].

At ``theta0 = 1`` the statistic is the pooled two-sample score statistic of a
test of equal proportions.

Not implemented here: a continuity or small-sample correction, a
Miettinen-Nurminen bias factor, stratified analyses and sample-size formulas
(the confidence interval for the ratio is in
:mod:`uncertis.measurement.comparison.ratio_interval`). No source read prints a ratio
test, so
every formula is derived here and checked by independent routes in the tests.

Experimental (unreleased; ADR-0241).

References:
    [EQ-MEAS-INT-060], [EQ-MEAS-INT-061], [EQ-MEAS-INT-062]; the difference
    version of the score test is [EQ-MEAS-INT-019] with [REF-ANDERSON-2022-FM].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.comparison.noninferiority import (
    _check_counts,
    _loglik,
    _one_sided_alpha,
    _pmf_vector,
)
from uncertis.stats.distributions import Normal

__all__ = [
    "RatioNoninferiorityTest",
    "RatioSizeResult",
    "ratio_noninferiority_test",
    "ratio_test_size",
    "restricted_ratio_proportions",
]

_NORMAL = Normal(0.0, 1.0)


@_equation("EQ-MEAS-INT-060")
def _check_ratio(theta: float, higher_is_better: bool) -> float:
    """Validate the margin ratio of a noninferiority claim.

    Args:
        theta: Margin ratio ``theta0``.
        higher_is_better: Direction of the claim.

    Returns:
        The ratio as a float.

    Raises:
        ValueError: If it is not finite, or not in ``(0, 1]`` when higher is
            better, or not at least 1 when lower is better.

    References:
        [EQ-MEAS-INT-060]. No mathematical equation is evaluated.

    """
    t = float(theta)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError("margin ratio must be positive and finite")
    if higher_is_better and t > 1.0:
        raise ValueError("margin ratio must lie in (0, 1] when higher is better")
    if not higher_is_better and t < 1.0:
        raise ValueError("margin ratio must be at least 1 when lower is better")
    return t


@_equation("EQ-MEAS-INT-060")
def _ratio_log_likelihood(
    x1: int, n1: int, x2: int, n2: int, theta: float, p: float
) -> float:
    """Return the log-likelihood along the line ``p1 = theta p``, ``p2 = p``.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        theta: Imposed ratio.
        p: Control proportion, in ``[0, min(1, 1 / theta)]``.

    Returns:
        The two-binomial log-likelihood up to a constant.

    References:
        [EQ-MEAS-INT-060].

    """
    return _loglik(x1, n1, x2, n2, min(1.0, theta * p), p)


@_equation("EQ-MEAS-INT-019")
@_equation("EQ-MEAS-INT-060")
@_scientific_method(
    "uncertis.restricted_ratio_proportions",
    operation="measurement.comparison.restricted_mle",
)
def restricted_ratio_proportions(
    x1: int, n1: int, x2: int, n2: int, ratio: float
) -> tuple[float, float]:
    """Return the maximum-likelihood proportions with a fixed ratio.

    Maximizes the product of two binomial likelihoods subject to
    ``p1 = theta p2``. With ``X = x1 + x2`` and ``N = n1 + n2`` the
    stationary points in ``p2`` are the roots of
    ``theta N p^2 - (x1 + n2 + theta (x2 + n1)) p + X = 0`` (derived here);
    the log-likelihood is concave along the line, so the maximizer is the
    best of the two roots inside ``[0, min(1, 1 / theta)]`` and the two end
    points, chosen by the likelihood.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        ratio: Imposed value of ``p1 / p2``, positive and finite.

    Returns:
        ``(p1_tilde, p2_tilde)``.

    Raises:
        ValueError: If a count is invalid or the ratio is not positive and
            finite.

    Equation:
        [EQ-MEAS-INT-060].

    References:
        [EQ-MEAS-INT-060] (derived here; the difference analogue is
        [EQ-MEAS-INT-019]).

    """
    _check_counts(x1, n1, "group one")
    _check_counts(x2, n2, "group two")
    theta = float(ratio)
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError("ratio must be positive and finite")
    pmax = min(1.0, 1.0 / theta)
    total = x1 + x2
    a = theta * (n1 + n2)
    b = x1 + n2 + theta * (x2 + n1)
    candidates = [0.0, pmax]
    disc = b * b - 4.0 * a * total
    if disc >= 0.0 and total > 0:
        q = 0.5 * (b + math.sqrt(disc))
        candidates.extend([total / q, q / a])
    best_p = 0.0
    best_ll = -math.inf
    for cand in candidates:
        if not 0.0 <= cand <= pmax:
            continue
        ll = _ratio_log_likelihood(x1, n1, x2, n2, theta, cand)
        if ll > best_ll:
            best_ll, best_p = ll, cand
    return min(1.0, theta * best_p), best_p


@_equation("EQ-MEAS-INT-061")
def _ratio_z(
    x1: int, n1: int, x2: int, n2: int, theta: float
) -> tuple[float, float, float, float]:
    """Return the score statistic and the constrained estimates.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        theta: Null ratio.

    Returns:
        ``(z, v0, p1_tilde, p2_tilde)`` with
        ``z = (p1_hat - theta p2_hat) / sqrt(v0)``; ``z`` is ``0`` when
        both the numerator and the variance vanish and infinite when only
        the variance does.

    References:
        [EQ-MEAS-INT-061].

    """
    p1, p2 = restricted_ratio_proportions(x1, n1, x2, n2, theta)
    v0 = p1 * (1.0 - p1) / n1 + theta * theta * p2 * (1.0 - p2) / n2
    num = x1 / n1 - theta * x2 / n2
    if v0 <= 0.0:
        if abs(num) <= 1e-15:
            return 0.0, 0.0, p1, p2
        return math.copysign(math.inf, num), 0.0, p1, p2
    return num / math.sqrt(v0), v0, p1, p2


@dataclass(frozen=True)
class RatioNoninferiorityTest:
    """Score test of a ratio of proportions against a margin ratio.

    Attributes:
        ratio: Observed ``p_T_hat / p_C_hat`` (``inf`` when only the control
            proportion is zero, ``nan`` when both are).
        margin_ratio: Margin ratio ``theta0``.
        higher_is_better: Direction of the claim.
        alpha: One-sided level.
        z: Score statistic; large values favour noninferiority when higher is
            better and small (negative) ones when lower is better.
        p_value: One-sided p-value.
        variance_null: Estimated variance of the numerator under the null.
        restricted_test: Constrained estimate of ``p_T``.
        restricted_control: Constrained estimate of ``p_C``.
        noninferior: Whether the null is rejected at ``alpha``.
        notes: Remarks on degenerate tables.

    References:
        [EQ-MEAS-INT-061]. No mathematical equation is evaluated.

    """

    ratio: float
    margin_ratio: float
    higher_is_better: bool
    alpha: float
    z: float
    p_value: float
    variance_null: float
    restricted_test: float
    restricted_control: float
    noninferior: bool
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-061")
def _tail(z: float, upper: bool) -> float:
    """Return the standard normal upper or lower tail at ``z``.

    Args:
        z: Statistic, possibly infinite.
        upper: ``True`` for ``P(Z >= z)``, ``False`` for ``P(Z <= z)``.

    Returns:
        The tail probability.

    References:
        [EQ-MEAS-INT-061].

    """
    if not math.isfinite(z):
        return 0.0 if (z > 0) == upper else 1.0
    return float(_NORMAL.cdf(-z if upper else z))


@_equation("EQ-MEAS-INT-061")
@_scientific_method(
    "uncertis.ratio_noninferiority_test",
    operation="measurement.comparison.noninferiority_test",
)
def ratio_noninferiority_test(
    x_test: int,
    n_test: int,
    x_control: int,
    n_control: int,
    margin_ratio: float,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.025,
) -> RatioNoninferiorityTest:
    """Run the score test of ``p_T / p_C`` against a margin ratio.

    Higher is better: ``H0: p_T / p_C <= theta0`` and noninferiority is
    declared when ``z > z_(1-alpha)``. Lower is better:
    ``H0: p_T / p_C >= theta0`` and noninferiority is declared when
    ``z < -z_(1-alpha)``. The variance is the null variance at the
    constrained estimates, without a small-sample factor. A failed test is
    inconclusive, never evidence of inferiority.

    Args:
        x_test: Responders in the test group.
        n_test: Size of the test group.
        x_control: Responders in the control group.
        n_control: Size of the control group.
        margin_ratio: ``theta0`` in ``(0, 1]`` (higher is better) or at least
            1 (lower is better).
        higher_is_better: Direction of the claim.
        alpha: One-sided level in ``(0, 1/2)``.

    Returns:
        The test with the constrained estimates.

    Raises:
        ValueError: If counts, ratio or level are invalid.

    Equation:
        [EQ-MEAS-INT-061].

    References:
        [EQ-MEAS-INT-061] (derived here).

    """
    _check_counts(x_test, n_test, "test")
    _check_counts(x_control, n_control, "control")
    theta = _check_ratio(margin_ratio, higher_is_better)
    a = _one_sided_alpha(alpha)
    zc = float(_NORMAL.quantile(1.0 - a))
    z, v0, p1, p2 = _ratio_z(x_test, n_test, x_control, n_control, theta)
    notes: list[str] = []
    if v0 <= 0.0:
        notes.append("null variance is zero: statistic is degenerate")
    if x_test in (0, n_test) and x_control in (0, n_control):
        notes.append("both observed proportions are 0 or 1: corner table")
    pt, pc = x_test / n_test, x_control / n_control
    if pc > 0.0:
        observed = pt / pc
    else:
        observed = math.nan if pt == 0.0 else math.inf
    reject = z > zc if higher_is_better else z < -zc
    return RatioNoninferiorityTest(
        ratio=observed,
        margin_ratio=theta,
        higher_is_better=higher_is_better,
        alpha=a,
        z=z,
        p_value=_tail(z, upper=higher_is_better),
        variance_null=v0,
        restricted_test=p1,
        restricted_control=p2,
        noninferior=bool(reject),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class RatioSizeResult:
    """Exact size of the ratio score test over a grid of null proportions.

    Attributes:
        size: Largest rejection probability found over the grid.
        p_test: Test proportion at the largest value.
        p_control: Control proportion at the largest value.
        on_boundary: Whether the largest value is on ``p_T = theta0 p_C``.
        boundary_size: Largest rejection probability on the boundary grid.
        interior_size: Largest rejection probability on the interior grid
            (``0.0`` when the interior grid is empty).
        n_points: Number of proportion pairs evaluated.
        n_reject: Number of tables in the rejection region.
        min_gap: Smallest distance of a statistic from the critical value
            over all tables with a finite statistic (a ``0`` would be a tie).
        rejection_region: The rejected tables ``(x_test, x_control)``.

    References:
        [EQ-MEAS-INT-062]. No mathematical equation is evaluated.

    """

    size: float
    p_test: float
    p_control: float
    on_boundary: bool
    boundary_size: float
    interior_size: float
    n_points: int
    n_reject: int
    min_gap: float
    rejection_region: tuple[tuple[int, int], ...]


@_equation("EQ-MEAS-INT-062")
@_scientific_method(
    "uncertis.ratio_test_size", operation="measurement.comparison.test_size"
)
def ratio_test_size(
    n_test: int,
    n_control: int,
    margin_ratio: float,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.025,
    boundary_points: int = 1000,
    interior_grid: int = 20,
) -> RatioSizeResult:
    """Return the exact size of the ratio score test by enumeration.

    Every table ``(x_T, x_C)`` is classified by the statistic of
    :func:`ratio_noninferiority_test`; the rejection probability of the
    resulting region is the sum of the product binomial probabilities, and
    its supremum over the null hypothesis is searched on the boundary line
    ``p_T = theta0 p_C`` at ``boundary_points`` values of ``p_C`` and on an
    ``interior_grid x interior_grid`` lattice of null points. The maximum
    is a lower bound of the supremum, since the probability oscillates
    between grid points.

    Args:
        n_test: Size of the test group.
        n_control: Size of the control group.
        margin_ratio: ``theta0`` as in :func:`ratio_noninferiority_test`.
        higher_is_better: Direction of the claim.
        alpha: One-sided level in ``(0, 1/2)``.
        boundary_points: Number of control proportions on the boundary.
        interior_grid: Resolution of the lattice of interior points.

    Returns:
        The size and where it is attained.

    Raises:
        ValueError: If sizes, ratio, level or grid sizes are invalid.

    Equation:
        [EQ-MEAS-INT-062].

    References:
        [EQ-MEAS-INT-062] (derived here).

    """
    _check_counts(0, n_test, "test")
    _check_counts(0, n_control, "control")
    theta = _check_ratio(margin_ratio, higher_is_better)
    a = _one_sided_alpha(alpha)
    if boundary_points < 2 or interior_grid < 0:
        raise ValueError("boundary_points must be at least 2, interior_grid >= 0")
    zc = float(_NORMAL.quantile(1.0 - a))
    region: list[tuple[int, int]] = []
    rows: list[list[int]] = []
    gap = math.inf
    for x1 in range(n_test + 1):
        row: list[int] = []
        for x2 in range(n_control + 1):
            z = _ratio_z(x1, n_test, x2, n_control, theta)[0]
            signed = z if higher_is_better else -z
            if math.isfinite(signed):
                gap = min(gap, abs(signed - zc))
            if signed > zc:
                row.append(x2)
                region.append((x1, x2))
        rows.append(row)

    def reject_prob(p1: float, p2: float) -> float:
        """Return the rejection probability at ``(p1, p2)``.

        Args:
            p1: Test proportion.
            p2: Control proportion.

        Returns:
            The sum of the product binomial probabilities over the region.

        References:
            [EQ-MEAS-INT-062].

        """
        f1 = _pmf_vector(n_test, p1)
        f2 = _pmf_vector(n_control, p2)
        return math.fsum(
            f1[x1] * math.fsum(f2[x2] for x2 in r) for x1, r in enumerate(rows)
        )

    best = (-1.0, 0.0, 0.0, True)
    best_boundary = 0.0
    n_points = 0
    top = min(1.0, 1.0 / theta)
    for i in range(1, boundary_points + 1):
        p2 = top * i / boundary_points
        p1 = min(1.0, theta * p2)
        size = reject_prob(p1, p2)
        n_points += 1
        best_boundary = max(best_boundary, size)
        if size > best[0]:
            best = (size, p1, p2, True)
    best_interior = 0.0
    g = interior_grid
    for i in range(g + 1):
        for j in range(1, g + 1):
            p1, p2 = i / g, j / g
            inside = p1 <= theta * p2 if higher_is_better else p1 >= theta * p2
            if not inside or abs(p1 - theta * p2) <= 1e-12:
                continue
            size = reject_prob(p1, p2)
            n_points += 1
            best_interior = max(best_interior, size)
            if size > best[0]:
                best = (size, p1, p2, False)
    return RatioSizeResult(
        size=best[0],
        p_test=best[1],
        p_control=best[2],
        on_boundary=best[3],
        boundary_size=best_boundary,
        interior_size=best_interior,
        n_points=n_points,
        n_reject=len(region),
        min_gap=gap,
        rejection_region=tuple(region),
    )
