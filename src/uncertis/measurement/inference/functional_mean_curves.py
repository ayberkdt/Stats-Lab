"""Permutation test of two mean curves with unstudentized statistics.

Two groups of curves are observed on one common grid of ``m`` points, ``n1``
curves in the first group and ``n2`` in the second.
:func:`mean_curve_permutation_test` tests the equality of the two mean
curves. With ``d_j = ybar1_j - ybar2_j`` the difference of the group means
the two global statistics are the sup-norm ``T_sup = max_j |d_j|`` and the
integrated square ``T_L2 = sum_j w_j d_j^2`` with the trapezoid weights
``w_j`` of the grid (the squared L2 norm of the difference, so its p-value
is that of the L2 norm) [EQ-MEAS-INT-100]. Neither statistic is studentized:
the grid points are weighed by the raw size of the difference, in the units
of the measurand. When the groups have the same distribution (every one of
the ``C(n1 + n2, n1)`` assignments of the pooled curves to the labels is
then equally likely) the p-value is the share of assignments with a
statistic at least as large, ``#{T(pi) >= T_obs} / C(N, n1)`` when all are
enumerated, and ``(1 + #{b: T(pi_b) >= T_obs}) / (1 + B)`` over ``B`` seeded
random assignments otherwise [EQ-MEAS-INT-101]. The exact p-value includes
the observed assignment, so its smallest value is ``1 / C(N, n1)`` (``2 /
C(N, n1)`` for equal sizes, where an assignment and its complement have the
same statistic); with 2 + 2 curves it is ``1 / 3`` and with 3 + 3 curves
``0.1``, so such small groups cannot reject at 0.05.

When to use which test. Use this test when the difference is wanted in the
units of the measurand, when a group has only two curves (the studentized
test needs three), or when a grid point has a group variance near zero (the
studentized test floors it and may give an infinite statistic). Use
:func:`uncertis.measurement.functional_permutation_test`, whose statistics
are studentized, when the grid points have very different spreads and a
large difference at a noisy point should count less than the same difference
at a quiet one.

Validity. The test is exact (up to the tie rule below) for the hypothesis
that the two groups have the same distribution, not for the hypothesis of
equal means alone. With unequal covariances and unequal group sizes the level
for equal means can be far from the nominal one: in a seeded simulation of
the review of this package (4 curves of standard deviation 2.0 against 10
curves of 0.5, 6 grid points, 400 records) the rejection rate at 0.05 was
0.30 for ``T_sup`` and 0.29 for ``T_L2``, and the studentized statistics
were less distorted (0.18 and 0.15) but not valid either. Neither test
should be read as a test of equal means alone when the spreads differ.
Tie rule: a permuted statistic at least ``T_obs (1 - 1e-9)`` counts as at
least ``T_obs``, so that exact ties of integer data are counted as ties in
spite of rounding. The p-value is therefore exact only up to this relative
tolerance: near-ties within it count as ties (conservative), and when the
data spread exceeds ``T_obs`` by about ``1e7`` or more, rounding of the
permuted statistics can hide a true tie, so that the p-value can be
slightly too small (seen once in 2000 integer cases of the review, 0.9
against an exact 1.0).

What is derived here and what is not: the two statistics, the p-value rules
and the tie rule are derived here. The permutation argument and the validity
of the sampled p-value are classical and were not read in this work; both
are checked in the tests by independent routes (a second enumeration in
exact fractions, a replay of the seeded draws, a Monte Carlo of the sampled
p-value and of the size with bands from the Monte Carlo standard error).

Weighted functional principal components with other weights than the
trapezoid ones are in :func:`uncertis.measurement.functional_pca` (the
``weights`` argument, [EQ-MEAS-INT-102], [EQ-MEAS-INT-103]).

Not implemented here: more than two groups, paired curves, curves on
different grids, smoothing, a multiplicity adjustment across the two
statistics and tests of equal covariance.

Experimental (unreleased; ADR-0320).

References:
    [EQ-MEAS-INT-100], [EQ-MEAS-INT-101]; the studentized global test is
    [EQ-MEAS-INT-082] and [EQ-MEAS-INT-083] of
    :mod:`uncertis.measurement.inference.functional_two_sample`.

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import integer_at_least, positive_int, seeded_generator
from uncertis.measurement.inference._shared import check_grid as _check_grid
from uncertis.measurement.inference.functional_two_sample import _trapezoid_weights

__all__ = ["MeanCurveTestResult", "mean_curve_permutation_test"]

_TIE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class MeanCurveTestResult:
    """Permutation test of the equality of two mean curves.

    Attributes:
        grid: Grid values.
        weights: Trapezoid weights of the grid.
        difference: Observed ``ybar1 - ybar2`` at each grid point.
        sup_statistic: Observed ``max_j |d_j|``.
        l2_statistic: Observed ``sum_j w_j d_j^2``.
        p_sup: Permutation p-value of the sup-norm statistic.
        p_l2: Permutation p-value of the integrated statistic.
        n_first: Number of curves of the first group.
        n_second: Number of curves of the second group.
        n_permutations: Number of assignments used (all of them when
            ``exact``, otherwise the number of sampled assignments).
        exact: Whether every assignment of the labels was enumerated.
        seed: Seed of the sampling generator (unused when ``exact``).

    References:
        [EQ-MEAS-INT-100], [EQ-MEAS-INT-101]. No mathematical equation is
        evaluated.

    """

    grid: tuple[float, ...]
    weights: tuple[float, ...]
    difference: tuple[float, ...]
    sup_statistic: float
    l2_statistic: float
    p_sup: float
    p_l2: float
    n_first: int
    n_second: int
    n_permutations: int
    exact: bool
    seed: int


@_equation("EQ-MEAS-INT-100")
def _check_group(curves: Sequence[Sequence[float]], name: str) -> list[list[float]]:
    """Validate one group of curves.

    Args:
        curves: ``n`` rows (curves) of ``m`` finite values each.
        name: Name of the group used in messages.

    Returns:
        The array as lists of floats.

    Raises:
        ValueError: If there are fewer than two curves, no grid point,
            ragged rows or a non-finite value.

    References:
        [EQ-MEAS-INT-100]. No mathematical equation is evaluated.

    """
    rows = [[float(v) for v in row] for row in curves]
    if len(rows) < 2:
        raise ValueError(f"{name} needs at least two curves")
    m = len(rows[0])
    if m < 1:
        raise ValueError(f"{name} curves must have at least one grid point")
    if any(len(r) != m for r in rows):
        raise ValueError(f"{name} curves must have the same number of grid points")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError(f"{name} curves must be finite")
    return rows


@_equation("EQ-MEAS-INT-100")
@_equation("EQ-MEAS-INT-101")
@_scientific_method(
    "uncertis.mean_curve_permutation_test",
    operation="measurement.inference.two_sample_mean_curve_test",
)
def mean_curve_permutation_test(
    group1: Sequence[Sequence[float]],
    group2: Sequence[Sequence[float]],
    *,
    grid: Sequence[float] | None = None,
    permutations: int = 2000,
    max_exact: int = 20000,
    seed: int = 0,
) -> MeanCurveTestResult:
    """Test the equality of two mean curves by permutation of the labels.

    The statistics are ``T_sup = max_j |d_j|`` and ``T_L2 = sum_j w_j
    d_j^2`` for ``d = ybar1 - ybar2`` and the trapezoid weights ``w`` of the
    grid [EQ-MEAS-INT-100]. Every assignment of the ``N = n1 + n2`` pooled
    curves to the first group (an index set of size ``n1``) gives a
    statistic ``T(pi)``. If ``C(N, n1) <= max_exact`` all assignments are
    enumerated and ``p = #{pi: T(pi) >= T_obs} / C(N, n1)``; otherwise
    ``permutations`` assignments are drawn with a seeded generator and
    ``p = (1 + #{b: T(pi_b) >= T_obs}) / (1 + B)`` [EQ-MEAS-INT-101]. A
    permuted statistic at least ``T_obs (1 - 1e-9)`` counts as equal to or
    above the observed one, so that exact ties of integer data are counted
    as ties in spite of rounding; the p-value is exact only up to this
    tolerance (see the module docstring). The reported statistics are the
    values the counts were made against (computed from the pooled, centred
    curves), which agree with ``difference`` to rounding.

    Args:
        group1: ``n1 >= 2`` curves of ``m`` values.
        group2: ``n2 >= 2`` curves of the same ``m`` values.
        grid: Optional strictly increasing grid used by the integral
            (``0, 1, ...`` when omitted).
        permutations: Number of sampled assignments when not exact, at
            least 99.
        max_exact: Largest number of assignments that is still enumerated.
        seed: Seed of the sampling generator.

    Returns:
        The observed statistics, their p-values and whether they are exact.

    Raises:
        ValueError: If the groups, grid or counts are invalid.

    Equation:
        [EQ-MEAS-INT-100], [EQ-MEAS-INT-101].

    References:
        [EQ-MEAS-INT-100], [EQ-MEAS-INT-101] (derived here; the permutation
        argument is classical and was not read).

    """
    rows1 = _check_group(group1, "group1")
    rows2 = _check_group(group2, "group2")
    n1, n2 = len(rows1), len(rows2)
    m = len(rows1[0])
    if len(rows2[0]) != m:
        raise ValueError("the groups must have the same number of grid points")
    integer_at_least(permutations, "permutations", 99)
    positive_int(max_exact, "max_exact")
    pts = _check_grid(grid, m)
    weights = tuple(_trapezoid_weights(pts))
    pooled = rows1 + rows2
    n = n1 + n2
    gmean = [math.fsum(r[j] for r in pooled) / n for j in range(m)]
    cols = [[r[j] - gmean[j] for r in pooled] for j in range(m)]
    tot = [math.fsum(col) for col in cols]

    def stats(idx1: Sequence[int]) -> tuple[float, float]:
        """Return the two global statistics of one assignment.

        Args:
            idx1: Indices of the pooled curves assigned to the first group.

        Returns:
            ``max_j |d_j|`` and ``sum_j w_j d_j^2`` for the assignment.

        References:
            [EQ-MEAS-INT-100] (derived here).

        """
        top = 0.0
        integral = 0.0
        for j in range(m):
            s1 = sum(map(cols[j].__getitem__, idx1))
            d = s1 / n1 - (tot[j] - s1) / n2
            top = max(top, abs(d))
            integral += weights[j] * d * d
        return top, integral

    sup_obs, l2_obs = stats(range(n1))
    lim_sup = sup_obs * (1.0 - _TIE_TOLERANCE)
    lim_l2 = l2_obs * (1.0 - _TIE_TOLERANCE)
    total = math.comb(n, n1)
    exact = total <= max_exact
    count_sup = count_l2 = 0
    if exact:
        used = total
        for idx in itertools.combinations(range(n), n1):
            a, b = stats(idx)
            count_sup += a >= lim_sup
            count_l2 += b >= lim_l2
        p_sup = count_sup / used
        p_l2 = count_l2 / used
    else:
        used = permutations
        rng = seeded_generator(seed)
        for _ in range(used):
            a, b = stats(rng.sample(range(n), n1))
            count_sup += a >= lim_sup
            count_l2 += b >= lim_l2
        p_sup = (1 + count_sup) / (1 + used)
        p_l2 = (1 + count_l2) / (1 + used)
    diff = tuple(
        math.fsum(r[j] for r in rows1) / n1 - math.fsum(r[j] for r in rows2) / n2
        for j in range(m)
    )
    return MeanCurveTestResult(
        grid=pts,
        weights=weights,
        difference=diff,
        sup_statistic=sup_obs,
        l2_statistic=l2_obs,
        p_sup=p_sup,
        p_l2=p_l2,
        n_first=n1,
        n_second=n2,
        n_permutations=used,
        exact=exact,
        seed=seed,
    )
