"""Two-sample simultaneous band and global tests for curves on a common grid.

Two groups of curves are observed on the same grid of ``m`` points, ``n1``
curves in the first group and ``n2`` in the second, with unequal sizes and
unequal covariances allowed. Writing ``d_j = ybar1_j - ybar2_j`` for the
difference of the group means and ``se_j^2 = s1_j^2 / n1 + s2_j^2 / n2`` for
its Welch standard error, the studentized difference is
``T_j = (d_j - delta_j) / se_j`` [EQ-MEAS-INT-080].

- :func:`mean_difference_band` is the simultaneous band
  ``d_j +- c se_j`` for the difference ``delta`` of the two mean curves. The
  constant ``c`` is the ``level`` quantile of ``max_j |T_j|`` from a seeded
  multiplier bootstrap with independent multipliers in the two groups, by
  the Gaussian maximum or the studentized wild statistic
  [EQ-MEAS-INT-081]. When the second group is a known constant curve
  (``reference``) the band is the one-sample band of
  :func:`uncertis.measurement.simultaneous_mean_band` shifted by that curve,
  with the same constant for the same seed.
- :func:`functional_permutation_test` is a global test of the equality of the
  two mean curves with the statistics ``max_j |t_j|`` and the integrated
  squared ``t`` (trapezoid rule on the grid) and permutation p-values, exact
  by enumeration of the group labels when their number is small and a seeded
  Monte Carlo sample of labels otherwise [EQ-MEAS-INT-082],
  [EQ-MEAS-INT-083].

The statistics of the permutation test are studentized, so a large difference
at a noisy grid point counts less than the same difference at a quiet one,
and each group needs three curves. For a distance between the mean curves in
the units of the measurand (the sup-norm and the integrated square of the
difference, unstudentized), for groups of two curves, or for grid points
with a group variance near zero use
:func:`uncertis.measurement.mean_curve_permutation_test` of
:mod:`uncertis.measurement.inference.functional_mean_curves`. With unequal covariances
and unequal group sizes neither test is guaranteed to have its nominal level
for the hypothesis of equal means.

Not implemented here: bands for curves observed on different grids or with
measurement error, paired groups, more than two groups, adjustment for
covariates, smoothing, and scaled or adaptive bands. No source read prints
these procedures, so the formulas are derived here (the permutation argument
is classical and was not read) and checked by independent routes in the
tests.

Experimental (unreleased; ADR-0283).

References:
    [EQ-MEAS-INT-080], [EQ-MEAS-INT-081], [EQ-MEAS-INT-082],
    [EQ-MEAS-INT-083]; the one-sample band is [EQ-MEAS-INT-072] and
    [EQ-MEAS-INT-073] of :mod:`uncertis.measurement.inference.functional_band`.

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul
from typing import Literal

from uncertis.core.validation import require_probability
from uncertis.stats.distributions import Normal, StudentT

__all__ = [
    "DifferenceBand",
    "PermutationTestResult",
    "functional_permutation_test",
    "mean_difference_band",
]

_NORMAL = Normal(0.0, 1.0)
Method = Literal["gaussian_max", "wild"]
Multiplier = Literal["gaussian", "rademacher"]
_TIE_TOLERANCE = 1e-9
_ZERO_VARIANCE = 1e-13


@dataclass(frozen=True)
class DifferenceBand:
    """Simultaneous band for the difference of two mean curves.

    Attributes:
        grid: Grid values (``0, 1, ...`` when none was given).
        difference: ``ybar1 - ybar2`` (or ``ybar1 - reference``).
        standard_error: Welch standard error ``sqrt(s1^2 / n1 + s2^2 / n2)``.
        lower: Lower band limit.
        upper: Upper band limit.
        critical_value: Simulated constant ``c`` of the simultaneous band.
        pointwise_values: Pointwise constant at each grid point (the normal
            quantile for ``"gaussian_max"``, the ``t`` quantile on the Welch
            degrees of freedom of the point for ``"wild"``, zero at constant
            points).
        pointwise_lower: Lower limit of the pointwise band.
        pointwise_upper: Upper limit of the pointwise band.
        bonferroni_value: Bonferroni constant over the varying points (with
            the smallest Welch degrees of freedom for ``"wild"``).
        degrees_of_freedom: Welch-Satterthwaite degrees of freedom at each
            grid point (zero at constant points).
        level: Joint coverage target.
        n_first: Number of curves of the first group.
        n_second: Number of curves of the second group (0 for a reference).
        varying_points: Number of grid points with a positive spread.
        draws: Number of simulated maxima.
        method: Statistic used.
        multiplier: Multiplier law used.
        seed: Seed of the generator.
        notes: Remarks on constant grid points.

    References:
        [EQ-MEAS-INT-080]. No mathematical equation is evaluated.

    """

    grid: tuple[float, ...]
    difference: tuple[float, ...]
    standard_error: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    critical_value: float
    pointwise_values: tuple[float, ...]
    pointwise_lower: tuple[float, ...]
    pointwise_upper: tuple[float, ...]
    bonferroni_value: float
    degrees_of_freedom: tuple[float, ...]
    level: float
    n_first: int
    n_second: int
    varying_points: int
    draws: int
    method: str
    multiplier: str
    seed: int
    notes: tuple[str, ...]


@dataclass(frozen=True)
class PermutationTestResult:
    """Global permutation test of the equality of two mean curves.

    Attributes:
        grid: Grid values.
        t_values: Observed Welch ``t`` at each grid point (zero at points
            where every curve agrees).
        max_statistic: Observed ``max_j |t_j|``.
        integrated_statistic: Observed trapezoid integral of ``t^2``.
        p_max: Permutation p-value of the maximum statistic.
        p_integrated: Permutation p-value of the integrated statistic.
        n_first: Number of curves of the first group.
        n_second: Number of curves of the second group.
        n_permutations: Number of label assignments used (all of them when
            ``exact``, otherwise the number of sampled assignments).
        exact: Whether every assignment of the labels was enumerated.
        seed: Seed of the sampling generator (unused when ``exact``).

    References:
        [EQ-MEAS-INT-083]. No mathematical equation is evaluated.

    """

    grid: tuple[float, ...]
    t_values: tuple[float, ...]
    max_statistic: float
    integrated_statistic: float
    p_max: float
    p_integrated: float
    n_first: int
    n_second: int
    n_permutations: int
    exact: bool
    seed: int


def _check_group(curves: Sequence[Sequence[float]], name: str) -> list[list[float]]:
    """Validate one group of curves.

    Args:
        curves: ``n`` rows (curves) of ``m`` finite values each.
        name: Name of the group used in messages.

    Returns:
        The array as lists of floats.

    Raises:
        ValueError: If there are fewer than three curves, no grid point,
            ragged rows or a non-finite value.

    References:
        [EQ-MEAS-INT-080]. No mathematical equation is evaluated.

    """
    rows = [[float(v) for v in row] for row in curves]
    if len(rows) < 3:
        raise ValueError(f"{name} needs at least three curves")
    m = len(rows[0])
    if m < 1:
        raise ValueError(f"{name} curves must have at least one grid point")
    if any(len(r) != m for r in rows):
        raise ValueError(f"{name} curves must have the same number of grid points")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError(f"{name} curves must be finite")
    return rows


def _check_grid(grid: Sequence[float] | None, m: int) -> tuple[float, ...]:
    """Return the grid values, validated, or ``0, 1, ...``.

    Args:
        grid: Optional ``m`` finite grid values.
        m: Number of grid points.

    Returns:
        The grid as a tuple of floats.

    Raises:
        ValueError: If the grid has the wrong length or a non-finite value.

    References:
        [EQ-MEAS-INT-080]. No mathematical equation is evaluated.

    """
    if grid is None:
        return tuple(float(j) for j in range(m))
    pts = tuple(float(g) for g in grid)
    if len(pts) != m or any(not math.isfinite(g) for g in pts):
        raise ValueError("grid must be finite with one value per grid point")
    return pts


def _centred(
    rows: list[list[float]],
) -> tuple[list[float], list[list[float]], list[float], list[bool]]:
    """Return the column means, centred columns, sums of squares and spread.

    Args:
        rows: ``n`` curves of ``m`` values.

    Returns:
        The column means, the centred columns (``m`` lists of ``n``), their
        sums of squares ``Q_j`` and whether each column varies (``Q_j``
        above ``n (1e-12 scale)^2`` with ``scale`` the largest absolute
        value, at least one).

    References:
        [EQ-MEAS-INT-080]. The mean and the sum of squares of [EQ-MEAS-INT-072].

    """
    n, m = len(rows), len(rows[0])
    mean = [sum(r[j] for r in rows) / n for j in range(m)]
    cols = [[r[j] - mean[j] for r in rows] for j in range(m)]
    quad = [sum(v * v for v in col) for col in cols]
    scale = max(1.0, max(abs(v) for r in rows for v in r))
    moves = [q > (1e-12 * scale) ** 2 * n for q in quad]
    return mean, cols, quad, moves


def _difference_constant(
    first: tuple[list[list[float]], list[float]],
    second: tuple[list[list[float]], list[float]] | None,
    method: str,
    multiplier: str,
    level: float,
    draws: int,
    seed: int,
) -> float:
    """Simulate the ``level`` quantile of the maximum absolute statistic.

    Args:
        first: Centred columns of the first group at the varying points and
            their sums of squares.
        second: The same for the second group, or ``None`` for a known
            reference curve.
        method: ``"gaussian_max"`` or ``"wild"``.
        multiplier: ``"gaussian"`` or ``"rademacher"`` (the Gaussian maximum
            always uses Gaussian multipliers).
        level: Joint coverage target.
        draws: Number of simulated maxima.
        seed: Seed of the generator.

    Returns:
        The order statistic of rank ``ceil(level (draws + 1))`` of the
        simulated maxima (the largest one when the rank exceeds ``draws``).

    References:
        [EQ-MEAS-INT-081] (derived here).

    """
    cols1, quad1 = first
    n1 = len(cols1[0])
    sq1 = [[v * v for v in col] for col in cols1]
    k = len(cols1)
    rng = random.Random(seed)
    if second is None:
        cols2: list[list[float]] = []
        quad2 = [0.0] * k
        sq2: list[list[float]] = []
        n2 = 0
    else:
        cols2, quad2 = second
        n2 = len(cols2[0])
        sq2 = [[v * v for v in col] for col in cols2]
    sd = [
        math.sqrt(quad1[j] / (n1 * n1) + (quad2[j] / (n2 * n2) if n2 else 0.0))
        for j in range(k)
    ]
    rademacher = method == "wild" and multiplier == "rademacher"

    def draw(n: int) -> list[float]:
        """Draw ``n`` multipliers.

        Args:
            n: Number of multipliers.

        Returns:
            Independent multipliers of the chosen law.

        References:
            [EQ-MEAS-INT-081] (derived here).

        """
        if rademacher:
            return [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
        return [rng.gauss(0.0, 1.0) for _ in range(n)]

    maxima: list[float] = []
    for _ in range(draws):
        xi1 = draw(n1)
        xi1sq = [x * x for x in xi1]
        if n2:
            xi2 = draw(n2)
            xi2sq = [x * x for x in xi2]
        top = 0.0
        for j in range(k):
            a1 = sum(map(mul, xi1, cols1[j]))
            num = a1 / n1
            if n2:
                a2 = sum(map(mul, xi2, cols2[j]))
                num -= a2 / n2
            if method == "gaussian_max":
                t = abs(num) / sd[j]
            else:
                v = (sum(map(mul, xi1sq, sq1[j])) - a1 * a1 / n1) / (n1 * (n1 - 1))
                if n2:
                    v += (sum(map(mul, xi2sq, sq2[j])) - a2 * a2 / n2) / (n2 * (n2 - 1))
                t = abs(num) / math.sqrt(v) if v > 0.0 else math.inf
            if t > top:
                top = t
        maxima.append(top)
    maxima.sort()
    rank = min(draws, math.ceil(level * (draws + 1)))
    return maxima[rank - 1]


def mean_difference_band(
    group1: Sequence[Sequence[float]],
    group2: Sequence[Sequence[float]] | None = None,
    *,
    reference: Sequence[float] | None = None,
    grid: Sequence[float] | None = None,
    level: float = 0.95,
    method: Method = "wild",
    multiplier: Multiplier = "rademacher",
    draws: int = 2000,
    seed: int = 0,
) -> DifferenceBand:
    """Return a simultaneous band for the difference of two mean curves.

    The band is ``d_j +- c se_j`` with ``d = ybar1 - ybar2``, ``se`` the Welch
    standard error and ``c`` the simulated ``level`` quantile of
    ``max_j |T_j|`` under a seeded multiplier bootstrap with independent
    multipliers in the two groups [EQ-MEAS-INT-081], so that the whole
    difference curve lies inside with probability about ``level``. With a
    known constant ``reference`` curve in place of the second group the band
    is the one-sample band of ``simultaneous_mean_band`` shifted by the
    reference, with the same constant for the same seed and settings.

    Args:
        group1: ``n1 >= 3`` curves, each a sequence of the same ``m`` values.
        group2: ``n2 >= 3`` curves on the same grid, or ``None`` when a
            ``reference`` is given.
        reference: Known curve of ``m`` values subtracted from the first mean
            (exactly one of ``group2`` and ``reference`` must be given).
        grid: Optional ``m`` grid values (only echoed back).
        level: Joint coverage target in ``(0, 1)``.
        method: ``"wild"`` (studentized in every draw, the default) or
            ``"gaussian_max"``.
        multiplier: Multiplier law of the wild bootstrap: ``"rademacher"``
            or ``"gaussian"``.
        draws: Number of simulated maxima, at least 100.
        seed: Seed of the pseudo-random generator.

    Returns:
        The band with its constant and the pointwise and Bonferroni
        constants for comparison.

    Raises:
        ValueError: If the groups, reference, grid, level, draws, method or
            multiplier are invalid, or no grid point varies.

    Equation:
        [EQ-MEAS-INT-080], [EQ-MEAS-INT-081].

    References:
        [EQ-MEAS-INT-080], [EQ-MEAS-INT-081] (derived here).

    """
    if (group2 is None) == (reference is None):
        raise ValueError("give exactly one of group2 and reference")
    rows1 = _check_group(group1, "group1")
    n1, m = len(rows1), len(rows1[0])
    rows2 = _check_group(group2, "group2") if group2 is not None else None
    if rows2 is not None and len(rows2[0]) != m:
        raise ValueError("the groups must have the same number of grid points")
    ref: list[float] | None = None
    if reference is not None:
        ref = [float(v) for v in reference]
        if len(ref) != m or any(not math.isfinite(v) for v in ref):
            raise ValueError("reference must be finite with one value per grid point")
    lev = require_probability(level, name="level")
    if not 0.0 < lev < 1.0:
        raise ValueError("level must lie in (0, 1)")
    if draws < 100:
        raise ValueError("draws must be at least 100")
    if method not in ("gaussian_max", "wild"):
        raise ValueError("method must be 'gaussian_max' or 'wild'")
    if multiplier not in ("gaussian", "rademacher"):
        raise ValueError("multiplier must be 'gaussian' or 'rademacher'")
    pts = _check_grid(grid, m)
    mean1, cols1, quad1, move1 = _centred(rows1)
    if rows2 is not None:
        n2 = len(rows2)
        mean2, cols2, quad2, move2 = _centred(rows2)
    else:
        n2 = 0
        mean2 = list(ref) if ref is not None else []
        cols2, quad2, move2 = [], [0.0] * m, [False] * m
    varying = [j for j in range(m) if move1[j] or move2[j]]
    if not varying:
        raise ValueError("every grid point is constant across the curves")
    vseq = [
        quad1[j] / (n1 * (n1 - 1)) + (quad2[j] / (n2 * (n2 - 1)) if n2 else 0.0)
        for j in range(m)
    ]
    se = [math.sqrt(vseq[j]) if j in varying else 0.0 for j in range(m)]
    diff = [mean1[j] - mean2[j] for j in range(m)]
    c = _difference_constant(
        ([cols1[j] for j in varying], [quad1[j] for j in varying]),
        ([cols2[j] for j in varying], [quad2[j] for j in varying]) if n2 else None,
        method,
        multiplier,
        lev,
        draws,
        seed,
    )
    alpha = 1.0 - lev
    k = len(varying)
    dof = [0.0] * m
    for j in varying:
        v1 = quad1[j] / (n1 * (n1 - 1))
        v2 = quad2[j] / (n2 * (n2 - 1)) if n2 else 0.0
        denom = v1 * v1 / (n1 - 1) + (v2 * v2 / (n2 - 1) if n2 else 0.0)
        dof[j] = (v1 + v2) ** 2 / denom
    point = [0.0] * m
    if method == "wild":
        for j in varying:
            point[j] = float(StudentT(dof[j]).quantile(1.0 - 0.5 * alpha))
        z_bonf = float(
            StudentT(min(dof[j] for j in varying)).quantile(1.0 - 0.5 * alpha / k)
        )
    else:
        z_one = float(_NORMAL.quantile(1.0 - 0.5 * alpha))
        for j in varying:
            point[j] = z_one
        z_bonf = float(_NORMAL.quantile(1.0 - 0.5 * alpha / k))
    notes: list[str] = []
    if k < m:
        notes.append(f"{m - k} constant grid point(s) have zero width")
    return DifferenceBand(
        grid=pts,
        difference=tuple(diff),
        standard_error=tuple(se),
        lower=tuple(diff[j] - c * se[j] for j in range(m)),
        upper=tuple(diff[j] + c * se[j] for j in range(m)),
        critical_value=c,
        pointwise_values=tuple(point),
        pointwise_lower=tuple(diff[j] - point[j] * se[j] for j in range(m)),
        pointwise_upper=tuple(diff[j] + point[j] * se[j] for j in range(m)),
        bonferroni_value=z_bonf,
        degrees_of_freedom=tuple(dof),
        level=lev,
        n_first=n1,
        n_second=n2,
        varying_points=k,
        draws=draws,
        method=method,
        multiplier=multiplier,
        seed=seed,
        notes=tuple(notes),
    )


def _trapezoid_weights(grid: tuple[float, ...]) -> list[float]:
    """Return the trapezoid-rule weights of a strictly increasing grid.

    Args:
        grid: Grid values; one point gets the weight one.

    Returns:
        Weights ``w_j`` with ``sum_j w_j f(t_j)`` the trapezoid integral.

    Raises:
        ValueError: If the grid is not strictly increasing.

    References:
        [EQ-MEAS-INT-082] (derived here).

    """
    m = len(grid)
    if m == 1:
        return [1.0]
    if any(grid[j + 1] <= grid[j] for j in range(m - 1)):
        raise ValueError("grid must be strictly increasing")
    w = [0.0] * m
    for j in range(m - 1):
        h = 0.5 * (grid[j + 1] - grid[j])
        w[j] += h
        w[j + 1] += h
    return w


def functional_permutation_test(
    group1: Sequence[Sequence[float]],
    group2: Sequence[Sequence[float]],
    *,
    grid: Sequence[float] | None = None,
    permutations: int = 2000,
    max_exact: int = 20000,
    seed: int = 0,
) -> PermutationTestResult:
    """Test the equality of two mean curves by permutation of the group labels.

    At each grid point the Welch ``t`` of the two groups is computed
    [EQ-MEAS-INT-082]. The two global statistics are ``max_j |t_j|`` and the
    trapezoid integral of ``t^2`` over the grid. Under the null that the two
    groups of curves have the same law every assignment of the pooled curves
    to the labels is equally likely, so the p-value of a statistic is the
    share of assignments with a statistic at least as large (exact by
    enumeration when ``C(n1 + n2, n1) <= max_exact``), or
    ``(1 + #{S* >= S}) / (1 + B)`` over ``B`` sampled assignments otherwise
    [EQ-MEAS-INT-083]. Grid points at which all pooled curves agree have
    ``t = 0`` throughout. A group variance below ``1e-13`` of the pooled
    variance is taken as zero, and a point where both group variances are
    zero with different means gives an infinite statistic.

    Args:
        group1: ``n1 >= 3`` curves of ``m`` values.
        group2: ``n2 >= 3`` curves of the same ``m`` values.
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
        [EQ-MEAS-INT-082], [EQ-MEAS-INT-083].

    References:
        [EQ-MEAS-INT-082], [EQ-MEAS-INT-083] (derived here; the permutation
        argument is classical and was not read).

    """
    rows1 = _check_group(group1, "group1")
    rows2 = _check_group(group2, "group2")
    n1, n2 = len(rows1), len(rows2)
    m = len(rows1[0])
    if len(rows2[0]) != m:
        raise ValueError("the groups must have the same number of grid points")
    if permutations < 99:
        raise ValueError("permutations must be at least 99")
    if max_exact < 1:
        raise ValueError("max_exact must be positive")
    pts = _check_grid(grid, m)
    weights = _trapezoid_weights(pts)
    pooled = rows1 + rows2
    n = n1 + n2
    scale = max(1.0, max(abs(v) for r in pooled for v in r))
    gmean = [sum(r[j] for r in pooled) / n for j in range(m)]
    cols = [[r[j] - gmean[j] for r in pooled] for j in range(m)]
    sqs = [[v * v for v in col] for col in cols]
    tot = [sum(col) for col in cols]
    totsq = [sum(sq) for sq in sqs]
    active = [j for j in range(m) if totsq[j] > (1e-12 * scale) ** 2 * n]
    floor = [_ZERO_VARIANCE * totsq[j] / (n - 1) for j in range(m)]

    def stats(idx1: Sequence[int]) -> tuple[list[float], float, float]:
        """Return the Welch ``t`` values and the two global statistics.

        Args:
            idx1: Indices of the pooled curves assigned to the first group.

        Returns:
            The ``t`` value at every grid point, the maximum of their
            absolute values and the trapezoid integral of their squares.

        References:
            [EQ-MEAS-INT-082] (derived here).

        """
        tv = [0.0] * m
        top = 0.0
        integral = 0.0
        for j in active:
            col, sq = cols[j], sqs[j]
            s1 = sum(map(col.__getitem__, idx1))
            q1 = sum(map(sq.__getitem__, idx1))
            s2, q2 = tot[j] - s1, totsq[j] - q1
            v1 = max(0.0, (q1 - s1 * s1 / n1) / (n1 - 1))
            v2 = max(0.0, (q2 - s2 * s2 / n2) / (n2 - 1))
            if v1 < floor[j]:
                v1 = 0.0
            if v2 < floor[j]:
                v2 = 0.0
            d = s1 / n1 - s2 / n2
            se2 = v1 / n1 + v2 / n2
            t = d / math.sqrt(se2) if se2 > 0.0 else math.copysign(math.inf, d)
            tv[j] = t
            top = max(top, abs(t))
            integral += weights[j] * t * t
        return tv, top, integral

    t_obs, max_obs, int_obs = stats(range(n1))
    lim_max = max_obs * (1.0 - _TIE_TOLERANCE)
    lim_int = int_obs * (1.0 - _TIE_TOLERANCE)
    total = math.comb(n, n1)
    exact = total <= max_exact
    count_max = count_int = 0
    if exact:
        used = total
        for idx in itertools.combinations(range(n), n1):
            _, smax, sint = stats(idx)
            count_max += smax >= lim_max
            count_int += sint >= lim_int
        p_max = count_max / used
        p_int = count_int / used
    else:
        used = permutations
        rng = random.Random(seed)
        for _ in range(used):
            _, smax, sint = stats(rng.sample(range(n), n1))
            count_max += smax >= lim_max
            count_int += sint >= lim_int
        p_max = (1 + count_max) / (1 + used)
        p_int = (1 + count_int) / (1 + used)
    return PermutationTestResult(
        grid=pts,
        t_values=tuple(t_obs),
        max_statistic=max_obs,
        integrated_statistic=int_obs,
        p_max=p_max,
        p_integrated=p_int,
        n_first=n1,
        n_second=n2,
        n_permutations=used,
        exact=exact,
        seed=seed,
    )
