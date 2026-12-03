"""Permutation test of two mean curves and weighted functional components.

Two procedures for curves observed on one common grid of ``m`` points.

**Permutation test of two mean curves**
(:func:`mean_curve_permutation_test`). With ``n1`` curves in the first group
and ``n2`` in the second, ``d_j = ybar1_j - ybar2_j`` is the difference of
the group means. The two global statistics are the sup-norm
``T_sup = max_j |d_j|`` and the integrated square
``T_L2 = sum_j w_j d_j^2`` with the trapezoid weights ``w_j`` of the grid
(the squared L2 norm of the difference, so its p-value is that of the L2
norm) [EQ-MEAS-INT-100]. Neither statistic is studentized: they weigh the
grid points by the raw size of the difference. When the groups have the
same law (every one of the ``C(n1 + n2, n1)`` assignments of the pooled
curves to the labels is then equally likely) the p-value is the share of
assignments with a statistic at least as large, ``#{T(pi) >= T_obs} /
C(N, n1)`` when all are enumerated, and ``(1 + #{b: T(pi_b) >= T_obs}) /
(1 + B)`` over ``B`` seeded random assignments otherwise
[EQ-MEAS-INT-101]. The exact p-value includes the observed assignment, so
its smallest value is ``1 / C(N, n1)``; the sampled one is a valid p-value
for the same reason (the observed statistic counts as one of the ``B + 1``
exchangeable values). The test is exact for the hypothesis that the two
groups have the same distribution, not for the hypothesis of equal means
alone: with unequal covariances and unequal sizes its level for the equal
means can differ from the nominal one, which is the case of the studentized
statistics of :func:`probstat.measurement.functional_permutation_test`.

**Weighted functional principal components**
(:func:`weighted_functional_pca`). With positive weights ``w_j`` (the
trapezoid weights of the grid unless the caller gives others, for example
Simpson weights) as the inner product ``<f, g> = sum_j w_j f_j g_j``, the
sample covariance ``S`` of the curves has the covariance operator
``(C f)_j = sum_k S_jk w_k f_k``, whose eigenproblem ``S W phi = lambda
phi`` becomes the symmetric one ``(W^(1/2) S W^(1/2)) u = lambda u`` with
``u = W^(1/2) phi`` [EQ-MEAS-INT-102]. The scores are ``<y_i - ybar,
phi_k>``, the fraction of variance explained is ``lambda_k / sum_l
lambda_l``, a curve is reconstructed from ``K`` components with a mean
squared weighted error equal to the discarded variance, and the centred
data are returned exactly by all components [EQ-MEAS-INT-103].

What is derived here and what is not: the two statistics, the p-value rules
and the tie rule (a statistic within a relative ``1e-9`` of the observed
one counts as equal), the symmetric form of the weighted eigenproblem, the
variance of the scores and the reconstruction identities are derived here.
The permutation argument, the covariance operator, the eigen-decomposition
of a symmetric matrix and the best-approximation property of the leading
components are classical and were not read in this work; every result is
checked in the tests by an independent route (a second enumeration, rational
arithmetic, a Monte Carlo of the size and of the sampled p-value with
bands from the Monte Carlo standard error, dense power iteration, curves of
known rank). :func:`probstat.measurement.functional_pca` gives the same
components for the trapezoid weights and is used there as a cross-check;
this module adds arbitrary positive weights and the cumulative fractions.

Not implemented here: more than two groups, paired curves, curves on
different grids, smoothing, a multiplicity adjustment across the two
statistics, tests of equal covariance, and components of sparse or noisy
curves.

Experimental (unreleased; ADR-0320).

References:
    [EQ-MEAS-INT-100], [EQ-MEAS-INT-101], [EQ-MEAS-INT-102],
    [EQ-MEAS-INT-103]; the studentized global test is [EQ-MEAS-INT-082]
    and [EQ-MEAS-INT-083] and the components for trapezoid weights are
    [EQ-MEAS-INT-090] and [EQ-MEAS-INT-091]; the Jacobi eigenvalue routine
    is [EQ-LINALG-005].

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from probstat.linalg import symmetric_eigen

__all__ = [
    "MeanCurveTestResult",
    "WeightedFunctionalPCA",
    "mean_curve_permutation_test",
    "weighted_functional_pca",
]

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


@dataclass(frozen=True)
class WeightedFunctionalPCA:
    """Functional principal components with a weighted inner product.

    Attributes:
        grid: Grid values.
        weights: Positive quadrature weights of the inner product.
        mean: Mean curve.
        eigenvalues: Retained eigenvalues (variances of the scores), in
            decreasing order.
        components: Retained eigenfunctions on the grid with
            ``sum_j w_j phi_j^2 = 1``, one tuple per component, sign fixed
            so that the entry of largest absolute value is positive.
        fractions: Fraction of the total variance explained by each
            retained component.
        cumulative_fractions: Running sums of ``fractions``.
        scores: ``n`` rows of the ``K`` scores ``<y_i - ybar, phi_k>``.
        total_variance: ``sum_j w_j S_jj``, equal to the sum of all
            eigenvalues.
        n_curves: Number of curves.
        notes: Remarks on the numerical rank.

    References:
        [EQ-MEAS-INT-102], [EQ-MEAS-INT-103]. No mathematical equation is
        evaluated.

    """

    grid: tuple[float, ...]
    weights: tuple[float, ...]
    mean: tuple[float, ...]
    eigenvalues: tuple[float, ...]
    components: tuple[tuple[float, ...], ...]
    fractions: tuple[float, ...]
    cumulative_fractions: tuple[float, ...]
    scores: tuple[tuple[float, ...], ...]
    total_variance: float
    n_curves: int
    notes: tuple[str, ...]

    def reconstruct(
        self, n_components: int | None = None
    ) -> tuple[tuple[float, ...], ...]:
        """Reconstruct the curves from the first components.

        Args:
            n_components: Number of components to use (all retained ones
                when ``None``).

        Returns:
            ``ybar_j + sum_(k <= K) xi_ik phi_k(t_j)`` for each curve.

        Raises:
            ValueError: If ``n_components`` is outside ``0 .. K``.

        Equation:
            [EQ-MEAS-INT-103].

        References:
            [EQ-MEAS-INT-103].

        """
        k = len(self.components) if n_components is None else n_components
        if not 0 <= k <= len(self.components):
            raise ValueError("n_components must lie between 0 and the retained count")
        m = len(self.grid)
        out = []
        for sc in self.scores:
            row = list(self.mean)
            for c in range(k):
                phi = self.components[c]
                for j in range(m):
                    row[j] += sc[c] * phi[j]
            out.append(tuple(row))
        return tuple(out)

    def truncation_error(self, n_components: int) -> float:
        """Return the mean squared weighted error of a truncated reconstruction.

        Args:
            n_components: Number ``K`` of components used.

        Returns:
            ``total_variance - sum_(r <= K) lambda_r``, which equals
            ``sum_i ||y_i - yhat_i^(K)||_W^2 / (n - 1)`` and is the variance
            of the discarded components (zero up to rounding for
            ``K`` equal to the numerical rank).

        Raises:
            ValueError: If ``n_components`` is outside ``0 .. K``.

        Equation:
            [EQ-MEAS-INT-103].

        References:
            [EQ-MEAS-INT-103].

        """
        if not 0 <= n_components <= len(self.components):
            raise ValueError("n_components must lie between 0 and the retained count")
        return self.total_variance - math.fsum(self.eigenvalues[:n_components])

    def components_for(self, fraction: float) -> int:
        """Return the smallest number of components explaining a fraction.

        Args:
            fraction: Target share of the total variance in ``(0, 1]``.

        Returns:
            The smallest ``K`` with a cumulative fraction of at least
            ``fraction`` (a tolerance of ``1e-12`` absorbs rounding).

        Raises:
            ValueError: If ``fraction`` is outside ``(0, 1]``.

        Equation:
            [EQ-MEAS-INT-103].

        References:
            [EQ-MEAS-INT-103].

        """
        if not 0.0 < fraction <= 1.0:
            raise ValueError("fraction must lie in (0, 1]")
        for k, c in enumerate(self.cumulative_fractions, start=1):
            if c >= fraction - 1e-12:
                return k
        return len(self.cumulative_fractions)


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


def _check_grid(grid: Sequence[float] | None, m: int) -> tuple[float, ...]:
    """Return the grid values, validated, or ``0, 1, ...``.

    Args:
        grid: Optional ``m`` finite strictly increasing grid values.
        m: Number of grid points.

    Returns:
        The grid as a tuple of floats.

    Raises:
        ValueError: If the grid has the wrong length, a non-finite value or
            is not strictly increasing.

    References:
        [EQ-MEAS-INT-100]. No mathematical equation is evaluated.

    """
    if grid is None:
        return tuple(float(j) for j in range(m))
    pts = tuple(float(g) for g in grid)
    if len(pts) != m or any(not math.isfinite(g) for g in pts):
        raise ValueError("grid must be finite with one value per grid point")
    if any(b <= a for a, b in zip(pts, pts[1:], strict=False)):
        raise ValueError("grid must be strictly increasing")
    return pts


def _trapezoid_weights(grid: tuple[float, ...]) -> tuple[float, ...]:
    """Return the trapezoid quadrature weights of a strictly increasing grid.

    Args:
        grid: Grid values.

    Returns:
        ``(g_(j+1) - g_(j-1)) / 2`` in the interior, half a step at the
        two ends and ``1`` for a single point.

    References:
        [EQ-MEAS-INT-100] (the weights of the integrated statistic) and
        [EQ-MEAS-INT-102] (the weights of the inner product).

    """
    m = len(grid)
    if m == 1:
        return (1.0,)
    out = []
    for j in range(m):
        left = grid[j] - grid[j - 1] if j > 0 else 0.0
        right = grid[j + 1] - grid[j] if j < m - 1 else 0.0
        out.append(0.5 * (left + right))
    return tuple(out)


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
    as ties in spite of rounding.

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
    if permutations < 99:
        raise ValueError("permutations must be at least 99")
    if max_exact < 1:
        raise ValueError("max_exact must be positive")
    pts = _check_grid(grid, m)
    weights = _trapezoid_weights(pts)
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
        rng = random.Random(seed)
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
        sup_statistic=max(abs(v) for v in diff),
        l2_statistic=math.fsum(w * v * v for w, v in zip(weights, diff, strict=True)),
        p_sup=p_sup,
        p_l2=p_l2,
        n_first=n1,
        n_second=n2,
        n_permutations=used,
        exact=exact,
        seed=seed,
    )


def weighted_functional_pca(
    curves: Sequence[Sequence[float]],
    *,
    grid: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    n_components: int | None = None,
    tolerance: float = 1e-12,
) -> WeightedFunctionalPCA:
    """Return the functional principal components for a weighted inner product.

    The sample covariance ``S`` (divisor ``n - 1``) of the curves and the
    positive weights ``W = diag(w)`` give the symmetric matrix ``W^(1/2) S
    W^(1/2)``, diagonalized by the cyclic Jacobi routine of
    :mod:`probstat.linalg`; each eigenvector ``u`` is mapped back to the
    eigenfunction ``phi = W^(-1/2) u`` with ``sum_j w_j phi_j^2 = 1``
    [EQ-MEAS-INT-102]. The scores, the fractions of variance explained and
    the reconstruction follow [EQ-MEAS-INT-103].

    Args:
        curves: ``n >= 2`` curves, each a sequence of the same ``m`` values.
        grid: Strictly increasing ``m`` grid values (``0, 1, ...`` when
            ``None``); used for the trapezoid weights when ``weights`` is
            ``None``.
        weights: Optional ``m`` positive finite weights of the inner
            product (the trapezoid weights of the grid when ``None``).
        n_components: Number of components to keep. By default every
            component whose eigenvalue exceeds ``tolerance`` times the
            largest one is kept (the numerical rank).
        tolerance: Relative eigenvalue threshold of the numerical rank.

    Returns:
        The components, eigenvalues, fractions of variance explained,
        cumulative fractions and scores.

    Raises:
        ValueError: If the curves, grid or weights are invalid, all curves
            are equal, ``tolerance`` is not in ``[0, 1)`` or
            ``n_components`` exceeds the numerical rank.

    Equation:
        [EQ-MEAS-INT-102], [EQ-MEAS-INT-103].

    References:
        [EQ-MEAS-INT-102], [EQ-MEAS-INT-103] (derived here; the covariance
        operator and its eigen-decomposition are classical and were not
        read); the eigenvalue routine is [EQ-LINALG-005].

    """
    rows = [[float(v) for v in row] for row in curves]
    if len(rows) < 2:
        raise ValueError("at least 2 curves are required")
    m = len(rows[0])
    if m < 1 or any(len(r) != m for r in rows):
        raise ValueError("curves must be rectangular with at least one grid point")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError("curves must be finite")
    n = len(rows)
    pts = _check_grid(grid, m)
    if weights is None:
        w = _trapezoid_weights(pts)
    else:
        w = tuple(float(x) for x in weights)
        if len(w) != m or any(not (math.isfinite(x) and x > 0.0) for x in w):
            raise ValueError("weights must be positive and finite, one per grid point")
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("tolerance must lie in [0, 1)")
    mean = [math.fsum(r[j] for r in rows) / n for j in range(m)]
    cen = [[r[j] - mean[j] for j in range(m)] for r in rows]
    sw = [math.sqrt(x) for x in w]
    mat = [[0.0] * m for _ in range(m)]
    for j in range(m):
        cj = [e[j] for e in cen]
        for k in range(j, m):
            c = math.fsum(map(mul, cj, [e[k] for e in cen]))
            mat[j][k] = mat[k][j] = c / (n - 1) * sw[j] * sw[k]
    total = math.fsum(mat[j][j] for j in range(m))
    if not total > 0.0:
        raise ValueError("all curves are equal: no variance to decompose")
    vals, vecs = symmetric_eigen(tuple(tuple(r) for r in mat))
    order = list(range(m - 1, -1, -1))
    lam = [max(vals[i], 0.0) for i in order]
    rank = sum(1 for v in lam if v > tolerance * lam[0])
    if n_components is None:
        keep = rank
    else:
        if not 1 <= n_components <= rank:
            raise ValueError(f"n_components must lie in 1 .. {rank} (numerical rank)")
        keep = n_components
    comps: list[tuple[float, ...]] = []
    for i in order[:keep]:
        phi = [vecs[j][i] / sw[j] for j in range(m)]
        peak = max(abs(v) for v in phi)
        first = next(j for j in range(m) if abs(phi[j]) >= peak * (1.0 - 1e-9))
        if phi[first] < 0.0:
            phi = [-v for v in phi]
        comps.append(tuple(phi))
    scores = tuple(
        tuple(
            math.fsum(wj * ej * pj for wj, ej, pj in zip(w, e, phi, strict=True))
            for phi in comps
        )
        for e in cen
    )
    fractions = tuple(v / total for v in lam[:keep])
    cumulative = tuple(math.fsum(fractions[: i + 1]) for i in range(keep))
    notes = []
    if rank < m:
        notes.append(f"numerical rank {rank} of {m} grid points")
    return WeightedFunctionalPCA(
        grid=pts,
        weights=w,
        mean=tuple(mean),
        eigenvalues=tuple(lam[:keep]),
        components=tuple(comps),
        fractions=fractions,
        cumulative_fractions=cumulative,
        scores=scores,
        total_variance=total,
        n_curves=n,
        notes=tuple(notes),
    )
