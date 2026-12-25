"""Functional principal components and bands for concurrent functional regression.

Two procedures for curves observed on one common grid of ``m`` points.

**Functional principal components** (:func:`functional_pca`). With the
trapezoid quadrature weights ``w_j`` of the grid as the inner product
``<f, g> = sum_j w_j f_j g_j`` and the sample covariance ``C`` of the
``n`` curves, the components are the eigenfunctions of the covariance
operator, found from the symmetric matrix ``W^(1/2) C W^(1/2)`` and mapped
back by ``phi = W^(-1/2) u`` so that ``<phi_k, phi_l> = delta_kl``
[EQ-MEAS-INT-090]. The scores are ``<y_i - ybar, phi_k>``, the fraction of
variance explained is ``lambda_k / sum_l lambda_l``, and a curve is
reconstructed from the first ``K`` components with a squared error whose
average is the sum of the discarded eigenvalues [EQ-MEAS-INT-091]. The
construction is classical and was not read in this work; it is checked
against dense computations in the tests. The sign of each component is
fixed by the convention that its entry of largest absolute value (the first
one on a tie) is positive, so the components do not depend on the sign
returned by the eigenvalue routine. The inner product may use other positive
weights than the trapezoid ones (the ``weights`` argument, for example
Simpson weights): with ``W = diag(w)`` the same symmetric matrix
``W^(1/2) C W^(1/2)`` is diagonalized [EQ-MEAS-INT-102], and the result gives
the cumulative fractions, the truncation error and the smallest number of
components reaching a target fraction [EQ-MEAS-INT-103]. The weighted
extension is derived here and checked in ``tests/test_functional_mean_curves.py``.

**Simultaneous band for a concurrent functional linear model**
(:func:`concurrent_functional_band`). In ``y_i(t) = x_i' beta(t) + e_i(t)``
the coefficient curves are estimated at each grid point by least squares
[EQ-MEAS-INT-092] and the band for the curve ``beta_k`` is
``betahat_kj +- c_k se_kj`` with ``c_k`` the ``level`` quantile of
``max_j |betahat_kj - beta_kj| / se_kj`` simulated with a seeded multiplier
bootstrap of the residual curves [EQ-MEAS-INT-093]. A joint constant over
all coefficients and all grid points is returned beside the per-coefficient
ones. With a single column of ones the band is the one-sample band of
:func:`uncertis.measurement.inference.functional_band.simultaneous_mean_band` for the
same seed. The formulas are derived here; no source read prints them.

Not implemented here: curves on different grids, smoothing, functional
principal components of sparse or noisy curves, the Karhunen-Loeve
expansion of the regression residuals, a functional response with a
functional predictor, and bands for a prediction of a new curve.

Experimental (unreleased; ADR-0297, and ADR-0320 for ``weights``).

References:
    [EQ-MEAS-INT-090], [EQ-MEAS-INT-091], [EQ-MEAS-INT-092],
    [EQ-MEAS-INT-093], [EQ-MEAS-INT-102], [EQ-MEAS-INT-103]; the one-sample
    band is [EQ-MEAS-INT-072] and [EQ-MEAS-INT-073]; the Jacobi eigenvalue
    routine is [EQ-LINALG-005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import seeded_generator
from uncertis.core.validation import require_probability
from uncertis.measurement.inference._shared import check_grid as _check_grid
from uncertis.numerics.linalg import inverse_spd, symmetric_eigen
from uncertis.stats.distributions import Normal, StudentT

__all__ = [
    "ConcurrentBand",
    "FunctionalPCA",
    "concurrent_functional_band",
    "functional_pca",
]

_NORMAL = Normal(0.0, 1.0)
Method = Literal["gaussian_max", "wild"]
Multiplier = Literal["gaussian", "rademacher"]


@_equation("EQ-MEAS-INT-090")
def _check_curves(curves: Sequence[Sequence[float]], minimum: int) -> list[list[float]]:
    """Validate a rectangular array of curves.

    Args:
        curves: ``n`` rows (curves) of ``m`` finite values each.
        minimum: Smallest admissible number of curves.

    Returns:
        The array as lists of floats.

    Raises:
        ValueError: If there are fewer than ``minimum`` curves, no grid
            point, ragged rows or a non-finite value.

    References:
        [EQ-MEAS-INT-090]. No mathematical equation is evaluated.

    """
    rows = [[float(v) for v in row] for row in curves]
    if len(rows) < minimum:
        raise ValueError(f"at least {minimum} curves are required")
    m = len(rows[0])
    if m < 1:
        raise ValueError("curves must have at least one grid point")
    if any(len(r) != m for r in rows):
        raise ValueError("all curves must have the same number of grid points")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError("curves must be finite")
    return rows


@_equation("EQ-MEAS-INT-090")
def _trapezoid_weights(grid: tuple[float, ...]) -> tuple[float, ...]:
    """Return the trapezoid quadrature weights of a strictly increasing grid.

    Args:
        grid: Grid values.

    Returns:
        ``(g_(j+1) - g_(j-1)) / 2`` in the interior, half a step at the
        two ends and ``1`` for a single point.

    Raises:
        ValueError: If the grid is not strictly increasing.

    References:
        [EQ-MEAS-INT-090] (the weights of the inner product).

    """
    m = len(grid)
    if m == 1:
        return (1.0,)
    if any(b <= a for a, b in zip(grid, grid[1:], strict=False)):
        raise ValueError("grid must be strictly increasing")
    out = []
    for j in range(m):
        left = grid[j] - grid[j - 1] if j > 0 else 0.0
        right = grid[j + 1] - grid[j] if j < m - 1 else 0.0
        out.append(0.5 * (left + right))
    return tuple(out)


@dataclass(frozen=True)
class FunctionalPCA:
    """Functional principal components of curves on a common grid.

    Attributes:
        grid: Grid values.
        weights: Positive weights of the inner product (the trapezoid weights
            of the grid unless ``weights`` was given).
        mean: Mean curve.
        eigenvalues: Retained eigenvalues (variances of the scores), in
            decreasing order.
        components: Retained eigenfunctions on the grid with
            ``sum_j w_j phi_j^2 = 1``, one tuple per component, sign fixed
            so that the entry of largest absolute value is positive.
        fractions: Fraction of the total variance explained by each
            retained component.
        cumulative_fractions: Running sums of ``fractions``.
        rank: Numerical rank (number of eigenvalues above
            ``tolerance`` times the largest), at least the number retained.
        scores: ``n`` rows of the ``K`` scores ``<y_i - ybar, phi_k>``.
        total_variance: ``integral var(y(t)) dt`` by the quadrature,
            equal to the sum of all eigenvalues.
        n_curves: Number of curves.
        notes: Remarks on the numerical rank.

    References:
        [EQ-MEAS-INT-090], [EQ-MEAS-INT-091]. No mathematical equation is
        evaluated.

    """

    grid: tuple[float, ...]
    weights: tuple[float, ...]
    mean: tuple[float, ...]
    eigenvalues: tuple[float, ...]
    components: tuple[tuple[float, ...], ...]
    fractions: tuple[float, ...]
    cumulative_fractions: tuple[float, ...]
    rank: int
    scores: tuple[tuple[float, ...], ...]
    total_variance: float
    n_curves: int
    notes: tuple[str, ...]

    @_equation("EQ-MEAS-INT-091")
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
            [EQ-MEAS-INT-091].

        References:
            [EQ-MEAS-INT-091].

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

    @_equation("EQ-MEAS-INT-090")
    def transform(
        self, curves: Sequence[Sequence[float]]
    ) -> tuple[tuple[float, ...], ...]:
        """Return the scores of new curves on the same grid.

        Args:
            curves: Curves with ``m`` finite values each.

        Returns:
            The scores ``sum_j w_j (y_j - ybar_j) phi_kj`` of each curve.

        Raises:
            ValueError: If the curves have the wrong length or a
                non-finite value.

        Equation:
            [EQ-MEAS-INT-090].

        References:
            [EQ-MEAS-INT-090].

        """
        rows = _check_curves(curves, 1)
        if len(rows[0]) != len(self.grid):
            raise ValueError("curves must have one value per grid point")
        return tuple(
            tuple(
                math.fsum(
                    w * (y - mu) * p
                    for w, y, mu, p in zip(
                        self.weights, row, self.mean, phi, strict=True
                    )
                )
                for phi in self.components
            )
            for row in rows
        )

    @_equation("EQ-MEAS-INT-103")
    def truncation_error(self, n_components: int) -> float:
        """Return the mean squared weighted error of a truncated reconstruction.

        Args:
            n_components: Number ``K`` of components used.

        Returns:
            ``total_variance - sum_(r <= K) lambda_r``, which equals
            ``sum_i ||y_i - yhat_i^(K)||_W^2 / (n - 1)``, the variance of
            the discarded components (zero up to rounding for ``K`` equal
            to the numerical rank).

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

    @_equation("EQ-MEAS-INT-103")
    def components_for(self, fraction: float) -> int:
        """Return the smallest number of components explaining a fraction.

        Args:
            fraction: Target share of the total variance in ``(0, 1]``.

        Returns:
            The smallest ``K`` with a cumulative fraction of at least
            ``fraction`` (a tolerance of ``1e-12`` absorbs rounding). A
            shortfall of at most ``1e-9`` of the retained cumulative
            fraction (rounding, or eigenvalues of the order of ``m 1e-12``
            dropped by the default rank threshold when the target is 1)
            returns the number retained.

        Raises:
            ValueError: If ``fraction`` is outside ``(0, 1]``, or if the
                retained components (``n_components`` below the rank, or
                eigenvalues dropped by a large ``tolerance``) reach a
                cumulative fraction more than ``1e-9`` below ``fraction``.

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
        if self.cumulative_fractions[-1] < fraction - 1e-9:
            raise ValueError(
                f"the {len(self.cumulative_fractions)} retained components explain "
                f"{self.cumulative_fractions[-1]:.6g} of the variance, below "
                f"{fraction}; retain more components or lower the tolerance"
            )
        return len(self.cumulative_fractions)


@_equation("EQ-LINALG-005")
@_equation("EQ-MEAS-INT-090")
@_equation("EQ-MEAS-INT-091")
@_equation("EQ-MEAS-INT-102")
@_equation("EQ-MEAS-INT-103")
@_scientific_method(
    "uncertis.functional_pca",
    operation="measurement.inference.functional_principal_components",
)
def functional_pca(
    curves: Sequence[Sequence[float]],
    *,
    grid: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    n_components: int | None = None,
    tolerance: float = 1e-12,
) -> FunctionalPCA:
    """Return the functional principal components of curves on a grid.

    The covariance operator is represented by the symmetric matrix
    ``W^(1/2) C W^(1/2)`` of the sample covariance ``C`` with divisor
    ``n - 1`` and the trapezoid weights ``W``, diagonalized by the cyclic
    Jacobi routine of :mod:`uncertis.numerics.linalg`; the eigenvectors are mapped
    back to eigenfunctions with unit weighted norm [EQ-MEAS-INT-090]. With
    ``weights`` the same construction uses ``W = diag(weights)`` instead of
    the trapezoid weights [EQ-MEAS-INT-102].

    Args:
        curves: ``n >= 2`` curves, each a sequence of the same ``m`` values.
        grid: Strictly increasing ``m`` grid values (``0, 1, ...`` when
            ``None``); used for the trapezoid weights when ``weights`` is
            ``None``.
        weights: Optional ``m`` strictly positive finite weights of the
            inner product (the trapezoid weights of the grid when ``None``,
            which leaves every result of earlier versions unchanged).
        n_components: Number of components to keep. By default every
            component whose eigenvalue exceeds ``tolerance`` times the
            largest one is kept (the numerical rank).
        tolerance: Relative eigenvalue threshold of the numerical rank.

    Returns:
        The components, eigenvalues, fractions of variance explained and
        scores.

    Raises:
        ValueError: If the curves, grid or weights are invalid, all curves
            are equal, ``tolerance`` is not in ``[0, 1)`` or ``n_components``
            exceeds the numerical rank.

    Equation:
        [EQ-MEAS-INT-090], [EQ-MEAS-INT-091], [EQ-MEAS-INT-102],
        [EQ-MEAS-INT-103].

    References:
        [EQ-MEAS-INT-090], [EQ-MEAS-INT-091], [EQ-MEAS-INT-102],
        [EQ-MEAS-INT-103]; the eigenvalue routine is [EQ-LINALG-005].

    """
    rows = _check_curves(curves, 2)
    n, m = len(rows), len(rows[0])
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
        for k in range(j, m):
            c = math.fsum(map(mul, [e[j] for e in cen], [e[k] for e in cen]))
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
    return FunctionalPCA(
        grid=pts,
        weights=w,
        mean=tuple(mean),
        eigenvalues=tuple(lam[:keep]),
        components=tuple(comps),
        fractions=fractions,
        cumulative_fractions=cumulative,
        rank=rank,
        scores=scores,
        total_variance=total,
        n_curves=n,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class ConcurrentBand:
    """Simultaneous bands for the coefficient curves of a concurrent model.

    Attributes:
        grid: Grid values (``0, 1, ...`` when none was given).
        coefficients: Least-squares coefficient curves, ``p`` tuples of
            ``m`` values.
        standard_error: Standard errors, ``p`` tuples of ``m`` values.
        lower: Lower band limits with the per-coefficient constants.
        upper: Upper band limits with the per-coefficient constants.
        critical_values: Simulated constant ``c_k`` of each coefficient
            (maximum over the grid of that coefficient only).
        joint_value: Simulated constant of the maximum over all
            coefficients and all grid points.
        pointwise_value: Constant of the pointwise band (``z`` of the
            normal law for ``"gaussian_max"`` and the ``t`` quantile on
            ``n - p`` degrees of freedom for ``"wild"``).
        bonferroni_values: Constant of the Bonferroni band over the
            varying grid points, from the same law.
        residual_variance: ``sum_i r_ij^2 / (n - p)`` at each grid point.
        degrees_of_freedom: ``n - p``.
        level: Joint coverage target.
        n_curves: Number of curves.
        n_coefficients: Number of coefficients ``p``.
        varying_points: Number of grid points with a positive residual
            spread.
        draws: Number of simulated maxima.
        method: Statistic used.
        multiplier: Multiplier law used.
        seed: Seed of the generator.
        notes: Remarks on constant grid points.

    References:
        [EQ-MEAS-INT-092], [EQ-MEAS-INT-093]. No mathematical equation is
        evaluated.

    """

    grid: tuple[float, ...]
    coefficients: tuple[tuple[float, ...], ...]
    standard_error: tuple[tuple[float, ...], ...]
    lower: tuple[tuple[float, ...], ...]
    upper: tuple[tuple[float, ...], ...]
    critical_values: tuple[float, ...]
    joint_value: float
    pointwise_value: float
    bonferroni_values: tuple[float, ...]
    residual_variance: tuple[float, ...]
    degrees_of_freedom: int
    level: float
    n_curves: int
    n_coefficients: int
    varying_points: int
    draws: int
    method: str
    multiplier: str
    seed: int
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-092")
def _check_design(design: Sequence[Sequence[float]], n: int) -> list[list[float]]:
    """Validate the design matrix of the concurrent model.

    Args:
        design: ``n`` rows of ``p`` finite covariate values.
        n: Number of curves.

    Returns:
        The design as lists of floats.

    Raises:
        ValueError: If the shape is wrong, a value is not finite or fewer
            than two residual degrees of freedom remain.

    References:
        [EQ-MEAS-INT-092]. No mathematical equation is evaluated.

    """
    x = [[float(v) for v in row] for row in design]
    if len(x) != n:
        raise ValueError("design must have one row per curve")
    p = len(x[0]) if x else 0
    if p < 1 or any(len(r) != p for r in x):
        raise ValueError("design rows must be non-empty and of equal length")
    if any(not math.isfinite(v) for r in x for v in r):
        raise ValueError("design must be finite")
    if n - p < 2:
        raise ValueError("at least two residual degrees of freedom are required")
    return x


@_equation("EQ-MEAS-INT-093")
def _coefficient_constants(
    cols: list[list[float]],
    hat: list[list[float]],
    gram: list[list[float]],
    ginv_diag: list[float],
    method: str,
    multiplier: str,
    level: float,
    draws: int,
    seed: int,
) -> tuple[list[float], float]:
    """Simulate the per-coefficient and the joint critical constants.

    Args:
        cols: Residual values per varying grid point, ``n`` entries each.
        hat: Rows ``k`` of ``(X'X)^-1 X'``, ``p`` lists of ``n`` entries.
        gram: ``X'X``.
        ginv_diag: Diagonal of ``(X'X)^-1``.
        method: ``"gaussian_max"`` or ``"wild"``.
        multiplier: ``"gaussian"`` or ``"rademacher"`` (the Gaussian
            maximum always uses Gaussian multipliers).
        level: Joint coverage target.
        draws: Number of simulated maxima.
        seed: Seed of the generator.

    Returns:
        The order statistic of rank ``ceil(level (draws + 1))`` (the
        largest when the rank exceeds ``draws``) of the maxima over the
        grid of each coefficient, and of the maximum over all of them.

    References:
        [EQ-MEAS-INT-093] (derived here).

    """
    rng = seeded_generator(seed)
    n = len(cols[0])
    p = len(hat)
    df = n - p
    hat_sq = [[a * a for a in row] for row in hat]
    rsq = [[v * v for v in col] for col in cols]
    sd_den = [[math.sqrt(sum(map(mul, hat_sq[k], rs))) for rs in rsq] for k in range(p)]
    per: list[list[float]] = [[] for _ in range(p)]
    joint: list[float] = []
    for _ in range(draws):
        if method == "wild" and multiplier == "rademacher":
            xi = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
        else:
            xi = [rng.gauss(0.0, 1.0) for _ in range(n)]
        tops = [0.0] * p
        for jj, col in enumerate(cols):
            z = list(map(mul, xi, col))
            b = [sum(map(mul, hat[k], z)) for k in range(p)]
            if method == "wild":
                quad = sum(map(mul, z, z)) - sum(
                    b[k] * b[ell] * gram[k][ell] for k in range(p) for ell in range(p)
                )
                s2 = quad / df
            for k in range(p):
                if method == "gaussian_max":
                    d = sd_den[k][jj]
                    t = abs(b[k]) / d if d > 0.0 else 0.0
                else:
                    t = (
                        abs(b[k]) / math.sqrt(ginv_diag[k] * s2)
                        if s2 > 0.0
                        else math.inf
                    )
                if t > tops[k]:
                    tops[k] = t
        for k in range(p):
            per[k].append(tops[k])
        joint.append(max(tops))
    rank = min(draws, math.ceil(level * (draws + 1)))
    consts = [sorted(v)[rank - 1] for v in per]
    return consts, sorted(joint)[rank - 1]


@_equation("EQ-MEAS-INT-092")
@_equation("EQ-MEAS-INT-093")
@_scientific_method(
    "uncertis.concurrent_functional_band",
    operation="measurement.inference.simultaneous_band",
)
def concurrent_functional_band(
    curves: Sequence[Sequence[float]],
    design: Sequence[Sequence[float]],
    *,
    grid: Sequence[float] | None = None,
    level: float = 0.95,
    method: Method = "wild",
    multiplier: Multiplier = "rademacher",
    draws: int = 2000,
    seed: int = 0,
) -> ConcurrentBand:
    """Return simultaneous bands for the coefficient curves of a model.

    The model is ``y_i(t_j) = x_i' beta(t_j) + e_i(t_j)``. The coefficients
    are the least-squares fit at each grid point, ``betahat_j = (X'X)^-1 X'
    y_j``, with standard error ``sqrt([(X'X)^-1]_kk s_j^2)`` and
    ``s_j^2 = sum_i r_ij^2 / (n - p)`` [EQ-MEAS-INT-092]. The constant of
    each coefficient is the simulated ``level`` quantile of the maximum over
    the grid of the studentized deviation under a seeded multiplier
    bootstrap of the residual curves [EQ-MEAS-INT-093].

    Args:
        curves: ``n >= 3`` curves, each a sequence of the same ``m`` values.
        design: ``n`` rows of ``p`` covariate values (include a column of
            ones for an intercept); ``X'X`` must be invertible and
            ``n - p >= 2``.
        grid: Optional ``m`` grid values (only echoed back).
        level: Joint coverage target in ``(0, 1)``.
        method: ``"wild"`` (studentized in every draw, the default) or
            ``"gaussian_max"`` (the maximum of the correlated normal law
            with the residual correlation).
        multiplier: Multiplier law of the wild bootstrap: ``"rademacher"``
            or ``"gaussian"``.
        draws: Number of simulated maxima, at least 100.
        seed: Seed of the pseudo-random generator.

    Returns:
        The coefficient curves, standard errors, band limits and constants.

    Raises:
        ValueError: If the curves, design, grid, level, draws, method or
            multiplier are invalid, ``X'X`` is singular, or no grid point
            has a positive residual spread.

    Equation:
        [EQ-MEAS-INT-092], [EQ-MEAS-INT-093].

    References:
        [EQ-MEAS-INT-092], [EQ-MEAS-INT-093] (derived here).

    """
    rows = _check_curves(curves, 3)
    n, m = len(rows), len(rows[0])
    x = _check_design(design, n)
    p = len(x[0])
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
    gram = [
        [sum(x[i][a] * x[i][b] for i in range(n)) for b in range(p)] for a in range(p)
    ]
    try:
        ginv = inverse_spd(tuple(tuple(r) for r in gram))
    except ValueError as exc:
        raise ValueError("X'X is singular: the design is rank deficient") from exc
    hat = [
        [sum(ginv[k][a] * x[i][a] for a in range(p)) for i in range(n)]
        for k in range(p)
    ]
    df = n - p
    beta = [
        [sum(map(mul, hat[k], [r[j] for r in rows])) for j in range(m)]
        for k in range(p)
    ]
    resid = [
        [rows[i][j] - sum(x[i][k] * beta[k][j] for k in range(p)) for i in range(n)]
        for j in range(m)
    ]
    ssr = [sum(v * v for v in col) for col in resid]
    scale = max(1.0, max(abs(v) for r in rows for v in r))
    varying = [j for j in range(m) if ssr[j] > (1e-12 * scale) ** 2 * n]
    if not varying:
        raise ValueError("every grid point is fitted exactly: no residual spread")
    ginv_diag = [ginv[k][k] for k in range(p)]
    s2 = [ssr[j] / df if j in varying else 0.0 for j in range(m)]
    se = [
        [math.sqrt(ginv_diag[k] * s2[j]) if j in varying else 0.0 for j in range(m)]
        for k in range(p)
    ]
    consts, joint = _coefficient_constants(
        [resid[j] for j in varying],
        hat,
        gram,
        ginv_diag,
        method,
        multiplier,
        lev,
        draws,
        seed,
    )
    alpha = 1.0 - lev
    kv = len(varying)
    if method == "wild":
        law = StudentT(float(df))
        z_point = float(law.quantile(1.0 - 0.5 * alpha))
        z_bonf = float(law.quantile(1.0 - 0.5 * alpha / kv))
    else:
        z_point = float(_NORMAL.quantile(1.0 - 0.5 * alpha))
        z_bonf = float(_NORMAL.quantile(1.0 - 0.5 * alpha / kv))
    notes: list[str] = []
    if kv < m:
        notes.append(f"{m - kv} constant grid point(s) have zero width")
    return ConcurrentBand(
        grid=pts,
        coefficients=tuple(tuple(r) for r in beta),
        standard_error=tuple(tuple(r) for r in se),
        lower=tuple(
            tuple(beta[k][j] - consts[k] * se[k][j] for j in range(m)) for k in range(p)
        ),
        upper=tuple(
            tuple(beta[k][j] + consts[k] * se[k][j] for j in range(m)) for k in range(p)
        ),
        critical_values=tuple(consts),
        joint_value=joint,
        pointwise_value=z_point,
        bonferroni_values=tuple(z_bonf for _ in range(p)),
        residual_variance=tuple(s2),
        degrees_of_freedom=df,
        level=lev,
        n_curves=n,
        n_coefficients=p,
        varying_points=kv,
        draws=draws,
        method=method,
        multiplier=multiplier,
        seed=seed,
        notes=tuple(notes),
    )
