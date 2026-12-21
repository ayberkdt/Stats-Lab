"""Functional measurands: a curve ``y(t; x)`` evaluated on a grid.

A measurand that is a curve (a calibration function, a response over time,
a spectrum) is a vector of values at the grid points ``t_1 .. t_m``, all
computed from the same input vector ``x``. Its uncertainty is the full
covariance of the curve, not ``m`` separate standard uncertainties:

* first-order propagation ``C = J S J^T`` with the Jacobian
  ``J_jk = d y(t_j; x) / d x_k`` [EQ-MEAS-GUM-023];
* Monte Carlo propagation of the same curve, with the sample covariance and
  the Monte Carlo standard errors of the mean and the standard deviation of
  every point [EQ-MEAS-GUM-024];
* a simultaneous (sup-t) coverage band, ``y_j +- k u_j`` for all grid points
  at once, where ``k`` is the ``p`` quantile of the largest standardized
  deviation ``max_j |y_j - c_j| / s_j`` over the draws [EQ-MEAS-GUM-024].
  A pointwise 95 % band covers the whole curve with a smaller probability
  than 95 %; the simultaneous factor is never below the pointwise one.

No Monte Carlo draw is dropped: a non-finite curve value raises. A grid point
whose standard uncertainty is zero is reported and left out of the maximum,
because its standardized deviation is undefined.

References:
    [EQ-MEAS-GUM-023], [EQ-MEAS-GUM-024], [REF-JCGM-102-2011],
    [REF-JCGM-101-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    require_probability,
)
from uncertis.numerics.linalg.dense import Matrix
from uncertis.uq.gum.monte_carlo import draw_multivariate_normal
from uncertis.uq.gum.propagation import propagate_gum

__all__ = [
    "CurveBandCoverage",
    "FunctionalComparison",
    "FunctionalPropagation",
    "CurveBand",
    "band_coverage",
    "compare_functional",
    "gaussian_band",
    "propagate_functional_gum",
    "propagate_functional_mc",
    "simultaneous_band",
]

_NORMAL = NormalDist()

Curve = Callable[[Sequence[Any], float], Any]


@dataclass(frozen=True)
class FunctionalPropagation:
    """Estimate and full covariance of a curve on a grid.

    Args:
        grid: Grid points ``t_j``.
        estimate: Curve values: ``y(t_j; x)`` for first-order propagation,
            the Monte Carlo sample mean for the Monte Carlo method.
        covariance: Full ``m x m`` covariance of the curve.
        standard_uncertainties: Square roots of its diagonal.
        method: ``"gum_first_order"`` or ``"monte_carlo"``.
        jacobian: Sensitivities ``d y(t_j) / d x_k`` (first order only).
        size: Number of Monte Carlo draws (Monte Carlo only).
        mean_mcse: Monte Carlo standard error of each estimate.
        u_mcse: Monte Carlo standard error of each standard uncertainty,
            ``u sqrt((kurtosis - 1) / (4 N))``.
        draws: The ``N x m`` Monte Carlo curves, kept so that a band can be
            built without drawing again.

    References:
        [EQ-MEAS-GUM-023], [EQ-MEAS-GUM-024].

    """

    grid: tuple[float, ...]
    estimate: tuple[float, ...]
    covariance: Matrix
    standard_uncertainties: tuple[float, ...]
    method: str
    jacobian: Matrix | None = None
    size: int | None = None
    mean_mcse: tuple[float, ...] | None = None
    u_mcse: tuple[float, ...] | None = None
    draws: tuple[tuple[float, ...], ...] | None = field(default=None, repr=False)

    @_equation("EQ-MEAS-GUM-023")
    def correlation(self) -> Matrix:
        """Return the correlation matrix of the curve.

        Returns:
            ``C_jk / (u_j u_k)``; a row and column of zeros (with a unit
            diagonal) where the standard uncertainty is zero.

        References:
            [EQ-MEAS-GUM-023]. The ratio is the definition of correlation.

        """
        u = self.standard_uncertainties
        m = len(u)
        return tuple(
            tuple(
                1.0
                if j == k
                else (
                    self.covariance[j][k] / (u[j] * u[k])
                    if u[j] > 0.0 and u[k] > 0.0
                    else 0.0
                )
                for k in range(m)
            )
            for j in range(m)
        )


@dataclass(frozen=True)
class CurveBand:
    """A simultaneous coverage band ``centre +- k scale``.

    Args:
        probability: Joint coverage the factor was calibrated for.
        centre: Band centre at each grid point.
        scale: Standard uncertainty at each grid point.
        pointwise_factor: Normal factor ``z_{(1+p)/2}`` of one point.
        simultaneous_factor: ``p`` quantile of ``max_j |z_j|``.
        factor_mcse: Standard error of the simultaneous factor, half the
            spread of the order statistics one standard deviation of the
            count around the quantile.
        lower: ``centre - k scale``.
        upper: ``centre + k scale``.
        pointwise_lower: ``centre - z scale``.
        pointwise_upper: ``centre + z scale``.
        excluded: Indices of grid points with zero scale, left out of the
            maximum (the band has zero width there).
        size: Number of draws behind the factor.

    References:
        [EQ-MEAS-GUM-024].

    """

    probability: float
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    pointwise_factor: float
    simultaneous_factor: float
    factor_mcse: float
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    pointwise_lower: tuple[float, ...]
    pointwise_upper: tuple[float, ...]
    excluded: tuple[int, ...]
    size: int


@dataclass(frozen=True)
class CurveBandCoverage:
    """Observed coverage of a band by independent curves.

    Args:
        simultaneous: Fraction of curves inside the band at every grid
            point.
        pointwise: Fraction inside at each grid point (``1.0`` at excluded
            points).
        size: Number of curves.
        simultaneous_mcse: Binomial standard error ``sqrt(c (1 - c) / n)``.

    References:
        [EQ-MEAS-GUM-024].

    """

    simultaneous: float
    pointwise: tuple[float, ...]
    size: int
    simultaneous_mcse: float


@dataclass(frozen=True)
class FunctionalComparison:
    """First-order propagation against Monte Carlo for one curve.

    Args:
        max_relative_u_difference: Largest ``|u_mc - u_gum| / u_gum`` over
            the points with a positive first-order uncertainty.
        max_u_difference_in_mcse: Largest ``|u_mc - u_gum| / u_mcse``.
        max_estimate_difference_in_mcse: Largest
            ``|mean_mc - estimate_gum| / mean_mcse``.
        max_covariance_difference_in_se: Largest standardized covariance
            difference, using the normal-output standard error
            ``sqrt((C_jj C_kk + C_jk^2) / N)``; valid only when the curve is
            close to normal.

    References:
        [EQ-MEAS-GUM-023], [EQ-MEAS-GUM-024].

    """

    max_relative_u_difference: float
    max_u_difference_in_mcse: float
    max_estimate_difference_in_mcse: float
    max_covariance_difference_in_se: float


@_equation("EQ-MEAS-GUM-023")
def _grid(grid: Sequence[float]) -> tuple[float, ...]:
    """Validate the evaluation grid.

    Args:
        grid: Finite grid points, at least one.

    Returns:
        The grid as a tuple of floats.

    Raises:
        ValueError: If it is empty or not finite.

    References:
        [EQ-MEAS-GUM-023]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(t, name="grid") for t in grid)
    if not out:
        raise ValueError("grid must contain at least one point")
    return out


@_equation("EQ-MEAS-GUM-023")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="locator_checked",
    relation="background",
    note="Applies the correlated-input law across all samples of a curve.",
)
@_source(
    "REF-JCGM-102-2011",
    where="Section 6.3.1.3, Eq. (8)",
    review="equation_read",
    relation="background",
    note=(
        "Treating the sampled curve as a vector gives the same Jacobian "
        "covariance law."
    ),
)
@_scientific_method(
    "uncertis.propagate_functional_gum", operation="uq.propagation.curve_covariance"
)
def propagate_functional_gum(
    curve: Curve,
    x: Sequence[float],
    covariance: Sequence[Sequence[float]],
    grid: Sequence[float],
    *,
    derivatives: str = "autodiff",
) -> FunctionalPropagation:
    """Propagate input uncertainty to a curve by first-order propagation.

    The curve is the vector ``(y(t_1; x), .., y(t_m; x))`` and its
    covariance is ``J S J^T`` with ``J`` the Jacobian of that vector with
    respect to ``x``. The input covariance may be singular.

    Args:
        curve: ``y(x, t)`` for an input sequence ``x`` and a grid point.
            With ``derivatives="autodiff"`` it must use arithmetic operators
            and :mod:`uncertis.numerics.admath` functions.
        x: Input estimates.
        covariance: Input covariance, positive semidefinite.
        grid: Evaluation points.
        derivatives: ``"autodiff"`` or ``"symmetric"`` (see
            :func:`uncertis.uq.gum.propagation.propagate_gum`).

    Returns:
        The curve estimate with its full covariance and Jacobian.

    Raises:
        ValueError: If the grid is empty or an option is invalid.

    Equation:
        [EQ-MEAS-GUM-023].

    References:
        [REF-JCGM-102-2011], [REF-JCGM-100-2008, Section 5.2].

    """
    points = _grid(grid)

    def model(inputs: Sequence[Any]) -> list[Any]:
        """Return the curve at every grid point for one input vector.

        References:
            [EQ-MEAS-GUM-023]. No mathematical equation is evaluated.

        """
        return [curve(inputs, t) for t in points]

    result = propagate_gum(model, x, covariance, derivatives=derivatives)
    return FunctionalPropagation(
        grid=points,
        estimate=result.estimate,
        covariance=result.covariance,
        standard_uncertainties=result.standard_uncertainties,
        method="gum_first_order",
        jacobian=result.jacobian,
    )


@_equation("EQ-MEAS-GUM-024")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 7.3-7.6",
    review="locator_checked",
    relation="background",
    note=(
        "Applies the documented scalar sampling and evaluation pattern over "
        "grid outputs."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Sections 7.3.1, 7.4.1 and 7.6",
    review="locator_checked",
    relation="background",
    note=(
        "Curve values play the role of the vector outputs in Monte Carlo "
        "propagation."
    ),
)
@_scientific_method(
    "uncertis.propagate_functional_mc",
    operation="uq.functional.monte_carlo_propagation",
)
def propagate_functional_mc(
    curve: Curve,
    x: Sequence[float],
    covariance: Sequence[Sequence[float]],
    grid: Sequence[float],
    size: int,
    seed: int | RandomStream,
) -> FunctionalPropagation:
    """Propagate a normal input law to a curve by Monte Carlo.

    The inputs are drawn from ``N(x, covariance)`` (a singular covariance is
    accepted), the curve is evaluated at every grid point of every draw, and
    the sample mean, the covariance with divisor ``N - 1`` and their Monte
    Carlo standard errors are returned together with the curves.

    Args:
        curve: ``y(x, t)`` evaluated with plain floats.
        x: Input estimates (the mean of the input law).
        covariance: Input covariance, positive semidefinite.
        grid: Evaluation points.
        size: Number of draws, at least 2.
        seed: Root seed or stream.

    Returns:
        The Monte Carlo estimate, covariance, standard errors and curves.

    Raises:
        ValueError: If ``size`` is below 2, the grid is empty, or the curve
            returns a non-finite value (no draw is dropped).

    Equation:
        [EQ-MEAS-GUM-024].

    References:
        [REF-JCGM-101-2008, Section 7], [REF-JCGM-102-2011].

    """
    points = _grid(grid)
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("size must be an integer of at least 2")
    inputs = draw_multivariate_normal(x, covariance, size, seed)
    curves: list[tuple[float, ...]] = []
    for point in inputs:
        row = tuple(float(curve(point, t)) for t in points)
        if not all(math.isfinite(v) for v in row):
            raise ValueError("the curve returned a non-finite value")
        curves.append(row)
    m = len(points)
    mean = tuple(math.fsum(row[j] for row in curves) / size for j in range(m))
    dev = [tuple(row[j] - mean[j] for j in range(m)) for row in curves]
    cov = tuple(
        tuple(
            math.fsum(d[j] * d[k] for d in dev) / (size - 1) if k >= j else 0.0
            for k in range(m)
        )
        for j in range(m)
    )
    full = tuple(tuple(cov[min(j, k)][max(j, k)] for k in range(m)) for j in range(m))
    u = tuple(math.sqrt(full[j][j]) for j in range(m))
    mean_se = tuple(u[j] / math.sqrt(size) for j in range(m))
    u_se = []
    for j in range(m):
        if u[j] > 0.0:
            kurt = math.fsum(d[j] ** 4 for d in dev) / size / (u[j] ** 4)
            u_se.append(u[j] * math.sqrt(max(kurt - 1.0, 0.0) / (4.0 * size)))
        else:
            u_se.append(0.0)
    return FunctionalPropagation(
        grid=points,
        estimate=mean,
        covariance=full,
        standard_uncertainties=u,
        method="monte_carlo",
        size=size,
        mean_mcse=mean_se,
        u_mcse=tuple(u_se),
        draws=tuple(curves),
    )


@_equation("EQ-MEAS-GUM-024")
@_source(
    "REF-JCGM-102-2011",
    where="Section 7.7.3",
    review="locator_checked",
    relation="background",
    note=(
        "The finite-grid band is a hyper-rectangular coverage region from "
        "vector draws."
    ),
)
@_scientific_method(
    "uncertis.simultaneous_band", operation="uq.propagation.coverage_band"
)
def simultaneous_band(
    draws: Sequence[Sequence[float]],
    probability: float,
    *,
    centre: Sequence[float] | None = None,
    scale: Sequence[float] | None = None,
) -> CurveBand:
    """Build a sup-t simultaneous band from Monte Carlo curves.

    For each draw the largest standardized deviation
    ``M_i = max_j |y_ij - c_j| / s_j`` is formed over the grid points with a
    positive scale; the factor ``k`` is the ``ceil(p N)``-th smallest of the
    ``M_i`` (the conservative order statistic). The band ``c_j +- k s_j``
    then contains a new curve at all grid points together with probability
    about ``p``.

    Args:
        draws: ``N x m`` curves.
        probability: Joint coverage in ``(0, 1)``.
        centre: Band centre; defaults to the sample mean of the draws.
        scale: Band scale; defaults to the sample standard deviation.

    Returns:
        The band, both factors and the excluded points.

    Raises:
        ValueError: If the draws are ragged or fewer than 2, or if every
            scale is zero.

    Equation:
        [EQ-MEAS-GUM-024].

    References:
        [REF-JCGM-102-2011]; the order statistic is the usual empirical
        quantile and the standard error is distribution free.

    """
    p = require_probability(probability, name="probability")
    rows = [tuple(float(v) for v in row) for row in draws]
    n = len(rows)
    if n < 2:
        raise ValueError("at least two draws are required")
    m = len(rows[0])
    if m == 0 or any(len(r) != m for r in rows):
        raise ValueError("draws must be a rectangular N x m array")
    if centre is None:
        mid = tuple(math.fsum(r[j] for r in rows) / n for j in range(m))
    else:
        mid = tuple(require_finite_real(c, name="centre") for c in centre)
    if len(mid) != m:
        raise ValueError("centre must match the number of grid points")
    if scale is None:
        spread = tuple(
            math.sqrt(math.fsum((r[j] - mid[j]) ** 2 for r in rows) / (n - 1))
            for j in range(m)
        )
    else:
        spread = tuple(require_finite_real(s, name="scale") for s in scale)
    if len(spread) != m or any(s < 0.0 for s in spread):
        raise ValueError("scale must be non-negative and match the grid")
    top = max(spread)
    if top <= 0.0:
        raise ValueError("every scale is zero")
    live = [j for j in range(m) if spread[j] > 1e-12 * top]
    excluded = tuple(j for j in range(m) if j not in live)
    maxima = sorted(max(abs(r[j] - mid[j]) / spread[j] for j in live) for r in rows)
    pos = min(n - 1, max(0, math.ceil(p * n) - 1))
    factor = maxima[pos]
    half = math.sqrt(n * p * (1.0 - p))
    lo = min(n - 1, max(0, math.floor(p * n - half) - 1))
    hi = min(n - 1, max(0, math.ceil(p * n + half) - 1))
    z = _NORMAL.inv_cdf(0.5 * (1.0 + p))
    return CurveBand(
        probability=p,
        centre=mid,
        scale=spread,
        pointwise_factor=z,
        simultaneous_factor=factor,
        factor_mcse=0.5 * (maxima[hi] - maxima[lo]),
        lower=tuple(mid[j] - factor * spread[j] for j in range(m)),
        upper=tuple(mid[j] + factor * spread[j] for j in range(m)),
        pointwise_lower=tuple(mid[j] - z * spread[j] for j in range(m)),
        pointwise_upper=tuple(mid[j] + z * spread[j] for j in range(m)),
        excluded=excluded,
        size=n,
    )


@_equation("EQ-MEAS-GUM-024")
@_source(
    "REF-JCGM-102-2011",
    where="Section 7.7.3",
    review="locator_checked",
    relation="background",
    note=(
        "Supplies the rectangular joint-coverage construction; the grid and "
        "simulation details are local."
    ),
)
@_scientific_method(
    "uncertis.gaussian_band", operation="uq.band.simultaneous_curve_band"
)
def gaussian_band(
    propagation: FunctionalPropagation,
    probability: float,
    size: int,
    seed: int | RandomStream,
) -> CurveBand:
    """Build the simultaneous band of a Gaussian curve from its covariance.

    Curves are drawn from ``N(estimate, covariance)`` (singular covariance
    accepted) and the band is centred on the estimate with the standard
    uncertainties of the propagation as scale. For a linear model with
    normal inputs this is the exact law of the curve, so the factor is the
    exact sup-t factor up to Monte Carlo error.

    Args:
        propagation: A first-order or Monte Carlo curve result.
        probability: Joint coverage in ``(0, 1)``.
        size: Number of draws.
        seed: Root seed or stream.

    Returns:
        The simultaneous band.

    Raises:
        ValueError: If ``size`` is below 2.

    Equation:
        [EQ-MEAS-GUM-024].

    References:
        [REF-JCGM-102-2011, Section 7].

    """
    curves = draw_multivariate_normal(
        propagation.estimate, propagation.covariance, size, seed
    )
    return simultaneous_band(
        curves,
        probability,
        centre=propagation.estimate,
        scale=propagation.standard_uncertainties,
    )


@_equation("EQ-MEAS-GUM-024")
@_source(
    "REF-JCGM-102-2011",
    where="Section 7.7.1(b) and 7.7.3",
    review="locator_checked",
    relation="background",
    note=(
        "Checking a simultaneous band at grid points is coverage of a "
        "hyper-rectangular region."
    ),
)
@_scientific_method(
    "uncertis.functional.band_coverage", operation="uq.band.coverage_check"
)
def band_coverage(
    band: CurveBand, draws: Sequence[Sequence[float]]
) -> CurveBandCoverage:
    """Measure how often independent curves lie inside a band.

    Args:
        band: The band to test.
        draws: Independent ``N x m`` curves, drawn with another seed.

    Returns:
        The simultaneous and pointwise coverage with the binomial standard
        error; excluded points count as covered.

    Raises:
        ValueError: If a curve has the wrong length or no curve is given.

    Equation:
        [EQ-MEAS-GUM-024].

    References:
        [REF-JCGM-102-2011]. The binomial standard error is the usual one.

    """
    rows = [tuple(float(v) for v in row) for row in draws]
    n = len(rows)
    m = len(band.centre)
    if n == 0 or any(len(r) != m for r in rows):
        raise ValueError("draws must be N x m with m the band length")
    inside = [
        [j in band.excluded or band.lower[j] <= r[j] <= band.upper[j] for j in range(m)]
        for r in rows
    ]
    joint = sum(1 for flags in inside if all(flags)) / n
    point = tuple(sum(1 for flags in inside if flags[j]) / n for j in range(m))
    return CurveBandCoverage(joint, point, n, math.sqrt(joint * (1.0 - joint) / n))


@_equation("EQ-MEAS-GUM-024")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 8.1.2-8.1.3",
    review="locator_checked",
    relation="background",
    note=(
        "Compares first-order and Monte Carlo intervals; applying it across a "
        "sampled curve is an extension."
    ),
)
@_scientific_method(
    "uncertis.compare_functional", operation="uq.functional.propagation_comparison"
)
def compare_functional(
    gum: FunctionalPropagation, monte_carlo: FunctionalPropagation
) -> FunctionalComparison:
    """Compare first-order and Monte Carlo propagation of one curve.

    Args:
        gum: Result of :func:`propagate_functional_gum`.
        monte_carlo: Result of :func:`propagate_functional_mc`.

    Returns:
        The largest differences, relative and in Monte Carlo standard
        errors.

    Raises:
        ValueError: If the two results are not first-order and Monte Carlo
            results on the same grid.

    Equation:
        [EQ-MEAS-GUM-024].

    References:
        [REF-JCGM-101-2008, Section 8]; the covariance standard error is
        that of a normal output and is only a screening scale otherwise.

    """
    if (
        gum.method != "gum_first_order"
        or monte_carlo.method != "monte_carlo"
        or gum.grid != monte_carlo.grid
        or monte_carlo.size is None
        or monte_carlo.mean_mcse is None
        or monte_carlo.u_mcse is None
    ):
        raise ValueError("need a first-order and a Monte Carlo result on one grid")
    m = len(gum.grid)
    n = monte_carlo.size
    mc_u = monte_carlo.standard_uncertainties
    rel = [
        abs(mc_u[j] - gum.standard_uncertainties[j]) / gum.standard_uncertainties[j]
        for j in range(m)
        if gum.standard_uncertainties[j] > 0.0
    ]
    in_u = [
        abs(mc_u[j] - gum.standard_uncertainties[j]) / monte_carlo.u_mcse[j]
        for j in range(m)
        if monte_carlo.u_mcse[j] > 0.0
    ]
    in_mean = [
        abs(monte_carlo.estimate[j] - gum.estimate[j]) / monte_carlo.mean_mcse[j]
        for j in range(m)
        if monte_carlo.mean_mcse[j] > 0.0
    ]
    in_cov = []
    for j in range(m):
        for k in range(j, m):
            var = (
                gum.covariance[j][j] * gum.covariance[k][k] + gum.covariance[j][k] ** 2
            )
            if var > 0.0:
                se = math.sqrt(var / n)
                in_cov.append(
                    abs(monte_carlo.covariance[j][k] - gum.covariance[j][k]) / se
                )
    return FunctionalComparison(
        max_relative_u_difference=max(rel, default=0.0),
        max_u_difference_in_mcse=max(in_u, default=0.0),
        max_estimate_difference_in_mcse=max(in_mean, default=0.0),
        max_covariance_difference_in_se=max(in_cov, default=0.0),
    )
