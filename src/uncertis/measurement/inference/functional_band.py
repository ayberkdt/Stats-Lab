"""Simultaneous confidence band for the mean of curves on a common grid.

``n`` curves ``y_i(t_j)`` are observed on the same grid of ``m`` points. The
mean curve is estimated by the pointwise mean ``ybar_j`` with standard error
``se_j = s_j / sqrt(n)``, and the simultaneous band is
``ybar_j +- c se_j`` where ``c`` is the ``level`` quantile of the maximum over
the grid of the studentized deviation ``max_j |ybar_j - mu_j| / se_j``
[EQ-MEAS-INT-072]. The constant ``c`` is simulated with a seeded multiplier
(wild) bootstrap of the centred curves, by either of two statistics
[EQ-MEAS-INT-073]:

- ``"gaussian_max"``: the maximum of ``|N(0, R)|`` over the grid, where ``R``
  is the sample correlation of the curves, simulated through Gaussian
  multipliers of the centred curves (the Gaussian maximum, derived here);
- ``"wild"``: the studentized wild bootstrap, in which the standard error is
  recomputed in every draw from the multiplied residuals, so that the heavier
  tails of a small sample are reflected.

The band is wider than the pointwise band and narrower than the Bonferroni
band when the grid has more than one varying point; the three constants are
returned side by side. Grid points at which every curve has the same value
have no standard error: they are left out of the maximum and of the
Bonferroni count and their band has zero width (a note says so).

Not implemented here: bands for a curve observed with measurement error on
different grids, smoothing, and scaled or adaptive bands; functional
principal components are in :mod:`uncertis.measurement.inference.functional_regression`
and bands for the difference of two groups of curves are in
:mod:`uncertis.measurement.inference.functional_two_sample`. No source read prints
this band, so the formulas are derived here and checked by independent
routes in the tests.

Experimental (unreleased; ADR-0256).

References:
    [EQ-MEAS-INT-072], [EQ-MEAS-INT-073]; the max-statistic band from a known
    covariance is [EQ-MEAS-INT-003] of
    :mod:`uncertis.measurement.data.interpretation`.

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
from uncertis.stats.distributions import Normal, StudentT

__all__ = ["MeanBand", "simultaneous_mean_band"]

_NORMAL = Normal(0.0, 1.0)
Method = Literal["gaussian_max", "wild"]
Multiplier = Literal["gaussian", "rademacher"]


@dataclass(frozen=True)
class MeanBand:
    """Simultaneous band for the mean curve.

    Attributes:
        grid: Grid values (``0, 1, ...`` when none was given).
        mean: Pointwise mean of the curves.
        standard_error: ``s_j / sqrt(n)`` at each grid point.
        lower: Lower band limit.
        upper: Upper band limit.
        critical_value: Simulated constant ``c`` of the simultaneous band.
        pointwise_value: Constant of the pointwise band (``z`` of the
            normal law for ``"gaussian_max"`` and the ``t`` quantile on
            ``n - 1`` degrees of freedom for ``"wild"``).
        bonferroni_value: Constant of the Bonferroni band over the varying
            grid points, from the same law.
        level: Joint coverage target.
        n_curves: Number of curves.
        varying_points: Number of grid points with a positive spread.
        draws: Number of simulated maxima.
        method: Statistic used.
        multiplier: Multiplier law used.
        seed: Seed of the generator.
        notes: Remarks on constant grid points.

    References:
        [EQ-MEAS-INT-072]. No mathematical equation is evaluated.

    """

    grid: tuple[float, ...]
    mean: tuple[float, ...]
    standard_error: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    critical_value: float
    pointwise_value: float
    bonferroni_value: float
    level: float
    n_curves: int
    varying_points: int
    draws: int
    method: str
    multiplier: str
    seed: int
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-072")
def _check_curves(curves: Sequence[Sequence[float]]) -> list[list[float]]:
    """Validate a rectangular array of curves.

    Args:
        curves: ``n`` rows (curves) of ``m`` finite values each.

    Returns:
        The array as lists of floats.

    Raises:
        ValueError: If there are fewer than three curves, no grid point,
            ragged rows or a non-finite value.

    References:
        [EQ-MEAS-INT-072]. No mathematical equation is evaluated.

    """
    rows = [[float(v) for v in row] for row in curves]
    if len(rows) < 3:
        raise ValueError("at least three curves are required")
    m = len(rows[0])
    if m < 1:
        raise ValueError("curves must have at least one grid point")
    if any(len(r) != m for r in rows):
        raise ValueError("all curves must have the same number of grid points")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError("curves must be finite")
    return rows


@_equation("EQ-MEAS-INT-073")
def _band_constant(
    columns: list[list[float]],
    quad: list[float],
    method: str,
    multiplier: str,
    level: float,
    draws: int,
    seed: int,
) -> float:
    """Simulate the ``level`` quantile of the maximum absolute statistic.

    Args:
        columns: Centred values per varying grid point, ``n`` entries each.
        quad: Sum of squares of each centred column.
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
        [EQ-MEAS-INT-073] (derived here).

    """
    rng = seeded_generator(seed)
    n = len(columns[0])
    sq_cols = [[v * v for v in col] for col in columns]
    inv_root = [1.0 / math.sqrt(q) for q in quad]
    maxima: list[float] = []
    for _ in range(draws):
        if method == "wild" and multiplier == "rademacher":
            xi = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
        else:
            xi = [rng.gauss(0.0, 1.0) for _ in range(n)]
        xi2 = [x * x for x in xi]
        top = 0.0
        for col, sq, ir in zip(columns, sq_cols, inv_root, strict=True):
            a = sum(map(mul, xi, col))
            if method == "gaussian_max":
                t = abs(a) * ir
            else:
                s2 = (sum(map(mul, xi2, sq)) - a * a / n) / (n - 1)
                t = abs(a) / math.sqrt(n * s2) if s2 > 0.0 else math.inf
            if t > top:
                top = t
        maxima.append(top)
    maxima.sort()
    rank = min(draws, math.ceil(level * (draws + 1)))
    return maxima[rank - 1]


@_equation("EQ-MEAS-INT-072")
@_equation("EQ-MEAS-INT-073")
@_scientific_method(
    "uncertis.simultaneous_mean_band",
    operation="measurement.inference.simultaneous_band",
)
def simultaneous_mean_band(
    curves: Sequence[Sequence[float]],
    *,
    grid: Sequence[float] | None = None,
    level: float = 0.95,
    method: Method = "wild",
    multiplier: Multiplier = "rademacher",
    draws: int = 2000,
    seed: int = 0,
) -> MeanBand:
    """Return a simultaneous band for the mean of curves on a common grid.

    The band is ``ybar_j +- c s_j / sqrt(n)``, with ``c`` the simulated
    ``level`` quantile of ``max_j |T_j|`` under a seeded multiplier
    bootstrap of the centred curves [EQ-MEAS-INT-073], so that the whole
    mean curve lies inside with probability about ``level``.

    Args:
        curves: ``n >= 3`` curves, each a sequence of the same ``m`` values.
        grid: Optional ``m`` grid values (only echoed back).
        level: Joint coverage target in ``(0, 1)``.
        method: ``"wild"`` (studentized in every draw, the default) or
            ``"gaussian_max"`` (the maximum of the correlated normal law
            with the sample correlation).
        multiplier: Multiplier law of the wild bootstrap: ``"rademacher"``
            or ``"gaussian"``.
        draws: Number of simulated maxima, at least 100.
        seed: Seed of the pseudo-random generator.

    Returns:
        The band with its constant and the pointwise and Bonferroni
        constants for comparison.

    Raises:
        ValueError: If the curves, grid, level, draws, method or multiplier
            are invalid, or no grid point varies.

    Equation:
        [EQ-MEAS-INT-072], [EQ-MEAS-INT-073].

    References:
        [EQ-MEAS-INT-072], [EQ-MEAS-INT-073] (derived here).

    """
    rows = _check_curves(curves)
    n, m = len(rows), len(rows[0])
    lev = require_probability(level, name="level")
    if not 0.0 < lev < 1.0:
        raise ValueError("level must lie in (0, 1)")
    if draws < 100:
        raise ValueError("draws must be at least 100")
    if method not in ("gaussian_max", "wild"):
        raise ValueError("method must be 'gaussian_max' or 'wild'")
    if multiplier not in ("gaussian", "rademacher"):
        raise ValueError("multiplier must be 'gaussian' or 'rademacher'")
    if grid is None:
        pts = tuple(float(j) for j in range(m))
    else:
        pts = tuple(float(g) for g in grid)
        if len(pts) != m or any(not math.isfinite(g) for g in pts):
            raise ValueError("grid must be finite with one value per grid point")
    mean = [sum(r[j] for r in rows) / n for j in range(m)]
    cols_all = [[r[j] - mean[j] for r in rows] for j in range(m)]
    quad_all = [sum(v * v for v in col) for col in cols_all]
    scale = max(1.0, max(abs(v) for r in rows for v in r))
    varying = [j for j in range(m) if quad_all[j] > (1e-12 * scale) ** 2 * n]
    if not varying:
        raise ValueError("every grid point is constant across the curves")
    se = [
        math.sqrt(quad_all[j] / (n - 1) / n) if j in varying else 0.0 for j in range(m)
    ]
    c = _band_constant(
        [cols_all[j] for j in varying],
        [quad_all[j] for j in varying],
        method,
        multiplier,
        lev,
        draws,
        seed,
    )
    alpha = 1.0 - lev
    k = len(varying)
    if method == "wild":
        law = StudentT(float(n - 1))
        z_point = float(law.quantile(1.0 - 0.5 * alpha))
        z_bonf = float(law.quantile(1.0 - 0.5 * alpha / k))
    else:
        z_point = float(_NORMAL.quantile(1.0 - 0.5 * alpha))
        z_bonf = float(_NORMAL.quantile(1.0 - 0.5 * alpha / k))
    notes: list[str] = []
    if len(varying) < m:
        notes.append(f"{m - len(varying)} constant grid point(s) have zero width")
    return MeanBand(
        grid=pts,
        mean=tuple(mean),
        standard_error=tuple(se),
        lower=tuple(mean[j] - c * se[j] for j in range(m)),
        upper=tuple(mean[j] + c * se[j] for j in range(m)),
        critical_value=c,
        pointwise_value=z_point,
        bonferroni_value=z_bonf,
        level=lev,
        n_curves=n,
        varying_points=k,
        draws=draws,
        method=method,
        multiplier=multiplier,
        seed=seed,
        notes=tuple(notes),
    )
