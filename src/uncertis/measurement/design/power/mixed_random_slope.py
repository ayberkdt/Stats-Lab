"""Power of the arm contrast with random slopes and unequal arm variances.

:mod:`uncertis.measurement.design.power.mixed_unbalanced` simulates a two-arm
longitudinal design with a random intercept and one residual variance. This module adds,
derived here, a random slope on the planned visit index and separate variance components
in the two arms. The model is

``y_ij = b0 + b1 arm_i + b2 visit_j + u_i0 + u_i1 visit_j + e_ij``

with ``(u_i0, u_i1)`` normal with covariance ``G_arm = [[sb^2, rho sb ss],
[rho sb ss, ss^2]]`` and ``e_ij`` normal with variance ``sw_arm^2``; the
components of each arm are declared by an :class:`ArmVariance`. The
covariance of the visits of one cluster is ``V = sw^2 I + Z G Z'`` with
``Z = (1, visit)``, and the Woodbury identity gives, without inverting ``G``
(which may be singular),

``V^-1 = (1/sw^2) I - (1/sw^4) Z G (I + Z'Z G / sw^2)^-1 Z'``

[EQ-MEAS-PLAN-093]. The generalized least squares (GLS) estimate of the arm
contrast has the variance ``c' (sum_i X_i' V_i^-1 X_i)^-1 c`` and the two-sided
Wald test has the exact power ``Phi(delta / s - z) + Phi(-delta / s - z)`` for
any unbalanced complete design [EQ-MEAS-PLAN-094]; the tests check the
variance against the inverse of the dense block-diagonal covariance matrix.

The simulation draws the clusters of an arm in order, ``z_1 ~ N(0, 1)`` for
the intercept, ``z_2 ~ N(0, 1)`` for the slope (only when ``ss > 0``) and the
residuals visit by visit, with the same monotone MAR dropout as
:class:`uncertis.measurement.design.MarDropout`. With ``ss = 0`` and equal arm variances
the stream, the data, the estimates and the decisions are those of
:func:`uncertis.measurement.design.simulate_unbalanced_mixed_power` with
``analysis="known"`` for the same seed [EQ-MEAS-PLAN-094]. The analysis is
the GLS Wald test with the true variance components, which is valid under
MAR and under the null has exactly the nominal size; a REML analysis with
estimated random-slope variances is not provided.

References:
    [EQ-MEAS-PLAN-093], [EQ-MEAS-PLAN-094], [EQ-MEAS-PLAN-072],
    [EQ-MEAS-PLAN-073].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import non_negative_real as _nonneg
from uncertis.core._checks import positive_real as _positive
from uncertis.core._checks import seeded_generator
from uncertis.measurement.design.power.mixed_unbalanced import (
    MarDropout,
    UnbalancedPowerRun,
    _check_design,
)
from uncertis.measurement.design.power.spending_cost import _summarize
from uncertis.numerics.linalg import Matrix, inverse_spd

__all__ = [
    "ArmVariance",
    "random_slope_contrast_variance",
    "random_slope_information",
    "random_slope_known_variance_power",
    "simulate_random_slope_power",
]

_COLUMNS = 3

Cluster = tuple[int, Sequence[int]]


@dataclass(frozen=True)
class ArmVariance:
    """Variance components of one arm.

    Args:
        sigma_between: Standard deviation ``sb`` of the random intercept.
        sigma_within: Standard deviation ``sw`` of the residual, positive.
        sigma_slope: Standard deviation ``ss`` of the random slope on the
            visit index.
        correlation: Correlation ``rho`` of the random intercept and slope,
            in ``[-1, 1]``.

    References:
        [EQ-MEAS-PLAN-093].

    """

    sigma_between: float
    sigma_within: float
    sigma_slope: float = 0.0
    correlation: float = 0.0

    @_equation("EQ-MEAS-PLAN-093")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a standard deviation is negative (or the residual
                is not positive) or the correlation is outside ``[-1, 1]``.

        References:
            [EQ-MEAS-PLAN-093]. No mathematical equation is evaluated.

        """
        _nonneg(self.sigma_between, "sigma_between")
        _positive(self.sigma_within, "sigma_within")
        _nonneg(self.sigma_slope, "sigma_slope")
        rho = require_finite_real(self.correlation, name="correlation")
        if not -1.0 <= rho <= 1.0:
            raise ValueError("correlation must lie in [-1, 1]")

    @_equation("EQ-MEAS-PLAN-093")
    def covariance(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the covariance ``G`` of the random intercept and slope.

        Returns:
            ``[[sb^2, rho sb ss], [rho sb ss, ss^2]]``.

        References:
            [EQ-MEAS-PLAN-093].

        """
        sb, ss = self.sigma_between, self.sigma_slope
        off = self.correlation * sb * ss
        return ((sb * sb, off), (off, ss * ss))


@_equation("EQ-MEAS-PLAN-093")
def _arms(
    control: ArmVariance, treated: ArmVariance | None
) -> tuple[ArmVariance, ArmVariance]:
    """Return the components of both arms.

    Args:
        control: Components of the control arm.
        treated: Components of the treated arm, or ``None`` for the same.

    Returns:
        The pair ``(control, treated)``.

    Raises:
        ValueError: If an argument is not an :class:`ArmVariance`.

    References:
        [EQ-MEAS-PLAN-093]. No mathematical equation is evaluated.

    """
    other = control if treated is None else treated
    if not isinstance(control, ArmVariance) or not isinstance(other, ArmVariance):
        raise ValueError("arm variances must be ArmVariance instances")
    return control, other


@_equation("EQ-MEAS-PLAN-093")
def _rows(arm: int, visits: Sequence[int]) -> list[tuple[float, float, float]]:
    """Return the fixed-effect rows ``(1, arm, visit)`` of one cluster.

    Args:
        arm: ``0`` or ``1``.
        visits: Observed planned visit indices.

    Returns:
        The rows.

    References:
        [EQ-MEAS-PLAN-093]. No mathematical equation is evaluated.

    """
    return [(1.0, float(arm), float(v)) for v in visits]


@_equation("EQ-MEAS-PLAN-093")
def _middle(
    rows: Sequence[tuple[float, float, float]], arm: ArmVariance
) -> tuple[list[list[float]], list[list[float]]]:
    """Return ``X'Z`` and ``N = G (I + Z'Z G / sw^2)^-1`` of one cluster.

    Args:
        rows: Fixed-effect rows of the cluster.
        arm: Variance components of the cluster's arm.

    Returns:
        ``(X'Z, N)`` with ``X'Z`` of size ``3 x 2`` and ``N`` of size
        ``2 x 2``; the second term of the inverse covariance is
        ``Z N Z' / sw^4``.

    References:
        [EQ-MEAS-PLAN-093].

    """
    sw2 = arm.sigma_within**2
    xtz = [
        [math.fsum(r[k] for r in rows), math.fsum(r[k] * r[2] for r in rows)]
        for k in range(_COLUMNS)
    ]
    n = float(len(rows))
    s1 = xtz[0][1]
    s2 = xtz[2][1]
    ztz = ((n, s1), (s1, s2))
    g = arm.covariance()
    m = [
        [
            1.0 + (ztz[0][0] * g[0][0] + ztz[0][1] * g[1][0]) / sw2,
            (ztz[0][0] * g[0][1] + ztz[0][1] * g[1][1]) / sw2,
        ],
        [
            (ztz[1][0] * g[0][0] + ztz[1][1] * g[1][0]) / sw2,
            1.0 + (ztz[1][0] * g[0][1] + ztz[1][1] * g[1][1]) / sw2,
        ],
    ]
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    inv = [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]
    big = [
        [g[i][0] * inv[0][j] + g[i][1] * inv[1][j] for j in range(2)] for i in range(2)
    ]
    return xtz, big


@_equation("EQ-MEAS-PLAN-093")
def _cluster_terms(
    cluster: Cluster, arm: ArmVariance
) -> tuple[list[list[float]], list[list[float]], list[list[float]], float]:
    """Return the pieces of ``X' V^-1 X`` and ``X' V^-1 y`` of one cluster.

    Args:
        cluster: ``(arm index, observed visits)``.
        arm: Variance components of the cluster's arm.

    Returns:
        ``(XtX, XtZ, N, sw2)`` for the cluster.

    References:
        [EQ-MEAS-PLAN-093].

    """
    rows = _rows(cluster[0], cluster[1])
    xtx = [
        [math.fsum(r[i] * r[j] for r in rows) for j in range(_COLUMNS)]
        for i in range(_COLUMNS)
    ]
    xtz, big = _middle(rows, arm)
    return xtx, xtz, big, arm.sigma_within**2


@_equation("EQ-MEAS-PLAN-093")
@_scientific_method(
    "uncertis.random_slope_information",
    operation="measurement.design.gls_information_matrix",
)
def random_slope_information(
    clusters: Sequence[Cluster],
    control: ArmVariance,
    treated: ArmVariance | None = None,
) -> Matrix:
    """Return ``sum_i X_i' V_i^-1 X_i`` for clusters of visit indices.

    Args:
        clusters: ``(arm, visits)`` per cluster with ``arm`` 0 or 1 and
            ``visits`` the observed planned visit indices.
        control: Variance components of the control arm.
        treated: Variance components of the treated arm; the control
            components when ``None``.

    Returns:
        The ``3 x 3`` information matrix of ``(1, arm, visit)`` using
        ``X' V^-1 X = [X'X - X'Z N Z'X / sw^2] / sw^2``
        with ``N = G (I + Z'Z G / sw^2)^-1`` (derived here).

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-093].

    """
    arms = _arms(control, treated)
    total = [[0.0] * _COLUMNS for _ in range(_COLUMNS)]
    for cluster in clusters:
        if cluster[0] not in (0, 1):
            raise ValueError("the arm of a cluster must be 0 or 1")
        xtx, xtz, big, sw2 = _cluster_terms(cluster, arms[cluster[0]])
        for i in range(_COLUMNS):
            for j in range(_COLUMNS):
                quad = math.fsum(
                    xtz[i][a] * big[a][b] * xtz[j][b]
                    for a in range(2)
                    for b in range(2)
                )
                total[i][j] += (xtx[i][j] - quad / sw2) / sw2
    return tuple(tuple(row) for row in total)


@_equation("EQ-MEAS-PLAN-093")
@_scientific_method(
    "uncertis.random_slope_contrast_variance",
    operation="measurement.design.contrast_variance",
)
def random_slope_contrast_variance(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    control: ArmVariance,
    treated: ArmVariance | None = None,
) -> float:
    """Return the GLS variance of the arm contrast of a complete design.

    Args:
        sizes_control: Planned visits of each control cluster (at least two
            clusters).
        sizes_treated: Planned visits of each treated cluster (at least two
            clusters).
        control: Variance components of the control arm.
        treated: Variance components of the treated arm; the control
            components when ``None``.

    Returns:
        The ``(arm, arm)`` entry of ``(sum_i X_i' V_i^-1 X_i)^-1``.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-093].

    """
    a, b = _check_design(sizes_control, sizes_treated)
    clusters: list[Cluster] = [(0, range(n)) for n in a]
    clusters.extend((1, range(n)) for n in b)
    info = random_slope_information(clusters, control, treated)
    return float(inverse_spd(info)[1][1])


@_equation("EQ-MEAS-PLAN-094")
@_scientific_method(
    "uncertis.random_slope_known_variance_power",
    operation="measurement.design.arm_contrast_power",
)
def random_slope_known_variance_power(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    control: ArmVariance,
    treated: ArmVariance | None,
    effect: float,
    *,
    alpha: float = 0.05,
) -> float:
    """Return the exact power of the known-variance Wald test of the contrast.

    ``power = Phi(delta / s - z) + Phi(-delta / s - z)`` with ``s`` the
    standard error of :func:`random_slope_contrast_variance` and ``z`` the
    ``1 - alpha/2`` normal quantile; the design is complete [EQ-MEAS-PLAN-094].

    Args:
        sizes_control: Planned visits of each control cluster.
        sizes_treated: Planned visits of each treated cluster.
        control: Variance components of the control arm.
        treated: Variance components of the treated arm (``None`` for the
            control components).
        effect: True arm contrast ``delta``.
        alpha: Two-sided level.

    Returns:
        The power.

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-094].

    """
    delta = require_finite_real(effect, name="effect")
    level = require_probability(alpha, name="alpha")
    se = math.sqrt(
        random_slope_contrast_variance(sizes_control, sizes_treated, control, treated)
    )
    normal = NormalDist()
    z = normal.inv_cdf(1.0 - level / 2.0)
    return normal.cdf(delta / se - z) + normal.cdf(-delta / se - z)


@_equation("EQ-MEAS-PLAN-094")
def _draw_dataset(
    rng: random.Random,
    control: Sequence[int],
    treated: Sequence[int],
    arms: tuple[ArmVariance, ArmVariance],
    effect: float,
    trend: float,
    dropout: MarDropout | None,
) -> tuple[list[Cluster], list[float]]:
    """Draw one data set with random slopes and a MAR dropout.

    Args:
        rng: Random generator.
        control: Planned visits per control cluster.
        treated: Planned visits per treated cluster.
        arms: Variance components of the two arms.
        effect: Arm contrast.
        trend: Slope per visit.
        dropout: The dropout rule, or ``None`` for complete data.

    Returns:
        ``(clusters, y)``: the arm and observed visits of each cluster and
        the responses of all observations in cluster order.

    References:
        [EQ-MEAS-PLAN-094].

    """
    clusters: list[Cluster] = []
    y: list[float] = []
    for arm, sizes in ((0, control), (1, treated)):
        comp = arms[arm]
        sb, ss, rho = comp.sigma_between, comp.sigma_slope, comp.correlation
        root = math.sqrt(max(0.0, 1.0 - rho * rho))
        for planned in sizes:
            z1 = rng.gauss(0.0, 1.0)
            intercept = sb * z1
            slope = 0.0
            if ss > 0.0:
                z2 = rng.gauss(0.0, 1.0)
                slope = ss * (rho * z1 + root * z2)
            seen: list[int] = []
            for visit in range(planned):
                value = (
                    effect * arm
                    + trend * visit
                    + intercept
                    + slope * visit
                    + rng.gauss(0.0, comp.sigma_within)
                )
                seen.append(visit)
                y.append(value)
                if dropout is not None and visit < planned - 1:
                    if rng.random() < dropout.probability(value, arm):
                        break
            clusters.append((arm, seen))
    return clusters, y


@_equation("EQ-MEAS-PLAN-093")
def _known_analysis(
    clusters: Sequence[Cluster],
    y: Sequence[float],
    arms: tuple[ArmVariance, ArmVariance],
) -> tuple[float, float]:
    """Return the GLS arm contrast and its standard error, variances known.

    Args:
        clusters: ``(arm, observed visits)`` per cluster.
        y: Responses in cluster order.
        arms: Variance components of the two arms.

    Returns:
        ``(estimate, standard_error)``.

    References:
        [EQ-MEAS-PLAN-093].

    """
    info = [[0.0] * _COLUMNS for _ in range(_COLUMNS)]
    rhs = [0.0] * _COLUMNS
    start = 0
    for cluster in clusters:
        visits = cluster[1]
        resp = y[start : start + len(visits)]
        start += len(visits)
        xtx, xtz, big, sw2 = _cluster_terms(cluster, arms[cluster[0]])
        rows = _rows(cluster[0], visits)
        zty = (
            math.fsum(resp),
            math.fsum(r[2] * v for r, v in zip(rows, resp, strict=True)),
        )
        for i in range(_COLUMNS):
            xty = math.fsum(r[i] * v for r, v in zip(rows, resp, strict=True))
            quad_y = math.fsum(
                xtz[i][a] * big[a][b] * zty[b] for a in range(2) for b in range(2)
            )
            rhs[i] += (xty - quad_y / sw2) / sw2
            for j in range(_COLUMNS):
                quad = math.fsum(
                    xtz[i][a] * big[a][b] * xtz[j][b]
                    for a in range(2)
                    for b in range(2)
                )
                info[i][j] += (xtx[i][j] - quad / sw2) / sw2
    cov = inverse_spd(tuple(tuple(r) for r in info))
    beta1 = math.fsum(cov[1][k] * rhs[k] for k in range(_COLUMNS))
    return beta1, math.sqrt(cov[1][1])


@_equation("EQ-MEAS-PLAN-010")
@_equation("EQ-MEAS-PLAN-093")
@_equation("EQ-MEAS-PLAN-094")
@_scientific_method(
    "uncertis.simulate_random_slope_power",
    operation="measurement.design.mixed_model_power",
)
def simulate_random_slope_power(
    sizes_control: Sequence[int],
    sizes_treated: Sequence[int],
    control: ArmVariance,
    treated: ArmVariance | None,
    effect: float,
    *,
    trend: float = 0.0,
    dropout: MarDropout | None = None,
    alpha: float = 0.05,
    replications: int = 500,
    seed: int = 0,
) -> UnbalancedPowerRun:
    """Simulate the power of the arm contrast with random slopes.

    Each replication draws ``y = effect arm + trend visit + u_i0 + u_i1 visit
    + e`` for clusters with the planned numbers of visits, deletes visits by
    the MAR dropout and tests the arm coefficient two-sided by the GLS Wald
    test with the true variance components (whose exact complete-data power
    is :func:`random_slope_known_variance_power`). With ``sigma_slope = 0``
    and equal arm components the run equals
    :func:`uncertis.measurement.design.simulate_unbalanced_mixed_power` with
    ``analysis="known"`` for the same seed [EQ-MEAS-PLAN-094].

    Args:
        sizes_control: Planned visits of each control cluster (at least two
            clusters).
        sizes_treated: Planned visits of each treated cluster.
        control: Variance components of the control arm.
        treated: Variance components of the treated arm (``None`` for the
            control components).
        effect: True arm contrast; zero estimates the size.
        trend: True slope per planned visit.
        dropout: The :class:`MarDropout` rule, or ``None`` for no dropout.
        alpha: Two-sided level.
        replications: Number of simulated data sets, at least 10.
        seed: Seed of the generator.

    Returns:
        The power with its Monte Carlo error, the mean estimate of the
        contrast and the retained sample size (``analysis`` is ``"known"``).

    Raises:
        ValueError: If an argument is outside its domain.

    References:
        [EQ-MEAS-PLAN-094], [EQ-MEAS-PLAN-093], [EQ-MEAS-PLAN-010].

    """
    a, b = _check_design(sizes_control, sizes_treated)
    arms = _arms(control, treated)
    delta = require_finite_real(effect, name="effect")
    slope = require_finite_real(trend, name="trend")
    level = require_probability(alpha, name="alpha")
    reps = _count(replications, "replications", 10)
    if dropout is not None and not isinstance(dropout, MarDropout):
        raise ValueError("dropout must be a MarDropout or None")
    rng = seeded_generator(seed)
    critical = NormalDist().inv_cdf(1.0 - level / 2.0)
    rejections = kept = 0
    estimates: list[float] = []
    for _ in range(reps):
        clusters, y = _draw_dataset(rng, a, b, arms, delta, slope, dropout)
        kept += len(y)
        est, se = _known_analysis(clusters, y, arms)
        estimates.append(est)
        if abs(est / se) > critical:
            rejections += 1
    mean = math.fsum(estimates) / len(estimates)
    var = math.fsum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1)
    summary = _summarize(
        "power of the known-variance arm contrast with random slopes",
        rejections,
        0,
        reps,
        seed,
    )
    return UnbalancedPowerRun(
        summary,
        "known",
        mean,
        math.sqrt(var / len(estimates)),
        kept / reps,
        sum(a) + sum(b),
        delta,
    )
