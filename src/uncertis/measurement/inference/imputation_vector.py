"""Rubin's rules for a vector-valued estimand.

For ``m`` completed-data analyses of a ``p``-vector estimand with estimates
``Q_l`` and covariance matrices ``U_l``, the pooled estimate is the mean
``Q_bar``, the within-imputation covariance is ``W = U_bar``, the
between-imputation covariance is ``B = (m - 1)^-1 sum (Q_l - Q_bar)(Q_l -
Q_bar)^T`` and the total covariance is ``T = W + (1 + 1/m) B``
[EQ-MEAS-QC-017]. Component ``j`` has the scalar fraction of missing
information ``(1 + 1/m) B_jj / T_jj``, and any linear contrast ``c^T Q`` pools
exactly like the scalar rules of :func:`uncertis.measurement.rubin_pool`
applied to ``c^T Q_l`` and ``c^T U_l c``.

The joint Wald tests of van Buuren (2018, section 5.3) are also here:
:func:`multivariate_wald_d1` (the ``D_1`` statistic with the total variance
``(1 + r_1) U_bar`` of Li, Raghunathan and Rubin and its ``F`` reference law)
and :func:`pool_chi_square_d2` (the ``D_2`` statistic that pools ``m``
chi-square statistics). The reference degrees of freedom are those printed in
that section, ``nu_1`` of equation (5.4) and ``nu_2`` of equation (5.9).

The small-sample degrees of freedom of Reiter (2007), the observed-data
degrees of freedom of Raghunathan (2015) and the likelihood ratio statistic
``D_3`` are in :mod:`uncertis.measurement.inference.imputation_lr`. The paper of Li,
Raghunathan and Rubin (1991) itself was not read; its results are used only
as van Buuren reports them.

Experimental (unreleased; ADR-0170, ADR-0193).

References:
    [REF-RUBIN-1987], [REF-VAN-BUUREN-2018]. Equations [EQ-MEAS-QC-017],
    [EQ-MEAS-QC-030], [EQ-MEAS-QC-031], [EQ-MEAS-QC-032].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.inference.testing.sampling_distributions import chi_square_sf, f_sf

__all__ = [
    "MultivariateWaldTest",
    "PooledStatisticTest",
    "VectorPooledEstimate",
    "d1_degrees_of_freedom",
    "multivariate_wald_d1",
    "pool_chi_square_d2",
    "rubin_pool_vector",
]

_SYMMETRY_TOLERANCE = 1e-10


@dataclass(frozen=True)
class VectorPooledEstimate:
    """Result of Rubin's rules for a vector estimand.

    Attributes:
        m: Number of imputations.
        dimension: Length ``p`` of the estimand.
        estimate: Pooled estimate ``Q_bar``.
        within: Mean within-imputation covariance ``W = U_bar``.
        between: Between-imputation covariance ``B`` (divisor ``m - 1``).
        total: Total covariance ``T = W + (1 + 1/m) B``.
        missing_information: Per component ``(1 + 1/m) B_jj / T_jj``.
        average_relative_increase: ``(1 + 1/m) trace(B W^-1) / p``, or
            ``None`` when ``W`` is not positive definite.

    References:
        [EQ-MEAS-QC-017]. No mathematical equation is evaluated.

    """

    m: int
    dimension: int
    estimate: tuple[float, ...]
    within: tuple[tuple[float, ...], ...]
    between: tuple[tuple[float, ...], ...]
    total: tuple[tuple[float, ...], ...]
    missing_information: tuple[float, ...]
    average_relative_increase: float | None

    @_equation("EQ-MEAS-QC-017")
    def contrast(self, weights: Sequence[float]) -> tuple[float, float]:
        """Return the pooled estimate and total variance of ``c^T Q``.

        Args:
            weights: The contrast vector ``c`` of length ``p``.

        Returns:
            ``(c^T Q_bar, c^T T c)``.

        Raises:
            ValueError: If the length differs from ``p``.

        References:
            [EQ-MEAS-QC-017]. Evaluates ``c^T Q_bar`` and ``c^T T c``.

        """
        if len(weights) != self.dimension:
            raise ValueError("contrast length must equal the dimension")
        c = [require_finite_real(w, name="weight") for w in weights]
        point = math.fsum(ci * qi for ci, qi in zip(c, self.estimate, strict=True))
        var = math.fsum(
            c[i] * self.total[i][j] * c[j]
            for i in range(self.dimension)
            for j in range(self.dimension)
        )
        return point, var


@_equation("EQ-MEAS-QC-017")
def _symmetric_matrix(
    rows: Sequence[Sequence[float]], p: int, name: str
) -> list[list[float]]:
    """Validate a symmetric ``p x p`` covariance with nonnegative diagonal.

    Args:
        rows: Candidate matrix.
        p: Expected dimension.
        name: Label for messages.

    Returns:
        The matrix as float rows.

    Raises:
        ValueError: If the shape, symmetry or diagonal is wrong.

    References:
        [EQ-MEAS-QC-017]. No mathematical equation is evaluated.

    """
    if len(rows) != p or any(len(r) != p for r in rows):
        raise ValueError(f"{name} must be {p} x {p}")
    matrix = [[require_finite_real(x, name=name) for x in r] for r in rows]
    scale = max((abs(x) for r in matrix for x in r), default=0.0)
    for i in range(p):
        if matrix[i][i] < 0.0:
            raise ValueError(f"{name} must have a nonnegative diagonal")
        for j in range(i):
            if abs(matrix[i][j] - matrix[j][i]) > _SYMMETRY_TOLERANCE * max(scale, 1.0):
                raise ValueError(f"{name} must be symmetric")
    return matrix


@_equation("EQ-MEAS-QC-017")
@_scientific_method(
    "uncertis.rubin_pool_vector",
    operation="measurement.inference.multiple_imputation_pooling",
)
def rubin_pool_vector(
    estimates: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
) -> VectorPooledEstimate:
    """Combine ``m`` vector estimates and covariances with Rubin's rules.

    Args:
        estimates: ``m >= 2`` vectors ``Q_l`` of one common length ``p``.
        covariances: Their ``p x p`` sampling covariance matrices ``U_l``.

    Returns:
        The pooled estimate, ``W``, ``B``, ``T``, the componentwise missing
        information and the average relative increase in variance.

    Raises:
        ValueError: If fewer than two imputations are given, lengths or
            shapes differ, a value is not finite, a covariance is not
            symmetric with nonnegative diagonal, or some component of ``T``
            has zero variance.

    References:
        [EQ-MEAS-QC-017].

    """
    if len(estimates) != len(covariances):
        raise ValueError("estimates and covariances must have the same length")
    m = len(estimates)
    if m < 2:
        raise ValueError("at least two imputations are needed")
    p = len(estimates[0])
    if p < 1 or any(len(q) != p for q in estimates):
        raise ValueError("every estimate must have the same positive length")
    q = [[require_finite_real(x, name="estimate") for x in row] for row in estimates]
    u = [_symmetric_matrix(c, p, "covariance") for c in covariances]
    q_bar = [math.fsum(q[ell][j] for ell in range(m)) / m for j in range(p)]
    w = [
        [math.fsum(u[ell][i][j] for ell in range(m)) / m for j in range(p)]
        for i in range(p)
    ]
    b = [
        [
            math.fsum(
                (q[ell][i] - q_bar[i]) * (q[ell][j] - q_bar[j]) for ell in range(m)
            )
            / (m - 1)
            for j in range(p)
        ]
        for i in range(p)
    ]
    inflate = 1.0 + 1.0 / m
    total = [[w[i][j] + inflate * b[i][j] for j in range(p)] for i in range(p)]
    if any(total[j][j] <= 0.0 for j in range(p)):
        raise ValueError("a component has zero total variance")
    gamma = tuple(inflate * b[j][j] / total[j][j] for j in range(p))
    ariv: float | None
    try:
        w_inv = inverse_spd(tuple(tuple(r) for r in w))
    except ValueError:
        ariv = None
    else:
        trace = math.fsum(b[i][j] * w_inv[j][i] for i in range(p) for j in range(p))
        ariv = inflate * trace / p
    return VectorPooledEstimate(
        m,
        p,
        tuple(q_bar),
        tuple(tuple(r) for r in w),
        tuple(tuple(r) for r in b),
        tuple(tuple(r) for r in total),
        gamma,
        ariv,
    )


@dataclass(frozen=True)
class MultivariateWaldTest:
    """Result of the pooled multivariate Wald test ``D_1``.

    Attributes:
        statistic: ``D_1 = (Q_bar - Q_0)' T~^-1 (Q_bar - Q_0) / k``.
        k: Number of tested parameters.
        m: Number of imputations.
        relative_increase: ``r_1 = (1 + 1/m) trace(B U_bar^-1) / k``.
        df_numerator: ``k``.
        df_denominator: ``nu_1`` of equation (5.4); ``inf`` when ``r_1 = 0``.
        p_value: ``Pr[F_{k, nu_1} > D_1]``; for ``nu_1 = inf`` the
            chi-square tail of ``k D_1`` with ``k`` degrees of freedom.
        total_covariance: ``T~ = (1 + r_1) U_bar`` restricted to the tested
            components.

    References:
        [EQ-MEAS-QC-030], [REF-VAN-BUUREN-2018, Section 5.3.1]. No
        mathematical equation is evaluated.

    """

    statistic: float
    k: int
    m: int
    relative_increase: float
    df_numerator: int
    df_denominator: float
    p_value: float
    total_covariance: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class PooledStatisticTest:
    """Result of pooling ``m`` chi-square statistics with ``D_2``.

    Attributes:
        statistic: ``D_2`` of equation (5.6); it can be negative.
        k: Degrees of freedom of each input statistic.
        m: Number of imputations.
        mean_statistic: ``d_bar``, the mean of the input statistics.
        relative_increase: ``r_2`` of equation (5.7).
        df_numerator: ``k``.
        df_denominator: ``nu_2`` of equation (5.9); ``inf`` when ``r_2 = 0``.
        p_value: ``Pr[F_{k, nu_2} > D_2]``, one for ``D_2 <= 0``; for
            ``nu_2 = inf`` the chi-square tail of ``k D_2``.

    References:
        [EQ-MEAS-QC-032], [REF-VAN-BUUREN-2018, Section 5.3.2]. No
        mathematical equation is evaluated.

    """

    statistic: float
    k: int
    m: int
    mean_statistic: float
    relative_increase: float
    df_numerator: int
    df_denominator: float
    p_value: float


@_equation("EQ-MEAS-QC-030")
def _positive_int(value: int, name: str) -> int:
    """Return ``value`` when it is an integer of at least one.

    Args:
        value: Candidate count.
        name: Label for messages.

    Returns:
        The same integer.

    Raises:
        ValueError: If ``value`` is not an integer of at least one.

    References:
        [EQ-MEAS-QC-030]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1")
    return value


@_equation("EQ-MEAS-QC-030")
@_source("REF-VAN-BUUREN-2018", where="Section 5.3.1", relation="background")
@_scientific_method(
    "uncertis.d1_degrees_of_freedom",
    operation="measurement.inference.pooled_wald_denominator_dof",
)
def d1_degrees_of_freedom(k: int, m: int, relative_increase: float) -> float:
    """Return ``nu_1``, the denominator degrees of freedom of ``D_1``.

    With ``t = k (m - 1)``, ``nu_1 = 4 + (t - 4) [1 + (1 - 2/t) / r_1]^2`` when
    ``t > 4`` and ``nu_1 = t (1 + 1/k) (1 + 1/r_1)^2 / 2`` otherwise
    (equation 5.4 of van Buuren, as reported there from Li, Raghunathan and
    Rubin).

    Args:
        k: Number of tested parameters, at least one.
        m: Number of imputations, at least two.
        relative_increase: ``r_1``, finite and nonnegative.

    Returns:
        ``nu_1``; ``inf`` when ``r_1 = 0`` (no between-imputation variance).

    Raises:
        ValueError: If ``k`` or ``m`` is out of range or ``r_1`` is negative.

    References:
        [EQ-MEAS-QC-030], [REF-VAN-BUUREN-2018, Section 5.3.1].

    """
    _positive_int(k, "k")
    if _positive_int(m, "m") < 2:
        raise ValueError("at least two imputations are needed")
    r1 = require_finite_real(relative_increase, name="relative_increase")
    if r1 < 0.0:
        raise ValueError("relative_increase must be nonnegative")
    if r1 == 0.0:
        return math.inf
    t = k * (m - 1)
    if t > 4:
        return 4.0 + (t - 4) * (1.0 + (1.0 - 2.0 / t) / r1) ** 2
    return t * (1.0 + 1.0 / k) * (1.0 + 1.0 / r1) ** 2 / 2.0


@_equation("EQ-MEAS-QC-030")
@_source("REF-VAN-BUUREN-2018", where="Section 5.3.1", relation="background")
@_scientific_method(
    "uncertis.multivariate_wald_d1",
    operation="measurement.inference.multiple_imputation_test",
)
def multivariate_wald_d1(
    pooled: VectorPooledEstimate,
    null_value: Sequence[float] | None = None,
    components: Sequence[int] | None = None,
) -> MultivariateWaldTest:
    """Test ``Q = Q_0`` with the pooled multivariate Wald statistic ``D_1``.

    The total variance is the proportional form ``T~ = (1 + r_1) U_bar`` of Li,
    Raghunathan and Rubin, so ``D_1`` needs only ``U_bar`` inverted, not the
    unstable ``B``. The statistic is invariant under a nonsingular linear
    change of the parameters.

    Args:
        pooled: Output of :func:`rubin_pool_vector`.
        null_value: ``Q_0`` for the tested components; zeros when ``None``.
        components: Indices of the ``k`` tested components (default all);
            ``U_bar``, ``B`` and ``r_1`` are restricted to them.

    Returns:
        The statistic, ``r_1``, ``nu_1`` and the ``p``-value.

    Raises:
        ValueError: If the indices repeat or are out of range, ``null_value``
            has the wrong length, or ``U_bar`` restricted to the tested
            components is not positive definite.

    References:
        [EQ-MEAS-QC-030], [REF-VAN-BUUREN-2018, Section 5.3.1]. Equations
        (5.3), (5.4) and (5.5).

    """
    idx = tuple(range(pooled.dimension)) if components is None else tuple(components)
    k = len(idx)
    if k < 1 or len(set(idx)) != k:
        raise ValueError("components must be distinct and nonempty")
    if any(
        isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < pooled.dimension
        for i in idx
    ):
        raise ValueError("component index out of range")
    q0 = [0.0] * k if null_value is None else list(null_value)
    if len(q0) != k:
        raise ValueError("null_value must have one entry per tested component")
    q0 = [require_finite_real(x, name="null_value") for x in q0]
    delta = [pooled.estimate[i] - q0[a] for a, i in enumerate(idx)]
    u_bar = tuple(tuple(pooled.within[i][j] for j in idx) for i in idx)
    b = [[pooled.between[i][j] for j in idx] for i in idx]
    try:
        u_inv = inverse_spd(u_bar)
    except ValueError as exc:
        raise ValueError("U_bar must be positive definite on the tested set") from exc
    m = pooled.m
    trace = math.fsum(b[i][j] * u_inv[j][i] for i in range(k) for j in range(k))
    r1 = max((1.0 + 1.0 / m) * trace / k, 0.0)
    quad = math.fsum(
        delta[i] * u_inv[i][j] * delta[j] for i in range(k) for j in range(k)
    )
    d1 = quad / (k * (1.0 + r1))
    nu1 = d1_degrees_of_freedom(k, m, r1)
    p_value = chi_square_sf(k * d1, k) if math.isinf(nu1) else f_sf(d1, k, nu1)
    tilde = tuple(tuple((1.0 + r1) * x for x in row) for row in u_bar)
    return MultivariateWaldTest(d1, k, m, r1, k, nu1, p_value, tilde)


@_equation("EQ-MEAS-QC-032")
@_source("REF-VAN-BUUREN-2018", where="Section 5.3.2", relation="background")
@_scientific_method(
    "uncertis.pool_chi_square_d2",
    operation="measurement.inference.pooled_chi_square_statistic",
)
def pool_chi_square_d2(statistics: Sequence[float], k: int) -> PooledStatisticTest:
    """Pool ``m`` chi-square statistics of ``k`` degrees of freedom with ``D_2``.

    ``D_2 = (d_bar / k - (m + 1) r_2 / (m - 1)) / (1 + r_2)`` with ``r_2 = (1 +
    1/m)`` times the sample variance of ``sqrt(d_l)``, referred to ``F`` with
    ``k`` and ``nu_2 = k^(-3/m) (m - 1) (1 + 1/r_2)^2`` degrees of freedom.
    The method assumes the statistics are close to normal after the square
    root; van Buuren advises ``m > 20``.

    Args:
        statistics: ``m >= 2`` finite nonnegative statistics ``d_l``, each
            from a test of the same ``k`` constraints.
        k: Degrees of freedom of each statistic.

    Returns:
        ``D_2``, ``r_2``, ``nu_2`` and the ``p``-value.

    Raises:
        ValueError: If fewer than two statistics are given, one is negative
            or not finite, or ``k`` is not a positive integer.

    References:
        [EQ-MEAS-QC-032], [REF-VAN-BUUREN-2018, Section 5.3.2]. Equations
        (5.6), (5.7), (5.8) and (5.9).

    """
    _positive_int(k, "k")
    m = len(statistics)
    if m < 2:
        raise ValueError("at least two statistics are needed")
    d = [require_finite_real(x, name="statistic") for x in statistics]
    if any(x < 0.0 for x in d):
        raise ValueError("chi-square statistics must be nonnegative")
    d_bar = math.fsum(d) / m
    roots = [math.sqrt(x) for x in d]
    root_bar = math.fsum(roots) / m
    spread = math.fsum((x - root_bar) ** 2 for x in roots) / (m - 1)
    r2 = (1.0 + 1.0 / m) * spread
    d2 = (d_bar / k - (m + 1) * r2 / (m - 1)) / (1.0 + r2)
    if r2 == 0.0:
        nu2 = math.inf
        p_value = chi_square_sf(k * d2, k)
    else:
        nu2 = k ** (-3.0 / m) * (m - 1) * (1.0 + 1.0 / r2) ** 2
        p_value = f_sf(d2, k, nu2)
    return PooledStatisticTest(d2, k, m, d_bar, r2, k, nu2, p_value)
