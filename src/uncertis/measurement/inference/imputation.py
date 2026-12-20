"""Rubin's rules for combining multiple imputations.

When missing values are imputed ``m`` times, each completed data set gives an
estimate ``Q_l`` of a scalar quantity and its sampling variance ``U_l``.
Rubin's rules combine them: the pooled estimate is the mean of the ``Q_l``,
the total variance adds the within-imputation variance ``U`` and the
between-imputation variance ``B`` inflated by ``1 + 1/m``, and the reference
distribution is a Student t with the degrees of freedom of Rubin (1987) or,
when the complete-data degrees of freedom are known, the small-sample
correction of Barnard and Rubin (1999) [EQ-MEAS-QC-010].

The rules combine the uncertainty caused by the imputation; they do not make
the imputation model right. Whether the missingness is ignorable (MCAR or
MAR) or not (MNAR) is an assumption about the mechanism that the data cannot
settle.

References:
    [REF-RUBIN-1987], [REF-BARNARD-RUBIN-1999]. Equation [EQ-MEAS-QC-010].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real

__all__ = ["PooledEstimate", "rubin_pool"]


@dataclass(frozen=True)
class PooledEstimate:
    """Result of Rubin's rules for a scalar estimand.

    Attributes:
        m: Number of imputations.
        estimate: Pooled point estimate ``Q_bar``.
        within: Mean within-imputation variance ``U_bar``.
        between: Between-imputation variance ``B`` (divisor ``m - 1``).
        total: Total variance ``T = U_bar + (1 + 1/m) B``.
        relative_increase: ``r = (1 + 1/m) B / U_bar``.
        missing_information: ``gamma = (1 + 1/m) B / T``, the fraction of
            information about the estimand lost to missing data.
        df_rubin: Degrees of freedom ``(m - 1) / gamma^2`` of Rubin (1987);
            infinite when ``B = 0``.
        df_adjusted: Barnard-Rubin degrees of freedom, or ``None`` when no
            complete-data degrees of freedom were given.

    References:
        [EQ-MEAS-QC-010]. No mathematical equation is evaluated.

    """

    m: int
    estimate: float
    within: float
    between: float
    total: float
    relative_increase: float
    missing_information: float
    df_rubin: float
    df_adjusted: float | None

    @property
    @_equation("EQ-MEAS-QC-010")
    def standard_error(self) -> float:
        """Return ``sqrt(T)``.

        References:
            [EQ-MEAS-QC-010]. Evaluates ``sqrt(T)``.

        """
        return math.sqrt(self.total)


@_equation("EQ-MEAS-QC-010")
@_scientific_method(
    "uncertis.rubin_pool", operation="measurement.inference.multiple_imputation_pooling"
)
def rubin_pool(
    estimates: Sequence[float],
    variances: Sequence[float],
    *,
    complete_data_df: float | None = None,
) -> PooledEstimate:
    """Combine ``m`` imputed-data estimates with Rubin's rules.

    ``Q_bar = mean(Q_l)``, ``U_bar = mean(U_l)``, ``B = var(Q_l)`` with
    divisor ``m - 1``, ``T = U_bar + (1 + 1/m) B``, ``gamma = (1 + 1/m) B / T``
    and ``nu_old = (m - 1) / gamma^2``. With complete-data degrees of freedom
    ``nu_com``: ``nu_obs = (nu_com + 1) / (nu_com + 3) nu_com (1 - gamma)``
    and ``nu = 1 / (1 / nu_old + 1 / nu_obs)``.

    Args:
        estimates: The ``m >= 2`` estimates ``Q_l``.
        variances: Their sampling variances ``U_l`` (nonnegative).
        complete_data_df: Degrees of freedom of the complete-data analysis,
            for example ``n - 1`` for a mean; ``None`` skips the
            Barnard-Rubin adjustment.

    Returns:
        The pooled estimate, total variance and degrees of freedom.

    Raises:
        ValueError: If fewer than two imputations are given, lengths differ,
            a value is not finite, a variance is negative, the total
            variance is zero, or ``complete_data_df`` is not positive.

    References:
        [EQ-MEAS-QC-010].

    """
    if len(estimates) != len(variances):
        raise ValueError("estimates and variances must have the same length")
    m = len(estimates)
    if m < 2:
        raise ValueError("at least two imputations are needed")
    q = [require_finite_real(v, name="estimate") for v in estimates]
    u = [require_finite_real(v, name="variance") for v in variances]
    if any(v < 0.0 for v in u):
        raise ValueError("variances must be nonnegative")
    q_bar = math.fsum(q) / m
    u_bar = math.fsum(u) / m
    b = math.fsum((v - q_bar) ** 2 for v in q) / (m - 1)
    total = u_bar + (1.0 + 1.0 / m) * b
    if total <= 0.0:
        raise ValueError("the total variance is zero")
    inflated = (1.0 + 1.0 / m) * b
    gamma = inflated / total
    r = inflated / u_bar if u_bar > 0.0 else math.inf
    nu_old = math.inf if gamma == 0.0 else (m - 1) / gamma**2
    nu_adj: float | None = None
    if complete_data_df is not None:
        nu_com = require_finite_real(complete_data_df, name="complete_data_df")
        if nu_com <= 0.0:
            raise ValueError("complete_data_df must be positive")
        nu_obs = (nu_com + 1.0) / (nu_com + 3.0) * nu_com * (1.0 - gamma)
        if nu_obs <= 0.0:
            nu_adj = 0.0
        elif math.isinf(nu_old):
            nu_adj = nu_obs
        else:
            nu_adj = 1.0 / (1.0 / nu_old + 1.0 / nu_obs)
    return PooledEstimate(m, q_bar, u_bar, b, total, r, gamma, nu_old, nu_adj)
