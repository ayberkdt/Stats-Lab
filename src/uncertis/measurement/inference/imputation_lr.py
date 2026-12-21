"""Small-sample degrees of freedom and the likelihood-ratio ``D_3``.

Three additions to the pooled tests of
:mod:`uncertis.measurement.inference.imputation_vector`:

* :func:`reiter_df`: the small-sample denominator degrees of freedom of the
  multivariate Wald test ``D_1`` (Reiter 2007), which uses the complete-data
  degrees of freedom ``nu_com``, as it is evaluated in the R package ``mitml``
  (file ``internal-pool.R``, lines 69 to 85). :func:`multivariate_wald_d1_reiter`
  applies it to a :class:`~uncertis.measurement.MultivariateWaldTest`.
* :func:`observed_data_df` and :func:`barnard_rubin_df`: the observed-data
  degrees of freedom ``nu_obs = nu_com (nu_com + 1) / (nu_com + 3) / (1 + r)`` and
  the Barnard-Rubin combination ``1 / (1 / nu_m + 1 / nu_obs)`` of the scalar
  rules (``internal-pool.R``, lines 19 to 23), the form the book of van Buuren
  prints as Raghunathan's alternative.
* :func:`likelihood_ratio_d3`: the Meng-Rubin ``D_3`` statistic of equations
  (5.10) to (5.14) of van Buuren, from caller-supplied log-likelihood
  functions, with the two warning signals the section prints (``r_3 > 10`` and
  a negative ``D_3``).

The formulas of the R sources were read as text only and the code here is
written from the formulas. The papers of Reiter (2007), Meng and Rubin (1992)
and Raghunathan (2015) were not read; their results are used as the book and
the R files report them.

Experimental (unreleased; ADR-0211).

References:
    [REF-VAN-BUUREN-2018], [REF-MITML-0-4-5], [REF-MICE-3-20-0],
    [REF-BARNARD-RUBIN-1999]. Equations [EQ-MEAS-QC-040], [EQ-MEAS-QC-041],
    [EQ-MEAS-QC-042], [EQ-MEAS-QC-043].

"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.measurement.inference.imputation_vector import (
    MultivariateWaldTest,
    VectorPooledEstimate,
    d1_degrees_of_freedom,
    multivariate_wald_d1,
)
from uncertis.stats.inference.testing.sampling_distributions import chi_square_sf, f_sf

__all__ = [
    "LikelihoodRatioTest",
    "barnard_rubin_df",
    "likelihood_ratio_d3",
    "multivariate_wald_d1_reiter",
    "observed_data_df",
    "reiter_df",
]

_R3_WARNING_LEVEL = 10.0


@dataclass(frozen=True)
class LikelihoodRatioTest:
    """Result of the pooled likelihood-ratio test ``D_3``.

    Attributes:
        statistic: ``D_3 = d_bar / (k (1 + r_3))``; negative values are kept.
        k: Number of constraints (difference of parameter counts).
        m: Number of imputations.
        d_hat: Average likelihood-ratio statistic at the per-imputation
            estimates, equation (5.10).
        d_bar: Average likelihood-ratio statistic at the pooled estimates,
            equation (5.11).
        relative_increase: ``r_3`` of equation (5.13), set to zero when the
            raw value is negative.
        raw_relative_increase: ``r_3`` before the truncation at zero.
        df_numerator: ``k``.
        df_denominator: ``nu_3``; the large-sample ``nu_1`` of equation (5.4)
            or Reiter's value when ``complete_data_df`` was given; ``inf`` for
            ``r_3 = 0`` without ``complete_data_df``.
        p_value: ``Pr[F_{k, nu_3} > D_3]``; one for ``D_3 <= 0``.
        warnings: Messages for the two signals of the source: ``r_3 > 10`` and
            ``D_3 < 0``, and for a truncated negative ``r_3``.

    References:
        [EQ-MEAS-QC-042], [REF-VAN-BUUREN-2018, Section 5.3.3]. No
        mathematical equation is evaluated.

    """

    statistic: float
    k: int
    m: int
    d_hat: float
    d_bar: float
    relative_increase: float
    raw_relative_increase: float
    df_numerator: int
    df_denominator: float
    p_value: float
    warnings: tuple[str, ...]


@_equation("EQ-MEAS-QC-040")
def _nonnegative(value: float, name: str) -> float:
    """Return a finite nonnegative real.

    Args:
        value: Candidate.
        name: Label for messages.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not finite or is negative.

    References:
        [EQ-MEAS-QC-040]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return x


@_equation("EQ-MEAS-QC-040")
@_source("REF-MITML-0-4-5", where=None, relation="background")
@_source("REF-VAN-BUUREN-2018", where="Section 5.3.1", relation="background")
@_scientific_method(
    "uncertis.reiter_df",
    operation="measurement.inference.imputation_degrees_of_freedom",
)
def reiter_df(
    k: int, m: int, relative_increase: float, complete_data_df: float
) -> float:
    """Return Reiter's small-sample denominator degrees of freedom of ``D_1``.

    With ``t = k (m - 1)``, ``a = r t / (t - 2)``, ``nu* = nu_com (nu_com + 1)
    / (nu_com + 3)``, ``c0 = 1 / (t - 4)``, ``c1 = nu* - 2 (1 + a)`` and ``c2 =
    nu* - 4 (1 + a)``, the degrees of freedom are ``4 + 1 / z`` with ``z = 1 /
    c2 + c0 a^2 c1 / ((1 + a)^2 c2) + c0 (8 a^2 c1 / ((1 + a) c2^2) + 4 a^2 /
    ((1 + a) c2)) + c0 (4 a^2 / (c2 c1) + 16 a^2 c1 / c2^3) + c0 8 a^2 /
    c2^2``. This is the expression evaluated in ``mitml`` (``internal-pool.R``
    lines 69 to 85); the paper of Reiter (2007) was not read. For ``r = 0``
    the value is ``nu*``; as ``nu_com`` grows it tends to the large-sample
    ``nu_1`` of equation (5.4), which the tests check numerically.

    Args:
        k: Number of tested parameters, at least one.
        m: Number of imputations, at least two, with ``k (m - 1) > 4``.
        relative_increase: ``r_1``, finite and nonnegative.
        complete_data_df: ``nu_com``, the degrees of freedom of the complete
            data analysis (for example ``n`` minus the number of coefficients),
            positive; ``inf`` returns the large-sample ``nu_1``.

    Returns:
        The degrees of freedom of the ``F`` reference law.

    Raises:
        ValueError: If an argument is out of range, ``k (m - 1) <= 4`` (the
            expression has a pole at ``t = 4``), or ``complete_data_df`` is so
            small that ``c2 <= 0`` and the expression is not a degrees of
            freedom.

    References:
        [EQ-MEAS-QC-040], [REF-MITML-0-4-5], [REF-VAN-BUUREN-2018, Section
        5.3.1].

    """
    _count(k, "k", 1)
    _count(m, "m", 2)
    r = _nonnegative(relative_increase, "relative_increase")
    nu_com = float(complete_data_df)
    if math.isnan(nu_com) or nu_com <= 0.0:
        raise ValueError("complete_data_df must be positive")
    t = k * (m - 1)
    if t <= 4:
        raise ValueError("Reiter's expression needs k (m - 1) > 4")
    if math.isinf(nu_com):
        return d1_degrees_of_freedom(k, m, r)
    a = r * t / (t - 2.0)
    v_star = (nu_com + 1.0) / (nu_com + 3.0) * nu_com
    c0 = 1.0 / (t - 4.0)
    c1 = v_star - 2.0 * (1.0 + a)
    c2 = v_star - 4.0 * (1.0 + a)
    if c2 <= 0.0:
        raise ValueError("complete_data_df is too small for this relative increase")
    a2 = a * a
    z = (
        1.0 / c2
        + c0 * (a2 * c1 / ((1.0 + a) ** 2 * c2))
        + c0 * (8.0 * a2 * c1 / ((1.0 + a) * c2**2) + 4.0 * a2 / ((1.0 + a) * c2))
        + c0 * (4.0 * a2 / (c2 * c1) + 16.0 * a2 * c1 / c2**3)
        + c0 * (8.0 * a2 / c2**2)
    )
    return 4.0 + 1.0 / z


@_equation("EQ-MEAS-QC-030")
@_equation("EQ-MEAS-QC-040")
@_source("REF-MITML-0-4-5", where=None, relation="background")
@_scientific_method(
    "uncertis.multivariate_wald_d1_reiter",
    operation="measurement.inference.pooled_wald_test",
)
def multivariate_wald_d1_reiter(
    pooled: VectorPooledEstimate,
    complete_data_df: float,
    null_value: Sequence[float] | None = None,
    components: Sequence[int] | None = None,
) -> MultivariateWaldTest:
    """Test ``Q = Q_0`` with ``D_1`` and Reiter's small-sample degrees of freedom.

    The statistic, ``r_1`` and the total covariance are those of
    :func:`~uncertis.measurement.multivariate_wald_d1`; only the denominator
    degrees of freedom and the ``p``-value change, to :func:`reiter_df`.

    Args:
        pooled: Output of :func:`~uncertis.measurement.rubin_pool_vector`.
        complete_data_df: Degrees of freedom of the complete-data analysis.
        null_value: ``Q_0`` for the tested components; zeros when ``None``.
        components: Indices of the tested components (default all).

    Returns:
        The test with ``df_denominator`` from :func:`reiter_df` and the
        corresponding ``p``-value.

    Raises:
        ValueError: As :func:`~uncertis.measurement.multivariate_wald_d1` and
            :func:`reiter_df`.

    References:
        [EQ-MEAS-QC-040], [EQ-MEAS-QC-030], [REF-MITML-0-4-5].

    """
    base = multivariate_wald_d1(pooled, null_value, components)
    nu = reiter_df(base.k, base.m, base.relative_increase, complete_data_df)
    if math.isinf(nu):
        p_value = chi_square_sf(base.k * base.statistic, base.k)
    else:
        p_value = f_sf(base.statistic, base.k, nu)
    return dataclasses.replace(base, df_denominator=nu, p_value=p_value)


@_equation("EQ-MEAS-QC-041")
@_source("REF-MITML-0-4-5", where=None, relation="background")
@_source("REF-VAN-BUUREN-2018", where="Section 5.3.1", relation="background")
@_scientific_method(
    "uncertis.observed_data_df",
    operation="measurement.inference.imputation_degrees_of_freedom",
)
def observed_data_df(complete_data_df: float, relative_increase: float) -> float:
    """Return the observed-data degrees of freedom ``nu_obs``.

    ``nu_obs = (1 - lambda) (nu_com + 1) / (nu_com + 3) nu_com`` with ``lambda
    = r / (1 + r)``, that is ``nu_com (nu_com + 1) / (nu_com + 3) / (1 + r)``
    (``internal-pool.R`` line 22). Van Buuren prints this as Raghunathan's
    substitution ``nu_obs = (nu_com + 1) nu_com / (nu_com + 3) (1 + r)``; the
    division by ``1 + r`` is the reading that agrees with the R file.

    Args:
        complete_data_df: ``nu_com``, positive and finite.
        relative_increase: ``r``, finite and nonnegative.

    Returns:
        ``nu_obs``.

    Raises:
        ValueError: If ``nu_com`` is not positive and finite or ``r`` is
            negative or not finite.

    References:
        [EQ-MEAS-QC-041], [REF-MITML-0-4-5], [REF-VAN-BUUREN-2018, Section
        5.3.1].

    """
    nu_com = require_finite_real(complete_data_df, name="complete_data_df")
    if nu_com <= 0.0:
        raise ValueError("complete_data_df must be positive")
    r = _nonnegative(relative_increase, "relative_increase")
    return (nu_com + 1.0) / (nu_com + 3.0) * nu_com / (1.0 + r)


@_equation("EQ-MEAS-QC-041")
@_source("REF-BARNARD-RUBIN-1999", where=None, relation="background")
@_source("REF-MITML-0-4-5", where=None, relation="background")
@_scientific_method(
    "uncertis.barnard_rubin_df",
    operation="measurement.inference.pooled_degrees_of_freedom",
)
def barnard_rubin_df(
    m: int, relative_increase: float, complete_data_df: float | None = None
) -> float:
    """Return the Barnard-Rubin degrees of freedom of a scalar estimand.

    ``nu_m = (m - 1) (1 + 1/r)^2`` is the large-sample value and, with
    complete-data degrees of freedom, ``nu = 1 / (1 / nu_m + 1 / nu_obs)`` with
    :func:`observed_data_df` (``internal-pool.R`` lines 19 to 23). ``r = (1 +
    1/m) B / U_bar`` for a scalar. It equals the degrees of freedom of
    :func:`~uncertis.measurement.rubin_pool`.

    Args:
        m: Number of imputations, at least two.
        relative_increase: ``r``, finite and nonnegative.
        complete_data_df: ``nu_com`` or ``None`` for the large-sample value;
            ``inf`` is the same as ``None``.

    Returns:
        The degrees of freedom; ``inf`` for ``r = 0`` without a finite
        ``nu_com``, and ``nu_obs`` for ``r = 0`` with one.

    Raises:
        ValueError: If ``m`` or an argument is out of range.

    References:
        [EQ-MEAS-QC-041], [REF-MITML-0-4-5], [REF-BARNARD-RUBIN-1999].

    """
    _count(m, "m", 2)
    r = _nonnegative(relative_increase, "relative_increase")
    finite_df = complete_data_df is not None and not math.isinf(complete_data_df)
    if r == 0.0:
        if not finite_df:
            return math.inf
        return observed_data_df(float(complete_data_df or 0.0), 0.0)
    nu_m = (m - 1) * (1.0 + 1.0 / r) ** 2
    if not finite_df:
        return nu_m
    nu_obs = observed_data_df(float(complete_data_df or 0.0), r)
    return 1.0 / (1.0 / nu_m + 1.0 / nu_obs)


@_equation("EQ-MEAS-QC-042")
def _mean_vector(rows: Sequence[Sequence[float]], name: str) -> list[float]:
    """Return the componentwise mean of equally long finite vectors.

    Args:
        rows: The ``m`` estimates.
        name: Label for messages.

    Returns:
        The mean vector.

    Raises:
        ValueError: If the rows are empty, differ in length or are not finite.

    References:
        [EQ-MEAS-QC-042]. Rubin's pooled point estimate, ``Q_bar = mean Q_l``.

    """
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError(f"{name} must be nonempty vectors of one length")
    clean = [[require_finite_real(x, name=name) for x in r] for r in rows]
    return [math.fsum(r[j] for r in clean) / len(clean) for j in range(width)]


@_equation("EQ-MEAS-QC-042")
@_source("REF-MICE-3-20-0", where=None, relation="background")
@_source("REF-MITML-0-4-5", where=None, relation="background")
@_source("REF-VAN-BUUREN-2018", where="Section 5.3.3", relation="background")
@_scientific_method(
    "uncertis.likelihood_ratio_d3",
    operation="measurement.inference.pooled_likelihood_ratio_test",
)
def likelihood_ratio_d3(
    log_likelihood_full: Callable[[int, Sequence[float]], float],
    log_likelihood_null: Callable[[int, Sequence[float]], float],
    estimates_full: Sequence[Sequence[float]],
    estimates_null: Sequence[Sequence[float]],
    k: int,
    complete_data_df: float | None = None,
) -> LikelihoodRatioTest:
    """Pool the likelihood-ratio tests of ``m`` imputed data sets with ``D_3``.

    ``log_likelihood_full(l, theta)`` is the complete-data log-likelihood of
    the full model for imputed data set ``l`` (zero based) at the parameter
    ``theta``; ``log_likelihood_null`` is that of the restricted model. The
    estimates are the per-imputation maximum-likelihood estimates; their
    means ``Q_bar`` and ``Q_bar_0`` are the pooled values at which the
    likelihoods are re-evaluated. Then ``d_hat = (1/m) sum -2 (l_0(Q_0,l) -
    l(Q_l))`` (5.10), ``d_bar = (1/m) sum -2 (l_0(Q_bar_0) - l(Q_bar))`` (5.11),
    ``r_3 = (m + 1) / (k (m - 1)) (d_hat - d_bar)`` (5.13) and ``D_3 = d_bar /
    (k (1 + r_3))`` (5.12), referred to ``F`` with ``k`` and ``nu_3 = nu_1``
    degrees of freedom (5.14), or, when ``complete_data_df`` is given, with
    Reiter's value in place of ``nu_1`` (the source allows either; ``mitml``
    and ``mice`` use ``nu_1`` here). A negative raw
    ``r_3`` is set to zero (the ``positive`` option of ``mitml``, file
    ``testModels.R`` line 151).

    A ``UserWarning`` is issued, and the message kept in ``warnings``, for
    ``r_3 > 10`` and for ``D_3 < 0``, the two signals that Liu and Enders
    found for the nonsensical negative values as reported by van Buuren.

    Args:
        log_likelihood_full: Callable ``(l, theta) -> float`` for the full
            model.
        log_likelihood_null: Callable ``(l, theta_0) -> float`` for the
            restricted model.
        estimates_full: The ``m >= 2`` full-model estimates ``Q_l``.
        estimates_null: The ``m`` restricted-model estimates ``Q_0,l``.
        k: Number of constraints, the difference of the parameter counts.
        complete_data_df: Complete-data degrees of freedom for Reiter's
            ``nu_3`` (needs ``k (m - 1) > 4``), or ``None``.

    Returns:
        The statistic, its ingredients, ``nu_3`` and the ``p``-value.

    Raises:
        ValueError: If fewer than two imputations are given, the two estimate
            lists differ in length, an estimate or a log-likelihood is not
            finite, or ``k`` is not a positive integer.

    References:
        [EQ-MEAS-QC-042], [REF-VAN-BUUREN-2018, Section 5.3.3],
        [REF-MITML-0-4-5], [REF-MICE-3-20-0]. Equations (5.10) to (5.14).

    """
    _count(k, "k", 1)
    m = len(estimates_full)
    if m < 2 or len(estimates_null) != m:
        raise ValueError("need m >= 2 estimates for each model, of equal number")
    q_bar = _mean_vector(estimates_full, "estimates_full")
    q0_bar = _mean_vector(estimates_null, "estimates_null")

    def value(
        fn: Callable[[int, Sequence[float]], float], index: int, theta: Sequence[float]
    ) -> float:
        """Return one finite log-likelihood value.

        Args:
            fn: Caller's log-likelihood.
            index: Imputation index.
            theta: Parameter vector.

        Returns:
            The finite value.

        References:
            [EQ-MEAS-QC-042]. No mathematical equation is evaluated.

        """
        return require_finite_real(fn(index, tuple(theta)), name="log-likelihood")

    d_hat = (
        math.fsum(
            -2.0
            * (
                value(log_likelihood_null, i, estimates_null[i])
                - value(log_likelihood_full, i, estimates_full[i])
            )
            for i in range(m)
        )
        / m
    )
    d_bar = (
        math.fsum(
            -2.0
            * (
                value(log_likelihood_null, i, q0_bar)
                - value(log_likelihood_full, i, q_bar)
            )
            for i in range(m)
        )
        / m
    )
    raw_r3 = (m + 1.0) / (k * (m - 1.0)) * (d_hat - d_bar)
    r3 = max(raw_r3, 0.0)
    d3 = d_bar / (k * (1.0 + r3))
    notes: list[str] = []
    if raw_r3 < 0.0:
        notes.append("r_3 is negative and was set to zero")
    if r3 > _R3_WARNING_LEVEL:
        notes.append(
            f"r_3 = {r3:.4g} exceeds 10: a more than 1000 % increase in "
            "sampling variance; D_3 may be unreliable"
        )
    if d3 < 0.0:
        notes.append(f"D_3 = {d3:.4g} is negative, which is nonsensical")
    if complete_data_df is None:
        nu3 = d1_degrees_of_freedom(k, m, r3)
    else:
        nu3 = reiter_df(k, m, r3, complete_data_df)
    if d3 <= 0.0:
        p_value = 1.0
    elif math.isinf(nu3):
        p_value = chi_square_sf(k * d3, k)
    else:
        p_value = f_sf(d3, k, nu3)
    for text in notes:
        warnings.warn(text, UserWarning, stacklevel=2)
    return LikelihoodRatioTest(
        d3, k, m, d_hat, d_bar, r3, raw_r3, k, nu3, p_value, tuple(notes)
    )
