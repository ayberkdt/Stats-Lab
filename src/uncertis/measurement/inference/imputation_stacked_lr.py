"""The stacked likelihood-ratio test of multiple imputations.

Chan and Meng (arXiv:1711.08822v3) replace the pooled likelihood-ratio test
``D_3`` by a test that only needs the maximised complete-data log-likelihood
of three fits: the full model on each of the ``m`` completed data sets, the
full model on the data set made by stacking the ``m`` completed data sets, and
the null model on the stacked data set. This module implements the test the
paper recommends, their Algorithm 1 (the robust MI likelihood-ratio test
``LRT-3``, statistic written ``D_L^diamond``), with the equation numbers of
the paper:

* ``delta_L = (1/m) sum_l 2 max_psi log f(X^(l) | psi)`` and
  ``delta_hat_L = (2/m) max_psi log f(X^(1:m) | psi)`` (2.10) with the
  stacked data set of Section 3.1 and ``log f_mn(X^(1:m) | psi)`` the sum of
  the ``m`` log-likelihoods for independent rows (3.1);
* ``d_hat_L = (2/m) {max_psi log f(X^(1:m) | psi) - max_{psi in H0} log
  f(X^(1:m) | psi)}`` (2.3) and (3.2);
* the estimate of the finite-``m`` odds of missing information
  ``r_m = (m + 1) / (h (m - 1)) (delta_L - delta_hat_L)`` (2.9), with
  ``h`` the dimension of ``psi``;
* the statistic ``D = d_hat_L / (k (1 + r_m))`` (2.7), (2.11);
* the reference law ``F`` with ``k`` and ``h (m - 1) ((1 + r_m) / r_m)^2``
  degrees of freedom (2.15), the chi-square law over ``k`` when
  ``r_m = 0``, and the p-value ``1 - F(D)`` of Algorithm 1.

The paper states (Theorems 1 and 2, proofs not read) that the statistic is
non-negative and invariant to a reparametrisation of ``psi`` and that
``r_m`` is non-negative (Theorem 2(i)); those properties follow because only
maximised log-likelihood values enter. Here they are checked on the worked
model, not re-proved. The limit law of Theorem 4 and the choice of the
approximation (2.15) are the paper's results, read in its Section 2.3; the
tests measure the resulting rejection rates. The paper's second proposal
(Algorithm 2, ``LRT-2``, which estimates the odds from the parameter of
interest alone with a truncation at zero), the existing ``LRT-1`` of Meng and
Rubin, the stacked variants of the appendix for dependent data and the small
sample degrees of freedom of Barnard and Rubin are not implemented here.

What was derived here, not taken from the paper: the maximum likelihood of a
multivariate normal sample and of its common-mean restriction (a closed form
whose constrained estimate the paper states without derivation in its
Appendix A.6), the proper Bayesian imputation of wholly missing rows under the
Jeffreys prior (the paper states the draws; the Wishart scale here is derived
from the posterior), the closed form of ``delta_L - delta_hat_L`` for that
model and the odds ``r = n_mis / n_obs`` of its missing information. Each is
checked in ``tests/test_measurement_imputation_stacked_lr.py`` by an
independent route (a golden-section search of the profile likelihood, a
random-perturbation search for the maximum, seeded moments of the draws, and
and the row-by-row log-likelihood of one sample; the odds
``r = n_mis / n_obs`` is checked only by the mean of its estimate, which is
biased upward at small ``n``). The test of non-negativity,
of the agreement with ``D_3``, of the special cases and of the rejection
rates are listed with their numbers in the ADR.

Experimental (unreleased; ADR-0326).

References:
    [REF-CHAN-MENG-2021], [EQ-MEAS-QC-100], [EQ-MEAS-QC-101],
    [EQ-MEAS-QC-102], [EQ-MEAS-QC-103], [EQ-MEAS-QC-104].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import finite_entries
from uncertis.numerics.linalg import cholesky, inverse_spd, log_det_spd, matmul
from uncertis.stats.inference.testing.sampling_distributions import chi_square_sf, f_sf

__all__ = [
    "CommonMeanFit",
    "StackedLikelihoodRatioTest",
    "common_mean_dimensions",
    "fit_common_mean",
    "impute_normal_rows",
    "multivariate_normal_loglik",
    "stacked_lr_test",
    "stacked_lr_test_from_data",
]

_ROUNDING_TOLERANCE = 1e-9
_SINGULAR_TOLERANCE = 1e-12
_LARGE_DF = 1e9

Rows = Sequence[Sequence[float]]


@dataclass(frozen=True)
class StackedLikelihoodRatioTest:
    """Result of the stacked likelihood-ratio test of ``m`` imputed data sets.

    Attributes:
        statistic: ``D = d_hat_L / (k (1 + r_m))``, equation (2.7).
        k: Number of constraints (dimension of ``theta``).
        h: Dimension of ``psi``.
        m: Number of imputations.
        delta_each: ``delta_L``, twice the mean over the imputed data sets of
            the maximised log-likelihood, equation (2.10).
        delta_stacked: ``delta_hat_L``, twice the maximised stacked
            log-likelihood divided by ``m``, equation (2.10).
        d_hat: ``d_hat_L``, the likelihood-ratio statistic of the stacked data
            divided by ``m``, equation (2.3).
        odds_missing: ``r_m`` of equation (2.9), the estimated finite-``m``
            odds of missing information, set to zero when the raw value is a
            rounding-size negative number.
        fraction_missing: ``f_m = r_m / (1 + r_m)``, the finite-``m``
            corrected fraction of missing information.
        df_denominator: ``h (m - 1) / f_m^2``, equation (2.15); ``inf`` for
            ``r_m = 0``.
        p_value: ``Pr[F_{k, df} > D]``, or ``Pr[chi^2_k > k D]`` for
            ``r_m = 0`` and also when ``df`` exceeds ``1e9`` (the limit of
            ``F``, within 2e-8 relative at that point); one for ``D = 0``.
        notes: Messages about values clamped at zero for rounding.

    References:
        [EQ-MEAS-QC-100], [EQ-MEAS-QC-101]. No mathematical equation is
        evaluated.

    """

    statistic: float
    k: int
    h: int
    m: int
    delta_each: float
    delta_stacked: float
    d_hat: float
    odds_missing: float
    fraction_missing: float
    df_denominator: float
    p_value: float
    notes: tuple[str, ...]


@_equation("EQ-MEAS-QC-100")
def _nonnegative_difference(
    larger: float, smaller: float, name: str, notes: list[str]
) -> float:
    """Return ``larger - smaller``, clamping a rounding-size negative to zero.

    One threshold decides for the whole module: a negative difference whose
    size is at most ``1e-9 (1 + |larger| + |smaller|)`` is rounding and
    becomes zero with a note; a larger negative difference means that one of
    the two supplied maxima is not a maximum and is refused.

    Args:
        larger: Value that must not be below ``smaller``.
        smaller: The other value.
        name: Label for messages.
        notes: List that receives a message when a value is clamped.

    Returns:
        The difference, at least zero.

    Raises:
        ValueError: If the difference is negative beyond rounding.

    References:
        [EQ-MEAS-QC-100]. No mathematical equation is evaluated.

    """
    diff = larger - smaller
    if diff >= 0.0:
        return diff
    scale = _ROUNDING_TOLERANCE * (1.0 + abs(larger) + abs(smaller))
    if -diff <= scale:
        notes.append(f"{name} is negative by rounding ({diff:.3g}) and was set to zero")
        return 0.0
    raise ValueError(
        f"{name} is negative ({diff:.6g}) beyond rounding: the supplied "
        "log-likelihood values are not maxima of the models they name"
    )


@_equation("EQ-MEAS-QC-100")
@_equation("EQ-MEAS-QC-101")
@_source(
    "REF-CHAN-MENG-2021",
    where="arXiv:1711.08822, Section 3.1, Algorithm 1",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.stacked_lr_test",
    operation="measurement.inference.stacked_likelihood_ratio_test",
)
def stacked_lr_test(
    max_loglik_each: Sequence[float],
    max_loglik_stacked: float,
    max_loglik_null_stacked: float,
    k: int,
    h: int,
) -> StackedLikelihoodRatioTest:
    """Combine maximised log-likelihoods into the stacked MI likelihood-ratio test.

    This is Algorithm 1 of Chan and Meng. With ``l_l`` the maximum over
    ``psi`` of the log-likelihood of completed data set ``l``, ``S1`` the same
    maximum for the stacked data set and ``S0`` the maximum over the null
    for the stacked data set, ``delta_L = 2 mean(l_l)`` and ``delta_hat_L = 2
    S1 / m`` (2.10), ``d_hat_L = 2 (S1 - S0) / m`` (2.3), ``r_m = (m + 1)
    (delta_L - delta_hat_L) / (h (m - 1))`` (2.9), ``D = d_hat_L / (k (1 +
    r_m))`` (2.7) and the reference law ``F`` with ``k`` and ``h (m - 1) (1 +
    r_m)^2 / r_m^2`` degrees of freedom (2.15). The stacked log-likelihood is
    the log-likelihood of the ``m n`` stacked rows, so it is the sum of the
    ``m`` completed-data log-likelihoods only when the caller's model treats
    rows as independent (3.1).

    Args:
        max_loglik_each: The ``m >= 2`` maximised log-likelihoods of the
            completed data sets under the full model.
        max_loglik_stacked: Maximised log-likelihood of the stacked data set
            under the full model.
        max_loglik_null_stacked: Maximised log-likelihood of the stacked data
            set under the null model.
        k: Number of constraints of the null, at least one.
        h: Dimension of ``psi`` (all parameters of the full model), at least
            ``k``.

    Returns:
        The statistic, its ingredients, the degrees of freedom and the p-value.

    Raises:
        ValueError: If fewer than two imputations are given, a value is not
            finite, ``k`` or ``h`` is invalid, or a supplied maximum is
            outside its bound beyond rounding (the stacked maximum above
            the sum of the separate maxima, or the null maximum above the
            full maximum).

    References:
        [REF-CHAN-MENG-2021, arXiv:1711.08822, Section 3.1, Algorithm 1],
        [EQ-MEAS-QC-100], [EQ-MEAS-QC-101]. Equations (2.3), (2.7), (2.9), (2.10),
        (2.15) and Algorithm 1.

    """
    _count(k, "k", 1)
    _count(h, "h", k)
    m = len(max_loglik_each)
    if m < 2:
        raise ValueError("need m >= 2 completed data sets")
    each = [require_finite_real(v, name="max_loglik_each") for v in max_loglik_each]
    stacked = require_finite_real(max_loglik_stacked, name="max_loglik_stacked")
    null = require_finite_real(max_loglik_null_stacked, name="max_loglik_null_stacked")
    notes: list[str] = []
    delta_each = 2.0 * math.fsum(each) / m
    delta_stacked = 2.0 * stacked / m
    gap = _nonnegative_difference(
        delta_each, delta_stacked, "delta_L - delta_hat_L", notes
    )
    d_hat = _nonnegative_difference(stacked, null, "stacked likelihood ratio", notes)
    d_hat *= 2.0 / m
    odds = (m + 1.0) / (h * (m - 1.0)) * gap
    statistic = d_hat / (k * (1.0 + odds))
    if odds == 0.0:
        fraction = 0.0
        df = math.inf
        p_value = chi_square_sf(k * statistic, k)
    else:
        fraction = odds / (1.0 + odds)
        df = h * (m - 1.0) / (fraction * fraction)
        if df > _LARGE_DF:
            p_value = chi_square_sf(k * statistic, k)
        else:
            p_value = f_sf(statistic, k, df)
    if statistic <= 0.0:
        p_value = 1.0
    return StackedLikelihoodRatioTest(
        statistic,
        k,
        h,
        m,
        delta_each,
        delta_stacked,
        d_hat,
        odds,
        fraction,
        df,
        p_value,
        tuple(notes),
    )


@_equation("EQ-MEAS-QC-100")
@_source(
    "REF-CHAN-MENG-2021",
    where="Equations 2.3, 2.7, 2.9 to 2.11, 3.1, 3.2 and Algorithm 1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def stacked_lr_test_from_data(
    completed: Sequence[Rows],
    max_loglik_full: Callable[[Rows], float],
    max_loglik_null: Callable[[Rows], float],
    k: int,
    h: int,
) -> StackedLikelihoodRatioTest:
    """Stack the completed data sets and run the test with the caller's fits.

    The ``m`` completed data sets are stacked by concatenating their rows
    (Section 3.1), the caller's two functions return the maximised
    complete-data log-likelihood of a data set under the full and the null
    model, and :func:`stacked_lr_test` combines their values. No parameter
    value or covariance matrix is needed, as in Algorithm 1.

    Args:
        completed: ``m >= 2`` completed data sets, each a sequence of the same
            number of rows.
        max_loglik_full: ``X -> max_psi log f(X | psi)`` for a list of rows.
        max_loglik_null: ``X -> max_{psi in H0} log f(X | psi)``.
        k: Number of constraints of the null.
        h: Dimension of ``psi``.

    Returns:
        The result of :func:`stacked_lr_test`.

    Raises:
        ValueError: If fewer than two data sets are given, a data set is empty,
            or the data sets differ in their number of rows.

    References:
        [REF-CHAN-MENG-2021], [EQ-MEAS-QC-100]. Algorithm 1 and Section 3.1.

    """
    if len(completed) < 2:
        raise ValueError("need m >= 2 completed data sets")
    n = len(completed[0])
    if n < 1 or any(len(x) != n for x in completed):
        raise ValueError("completed data sets must be non-empty and of equal size")
    stacked = [row for data in completed for row in data]
    return stacked_lr_test(
        [max_loglik_full(data) for data in completed],
        max_loglik_full(stacked),
        max_loglik_null(stacked),
        k,
        h,
    )


@_equation("EQ-MEAS-QC-102")
@_source(
    "REF-CHAN-MENG-2021",
    where="Section 4.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.common_mean_dimensions",
    operation="measurement.inference.common_mean_test_dimensions",
)
def common_mean_dimensions(p: int) -> tuple[int, int]:
    """Return ``(k, h)`` of the common-mean test for ``p`` variables.

    The full model has a mean vector and a covariance matrix, ``h = p + p (p +
    1) / 2`` parameters; the null ``mu_1 = ... = mu_p`` has ``k = p - 1``
    constraints.

    Args:
        p: Number of variables, at least two.

    Returns:
        The pair ``(k, h)``.

    Raises:
        ValueError: If ``p`` is not an integer of at least two.

    References:
        [REF-CHAN-MENG-2021, Section 4.1], [EQ-MEAS-QC-102]. The count
        ``h = (p^2 + 3 p) / 2`` is printed in Section 4.1.

    """
    _count(p, "p", 2)
    return p - 1, p + p * (p + 1) // 2


@dataclass(frozen=True)
class CommonMeanFit:
    """Maximum-likelihood fits of a normal sample, full and common-mean.

    Attributes:
        n: Number of rows.
        p: Number of variables.
        mean: Full-model mean vector.
        covariance: Full-model covariance matrix (divisor ``n``).
        loglik: Maximised full-model log-likelihood.
        null_mean: The common value ``c`` of the restricted mean.
        null_covariance: Restricted-model covariance matrix.
        null_loglik: Maximised restricted-model log-likelihood.
        lr_statistic: ``2 (loglik - null_loglik) = n log(1 + q)``.

    References:
        [EQ-MEAS-QC-102]. No mathematical equation is evaluated.

    """

    n: int
    p: int
    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    loglik: float
    null_mean: float
    null_covariance: tuple[tuple[float, ...], ...]
    null_loglik: float
    lr_statistic: float


@_equation("EQ-MEAS-QC-102")
def _as_rows(rows: Rows, name: str) -> list[list[float]]:
    """Return rows as lists of finite floats of one common width.

    Args:
        rows: Candidate data matrix.
        name: Label for messages.

    Returns:
        A list of lists of floats.

    Raises:
        ValueError: If there are no rows, a row is empty, widths differ or a
            value is not finite.

    References:
        [EQ-MEAS-QC-102]. No mathematical equation is evaluated.

    """
    out = [[require_finite_real(v, name=name) for v in row] for row in rows]
    if not out or not out[0] or any(len(r) != len(out[0]) for r in out):
        raise ValueError(f"{name} must be a non-empty rectangular array")
    return out


@_equation("EQ-MEAS-QC-102")
def _mean_and_scatter(
    data: list[list[float]],
) -> tuple[list[float], tuple[tuple[float, ...], ...]]:
    """Return the column means and the covariance matrix with divisor ``n``.

    Args:
        data: Rectangular data matrix.

    Returns:
        The mean vector and ``(1/n) sum (x - mean)(x - mean)'``.

    References:
        [EQ-MEAS-QC-102]. The maximum-likelihood estimates of a normal
        sample.

    """
    n = len(data)
    p = len(data[0])
    mean = [math.fsum(row[j] for row in data) / n for j in range(p)]
    cov = tuple(
        tuple(
            math.fsum((row[i] - mean[i]) * (row[j] - mean[j]) for row in data) / n
            for j in range(p)
        )
        for i in range(p)
    )
    return mean, cov


@_equation("EQ-MEAS-QC-102")
def _exponent_of_largest(data: list[list[float]]) -> int:
    """Return the binary exponent of the largest absolute entry, or 0 if all are 0.

    Args:
        data: Rectangular data matrix of finite values.

    Returns:
        ``e`` with ``2**(e-1) <= max |v| < 2**e``; ``0`` for an all-zero matrix.

    References:
        [EQ-MEAS-QC-102]. No mathematical equation is evaluated.

    """
    largest = max(abs(v) for row in data for v in row)
    return math.frexp(largest)[1] if largest > 0.0 else 0


@_equation("EQ-MEAS-QC-102")
def _shifted_mean_and_scatter(
    data: list[list[float]],
) -> tuple[list[float], list[float], tuple[tuple[float, ...], ...]]:
    """Return a column shift, the column means about it and the covariance.

    The first row is subtracted from every row, so that the means about it
    and the covariance are formed from small numbers when the columns sit
    far from zero; the mean of column ``j`` is ``shift[j] + offset[j]``,
    kept in two parts so that differences of means stay exact.

    Args:
        data: Rectangular data matrix.

    Returns:
        ``(shift, offset, cov)`` with ``cov`` the matrix
        ``(1/n) sum (x - mean)(x - mean)'``.

    References:
        [EQ-MEAS-QC-102]. The maximum-likelihood estimates of a normal
        sample.

    """
    n = len(data)
    p = len(data[0])
    shift = list(data[0])
    centred = [[row[j] - shift[j] for j in range(p)] for row in data]
    offset = [math.fsum(row[j] for row in centred) / n for j in range(p)]
    cov = tuple(
        tuple(
            math.fsum(
                (row[i] - offset[i]) * (row[j] - offset[j]) for row in centred
            )
            / n
            for j in range(p)
        )
        for i in range(p)
    )
    return shift, offset, cov


@_equation("EQ-MEAS-QC-102")
def _unscaled(value: float, exponent: int, name: str) -> float:
    """Return ``value * 2**exponent`` or refuse if it overflows.

    Args:
        value: Number in the scaled unit.
        exponent: Binary exponent of the unit.
        name: Label for the message.

    Returns:
        The number in the unit of the data.

    Raises:
        ValueError: If the product is not a finite double.

    References:
        [EQ-MEAS-QC-102]. No mathematical equation is evaluated.

    """
    try:
        return math.ldexp(value, exponent)
    except OverflowError:
        raise ValueError(
            f"{name} is not a finite double in the unit of the data"
        ) from None


@_equation("EQ-MEAS-QC-102")
def _normal_max_loglik(n: int, p: int, log_det: float) -> float:
    """Return ``-n/2 (p log(2 pi) + log|S| + p)``, the maximised normal fit.

    Args:
        n: Number of rows.
        p: Number of variables.
        log_det: ``log |S|`` of the covariance matrix at the optimum.

    Returns:
        The log-likelihood at ``mu`` and ``Sigma = S`` with ``S`` the
        maximum-likelihood covariance.

    References:
        [EQ-MEAS-QC-102]. Derived here.

    """
    return -0.5 * n * (p * math.log(2.0 * math.pi) + log_det + p)


@_equation("EQ-MEAS-QC-102")
def _require_well_conditioned(cov: tuple[tuple[float, ...], ...], name: str) -> None:
    """Refuse a covariance matrix that is singular to working precision.

    One threshold serves the whole module: the matrix is scaled to its
    correlation form ``R = D^(-1/2) S D^(-1/2)``, and it is refused when a
    diagonal entry of ``S`` is not positive or when the smallest squared
    pivot of the Cholesky factor of ``R`` is at most ``1e-12``. The decision
    does not depend on the scale of the columns or on the divisor of ``S``.

    Args:
        cov: Symmetric covariance or scatter matrix.
        name: Label for messages.

    Raises:
        ValueError: If the matrix is not positive definite or its smallest
            squared correlation pivot is at most ``1e-12``.

    References:
        [EQ-MEAS-QC-102]. No mathematical equation is evaluated.

    """
    p = len(cov)
    if any(cov[i][i] <= 0.0 for i in range(p)):
        raise ValueError(f"{name} has a non-positive variance")
    corr = tuple(
        tuple(cov[i][j] / math.sqrt(cov[i][i] * cov[j][j]) for j in range(p))
        for i in range(p)
    )
    try:
        lower = cholesky(corr)
    except ValueError as exc:
        raise ValueError(f"{name} is not positive definite") from exc
    if min(lower[i][i] ** 2 for i in range(p)) <= _SINGULAR_TOLERANCE:
        raise ValueError(
            f"{name} is singular: a squared correlation pivot is at most "
            f"{_SINGULAR_TOLERANCE:g}"
        )


@_equation("EQ-MEAS-QC-102")
@_scientific_method(
    "uncertis.fit_common_mean", operation="measurement.inference.common_mean_fit"
)
def fit_common_mean(rows: Rows) -> CommonMeanFit:
    """Fit a multivariate normal sample, with and without a common mean.

    The full fit has ``mu = x_bar`` and ``Sigma = S`` (divisor ``n``) with
    maximised log-likelihood ``-(n/2) (p log 2 pi + log|S| + p)``. Under
    ``mu = c 1`` the profile over ``Sigma`` gives ``Sigma(c) = S + (x_bar - c
    1)(x_bar - c 1)'`` and ``log|Sigma(c)| = log|S| + log(1 + (x_bar - c
    1)' S^-1 (x_bar - c 1))``, minimised at ``c = 1'S^-1 x_bar / 1'S^-1 1``
    (derived here; the same restricted estimates are printed in Appendix A.6
    of Chan and Meng). The likelihood-ratio statistic is ``n log(1 + q)``
    with ``q`` the minimum of the quadratic form. The data are divided by one
    exact power of two and the moments are formed about the first row, so
    the fit does not depend on the unit or the origin of the data wherever
    the results are finite doubles.

    Args:
        rows: At least ``p + 1`` rows of ``p >= 2`` finite values with a
            positive-definite sample covariance.

    Returns:
        Both fits and the likelihood-ratio statistic.

    Raises:
        ValueError: If the data are not rectangular, have fewer than two
            columns or no more rows than columns, or the sample covariance
            is singular: not positive definite, or with a smallest squared
            correlation pivot of at most ``1e-12`` (the one threshold of the
            module, shared with :func:`impute_normal_rows`); or a covariance
            is not a finite double in the unit of the data.

    References:
        [EQ-MEAS-QC-102]. Derived here and checked in the tests by a search
        over ``c`` and by a perturbation search.

    """
    data = _as_rows(rows, "rows")
    n, p = len(data), len(data[0])
    if p < 2 or n <= p:
        raise ValueError("need p >= 2 columns and more rows than columns")
    exponent = _exponent_of_largest(data)
    scaled = [[math.ldexp(v, -exponent) for v in row] for row in data]
    shift, offset, cov = _shifted_mean_and_scatter(scaled)
    _require_well_conditioned(cov, "sample covariance")
    precision = inverse_spd(cov)
    ones_p = [sum(precision[i][j] for j in range(p)) for i in range(p)]
    denominator = math.fsum(ones_p)
    diff = [
        math.fsum(
            ones_p[j] * ((shift[i] - shift[j]) + (offset[i] - offset[j]))
            for j in range(p)
        )
        / denominator
        for i in range(p)
    ]
    c = (shift[0] + offset[0]) - diff[0]
    q = math.fsum(
        diff[i] * precision[i][j] * diff[j] for i in range(p) for j in range(p)
    )
    null_cov = tuple(
        tuple(cov[i][j] + diff[i] * diff[j] for j in range(p)) for i in range(p)
    )
    log_det = log_det_spd(cov) + 2.0 * p * exponent * math.log(2.0)
    loglik = _normal_max_loglik(n, p, log_det)
    null_loglik = _normal_max_loglik(n, p, log_det + math.log1p(q))
    twice = 2 * exponent
    return CommonMeanFit(
        n,
        p,
        tuple(math.ldexp(shift[j] + offset[j], exponent) for j in range(p)),
        tuple(
            tuple(_unscaled(v, twice, "the sample covariance") for v in row)
            for row in cov
        ),
        loglik,
        math.ldexp(c, exponent),
        tuple(
            tuple(_unscaled(v, twice, "the restricted covariance") for v in row)
            for row in null_cov
        ),
        null_loglik,
        n * math.log1p(q),
    )


@_equation("EQ-MEAS-QC-102")
@_scientific_method(
    "uncertis.multivariate_normal_loglik",
    operation="measurement.inference.normal_loglikelihood",
)
def multivariate_normal_loglik(
    rows: Rows, mean: Sequence[float], covariance: Sequence[Sequence[float]]
) -> float:
    """Return the log-likelihood of independent rows from ``N(mean, covariance)``.

    Args:
        rows: Rectangular data, one observation per row.
        mean: Mean vector of matching width.
        covariance: Positive-definite covariance matrix.

    Returns:
        ``-(1/2) sum_i {p log 2 pi + log|Sigma| + (x_i - mu)' Sigma^-1 (x_i -
        mu)}``.

    Raises:
        ValueError: If shapes disagree or the covariance is not positive
            definite.

    References:
        [EQ-MEAS-QC-102]. The multivariate normal density (classical, not
        read in this run), checked in the tests against the row-by-row sum.

    """
    data = _as_rows(rows, "rows")
    p = len(data[0])
    mu = [require_finite_real(v, name="mean") for v in mean]
    cov = tuple(tuple(float(v) for v in row) for row in covariance)
    finite_entries(cov, "covariance")
    if len(mu) != p or len(cov) != p or any(len(r) != p for r in cov):
        raise ValueError("mean and covariance must match the width of the rows")
    precision = inverse_spd(cov)
    log_det = log_det_spd(cov)
    total = 0.0
    parts: list[float] = []
    for row in data:
        d = [row[i] - mu[i] for i in range(p)]
        parts.append(
            math.fsum(d[i] * precision[i][j] * d[j] for i in range(p) for j in range(p))
        )
    total = math.fsum(parts)
    n = len(data)
    return -0.5 * (n * (p * math.log(2.0 * math.pi) + log_det) + total)


@_equation("EQ-MEAS-QC-103")
def _wishart_precision(
    scale: tuple[tuple[float, ...], ...], df: int, gen: random.Random
) -> tuple[tuple[float, ...], ...]:
    """Draw ``W ~ Wishart_p(df, scale)`` by the Bartlett decomposition.

    Args:
        scale: Positive-definite scale matrix, so that ``E W = df scale``.
        df: Degrees of freedom, at least ``p``.
        gen: Random generator.

    Returns:
        ``L Z Z' L'`` with ``L L' = scale``, ``Z`` lower triangular, ``Z_ii =
        sqrt(chi^2_{df - i})`` (``i`` from zero) and standard normal entries
        below the diagonal.

    References:
        [EQ-MEAS-QC-103]. The Bartlett decomposition (classical, not read in
        this run), checked in the tests by the first and second moments of
        the draws.

    """
    p = len(scale)
    lower = cholesky(scale)
    z = [[0.0] * p for _ in range(p)]
    for i in range(p):
        z[i][i] = math.sqrt(2.0 * gen.gammavariate((df - i) / 2.0, 1.0))
        for j in range(i):
            z[i][j] = gen.gauss(0.0, 1.0)
    zt = tuple(tuple(r) for r in z)
    factor = matmul(lower, zt)
    return matmul(factor, tuple(zip(*factor, strict=True)))


@_equation("EQ-MEAS-QC-103")
@_source(
    "REF-CHAN-MENG-2021",
    where="Appendix A.6",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.impute_normal_rows",
    operation="measurement.inference.multivariate_normal_imputation",
)
def impute_normal_rows(
    observed: Rows, n_missing: int, m: int, seed: int
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Draw ``m`` proper imputations of wholly missing rows of a normal sample.

    The model is ``x_i ~ N_p(mu, Sigma)`` with the prior ``|Sigma|^
    -(p+1)/2``, which the paper calls the multivariate Jeffreys prior.
    With ``A = sum (x_i - x_bar)(x_i - x_bar)'`` of the ``n_o``
    observed rows, the posterior is ``Sigma^-1 ~ Wishart_p(n_o - 1, A^-1)``
    (so ``Sigma`` is inverse Wishart with mean ``A / (n_o - p - 2)``) and
    ``mu | Sigma ~ N_p(x_bar, Sigma / n_o)`` (derived here). For each draw the
    ``n_missing`` rows are ``N_p(mu, Sigma)`` draws given those parameters,
    which is a draw from the posterior predictive law and so a proper
    imputation. The completed data set lists the observed rows first.

    Args:
        observed: ``n_o >= p + 1`` observed rows of ``p >= 1`` values with a
            positive-definite scatter matrix.
        n_missing: Number of wholly missing rows, at least one.
        m: Number of imputations, at least two.
        seed: Non-negative integer seed.

    Returns:
        ``m`` completed data sets of ``n_o + n_missing`` rows each.

    Raises:
        ValueError: If a count is invalid or the covariance of the observed
            rows is singular by the threshold of
            :func:`fit_common_mean` (smallest squared correlation pivot at
            most ``1e-12``).

    References:
        [REF-CHAN-MENG-2021, Appendix A.6], [EQ-MEAS-QC-103]. The paper
        prints the three steps (a Wishart draw, a normal draw of the mean and
        normal draws of the rows). PDF page 34 prints the Wishart law with
        ``n_obs - 1`` degrees of freedom and "scale matrix S_obs", with
        ``S_obs`` the sample covariance; read literally under ``E W = df *
        scale`` that is not the posterior, so the scale ``A^-1`` derived here
        is used instead.

    """
    data = _as_rows(observed, "observed")
    n_obs, p = len(data), len(data[0])
    _count(n_missing, "n_missing", 1)
    _count(m, "m", 2)
    if n_obs < p + 1:
        raise ValueError("need at least p + 1 observed rows")
    mean, cov = _mean_and_scatter(data)
    _require_well_conditioned(cov, "observed-row covariance")
    scatter = tuple(tuple(n_obs * v for v in row) for row in cov)
    scale = inverse_spd(scatter)
    stream = RandomStream(seed)
    out: list[tuple[tuple[float, ...], ...]] = []
    for ell in range(m):
        gen = stream.child("imputation", ell).generator()
        sigma = inverse_spd(_wishart_precision(scale, n_obs - 1, gen))
        root = cholesky(sigma)
        z = [gen.gauss(0.0, 1.0) for _ in range(p)]
        mu = [
            mean[i]
            + math.fsum(root[i][j] * z[j] for j in range(i + 1)) / math.sqrt(n_obs)
            for i in range(p)
        ]
        rows: list[tuple[float, ...]] = [tuple(r) for r in data]
        for _ in range(n_missing):
            e = [gen.gauss(0.0, 1.0) for _ in range(p)]
            rows.append(
                tuple(
                    mu[i] + math.fsum(root[i][j] * e[j] for j in range(i + 1))
                    for i in range(p)
                )
            )
        out.append(tuple(rows))
    return tuple(out)
