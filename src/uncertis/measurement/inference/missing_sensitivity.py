"""Sensitivity of a mean to missing-not-at-random values (delta adjustment).

Whether values are missing at random (MAR) or not (MNAR) cannot be decided
from the observed data. A standard way to show how much the answer depends
on that assumption is the pattern-mixture *delta adjustment*: impute the
missing values under MAR, then shift every imputed value by ``delta`` (the
assumed average difference between a missing and an otherwise similar
observed value), re-estimate the mean in each completed data set and pool
with Rubin's rules [EQ-MEAS-QC-010, EQ-MEAS-QC-013]. Plotting the pooled
mean and interval against ``delta`` shows the range of assumptions under
which a conclusion stands. The *tipping-point* ``delta`` is the smallest
shift (searched outward from zero) at which a declared conclusion changes
[EQ-MEAS-QC-014]; the analyst then judges whether such a shift is
plausible for the measurement process.

The imputations are supplied by the caller (for example from
:func:`normal_imputations` or from any other model) and held fixed while
``delta`` varies, so the curve in ``delta`` is smooth and the pooled mean
moves by exactly ``delta k / n`` for ``k`` missing values out of ``n``.

Assumptions:
    The imputations come from a model of the missing values given the
    observed ones; they are the MAR reference at ``delta = 0``. The same
    ``delta`` applies to every missing value; a different shift per
    pattern is a different analysis. Declared conclusions are one- or
    two-sided Wald statements about the mean with a Student ``t`` reference.

Common pitfalls:
    - A tipping point far from zero does not show that the data are MAR; it
      shows that the conclusion survives a shift of that size.
    - Imputations redrawn for each ``delta`` add Monte Carlo noise that can
      hide or fake a crossing; hold them fixed.
    - ``delta`` is in the unit of the measurand, not in standard deviations.

References:
    [REF-RUBIN-1987], [REF-LITTLE-RUBIN-2019], [EQ-MEAS-QC-010],
    [EQ-MEAS-QC-013], [EQ-MEAS-QC-014].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real
from uncertis.measurement.inference.imputation import PooledEstimate, rubin_pool
from uncertis.stats.distributions import Normal, StudentT

__all__ = [
    "DeltaResult",
    "MeanConclusion",
    "TippingPoint",
    "delta_adjusted_estimate",
    "delta_analysis",
    "delta_sensitivity",
    "normal_imputations",
    "tipping_point",
]

_DIRECTIONS = ("greater", "less", "two-sided")


@dataclass(frozen=True)
class MeanConclusion:
    """A declared conclusion about a mean.

    Args:
        null_value: Reference value ``mu_0``.
        alpha: Significance level in ``(0, 1)``.
        direction: ``greater`` (claim ``mu > mu_0``, lower one-sided
            bound above ``mu_0``), ``less`` (claim ``mu < mu_0``) or
            ``two-sided`` (the two-sided interval excludes ``mu_0``).

    Raises:
        ValueError: If ``alpha`` is outside ``(0, 1)`` or the direction is
            unknown.

    References:
        [EQ-MEAS-QC-014]. No mathematical equation is evaluated.

    """

    null_value: float
    alpha: float = 0.05
    direction: str = "greater"

    @_equation("EQ-MEAS-QC-014")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-QC-014]. No mathematical equation is evaluated.

        """
        require_finite_real(self.null_value, name="null_value")
        if not 0.0 < require_finite_real(self.alpha, name="alpha") < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"direction must be one of {_DIRECTIONS}")

    @_equation("EQ-MEAS-QC-014")
    def critical_value(self, df: float) -> float:
        """Return the Student ``t`` critical value for the declared test.

        Args:
            df: Degrees of freedom, positive; ``inf`` gives the normal
                quantile.

        Returns:
            The ``1 - alpha`` (one-sided) or ``1 - alpha/2`` (two-sided)
            quantile.

        References:
            [EQ-MEAS-QC-014].

        """
        p = 1.0 - (self.alpha / 2.0 if self.direction == "two-sided" else self.alpha)
        if math.isinf(df):
            return Normal(0.0, 1.0).quantile(p)
        return StudentT(df).quantile(p)

    @_equation("EQ-MEAS-QC-014")
    def margin(self, estimate: float, se: float, df: float) -> float:
        """Return how far the conclusion is from changing.

        Args:
            estimate: Pooled mean.
            se: Pooled standard error.
            df: Degrees of freedom.

        Returns:
            ``(est - mu_0) - t se`` for ``greater``, ``(mu_0 - est) - t se``
            for ``less`` and ``|est - mu_0| - t se`` for ``two-sided``; the
            conclusion holds when it is positive.

        References:
            [EQ-MEAS-QC-014].

        """
        diff = estimate - self.null_value
        if self.direction == "less":
            diff = -diff
        elif self.direction == "two-sided":
            diff = abs(diff)
        return diff - self.critical_value(df) * se


@dataclass(frozen=True)
class DeltaResult:
    """Pooled analysis at one ``delta``.

    Attributes:
        delta: The shift applied to every imputed value.
        pooled: Rubin pooling of the completed-data means.
        df: Degrees of freedom used (Barnard-Rubin when the complete-data
            degrees of freedom are known, otherwise Rubin's).
        critical: Critical value used.
        lower: Estimate minus ``critical`` times the standard error
            (``two-sided`` and ``greater`` use it as the interval end).
        upper: Estimate plus ``critical`` times the standard error.
        margin: The conclusion margin; positive when the conclusion holds.
        concludes: Whether the declared conclusion holds.

    References:
        [EQ-MEAS-QC-013], [EQ-MEAS-QC-014].

    """

    delta: float
    pooled: PooledEstimate
    df: float
    critical: float
    lower: float
    upper: float
    margin: float
    concludes: bool


@_equation("EQ-MEAS-QC-013")
def _checked_data(
    observed: Sequence[float], imputations: Sequence[Sequence[float]]
) -> tuple[list[float], list[list[float]]]:
    """Validate observed values and equal-length imputations.

    Args:
        observed: Observed values, at least two.
        imputations: At least two imputation vectors of one common positive
            length ``k``.

    Returns:
        The observed values and the imputations as float lists.

    Raises:
        ValueError: If a count or length is invalid or a value not finite.

    References:
        [EQ-MEAS-QC-013]. No mathematical equation is evaluated.

    """
    obs = [require_finite_real(v, name="observed") for v in observed]
    if len(obs) < 2:
        raise ValueError("at least two observed values are needed")
    imps = [[require_finite_real(v, name="imputed") for v in m] for m in imputations]
    if len(imps) < 2:
        raise ValueError("at least two imputations are needed")
    k = len(imps[0])
    if k < 1 or any(len(m) != k for m in imps):
        raise ValueError("imputations must share one positive length")
    return obs, imps


@_equation("EQ-MEAS-QC-010")
@_equation("EQ-MEAS-QC-013")
@_scientific_method(
    "uncertis.delta_adjusted_estimate",
    operation="measurement.inference.delta_adjusted_pooling",
)
def delta_adjusted_estimate(
    observed: Sequence[float],
    imputations: Sequence[Sequence[float]],
    delta: float,
    *,
    use_complete_data_df: bool = True,
) -> PooledEstimate:
    """Pool the mean of completed data with the imputed values shifted.

    For imputation ``l`` the completed data are the observed values and
    ``imputation_l + delta``; its estimate is the sample mean ``Q_l`` and
    its variance ``U_l = s_l^2 / n``. The pair lists go to
    :func:`uncertis.measurement.inference.imputation.rubin_pool`.

    Args:
        observed: Observed values.
        imputations: ``m >= 2`` vectors of ``k`` imputed values each.
        delta: Shift added to every imputed value (the unit of the data).
        use_complete_data_df: Pass ``n - 1`` as the complete-data degrees of
            freedom to obtain the Barnard-Rubin degrees of freedom.

    Returns:
        The pooled estimate.

    Raises:
        ValueError: If the data are invalid or the total variance is zero.

    References:
        [EQ-MEAS-QC-013], [EQ-MEAS-QC-010].

    """
    obs, imps = _checked_data(observed, imputations)
    shift = require_finite_real(delta, name="delta")
    n = len(obs) + len(imps[0])
    estimates: list[float] = []
    variances: list[float] = []
    for imp in imps:
        full = obs + [v + shift for v in imp]
        mean = math.fsum(full) / n
        ss = math.fsum((v - mean) ** 2 for v in full)
        estimates.append(mean)
        variances.append(ss / (n - 1) / n)
    return rubin_pool(
        estimates, variances, complete_data_df=(n - 1) if use_complete_data_df else None
    )


@_equation("EQ-MEAS-QC-014")
def _result(
    pooled: PooledEstimate, delta: float, conclusion: MeanConclusion
) -> DeltaResult:
    """Build the :class:`DeltaResult` of a pooled estimate.

    Args:
        pooled: Pooled estimate.
        delta: The shift used.
        conclusion: The declared conclusion.

    Returns:
        The result.

    Raises:
        ValueError: If the degrees of freedom are not positive.

    References:
        [EQ-MEAS-QC-014].

    """
    df = pooled.df_adjusted if pooled.df_adjusted is not None else pooled.df_rubin
    if df <= 0.0:
        raise ValueError("the pooled degrees of freedom are not positive")
    se = pooled.standard_error
    crit = conclusion.critical_value(df)
    margin = conclusion.margin(pooled.estimate, se, df)
    return DeltaResult(
        delta,
        pooled,
        df,
        crit,
        pooled.estimate - crit * se,
        pooled.estimate + crit * se,
        margin,
        margin > 0.0,
    )


@_equation("EQ-MEAS-QC-013")
@_equation("EQ-MEAS-QC-014")
@_scientific_method(
    "uncertis.delta_analysis",
    operation="measurement.inference.missing_data_sensitivity",
)
def delta_analysis(
    observed: Sequence[float],
    imputations: Sequence[Sequence[float]],
    delta: float,
    conclusion: MeanConclusion,
) -> DeltaResult:
    """Pool at one ``delta`` and evaluate the declared conclusion.

    Args:
        observed: Observed values.
        imputations: ``m >= 2`` vectors of ``k`` imputed values.
        delta: The shift.
        conclusion: The declared conclusion.

    Returns:
        The pooled estimate, interval and decision.

    Raises:
        ValueError: As :func:`delta_adjusted_estimate`.

    References:
        [EQ-MEAS-QC-013], [EQ-MEAS-QC-014].

    """
    pooled = delta_adjusted_estimate(observed, imputations, delta)
    return _result(pooled, float(delta), conclusion)


@_equation("EQ-MEAS-QC-013")
@_equation("EQ-MEAS-QC-014")
@_scientific_method(
    "uncertis.delta_sensitivity",
    operation="measurement.inference.missing_data_sensitivity",
)
def delta_sensitivity(
    observed: Sequence[float],
    imputations: Sequence[Sequence[float]],
    deltas: Sequence[float],
    conclusion: MeanConclusion,
) -> tuple[DeltaResult, ...]:
    """Evaluate the analysis over a grid of ``delta`` values.

    Args:
        observed: Observed values.
        imputations: ``m >= 2`` vectors of ``k`` imputed values.
        deltas: Shifts to evaluate, in the given order.
        conclusion: The declared conclusion.

    Returns:
        One :class:`DeltaResult` per shift.

    Raises:
        ValueError: If ``deltas`` is empty or an analysis is invalid.

    References:
        [EQ-MEAS-QC-013], [EQ-MEAS-QC-014].

    """
    if len(deltas) == 0:
        raise ValueError("deltas must not be empty")
    return tuple(delta_analysis(observed, imputations, d, conclusion) for d in deltas)


@dataclass(frozen=True)
class TippingPoint:
    """Result of the search for the ``delta`` at which a conclusion changes.

    Attributes:
        found: Whether a change was bracketed within the search range.
        delta: The tipping ``delta`` (``None`` when not found).
        direction: ``+1`` or ``-1``, the side of zero that was searched.
        concludes_at_zero: Whether the conclusion holds under MAR
            (``delta = 0``).
        margin_at_zero: Margin at ``delta = 0``.
        margin_at_tipping: Margin at ``delta`` (near zero when found).
        estimate_at_tipping: Pooled mean at ``delta``.
        searched_to: Largest ``|delta|`` examined.

    References:
        [EQ-MEAS-QC-014].

    """

    found: bool
    delta: float | None
    direction: int
    concludes_at_zero: bool
    margin_at_zero: float
    margin_at_tipping: float | None
    estimate_at_tipping: float | None
    searched_to: float


@_equation("EQ-MEAS-QC-014")
def _scale(observed: Sequence[float]) -> float:
    """Return a positive scale of the observed values.

    Args:
        observed: Observed values.

    Returns:
        Their sample standard deviation, or 1 when it is zero.

    References:
        [EQ-MEAS-QC-014].

    """
    obs = [float(v) for v in observed]
    mean = math.fsum(obs) / len(obs)
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in obs) / max(len(obs) - 1, 1))
    return sd if sd > 0.0 else 1.0


@_equation("EQ-MEAS-QC-013")
@_equation("EQ-MEAS-QC-014")
@_scientific_method(
    "uncertis.tipping_point", operation="measurement.inference.missing_data_sensitivity"
)
def tipping_point(
    observed: Sequence[float],
    imputations: Sequence[Sequence[float]],
    conclusion: MeanConclusion,
    *,
    direction: int | None = None,
    max_abs_delta: float | None = None,
    grid: int = 200,
    tolerance: float = 1e-12,
) -> TippingPoint:
    """Find the ``delta`` nearest zero at which the conclusion changes.

    The margin of [EQ-MEAS-QC-014] is scanned on ``grid`` equally spaced
    shifts from zero out to ``direction * max_abs_delta``; the first sign
    change from the margin at zero is bisected to ``tolerance``. By default
    the side searched is the one that moves the estimate towards the
    conclusion's boundary when it holds and towards the claim when it does
    not.

    Args:
        observed: Observed values.
        imputations: ``m >= 2`` vectors of ``k`` imputed values.
        conclusion: The declared conclusion.
        direction: ``+1`` or ``-1`` to force the side; ``None`` chooses it.
        max_abs_delta: Largest ``|delta|`` examined; default 50 observed
            standard deviations.
        grid: Number of scan intervals, at least 2.
        tolerance: Absolute bisection tolerance on ``delta``.

    Returns:
        The tipping point, with ``found = False`` when the conclusion does
        not change within the range.

    Raises:
        ValueError: If an argument is invalid.

    References:
        [EQ-MEAS-QC-014], [EQ-MEAS-QC-013].

    """
    obs, imps = _checked_data(observed, imputations)
    if direction not in (None, 1, -1):
        raise ValueError("direction must be +1, -1 or None")
    if grid < 2:
        raise ValueError("grid must be at least 2")
    limit = (
        50.0 * _scale(obs)
        if max_abs_delta is None
        else require_finite_real(max_abs_delta, name="max_abs_delta")
    )
    if limit <= 0.0 or not 0.0 < tolerance < math.inf:
        raise ValueError("max_abs_delta and tolerance must be positive")
    base = delta_analysis(obs, imps, 0.0, conclusion)
    if direction is None:
        up = 1 if base.pooled.estimate >= conclusion.null_value else -1
        if conclusion.direction == "greater":
            direction = -1 if base.concludes else 1
        elif conclusion.direction == "less":
            direction = 1 if base.concludes else -1
        else:
            direction = -up if base.concludes else up
    side = int(direction)

    def margin_at(shift: float) -> float:
        """Return the conclusion margin at ``shift``.

        Args:
            shift: The delta.

        Returns:
            The margin.

        References:
            [EQ-MEAS-QC-014].

        """
        return delta_analysis(obs, imps, shift, conclusion).margin

    previous = 0.0
    for i in range(1, grid + 1):
        current = side * limit * i / grid
        if (margin_at(current) > 0.0) != base.concludes:
            lo, hi = previous, current
            while abs(hi - lo) > tolerance:
                mid = 0.5 * (lo + hi)
                if (margin_at(mid) > 0.0) == base.concludes:
                    lo = mid
                else:
                    hi = mid
            root = 0.5 * (lo + hi)
            at_root = delta_analysis(obs, imps, root, conclusion)
            return TippingPoint(
                True,
                root,
                side,
                base.concludes,
                base.margin,
                at_root.margin,
                at_root.pooled.estimate,
                limit,
            )
        previous = current
    return TippingPoint(
        False, None, side, base.concludes, base.margin, None, None, limit
    )


@_equation("EQ-MEAS-QC-013")
@_source("REF-LITTLE-RUBIN-2019", where=None, relation="background")
@_source("REF-RUBIN-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_imputations",
    operation="measurement.inference.normal_reference_imputation",
)
def normal_imputations(
    observed: Sequence[float], n_missing: int, m: int, seed: int
) -> tuple[tuple[float, ...], ...]:
    """Draw ``m`` MAR imputations from a normal model with a flat prior.

    For each imputation ``sigma^2 = (n_o - 1) s^2 / chi^2_{n_o - 1}``,
    ``mu ~ N(ybar, sigma^2 / n_o)`` and the ``n_missing`` values are
    ``N(mu, sigma^2)`` draws. This is a reference imputation for the
    sensitivity analysis, not a model of any particular process.

    Args:
        observed: Observed values, at least two and not all equal.
        n_missing: Number of missing values, positive.
        m: Number of imputations, at least two.
        seed: Non-negative integer seed.

    Returns:
        ``m`` tuples of ``n_missing`` imputed values.

    Raises:
        ValueError: If a count is invalid or the observed values have no
            spread.

    References:
        [REF-RUBIN-1987], [REF-LITTLE-RUBIN-2019], [EQ-MEAS-QC-013].

    """
    obs = [require_finite_real(v, name="observed") for v in observed]
    if len(obs) < 2 or n_missing < 1 or m < 2:
        raise ValueError("need >= 2 observed values, n_missing >= 1 and m >= 2")
    n = len(obs)
    mean = math.fsum(obs) / n
    s2 = math.fsum((v - mean) ** 2 for v in obs) / (n - 1)
    if s2 <= 0.0:
        raise ValueError("observed values have no spread")
    stream = RandomStream(seed)
    out: list[tuple[float, ...]] = []
    for ell in range(m):
        gen: random.Random = stream.child("imputation", ell).generator()
        chi2 = 2.0 * gen.gammavariate((n - 1) / 2.0, 1.0)
        sigma = math.sqrt((n - 1) * s2 / chi2)
        mu = gen.gauss(mean, sigma / math.sqrt(n))
        out.append(tuple(gen.gauss(mu, sigma) for _ in range(n_missing)))
    return tuple(out)
