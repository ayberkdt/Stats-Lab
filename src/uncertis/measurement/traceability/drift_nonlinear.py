"""Non-linear and hierarchical drift of calibrated instruments.

Two models of the deviation of an instrument after its last adjustment that
the linear drift of :func:`~uncertis.measurement.fit_linear_drift` cannot
express:

- :func:`fit_exponential_drift` fits the exponential-approach curve
  ``dev(t) = a + b (1 - exp(-k t)) + eps`` by Gauss-Newton and gives
  delta-method confidence and prediction intervals [EQ-MEAS-TRC-020]. The
  curve starts at ``a``, settles at ``a + b`` and has the time constant
  ``1 / k``.
- :func:`fit_hierarchical_drift` fits one straight line per instrument of a
  type with the intercept and slope drawn from a common law (a random
  coefficient model), by moment estimates of the variance components, the
  generalized least-squares line of the type, and the shrunk (best linear
  unbiased) line of every instrument with its predictive variance
  [EQ-MEAS-TRC-021].

Assumptions:
    Independent normal errors with one scale ``sigma``. The delta-method
    intervals of the exponential model are asymptotic and use the ``t``
    quantile with ``n - 3`` degrees of freedom as a small-sample guard, not
    as an exact result. The hierarchical model treats the variance
    components as known when it forms the predictive variances, so those
    are optimistic for few instruments.

Common pitfalls:
    - An exponential-approach curve fitted to a history that is still
      straight (``k t`` small) or already flat (``k t`` large) does not
      identify ``k``; the normal equations are then singular and the fit is
      refused instead of returning a huge covariance.
    - The moment estimate of the between-instrument covariance can be
      indefinite; it is projected onto the positive semidefinite matrices
      and ``truncated`` says so. A slope variance of zero then means that
      the data show no between-instrument spread, not that none exists.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [REF-LAIRD-WARE-1982],
    [REF-HENDERSON-1975], [REF-GOLUB-VANLOAN-2013],
    [EQ-MEAS-TRC-020], [EQ-MEAS-TRC-021].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.numerics.linalg import inverse_spd, solve_spd
from uncertis.stats.distributions import StudentT

__all__ = [
    "DriftHistory",
    "ExponentialDriftFit",
    "ExponentialDriftPrediction",
    "HierarchicalDriftFit",
    "HierarchicalDriftPrediction",
    "fit_exponential_drift",
    "fit_hierarchical_drift",
]

_Mat2 = tuple[tuple[float, float], tuple[float, float]]


@_equation("EQ-MEAS-TRC-020")
def _check_level(level: float) -> float:
    """Validate a two-sided coverage level.

    Args:
        level: Coverage in ``(0, 1)``.

    Returns:
        The level as a float.

    Raises:
        ValueError: If the level is not strictly between 0 and 1.

    References:
        [EQ-MEAS-TRC-020]. No mathematical equation is evaluated.

    """
    value = require_finite_real(level, name="level")
    if not 0.0 < value < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return value


# ------------------------------------------------------------ exponential


@dataclass(frozen=True)
class ExponentialDriftPrediction:
    """Prediction of the exponential-approach curve at one time.

    Args:
        time: Time since adjustment.
        mean: Fitted curve ``a + b (1 - exp(-k t))``.
        se_mean: Delta-method standard error of the fitted curve.
        se_prediction: Standard error of a new reading,
            ``sqrt(s^2 + se_mean^2)``.
        lower: Lower end of the interval.
        upper: Upper end of the interval.
        level: Two-sided coverage.
        new_reading: Whether the interval is for a new reading (``True``)
            or for the curve itself (``False``).

    References:
        [EQ-MEAS-TRC-020]. No mathematical equation is evaluated.

    """

    time: float
    mean: float
    se_mean: float
    se_prediction: float
    lower: float
    upper: float
    level: float
    new_reading: bool


@dataclass(frozen=True)
class ExponentialDriftFit:
    """Least-squares fit of ``dev(t) = a + b (1 - exp(-k t))``.

    Args:
        intercept: Deviation ``a`` at adjustment (``t = 0``).
        amplitude: Total drift ``b`` towards the asymptote ``a + b``.
        rate: Rate ``k > 0``; the time constant is ``1 / k``.
        sigma: Residual standard deviation ``sqrt(RSS / (n - 3))``.
        rss: Residual sum of squares.
        n_observations: Number of readings.
        covariance: ``s^2 (J' J)^{-1}`` in the order ``(a, b, k)``.
        iterations: Gauss-Newton iterations used.
        converged: Whether the relative step fell below the tolerance.

    References:
        [EQ-MEAS-TRC-020]. No mathematical equation is evaluated.

    """

    intercept: float
    amplitude: float
    rate: float
    sigma: float
    rss: float
    n_observations: int
    covariance: tuple[tuple[float, float, float], ...]
    iterations: int
    converged: bool

    @property
    @_equation("EQ-MEAS-TRC-020")
    def asymptote(self) -> float:
        """Return the limit ``a + b`` of the fitted curve for large ``t``.

        Returns:
            The asymptotic deviation.

        References:
            [EQ-MEAS-TRC-020]. The limit of ``a + b (1 - exp(-k t))``.

        """
        return self.intercept + self.amplitude

    @_equation("EQ-MEAS-TRC-020")
    def curve(self, time: float) -> float:
        """Return the fitted curve at one time.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            ``a + b (1 - exp(-k t))``.

        References:
            [EQ-MEAS-TRC-020].

        """
        t = _check_time(time)
        return self.intercept - self.amplitude * math.expm1(-self.rate * t)

    @_equation("EQ-MEAS-TRC-020")
    def gradient(self, time: float) -> tuple[float, float, float]:
        """Return the gradient of the curve in ``(a, b, k)``.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            ``(1, 1 - exp(-k t), b t exp(-k t))``.

        References:
            [EQ-MEAS-TRC-020].

        """
        t = _check_time(time)
        decay = math.exp(-self.rate * t)
        return (1.0, -math.expm1(-self.rate * t), self.amplitude * t * decay)

    @_equation("EQ-MEAS-TRC-020")
    def curve_variance(self, time: float) -> float:
        """Return the delta-method variance of the fitted curve.

        Args:
            time: Non-negative time since adjustment.

        Returns:
            ``g' C g`` with ``g`` the gradient and ``C`` the covariance.

        References:
            [EQ-MEAS-TRC-020].

        """
        g = self.gradient(time)
        total = 0.0
        for i in range(3):
            for j in range(3):
                total += g[i] * self.covariance[i][j] * g[j]
        return max(total, 0.0)

    @_equation("EQ-MEAS-TRC-020")
    def predict(
        self, time: float, *, level: float = 0.95, new_reading: bool = True
    ) -> ExponentialDriftPrediction:
        """Return the interval of the curve or of a new reading at one time.

        Args:
            time: Non-negative time since adjustment.
            level: Two-sided coverage in ``(0, 1)``.
            new_reading: Include the scatter ``s^2`` of a new reading.

        Returns:
            ``mean +- q se`` with ``q`` the Student ``t`` quantile with
            ``n - 3`` degrees of freedom.

        Raises:
            ValueError: If the time or level is invalid.

        References:
            [EQ-MEAS-TRC-020].

        """
        lev = _check_level(level)
        variance = self.curve_variance(time)
        mean = self.curve(time)
        se_mean = math.sqrt(variance)
        se_pred = math.sqrt(variance + self.sigma**2)
        df = self.n_observations - 3
        quantile = StudentT(float(df)).quantile(0.5 + 0.5 * lev)
        se = se_pred if new_reading else se_mean
        return ExponentialDriftPrediction(
            time=float(time),
            mean=mean,
            se_mean=se_mean,
            se_prediction=se_pred,
            lower=mean - quantile * se,
            upper=mean + quantile * se,
            level=lev,
            new_reading=new_reading,
        )


@_equation("EQ-MEAS-TRC-020")
def _check_time(time: float) -> float:
    """Validate one non-negative time.

    Args:
        time: Candidate time.

    Returns:
        The time as a float.

    Raises:
        ValueError: If the time is negative or not finite.

    References:
        [EQ-MEAS-TRC-020]. No mathematical equation is evaluated.

    """
    t = require_finite_real(time, name="time")
    if t < 0.0:
        raise ValueError("time must be non-negative")
    return t


@_equation("EQ-MEAS-TRC-020")
def _profile_fit(
    times: Sequence[float], values: Sequence[float], rate: float
) -> tuple[float, float, float] | None:
    """Fit ``(a, b)`` by linear least squares at a fixed rate.

    Args:
        times: Times.
        values: Deviations.
        rate: The rate ``k``.

    Returns:
        ``(a, b, rss)`` or ``None`` when the regressor is constant.

    References:
        [EQ-MEAS-TRC-020]. Simple linear regression on
        ``g = 1 - exp(-k t)``.

    """
    n = len(times)
    g = [-math.expm1(-rate * t) for t in times]
    gbar = sum(g) / n
    ybar = sum(values) / n
    sgg = sum((x - gbar) ** 2 for x in g)
    if sgg <= 1e-14 * max(1.0, gbar * gbar) * n:
        return None
    sgy = sum((x - gbar) * (y - ybar) for x, y in zip(g, values, strict=True))
    b = sgy / sgg
    a = ybar - b * gbar
    rss = sum((y - a - b * x) ** 2 for x, y in zip(g, values, strict=True))
    return a, b, rss


@_equation("EQ-MEAS-TRC-020")
def _exp_rss(
    times: Sequence[float], values: Sequence[float], theta: Sequence[float]
) -> float:
    """Return the residual sum of squares of the curve.

    Args:
        times: Times.
        values: Deviations.
        theta: ``(a, b, k)``.

    Returns:
        ``sum (y - a - b (1 - exp(-k t)))^2``.

    References:
        [EQ-MEAS-TRC-020].

    """
    a, b, k = theta
    return sum(
        (y - a + b * math.expm1(-k * t)) ** 2
        for t, y in zip(times, values, strict=True)
    )


@_equation("EQ-MEAS-TRC-020")
def _jacobian(
    times: Sequence[float], theta: Sequence[float]
) -> list[tuple[float, float, float]]:
    """Return the Jacobian rows of the curve in ``(a, b, k)``.

    Args:
        times: Times.
        theta: ``(a, b, k)``.

    Returns:
        One row ``(1, 1 - exp(-k t), b t exp(-k t))`` per time.

    References:
        [EQ-MEAS-TRC-020].

    """
    rows = []
    for time in times:
        decay = math.exp(-theta[2] * time)
        rows.append((1.0, 1.0 - decay, theta[1] * time * decay))
    return rows


@_equation("EQ-MEAS-TRC-020")
def _normal_matrix(
    rows: Sequence[tuple[float, float, float]],
) -> tuple[tuple[float, ...], ...]:
    """Return ``J' J`` of a list of Jacobian rows.

    Args:
        rows: Jacobian rows.

    Returns:
        The 3 by 3 normal matrix.

    References:
        [EQ-MEAS-TRC-020]. Gauss-Newton normal equations.

    """
    return tuple(
        tuple(sum(r[i] * r[j] for r in rows) for j in range(3)) for i in range(3)
    )


@_equation("EQ-MEAS-TRC-020")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 5.3, Algorithm 5.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the QR solution of the linearized residual step. The "
        "exponential drift model and Gauss-Newton procedure are separate."
    ),
)
@_scientific_method(
    "uncertis.fit_exponential_drift",
    operation="measurement.traceability.drift_model_fit",
)
def fit_exponential_drift(
    times: Sequence[float],
    deviations: Sequence[float],
    *,
    max_iterations: int = 200,
    tolerance: float = 1e-12,
) -> ExponentialDriftFit:
    """Fit ``dev(t) = a + b (1 - exp(-k t))`` by Gauss-Newton.

    The start is the best fixed-rate linear fit on a logarithmic grid (61 points) of
    ``k t_max`` from 0.01 to 100. Each iteration solves the normal equations
    ``J' J delta = J' r`` with the Jacobian columns ``1``, ``1 - exp(-k t)``
    and ``b t exp(-k t)``, halving the step until the residual sum of squares
    does not increase and ``k`` stays positive.

    Args:
        times: Non-negative times since adjustment, at least three distinct
            values.
        deviations: Readings of the deviation, at least four.
        max_iterations: Iteration limit.
        tolerance: Convergence tolerance on the largest relative step.

    Returns:
        The fit, with ``s^2 (J' J)^{-1}`` as covariance. Check ``converged``.

    Raises:
        ValueError: If the data are too few, the lengths differ, or the
            curve is not identified (singular normal equations).

    References:
        [EQ-MEAS-TRC-020]; the Gauss-Newton iteration as in
        [REF-GOLUB-VANLOAN-2013].

    """
    t = tuple(_check_time(x) for x in times)
    y = tuple(require_finite_real(v, name="deviation") for v in deviations)
    if len(t) != len(y):
        raise ValueError("times and deviations must have the same length")
    if len(t) < 4:
        raise ValueError("at least four readings are required")
    if len({round(x, 12) for x in t}) < 3:
        raise ValueError("at least three distinct times are required")
    t_max = max(t)
    if t_max <= 0.0:
        raise ValueError("the largest time must be positive")
    best: tuple[float, float, float, float] | None = None
    for step in range(61):
        k = 10.0 ** (-2.0 + 4.0 * step / 60.0) / t_max
        trial = _profile_fit(t, y, k)
        if trial is not None and (best is None or trial[2] < best[3]):
            best = (trial[0], trial[1], k, trial[2])
    if best is None:
        raise ValueError("the readings do not identify a curve")
    spread = max(y) - min(y)
    if spread <= 0.0 or abs(best[1]) <= 1e-9 * spread:
        raise ValueError(
            "the exponential curve is not identified: the readings show no drift"
        )
    theta = [best[0], best[1], best[2]]
    rss = best[3]
    converged = False
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        rows = _jacobian(t, theta)
        resid = [
            yy - theta[0] + theta[1] * math.expm1(-theta[2] * tt)
            for tt, yy in zip(t, y, strict=True)
        ]
        rhs = tuple(
            sum(r[i] * e for r, e in zip(rows, resid, strict=True)) for i in range(3)
        )
        try:
            delta = solve_spd(_normal_matrix(rows), rhs)
        except ValueError as error:
            raise ValueError(
                "the exponential curve is not identified by these readings"
            ) from error
        lam = 1.0
        accepted = False
        while lam > 1e-12:
            cand = [theta[i] + lam * delta[i] for i in range(3)]
            if cand[2] > 0.0:
                new_rss = _exp_rss(t, y, cand)
                if new_rss <= rss:
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            converged = _relative_step(delta, theta) < 1e-8
            break
        step_size = _relative_step([lam * d for d in delta], theta)
        theta, rss = cand, new_rss
        if step_size < tolerance:
            converged = True
            break
    try:
        inverse = inverse_spd(_normal_matrix(_jacobian(t, theta)))
    except ValueError as error:
        raise ValueError(
            "the exponential curve is not identified by these readings"
        ) from error
    df = len(t) - 3
    s2 = rss / df
    cov = tuple(
        (s2 * inverse[i][0], s2 * inverse[i][1], s2 * inverse[i][2]) for i in range(3)
    )
    return ExponentialDriftFit(
        intercept=theta[0],
        amplitude=theta[1],
        rate=theta[2],
        sigma=math.sqrt(s2),
        rss=rss,
        n_observations=len(t),
        covariance=cov,
        iterations=iterations,
        converged=converged,
    )


@_equation("EQ-MEAS-TRC-020")
def _relative_step(delta: Sequence[float], theta: Sequence[float]) -> float:
    """Return the largest step relative to the parameter size.

    Args:
        delta: Step.
        theta: Current parameters.

    Returns:
        ``max |delta_i| / (1 + |theta_i|)``.

    References:
        [EQ-MEAS-TRC-020]. Convergence rule of the iteration.

    """
    return max(abs(d) / (1.0 + abs(p)) for d, p in zip(delta, theta, strict=True))


# ----------------------------------------------------------- hierarchical


@dataclass(frozen=True)
class DriftHistory:
    """Inspection history of one instrument of a type.

    Args:
        times: Non-negative times since adjustment.
        deviations: Readings, one per time.
        label: Optional name of the instrument.

    Raises:
        ValueError: If the lengths differ, a value is not finite or a time
            is negative.

    References:
        [EQ-MEAS-TRC-021]. No mathematical equation is evaluated.

    """

    times: tuple[float, ...]
    deviations: tuple[float, ...]
    label: str = ""

    @_equation("EQ-MEAS-TRC-021")
    def __post_init__(self) -> None:
        """Validate and freeze the sequences.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TRC-021]. No mathematical equation is evaluated.

        """
        t = tuple(_check_time(x) for x in self.times)
        y = tuple(require_finite_real(v, name="deviation") for v in self.deviations)
        if len(t) != len(y):
            raise ValueError("times and deviations must have the same length")
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "deviations", y)


@dataclass(frozen=True)
class HierarchicalDriftPrediction:
    """Prediction of the line of one instrument or of a new instrument.

    Args:
        time: Time since adjustment.
        mean: Predicted line ``x' theta`` with ``x = (1, t)``.
        sd_line: Standard deviation of the line's prediction error.
        sd_reading: Standard deviation of a new reading, which adds
            ``sigma^2``.
        lower: Lower end of the interval for a new reading.
        upper: Upper end of the interval for a new reading.
        level: Two-sided coverage (normal quantile, variance components
            taken as known).

    References:
        [EQ-MEAS-TRC-021]. No mathematical equation is evaluated.

    """

    time: float
    mean: float
    sd_line: float
    sd_reading: float
    lower: float
    upper: float
    level: float


@dataclass(frozen=True)
class HierarchicalDriftFit:
    """Random-coefficient drift model across instruments of one type.

    Args:
        labels: Instrument names.
        counts: Readings per instrument.
        ols: Per-instrument least-squares ``(a_i, b_i)``.
        ols_covariance: ``sigma^2 (X_i' X_i)^{-1}`` per instrument.
        fixed_effects: Generalized least-squares ``(alpha, beta)`` of the
            type.
        fixed_covariance: Covariance of the fixed effects.
        sigma2: Within-instrument variance.
        sigma2_df: Degrees of freedom of ``sigma2`` (zero when supplied).
        g_raw: Unconstrained moment estimate of the between-instrument
            covariance of ``(a_i, b_i)``.
        g: Covariance used, ``g_raw`` projected onto the positive
            semidefinite matrices.
        truncated: Whether the projection changed ``g_raw``.
        estimated: Whether the components were estimated (``False`` when
            both were supplied).
        shrunk: Best linear unbiased ``(a_i, b_i)`` per instrument.
        shrinkage: ``B_i = G (G + S_i)^{-1}``, the weight on the own fit.
        error_covariance: Covariance of ``shrunk_i - theta_i``.

    References:
        [EQ-MEAS-TRC-021]. No mathematical equation is evaluated.

    """

    labels: tuple[str, ...]
    counts: tuple[int, ...]
    ols: tuple[tuple[float, float], ...]
    ols_covariance: tuple[_Mat2, ...]
    fixed_effects: tuple[float, float]
    fixed_covariance: _Mat2
    sigma2: float
    sigma2_df: int
    g_raw: _Mat2
    g: _Mat2
    truncated: bool
    estimated: bool
    shrunk: tuple[tuple[float, float], ...]
    shrinkage: tuple[_Mat2, ...]
    error_covariance: tuple[_Mat2, ...]

    @_equation("EQ-MEAS-TRC-021")
    def predict(
        self, index: int, time: float, *, level: float = 0.95
    ) -> HierarchicalDriftPrediction:
        """Predict a new reading of one fitted instrument.

        Args:
            index: Position of the instrument in the fit.
            time: Non-negative time since adjustment.
            level: Two-sided coverage in ``(0, 1)``.

        Returns:
            The shrunk line at ``time`` and the interval of a new reading.

        Raises:
            ValueError: If the index, time or level is invalid.

        References:
            [EQ-MEAS-TRC-021].

        """
        if not 0 <= index < len(self.shrunk):
            raise ValueError("instrument index out of range")
        x = (1.0, _check_time(time))
        theta = self.shrunk[index]
        var_line = max(_quad(self.error_covariance[index], x), 0.0)
        return self._interval(
            time, theta[0] + theta[1] * x[1], var_line, _check_level(level)
        )

    @_equation("EQ-MEAS-TRC-021")
    def predict_new_instrument(
        self, time: float, *, level: float = 0.95
    ) -> HierarchicalDriftPrediction:
        """Predict a reading of a new instrument of the same type.

        Args:
            time: Non-negative time since adjustment.
            level: Two-sided coverage in ``(0, 1)``.

        Returns:
            The type line at ``time`` with the variance
            ``x' (G + C) x + sigma^2``, where ``C`` is the covariance of the
            fixed effects.

        Raises:
            ValueError: If the time or level is invalid.

        References:
            [EQ-MEAS-TRC-021].

        """
        x = (1.0, _check_time(time))
        total = _add(self.g, self.fixed_covariance)
        var_line = max(_quad(total, x), 0.0)
        mean = self.fixed_effects[0] + self.fixed_effects[1] * x[1]
        return self._interval(time, mean, var_line, _check_level(level))

    @_equation("EQ-MEAS-TRC-021")
    def _interval(
        self, time: float, mean: float, var_line: float, level: float
    ) -> HierarchicalDriftPrediction:
        """Assemble a prediction from the line variance.

        Args:
            time: Time.
            mean: Predicted line.
            var_line: Variance of the line's prediction error.
            level: Two-sided coverage.

        Returns:
            The prediction with the normal-quantile interval.

        References:
            [EQ-MEAS-TRC-021].

        """
        sd_reading = math.sqrt(var_line + self.sigma2)
        z = NormalDist().inv_cdf(0.5 + 0.5 * level)
        return HierarchicalDriftPrediction(
            time=float(time),
            mean=mean,
            sd_line=math.sqrt(var_line),
            sd_reading=sd_reading,
            lower=mean - z * sd_reading,
            upper=mean + z * sd_reading,
            level=level,
        )


@_equation("EQ-MEAS-TRC-021")
def _quad(matrix: _Mat2, x: tuple[float, float]) -> float:
    """Return the quadratic form ``x' M x`` of a 2 by 2 matrix.

    Args:
        matrix: A 2 by 2 matrix.
        x: A vector of length two.

    Returns:
        ``sum_ij x_i M_ij x_j``.

    References:
        [EQ-MEAS-TRC-021]. No mathematical equation is evaluated beyond the
        quadratic form.

    """
    return sum(x[i] * matrix[i][j] * x[j] for i in range(2) for j in range(2))


@_equation("EQ-MEAS-TRC-021")
def _mul(a: _Mat2, b: _Mat2) -> _Mat2:
    """Multiply two 2 by 2 matrices.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-TRC-021]. Matrix product.

    """
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ),
    )


@_equation("EQ-MEAS-TRC-021")
def _add(a: _Mat2, b: _Mat2, scale: float = 1.0) -> _Mat2:
    """Return ``a + scale b`` for 2 by 2 matrices.

    Args:
        a: First matrix.
        b: Second matrix.
        scale: Multiplier of ``b``.

    Returns:
        The sum.

    References:
        [EQ-MEAS-TRC-021]. Matrix sum.

    """
    return (
        (a[0][0] + scale * b[0][0], a[0][1] + scale * b[0][1]),
        (a[1][0] + scale * b[1][0], a[1][1] + scale * b[1][1]),
    )


@_equation("EQ-MEAS-TRC-021")
def _transpose(a: _Mat2) -> _Mat2:
    """Transpose a 2 by 2 matrix.

    Args:
        a: A matrix.

    Returns:
        The transpose.

    References:
        [EQ-MEAS-TRC-021]. No mathematical equation is evaluated.

    """
    return ((a[0][0], a[1][0]), (a[0][1], a[1][1]))


@_equation("EQ-MEAS-TRC-021")
def _inverse(a: _Mat2) -> _Mat2:
    """Invert a 2 by 2 matrix with a positive determinant.

    Args:
        a: A matrix.

    Returns:
        The inverse by the adjugate formula.

    Raises:
        ValueError: If the determinant is not positive.

    References:
        [EQ-MEAS-TRC-021]. Adjugate formula for a 2 by 2 inverse.

    """
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    if not det > 0.0 or not math.isfinite(det):
        raise ValueError("the covariance is singular; the history is too sparse")
    return ((a[1][1] / det, -a[0][1] / det), (-a[1][0] / det, a[0][0] / det))


@_equation("EQ-MEAS-TRC-021")
def _identity_minus(a: _Mat2) -> _Mat2:
    """Return ``I - a`` for a 2 by 2 matrix.

    Args:
        a: A matrix.

    Returns:
        The difference from the identity.

    References:
        [EQ-MEAS-TRC-021]. No mathematical equation is evaluated.

    """
    return ((1.0 - a[0][0], -a[0][1]), (-a[1][0], 1.0 - a[1][1]))


@_equation("EQ-MEAS-TRC-021")
def _project_psd(g: _Mat2) -> tuple[_Mat2, bool]:
    """Project a symmetric 2 by 2 matrix onto the semidefinite cone.

    Args:
        g: A symmetric matrix.

    Returns:
        The matrix with negative eigenvalues set to zero and whether it
        changed.

    References:
        [EQ-MEAS-TRC-021]. Closed-form eigenvalues of a symmetric 2 by 2
        matrix.

    """
    g11, g12, g22 = g[0][0], 0.5 * (g[0][1] + g[1][0]), g[1][1]
    half_trace = 0.5 * (g11 + g22)
    radius = math.hypot(0.5 * (g11 - g22), g12)
    lo, hi = half_trace - radius, half_trace + radius
    if lo >= 0.0:
        return ((g11, g12), (g12, g22)), False
    if hi <= 0.0:
        return ((0.0, 0.0), (0.0, 0.0)), True
    if g12 != 0.0:
        vx, vy = g12, hi - g11
    elif g11 >= g22:
        vx, vy = 1.0, 0.0
    else:
        vx, vy = 0.0, 1.0
    norm = math.hypot(vx, vy)
    vx, vy = vx / norm, vy / norm
    return ((hi * vx * vx, hi * vx * vy), (hi * vx * vy, hi * vy * vy)), True


@_equation("EQ-MEAS-TRC-021")
def _ols_line(history: DriftHistory) -> tuple[tuple[float, float], _Mat2, float]:
    """Fit one straight line and return its unscaled covariance.

    Args:
        history: One instrument.

    Returns:
        ``((a, b), (X'X)^{-1}, RSS)``.

    Raises:
        ValueError: If the history has fewer than two distinct times.

    References:
        [EQ-MEAS-TRC-021]. Simple linear regression.

    """
    n = len(history.times)
    tbar = sum(history.times) / n
    ybar = sum(history.deviations) / n
    stt = sum((x - tbar) ** 2 for x in history.times)
    if n < 2 or stt <= 1e-24 * max(1.0, tbar * tbar):
        raise ValueError("each instrument needs readings at two distinct times")
    sty = sum(
        (x - tbar) * (y - ybar)
        for x, y in zip(history.times, history.deviations, strict=True)
    )
    b = sty / stt
    a = ybar - b * tbar
    rss = sum(
        (y - a - b * x) ** 2
        for x, y in zip(history.times, history.deviations, strict=True)
    )
    inv = (
        (1.0 / n + tbar * tbar / stt, -tbar / stt),
        (-tbar / stt, 1.0 / stt),
    )
    return (a, b), inv, rss


@_equation("EQ-MEAS-TRC-021")
def _check_g(g: Sequence[Sequence[float]]) -> _Mat2:
    """Validate a supplied between-instrument covariance.

    Args:
        g: A 2 by 2 symmetric positive semidefinite matrix.

    Returns:
        The matrix as a tuple of tuples.

    Raises:
        ValueError: If it is not a symmetric positive semidefinite 2 by 2.

    References:
        [EQ-MEAS-TRC-021]. No mathematical equation is evaluated.

    """
    if len(g) != 2 or any(len(row) != 2 for row in g):
        raise ValueError("g must be a 2 by 2 matrix")
    m = tuple(tuple(require_finite_real(v, name="g") for v in row) for row in g)
    scale = max(1e-300, abs(m[0][0]), abs(m[1][1]))
    if abs(m[0][1] - m[1][0]) > 1e-12 * scale:
        raise ValueError("g must be symmetric")
    if m[0][0] < 0.0 or m[1][1] < 0.0 or m[0][1] ** 2 > m[0][0] * m[1][1] * (1 + 1e-12):
        raise ValueError("g must be positive semidefinite")
    return ((m[0][0], m[0][1]), (m[1][0], m[1][1]))


@_equation("EQ-MEAS-TRC-021")
@_source("REF-HENDERSON-1975", where=None, relation="background")
@_source("REF-LAIRD-WARE-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_hierarchical_drift",
    operation="measurement.traceability.drift_model_fit",
)
def fit_hierarchical_drift(
    histories: Sequence[DriftHistory],
    *,
    sigma2: float | None = None,
    g: Sequence[Sequence[float]] | None = None,
) -> HierarchicalDriftFit:
    """Fit straight lines with random intercept and slope across instruments.

    The model is ``y_ij = a_i + b_i t_ij + e_ij`` with
    ``(a_i, b_i) ~ N((alpha, beta), G)`` and ``e_ij ~ N(0, sigma^2)``.
    Unless supplied, ``sigma^2`` is the pooled within-instrument residual
    variance and ``G`` the moment estimate
    ``S_theta - (1/m) sum_i sigma^2 (X_i' X_i)^{-1}`` (unbiased, then
    projected onto the positive semidefinite matrices). The type line is the
    generalized least-squares combination of the per-instrument fits with
    weights ``(G + S_i)^{-1}`` and each instrument gets the shrunk line
    ``theta_hat + B_i (theta_i - theta_hat)`` with ``B_i = G (G + S_i)^{-1}``.

    Args:
        histories: At least three instruments, each with readings at two or
            more distinct times.
        sigma2: Known within-instrument variance, or ``None`` to estimate.
        g: Known 2 by 2 between-instrument covariance, or ``None`` to
            estimate.

    Returns:
        The fit.

    Raises:
        ValueError: If there are fewer than three instruments, an
            instrument has too few distinct times, no degrees of freedom
            remain for ``sigma2``, or the combined covariances are singular.

    References:
        [EQ-MEAS-TRC-021]; the random-coefficient model of
        [REF-LAIRD-WARE-1982] and the best linear unbiased predictor of
        [REF-HENDERSON-1975] (both cited for the model, equations derived
        here).

    """
    hist = tuple(histories)
    m = len(hist)
    if m < 3:
        raise ValueError("at least three instruments are required")
    fits = [_ols_line(h) for h in hist]
    df = sum(len(h.times) - 2 for h in hist)
    if sigma2 is None:
        if df < 1:
            raise ValueError("no degrees of freedom remain for sigma2")
        s2 = sum(f[2] for f in fits) / df
        used_df = df
    else:
        s2 = require_finite_real(sigma2, name="sigma2")
        if s2 <= 0.0:
            raise ValueError("sigma2 must be positive")
        used_df = 0
    sig = tuple(
        ((s2 * f[1][0][0], s2 * f[1][0][1]), (s2 * f[1][1][0], s2 * f[1][1][1]))
        for f in fits
    )
    thetas = [f[0] for f in fits]
    if g is None:
        mean_a = sum(th[0] for th in thetas) / m
        mean_b = sum(th[1] for th in thetas) / m
        s_aa = sum((th[0] - mean_a) ** 2 for th in thetas) / (m - 1)
        s_ab = sum((th[0] - mean_a) * (th[1] - mean_b) for th in thetas) / (m - 1)
        s_bb = sum((th[1] - mean_b) ** 2 for th in thetas) / (m - 1)
        raw: _Mat2 = (
            (
                s_aa - sum(s[0][0] for s in sig) / m,
                s_ab - sum(s[0][1] for s in sig) / m,
            ),
            (
                s_ab - sum(s[1][0] for s in sig) / m,
                s_bb - sum(s[1][1] for s in sig) / m,
            ),
        )
        g_used, truncated = _project_psd(raw)
        estimated = True
    else:
        g_used = _check_g(g)
        raw = g_used
        truncated = False
        estimated = sigma2 is None
    weights = [_inverse(_add(g_used, s)) for s in sig]
    info = weights[0]
    for w in weights[1:]:
        info = _add(info, w)
    cov_beta = _inverse(info)
    rhs = [
        sum(
            w[r][0] * th[0] + w[r][1] * th[1]
            for w, th in zip(weights, thetas, strict=True)
        )
        for r in range(2)
    ]
    alpha = cov_beta[0][0] * rhs[0] + cov_beta[0][1] * rhs[1]
    beta = cov_beta[1][0] * rhs[0] + cov_beta[1][1] * rhs[1]
    shrunk = []
    shrinkage = []
    errors = []
    for th, s in zip(thetas, sig, strict=True):
        b_i = _mul(g_used, _inverse(_add(g_used, s)))
        diff = (th[0] - alpha, th[1] - beta)
        shrunk.append(
            (
                alpha + b_i[0][0] * diff[0] + b_i[0][1] * diff[1],
                beta + b_i[1][0] * diff[0] + b_i[1][1] * diff[1],
            )
        )
        shrinkage.append(b_i)
        p_i = _mul(b_i, s)
        c_i = _identity_minus(b_i)
        extra = _mul(_mul(c_i, cov_beta), _transpose(c_i))
        errors.append(_add(p_i, extra))
    return HierarchicalDriftFit(
        labels=tuple(h.label or f"instrument-{i}" for i, h in enumerate(hist)),
        counts=tuple(len(h.times) for h in hist),
        ols=tuple(thetas),
        ols_covariance=sig,
        fixed_effects=(alpha, beta),
        fixed_covariance=cov_beta,
        sigma2=s2,
        sigma2_df=used_df,
        g_raw=raw,
        g=g_used,
        truncated=truncated,
        estimated=estimated,
        shrunk=tuple(shrunk),
        shrinkage=tuple(shrinkage),
        error_covariance=tuple(errors),
    )
