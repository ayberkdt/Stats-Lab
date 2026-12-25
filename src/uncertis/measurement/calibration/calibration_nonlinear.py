"""Nonlinear calibration, correlated standards, multiple-use intervals, design.

Four tools extend the straight-line ladder of :mod:`.calibration`:

* :func:`nonlinear_calibration_fit` fits a non-polynomial response curve
  ``z = f(x, theta)`` (:func:`four_parameter_logistic`,
  :func:`exponential_response`, or a user-built :class:`ResponseModel`) by
  Levenberg-Marquardt through :func:`uncertis.numerics.optimize.least_squares`.
  :func:`nonlinear_inverse_prediction` inverts the curve for a new
  indication and propagates the coefficient covariance and the indication
  uncertainty by the implicit-function delta method, with a Monte Carlo
  check that reports the gap [EQ-MEAS-CAL-015].
* :func:`gls_line` fits a straight line when the reference values carry a
  full covariance (standards shared across levels) and the indications a
  full or diagonal covariance, by minimising the profiled joint
  Mahalanobis distance ``r' (Sz + a^2 Sx)^-1 r`` [EQ-MEAS-CAL-016];
  :func:`correlated_standards_study` compares the inverse-prediction
  uncertainty with the one obtained when the correlation is ignored.
* :func:`calibration_inverse_interval` gives the single-use classical
  inverse interval (an exact Fieller set) or, with
  ``multiple_use=(P, alpha)``, a conservative multiple-use interval built
  from the Working-Hotelling band plus a chi-square bound on the residual
  standard deviation [EQ-MEAS-CAL-017]. It is a Scheffe-type construction in
  the family of Lieberman, Miller and Hamilton, not their exact interval.
* :func:`line_calibration_design` places the levels of a straight-line
  calibration to minimise the first-order variance of the inverse prediction
  at a target level, in closed form for two-point and equal-split designs
  [EQ-MEAS-CAL-018].

References:
    [EQ-MEAS-CAL-015], [EQ-MEAS-CAL-016], [EQ-MEAS-CAL-017],
    [EQ-MEAS-CAL-018], [REF-SCHEFFE-1973],
    [REF-LIEBERMAN-MILLER-HAMILTON-1967], [REF-OSBORNE-1991],
    [REF-FIELLER-1954], [REF-JCGM-100-2008, Section H.3].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import known_number
from uncertis.core.random_streams import check_seed
from uncertis.measurement.calibration.calibration import (
    InversePrediction,
    StraightLineFit,
    _offset_split,
    _power_of_two_exponent,
    _scale_values,
    _unscale,
    inverse_prediction,
    ols_line,
)
from uncertis.measurement.calibration.calibration_models import (
    CalibrationInversionError,
)
from uncertis.measurement.calibration.detection import FiellerSet, fieller_set
from uncertis.numerics.linalg import cholesky, cholesky_semidefinite, solve_lower
from uncertis.numerics.optimize import (
    brent_root,
    gauss_newton_covariance,
    least_squares,
)
from uncertis.stats.inference.bayesian.conjugate import student_t_quantile
from uncertis.stats.inference.testing.sampling_distributions import chi_square_sf

_STANDARD = NormalDist()


# ---------------------------------------------------------------------------
# Nonlinear response models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResponseModel:
    """A calibration response curve ``z = f(x, theta)`` with derivatives.

    Args:
        name: Model name recorded in results.
        n_parameters: Length of ``theta``.
        value: ``f(x, theta)``.
        gradient: ``df/dtheta`` at ``(x, theta)``, a tuple of length
            ``n_parameters``.
        slope: ``df/dx`` at ``(x, theta)``.
        inverse: Optional closed form ``x = f^-1(z, theta)``; it must raise
            :class:`~uncertis.measurement.calibration.calibration_models.CalibrationInversionError`
            when ``z`` is outside the range of the curve. When ``None`` the
            inversion is a bracketed root search.
        start: Optional heuristic returning a starting ``theta`` from data.

    References:
        [EQ-MEAS-CAL-015]. No other equation is evaluated.

    """

    name: str
    n_parameters: int
    value: Callable[[float, Sequence[float]], float]
    gradient: Callable[[float, Sequence[float]], tuple[float, ...]]
    slope: Callable[[float, Sequence[float]], float]
    inverse: Callable[[float, Sequence[float]], float] | None = None
    start: Callable[[Sequence[float], Sequence[float]], tuple[float, ...]] | None = None


@_equation("EQ-MEAS-CAL-015")
def _logistic_value(x: float, theta: Sequence[float]) -> float:
    """Return the four-parameter logistic ``d + (a - d) / (1 + (x / c)^b)``.

    Args:
        x: Positive reference value.
        theta: ``(a, b, c, d)``.

    Returns:
        The response.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c, d = theta
    return float(d + (a - d) / (1.0 + (x / c) ** b))


@_equation("EQ-MEAS-CAL-015")
def _logistic_gradient(x: float, theta: Sequence[float]) -> tuple[float, ...]:
    """Return ``df/d(a, b, c, d)`` of the four-parameter logistic.

    Args:
        x: Positive reference value.
        theta: ``(a, b, c, d)``.

    Returns:
        The four partial derivatives.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c, d = theta
    r = (x / c) ** b
    den = 1.0 + r
    return (
        1.0 / den,
        -(a - d) * r * math.log(x / c) / (den * den),
        (a - d) * b * r / (c * den * den),
        r / den,
    )


@_equation("EQ-MEAS-CAL-015")
def _logistic_slope(x: float, theta: Sequence[float]) -> float:
    """Return ``df/dx`` of the four-parameter logistic.

    Args:
        x: Positive reference value.
        theta: ``(a, b, c, d)``.

    Returns:
        The derivative with respect to the reference value.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c, d = theta
    r = (x / c) ** b
    return float(-(a - d) * b * r / (x * (1.0 + r) ** 2))


@_equation("EQ-MEAS-CAL-015")
def _logistic_inverse(z: float, theta: Sequence[float]) -> float:
    """Return the closed-form inverse ``c ((a - d) / (z - d) - 1)^(1 / b)``.

    Args:
        z: Indication strictly between ``d`` and ``a``.
        theta: ``(a, b, c, d)``.

    Returns:
        The reference value.

    Raises:
        CalibrationInversionError: If ``z`` is not strictly between the two
            asymptotes.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c, d = theta
    if z == d:
        raise CalibrationInversionError("z equals the upper asymptote", ())
    ratio = (a - d) / (z - d) - 1.0
    if not ratio > 0.0:
        raise CalibrationInversionError(
            "z lies outside the asymptotes of the logistic curve", ()
        )
    return float(c * ratio ** (1.0 / b))


@_equation("EQ-MEAS-CAL-015")
def _logistic_start(x: Sequence[float], z: Sequence[float]) -> tuple[float, ...]:
    """Return a heuristic start ``(a, b, c, d)`` for the logistic fit.

    The asymptotes are the mean responses of the two lowest and two highest
    reference values, the midpoint is the median reference value and the
    steepness is one.

    Args:
        x: Reference values.
        z: Indications.

    Returns:
        The starting parameters.

    References:
        [EQ-MEAS-CAL-015].

    """
    order = sorted(range(len(x)), key=lambda i: x[i])
    low = [z[i] for i in order[:2]]
    high = [z[i] for i in order[-2:]]
    xs = sorted(x)
    mid = xs[len(xs) // 2]
    return (sum(low) / len(low), 1.0, mid, sum(high) / len(high))


@_equation("EQ-MEAS-CAL-015")
@_source("REF-OSBORNE-1991", where=None, relation="background")
def four_parameter_logistic() -> ResponseModel:
    """Return the four-parameter logistic calibration curve.

    ``f(x) = d + (a - d) / (1 + (x / c)^b)`` for ``x > 0``: ``a`` is the
    response at zero, ``d`` the response at infinity, ``c`` the reference
    value at mid-response and ``b`` the steepness. The inverse is exact
    [EQ-MEAS-CAL-015].

    Returns:
        The model.

    References:
        [EQ-MEAS-CAL-015], [REF-OSBORNE-1991].

    """
    return ResponseModel(
        "four-parameter logistic",
        4,
        _logistic_value,
        _logistic_gradient,
        _logistic_slope,
        _logistic_inverse,
        _logistic_start,
    )


@_equation("EQ-MEAS-CAL-015")
def _exponential_value(x: float, theta: Sequence[float]) -> float:
    """Return ``a + b exp(c x)``.

    Args:
        x: Reference value.
        theta: ``(a, b, c)``.

    Returns:
        The response.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c = theta
    return a + b * math.exp(c * x)


@_equation("EQ-MEAS-CAL-015")
def _exponential_gradient(x: float, theta: Sequence[float]) -> tuple[float, ...]:
    """Return ``df/d(a, b, c)`` of the exponential response.

    Args:
        x: Reference value.
        theta: ``(a, b, c)``.

    Returns:
        The three partial derivatives.

    References:
        [EQ-MEAS-CAL-015].

    """
    _a, b, c = theta
    e = math.exp(c * x)
    return (1.0, e, b * x * e)


@_equation("EQ-MEAS-CAL-015")
def _exponential_slope(x: float, theta: Sequence[float]) -> float:
    """Return ``df/dx`` of the exponential response.

    Args:
        x: Reference value.
        theta: ``(a, b, c)``.

    Returns:
        The derivative with respect to the reference value.

    References:
        [EQ-MEAS-CAL-015].

    """
    _a, b, c = theta
    return b * c * math.exp(c * x)


@_equation("EQ-MEAS-CAL-015")
def _exponential_inverse(z: float, theta: Sequence[float]) -> float:
    """Return ``ln((z - a) / b) / c``.

    Args:
        z: Indication on the side of the asymptote ``a`` where the curve
            lives.
        theta: ``(a, b, c)``.

    Returns:
        The reference value.

    Raises:
        CalibrationInversionError: If ``(z - a) / b`` is not positive.

    References:
        [EQ-MEAS-CAL-015].

    """
    a, b, c = theta
    ratio = (z - a) / b
    if not ratio > 0.0:
        raise CalibrationInversionError(
            "z lies beyond the asymptote of the exponential curve", ()
        )
    return math.log(ratio) / c


@_equation("EQ-MEAS-CAL-015")
def _exponential_start(x: Sequence[float], z: Sequence[float]) -> tuple[float, ...]:
    """Return a heuristic start ``(a, b, c)`` for the exponential fit.

    The asymptote is set just below the smallest response (or above the
    largest, for a decaying curve is not assumed: growth is taken), and
    ``ln(z - a)`` is regressed on ``x``.

    Args:
        x: Reference values.
        z: Indications.

    Returns:
        The starting parameters.

    References:
        [EQ-MEAS-CAL-015].

    """
    spread = max(z) - min(z)
    a0 = min(z) - 0.1 * (spread if spread > 0.0 else 1.0)
    line = ols_line(x, [math.log(v - a0) for v in z])
    return (a0, math.exp(line.intercept), line.slope)


@_equation("EQ-MEAS-CAL-015")
def exponential_response() -> ResponseModel:
    """Return the exponential calibration curve ``a + b exp(c x)``.

    Returns:
        The model; the inverse ``ln((z - a) / b) / c`` is exact.

    References:
        [EQ-MEAS-CAL-015].

    """
    return ResponseModel(
        "exponential",
        3,
        _exponential_value,
        _exponential_gradient,
        _exponential_slope,
        _exponential_inverse,
        _exponential_start,
    )


# ---------------------------------------------------------------------------
# Nonlinear fit and inverse prediction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NonlinearCalibrationFit:
    """A fitted nonlinear calibration curve.

    Args:
        model: The response model.
        theta: Fitted parameters.
        covariance: Gauss-Newton parameter covariance. With ``sigma`` given
            and ``sigma_known=True`` it is ``(J'J)^-1`` for the whitened
            Jacobian; otherwise it is multiplied by the residual variance
            estimate ``RSS_w / (n - p)``.
        covariance_convention: ``"known-sigma"`` or ``"residual-scale"``.
        weighted_rss: Sum of squared whitened residuals.
        residual_sd: ``sqrt(weighted_rss / (n - p))``; the scale factor of
            the weights when they are relative.
        dof: ``n - p``.
        iterations: Levenberg-Marquardt iterations.
        converged: Whether a stopping tolerance was met.
        x_range: ``(min, max)`` of the calibration reference values.
        n: Number of points.

    References:
        [EQ-MEAS-CAL-015], [REF-MORE-1978].

    """

    model: ResponseModel
    theta: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    covariance_convention: str
    weighted_rss: float
    residual_sd: float
    dof: int
    iterations: int
    converged: bool
    x_range: tuple[float, float]
    n: int

    @_equation("EQ-MEAS-CAL-015")
    def predict(self, x: float) -> float:
        """Return the fitted indication at a reference value.

        Args:
            x: Finite reference value.

        Returns:
            ``f(x, theta)``.

        References:
            [EQ-MEAS-CAL-015].

        """
        return self.model.value(require_finite_real(x, name="x"), self.theta)


@_equation("EQ-MEAS-CAL-015")
@_source("REF-MORE-1978", where=None, relation="background")
@_source("REF-OSBORNE-1991", where=None, relation="background")
@_scientific_method(
    "uncertis.nonlinear_calibration_fit",
    operation="measurement.calibration.nonlinear_curve_fit",
)
def nonlinear_calibration_fit(
    model: ResponseModel,
    x: Sequence[float],
    z: Sequence[float],
    *,
    theta0: Sequence[float] | None = None,
    sigma: Sequence[float] | None = None,
    sigma_known: bool = False,
    tolerance: float = 1e-12,
    max_iterations: int = 500,
) -> NonlinearCalibrationFit:
    """Fit ``z = f(x, theta)`` by Levenberg-Marquardt.

    The physical direction is fitted (indication as a function of the
    reference). With ``sigma`` the residuals are ``(z - f) / sigma``; the
    parameter covariance is then ``(J'J)^-1`` (``sigma_known=True``,
    absolute standard deviations) or that times the residual variance
    estimate (``sigma_known=False``, relative weights) [EQ-MEAS-CAL-015].

    Args:
        model: Response model.
        x: Reference values (finite; positive for the logistic).
        z: Indications.
        theta0: Starting parameters; defaults to the model's heuristic.
        sigma: Positive standard deviations of the indications.
        sigma_known: Treat ``sigma`` as absolute.
        tolerance: Levenberg-Marquardt tolerance.
        max_iterations: Iteration limit.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, there are no residual degrees
            of freedom, or no start is available.

    References:
        [EQ-MEAS-CAL-015], [REF-MORE-1978], [REF-OSBORNE-1991].

    """
    xs = tuple(require_finite_real(v, name="x") for v in x)
    zs = tuple(require_finite_real(v, name="z") for v in z)
    n, p = len(xs), model.n_parameters
    if len(zs) != n:
        raise ValueError("x and z must have the same length")
    if n <= p:
        raise ValueError("a nonlinear calibration needs more points than parameters")
    if sigma is None:
        sg = (1.0,) * n
    else:
        sg = tuple(require_finite_real(v, name="sigma") for v in sigma)
        if len(sg) != n or any(v <= 0.0 for v in sg):
            raise ValueError("sigma must be positive with one value per point")
    if theta0 is None:
        if model.start is None:
            raise ValueError("theta0 is required: the model has no start heuristic")
        start = model.start(xs, zs)
    else:
        start = tuple(require_finite_real(v, name="theta0") for v in theta0)
    if len(start) != p:
        raise ValueError("theta0 has the wrong length")

    def residual(theta: Sequence[float]) -> list[float]:
        """Return the whitened residuals ``(z - f) / sigma``.

        Args:
            theta: Parameters.

        Returns:
            The residual vector.

        References:
            [EQ-MEAS-CAL-015].

        """
        return [
            (zi - model.value(xi, theta)) / si
            for xi, zi, si in zip(xs, zs, sg, strict=True)
        ]

    def jacobian(theta: Sequence[float]) -> list[list[float]]:
        """Return the Jacobian of the whitened residuals.

        Args:
            theta: Parameters.

        Returns:
            The ``n`` by ``p`` matrix ``-(df/dtheta) / sigma``.

        References:
            [EQ-MEAS-CAL-015].

        """
        return [
            [-g / si for g in model.gradient(xi, theta)]
            for xi, si in zip(xs, sg, strict=True)
        ]

    result = least_squares(
        residual,
        start,
        jacobian=jacobian,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    wrss = 2.0 * result.cost
    dof = n - p
    if sigma is not None and sigma_known:
        cov = gauss_newton_covariance(result, noise_variance=1.0)
        convention = "known-sigma"
    else:
        cov = gauss_newton_covariance(result)
        convention = "residual-scale"
    return NonlinearCalibrationFit(
        model,
        tuple(result.x),
        tuple(tuple(row) for row in cov),
        convention,
        wrss,
        math.sqrt(wrss / dof),
        dof,
        result.iterations,
        result.converged,
        (min(xs), max(xs)),
        n,
    )


@dataclass(frozen=True)
class NonlinearInversePrediction:
    """Inverse prediction from a nonlinear calibration curve.

    Args:
        x: Reference value ``f^-1(z, theta)``.
        u_first_order: Delta-method standard uncertainty.
        gradient_z: ``dx/dz = 1 / f_x``.
        gradient_theta: ``dx/dtheta = -f_theta / f_x``.
        u_z_part: Contribution of the indication uncertainty.
        u_theta_part: Contribution of the coefficient covariance.
        extrapolated: Whether ``x`` is outside the calibrated range.
        method: ``"closed-form"`` or ``"bracketed-root"``.
        u_monte_carlo: Standard deviation of ``x`` over Gaussian draws of
            ``theta`` and ``z``, or ``None``.
        monte_carlo_standard_error: ``u_monte_carlo / sqrt(2 (M - 1))``.
        relative_gap: ``u_monte_carlo / u_first_order - 1``.
        draws: Draws requested.
        failed_draws: Draws for which ``z`` had no real inverse.

    References:
        [EQ-MEAS-CAL-015], [REF-JCGM-101-2008].

    """

    x: float
    u_first_order: float
    gradient_z: float
    gradient_theta: tuple[float, ...]
    u_z_part: float
    u_theta_part: float
    extrapolated: bool
    method: str
    u_monte_carlo: float | None = None
    monte_carlo_standard_error: float | None = None
    relative_gap: float | None = None
    draws: int = 0
    failed_draws: int = 0


@_equation("EQ-MEAS-CAL-009")
@_equation("EQ-MEAS-CAL-015")
def _invert_curve(
    model: ResponseModel,
    theta: Sequence[float],
    z: float,
    bracket: tuple[float, float] | None,
) -> float:
    """Return ``f^-1(z)`` by the closed form or a unique bracketed root.

    Args:
        model: Response model.
        theta: Parameters.
        z: Indication.
        bracket: Search interval, required without a closed form.

    Returns:
        The reference value.

    Raises:
        CalibrationInversionError: If there is no root or more than one
            sign change in the bracket.
        ValueError: If a bracket is needed and missing.

    References:
        [EQ-MEAS-CAL-015], [EQ-MEAS-CAL-009].

    """
    if model.inverse is not None:
        return model.inverse(z, theta)
    if bracket is None:
        raise ValueError("x_bracket is required for a model without a closed inverse")
    lo, hi = bracket
    grid = [lo + (hi - lo) * i / 200.0 for i in range(201)]
    values = [model.value(g, theta) - z for g in grid]
    roots = []
    for i in range(200):
        if values[i] == 0.0:
            roots.append(grid[i])
        elif values[i] * values[i + 1] < 0.0:
            roots.append(
                brent_root(
                    lambda t: model.value(t, theta) - z, grid[i], grid[i + 1]
                ).root
            )
    if values[200] == 0.0:
        roots.append(grid[200])
    if len(roots) != 1:
        raise CalibrationInversionError(
            f"{len(roots)} roots in the bracket; the inversion is not unique",
            tuple(roots),
        )
    return roots[0]


@_equation("EQ-MEAS-CAL-015")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, Eq. (10)",
    review="equation_read",
    relation="background",
    note=(
        "The first-order uncertainty law is used after local nonlinear "
        "inversion."
    ),
)
@_source(
    "REF-JCGM-101-2008",
    where="Section 5.8.1",
    review="locator_checked",
    relation="background",
    note=(
        "Monte Carlo propagation is covered, but the routine's nonlinear calibration "
        "inversion is not identified in the supplement. Locator read in the archived "
        "open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.nonlinear_inverse_prediction",
    operation="measurement.calibration.inverse_prediction",
)
def nonlinear_inverse_prediction(
    fit: NonlinearCalibrationFit,
    z: float,
    u_z: float = 0.0,
    *,
    x_bracket: tuple[float, float] | None = None,
    monte_carlo_draws: int = 0,
    seed: int | RandomStream | None = None,
) -> NonlinearInversePrediction:
    """Invert a nonlinear calibration for a new indication.

    By the implicit function theorem ``dx/dz = 1 / f_x`` and
    ``dx/dtheta = -f_theta / f_x`` at ``(x, theta)``; the first-order
    variance is ``u_z^2 / f_x^2 + g' C g`` with ``C`` the parameter
    covariance [EQ-MEAS-CAL-015]. The Monte Carlo check draws ``theta`` from
    ``N(theta_hat, C)`` and ``z`` from ``N(z, u_z^2)``, inverts each draw
    and reports the relative gap, so that curvature is reported, not hidden.

    Args:
        fit: The calibration fit.
        z: New indication.
        u_z: Non-negative standard uncertainty of ``z`` (independent of the
            fit).
        x_bracket: Reference-value interval searched for a unique root when
            the model has no closed inverse.
        monte_carlo_draws: ``0`` or at least 1000.
        seed: Seed, required with draws.

    Returns:
        The prediction, flagged ``extrapolated`` outside the calibrated
        range.

    Raises:
        CalibrationInversionError: If ``z`` has no unique reference value.
        ValueError: If an input is invalid or the slope ``f_x`` is zero.

    References:
        [EQ-MEAS-CAL-015], [REF-JCGM-100-2008, Section 5.1.2],
        [REF-JCGM-101-2008, Section 5.8.1].

    """
    check_seed(seed)
    zz = require_finite_real(z, name="z")
    uz = require_finite_real(u_z, name="u_z")
    if uz < 0.0:
        raise ValueError("u_z must be non-negative")
    model, theta = fit.model, fit.theta
    xhat = _invert_curve(model, theta, zz, x_bracket)
    fx = model.slope(xhat, theta)
    if fx == 0.0 or not math.isfinite(fx):
        raise ValueError("the response curve is flat at the inverse; no derivative")
    ftheta = model.gradient(xhat, theta)
    g = tuple(-v / fx for v in ftheta)
    p = len(g)
    quad = math.fsum(
        g[i] * fit.covariance[i][j] * g[j] for i in range(p) for j in range(p)
    )
    u_theta = math.sqrt(max(quad, 0.0))
    u_zp = abs(uz / fx)
    u1 = math.sqrt(u_theta**2 + u_zp**2)
    lo, hi = fit.x_range
    base = NonlinearInversePrediction(
        xhat,
        u1,
        1.0 / fx,
        g,
        u_zp,
        u_theta,
        not lo <= xhat <= hi,
        "closed-form" if model.inverse is not None else "bracketed-root",
    )
    if monte_carlo_draws == 0:
        return base
    if isinstance(monte_carlo_draws, bool) or not isinstance(monte_carlo_draws, int):
        raise TypeError("monte_carlo_draws must be an integer")
    if monte_carlo_draws < 1000:
        raise ValueError("monte_carlo_draws must be 0 or at least 1000")
    if seed is None:
        raise ValueError("a seed is required for a reproducible Monte Carlo check")
    factor = cholesky_semidefinite(tuple(tuple(r) for r in fit.covariance))
    rng = resolve_stream(seed).child("nonlinear-inverse").generator()
    values: list[float] = []
    failed = 0
    for _ in range(monte_carlo_draws):
        e = [rng.gauss(0.0, 1.0) for _ in range(p)]
        draw = [
            theta[i] + math.fsum(factor[i][j] * e[j] for j in range(i + 1))
            for i in range(p)
        ]
        try:
            values.append(
                _invert_curve(model, draw, zz + uz * rng.gauss(0.0, 1.0), x_bracket)
            )
        except CalibrationInversionError:
            failed += 1
    if len(values) < 2:
        raise ValueError("fewer than two Monte Carlo draws had a real inverse")
    m = len(values)
    mean = math.fsum(values) / m
    umc = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (m - 1))
    return NonlinearInversePrediction(
        xhat,
        u1,
        1.0 / fx,
        g,
        u_zp,
        u_theta,
        base.extrapolated,
        base.method,
        u_monte_carlo=umc,
        monte_carlo_standard_error=umc / math.sqrt(2.0 * (m - 1)),
        relative_gap=umc / u1 - 1.0 if u1 > 0.0 else None,
        draws=monte_carlo_draws,
        failed_draws=failed,
    )


# ---------------------------------------------------------------------------
# GLS line with correlated standards
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-CAL-016")
def _as_covariance(
    value: Sequence[float] | Sequence[Sequence[float]], n: int, name: str
) -> tuple[tuple[float, ...], ...]:
    """Return an ``n`` by ``n`` covariance from variances or a full matrix.

    Args:
        value: A length-``n`` sequence of variances (diagonal) or an
            ``n`` by ``n`` symmetric matrix.
        n: Number of points.
        name: Name used in error messages.

    Returns:
        The covariance as nested tuples.

    Raises:
        ValueError: If the shape is wrong, the matrix is not symmetric or has
            a negative variance.

    References:
        [EQ-MEAS-CAL-016]. No other equation is evaluated.

    """
    rows: list[tuple[float, ...]] = []
    first = value[0] if len(value) else None
    if first is not None and isinstance(first, Sequence):
        for r in value:
            assert isinstance(r, Sequence)
            rows.append(tuple(require_finite_real(v, name=name) for v in r))
        if len(rows) != n or any(len(r) != n for r in rows):
            raise ValueError(f"{name} must be {n} by {n}")
    else:
        if len(value) != n:
            raise ValueError(f"{name} must have {n} variances")
        diag = [require_finite_real(v, name=name) for v in value]
        rows = [tuple(diag[i] if i == j else 0.0 for j in range(n)) for i in range(n)]
    for i in range(n):
        if rows[i][i] < 0.0:
            raise ValueError(f"{name} has a negative variance")
        for j in range(i):
            if abs(rows[i][j] - rows[j][i]) > 1e-12 * max(
                1.0, abs(rows[i][j]), abs(rows[j][i])
            ):
                raise ValueError(f"{name} must be symmetric")
    return tuple(rows)


@_equation("EQ-MEAS-CAL-016")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.2", relation="background")
def _whitened_line(
    x: Sequence[float],
    z: Sequence[float],
    omega: tuple[tuple[float, ...], ...],
    shift: float = 0.0,
) -> tuple[float, float, float, tuple[tuple[float, float], tuple[float, float]]]:
    """Solve the GLS line for a fixed covariance by orthogonalisation.

    The columns ``x`` and ``1`` and the data ``z`` are whitened with the
    Cholesky factor of ``omega`` and the two-column system is solved by
    modified Gram-Schmidt, which avoids forming normal equations. The
    references may be given as differences ``x - shift`` from a centre, which
    keeps the two columns apart when the references share a large offset; the
    intercept and the covariance are then expressed at ``x = 0`` of the
    original references.

    Args:
        x: Reference values, or their differences from ``shift``.
        z: Indications.
        omega: Positive-definite covariance of the residuals.
        shift: Centre that was subtracted from the references (zero when
            ``x`` is the original references).

    Returns:
        ``(slope, intercept, weighted_rss, covariance)`` with the covariance
        of ``(slope, intercept)`` equal to ``(X' omega^-1 X)^-1`` for the
        original references; the intercept is the value of the fitted line at
        ``x = 0`` of the original references for the given ``z``.

    Raises:
        ValueError: If ``omega`` is not positive definite or the whitened
            columns are dependent.

    References:
        [EQ-MEAS-CAL-016], [REF-GOLUB-VANLOAN-2013, Section 5.2].

    """
    lower = cholesky(omega)
    c1 = solve_lower(lower, tuple(x))
    c2 = solve_lower(lower, (1.0,) * len(x))
    y = solve_lower(lower, tuple(z))
    r11 = math.sqrt(math.fsum(v * v for v in c1))
    if r11 == 0.0:
        raise ValueError("the reference values are not distinct under the covariance")
    q1 = [v / r11 for v in c1]
    r12 = math.fsum(a * b for a, b in zip(q1, c2, strict=True))
    w2 = [b - r12 * a for a, b in zip(q1, c2, strict=True)]
    r22 = math.sqrt(math.fsum(v * v for v in w2))
    if r22 <= 1e-14 * r11:
        raise ValueError("the reference values are not distinct under the covariance")
    q2 = [v / r22 for v in w2]
    t1 = math.fsum(a * b for a, b in zip(q1, y, strict=True))
    t2 = math.fsum(a * b for a, b in zip(q2, y, strict=True))
    b = t2 / r22
    a = (t1 - r12 * b) / r11
    rss = math.fsum(
        (yi - a * u - b * v) ** 2 for yi, u, v in zip(y, c1, c2, strict=True)
    )
    i11, i22 = 1.0 / r11, 1.0 / r22
    i12 = -r12 / (r11 * r22)
    # (R'R)^-1 = R^-1 R^-T with R^-1 = [[i11, i12], [0, i22]]; the intercept
    # at x = 0 is b - shift a, whose covariance rows are those of
    # [[1, 0], [-shift, 1]] R^-1
    va = i11 * i11 + i12 * i12
    if shift == 0.0:
        return a, b, rss, ((va, i12 * i22), (i12 * i22, i22 * i22))
    row = (-shift * i11, i22 - shift * i12)
    cab = i11 * row[0] + i12 * row[1]
    vb = row[0] * row[0] + row[1] * row[1]
    return a, b - shift * a, rss, ((va, cab), (cab, vb))


@dataclass(frozen=True)
class CorrelatedStandardsFit:
    """A straight-line fit with correlated standards.

    Args:
        line: The fit as a
        :class:`~uncertis.measurement.calibration.calibration.StraightLineFit`
            (``method="gls"``, ``standard_error_convention="known-covariance"``;
            ``scaled_covariance`` is multiplied by ``S / (n - 2)``).
        effective_covariance: ``Sz + a^2 Sx`` at the fitted slope.
        correlated: Whether a non-zero reference covariance was used.

    References:
        [EQ-MEAS-CAL-016].

    """

    line: StraightLineFit
    effective_covariance: tuple[tuple[float, ...], ...]
    correlated: bool


@_equation("EQ-MEAS-CAL-016")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 6.1, pp. 304-309",
    review="equation_read",
    relation="background",
    note=(
        "Gives covarianced or weighted least squares via transformation to "
        "Euclidean least squares."
    ),
)
@_source("REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.gls_line",
    operation="measurement.calibration.correlated_standards_line_fit",
)
def gls_line(
    x: Sequence[float],
    z: Sequence[float],
    covariance_z: Sequence[float] | Sequence[Sequence[float]],
    covariance_x: Sequence[float] | Sequence[Sequence[float]] | None = None,
    *,
    tolerance: float = 1e-13,
) -> CorrelatedStandardsFit:
    """Fit ``z = a x + b`` by generalised least squares with correlated standards.

    The reference values ``x`` are estimates of latent values with
    covariance ``Sx`` (a full matrix, so that standards shared across
    levels are represented); the indications carry covariance ``Sz``. Profiling
    out the latent reference values leaves the objective
    ``S(a, b) = r' (Sz + a^2 Sx)^-1 r`` with ``r = z - a x - b``
    [EQ-MEAS-CAL-016]. Without ``Sx`` the problem is linear and ``a, b`` are
    the GLS solution (weighted least squares for a diagonal ``Sz``);
    otherwise ``S`` is minimised over ``(a, b)`` by Levenberg-Marquardt
    started at that solution. ``S`` does not depend on the units of ``x`` and
    ``z``, but the tests of the solver do (a slope of ``1e-9`` beside an
    intercept of order one is not resolved), so the minimisation runs on
    ``x`` and ``z`` divided by exact powers of two that bring both to unit
    size, and the result is scaled back. The reported covariance is the
    effective-variance
    one, ``(X' Omega^-1 X)^-1`` at the fitted ``Omega``; it ignores the
    dependence of ``Omega`` on ``a`` and is exact when ``Sx = 0``. Cross
    covariance between ``x`` and ``z`` errors is not modelled.

    Args:
        x: Reference values (at least three, distinct).
        z: Indications.
        covariance_z: Variances (diagonal) or a full covariance of the
            indication errors; must be positive definite.
        covariance_x: Variances or a full covariance of the reference
            errors, or ``None`` for exact references.
        tolerance: Levenberg-Marquardt tolerance.

    Returns:
        The fit with the covariance in the known-covariance convention and
        the one scaled by ``S / (n - 2)``.

    Raises:
        ValueError: If a covariance is invalid or the data are degenerate.

    References:
        [EQ-MEAS-CAL-016], [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004],
        [REF-GOLUB-VANLOAN-2013, Section 6.1, pp. 304-309].

    """
    known_number(tolerance, "tolerance")
    xs = tuple(require_finite_real(v, name="x") for v in x)
    zs = tuple(require_finite_real(v, name="z") for v in z)
    n = len(xs)
    if len(zs) != n or n < 3:
        raise ValueError("x and z need the same length, at least three points")
    sz = _as_covariance(covariance_z, n, "covariance_z")
    sx = (
        None
        if covariance_x is None
        else _as_covariance(covariance_x, n, "covariance_x")
    )
    correlated = sx is not None and any(v != 0.0 for r in sx for v in r)

    def omega(a: float) -> tuple[tuple[float, ...], ...]:
        """Return ``Sz + a^2 Sx``.

        Args:
            a: Slope.

        Returns:
            The effective covariance.

        References:
            [EQ-MEAS-CAL-016].

        """
        if sx is None:
            return sz
        a2 = a * a
        return tuple(
            tuple(sz[i][j] + a2 * sx[i][j] for j in range(n)) for i in range(n)
        )

    cx, dxs = _offset_split(xs)
    cz, dzs = _offset_split(zs)
    a, b, rss, cov = _whitened_line(dxs, dzs, sz, cx)
    iterations = 0
    converged = True
    if correlated:
        assert sx is not None
        # Exact powers of two: the scaled problem has the same objective, and
        # problems that differ by such units map to the same scaled problem.
        unit_x = math.ldexp(1.0, math.frexp(max(abs(v) for v in dxs))[1])
        unit_z = math.ldexp(
            1.0,
            math.frexp(
                max(
                    max(abs(v) for v in dzs),
                    math.sqrt(max(sz[i][i] for i in range(n))),
                )
            )[1],
        )
        us = tuple(v / unit_x for v in dxs)
        vs = tuple(v / unit_z for v in dzs)
        sz_unit = tuple(tuple(v / unit_z / unit_z for v in row) for row in sz)
        sx_unit = tuple(tuple(v / unit_x / unit_x for v in row) for row in sx)

        def residual(theta: Sequence[float]) -> list[float]:
            """Return the whitened residuals at ``(a, b)`` in the scaled units.

            Args:
                theta: ``(a, b)`` of the scaled problem.

            Returns:
                ``L^-1 (z - a x - b)`` with ``L L' = Sz + a^2 Sx``.

            References:
                [EQ-MEAS-CAL-016].

            """
            a2 = theta[0] * theta[0]
            lower = cholesky(
                tuple(
                    tuple(sz_unit[i][j] + a2 * sx_unit[i][j] for j in range(n))
                    for i in range(n)
                )
            )
            return list(
                solve_lower(
                    lower,
                    tuple(
                        vi - theta[0] * ui - theta[1]
                        for ui, vi in zip(us, vs, strict=True)
                    ),
                )
            )

        slope_unit = unit_z / unit_x
        result = least_squares(
            residual,
            [a / slope_unit, (b + cx * a) / unit_z],
            tolerance=tolerance,
            max_iterations=200,
        )
        a = result.x[0] * slope_unit
        centred_intercept = result.x[1] * unit_z
        iterations, converged = result.iterations, result.converged
        a, b, rss, cov = (
            a,
            centred_intercept - cx * a,
            2.0 * result.cost,
            _whitened_line(dxs, dzs, omega(a), cx)[3],
        )
    b += cz
    om = omega(a)
    k = rss / (n - 2)
    line = StraightLineFit(
        "gls",
        a,
        b,
        cov,
        "known-covariance",
        rss,
        n - 2,
        scaled_covariance=(
            (cov[0][0] * k, cov[0][1] * k),
            (cov[1][0] * k, cov[1][1] * k),
        ),
        iterations=iterations,
        converged=converged,
        n=n,
    )
    return CorrelatedStandardsFit(line, om, correlated)


@dataclass(frozen=True)
class CorrelatedStandardsStudy:
    """Effect of correlated standards on the inverse-prediction uncertainty.

    Args:
        correlated: Fit that uses the full reference covariance.
        independent: Fit that keeps only the reference variances.
        inverse_correlated: Inverse prediction from ``correlated``.
        inverse_independent: Inverse prediction from ``independent``.
        uncertainty_ratio: ``u(x; correlated) / u(x; independent)``.

    References:
        [EQ-MEAS-CAL-016], [EQ-MEAS-CAL-004].

    """

    correlated: CorrelatedStandardsFit
    independent: CorrelatedStandardsFit
    inverse_correlated: InversePrediction
    inverse_independent: InversePrediction
    uncertainty_ratio: float


@_equation("EQ-MEAS-CAL-004")
@_equation("EQ-MEAS-CAL-016")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 5.2.2 and 5.2.4, Eq. (16)",
    review="locator_checked",
    relation="background",
    note=(
        "Explains why shared standards introduce covariance and how it changes "
        "propagated uncertainty."
    ),
)
@_scientific_method(
    "uncertis.correlated_standards_study",
    operation="measurement.calibration.inverse_uncertainty_comparison",
)
def correlated_standards_study(
    x: Sequence[float],
    z: Sequence[float],
    covariance_x: Sequence[Sequence[float]],
    covariance_z: Sequence[float] | Sequence[Sequence[float]],
    z_new: float,
    u_z_new: float,
    *,
    monte_carlo_draws: int = 0,
    seed: int | RandomStream | None = None,
) -> CorrelatedStandardsStudy:
    """Compare inverse-prediction uncertainty with and without correlation.

    Fits the line twice, with the full reference covariance and with only
    its diagonal, and inverts both for the same new indication. A shared
    standard error does not average away with the number of levels; the
    ratio shows how much the independence assumption understates it
    [EQ-MEAS-CAL-016].

    Args:
        x: Reference values.
        z: Indications.
        covariance_x: Full reference covariance.
        covariance_z: Indication variances or covariance.
        z_new: New indication.
        u_z_new: Its standard uncertainty.
        monte_carlo_draws: Passed to :func:`inverse_prediction`.
        seed: Seed for the Monte Carlo check.

    Returns:
        Both fits and inversions with the uncertainty ratio.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-016], [EQ-MEAS-CAL-004], [REF-JCGM-100-2008, Sections 5.2.2 and
        5.2.4, Eq. (16); Section H.3].

    """
    n = len(x)
    full = _as_covariance(covariance_x, n, "covariance_x")
    diag = tuple(full[i][i] for i in range(n))
    fc = gls_line(x, z, covariance_z, full)
    fi = gls_line(x, z, covariance_z, diag)

    def invert(fit: CorrelatedStandardsFit) -> InversePrediction:
        """Invert one fit for the new indication.

        Args:
            fit: The fit.

        Returns:
            The inverse prediction.

        References:
            [EQ-MEAS-CAL-004].

        """
        cov = fit.line.covariance
        assert cov is not None
        return inverse_prediction(
            fit.line.slope,
            fit.line.intercept,
            cov,
            z_new,
            u_z_new,
            monte_carlo_draws=monte_carlo_draws,
            seed=seed,
        )

    ic, ii = invert(fc), invert(fi)
    return CorrelatedStandardsStudy(fc, fi, ic, ii, ic.u_first_order / ii.u_first_order)


# ---------------------------------------------------------------------------
# Single-use and multiple-use inverse intervals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationInterval:
    """An inverse-prediction interval for a straight-line calibration.

    Args:
        x: Point estimate ``(z - b) / a``.
        lower: Lower limit, ``-inf`` when not bounded below.
        upper: Upper limit, ``inf`` when not bounded above.
        bounded: Whether both limits are finite. When ``False`` the interval
            is reported as "not bounded at the requested level"; ``lower``
            and ``upper`` then describe a superset of the true set.
        shape: ``"bounded"`` or, for single-use, the Fieller shape
            (``"single_ray"``, ``"two_rays"``, ``"whole_line"``);
            ``"unbounded"`` for multiple-use.
        procedure: Name of the construction.
        guarantee: What the confidence statement covers.
        multiple_use: ``(P, alpha)`` or ``None``.
        confidence: Confidence ``1 - alpha`` (single-use: the level).
        fieller: The exact Fieller set for single-use intervals.
        half_width_factors: Multiple-use ``(c_band, c_sigma)`` so that the
            band half-width at ``x`` is ``s (c_band sqrt(h(x)) + c_sigma)``.
        extrapolated: Whether ``x`` is outside the calibrated range.
        dof: Residual degrees of freedom.

    References:
        [EQ-MEAS-CAL-017], [REF-SCHEFFE-1973],
        [REF-LIEBERMAN-MILLER-HAMILTON-1967].

    """

    x: float
    lower: float
    upper: float
    bounded: bool
    shape: str
    procedure: str
    guarantee: str
    multiple_use: tuple[float, float] | None
    confidence: float
    fieller: FiellerSet | None
    half_width_factors: tuple[float, float] | None
    extrapolated: bool
    dof: int


@_equation("EQ-MEAS-CAL-017")
@_source("REF-BRENT-1973", where="Chapter 4", relation="background")
def _chi_square_lower_quantile(probability: float, dof: float) -> float:
    """Return ``q`` with ``P(chi2_dof <= q) = probability``.

    Args:
        probability: Level in ``(0, 1)``.
        dof: Positive degrees of freedom.

    Returns:
        The quantile, by bracketed Brent inversion of the survival function.

    References:
        [EQ-MEAS-CAL-017], [REF-BRENT-1973, Chapter 4].

    """
    hi = max(dof, 1.0)
    while 1.0 - chi_square_sf(hi, dof) < probability:
        hi *= 2.0
    return brent_root(
        lambda q: 1.0 - chi_square_sf(q, dof) - probability, 0.0, hi, tolerance=1e-13
    ).root


@_equation("EQ-MEAS-CAL-017")
@_source("REF-FIELLER-1954", where=None, relation="background")
@_source("REF-LIEBERMAN-MILLER-HAMILTON-1967", where=None, relation="background")
@_source("REF-OSBORNE-1991", where=None, relation="background")
@_source("REF-SCHEFFE-1973", where=None, relation="background")
@_scientific_method(
    "uncertis.calibration_inverse_interval",
    operation="measurement.calibration.inverse_prediction_interval",
)
def calibration_inverse_interval(
    x: Sequence[float],
    z: Sequence[float],
    z_new: float,
    *,
    level: float = 0.95,
    multiple_use: tuple[float, float] | None = None,
    new_replicates: int = 1,
) -> CalibrationInterval:
    """Return a single-use or multiple-use inverse interval for a line.

    **Single use** (``multiple_use=None``): the classical interval
    ``{x0 : |z0 - yhat(x0)| <= t s sqrt(1/m + h(x0))}`` with
    ``h(x0) = 1/n + (x0 - xbar)^2 / Sxx`` and ``t`` the Student-t quantile
    with ``n - 2`` degrees of freedom. It has exact confidence ``level`` for
    ONE future indication at an unknown, fixed ``x0``; it is the Fieller set
    of ``(z0 - ybar) / a`` and can be unbounded.

    **Multiple use** (``multiple_use=(P, alpha)``): for an unlimited number of
    future indications from the same calibration, the interval is
    ``{x0 : |z0 - yhat(x0)| <= s (c_band sqrt(h(x0)) + c_sigma)}`` with
    ``c_band = sqrt(2 F_(2, nu; 1 - alpha/2))`` (Working-Hotelling band for
    the line, simultaneous in ``x0``) and
    ``c_sigma = z_((1 + P)/2) sqrt(nu / chi2_(nu; alpha/2)) / sqrt(m)`` (an
    upper confidence bound of level ``1 - alpha/2`` on the error standard
    deviation). By Bonferroni, with confidence at least ``1 - alpha`` over
    the calibration experiment, at least a proportion ``P`` of all future
    intervals contain their true reference values, whatever the distribution
    of the future reference values. It is a conservative Scheffe-type
    construction in the family of Lieberman, Miller and Hamilton, NOT their
    exact interval and not a promise that every interval covers
    [EQ-MEAS-CAL-017].

    The limits in ``x`` do not depend on the unit of the indications: they
    are computed on indications rescaled by an exact power of two when those
    lie outside the range ``1e-50`` to ``1e50``, and on the references
    centred at their mean, so a large common offset of the references costs no
    digits.

    Args:
        x: Calibration reference values (exact, at least three).
        z: Calibration indications.
        z_new: The new indication (mean of ``new_replicates`` readings).
        level: Confidence of the single-use interval, in ``(0, 1)``.
        multiple_use: ``(P, alpha)``, both in ``(0, 1)``, or ``None``.
        new_replicates: Number ``m`` of readings averaged in ``z_new``.

    Returns:
        The interval with its procedure and guarantee stated. Never
        truncated: an unbounded set has ``bounded=False``.

    Raises:
        ValueError: If an input is invalid, the fit is exact (``n = 2``
            equivalent), the slope is zero, or the leading coefficient of the
            single-use Fieller set (in squared response units per squared
            reference unit) is not representable at the scale of the
            indications.

    References:
        [EQ-MEAS-CAL-017], [REF-SCHEFFE-1973],
        [REF-LIEBERMAN-MILLER-HAMILTON-1967], [REF-OSBORNE-1991],
        [REF-FIELLER-1954].

    """
    known_number(level, "level")
    xs = tuple(require_finite_real(v, name="x") for v in x)
    zs = tuple(require_finite_real(v, name="z") for v in z)
    z0 = require_finite_real(z_new, name="z_new")
    if isinstance(new_replicates, bool) or not isinstance(new_replicates, int):
        raise TypeError("new_replicates must be an integer")
    if new_replicates < 1:
        raise ValueError("new_replicates must be at least one")
    # the interval in x does not depend on the unit of the indications: rescale
    # them by an exact power of two when they lie outside an ordinary range
    exponent = _power_of_two_exponent((*zs, z0))
    zs = _scale_values(zs, exponent)
    z0 = _scale_values((z0,), exponent)[0]
    fit = ols_line(xs, zs)
    n, nu = len(xs), len(xs) - 2
    if fit.slope == 0.0:
        raise ValueError("a zero slope cannot be inverted")
    # reference values are handled as differences from their rounded mean cx
    cx, dx = _offset_split(xs)
    xbar = math.fsum(dx) / n
    ybar = math.fsum(zs) / n
    sxx = math.fsum((v - xbar) ** 2 for v in dx)
    s2 = fit.objective / nu
    s = math.sqrt(s2)
    a = fit.slope
    m = new_replicates
    xhat = xbar + (z0 - ybar) / a
    extrapolated = not min(dx) <= xhat <= max(dx)
    if multiple_use is None:
        lv = require_finite_real(level, name="level")
        if not 0.0 < lv < 1.0:
            raise ValueError("level must lie strictly between zero and one")
        t = student_t_quantile(0.5 * (1.0 + lv), nu)
        fs = fieller_set(z0 - ybar, a, s2 * (1.0 / m + 1.0 / n), s2 / sxx, 0.0, t)
        lower, upper = -math.inf, math.inf
        if fs.shape == "bounded":
            lower, upper = cx + (xbar + fs.bounds[0]), cx + (xbar + fs.bounds[1])
        elif fs.shape == "single_ray":
            r = cx + (xbar + fs.bounds[0])
            lower, upper = (r, math.inf) if fs.ray_direction > 0 else (-math.inf, r)
        if exponent != 0:
            fs = replace(
                fs,
                leading_coefficient=_unscale(
                    fs.leading_coefficient,
                    2 * exponent,
                    "the leading coefficient of the Fieller set",
                ),
            )
        return CalibrationInterval(
            cx + xhat,
            lower,
            upper,
            fs.shape == "bounded",
            fs.shape,
            "single-use classical inverse interval (Fieller set)",
            "confidence "
            f"{lv:g} that the interval for ONE future indication contains its "
            "reference value; repeated use gives no joint guarantee",
            None,
            lv,
            fs,
            None,
            extrapolated,
            nu,
        )
    p_cov, alpha = multiple_use
    p_cov = require_finite_real(p_cov, name="P")
    alpha = require_finite_real(alpha, name="alpha")
    if not (0.0 < p_cov < 1.0 and 0.0 < alpha < 1.0):
        raise ValueError("P and alpha must lie strictly between zero and one")
    a1 = 0.5 * alpha
    # F_(2, nu; 1 - a1) has the closed form (nu / 2) (a1^(-2/nu) - 1)
    c_band = math.sqrt(2.0 * (nu / 2.0) * (a1 ** (-2.0 / nu) - 1.0))
    c_sigma = (
        _STANDARD.inv_cdf(0.5 * (1.0 + p_cov))
        * math.sqrt(nu / _chi_square_lower_quantile(a1, nu))
        / math.sqrt(m)
    )

    def gap(x0: float) -> float:
        """Return ``|z0 - yhat(x0)| - k(x0)``; non-positive inside the set.

        Args:
            x0: Candidate reference value.

        Returns:
            The signed distance of the indication from the band edge.

        References:
            [EQ-MEAS-CAL-017].

        """
        h = 1.0 / n + (x0 - xbar) ** 2 / sxx
        return abs(z0 - (ybar + a * (x0 - xbar))) - s * (
            c_band * math.sqrt(h) + c_sigma
        )

    limits: list[float] = []
    bounded = abs(a) > s * c_band / math.sqrt(sxx)
    if bounded:
        for direction in (-1.0, 1.0):
            step = max(abs(xhat - xbar), math.sqrt(sxx / n), 1e-12)
            hi = xhat + direction * step
            for _ in range(200):
                if gap(hi) > 0.0:
                    break
                step *= 2.0
                hi = xhat + direction * step
            else:
                bounded = False
                break
            limits.append(brent_root(gap, xhat, hi, tolerance=1e-13).root)
    lower, upper = (
        (cx + limits[0], cx + limits[1]) if bounded else (-math.inf, math.inf)
    )
    return CalibrationInterval(
        cx + xhat,
        lower,
        upper,
        bounded,
        "bounded" if bounded else "unbounded",
        "multiple-use interval: Working-Hotelling band plus chi-square bound "
        "on sigma (conservative Scheffe-type, Bonferroni split alpha/2)",
        f"with confidence at least {1.0 - alpha:g} over the calibration, at "
        f"least a proportion {p_cov:g} of an unlimited number of future "
        "intervals contain their reference values; not every interval is "
        "guaranteed to cover",
        (p_cov, alpha),
        1.0 - alpha,
        None,
        (c_band, c_sigma),
        extrapolated,
        nu,
    )


# ---------------------------------------------------------------------------
# Calibration design
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-CAL-018")
@_source("REF-OSBORNE-1991", where=None, relation="background")
@_scientific_method(
    "uncertis.design_variance_factor",
    operation="measurement.calibration.inverse_prediction_variance_factor",
)
def design_variance_factor(
    levels: Sequence[float], x0: float, *, new_replicates: int = 1
) -> float:
    """Return the first-order inverse-prediction variance factor of a design.

    ``u^2(x0_hat) = (sigma^2 / a^2) V`` with
    ``V = 1/m + 1/n + (x0 - xbar)^2 / Sxx`` for the reference ``levels``
    (replicates repeated), a straight-line fit and ``m`` new readings
    [EQ-MEAS-CAL-018].

    Args:
        levels: Reference values of the ``n`` calibration runs (at least two
            distinct).
        x0: Target reference level.
        new_replicates: Number ``m`` of new readings.

    Returns:
        ``V``.

    Raises:
        ValueError: If the levels are not at least two distinct values.

    References:
        [EQ-MEAS-CAL-018], [REF-OSBORNE-1991].

    """
    ls = tuple(require_finite_real(v, name="levels") for v in levels)
    t = require_finite_real(x0, name="x0")
    if len(ls) < 2 or max(ls) == min(ls):
        raise ValueError("at least two distinct levels are required")
    if new_replicates < 1:
        raise ValueError("new_replicates must be at least one")
    n = len(ls)
    xbar = math.fsum(ls) / n
    sxx = math.fsum((v - xbar) ** 2 for v in ls)
    return 1.0 / new_replicates + 1.0 / n + (t - xbar) ** 2 / sxx


@dataclass(frozen=True)
class LineCalibrationDesign:
    """Placement of straight-line calibration levels for one target level.

    Args:
        x0: Target reference level.
        lower: Lower end of the calibrated range.
        upper: Upper end.
        n: Number of calibration runs.
        new_replicates: Number of new readings.
        scaled_target: ``u0 = (2 x0 - lower - upper) / (upper - lower)``.
        optimal_mass_upper: Continuous c-optimal mass at ``upper`` for
            end-point designs, ``(1 + u0) / 2``.
        optimal_factor: Mean-prediction factor ``1`` at that mass.
        equal_split_factor: ``1 + u0^2`` for equal masses at the two ends.
        information_determinant: ``1 - u0^2``, the determinant of the
            normalised information matrix at the c-optimal masses.
        runs_at_upper: Best integer split (runs at ``upper``, rest at
            ``lower``).
        integer_factor: Mean-prediction factor of that split.
        inverse_factor: ``1/m + integer_factor / n``, the factor of
            ``sigma^2 / a^2`` for the first-order ``u^2(x0_hat)``.
        two_point_inverse_factor: ``1/m + (1 + u0^2) / 2``, the factor of the
            two-run design with one run at each end (no residual degree of
            freedom).
        residual_dof: ``n - 2``.
        lack_of_fit_testable: ``False`` for any end-point-only design.

    References:
        [EQ-MEAS-CAL-018], [REF-OSBORNE-1991].

    """

    x0: float
    lower: float
    upper: float
    n: int
    new_replicates: int
    scaled_target: float
    optimal_mass_upper: float
    optimal_factor: float
    equal_split_factor: float
    information_determinant: float
    runs_at_upper: int
    integer_factor: float
    inverse_factor: float
    two_point_inverse_factor: float
    residual_dof: int
    lack_of_fit_testable: bool


@_equation("EQ-MEAS-CAL-018")
@_source("REF-OSBORNE-1991", where=None, relation="background")
@_scientific_method(
    "uncertis.line_calibration_design",
    operation="measurement.calibration.design_for_inverse_prediction",
)
def line_calibration_design(
    x0: float,
    lower: float,
    upper: float,
    n: int,
    *,
    new_replicates: int = 1,
) -> LineCalibrationDesign:
    """Place end-point calibration runs to minimise ``u(x0_hat)``.

    On the range scaled to ``[-1, 1]`` with target ``u0``, a design with mass
    ``w`` at ``+1`` has mean ``m1 = 2 w - 1`` and the variance factor of the
    predicted line at ``u0`` is ``1 + (u0 - m1)^2 / (1 - m1^2)``. It is
    minimised, with value 1, at ``m1 = u0``, i.e. masses ``(1 +- u0) / 2``;
    equal masses give ``1 + u0^2`` [EQ-MEAS-CAL-018]. For ``n`` runs the best
    integer split is found by enumeration and the two-run design (one run at
    each end) is reported. End-point-only designs cannot test linearity and
    leave ``n - 2`` degrees of freedom: add interior levels and replicates
    for lack of fit and pure error.

    Args:
        x0: Target reference level inside ``[lower, upper]``.
        lower: Lower end of the range.
        upper: Upper end, greater than ``lower``.
        n: Number of calibration runs (at least two).
        new_replicates: Number of new readings.

    Returns:
        The design summary.

    Raises:
        ValueError: If the target is outside the range or an input is
            invalid.

    References:
        [EQ-MEAS-CAL-018], [REF-OSBORNE-1991].

    """
    t = require_finite_real(x0, name="x0")
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer of at least two")
    if isinstance(new_replicates, bool) or new_replicates < 1:
        raise ValueError("new_replicates must be at least one")
    if not hi > lo:
        raise ValueError("upper must exceed lower")
    if not lo <= t <= hi:
        raise ValueError("the target lies outside the range: that is extrapolation")
    u0 = (2.0 * t - lo - hi) / (hi - lo)

    def factor(runs_upper: int) -> float:
        """Return the mean-prediction factor for ``runs_upper`` runs at the top.

        Args:
            runs_upper: Number of runs at ``upper``, between 1 and ``n - 1``.

        Returns:
            ``1 + (u0 - m1)^2 / (1 - m1^2)`` with ``m1 = 2 runs_upper / n - 1``.

        References:
            [EQ-MEAS-CAL-018].

        """
        m1 = 2.0 * runs_upper / n - 1.0
        return 1.0 + (u0 - m1) ** 2 / (1.0 - m1 * m1)

    best = min(range(1, n), key=factor)
    f_best = factor(best)
    m = new_replicates
    return LineCalibrationDesign(
        t,
        lo,
        hi,
        n,
        m,
        u0,
        0.5 * (1.0 + u0),
        1.0,
        1.0 + u0 * u0,
        1.0 - u0 * u0,
        best,
        f_best,
        1.0 / m + f_best / n,
        1.0 / m + (1.0 + u0 * u0) / 2.0,
        n - 2,
        False,
    )
