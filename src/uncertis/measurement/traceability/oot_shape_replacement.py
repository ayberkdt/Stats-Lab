"""A covariate effect on the Weibull shape and replacement at an age by profile.

Two extensions of :mod:`uncertis.measurement.traceability.oot_covariates_modes` and
:mod:`uncertis.measurement.traceability.oot_noisy_replacement`. A record says that the
crossing of the tolerance lies in ``(L, R]`` between two checks (``R = inf``:
still in tolerance at ``L``; ``L = R``: an exactly known time).

Covariates on the scale and on the shape:

- :func:`fit_shape_covariate_weibull` is the maximum-likelihood fit of
  ``X_i ~ Weibull(eta_i, beta_i)`` with ``log eta_i = mu + z_i' gamma`` and
  ``log beta_i = rho + w_i' delta``, so that a covariate can change the
  spread of the times to out-of-tolerance as well as their level
  [EQ-MEAS-TRC-080]; entries of ``gamma`` and of ``delta`` can be held at
  given values, and with ``delta`` held at zero the fit is that of
  :func:`uncertis.measurement.traceability.oot_covariates_modes.fit_covariate_weibull`;
- :func:`shape_covariate_weibull_loglikelihood` and
  :func:`shape_covariate_weibull_scores` are the log-likelihood and its exact
  scores, :func:`shape_covariate_weibull_information` is the observed
  information built from the exact second derivatives of each record in
  ``(mu_i, rho_i)`` [EQ-MEAS-TRC-081].

Age replacement for known covariates:

- :func:`covariate_replacement_age` is the optimal age and cost rate of
  :func:`uncertis.measurement.traceability.oot_noisy_replacement.optimal_replacement_age`
  for the scale and shape of one covariate profile of a fitted model
  [EQ-MEAS-TRC-082], with the first-order standard errors of the optimal
  age and of the cost rate from the parameter covariance [EQ-MEAS-TRC-083];
- :func:`covariate_replacement_ages` does it for several profiles.

Assumptions:
    Independent instruments and checks that do not depend on the unobserved
    crossing; a Weibull law whose log scale and log shape are linear in fixed
    covariates; for the replacement a replacement that restores the
    as-adjusted state, costs and downtimes that do not depend on the profile
    or the age, and a parameter covariance that is accurate enough for a
    first-order propagation.

Common pitfalls:
    - A shape covariate needs records on both sides of the crossing: with
      few failures the shape coefficients are hardly determined and their
      standard errors are large. Test them against the held fit before
      keeping them.
    - The intercept ``rho`` is the log shape at ``w = 0`` and ``mu`` the log
      scale at ``z = 0``; centre the covariates at a typical instrument.
      Identical columns in ``z`` and ``w`` are allowed but correlated.
    - With a shape of at most one and no failure-consequence cost the best
      policy is to run to failure; the optimal age is then infinite and has
      no standard error. With the shape coefficients near the boundary the
      optimal age of a profile can switch between a finite age and infinity
      within the uncertainty of the fit.
    - The standard error of the optimal age is first order in the parameter
      covariance and ignores the uncertainty of the costs; it is not a
      confidence interval for an age whose minimum is flat.
    - A recommendation is for a person to review; the model says nothing
      about profiles outside the range of the covariates observed.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-043],
    [EQ-MEAS-TRC-044], [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-080],
    [EQ-MEAS-TRC-081], [EQ-MEAS-TRC-082], [EQ-MEAS-TRC-083].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.traceability.oot_covariates_modes import (
    _covariance,
    _maximize,
)
from uncertis.measurement.traceability.oot_interval_brownian import (
    IntervalOotRecord,
    _term,
    fit_interval_weibull,
)
from uncertis.measurement.traceability.oot_noisy_replacement import (
    AgeReplacementCosts,
    OptimalReplacementAge,
    optimal_replacement_age,
)

__all__ = [
    "CovariateReplacementAge",
    "ShapeCovariateWeibullFit",
    "covariate_replacement_age",
    "covariate_replacement_ages",
    "fit_shape_covariate_weibull",
    "shape_covariate_weibull_information",
    "shape_covariate_weibull_loglikelihood",
    "shape_covariate_weibull_scores",
]

Matrix = tuple[tuple[float, ...], ...]

_RHO_LIMIT = 40.0


@_equation("EQ-MEAS-TRC-080")
def _positive(value: float, name: str) -> float:
    """Validate a finite positive number.

    Args:
        value: Candidate value.
        name: Name used in the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not finite and positive.

    References:
        [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


# ------------------------------------------------------ covariates on scale and shape

_Bounds = list[tuple[float, float, float, float]]
_Design = list[tuple[float, ...]]


@_equation("EQ-MEAS-TRC-080")
def _columns(
    rows: Sequence[Sequence[float]] | None, n: int, name: str
) -> tuple[_Design, int]:
    """Validate one covariate matrix, which may have no column.

    Args:
        rows: One covariate vector per record, or ``None`` for no covariate.
        n: Number of records.
        name: Name used in the error message.

    Returns:
        The rows as float tuples and the number of columns.

    Raises:
        ValueError: If the number of rows is wrong, the rows are ragged or an
            entry is not finite.

    References:
        [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

    """
    if rows is None:
        return [() for _ in range(n)], 0
    if len(rows) != n:
        raise ValueError(f"one {name} vector per record is required")
    out = [tuple(require_finite_real(v, name=name) for v in row) for row in rows]
    k = len(out[0])
    if any(len(row) != k for row in out):
        raise ValueError(f"{name} vectors must have equal length")
    return out, k


@_equation("EQ-MEAS-TRC-080")
def _prepare(
    records: Sequence[IntervalOotRecord],
    scale_covariates: Sequence[Sequence[float]] | None,
    shape_covariates: Sequence[Sequence[float]] | None,
) -> tuple[_Bounds, _Design, _Design]:
    """Validate and unpack records and the two covariate matrices.

    Args:
        records: Interval records.
        scale_covariates: Covariates ``z_i`` of the log scale, or ``None``.
        shape_covariates: Covariates ``w_i`` of the log shape, or ``None``.

    Returns:
        ``(bounds, z, w)`` with ``(lower, upper, log lower, log upper)`` per
        record.

    Raises:
        ValueError: If there are no records or the covariates are invalid.

    References:
        [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

    """
    if not records:
        raise ValueError("at least one record is required")
    n = len(records)
    z, _ = _columns(scale_covariates, n, "scale covariate")
    w, _ = _columns(shape_covariates, n, "shape covariate")
    bounds = [
        (
            r.lower,
            r.upper,
            math.log(r.lower) if r.lower > 0.0 else -math.inf,
            math.log(r.upper) if not math.isinf(r.upper) else math.inf,
        )
        for r in records
    ]
    return bounds, z, w


@_equation("EQ-MEAS-TRC-080")
def _dims(z: _Design, w: _Design) -> tuple[int, int]:
    """Return the numbers of scale and shape covariates.

    Args:
        z: Scale covariate rows.
        w: Shape covariate rows.

    Returns:
        ``(k, m)``.

    References:
        [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

    """
    return len(z[0]), len(w[0])


@_equation("EQ-MEAS-TRC-080")
def _linear(
    theta: Sequence[float], k: int, z: tuple[float, ...], w: tuple[float, ...]
) -> tuple[float, float]:
    """Return ``(mu_i, rho_i)`` of one record.

    Args:
        theta: ``(mu, gamma_1..gamma_k, rho, delta_1..delta_m)``.
        k: Number of scale covariates.
        z: Scale covariates of the record.
        w: Shape covariates of the record.

    Returns:
        ``mu + z' gamma`` and ``rho + w' delta``.

    References:
        [EQ-MEAS-TRC-080].

    """
    mu_i = theta[0] + sum(c * v for c, v in zip(theta[1 : 1 + k], z, strict=True))
    rho_i = theta[1 + k] + sum(c * v for c, v in zip(theta[2 + k :], w, strict=True))
    return mu_i, rho_i


@_equation("EQ-MEAS-TRC-080")
def _shape_eval(
    bounds: _Bounds, z: _Design, w: _Design, theta: Sequence[float]
) -> tuple[float, list[float]]:
    """Return the log-likelihood and the scores in ``theta``.

    Args:
        bounds: Record bounds with their logarithms.
        z: Scale covariate rows.
        w: Shape covariate rows.
        theta: ``(mu, gamma, rho, delta)``.

    Returns:
        ``(ell, scores)``; with ``s_i = d ell_i / d mu_i`` and
        ``r_i = d ell_i / d rho_i`` the scores are ``sum s_i (1, z_i)`` and
        ``sum r_i (1, w_i)`` (derived here from the record scores of
        :func:`uncertis.measurement.traceability.oot_interval_brownian._term`). A record
        with ``|rho_i|`` above 40 or an overflow in its term gives ``-inf``.

    References:
        [EQ-MEAS-TRC-080].

    """
    k, m = _dims(z, w)
    ell = 0.0
    g = [0.0] * (k + m + 2)
    for (lo, hi, log_lo, log_hi), zi, wi in zip(bounds, z, w, strict=True):
        mu_i, rho_i = _linear(theta, k, zi, wi)
        if abs(rho_i) > _RHO_LIMIT:
            return -math.inf, [0.0] * len(g)
        try:
            a, s_i, r_i = _term(lo, hi, log_lo, log_hi, mu_i, math.exp(rho_i))
        except OverflowError:
            return -math.inf, [0.0] * len(g)
        ell += a
        g[0] += s_i
        for j in range(k):
            g[1 + j] += s_i * zi[j]
        g[1 + k] += r_i
        for j in range(m):
            g[2 + k + j] += r_i * wi[j]
    return ell, g


@_equation("EQ-MEAS-TRC-081")
def _record_hessian(
    lo: float, hi: float, log_lo: float, log_hi: float, mu_i: float, rho_i: float
) -> tuple[float, float, float]:
    """Return the second derivatives of one record in ``(mu_i, rho_i)``.

    Args:
        lo: Lower bound.
        hi: Upper bound.
        log_lo: Natural log of the lower bound.
        log_hi: Natural log of the upper bound.
        mu_i: Log scale of the record.
        rho_i: Log shape of the record.

    Returns:
        ``(h_mm, h_mr, h_rr)``: central differences with step ``1e-5`` of
        the exact record scores of
        :func:`uncertis.measurement.traceability.oot_interval_brownian._term`, with the
        cross term symmetrized.

    References:
        [EQ-MEAS-TRC-081].

    """
    h = 1e-5

    def scores(m: float, r: float) -> tuple[float, float]:
        """Return the record scores ``(d/d mu, d/d rho)``.

        Args:
            m: Log scale.
            r: Log shape.

        Returns:
            The two scores.

        References:
            [EQ-MEAS-TRC-081].

        """
        _, s, t = _term(lo, hi, log_lo, log_hi, m, math.exp(r))
        return s, t

    s_up, t_up = scores(mu_i + h, rho_i)
    s_dn, t_dn = scores(mu_i - h, rho_i)
    s_ru, t_ru = scores(mu_i, rho_i + h)
    s_rd, t_rd = scores(mu_i, rho_i - h)
    h_mm = (s_up - s_dn) / (2.0 * h)
    h_rr = (t_ru - t_rd) / (2.0 * h)
    h_mr = 0.25 * ((t_up - t_dn) / h + (s_ru - s_rd) / h)
    return h_mm, h_mr, h_rr


@_equation("EQ-MEAS-TRC-081")
def _shape_hessian(
    bounds: _Bounds, z: _Design, w: _Design, theta: Sequence[float]
) -> Matrix:
    """Return the Hessian of the log-likelihood in ``theta``.

    Args:
        bounds: Record bounds with their logarithms.
        z: Scale covariate rows.
        w: Shape covariate rows.
        theta: ``(mu, gamma, rho, delta)``.

    Returns:
        ``sum_i B_i' H_i B_i`` where ``H_i`` is the ``2 x 2`` matrix of
        second derivatives of record ``i`` in ``(mu_i, rho_i)`` and ``B_i``
        the ``2 x p`` matrix with rows ``(1, z_i, 0, 0)`` and
        ``(0, 0, 1, w_i)`` (derived here; the record matrices are central
        differences of exact scores).

    References:
        [EQ-MEAS-TRC-081].

    """
    k, m = _dims(z, w)
    p = k + m + 2
    hess = [[0.0] * p for _ in range(p)]
    for (lo, hi, log_lo, log_hi), zi, wi in zip(bounds, z, w, strict=True):
        mu_i, rho_i = _linear(theta, k, zi, wi)
        h_mm, h_mr, h_rr = _record_hessian(lo, hi, log_lo, log_hi, mu_i, rho_i)
        a = (1.0, *zi, 0.0, *([0.0] * m))
        b = (*([0.0] * (1 + k)), 1.0, *wi)
        for i in range(p):
            for j in range(p):
                hess[i][j] += (
                    h_mm * a[i] * a[j]
                    + h_mr * (a[i] * b[j] + b[i] * a[j])
                    + h_rr * b[i] * b[j]
                )
    return tuple(tuple(r) for r in hess)


@_equation("EQ-MEAS-TRC-080")
def _theta(
    k: int,
    m: int,
    eta: float,
    beta: float,
    scale_coefficients: Sequence[float],
    shape_coefficients: Sequence[float],
) -> list[float]:
    """Return the parameter vector from the natural parameters.

    Args:
        k: Number of scale covariates.
        m: Number of shape covariates.
        eta: Scale at zero covariates.
        beta: Shape at zero covariates.
        scale_coefficients: Coefficients ``gamma``.
        shape_coefficients: Coefficients ``delta``.

    Returns:
        ``(log eta, gamma, log beta, delta)``.

    Raises:
        ValueError: If a value is invalid or a length is wrong.

    References:
        [EQ-MEAS-TRC-080].

    """
    gam = [require_finite_real(c, name="scale coefficient") for c in scale_coefficients]
    dlt = [require_finite_real(c, name="shape coefficient") for c in shape_coefficients]
    if len(gam) != k:
        raise ValueError("one scale coefficient per scale covariate is required")
    if len(dlt) != m:
        raise ValueError("one shape coefficient per shape covariate is required")
    return [
        math.log(_positive(eta, "eta")),
        *gam,
        math.log(_positive(beta, "beta")),
        *dlt,
    ]


@_equation("EQ-MEAS-TRC-080")
@_scientific_method(
    "uncertis.shape_covariate_weibull_loglikelihood",
    operation="stats.inference.covariate_loglikelihood",
)
def shape_covariate_weibull_loglikelihood(
    records: Sequence[IntervalOotRecord],
    scale_covariates: Sequence[Sequence[float]] | None,
    shape_covariates: Sequence[Sequence[float]] | None,
    eta: float,
    beta: float,
    scale_coefficients: Sequence[float] = (),
    shape_coefficients: Sequence[float] = (),
) -> float:
    """Return the log-likelihood of the Weibull model with a covariate shape.

    Record ``i`` has the scale ``eta_i = eta exp(z_i' gamma)`` and the shape
    ``beta_i = beta exp(w_i' delta)``: ``log(S(L) - S(R))`` for an interval,
    ``log f(t)`` for an exact time and ``log S(L)`` for a right-censored
    record, with ``S(t) = exp(-(t / eta_i)^beta_i)`` [EQ-MEAS-TRC-080].

    Args:
        records: Interval records.
        scale_covariates: One vector ``z_i`` per record, or ``None``.
        shape_covariates: One vector ``w_i`` per record, or ``None``.
        eta: Positive scale at ``z = 0``.
        beta: Positive shape at ``w = 0``.
        scale_coefficients: The coefficients ``gamma``.
        shape_coefficients: The coefficients ``delta``.

    Returns:
        The log-likelihood; with ``delta = 0`` it equals
        :func:`uncertis.measurement.traceability.oot_covariates_modes.covariate_weibull_loglikelihood`
        and with no covariate it equals
        :func:`uncertis.measurement.traceability.oot_interval_brownian.interval_weibull_loglikelihood`.

    Raises:
        ValueError: If a parameter is invalid or the data are inconsistent.

    References:
        [EQ-MEAS-TRC-080].

    """
    bounds, z, w = _prepare(records, scale_covariates, shape_covariates)
    k, m = _dims(z, w)
    theta = _theta(k, m, eta, beta, scale_coefficients, shape_coefficients)
    return _shape_eval(bounds, z, w, theta)[0]


@_equation("EQ-MEAS-TRC-080")
@_scientific_method(
    "uncertis.shape_covariate_weibull_scores",
    operation="stats.inference.log_likelihood_scores",
)
def shape_covariate_weibull_scores(
    records: Sequence[IntervalOotRecord],
    scale_covariates: Sequence[Sequence[float]] | None,
    shape_covariates: Sequence[Sequence[float]] | None,
    eta: float,
    beta: float,
    scale_coefficients: Sequence[float] = (),
    shape_coefficients: Sequence[float] = (),
) -> tuple[float, ...]:
    """Return the exact scores of the log-likelihood.

    Args:
        records: Interval records.
        scale_covariates: One vector ``z_i`` per record, or ``None``.
        shape_covariates: One vector ``w_i`` per record, or ``None``.
        eta: Positive scale at ``z = 0``.
        beta: Positive shape at ``w = 0``.
        scale_coefficients: The coefficients ``gamma``.
        shape_coefficients: The coefficients ``delta``.

    Returns:
        The derivatives of the log-likelihood with respect to
        ``(log eta, gamma, log beta, delta)`` [EQ-MEAS-TRC-080].

    Raises:
        ValueError: If a parameter is invalid or the data are inconsistent.

    References:
        [EQ-MEAS-TRC-080].

    """
    bounds, z, w = _prepare(records, scale_covariates, shape_covariates)
    k, m = _dims(z, w)
    theta = _theta(k, m, eta, beta, scale_coefficients, shape_coefficients)
    return tuple(_shape_eval(bounds, z, w, theta)[1])


@_equation("EQ-MEAS-TRC-081")
@_scientific_method(
    "uncertis.shape_covariate_weibull_information",
    operation="stats.inference.observed_information",
)
def shape_covariate_weibull_information(
    records: Sequence[IntervalOotRecord],
    scale_covariates: Sequence[Sequence[float]] | None,
    shape_covariates: Sequence[Sequence[float]] | None,
    eta: float,
    beta: float,
    scale_coefficients: Sequence[float] = (),
    shape_coefficients: Sequence[float] = (),
) -> Matrix:
    """Return the observed information at a parameter point.

    Args:
        records: Interval records.
        scale_covariates: One vector ``z_i`` per record, or ``None``.
        shape_covariates: One vector ``w_i`` per record, or ``None``.
        eta: Positive scale at ``z = 0``.
        beta: Positive shape at ``w = 0``.
        scale_coefficients: The coefficients ``gamma``.
        shape_coefficients: The coefficients ``delta``.

    Returns:
        Minus the Hessian of the log-likelihood in
        ``(log eta, gamma, log beta, delta)``: the sum over records of the
        ``2 x 2`` information of the record in ``(mu_i, rho_i)`` carried to
        the parameters by the design of the record [EQ-MEAS-TRC-081].

    Raises:
        ValueError: If a parameter is invalid or the data are inconsistent.

    References:
        [EQ-MEAS-TRC-081].

    """
    bounds, z, w = _prepare(records, scale_covariates, shape_covariates)
    k, m = _dims(z, w)
    theta = _theta(k, m, eta, beta, scale_coefficients, shape_coefficients)
    hess = _shape_hessian(bounds, z, w, theta)
    return tuple(tuple(-v for v in row) for row in hess)


@dataclass(frozen=True)
class ShapeCovariateWeibullFit:
    """Maximum-likelihood fit with covariates on the Weibull scale and shape.

    Args:
        eta: Scale at ``z = 0`` (``exp(mu)``).
        beta: Shape at ``w = 0`` (``exp(rho)``).
        scale_coefficients: The coefficients ``gamma`` (log time ratios).
        shape_coefficients: The coefficients ``delta`` (log shape ratios).
        loglik: Log-likelihood at the maximum.
        covariance: Inverse observed information over the free parameters
            embedded in ``(mu, gamma, rho, delta)`` with zero rows and
            columns for held coefficients, or ``None`` when it is not
            positive definite.
        free_scale: For each scale coefficient whether it was estimated.
        free_shape: For each shape coefficient whether it was estimated.
        n_exact: Records with an exactly known time.
        n_interval: Records with a finite interval.
        n_censored: Right-censored records.
        gradient_norm: Largest absolute score over the free parameters.
        converged: Whether the Newton iteration converged.

    References:
        [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

    """

    eta: float
    beta: float
    scale_coefficients: tuple[float, ...]
    shape_coefficients: tuple[float, ...]
    loglik: float
    covariance: Matrix | None
    free_scale: tuple[bool, ...]
    free_shape: tuple[bool, ...]
    n_exact: int
    n_interval: int
    n_censored: int
    gradient_norm: float
    converged: bool

    @_equation("EQ-MEAS-TRC-080")
    def parameters(self) -> tuple[float, ...]:
        """Return the parameter vector ``(mu, gamma, rho, delta)``.

        Returns:
            ``(log eta, gamma, log beta, delta)``, the order of the
            covariance.

        References:
            [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

        """
        return (
            math.log(self.eta),
            *self.scale_coefficients,
            math.log(self.beta),
            *self.shape_coefficients,
        )

    @_equation("EQ-MEAS-TRC-081")
    def standard_errors(
        self,
    ) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """Return the asymptotic standard errors of the two coefficient sets.

        Returns:
            ``(scale, shape)`` standard errors, zero for a held coefficient,
            or ``None`` when the covariance is not available.

        References:
            [EQ-MEAS-TRC-081]. Square roots of the diagonal of the inverse
            observed information.

        """
        if self.covariance is None:
            return None
        k = len(self.scale_coefficients)
        m = len(self.shape_coefficients)
        cov = self.covariance
        scale = tuple(math.sqrt(max(cov[1 + j][1 + j], 0.0)) for j in range(k))
        shape = tuple(math.sqrt(max(cov[2 + k + j][2 + k + j], 0.0)) for j in range(m))
        return scale, shape

    @_equation("EQ-MEAS-TRC-080")
    def scale(self, covariate: Sequence[float] = ()) -> float:
        """Return the scale ``eta exp(z' gamma)`` for a covariate vector.

        Args:
            covariate: One value per scale coefficient.

        Returns:
            The Weibull scale of an instrument with these covariates.

        Raises:
            ValueError: If the length is wrong or a value is not finite.

        References:
            [EQ-MEAS-TRC-080].

        """
        z = [require_finite_real(v, name="covariate") for v in covariate]
        if len(z) != len(self.scale_coefficients):
            raise ValueError("one value per scale coefficient is required")
        return self.eta * math.exp(
            sum(c * v for c, v in zip(self.scale_coefficients, z, strict=True))
        )

    @_equation("EQ-MEAS-TRC-080")
    def shape(self, covariate: Sequence[float] = ()) -> float:
        """Return the shape ``beta exp(w' delta)`` for a covariate vector.

        Args:
            covariate: One value per shape coefficient.

        Returns:
            The Weibull shape of an instrument with these covariates.

        Raises:
            ValueError: If the length is wrong or a value is not finite.

        References:
            [EQ-MEAS-TRC-080].

        """
        w = [require_finite_real(v, name="covariate") for v in covariate]
        if len(w) != len(self.shape_coefficients):
            raise ValueError("one value per shape coefficient is required")
        return self.beta * math.exp(
            sum(c * v for c, v in zip(self.shape_coefficients, w, strict=True))
        )

    @_equation("EQ-MEAS-TRC-080")
    def survival(
        self,
        time: float,
        scale_covariate: Sequence[float] = (),
        shape_covariate: Sequence[float] = (),
    ) -> float:
        """Return the in-tolerance probability ``S(t | z, w)``.

        Args:
            time: Non-negative time since adjustment.
            scale_covariate: One value per scale coefficient.
            shape_covariate: One value per shape coefficient.

        Returns:
            ``exp(-(t / eta_z)^beta_w)``.

        Raises:
            ValueError: If the time is negative or not finite.

        References:
            [EQ-MEAS-TRC-080].

        """
        t = require_finite_real(time, name="time")
        if t < 0.0:
            raise ValueError("time must be non-negative")
        eta = self.scale(scale_covariate)
        beta = self.shape(shape_covariate)
        return math.exp(-((t / eta) ** beta))


@_equation("EQ-MEAS-TRC-080")
def _held(
    fixed: Sequence[float | None] | None, size: int, name: str
) -> list[float | None]:
    """Return the held values of one coefficient set.

    Args:
        fixed: One entry per coefficient or ``None``.
        size: Number of coefficients.
        name: Name used in the error message.

    Returns:
        A list with a number for a held coefficient and ``None`` otherwise.

    Raises:
        ValueError: If the length is wrong or a value is not finite.

    References:
        [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

    """
    if fixed is None:
        return [None] * size
    if len(fixed) != size:
        raise ValueError(f"{name} needs one entry per coefficient")
    return [None if v is None else require_finite_real(v, name=name) for v in fixed]


@_equation("EQ-MEAS-TRC-080")
@_equation("EQ-MEAS-TRC-081")
@_source("REF-KLEIN-MOESCHBERGER-2003", where=None, relation="background")
def fit_shape_covariate_weibull(
    records: Sequence[IntervalOotRecord],
    scale_covariates: Sequence[Sequence[float]] | None,
    shape_covariates: Sequence[Sequence[float]] | None,
    *,
    fixed_scale: Sequence[float | None] | None = None,
    fixed_shape: Sequence[float | None] | None = None,
) -> ShapeCovariateWeibullFit:
    """Fit the Weibull model with covariates on the scale and on the shape.

    The log-likelihood of :func:`shape_covariate_weibull_loglikelihood` is
    maximized in ``(mu, gamma, rho, delta)`` by damped Newton iteration on
    the exact scores (derived here) with the Hessian from central
    differences of the scores, started from the fit without covariates and
    zero coefficients [EQ-MEAS-TRC-080]. The covariance is the inverse of
    the observed information of
    :func:`shape_covariate_weibull_information` over the free parameters
    [EQ-MEAS-TRC-081].

    Args:
        records: Interval records, at least one with a finite upper bound.
        scale_covariates: One vector ``z_i`` per record, or ``None``.
        shape_covariates: One vector ``w_i`` per record, or ``None``.
        fixed_scale: Optionally one entry per scale coefficient: a number
            holds it at the value, ``None`` estimates it.
        fixed_shape: The same for the shape coefficients.

    Returns:
        The fit; the likelihood-ratio statistic for held coefficients is
        twice the difference of the log-likelihoods of two fits.

    Raises:
        ValueError: If the data are inconsistent, no record has a finite upper
            bound, or a ``fixed`` argument has the wrong length.

    References:
        [EQ-MEAS-TRC-080], [EQ-MEAS-TRC-081]; the interval-censored
        likelihood is the standard one ([REF-KLEIN-MOESCHBERGER-2003], not
        re-read), the scores, the information and the iteration are derived
        here.

    """
    bounds, z, w = _prepare(records, scale_covariates, shape_covariates)
    k, m = _dims(z, w)
    held_s = _held(fixed_scale, k, "fixed_scale")
    held_h = _held(fixed_shape, m, "fixed_shape")
    n_exact = sum(1 for r in records if r.lower == r.upper)
    n_cens = sum(1 for r in records if math.isinf(r.upper))
    n_int = len(records) - n_exact - n_cens
    if n_exact + n_int < 1:
        raise ValueError("at least one record with a finite upper bound is required")
    base = fit_interval_weibull(records)
    free_idx = (
        [0]
        + [1 + j for j in range(k) if held_s[j] is None]
        + [1 + k]
        + [2 + k + j for j in range(m) if held_h[j] is None]
    )
    full0 = [math.log(base.eta)]
    full0 += [0.0 if v is None else v for v in held_s]
    full0.append(math.log(base.beta))
    full0 += [0.0 if v is None else v for v in held_h]

    def expand(sub: Sequence[float]) -> list[float]:
        """Return the full parameter vector from the free parameters.

        Args:
            sub: Values of the free parameters.

        Returns:
            ``(mu, gamma, rho, delta)`` with the held coefficients filled in.

        References:
            [EQ-MEAS-TRC-080]. No mathematical equation is evaluated.

        """
        full = list(full0)
        for i, v in zip(free_idx, sub, strict=True):
            full[i] = v
        return full

    def evaluate(sub: Sequence[float]) -> tuple[float, list[float]]:
        """Return the log-likelihood and the scores of the free parameters.

        Args:
            sub: Values of the free parameters.

        Returns:
            ``(ell, scores)`` restricted to the free parameters.

        References:
            [EQ-MEAS-TRC-080].

        """
        ell, g = _shape_eval(bounds, z, w, expand(sub))
        return ell, [g[i] for i in free_idx]

    sub0 = [full0[i] for i in free_idx]
    sub, ell, grad, converged = _maximize(evaluate, sub0)
    full = expand(sub)
    hess = _shape_hessian(bounds, z, w, full)
    cov_sub = _covariance(tuple(tuple(hess[i][j] for j in free_idx) for i in free_idx))
    cov: Matrix | None = None
    if cov_sub is not None:
        p = k + m + 2
        rows = [[0.0] * p for _ in range(p)]
        for a, ia in enumerate(free_idx):
            for b, ib in enumerate(free_idx):
                rows[ia][ib] = cov_sub[a][b]
        cov = tuple(tuple(r) for r in rows)
    return ShapeCovariateWeibullFit(
        eta=math.exp(full[0]),
        beta=math.exp(full[1 + k]),
        scale_coefficients=tuple(full[1 : 1 + k]),
        shape_coefficients=tuple(full[2 + k :]),
        loglik=ell,
        covariance=cov,
        free_scale=tuple(v is None for v in held_s),
        free_shape=tuple(v is None for v in held_h),
        n_exact=n_exact,
        n_interval=n_int,
        n_censored=n_cens,
        gradient_norm=max(abs(g) for g in grad),
        converged=converged,
    )


# ------------------------------------------------------ age replacement by profile


@dataclass(frozen=True)
class CovariateReplacementAge:
    """Optimal replacement age of one covariate profile of a fitted model.

    Args:
        scale: Weibull scale ``eta_z`` of the profile.
        shape: Weibull shape ``beta_w`` of the profile.
        policy: The result of
            :func:`uncertis.measurement.traceability.oot_noisy_replacement.optimal_replacement_age`
            for ``(scale, shape)``.
        age: The recommended age (``inf`` for run to failure).
        cost_rate: Cost rate at that age.
        age_se: First-order standard error of the age from the parameter
            covariance, ``0`` for an age capped by the policy, or ``None``
            when the covariance is not available or the age is infinite or
            changes kind within the finite-difference steps.
        cost_rate_se: First-order standard error of the cost rate, or
            ``None`` when the covariance is not available or the policy
            changes kind within the steps.

    References:
        [EQ-MEAS-TRC-082], [EQ-MEAS-TRC-083]. No mathematical equation is
        evaluated.

    """

    scale: float
    shape: float
    policy: OptimalReplacementAge
    age: float
    cost_rate: float
    age_se: float | None
    cost_rate_se: float | None


@_equation("EQ-MEAS-TRC-082")
def _policy_at(
    mu: float, rho: float, costs: AgeReplacementCosts, max_age: float | None
) -> OptimalReplacementAge:
    """Return the optimal policy for a log scale and a log shape.

    Args:
        mu: Log scale.
        rho: Log shape.
        costs: The costs and downtimes.
        max_age: Policy maximum age or ``None``.

    Returns:
        The result of ``optimal_replacement_age(exp(mu), exp(rho), ...)``.

    References:
        [EQ-MEAS-TRC-082].

    """
    return optimal_replacement_age(math.exp(mu), math.exp(rho), costs, max_age=max_age)


@_equation("EQ-MEAS-TRC-083")
def _propagated(
    fit: ShapeCovariateWeibullFit,
    z: Sequence[float],
    w: Sequence[float],
    costs: AgeReplacementCosts,
    max_age: float | None,
    mu: float,
    rho: float,
    centre: OptimalReplacementAge,
) -> tuple[float | None, float | None]:
    """Return the first-order standard errors of the age and the rate.

    Args:
        fit: The fitted model with its covariance.
        z: Scale covariates of the profile.
        w: Shape covariates of the profile.
        costs: The costs and downtimes.
        max_age: Policy maximum age or ``None``.
        mu: Log scale of the profile.
        rho: Log shape of the profile.
        centre: The optimal policy at ``(mu, rho)``.

    Returns:
        ``(age_se, cost_rate_se)``; the gradients of the optimal age and cost
        rate in ``(mu_i, rho_i)`` are central differences with step ``1e-4``
        of :func:`_policy_at`, and the covariance of ``(mu_i, rho_i)`` is
        ``A S A'`` with the design rows of the profile. ``None`` entries
        mark a missing covariance or a policy that changes kind within the
        steps (derived here).

    References:
        [EQ-MEAS-TRC-083].

    """
    if fit.covariance is None:
        return None, None
    k = len(fit.scale_coefficients)
    m = len(fit.shape_coefficients)
    a = (1.0, *z, 0.0, *([0.0] * m))
    b = (*([0.0] * (1 + k)), 1.0, *w)
    cov = fit.covariance
    p = k + m + 2

    def quad(u: Sequence[float], v: Sequence[float]) -> float:
        """Return ``u' S v`` for the parameter covariance.

        Args:
            u: First design row.
            v: Second design row.

        Returns:
            The bilinear form.

        References:
            [EQ-MEAS-TRC-083].

        """
        return sum(u[i] * cov[i][j] * v[j] for i in range(p) for j in range(p))

    c_mm, c_mr, c_rr = quad(a, a), quad(a, b), quad(b, b)
    h = 1e-4
    pols = [
        _policy_at(mu + h, rho, costs, max_age),
        _policy_at(mu - h, rho, costs, max_age),
        _policy_at(mu, rho + h, costs, max_age),
        _policy_at(mu, rho - h, costs, max_age),
    ]
    same = all(
        p_.finite_minimum == centre.finite_minimum and p_.capped == centre.capped
        for p_ in pols
    )
    if not same:
        return None, None
    d_rate = [
        (pols[0].cost_rate - pols[1].cost_rate) / (2.0 * h),
        (pols[2].cost_rate - pols[3].cost_rate) / (2.0 * h),
    ]
    rate_var = d_rate[0] ** 2 * c_mm + 2.0 * d_rate[0] * d_rate[1] * c_mr
    rate_var += d_rate[1] ** 2 * c_rr
    rate_se = math.sqrt(max(rate_var, 0.0))
    if not centre.finite_minimum:
        return None, rate_se
    d_age = [
        (pols[0].age - pols[1].age) / (2.0 * h),
        (pols[2].age - pols[3].age) / (2.0 * h),
    ]
    age_var = d_age[0] ** 2 * c_mm + 2.0 * d_age[0] * d_age[1] * c_mr
    age_var += d_age[1] ** 2 * c_rr
    return math.sqrt(max(age_var, 0.0)), rate_se


@_equation("EQ-MEAS-TRC-082")
@_equation("EQ-MEAS-TRC-083")
@_scientific_method(
    "uncertis.covariate_replacement_age",
    operation="measurement.traceability.replacement_policy_optimization",
)
def covariate_replacement_age(
    fit: ShapeCovariateWeibullFit,
    scale_covariate: Sequence[float],
    shape_covariate: Sequence[float],
    costs: AgeReplacementCosts,
    *,
    max_age: float | None = None,
) -> CovariateReplacementAge:
    """Return the optimal replacement age of one covariate profile.

    The scale ``eta_z = eta exp(z' gamma)`` and the shape
    ``beta_w = beta exp(w' delta)`` of the profile are passed to
    :func:`uncertis.measurement.traceability.oot_noisy_replacement.optimal_replacement_age`
    [EQ-MEAS-TRC-082]; for a profile with all covariates zero the result is
    that of the model without covariates, and for a fit without covariates it
    is that of the common fit. The first-order standard errors of the optimal
    age and of the cost rate follow from the covariance of the fit
    [EQ-MEAS-TRC-083].

    Args:
        fit: A fitted model.
        scale_covariate: One value per scale coefficient.
        shape_covariate: One value per shape coefficient.
        costs: The costs and downtimes of the policy.
        max_age: Policy maximum age, positive, or ``None``.

    Returns:
        The recommendation for a person to review.

    Raises:
        ValueError: If a covariate vector has the wrong length or a value is
            not finite, or ``max_age`` is not positive.

    References:
        [EQ-MEAS-TRC-082], [EQ-MEAS-TRC-083].

    """
    z = [require_finite_real(v, name="covariate") for v in scale_covariate]
    w = [require_finite_real(v, name="covariate") for v in shape_covariate]
    eta = fit.scale(z)
    beta = fit.shape(w)
    policy = optimal_replacement_age(eta, beta, costs, max_age=max_age)
    age_se, rate_se = _propagated(
        fit, z, w, costs, max_age, math.log(eta), math.log(beta), policy
    )
    return CovariateReplacementAge(
        scale=eta,
        shape=beta,
        policy=policy,
        age=policy.age,
        cost_rate=policy.cost_rate,
        age_se=age_se,
        cost_rate_se=rate_se,
    )


@_equation("EQ-MEAS-TRC-082")
@_equation("EQ-MEAS-TRC-083")
def covariate_replacement_ages(
    fit: ShapeCovariateWeibullFit,
    profiles: Sequence[tuple[Sequence[float], Sequence[float]]],
    costs: AgeReplacementCosts,
    *,
    max_age: float | None = None,
) -> tuple[CovariateReplacementAge, ...]:
    """Return the optimal replacement age of each covariate profile.

    Args:
        fit: A fitted model.
        profiles: Pairs ``(scale covariate, shape covariate)``.
        costs: The costs and downtimes of the policy.
        max_age: Policy maximum age, positive, or ``None``.

    Returns:
        One :class:`CovariateReplacementAge` per profile.

    Raises:
        ValueError: If a profile is invalid.

    References:
        [EQ-MEAS-TRC-082], [EQ-MEAS-TRC-083].

    """
    return tuple(
        covariate_replacement_age(fit, z, w, costs, max_age=max_age)
        for z, w in profiles
    )
