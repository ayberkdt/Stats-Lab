"""Timing error in a fitted step response and an estimated delay between records.

Two questions that :mod:`uncertis.measurement.dynamics.timing_uncertainty` and
:mod:`uncertis.measurement.dynamics.timing_calibration` leave open are answered here.

Fitted transient. A sampled step response ``y_n = f(t_n + e_n; theta)`` of a
first-order system (``theta = (g, tau)``) or an underdamped second-order
system (``theta = (g, omega_n, zeta)``) is fitted by nonlinear least squares
with the nominal times. The timing error ``e_n = d + j_n`` has a delay ``d``
common to all samples (standard deviation ``s_d``) and white jitter ``j_n``
(standard deviation ``s_j``). With ``J`` the Jacobian of the response in the
parameters, ``L = (J'J)^-1 J'`` and the first and second time derivatives
``f'`` and ``f''`` at the nominal times (derived here):

- first order: the sample effect is ``e_n f'_n``, with covariance ``C = s_d^2
  f' f'^T + s_j^2 diag(f'^2)``, so ``Cov(theta_hat) = L C L'``;
- second order: ``bias = L (s^2 f'' / 2 - q / 2) + (J'J)^-1 sum_k H_k' (I - P)
  C L_k'``, with ``s^2 = s_d^2 + s_j^2``, ``q_n = tr(F_n L C L')``, ``F_n``
  the Hessian of ``f_n`` in ``theta``, ``(H_k)_nj = (F_n)_jk``, ``P = J L`` and
  ``L_k`` the k-th row of ``L`` (the three terms are the mean of the second
  order of the sample effect, the curvature of the model and the movement of
  the Jacobian) [EQ-MEAS-SIG-111].

The responses and their derivatives are in [EQ-MEAS-SIG-110]. The covariance
is not corrected at order two (the terms of order ``s^4`` are not derived).
The step starts at ``t = 0``: the response is zero before, so the sampling
times must stay well after the start (``t_1`` several ``s`` above zero) for
the expansion to apply; only the underdamped second-order response is
supported.

Estimated delay. A reference record ``x_n`` and a copy ``y_n = a x(t_n - D) +
w_n`` with white noise of standard deviation ``sigma`` are given; the
reference is a periodic band-limited record (a whole number of cycles, no
content at the Nyquist bin) and has no noise. The least-squares delay in this
band-limited model maximizes the cross-correlation ``C(D) = sum_n y_n x(t_n -
D) = (1/N) Re sum_k conj(Y_k) X_k exp(-i omega_k D)``, a trigonometric
polynomial in ``D`` that interpolates the circular cross-correlation exactly
between samples; a grid search at the oversampled lags gives the start and a
safeguarded Newton iteration on ``C'(D)`` the maximum [EQ-MEAS-SIG-112]. The
gain is ``C(D_hat) / sum x^2``, and because ``sum x x' = 0`` the information
matrix of ``(D, a)`` is diagonal, which gives ``Var(D_hat) = sigma^2 / (a^2
sum x'^2)`` (Fisher) or ``sigma^2 / (a (-C''(D_hat)))`` (curvature)
[EQ-MEAS-SIG-113]. The delay enters the gain only at second order: the
estimate has a bias ``sigma^2 / (2 a sum x^2)`` when the delay is estimated
from the same copy, and a loss factor ``sum |X_k|^2 exp(-omega_k^2 s_D^2 / 2) /
sum |X_k|^2`` when it comes from independent data [EQ-MEAS-SIG-114].

Everything is derived here (Taylor expansion of the normal equations, Parseval
identities of the Fourier shift) and checked in the tests by exact shifting,
dense finite differences and seeded simulation; no published form was read.
The delay is defined modulo the record length (it is returned in
``[-P/2, P/2)`` with ``P = N dt``), a single maximum is assumed to dominate,
and the gain is assumed positive.

Complexity: ``O(N^2 p)`` for the fitted-parameter moments of ``N`` samples and
``p`` parameters (dense covariance of the samples), ``O(N K M)`` for the grid
search over ``M`` lags and ``K`` bins, pure Python.

References:
    [EQ-MEAS-SIG-082], [EQ-MEAS-SIG-084], [EQ-MEAS-SIG-110],
    [EQ-MEAS-SIG-111], [EQ-MEAS-SIG-112], [EQ-MEAS-SIG-113],
    [EQ-MEAS-SIG-114], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.signal.signal import dft
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    inverse_spd,
    matmul,
    solve_spd,
    transpose,
)

__all__ = [
    "DelayEstimate",
    "DelayGainEffect",
    "StepFit",
    "StepSensitivities",
    "StepTimingEffect",
    "band_limited_correlation",
    "delay_gain_effect",
    "estimate_delay",
    "fit_step_response",
    "fitted_gain",
    "step_response",
    "step_response_sensitivities",
    "step_timing_effect",
]

_KINDS = ("first_order", "second_order")
_CORRELATION_NYQUIST_TOLERANCE = 1e-9


@dataclass(frozen=True)
class StepSensitivities:
    """Response of a step test and its derivatives at given times.

    Attributes:
        values: ``f(t_n; theta)``.
        jacobian: ``N x p`` matrix ``d f_n / d theta_j``.
        time_derivative: ``f'(t_n)``.
        second_time_derivative: ``f''(t_n)``.

    References:
        [EQ-MEAS-SIG-110].

    """

    values: Vector
    jacobian: Matrix
    time_derivative: Vector
    second_time_derivative: Vector


@dataclass(frozen=True)
class StepFit:
    """Nonlinear least-squares fit of a step response.

    Attributes:
        kind: ``"first_order"`` or ``"second_order"``.
        theta: Fitted parameters.
        residual_sum_of_squares: ``sum (y - f)^2`` at the solution.
        iterations: Gauss-Newton iterations used.
        converged: Whether the step fell below the tolerance.

    References:
        [EQ-MEAS-SIG-110].

    """

    kind: str
    theta: Vector
    residual_sum_of_squares: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class StepTimingEffect:
    """Bias and covariance of fitted step-response parameters under timing error.

    Attributes:
        kind: ``"first_order"`` or ``"second_order"``.
        theta: True parameters.
        labels: Parameter names.
        bias: Order-two bias of the fitted parameters (zero at order one).
        covariance: First-order covariance ``L C L'``.
        estimator_matrix: ``L = (J'J)^-1 J'`` (``p x N``).
        sample_covariance: ``C`` of the sampled values.
        delay_sensitivity: ``L f'``, the change of the fit per unit delay.
        order: ``1`` or ``2``.

    References:
        [EQ-MEAS-SIG-111].

    """

    kind: str
    theta: Vector
    labels: tuple[str, ...]
    bias: Vector
    covariance: Matrix
    estimator_matrix: Matrix
    sample_covariance: Matrix
    delay_sensitivity: Vector
    order: int

    @property
    @_equation("EQ-MEAS-SIG-111")
    def standard_deviation(self) -> Vector:
        """Return the square roots of the diagonal of the covariance.

        Returns:
            One standard deviation per parameter.

        References:
            [EQ-MEAS-SIG-111]. No mathematical equation is evaluated.

        """
        return tuple(
            math.sqrt(max(self.covariance[i][i], 0.0)) for i in range(len(self.theta))
        )


@dataclass(frozen=True)
class DelayEstimate:
    """Delay between a reference record and a delayed noisy copy.

    Attributes:
        delay: ``D_hat`` in ``[-P/2, P/2)`` (time units).
        gain: ``a_hat = C(D_hat) / sum x^2``.
        correlation: ``C(D_hat)``.
        curvature: ``C''(D_hat)`` (negative at a maximum).
        noise_sd: Standard deviation of the noise used in the uncertainties
            (given, or the residual estimate with ``N - 2`` degrees of
            freedom).
        residual_sd: The residual estimate itself.
        information_sd: ``noise_sd / (a_hat sqrt(sum x'^2))``.
        curvature_sd: ``noise_sd / sqrt(a_hat (-C''(D_hat)))``.
        reference_energy: ``sum x^2``.
        derivative_energy: ``sum x'^2``.
        period: Record length ``N dt``.
        iterations: Refinement iterations.

    References:
        [EQ-MEAS-SIG-112], [EQ-MEAS-SIG-113].

    """

    delay: float
    gain: float
    correlation: float
    curvature: float
    noise_sd: float
    residual_sd: float
    information_sd: float
    curvature_sd: float
    reference_energy: float
    derivative_energy: float
    period: float
    iterations: int


@dataclass(frozen=True)
class DelayGainEffect:
    """Effect of an estimated delay on a gain fitted at that delay.

    Attributes:
        gain_sd: ``sigma / sqrt(sum x^2)``, the first-order standard
            deviation of the gain (the delay error adds nothing at first
            order).
        joint_bias: ``sigma^2 / (2 a sum x^2)``, the order-two bias when the
            delay is estimated from the same copy.
        delay_sd: ``sigma / (a sqrt(sum x'^2))``, the Fisher standard
            deviation of the delay.
        loss_factor: ``E[C(D0 + e) / C(D0)]`` for a Gaussian delay error of
            standard deviation ``delay_sd_external`` (one when it is zero).
        loss_bias: ``a (loss_factor - 1)``, the bias of a gain fitted at a
            delay that carries that error from independent data.
        loss_bias_first_order: ``-a (sum x'^2 / sum x^2) s^2 / 2``.

    References:
        [EQ-MEAS-SIG-114].

    """

    gain_sd: float
    joint_bias: float
    delay_sd: float
    loss_factor: float
    loss_bias: float
    loss_bias_first_order: float


# --------------------------------------------------------------------------
# Step responses and their derivatives
# --------------------------------------------------------------------------


@_equation("EQ-MEAS-SIG-110")
def _check_kind(kind: str) -> int:
    """Return the number of parameters of a response kind.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.

    Returns:
        ``2`` or ``3``.

    Raises:
        ValueError: If the kind is unknown.

    References:
        [EQ-MEAS-SIG-110]. No mathematical equation is evaluated.

    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}")
    return 2 if kind == "first_order" else 3


@_equation("EQ-MEAS-SIG-110")
def _check_theta(kind: str, theta: Sequence[float]) -> Vector:
    """Return validated parameters of a response.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        theta: ``(g, tau)`` or ``(g, omega_n, zeta)``.

    Returns:
        The parameters as a tuple.

    Raises:
        ValueError: If the count is wrong or a value is out of range
            (``tau`` and ``omega_n`` positive, ``0 < zeta < 1``).

    References:
        [EQ-MEAS-SIG-110]. No mathematical equation is evaluated.

    """
    p = _check_kind(kind)
    th = as_vector(theta, name="theta")
    if len(th) != p:
        raise ValueError(f"theta needs {p} values for kind {kind!r}")
    if kind == "first_order":
        if th[1] <= 0.0:
            raise ValueError("tau must be positive")
    else:
        if th[1] <= 0.0:
            raise ValueError("omega_n must be positive")
        if not 0.0 < th[2] < 1.0:
            raise ValueError("only the underdamped case 0 < zeta < 1 is supported")
    return th


@_equation("EQ-MEAS-SIG-110")
def _terms(kind: str, t: float, theta: Vector) -> tuple[float, Vector, float, float]:
    """Return the unit-step response at one time with its derivatives.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        t: Time (zero response before ``t = 0``).
        theta: Validated parameters.

    Returns:
        ``(f, grad_theta, f_t, f_tt)`` for a unit step, ``f`` included the
        gain ``g``.

    References:
        [EQ-MEAS-SIG-110].

    """
    p = len(theta)
    if t < 0.0:
        return 0.0, (0.0,) * p, 0.0, 0.0
    g = theta[0]
    if kind == "first_order":
        tau = theta[1]
        e = math.exp(-t / tau)
        return (
            g * (1.0 - e),
            (1.0 - e, -g * t * e / (tau * tau)),
            g * e / tau,
            -g * e / (tau * tau),
        )
    w, z = theta[1], theta[2]
    c = math.sqrt(1.0 - z * z)
    x = w * t
    e = math.exp(-z * x)
    sn, cs = math.sin(c * x), math.cos(c * x)
    h = 1.0 - e * (cs + z / c * sn)
    return (
        g * h,
        (h, g * t * e * sn / c, g * e * (x * cs / (c * c) - sn / c**3)),
        g * w * e * sn / c,
        g * w * w * e * (cs - z * sn / c),
    )


@_equation("EQ-MEAS-SIG-110")
@_scientific_method(
    "uncertis.timing_transient.step_response",
    operation="measurement.dynamics.step_response_evaluation",
)
def step_response(
    kind: str, times: Sequence[float], theta: Sequence[float], *, step: float = 1.0
) -> Vector:
    """Return the step response of a first- or second-order system.

    First order, ``theta = (g, tau)``: ``u g (1 - exp(-t / tau))``. Underdamped
    second order, ``theta = (g, omega_n, zeta)`` with ``c = sqrt(1 - zeta^2)``:
    ``u g (1 - exp(-zeta omega t) (cos(c omega t) + zeta / c sin(c omega
    t)))``. The response is zero for ``t < 0``.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        times: Times.
        theta: The parameters.
        step: Known amplitude ``u`` of the input step.

    Returns:
        The response at every time.

    Raises:
        ValueError: If an argument is invalid.

    Equation:
        [EQ-MEAS-SIG-110].

    References:
        [EQ-MEAS-SIG-110].

    """
    th = _check_theta(kind, theta)
    u = require_finite_real(step, name="step")
    return tuple(u * _terms(kind, t, th)[0] for t in as_vector(times, name="times"))


@_equation("EQ-MEAS-SIG-110")
def _jacobian(kind: str, times: Vector, theta: Vector, u: float) -> Matrix:
    """Return the analytic Jacobian of the response in the parameters.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        times: Times.
        theta: Validated parameters.
        u: Step amplitude.

    Returns:
        The ``N x p`` matrix.

    References:
        [EQ-MEAS-SIG-110].

    """
    return tuple(tuple(u * v for v in _terms(kind, t, theta)[1]) for t in times)


@_equation("EQ-MEAS-SIG-110")
@_scientific_method(
    "uncertis.step_response_sensitivities",
    operation="measurement.dynamics.step_response_sensitivity",
)
def step_response_sensitivities(
    kind: str, times: Sequence[float], theta: Sequence[float], *, step: float = 1.0
) -> StepSensitivities:
    """Return the response, its Jacobian and its first two time derivatives.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        times: Times.
        theta: The parameters.
        step: Known amplitude ``u`` of the input step.

    Returns:
        A :class:`StepSensitivities`.

    Raises:
        ValueError: If an argument is invalid.

    Equation:
        [EQ-MEAS-SIG-110].

    References:
        [EQ-MEAS-SIG-110].

    """
    th = _check_theta(kind, theta)
    u = require_finite_real(step, name="step")
    t = as_vector(times, name="times")
    rows = [_terms(kind, x, th) for x in t]
    return StepSensitivities(
        tuple(u * r[0] for r in rows),
        tuple(tuple(u * v for v in r[1]) for r in rows),
        tuple(u * r[2] for r in rows),
        tuple(u * r[3] for r in rows),
    )


@_equation("EQ-MEAS-SIG-110")
def _sum_squares(kind: str, t: Vector, y: Vector, th: Vector, u: float) -> float:
    """Return the residual sum of squares, or infinity for invalid parameters.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        t: Times.
        y: Observed values.
        th: Candidate parameters.
        u: Step amplitude.

    Returns:
        ``sum (y - f)^2`` or ``inf`` when ``th`` is outside the model.

    References:
        [EQ-MEAS-SIG-110].

    """
    try:
        f = step_response(kind, t, th, step=u)
    except ValueError:
        return math.inf
    return math.fsum((a - b) ** 2 for a, b in zip(y, f, strict=True))


@_equation("EQ-MEAS-SIG-110")
@_scientific_method(
    "uncertis.fit_step_response", operation="measurement.dynamics.step_response_fit"
)
def fit_step_response(
    kind: str,
    times: Sequence[float],
    values: Sequence[float],
    theta0: Sequence[float],
    *,
    step: float = 1.0,
    tolerance: float = 1e-13,
    max_iterations: int = 100,
) -> StepFit:
    """Fit a step response by Gauss-Newton least squares with step halving.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        times: Nominal sampling times.
        values: Samples.
        theta0: Starting parameters.
        step: Known amplitude of the input step.
        tolerance: Relative size of the last step at which to stop.
        max_iterations: Iteration limit.

    Returns:
        A :class:`StepFit`.

    Raises:
        ValueError: If the lengths differ, there are fewer samples than
            parameters, or the normal matrix is singular.

    Equation:
        [EQ-MEAS-SIG-110].

    References:
        [EQ-MEAS-SIG-110].

    """
    th = _check_theta(kind, theta0)
    u = require_finite_real(step, name="step")
    t = as_vector(times, name="times")
    y = as_vector(values, name="values")
    if len(t) != len(y):
        raise ValueError("times and values must have equal length")
    if len(t) < len(th):
        raise ValueError("fewer samples than parameters")
    rss = _sum_squares(kind, t, y, th, u)
    if math.isinf(rss):
        raise ValueError("the starting parameters are outside the model")
    converged = False
    iterations = 0
    for _ in range(max_iterations):
        iterations += 1
        f = step_response(kind, t, th, step=u)
        jac = _jacobian(kind, t, th, u)
        res = tuple(a - b for a, b in zip(y, f, strict=True))
        jt = transpose(jac)
        try:
            delta = solve_spd(
                matmul(jt, jac),
                tuple(
                    math.fsum(r * v for r, v in zip(row, res, strict=True))
                    for row in jt
                ),
            )
        except (ValueError, ArithmeticError) as error:
            raise ValueError("the normal matrix of the fit is singular") from error
        factor = 1.0
        while factor > 1e-12:
            cand = tuple(a + factor * d for a, d in zip(th, delta, strict=True))
            new = _sum_squares(kind, t, y, cand, u)
            if new <= rss:
                break
            factor *= 0.5
        else:
            break
        size = max(
            abs(factor * d) / max(abs(a), 1e-300)
            for a, d in zip(th, delta, strict=True)
        )
        th, rss = cand, new
        if size < tolerance:
            converged = True
            break
    return StepFit(kind, th, rss, iterations, converged)


# --------------------------------------------------------------------------
# Effect of a timing error on the fitted parameters
# --------------------------------------------------------------------------


@_equation("EQ-MEAS-SIG-111")
def _parameter_hessians(
    kind: str, times: Vector, theta: Vector, u: float
) -> list[list[list[float]]]:
    """Return ``F_n[j][k] = d^2 f_n / d theta_j d theta_k`` per sample.

    The second derivatives are central differences of the analytic Jacobian
    (step ``1e-5`` times the parameter).

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        times: Times.
        theta: Validated parameters.
        u: Step amplitude.

    Returns:
        ``N`` matrices of size ``p x p``.

    References:
        [EQ-MEAS-SIG-111].

    """
    p = len(theta)
    n = len(times)
    out = [[[0.0] * p for _ in range(p)] for _ in range(n)]
    for k in range(p):
        h = 1e-5 * max(abs(theta[k]), 1e-3)
        up = tuple(v + h if i == k else v for i, v in enumerate(theta))
        dn = tuple(v - h if i == k else v for i, v in enumerate(theta))
        jp = _jacobian(kind, times, up, u)
        jm = _jacobian(kind, times, dn, u)
        for i in range(n):
            for j in range(p):
                out[i][j][k] = (jp[i][j] - jm[i][j]) / (2.0 * h)
    for i in range(n):
        for j in range(p):
            for k in range(j + 1, p):
                mean = 0.5 * (out[i][j][k] + out[i][k][j])
                out[i][j][k] = out[i][k][j] = mean
    return out


@_equation("EQ-MEAS-SIG-082")
@_equation("EQ-MEAS-SIG-110")
@_equation("EQ-MEAS-SIG-111")
@_scientific_method(
    "uncertis.step_timing_effect", operation="measurement.dynamics.step_timing_error"
)
def step_timing_effect(
    kind: str,
    times: Sequence[float],
    theta: Sequence[float],
    *,
    sd_delay: float = 0.0,
    sd_jitter: float = 0.0,
    step: float = 1.0,
    order: int = 1,
) -> StepTimingEffect:
    """Return the effect of a delay and of jitter on a fitted step response.

    The recorded sample at the nominal time ``t_n`` is ``f(t_n + d + j_n)``
    with a delay ``d`` of standard deviation ``sd_delay`` common to all
    samples and independent jitter ``j_n`` of standard deviation
    ``sd_jitter``; both have mean zero. A delay of the *input* step by
    ``D`` is ``d = -D``. The covariance is ``L C L'`` with ``C = s_d^2 f' f'^T
    + s_j^2 diag(f'^2)``; at order two the bias of the fitted parameters is
    added [EQ-MEAS-SIG-111] (see the module documentation).

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        times: Nominal sampling times (the response must be smooth there:
            ``t_n`` several timing standard deviations after the step).
        theta: True parameters.
        sd_delay: Standard deviation of the common delay.
        sd_jitter: Standard deviation of the independent jitter.
        step: Known amplitude of the input step.
        order: ``1`` (covariance, zero bias) or ``2`` (bias added).

    Returns:
        A :class:`StepTimingEffect`.

    Raises:
        ValueError: If an argument is invalid or the Jacobian is rank
            deficient.

    Equation:
        [EQ-MEAS-SIG-111].

    References:
        [EQ-MEAS-SIG-082], [EQ-MEAS-SIG-110], [EQ-MEAS-SIG-111].

    """
    th = _check_theta(kind, theta)
    u = require_finite_real(step, name="step")
    t = as_vector(times, name="times")
    sd = require_finite_real(sd_delay, name="sd_delay")
    sj = require_finite_real(sd_jitter, name="sd_jitter")
    if sd < 0.0 or sj < 0.0:
        raise ValueError("standard deviations must be non-negative")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    n, p = len(t), len(th)
    if n < p:
        raise ValueError("fewer samples than parameters")
    sens = step_response_sensitivities(kind, t, th, step=u)
    jac = sens.jacobian
    jt = transpose(jac)
    try:
        inv = inverse_spd(matmul(jt, jac))
    except (ValueError, ArithmeticError) as error:
        raise ValueError(
            "the Jacobian of the step response is rank deficient"
        ) from error
    big_l = matmul(inv, jt)
    f1 = sens.time_derivative
    cov_s = tuple(
        tuple(
            sd * sd * f1[i] * f1[j] + (sj * sj * f1[i] * f1[i] if i == j else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )
    lc = matmul(big_l, cov_s)
    cov = tuple(
        tuple(math.fsum(lc[a][m] * big_l[b][m] for m in range(n)) for b in range(p))
        for a in range(p)
    )
    delay_sens = tuple(
        math.fsum(big_l[a][m] * f1[m] for m in range(n)) for a in range(p)
    )
    bias = (0.0,) * p
    if order == 2:
        bias = _step_bias(kind, t, th, u, sens, big_l, inv, cov_s, cov, sd, sj)
    return StepTimingEffect(
        kind,
        th,
        ("g", "tau") if kind == "first_order" else ("g", "omega_n", "zeta"),
        bias,
        cov,
        big_l,
        cov_s,
        delay_sens,
        order,
    )


@_equation("EQ-MEAS-SIG-111")
def _step_bias(
    kind: str,
    t: Vector,
    th: Vector,
    u: float,
    sens: StepSensitivities,
    big_l: Matrix,
    inv: Matrix,
    cov_s: Matrix,
    cov: Matrix,
    sd: float,
    sj: float,
) -> Vector:
    """Return the order-two bias of the fitted step-response parameters.

    Args:
        kind: ``"first_order"`` or ``"second_order"``.
        t: Times.
        th: True parameters.
        u: Step amplitude.
        sens: Response and derivatives at the true parameters.
        big_l: ``(J'J)^-1 J'``.
        inv: ``(J'J)^-1``.
        cov_s: Covariance of the sampled values.
        cov: First-order covariance of the parameters.
        sd: Standard deviation of the delay.
        sj: Standard deviation of the jitter.

    Returns:
        ``L (s^2 f'' / 2 - q / 2) + (J'J)^-1 sum_k H_k' (I - P) C L_k'``.

    References:
        [EQ-MEAS-SIG-111].

    """
    n, p = len(t), len(th)
    hess = _parameter_hessians(kind, t, th, u)
    s2 = sd * sd + sj * sj
    q = [
        math.fsum(hess[i][a][b] * cov[a][b] for a in range(p) for b in range(p))
        for i in range(n)
    ]
    eff = tuple(
        0.5 * s2 * sens.second_time_derivative[i] - 0.5 * q[i] for i in range(n)
    )
    part1 = tuple(math.fsum(big_l[a][i] * eff[i] for i in range(n)) for a in range(p))
    # w_k = (I - P) C L_k' with P = J L, one vector per parameter k.
    clt = matmul(cov_s, transpose(big_l))
    jac = sens.jacobian
    w = []
    for k in range(p):
        col = tuple(clt[i][k] for i in range(n))
        lcol = tuple(
            math.fsum(big_l[a][i] * col[i] for i in range(n)) for a in range(p)
        )
        w.append(
            tuple(
                col[i] - math.fsum(jac[i][a] * lcol[a] for a in range(p))
                for i in range(n)
            )
        )
    t3 = tuple(
        math.fsum(hess[i][a][k] * w[k][i] for k in range(p) for i in range(n))
        for a in range(p)
    )
    part3 = tuple(math.fsum(inv[a][b] * t3[b] for b in range(p)) for a in range(p))
    return tuple(x + y for x, y in zip(part1, part3, strict=True))


# --------------------------------------------------------------------------
# Estimated delay between a reference record and a delayed copy
# --------------------------------------------------------------------------


@_equation("EQ-MEAS-SIG-112")
def _bins(n: int, dt: float) -> tuple[list[int], list[float]]:
    """Return the retained signed bins and angular frequencies of a record.

    The Nyquist bin of an even length is dropped (its frequency is not
    defined by the samples).

    Args:
        n: Record length.
        dt: Sample spacing.

    Returns:
        ``(indices k, omega_k)`` with ``omega_k = 2 pi m_k / (N dt)``.

    References:
        [EQ-MEAS-SIG-112].

    """
    ks = [k for k in range(n) if not (n % 2 == 0 and k == n // 2)]
    return ks, [2.0 * math.pi * (k if k <= n // 2 else k - n) / (n * dt) for k in ks]


@_equation("EQ-MEAS-SIG-112")
def _check_records(
    reference: Sequence[float], copy: Sequence[float], dt: float
) -> tuple[Vector, Vector, float]:
    """Return validated records of equal length and the sample spacing.

    Args:
        reference: Reference record.
        copy: Copy of the reference.
        dt: Sample spacing, positive.

    Returns:
        ``(x, y, dt)``.

    Raises:
        ValueError: If the records differ in length, have fewer than four
            samples, or ``dt`` is not positive.

    References:
        [EQ-MEAS-SIG-112]. No mathematical equation is evaluated.

    """
    x = as_vector(reference, name="reference")
    y = as_vector(copy, name="copy")
    h = require_finite_real(dt, name="dt")
    if h <= 0.0:
        raise ValueError("dt must be positive")
    if len(x) != len(y):
        raise ValueError("reference and copy must have equal length")
    if len(x) < 4:
        raise ValueError("at least four samples are required")
    return x, y, h


@_equation("EQ-MEAS-SIG-112")
def _coefficients(
    reference: Vector, copy: Vector, dt: float
) -> tuple[list[float], list[complex], float, float, float]:
    """Return the spectral terms of the cross-correlation and the energies.

    Args:
        reference: Reference record.
        copy: Copy.
        dt: Sample spacing.

    Returns:
        ``(omega_k, c_k, sum x^2, sum x'^2, sum y^2)`` with ``c_k =
        conj(Y_k) X_k / N`` so that ``C(D) = Re sum_k c_k exp(-i omega_k D)``.

    Raises:
        ValueError: If the reference has content at the Nyquist bin or is
            identically zero.

    References:
        [EQ-MEAS-SIG-112].

    """
    n = len(reference)
    spec_x = dft(reference)
    spec_y = dft(copy)
    if n % 2 == 0:
        peak = max(abs(v) for v in spec_x)
        if peak > 0.0 and abs(spec_x[n // 2]) > _CORRELATION_NYQUIST_TOLERANCE * peak:
            raise ValueError(
                "the reference has content at the Nyquist bin: it is not band-limited"
            )
    ks, om = _bins(n, dt)
    c = [spec_y[k].conjugate() * spec_x[k] / n for k in ks]
    ex = math.fsum(abs(spec_x[k]) ** 2 for k in ks) / n
    if ex <= 0.0:
        raise ValueError("the reference record is zero")
    e1 = math.fsum(w * w * abs(spec_x[k]) ** 2 for k, w in zip(ks, om, strict=True)) / n
    ey = math.fsum(v * v for v in copy)
    return om, c, ex, e1, ey


@_equation("EQ-MEAS-SIG-112")
def _eval(om: list[float], c: list[complex], d: float, order: int) -> float:
    """Return the ``order``-th derivative of the correlation at a delay.

    Args:
        om: Angular frequencies.
        c: Spectral terms.
        d: Delay.
        order: ``0``, ``1`` or ``2``.

    Returns:
        ``Re sum_k c_k (-i omega_k)^order exp(-i omega_k d)``.

    References:
        [EQ-MEAS-SIG-112].

    """
    factor = (1.0, -1j, -1.0)[order]
    return math.fsum(
        (ck * (factor * w**order) * complex(math.cos(w * d), -math.sin(w * d))).real
        for w, ck in zip(om, c, strict=True)
    )


@_equation("EQ-MEAS-SIG-084")
@_equation("EQ-MEAS-SIG-112")
@_scientific_method(
    "uncertis.band_limited_correlation",
    operation="measurement.timing.delay_correlation",
)
def band_limited_correlation(
    reference: Sequence[float],
    copy: Sequence[float],
    dt: float,
    delay: float,
    *,
    derivative: int = 0,
) -> float:
    """Return the band-limited cross-correlation ``C(D)`` or a derivative.

    ``C(D) = sum_n y_n x(t_n - D)`` with ``x`` the exact periodic band-limited
    interpolation of the reference [EQ-MEAS-SIG-112].

    Args:
        reference: Reference record (whole cycles, no Nyquist content).
        copy: Copy at the same times.
        dt: Sample spacing.
        delay: ``D`` in the time unit of ``dt``.
        derivative: ``0``, ``1`` or ``2``.

    Returns:
        ``C^(derivative)(D)``.

    Raises:
        ValueError: If the records are invalid or ``derivative`` is not 0,
            1 or 2.

    Equation:
        [EQ-MEAS-SIG-112].

    References:
        [EQ-MEAS-SIG-084], [EQ-MEAS-SIG-112].

    """
    if derivative not in (0, 1, 2):
        raise ValueError("derivative must be 0, 1 or 2")
    x, y, h = _check_records(reference, copy, dt)
    om, c, _, _, _ = _coefficients(x, y, h)
    return _eval(om, c, require_finite_real(delay, name="delay"), derivative)


@_equation("EQ-MEAS-SIG-112")
def _grid_correlation(
    om: list[float], c: list[complex], n: int, dt: float, m: int
) -> list[float]:
    """Return ``C(j P / m)`` for ``j = 0 .. m - 1`` by table lookup.

    The angle ``omega_k j P / m`` equals ``2 pi k j / m`` for the signed bin
    ``k``, so cosines and sines come from one table of ``m`` angles.

    Args:
        om: Angular frequencies of the retained bins.
        c: Spectral terms.
        n: Record length.
        dt: Sample spacing.
        m: Number of lags over one period.

    Returns:
        The correlation at the ``m`` lags.

    References:
        [EQ-MEAS-SIG-112].

    """
    cos_t = [math.cos(2.0 * math.pi * i / m) for i in range(m)]
    sin_t = [math.sin(2.0 * math.pi * i / m) for i in range(m)]
    ks = [round(w * n * dt / (2.0 * math.pi)) for w in om]
    cre = [v.real for v in c]
    cim = [v.imag for v in c]
    out = []
    for j in range(m):
        acc = 0.0
        for k, a, b in zip(ks, cre, cim, strict=True):
            idx = (k * j) % m
            acc += a * cos_t[idx] + b * sin_t[idx]
        out.append(acc)
    return out


@_equation("EQ-MEAS-SIG-112")
def _refine(
    om: list[float], c: list[complex], lo: float, hi: float
) -> tuple[float, int]:
    """Return the maximum of the correlation inside a bracket.

    Safeguarded Newton on ``C'`` when the derivative changes sign in the
    bracket, golden-section search (then a Newton polish) otherwise.

    Args:
        om: Angular frequencies.
        c: Spectral terms.
        lo: Lower end.
        hi: Upper end.

    Returns:
        ``(delay, iterations)``.

    References:
        [EQ-MEAS-SIG-112].

    """
    iterations = 0
    d_lo, d_hi = _eval(om, c, lo, 1), _eval(om, c, hi, 1)
    if d_lo > 0.0 > d_hi:
        x = 0.5 * (lo + hi)
        tol = 1e-14 * (hi - lo)
        for _ in range(200):
            iterations += 1
            g = _eval(om, c, x, 1)
            if g > 0.0:
                lo = x
            else:
                hi = x
            curv = _eval(om, c, x, 2)
            nxt = x - g / curv if curv < 0.0 else 0.5 * (lo + hi)
            if abs(nxt - x) <= tol or hi - lo < tol:
                x = nxt
                break
            if not lo < nxt < hi:
                nxt = 0.5 * (lo + hi)
            x = nxt
        return x, iterations
    inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    for _ in range(200):
        iterations += 1
        x1, x2 = b - inv_phi * (b - a), a + inv_phi * (b - a)
        if _eval(om, c, x1, 0) < _eval(om, c, x2, 0):
            a = x1
        else:
            b = x2
        if b - a < 1e-9 * (hi - lo):
            break
    x = 0.5 * (a + b)
    for _ in range(20):
        curv = _eval(om, c, x, 2)
        if curv >= 0.0:
            break
        step = -_eval(om, c, x, 1) / curv
        x += step
        if abs(step) < 1e-15:
            break
    return x, iterations


@_equation("EQ-MEAS-SIG-084")
@_equation("EQ-MEAS-SIG-112")
@_equation("EQ-MEAS-SIG-113")
@_scientific_method(
    "uncertis.estimate_delay", operation="measurement.dynamics.delay_estimation"
)
def estimate_delay(
    reference: Sequence[float],
    copy: Sequence[float],
    dt: float,
    *,
    noise_sd: float | None = None,
    oversample: int = 8,
) -> DelayEstimate:
    """Estimate the delay of a noisy copy by maximizing the cross-correlation.

    Model ``y_n = a x(t_n - D) + w_n`` for a periodic band-limited reference
    (whole cycles, no content at the Nyquist bin) and white noise. The
    least-squares delay in this model, for positive ``a``, maximizes ``C(D)``;
    the search starts from ``oversample * N`` lags over one period and the
    maximum is refined by Newton iteration on ``C'`` [EQ-MEAS-SIG-112]. The
    uncertainties are the Fisher and the curvature forms of
    [EQ-MEAS-SIG-113] with the estimated gain.

    Args:
        reference: Reference record.
        copy: Delayed noisy copy at the same times.
        dt: Sample spacing, positive.
        noise_sd: Known noise standard deviation; the residual estimate with
            ``N - 2`` degrees of freedom is used when it is ``None``.
        oversample: Grid points per sample for the start (at least 2).

    Returns:
        A :class:`DelayEstimate`.

    Raises:
        ValueError: If the records are invalid, the reference is zero or
            not band-limited, the fitted gain is not positive, or the
            correlation has no maximum.

    Equation:
        [EQ-MEAS-SIG-112], [EQ-MEAS-SIG-113].

    References:
        [EQ-MEAS-SIG-084], [EQ-MEAS-SIG-112], [EQ-MEAS-SIG-113].

    """
    x, y, h = _check_records(reference, copy, dt)
    if (
        isinstance(oversample, bool)
        or not isinstance(oversample, int)
        or oversample < 2
    ):
        raise ValueError("oversample must be an integer of at least 2")
    om, c, ex, e1, ey = _coefficients(x, y, h)
    n = len(x)
    period = n * h
    m = oversample * n
    step = period / m
    vals = _grid_correlation(om, c, n, h, m)
    best = max(range(m), key=lambda i: vals[i])
    centre = best * step
    d_hat, iterations = _refine(om, c, centre - step, centre + step)
    d_hat -= period * math.floor(d_hat / period + 0.5)
    cmax = _eval(om, c, d_hat, 0)
    curvature = _eval(om, c, d_hat, 2)
    if cmax <= 0.0 or curvature >= 0.0:
        raise ValueError("the correlation has no positive maximum (gain not positive)")
    gain = cmax / ex
    rss = max(ey - cmax * cmax / ex, 0.0)
    resid = math.sqrt(rss / (n - 2))
    if noise_sd is None:
        sigma = resid
    else:
        sigma = require_finite_real(noise_sd, name="noise_sd")
        if sigma < 0.0:
            raise ValueError("noise_sd must be non-negative")
    return DelayEstimate(
        d_hat,
        gain,
        cmax,
        curvature,
        sigma,
        resid,
        sigma / (gain * math.sqrt(e1)),
        sigma / math.sqrt(gain * -curvature),
        ex,
        e1,
        period,
        iterations,
    )


@_equation("EQ-MEAS-SIG-112")
@_equation("EQ-MEAS-SIG-114")
@_scientific_method(
    "uncertis.fitted_gain", operation="measurement.dynamics.delay_fitted_gain"
)
def fitted_gain(
    reference: Sequence[float], copy: Sequence[float], dt: float, delay: float
) -> float:
    """Return the least-squares gain of the copy at a given delay.

    ``a(D) = C(D) / sum x^2`` [EQ-MEAS-SIG-114].

    Args:
        reference: Reference record (whole cycles, no Nyquist content).
        copy: Copy at the same times.
        dt: Sample spacing.
        delay: Delay at which the reference is shifted.

    Returns:
        The gain.

    Raises:
        ValueError: If the records are invalid.

    Equation:
        [EQ-MEAS-SIG-114].

    References:
        [EQ-MEAS-SIG-112], [EQ-MEAS-SIG-114].

    """
    x, y, h = _check_records(reference, copy, dt)
    om, c, ex, _, _ = _coefficients(x, y, h)
    return _eval(om, c, require_finite_real(delay, name="delay"), 0) / ex


@_equation("EQ-MEAS-SIG-113")
@_equation("EQ-MEAS-SIG-114")
@_scientific_method(
    "uncertis.delay_gain_effect", operation="measurement.dynamics.delay_effect_on_gain"
)
def delay_gain_effect(
    reference: Sequence[float],
    dt: float,
    gain: float,
    noise_sd: float,
    *,
    delay_sd_external: float = 0.0,
) -> DelayGainEffect:
    """Return the effect of an estimated delay on the fitted gain.

    With the delay and the gain fitted from the same copy, the information
    matrix of ``(D, a)`` is diagonal (``sum x x' = 0``), so the delay error
    does not add to the first-order variance of the gain and the order-two
    bias is ``sigma^2 / (2 a sum x^2)``. With a delay from independent data
    and Gaussian error ``s``, the fitted gain is ``a sum_k |X_k|^2 cos(omega_k
    e) / sum |X_k|^2`` for a delay error ``e``, whose mean has the loss
    factor ``sum |X_k|^2 exp(-omega_k^2 s^2 / 2) / sum |X_k|^2``
    [EQ-MEAS-SIG-114].

    Args:
        reference: Reference record (whole cycles, no Nyquist content).
        dt: Sample spacing.
        gain: True gain ``a`` (positive).
        noise_sd: Noise standard deviation of the copy.
        delay_sd_external: Standard deviation of the delay error of a delay
            taken from independent data.

    Returns:
        A :class:`DelayGainEffect`.

    Raises:
        ValueError: If an argument is invalid.

    Equation:
        [EQ-MEAS-SIG-114].

    References:
        [EQ-MEAS-SIG-113], [EQ-MEAS-SIG-114].

    """
    x = as_vector(reference, name="reference")
    h = require_finite_real(dt, name="dt")
    a = require_finite_real(gain, name="gain")
    sg = require_finite_real(noise_sd, name="noise_sd")
    se = require_finite_real(delay_sd_external, name="delay_sd_external")
    if h <= 0.0 or a <= 0.0 or sg < 0.0 or se < 0.0:
        raise ValueError(
            "dt and gain must be positive, standard deviations not negative"
        )
    if len(x) < 4:
        raise ValueError("at least four samples are required")
    om, c, ex, e1, _ = _coefficients(x, x, h)
    power = [v.real for v in c]
    total = math.fsum(power)
    loss = (
        math.fsum(
            p * math.exp(-0.5 * (w * se) ** 2) for p, w in zip(power, om, strict=True)
        )
        / total
    )
    return DelayGainEffect(
        sg / math.sqrt(ex),
        sg * sg / (2.0 * a * ex),
        sg / (a * math.sqrt(e1)),
        loss,
        a * (loss - 1.0),
        -0.5 * a * (e1 / ex) * se * se,
    )
