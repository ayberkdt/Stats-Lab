"""Four-parameter sine fit with an unknown frequency and a coloured clock error.

:mod:`uncertis.measurement.dynamics.timing_calibration` fits sines of *known*
frequencies by linear least squares and carries a white or common timing
error through the fit. This module adds two things.

Four-parameter fit. The model is ``y(t) = c + p sin(w t) + q cos(w t) + e``
with the angular frequency ``w`` unknown, white Gaussian noise ``e`` of
variance ``s^2`` and parameters ``(c, p, q, w)``. The method (least squares in
the four parameters) is classical and was not read here. The Gauss-Newton
iteration, its start from the three-parameter linear fit at a first guess of
the frequency, the step halving and the covariance are derived here
[EQ-MEAS-SIG-120]. The Jacobian of the model has the columns ``1``,
``sin(w t)``, ``cos(w t)`` and ``t (p cos(w t) - q sin(w t))``; the Gauss-Newton
step solves ``J' J delta = J' r``. The Fisher information is ``J' J / s^2``, the
covariance of the estimate is ``s^2 (J' J)^-1`` and the covariance of the
three amplitude parameters when ``w`` is known is the leading ``3 x 3`` block
``s^2 (X' X)^-1`` of the design of the linear fit, so the loss of precision from
not knowing ``w`` is the Schur complement ``A - b b' / d`` with the blocks of
``J' J`` [EQ-MEAS-SIG-121]. Amplitude ``R = hypot(p, q)`` and phase ``phi =
atan2(q, p)`` follow by the delta method.

Coloured clock error. The samples are taken at ``t_n + d_n`` instead of
``t_n``, with ``d`` a stationary AR(1) sequence, ``Cov(d_i, d_j) = s_d^2
rho^|i - j|``. To first order the samples move by ``f'(t_n) d_n`` with
``f' = w (p cos(w t) - q sin(w t))``, so the fitted parameters move by ``L
diag(f') d`` with ``L = (X' X)^-1 X'`` (known frequency) or ``L = (J' J)^-1
J'`` (unknown frequency; the residual of the noise-free record is zero at the
true parameters, so the Gauss-Newton fixed point moves by exactly this linear
map to first order) [EQ-MEAS-SIG-122]. The covariance is ``L D C D L'`` with
``D = diag(f')`` and ``C`` the AR(1) matrix; it equals the white-jitter
covariance of :func:`uncertis.measurement.sine_fit_timing_effect` at ``rho =
0`` and the common-delay covariance at ``rho = 1``. Two exact limits hold
without any expansion: a constant delay only shifts the phase of a sine by
``w d`` and leaves ``w`` alone, and a linear drift ``d_n = r t_n`` of the
instants multiplies ``w`` by ``1 + r`` [EQ-MEAS-SIG-123]. All forms are
derived here and checked in the tests by dense finite differences of the fit
of exactly shifted samples and by seeded simulation.

The first-order covariance is not a statement about timing errors comparable to
a period. The AR(1) sequence is taken at its stationary start, the index being
the sample number.

Complexity: ``O(N^2 m)`` for ``N`` samples and ``m`` parameters for the
covariance with the dense AR(1) matrix and ``O(N m^2)`` per Gauss-Newton step.

References:
    [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-120], [EQ-MEAS-SIG-121],
    [EQ-MEAS-SIG-122], [EQ-MEAS-SIG-123], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics.timing_calibration import sine_fit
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
    "ClockErrorEffect",
    "FourParameterFit",
    "FourParameterUncertainty",
    "ar1_covariance",
    "fit_sine_unknown_frequency",
    "sine_fit_ar1_clock_effect",
    "sine_fit_frequency_covariance",
    "sine_fit_frequency_jacobian",
]


@dataclass(frozen=True)
class FourParameterFit:
    """Result of the four-parameter sine fit.

    Attributes:
        offset: Fitted constant ``c``.
        sine: Fitted coefficient ``p`` of ``sin(w t)``.
        cosine: Fitted coefficient ``q`` of ``cos(w t)``.
        omega: Fitted angular frequency ``w``.
        amplitude: ``R = hypot(p, q)``.
        phase: ``phi = atan2(q, p)`` of ``R sin(w t + phi)``.
        residual_sum_squares: Sum of squared residuals.
        residual_variance: ``RSS / (N - 4)``.
        iterations: Gauss-Newton iterations used.
        converged: Whether the relative step of ``w`` fell below the tolerance.
        start_omega: The first guess of the frequency.
        start_amplitude: Amplitude of the three-parameter start fit.
        covariance: ``s^2 (J' J)^-1`` of ``(c, p, q, w)`` with the residual
            variance.

    References:
        [EQ-MEAS-SIG-120].

    """

    offset: float
    sine: float
    cosine: float
    omega: float
    amplitude: float
    phase: float
    residual_sum_squares: float
    residual_variance: float
    iterations: int
    converged: bool
    start_omega: float
    start_amplitude: float
    covariance: Matrix


@dataclass(frozen=True)
class FourParameterUncertainty:
    """Fisher information and covariance of the four-parameter sine fit.

    Attributes:
        information: ``J' J / s^2`` for ``(c, p, q, w)``.
        covariance: ``s^2 (J' J)^-1``.
        standard_deviations: Square roots of its diagonal.
        covariance_known_frequency: ``s^2 (X' X)^-1`` of ``(c, p, q)`` when
            ``w`` is known.
        inflation: Ratio of the diagonal of ``covariance`` (first three
            entries) to the known-frequency diagonal; at least one.
        amplitude_phase_omega: ``(R, phi, w)``.
        covariance_polar: Covariance of ``(R, phi, w)`` by the delta method.

    References:
        [EQ-MEAS-SIG-121].

    """

    information: Matrix
    covariance: Matrix
    standard_deviations: Vector
    covariance_known_frequency: Matrix
    inflation: Vector
    amplitude_phase_omega: Vector
    covariance_polar: Matrix


@dataclass(frozen=True)
class ClockErrorEffect:
    """Covariance of a sine fit caused by an AR(1) clock error.

    Attributes:
        theta: True ``(c, p, q)`` (``c = 0``), with ``w`` appended when the
            frequency is fitted.
        derivative: ``f'(t_n)`` at the nominal instants.
        gain: ``L``, mapping the sample errors to parameter errors.
        sample_covariance: ``D C D``, the covariance of the sample errors.
        covariance_timing: ``L D C D L'``.
        covariance_noise: ``noise_sd^2 L L'`` (zero without noise).
        covariance: Sum of the two (independent) parts.
        polar: ``(R, phi)`` with ``w`` appended when it is fitted.
        covariance_polar_timing: Delta-method covariance of ``polar`` from
            the timing part.
        covariance_polar: The same for the total covariance.
        rho: The AR(1) coefficient.
        sd: Standard deviation of the instants' error.
        frequency_known: Whether the fit has the known frequency.

    References:
        [EQ-MEAS-SIG-122].

    """

    theta: Vector
    derivative: Vector
    gain: Matrix
    sample_covariance: Matrix
    covariance_timing: Matrix
    covariance_noise: Matrix
    covariance: Matrix
    polar: Vector
    covariance_polar_timing: Matrix
    covariance_polar: Matrix
    rho: float
    sd: float
    frequency_known: bool


@_equation("EQ-MEAS-SIG-120")
def _check_times(times: Sequence[float], minimum: int) -> Vector:
    """Return validated sampling times.

    Args:
        times: Candidate times.
        minimum: Smallest admissible number of samples.

    Returns:
        The times as a tuple.

    Raises:
        ValueError: If there are fewer than ``minimum`` samples.

    References:
        [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

    """
    t = as_vector(times, name="times")
    if len(t) < minimum:
        raise ValueError(f"at least {minimum} samples are required")
    return t


@_equation("EQ-MEAS-SIG-120")
def _positive(value: float, name: str) -> float:
    """Return a finite positive number.

    Args:
        value: Candidate.
        name: Name for the message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not finite and positive.

    References:
        [EQ-MEAS-SIG-120]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if x <= 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_equation("EQ-MEAS-SIG-120")
@_scientific_method(
    "uncertis.sine_fit_frequency_jacobian",
    operation="measurement.dynamics.sine_fit_sensitivity",
)
def sine_fit_frequency_jacobian(
    times: Sequence[float], sine: float, cosine: float, omega: float
) -> Matrix:
    """Return the Jacobian of ``c + p sin(w t) + q cos(w t)`` in ``(c, p, q, w)``.

    Args:
        times: Sampling times.
        sine: Coefficient ``p``.
        cosine: Coefficient ``q``.
        omega: Angular frequency ``w``.

    Returns:
        Rows ``(1, sin(w t), cos(w t), t (p cos(w t) - q sin(w t)))``.

    Equation:
        [EQ-MEAS-SIG-120].

    References:
        [EQ-MEAS-SIG-120].

    """
    t = as_vector(times, name="times")
    rows = []
    for x in t:
        s = math.sin(omega * x)
        c = math.cos(omega * x)
        rows.append((1.0, s, c, x * (sine * c - cosine * s)))
    return tuple(rows)


@_equation("EQ-MEAS-SIG-120")
def _residual_sum_squares(
    t: Vector, y: Vector, c: float, p: float, q: float, w: float
) -> float:
    """Return the sum of squared residuals of the four-parameter model.

    Args:
        t: Sampling times.
        y: Samples.
        c: Offset.
        p: Coefficient of the sine.
        q: Coefficient of the cosine.
        w: Angular frequency.

    Returns:
        ``sum (y - c - p sin(w t) - q cos(w t))^2``.

    References:
        [EQ-MEAS-SIG-120].

    """
    return math.fsum(
        (v - c - p * math.sin(w * x) - q * math.cos(w * x)) ** 2
        for x, v in zip(t, y, strict=True)
    )


@_equation("EQ-MEAS-SIG-120")
def _normal_equations(jac: Matrix, resid: Vector) -> tuple[Matrix, Vector]:
    """Return ``J' J`` and ``J' r``.

    Args:
        jac: Jacobian, ``N x m``.
        resid: Residuals, length ``N``.

    Returns:
        The normal matrix and right-hand side.

    References:
        [EQ-MEAS-SIG-120].

    """
    jt = transpose(jac)
    normal = matmul(jt, jac)
    rhs = tuple(math.fsum(a * b for a, b in zip(row, resid, strict=True)) for row in jt)
    return normal, rhs


@_equation("EQ-MEAS-SIG-120")
@_scientific_method(
    "uncertis.fit_sine_unknown_frequency",
    operation="measurement.dynamics.sine_parameter_fit",
)
def fit_sine_unknown_frequency(
    times: Sequence[float],
    values: Sequence[float],
    omega0: float,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-13,
) -> FourParameterFit:
    """Fit ``c + p sin(w t) + q cos(w t)`` with an unknown ``w`` by Gauss-Newton.

    The iteration starts from the three-parameter linear fit at ``omega0``
    (derived here), solves ``J' J delta = J' r`` with the Jacobian of
    :func:`sine_fit_frequency_jacobian` and halves the step until the sum of
    squares does not increase. The first guess must lie in the basin of the
    least-squares frequency, as for any nonlinear fit (about a fraction of
    ``2 pi / (N dt)`` of the record's frequency resolution).

    Args:
        times: Sampling times.
        values: Samples.
        omega0: First guess of the angular frequency, positive.
        max_iterations: Iteration limit.
        tolerance: Relative step of ``w`` that stops the iteration.

    Returns:
        The :class:`FourParameterFit`.

    Raises:
        ValueError: If the inputs are invalid, there are fewer than five
            samples or the normal matrix is singular.

    Equation:
        [EQ-MEAS-SIG-120].

    References:
        [EQ-MEAS-SIG-120].

    """
    t = _check_times(times, 5)
    y = as_vector(values, name="values")
    if len(y) != len(t):
        raise ValueError("times and values must have equal length")
    w = _positive(omega0, "omega0")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    start = sine_fit(t, y, [w])
    c, p, q = start.coefficients
    rss = _residual_sum_squares(t, y, c, p, q, w)
    iterations = 0
    converged = False
    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        jac = sine_fit_frequency_jacobian(t, p, q, w)
        resid = tuple(
            v - c - p * math.sin(w * x) - q * math.cos(w * x)
            for x, v in zip(t, y, strict=True)
        )
        normal, rhs = _normal_equations(jac, resid)
        try:
            delta = solve_spd(normal, rhs)
        except (ValueError, ArithmeticError) as error:
            raise ValueError("the four-parameter normal matrix is singular") from error
        step = 1.0
        accepted = False
        for _ in range(40):
            trial_w = w + step * delta[3]
            if trial_w > 0.0:
                trial = (
                    c + step * delta[0],
                    p + step * delta[1],
                    q + step * delta[2],
                    trial_w,
                )
                trial_rss = _residual_sum_squares(t, y, *trial)
                if trial_rss <= rss:
                    accepted = True
                    break
            step *= 0.5
        if not accepted:
            converged = abs(delta[3]) <= tolerance * w
            break
        c, p, q, w = trial
        rss = trial_rss
        if abs(step * delta[3]) <= tolerance * w:
            converged = True
            break
    n = len(t)
    variance = rss / (n - 4)
    jac = sine_fit_frequency_jacobian(t, p, q, w)
    cov_unit = inverse_spd(matmul(transpose(jac), jac))
    cov = tuple(tuple(variance * v for v in row) for row in cov_unit)
    return FourParameterFit(
        offset=c,
        sine=p,
        cosine=q,
        omega=w,
        amplitude=math.hypot(p, q),
        phase=math.atan2(q, p),
        residual_sum_squares=rss,
        residual_variance=variance,
        iterations=iterations,
        converged=converged,
        start_omega=float(omega0),
        start_amplitude=start.amplitudes[0],
        covariance=cov,
    )


@_equation("EQ-MEAS-SIG-121")
def _polar_jacobian(sine: float, cosine: float, with_omega: bool) -> Matrix:
    """Return the Jacobian of ``(R, phi[, w])`` in ``(c, p, q[, w])``.

    Args:
        sine: Coefficient ``p``.
        cosine: Coefficient ``q``.
        with_omega: Whether the frequency is a fitted parameter.

    Returns:
        A ``2 x 3`` or ``3 x 4`` matrix.

    Raises:
        ValueError: If the amplitude is zero.

    References:
        [EQ-MEAS-SIG-121].

    """
    r2 = sine * sine + cosine * cosine
    if r2 <= 0.0:
        raise ValueError("the amplitude must be positive")
    r = math.sqrt(r2)
    rows = [
        (0.0, sine / r, cosine / r),
        (0.0, -cosine / r2, sine / r2),
    ]
    if with_omega:
        return tuple((*row, 0.0) for row in rows) + ((0.0, 0.0, 0.0, 1.0),)
    return tuple(rows)


@_equation("EQ-MEAS-SIG-121")
def _congruence(a: Matrix, cov: Matrix) -> Matrix:
    """Return ``A cov A'``.

    Args:
        a: Matrix ``r x m``.
        cov: Matrix ``m x m``.

    Returns:
        The ``r x r`` product.

    References:
        [EQ-MEAS-SIG-121].

    """
    return matmul(matmul(a, cov), transpose(a))


@_equation("EQ-MEAS-SIG-121")
@_scientific_method(
    "uncertis.sine_fit_frequency_covariance",
    operation="measurement.dynamics.sine_fit_uncertainty",
)
def sine_fit_frequency_covariance(
    times: Sequence[float],
    sine: float,
    cosine: float,
    omega: float,
    sd: float,
) -> FourParameterUncertainty:
    """Return the Fisher information and covariance of the four-parameter fit.

    Args:
        times: Sampling times.
        sine: Coefficient ``p`` of ``sin(w t)``.
        cosine: Coefficient ``q`` of ``cos(w t)``.
        omega: Angular frequency ``w``.
        sd: Standard deviation ``s`` of the white noise.

    Returns:
        The :class:`FourParameterUncertainty`.

    Raises:
        ValueError: If the inputs are invalid, the amplitude is zero or the
            information is singular.

    Equation:
        [EQ-MEAS-SIG-121].

    References:
        [EQ-MEAS-SIG-121].

    """
    t = _check_times(times, 5)
    s = _positive(sd, "sd")
    w = _positive(omega, "omega")
    jac = sine_fit_frequency_jacobian(t, sine, cosine, w)
    normal = matmul(transpose(jac), jac)
    try:
        inv = inverse_spd(normal)
    except (ValueError, ArithmeticError) as error:
        raise ValueError("the four-parameter information is singular") from error
    s2 = s * s
    cov = tuple(tuple(s2 * v for v in row) for row in inv)
    info = tuple(tuple(v / s2 for v in row) for row in normal)
    x3 = tuple(row[:3] for row in jac)
    inv3 = inverse_spd(matmul(transpose(x3), x3))
    cov3 = tuple(tuple(s2 * v for v in row) for row in inv3)
    sds = tuple(math.sqrt(cov[i][i]) for i in range(4))
    inflation = tuple(cov[i][i] / cov3[i][i] for i in range(3))
    polar = _polar_jacobian(sine, cosine, True)
    return FourParameterUncertainty(
        information=info,
        covariance=cov,
        standard_deviations=sds,
        covariance_known_frequency=cov3,
        inflation=inflation,
        amplitude_phase_omega=(math.hypot(sine, cosine), math.atan2(cosine, sine), w),
        covariance_polar=_congruence(polar, cov),
    )


@_equation("EQ-MEAS-SIG-122")
@_scientific_method(
    "uncertis.sine_fit_frequency.ar1_covariance",
    operation="measurement.signal.ar1_sequence_covariance",
)
def ar1_covariance(n: int, sd: float, rho: float) -> Matrix:
    """Return the covariance ``sd^2 rho^|i - j|`` of a stationary AR(1) sequence.

    Args:
        n: Number of instants.
        sd: Marginal standard deviation, non-negative.
        rho: Lag-one coefficient in ``[-1, 1]`` (``1`` is a common delay,
            ``0`` independent jitter).

    Returns:
        The ``n x n`` Toeplitz matrix.

    Raises:
        ValueError: If ``n < 1``, ``sd`` is negative or ``|rho| > 1``.

    Equation:
        [EQ-MEAS-SIG-122].

    References:
        [EQ-MEAS-SIG-122].

    """
    if n < 1:
        raise ValueError("n must be at least 1")
    s = require_finite_real(sd, name="sd")
    r = require_finite_real(rho, name="rho")
    if s < 0.0:
        raise ValueError("sd must not be negative")
    if abs(r) > 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    s2 = s * s
    return tuple(tuple(s2 * r ** abs(i - j) for j in range(n)) for i in range(n))


@_equation("EQ-MEAS-SIG-093")
@_equation("EQ-MEAS-SIG-122")
@_scientific_method(
    "uncertis.sine_fit_ar1_clock_effect",
    operation="measurement.timing.sine_fit_clock_error",
)
def sine_fit_ar1_clock_effect(
    times: Sequence[float],
    omega: float,
    amplitude: float,
    phase: float,
    sd: float,
    rho: float,
    *,
    frequency_known: bool = False,
    noise_sd: float = 0.0,
) -> ClockErrorEffect:
    """Return the covariance of a sine fit under an AR(1) error of the instants.

    The true signal is ``A sin(w t + phi)`` (so ``p = A cos phi`` and ``q = A
    sin phi``); it is sampled at ``t_n + d_n`` and fitted at ``t_n``, either
    with the known frequency (three parameters) or with the frequency fitted
    (four parameters). The covariance of the parameters is ``L D C D L'``
    with ``D = diag(f'(t_n))`` and ``C`` from :func:`ar1_covariance`; white
    measurement noise of standard deviation ``noise_sd`` adds ``noise_sd^2 L L'``.

    Args:
        times: Nominal sampling times.
        omega: True angular frequency, positive.
        amplitude: True amplitude, positive.
        phase: True phase.
        sd: Standard deviation of the error of an instant.
        rho: AR(1) coefficient in ``[-1, 1]``.
        frequency_known: Fit only ``(c, p, q)`` at the true frequency.
        noise_sd: Standard deviation of the additive white noise.

    Returns:
        The :class:`ClockErrorEffect`.

    Raises:
        ValueError: If an input is invalid or the design is singular.

    Equation:
        [EQ-MEAS-SIG-122].

    References:
        [EQ-MEAS-SIG-122], [EQ-MEAS-SIG-093].

    """
    t = _check_times(times, 5)
    w = _positive(omega, "omega")
    a = _positive(amplitude, "amplitude")
    ph = require_finite_real(phase, name="phase")
    ns = require_finite_real(noise_sd, name="noise_sd")
    if ns < 0.0:
        raise ValueError("noise_sd must not be negative")
    p = a * math.cos(ph)
    q = a * math.sin(ph)
    n = len(t)
    cov_d = ar1_covariance(n, sd, rho)
    deriv = tuple(w * (p * math.cos(w * x) - q * math.sin(w * x)) for x in t)
    jac = sine_fit_frequency_jacobian(t, p, q, w)
    design = tuple(row[:3] for row in jac) if frequency_known else jac
    try:
        inv = inverse_spd(matmul(transpose(design), design))
    except (ValueError, ArithmeticError) as error:
        raise ValueError("the sine-fit design is singular") from error
    dt = transpose(design)
    gain = matmul(inv, dt)
    m = len(gain)
    scaled = tuple(
        tuple(g * d for g, d in zip(row, deriv, strict=True)) for row in gain
    )
    cov_y = tuple(
        tuple(deriv[i] * cov_d[i][j] * deriv[j] for j in range(n)) for i in range(n)
    )
    timing = _congruence(scaled, cov_d)
    noise = tuple(
        tuple(ns * ns * v for v in row) for row in matmul(gain, transpose(gain))
    )
    total = tuple(tuple(timing[i][j] + noise[i][j] for j in range(m)) for i in range(m))
    polar_j = _polar_jacobian(p, q, not frequency_known)
    theta = (0.0, p, q) if frequency_known else (0.0, p, q, w)
    polar = (a, math.atan2(q, p)) if frequency_known else (a, math.atan2(q, p), w)
    return ClockErrorEffect(
        theta=theta,
        derivative=deriv,
        gain=gain,
        sample_covariance=cov_y,
        covariance_timing=timing,
        covariance_noise=noise,
        covariance=total,
        polar=polar,
        covariance_polar_timing=_congruence(polar_j, timing),
        covariance_polar=_congruence(polar_j, total),
        rho=float(rho),
        sd=float(sd),
        frequency_known=frequency_known,
    )
