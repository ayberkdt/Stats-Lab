"""Effect of a timing error on a fitted sine and on a first-order calibration.

A dynamic calibration fits a sine of known frequencies to the sampled input
and output of a device and reads gain and phase from the two fits.
:mod:`uncertis.measurement.dynamics.timing_uncertainty` gives the bias and covariance
of the *samples* when the time base carries an error. This module carries
them through the linear least-squares fit and through the map from fitted
amplitudes and phases to the parameters of a first-order system.

Sine fit. The model is ``y(t) = c + sum_k p_k sin(omega_k t) + q_k cos(omega_k
t)`` with known ``omega_k``, so ``theta = (c, p_1, q_1, ...)`` is the linear
least-squares solution ``theta = L y``, ``L = (X'X)^-1 X'``. Samples that carry
a timing effect ``dy`` (bias ``b`` and covariance ``C``) move the parameters by
``L dy``, so ``bias(theta) = L b`` and ``Cov(theta) = L C L'``. Amplitude
``R_k = hypot(p_k, q_k)`` and phase ``phi_k = atan2(q_k, p_k)`` of ``A sin(omega
t + phi)`` follow by the delta method, with the curvature term
``tr(H Cov) / 2`` added for the bias at order two (the bias of ``theta`` is of
the same order ``s^2``) [EQ-MEAS-SIG-093]. For a delay common to all samples
the effect is exact in the following sense: the amplitude does not change, the
phase moves by ``omega d``, and the order-two bias of both vanishes once the
curvature is included (derived here and tested to rounding).

First-order system. For ``H(j omega) = g / (1 + j omega tau)`` the fitted
gain ``G = R_out / R_in`` and phase ``Phi = phi_out - phi_in`` give ``tau =
-tan(Phi) / omega`` and ``g = G / cos(Phi)``. A timing error of the output
record, of the input record, or of both (independent of each other) moves the
two fits, and the map from ``(R_in, phi_in, R_out, phi_out)`` to ``(G, Phi, g,
tau)`` carries the covariance and, at order two, the bias [EQ-MEAS-SIG-094].
With a delay ``d`` of the output record alone and ``s = sd(d)`` the
first-order variances are ``Var Phi = omega^2 s^2``, ``Var tau = (1 + omega^2
tau^2)^2 s^2``, ``Var g = g^2 omega^4 tau^2 s^2`` and ``Var G = 0``.

Everything is derived here (Taylor expansion, delta method, linear least
squares) and checked in the tests by exact shifting of the test signals and
by seeded simulation; no published form was read. The first-order covariance
treats the fit as linear in the samples, which is exact, and the delta method
for amplitude, phase, gain and ``tau`` is first order in the timing error: it
is not a statement about errors comparable to a period.

Complexity: ``O(N^2 m)`` for ``N`` samples and ``m = 2K + 1`` parameters (the
dense covariance of the samples), pure Python.

References:
    [EQ-MEAS-SIG-082], [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-094],
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics._shared import wrap as _wrap
from uncertis.measurement.dynamics.timing_uncertainty import (
    Sinusoid,
    sinusoid_samples,
    timing_error_moments,
)
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    inverse_spd,
    matmul,
    transpose,
)

__all__ = [
    "DynamicCalibrationTimingEffect",
    "SineFit",
    "SineFitTimingEffect",
    "dynamic_calibration_timing_effect",
    "first_order_parameters",
    "first_order_response",
    "fit_first_order_calibration",
    "sine_fit",
    "sine_fit_gain",
    "sine_fit_timing_effect",
]


@dataclass(frozen=True)
class SineFit:
    """Least-squares fit of sines with known frequencies.

    Attributes:
        coefficients: ``(c, p_1, q_1, ...)`` (without ``c`` when the fit has
            no offset).
        offset: The fitted ``c`` (zero without an offset).
        amplitudes: ``R_k = hypot(p_k, q_k)``.
        phases: ``phi_k = atan2(q_k, p_k)`` of ``R sin(omega t + phi)``.
        omegas: The frequencies fitted.

    References:
        [EQ-MEAS-SIG-093].

    """

    coefficients: Vector
    offset: float
    amplitudes: Vector
    phases: Vector
    omegas: Vector


@dataclass(frozen=True)
class SineFitTimingEffect:
    """Bias and covariance of a sine fit caused by a timing error.

    Attributes:
        theta: True coefficients ``(c, p_1, q_1, ...)`` of the signal
            (``c = 0``; without ``c`` when the fit has no offset).
        amplitudes: True amplitudes ``R_k``.
        phases: True phases ``phi_k``.
        bias_theta: Bias of the coefficients.
        covariance_theta: Covariance of the coefficients.
        bias_polar: Bias of ``(R_1 .. R_K, phi_1 .. phi_K)``.
        covariance_polar: Covariance of the same vector.
        covariance_theta_first: Covariance of the coefficients from the
            first-order moments only (equal to ``covariance_theta`` at
            order one); the curvature term of the order-two bias uses it, so
            that the bias stays consistent to order ``s^2``.
        covariance_polar_first: The same for amplitudes and phases.
        correlation: ``"independent"`` (jitter) or ``"common"`` (delay).
        order: ``1`` or ``2``.

    References:
        [EQ-MEAS-SIG-093].

    """

    theta: Vector
    amplitudes: Vector
    phases: Vector
    bias_theta: Vector
    covariance_theta: Matrix
    bias_polar: Vector
    covariance_polar: Matrix
    covariance_theta_first: Matrix
    covariance_polar_first: Matrix
    correlation: str
    order: int


@_equation("EQ-MEAS-SIG-093")
def _design(times: Sequence[float], omegas: Sequence[float], offset: bool) -> Matrix:
    """Return the design matrix of the sine fit.

    Args:
        times: Sampling times.
        omegas: Angular frequencies.
        offset: Whether a constant column comes first.

    Returns:
        Rows ``(1, sin omega_1 t, cos omega_1 t, ...)``.

    References:
        [EQ-MEAS-SIG-093]. No mathematical equation is evaluated.

    """
    rows = []
    for t in times:
        row = [1.0] if offset else []
        for w in omegas:
            row.extend((math.sin(w * t), math.cos(w * t)))
        rows.append(tuple(row))
    return tuple(rows)


@_equation("EQ-MEAS-SIG-093")
def _gain_matrix(
    times: Sequence[float], omegas: Sequence[float], offset: bool
) -> Matrix:
    """Return ``L = (X'X)^-1 X'`` of the sine fit.

    Args:
        times: Sampling times.
        omegas: Angular frequencies.
        offset: Whether the model has a constant.

    Returns:
        The ``m x N`` matrix that maps samples to coefficients.

    Raises:
        ValueError: If there are fewer samples than parameters or the
            design is rank deficient.

    References:
        [EQ-MEAS-SIG-093].

    """
    x = _design(times, omegas, offset)
    if len(x) < len(x[0]):
        raise ValueError("fewer samples than fitted parameters")
    xt = transpose(x)
    try:
        inv = inverse_spd(matmul(xt, x))
    except (ValueError, ArithmeticError) as error:
        raise ValueError("the sine-fit design is rank deficient") from error
    return matmul(inv, xt)


@_equation("EQ-MEAS-SIG-093")
def _check_omegas(omegas: Sequence[float]) -> Vector:
    """Return validated positive angular frequencies.

    Args:
        omegas: Candidate frequencies.

    Returns:
        The frequencies as a tuple.

    Raises:
        ValueError: If there is none, one is not positive or two coincide.

    References:
        [EQ-MEAS-SIG-093]. No mathematical equation is evaluated.

    """
    w = as_vector(omegas, name="omegas")
    if not w:
        raise ValueError("omegas must not be empty")
    if any(v <= 0.0 for v in w):
        raise ValueError("omegas must be positive")
    if len({round(v, 12) for v in w}) != len(w):
        raise ValueError("omegas must be distinct")
    return w


@_equation("EQ-MEAS-SIG-093")
def _polar(theta: Vector, offset: bool) -> tuple[Vector, Vector]:
    """Return amplitudes and phases of the sine coefficients.

    Args:
        theta: ``(c, p_1, q_1, ...)`` or without ``c``.
        offset: Whether ``c`` is present.

    Returns:
        ``(R, phi)`` per component.

    References:
        [EQ-MEAS-SIG-093].

    """
    pq = theta[1:] if offset else theta
    amps = tuple(math.hypot(pq[2 * k], pq[2 * k + 1]) for k in range(len(pq) // 2))
    phs = tuple(math.atan2(pq[2 * k + 1], pq[2 * k]) for k in range(len(pq) // 2))
    return amps, phs


@_equation("EQ-MEAS-SIG-093")
@_scientific_method("uncertis.sine_fit", operation="measurement.timing.sinusoid_fit")
def sine_fit(
    times: Sequence[float],
    values: Sequence[float],
    omegas: Sequence[float],
    *,
    offset: bool = True,
) -> SineFit:
    """Fit ``c + sum_k R_k sin(omega_k t + phi_k)`` by linear least squares.

    Args:
        times: Sampling times.
        values: Samples, one per time.
        omegas: Known angular frequencies, positive and distinct.
        offset: Whether a constant is fitted.

    Returns:
        The :class:`SineFit`.

    Raises:
        ValueError: If the lengths differ, the frequencies are invalid,
            there are too few samples or the design is rank deficient.

    Equation:
        [EQ-MEAS-SIG-093].

    References:
        [EQ-MEAS-SIG-093].

    """
    t = as_vector(times, name="times")
    y = as_vector(values, name="values")
    w = _check_omegas(omegas)
    if len(t) != len(y):
        raise ValueError("times and values must have equal length")
    gain = _gain_matrix(t, w, offset)
    theta = tuple(math.fsum(a * b for a, b in zip(row, y, strict=True)) for row in gain)
    amps, phs = _polar(theta, offset)
    return SineFit(theta, theta[0] if offset else 0.0, amps, phs, w)


@_equation("EQ-MEAS-SIG-093")
@_scientific_method(
    "uncertis.sine_fit_gain", operation="measurement.timing.sinusoid_fit_map"
)
def sine_fit_gain(
    times: Sequence[float], omegas: Sequence[float], *, offset: bool = True
) -> Matrix:
    """Return the matrix ``L = (X'X)^-1 X'`` that maps samples to coefficients.

    Args:
        times: Sampling times.
        omegas: Known angular frequencies.
        offset: Whether a constant is fitted.

    Returns:
        The ``m x N`` matrix.

    Raises:
        ValueError: If the inputs are invalid or the design is rank
            deficient.

    Equation:
        [EQ-MEAS-SIG-093].

    References:
        [EQ-MEAS-SIG-093].

    """
    return _gain_matrix(as_vector(times, name="times"), _check_omegas(omegas), offset)


@_equation("EQ-MEAS-SIG-093")
def _polar_derivatives(p: float, q: float) -> tuple[Vector, Vector, Matrix, Matrix]:
    """Return gradients and Hessians of amplitude and phase in ``(p, q)``.

    Args:
        p: Sine coefficient.
        q: Cosine coefficient.

    Returns:
        ``(grad R, grad phi, Hess R, Hess phi)`` with ``R = hypot(p, q)`` and
        ``phi = atan2(q, p)``: ``grad R = (p, q) / R``, ``grad phi = (-q, p) /
        R^2``, ``Hess R = (I - u u') / R`` with ``u = (p, q) / R`` and ``Hess
        phi = [[2 p q, q^2 - p^2], [q^2 - p^2, -2 p q]] / R^4``.

    Raises:
        ValueError: If ``p = q = 0``.

    References:
        [EQ-MEAS-SIG-093].

    """
    r2 = p * p + q * q
    if r2 <= 0.0:
        raise ValueError("a component of zero amplitude has no phase")
    r = math.sqrt(r2)
    ur = (p / r, q / r)
    hr = (
        ((1.0 - ur[0] * ur[0]) / r, -ur[0] * ur[1] / r),
        (-ur[0] * ur[1] / r, (1.0 - ur[1] * ur[1]) / r),
    )
    r4 = r2 * r2
    hp = (
        (2.0 * p * q / r4, (q * q - p * p) / r4),
        ((q * q - p * p) / r4, -2.0 * p * q / r4),
    )
    return ur, (-q / r2, p / r2), hr, hp


@_equation("EQ-MEAS-SIG-082")
@_equation("EQ-MEAS-SIG-093")
@_scientific_method(
    "uncertis.sine_fit_timing_effect",
    operation="measurement.timing.sinusoid_fit_timing_error",
)
def sine_fit_timing_effect(
    times: Sequence[float],
    components: Sequence[Sinusoid],
    sd: float,
    *,
    correlation: str = "common",
    order: int = 1,
    offset: bool = True,
) -> SineFitTimingEffect:
    """Return the effect of a timing error on a fitted sine of known frequencies.

    The true signal is the sum of ``components`` (no constant); the fit uses
    the components' frequencies. The sample bias ``b`` and covariance ``C``
    of :func:`uncertis.measurement.timing_error_moments` are carried to the
    coefficients as ``L b`` and ``L C L'`` and then to amplitude and phase by
    the delta method, with ``tr(H Cov) / 2`` added to the bias at order two.

    Args:
        times: Nominal sampling times.
        components: The true sinusoids (amplitudes positive).
        sd: Standard deviation of the timing error, in the time unit.
        correlation: ``"common"`` (a delay) or ``"independent"`` (jitter).
        order: ``1`` (covariance only, no bias) or ``2`` (bias and the next
            covariance terms).
        offset: Whether the fit has a constant.

    Returns:
        A :class:`SineFitTimingEffect`.

    Raises:
        ValueError: If an option is invalid, a component has no amplitude, or
            the design is rank deficient.

    Equation:
        [EQ-MEAS-SIG-093].

    References:
        [EQ-MEAS-SIG-082], [EQ-MEAS-SIG-093].

    """
    t = as_vector(times, name="times")
    comps = tuple(components)
    if not comps:
        raise ValueError("components must not be empty")
    omegas = _check_omegas([c.omega for c in comps])
    if any(c.amplitude <= 0.0 for c in comps):
        raise ValueError("component amplitudes must be positive")
    gain = _gain_matrix(t, omegas, offset)
    derivs = [sinusoid_samples(comps, t, order=o) for o in (1, 2, 3)]
    moments = timing_error_moments(
        derivs if order == 2 else derivs[:1], sd, correlation=correlation, order=order
    )
    n = len(t)
    m = len(gain)
    bias_theta = tuple(
        math.fsum(gain[i][j] * moments.bias[j] for j in range(n)) for i in range(m)
    )

    def sandwich(cov: Matrix) -> Matrix:
        """Return ``L C L'`` for a sample covariance ``C``.

        Args:
            cov: The ``N x N`` covariance of the samples.

        Returns:
            The ``m x m`` covariance of the coefficients.

        References:
            [EQ-MEAS-SIG-093].

        """
        lc = matmul(gain, cov)
        return tuple(
            tuple(math.fsum(lc[i][k] * gain[j][k] for k in range(n)) for j in range(m))
            for i in range(m)
        )

    cov_theta = sandwich(moments.covariance)
    cov_theta_first = (
        cov_theta
        if order == 1
        else sandwich(
            timing_error_moments(
                derivs[:1], sd, correlation=correlation, order=1
            ).covariance
        )
    )
    truth: list[float] = [0.0] if offset else []
    for c in comps:
        truth.extend((c.amplitude * math.cos(c.phase), c.amplitude * math.sin(c.phase)))
    theta = tuple(truth)
    amps, phs = _polar(theta, offset)
    k_count = len(comps)
    base = 1 if offset else 0
    jac = [[0.0] * m for _ in range(2 * k_count)]
    bias_polar = [0.0] * (2 * k_count)
    for k in range(k_count):
        ip, iq = base + 2 * k, base + 2 * k + 1
        gr, gp, hr, hp = _polar_derivatives(theta[ip], theta[iq])
        jac[k][ip], jac[k][iq] = gr
        jac[k_count + k][ip], jac[k_count + k][iq] = gp
        if order == 2:
            sub = (
                (cov_theta_first[ip][ip], cov_theta_first[ip][iq]),
                (cov_theta_first[iq][ip], cov_theta_first[iq][iq]),
            )
            bias_polar[k] = (
                gr[0] * bias_theta[ip]
                + gr[1] * bias_theta[iq]
                + 0.5 * sum(hr[a][b] * sub[a][b] for a in range(2) for b in range(2))
            )
            bias_polar[k_count + k] = (
                gp[0] * bias_theta[ip]
                + gp[1] * bias_theta[iq]
                + 0.5 * sum(hp[a][b] * sub[a][b] for a in range(2) for b in range(2))
            )
    jmat = tuple(tuple(r) for r in jac)

    def polar_cov(cov: Matrix) -> Matrix:
        """Return ``J C J'`` for a coefficient covariance ``C``.

        Args:
            cov: The ``m x m`` covariance of the coefficients.

        Returns:
            The covariance of amplitudes and phases.

        References:
            [EQ-MEAS-SIG-093].

        """
        jc = matmul(jmat, cov)
        return tuple(
            tuple(
                math.fsum(jc[i][k] * jac[j][k] for k in range(m))
                for j in range(2 * k_count)
            )
            for i in range(2 * k_count)
        )

    cov_polar = polar_cov(cov_theta)
    cov_polar_first = cov_polar if order == 1 else polar_cov(cov_theta_first)
    return SineFitTimingEffect(
        theta,
        amps,
        phs,
        bias_theta,
        cov_theta,
        tuple(bias_polar),
        cov_polar,
        cov_theta_first,
        cov_polar_first,
        correlation,
        order,
    )


@_equation("EQ-MEAS-SIG-094")
@_scientific_method(
    "uncertis.first_order_response",
    operation="measurement.dynamics.first_order_frequency_response",
)
def first_order_response(omega: float, gain: float, tau: float) -> tuple[float, float]:
    """Return the steady-state gain and phase of ``g / (1 + j omega tau)``.

    Args:
        omega: Angular frequency, positive.
        gain: Static gain ``g``.
        tau: Time constant, non-negative.

    Returns:
        ``(g / sqrt(1 + omega^2 tau^2), -atan(omega tau))``.

    Raises:
        ValueError: If a value is not finite or out of range.

    Equation:
        [EQ-MEAS-SIG-094].

    References:
        [EQ-MEAS-SIG-094].

    """
    w = require_finite_real(omega, name="omega")
    g = require_finite_real(gain, name="gain")
    t = require_finite_real(tau, name="tau")
    if w <= 0.0 or t < 0.0:
        raise ValueError("omega must be positive and tau non-negative")
    return g / math.sqrt(1.0 + (w * t) ** 2), -math.atan(w * t)


@_equation("EQ-MEAS-SIG-094")
@_scientific_method(
    "uncertis.first_order_parameters",
    operation="measurement.dynamics.first_order_calibration",
)
def first_order_parameters(
    omega: float, gain_ratio: float, phase: float
) -> tuple[float, float]:
    """Return ``(g, tau)`` from a fitted gain ratio and phase at ``omega``.

    ``tau = -tan(Phi) / omega`` and ``g = G / cos(Phi)``.

    Args:
        omega: Angular frequency, positive.
        gain_ratio: ``G = R_out / R_in``.
        phase: ``Phi = phi_out - phi_in`` with ``|Phi| < pi / 2``.

    Returns:
        ``(g, tau)``.

    Raises:
        ValueError: If ``omega`` is not positive or ``|Phi| >= pi / 2``.

    Equation:
        [EQ-MEAS-SIG-094].

    References:
        [EQ-MEAS-SIG-094].

    """
    w = require_finite_real(omega, name="omega")
    big_g = require_finite_real(gain_ratio, name="gain_ratio")
    phi = require_finite_real(phase, name="phase")
    if w <= 0.0:
        raise ValueError("omega must be positive")
    if abs(phi) >= 0.5 * math.pi:
        raise ValueError("a first-order phase must satisfy |phase| < pi / 2")
    return big_g / math.cos(phi), -math.tan(phi) / w


@_equation("EQ-MEAS-SIG-093")
@_equation("EQ-MEAS-SIG-094")
@_scientific_method(
    "uncertis.fit_first_order_calibration",
    operation="measurement.dynamics.first_order_calibration_fit",
)
def fit_first_order_calibration(
    times: Sequence[float],
    inputs: Sequence[float],
    outputs: Sequence[float],
    omegas: Sequence[float],
    *,
    offset: bool = True,
) -> tuple[Vector, Vector, Vector, Vector]:
    """Fit gain, phase and the first-order parameters from two records.

    Args:
        times: Sampling times.
        inputs: Input samples.
        outputs: Output samples at the same times.
        omegas: Known angular frequencies.
        offset: Whether each fit has a constant.

    Returns:
        ``(G, Phi, g, tau)`` per frequency.

    Raises:
        ValueError: If a fit fails or a phase leaves ``(-pi / 2, pi / 2)``.

    Equation:
        [EQ-MEAS-SIG-094].

    References:
        [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-094].

    """
    fi = sine_fit(times, inputs, omegas, offset=offset)
    fo = sine_fit(times, outputs, omegas, offset=offset)
    gains = tuple(o / i for o, i in zip(fo.amplitudes, fi.amplitudes, strict=True))
    phases = tuple(_wrap(o - i) for o, i in zip(fo.phases, fi.phases, strict=True))
    pars = [
        first_order_parameters(w, a, b)
        for w, a, b in zip(fi.omegas, gains, phases, strict=True)
    ]
    return gains, phases, tuple(p[0] for p in pars), tuple(p[1] for p in pars)


@dataclass(frozen=True)
class DynamicCalibrationTimingEffect:
    """Effect of timing errors on the gain, phase and parameters of a device.

    The vectors have length ``4 K`` for ``K`` frequencies, in the order
    ``(G_1 .. G_K, Phi_1 .. Phi_K, g_1 .. g_K, tau_1 .. tau_K)``.

    Attributes:
        omegas: The frequencies.
        values: True ``G``, ``Phi``, ``g`` and ``tau`` in that order.
        bias: Bias of the fitted vector (zero at order one).
        covariance: Covariance of the fitted vector.
        labels: Names of the entries, ``"G[k]"`` and so on.
        order: ``1`` or ``2``.

    References:
        [EQ-MEAS-SIG-094].

    """

    omegas: Vector
    values: Vector
    bias: Vector
    covariance: Matrix
    labels: tuple[str, ...]
    order: int

    @property
    @_equation("EQ-MEAS-SIG-094")
    def standard_deviation(self) -> Vector:
        """Return the square roots of the diagonal of the covariance.

        Returns:
            One standard deviation per entry.

        References:
            [EQ-MEAS-SIG-094]. No mathematical equation is evaluated.

        """
        return tuple(
            math.sqrt(max(self.covariance[i][i], 0.0)) for i in range(len(self.bias))
        )


@_equation("EQ-MEAS-SIG-094")
def _calibration_map(u: Vector, omegas: Vector) -> Vector:
    """Map ``(R_in, phi_in, R_out, phi_out)`` to ``(G, Phi, g, tau)``.

    Args:
        u: The ``4 K`` input vector.
        omegas: The ``K`` frequencies.

    Returns:
        The ``4 K`` output vector.

    References:
        [EQ-MEAS-SIG-094].

    """
    k = len(omegas)
    ri, pi_, ro, po = u[:k], u[k : 2 * k], u[2 * k : 3 * k], u[3 * k :]
    big_g = [ro[j] / ri[j] for j in range(k)]
    phi = [_wrap(po[j] - pi_[j]) for j in range(k)]
    gg = [big_g[j] / math.cos(phi[j]) for j in range(k)]
    tt = [-math.tan(phi[j]) / omegas[j] for j in range(k)]
    return tuple(big_g + phi + gg + tt)


@_equation("EQ-MEAS-SIG-094")
def _calibration_jacobian(u: Vector, omegas: Vector) -> Matrix:
    """Return the analytic Jacobian of :func:`_calibration_map`.

    Args:
        u: The ``4 K`` input vector.
        omegas: The ``K`` frequencies.

    Returns:
        The ``4 K x 4 K`` matrix ``d(G, Phi, g, tau) / d(R_in, phi_in,
        R_out, phi_out)``.

    References:
        [EQ-MEAS-SIG-094].

    """
    k = len(omegas)
    jac = [[0.0] * (4 * k) for _ in range(4 * k)]
    for j in range(k):
        ri, ro = u[j], u[2 * k + j]
        phi = _wrap(u[3 * k + j] - u[k + j])
        big_g = ro / ri
        c = math.cos(phi)
        dg_dphi = big_g * math.sin(phi) / (c * c)
        dt_dphi = -(1.0 + math.tan(phi) ** 2) / omegas[j]
        # G
        jac[j][j] = -ro / (ri * ri)
        jac[j][2 * k + j] = 1.0 / ri
        # Phi
        jac[k + j][k + j] = -1.0
        jac[k + j][3 * k + j] = 1.0
        # g = G / cos Phi
        jac[2 * k + j][j] = jac[j][j] / c
        jac[2 * k + j][2 * k + j] = jac[j][2 * k + j] / c
        jac[2 * k + j][k + j] = -dg_dphi
        jac[2 * k + j][3 * k + j] = dg_dphi
        # tau = -tan Phi / omega
        jac[3 * k + j][k + j] = -dt_dphi
        jac[3 * k + j][3 * k + j] = dt_dphi
    return tuple(tuple(r) for r in jac)


@_equation("EQ-MEAS-SIG-093")
@_equation("EQ-MEAS-SIG-094")
@_scientific_method(
    "uncertis.dynamic_calibration_timing_effect",
    operation="measurement.timing.calibration_error_propagation",
)
def dynamic_calibration_timing_effect(
    times: Sequence[float],
    omegas: Sequence[float],
    gain: float,
    tau: float,
    *,
    input_amplitudes: Sequence[float] | None = None,
    input_phases: Sequence[float] | None = None,
    sd_output: float = 0.0,
    sd_input: float = 0.0,
    correlation_output: str = "common",
    correlation_input: str = "common",
    order: int = 1,
    offset: bool = True,
) -> DynamicCalibrationTimingEffect:
    """Return the effect of timing errors on a first-order calibration.

    The input is ``sum_k A_k sin(omega_k t + phi_k)``; the output is the
    steady-state response of ``g / (1 + j omega tau)``. Each record is fitted
    by :func:`sine_fit`, and ``G``, ``Phi``, ``g`` and ``tau`` are read per
    frequency. The timing error of the output record and that of the input
    record are independent of each other; either may be a delay or jitter.
    The covariance of ``(R_in, phi_in, R_out, phi_out)`` from
    :func:`sine_fit_timing_effect` is carried through the Jacobian of
    ``G = R_out / R_in``, ``Phi = phi_out - phi_in``, ``tau = -tan(Phi) /
    omega`` and ``g = G / cos(Phi)``; at order two the bias adds ``tr(H Cov)
    / 2`` with the second derivatives taken as central differences of the
    analytic Jacobian [EQ-MEAS-SIG-094].

    Args:
        times: Nominal sampling times of both records.
        omegas: Angular frequencies, positive and distinct.
        gain: Static gain ``g``.
        tau: Time constant, positive.
        input_amplitudes: ``A_k`` (default ones).
        input_phases: ``phi_k`` (default zeros).
        sd_output: Standard deviation of the timing error of the output.
        sd_input: Standard deviation of the timing error of the input.
        correlation_output: ``"common"`` or ``"independent"``.
        correlation_input: ``"common"`` or ``"independent"``.
        order: ``1`` or ``2``.
        offset: Whether each fit has a constant.

    Returns:
        A :class:`DynamicCalibrationTimingEffect`.

    Raises:
        ValueError: If an option or length is invalid, ``tau`` is not
            positive, or a fit is rank deficient.

    Equation:
        [EQ-MEAS-SIG-094].

    References:
        [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-094].

    """
    w = _check_omegas(omegas)
    k = len(w)
    amps = (1.0,) * k if input_amplitudes is None else as_vector(input_amplitudes)
    phs = (0.0,) * k if input_phases is None else as_vector(input_phases)
    if len(amps) != k or len(phs) != k:
        raise ValueError("input_amplitudes and input_phases need one value per omega")
    if require_finite_real(tau, name="tau") <= 0.0:
        raise ValueError("tau must be positive")
    comps_in = tuple(
        Sinusoid(a, om, ph) for a, om, ph in zip(amps, w, phs, strict=True)
    )
    comps_out = []
    gp = []
    for c in comps_in:
        gg, ph = first_order_response(c.omega, gain, tau)
        gp.append((gg, ph))
        comps_out.append(Sinusoid(c.amplitude * gg, c.omega, c.phase + ph))
    ein = sine_fit_timing_effect(
        times,
        comps_in,
        sd_input,
        correlation=correlation_input,
        order=order,
        offset=offset,
    )
    eout = sine_fit_timing_effect(
        times,
        comps_out,
        sd_output,
        correlation=correlation_output,
        order=order,
        offset=offset,
    )
    u = tuple(ein.amplitudes + ein.phases + eout.amplitudes + eout.phases)
    bias_u = ein.bias_polar + eout.bias_polar
    n2 = 2 * k
    cov_u = [[0.0] * (4 * k) for _ in range(4 * k)]
    cov1 = [[0.0] * (4 * k) for _ in range(4 * k)]
    for i in range(n2):
        for j in range(n2):
            cov_u[i][j] = ein.covariance_polar[i][j]
            cov1[i][j] = ein.covariance_polar_first[i][j]
            cov_u[n2 + i][n2 + j] = eout.covariance_polar[i][j]
            cov1[n2 + i][n2 + j] = eout.covariance_polar_first[i][j]
    cov_u_m = tuple(tuple(r) for r in cov_u)
    jac = _calibration_jacobian(u, w)
    jc = matmul(jac, cov_u_m)
    m = 4 * k
    cov_w = tuple(
        tuple(math.fsum(jc[i][a] * jac[j][a] for a in range(m)) for j in range(m))
        for i in range(m)
    )
    bias_w = [math.fsum(jac[i][a] * bias_u[a] for a in range(m)) for i in range(m)]
    if order == 2:
        hess_terms = [0.0] * m
        for j in range(m):
            h = 1e-5 * max(1.0, abs(u[j]))
            up = tuple(v + h if i == j else v for i, v in enumerate(u))
            dn = tuple(v - h if i == j else v for i, v in enumerate(u))
            jp = _calibration_jacobian(up, w)
            jm = _calibration_jacobian(dn, w)
            for i in range(m):
                for a in range(m):
                    hess = (jp[i][a] - jm[i][a]) / (2.0 * h)
                    hess_terms[i] += 0.5 * hess * cov1[a][j]
        bias_w = [b + t for b, t in zip(bias_w, hess_terms, strict=True)]
    values = _calibration_map(u, w)
    labels = tuple(
        f"{name}[{j}]" for name in ("G", "Phi", "g", "tau") for j in range(k)
    )
    return DynamicCalibrationTimingEffect(
        w, values, tuple(bias_w), cov_w, labels, order
    )
