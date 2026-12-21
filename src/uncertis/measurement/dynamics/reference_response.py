"""Frequency response of a device against an uncertain reference sensor.

A device under test and a reference sensor are recorded together while both
follow the same sine of known angular frequency ``w``. Each record is fitted
by ``c + p sin(w t) + q cos(w t)``
(:func:`uncertis.measurement.dynamics.timing_calibration.sine_fit`); the pair ``(p, q)``
is written as the complex amplitude ``z = p + i q``, so that ``p sin(w t) +
q cos(w t) = Im(z e^(i w t))``, with modulus ``R = hypot(p, q)`` and argument
``phi = atan2(q, p)``.

**Ratio against an uncertain reference.** The reference sensor is not ideal:
its own response at ``w`` is ``G = g e^(i gamma)`` with a calibration
certificate that gives ``g`` and ``gamma`` with a covariance. The true input
amplitude is then ``z_r / G`` and the response of the device is ``H = G z_y /
z_r``. Its magnitude and phase are ``M = g R_y / R_r`` and ``Phi = gamma +
phi_y - phi_r`` [EQ-MEAS-SIG-130]. The parameter vector is ``theta = (p_y,
q_y, p_r, q_r, g, gamma)``. The amplitude errors of the two records are
correlated when the noise of the two channels is (a common disturbance): the
covariance of the four amplitude coefficients is built from the two white
noise standard deviations and their correlation, and the calibration
covariance of ``(g, gamma)`` is independent of the fits [EQ-MEAS-SIG-132].
The first-order covariance of ``(M, Phi)`` is ``J S J'`` with the analytic
Jacobian ``J`` of ``(M, Phi)`` in ``theta`` and ``S`` the block-diagonal
covariance of ``theta`` [EQ-MEAS-SIG-130]. The second-order bias of the
magnitude is half the trace of the Hessian of ``M`` times ``S`` and likewise
for the phase [EQ-MEAS-SIG-131]. A noise-free reference record, a known
reference amplitude and a calibration of zero uncertainty reduce the result
to the known-reference ratio ``z_y / z_ref``, which
:func:`known_reference_response` computes by a different route (complex
division and the delta method on the real and imaginary parts).

All formulas are derived here (the delta method on the quotient of two
complex amplitudes; the bias is the second-order term of the Taylor
expansion of a smooth function of a random vector) and are checked in the
tests by dense finite differences, by the independent known-reference route
and by seeded simulation. The expansions are local: they need the amplitude
errors small against the reference amplitude. The covariance has no
second-order term and the bias has no fourth-order term; the frequency is
taken as known (a frequency fitted from the same data adds a covariance that
is not propagated here).

Complexity: ``O(N)`` for the fits with the gain matrix of an ``N``-sample
record (``O(N m^2)`` once for the matrix) and ``O(1)`` for the response.

References:
    [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-131],
    [EQ-MEAS-SIG-132], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics.dynamic_calibration import _covariance
from uncertis.measurement.dynamics.timing_calibration import (
    SineFit,
    _design,
    _polar_derivatives,
    sine_fit,
    sine_fit_gain,
)
from uncertis.numerics.linalg import Matrix, as_vector, matmul, transpose

__all__ = [
    "KnownReferenceResponse",
    "ReferenceResponse",
    "SineReferenceResponse",
    "known_reference_response",
    "reference_response",
    "sine_reference_response",
]

_ZERO_2 = ((0.0, 0.0), (0.0, 0.0))
_THETA = ("p_device", "q_device", "p_reference", "q_reference", "g", "gamma")


@dataclass(frozen=True)
class ReferenceResponse:
    """Response of a device against an uncertain reference sensor.

    Attributes:
        response: The complex response ``H = G z_y / z_r``.
        gain: ``M = |H|``.
        phase: ``Phi`` in radians, wrapped to ``(-pi, pi]``.
        names: Names of the six parameters of ``theta``.
        jacobian: ``2 x 6`` Jacobian of ``(M, Phi)`` in ``theta``.
        covariance: First-order covariance of ``(M, Phi)``.
        covariance_fit: The part of ``covariance`` caused by the amplitude
            errors of the two fits (including their correlation).
        covariance_calibration: The part caused by the calibration of the
            reference.
        hessian_gain: ``6 x 6`` Hessian of ``M`` in ``theta``.
        hessian_phase: ``6 x 6`` Hessian of ``Phi`` in ``theta``.
        bias_gain: Second-order bias of ``M``, ``(1 / 2) tr(Hess_M S)``.
        bias_phase: Second-order bias of ``Phi``.

    References:
        [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-131].

    """

    response: complex
    gain: float
    phase: float
    names: tuple[str, ...]
    jacobian: Matrix
    covariance: Matrix
    covariance_fit: Matrix
    covariance_calibration: Matrix
    hessian_gain: Matrix
    hessian_phase: Matrix
    bias_gain: float
    bias_phase: float

    @property
    @_equation("EQ-MEAS-SIG-130")
    def standard_uncertainty_gain(self) -> float:
        """Return the standard uncertainty of the magnitude.

        Returns:
            The square root of the first entry of ``covariance``.

        References:
            [EQ-MEAS-SIG-130].

        """
        return math.sqrt(self.covariance[0][0])

    @property
    @_equation("EQ-MEAS-SIG-130")
    def standard_uncertainty_phase(self) -> float:
        """Return the standard uncertainty of the phase in radians.

        Returns:
            The square root of the last diagonal entry of ``covariance``.

        References:
            [EQ-MEAS-SIG-130].

        """
        return math.sqrt(self.covariance[1][1])

    @property
    @_equation("EQ-MEAS-SIG-130")
    def correlation(self) -> float:
        """Return the correlation of the magnitude and the phase.

        Returns:
            ``cov(M, Phi) / (u_M u_Phi)``, or ``0`` when a variance is zero.

        References:
            [EQ-MEAS-SIG-130].

        """
        denominator = self.standard_uncertainty_gain * self.standard_uncertainty_phase
        if denominator == 0.0:
            return 0.0
        return self.covariance[0][1] / denominator


@dataclass(frozen=True)
class KnownReferenceResponse:
    """Response of a device against a reference amplitude known exactly.

    Attributes:
        response: ``H = z_y / z_ref``.
        gain: ``|H|``.
        phase: Argument of ``H`` in radians.
        covariance: First-order covariance of ``(|H|, arg H)``.
        bias_gain: Second-order bias of ``|H|``.

    References:
        [EQ-MEAS-SIG-132].

    """

    response: complex
    gain: float
    phase: float
    covariance: Matrix
    bias_gain: float


@dataclass(frozen=True)
class SineReferenceResponse:
    """Response computed from two simultaneous sine records.

    Attributes:
        result: The :class:`ReferenceResponse`.
        device_fit: Sine fit of the device record.
        reference_fit: Sine fit of the reference record.
        noise_device: White-noise standard deviation of the device record
            (given, or estimated with ``N - m`` degrees of freedom).
        noise_reference: The same for the reference record.
        noise_correlation: Correlation of the two white noises.
        dof: ``N - m``, the residual degrees of freedom of each fit.

    References:
        [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-132].

    """

    result: ReferenceResponse
    device_fit: SineFit
    reference_fit: SineFit
    noise_device: float
    noise_reference: float
    noise_correlation: float
    dof: int


@_equation("EQ-MEAS-SIG-130")
def _complex(value: complex, name: str) -> complex:
    """Return a finite nonzero complex amplitude.

    Args:
        value: The amplitude ``p + i q``.
        name: Name for the message.

    Returns:
        The value as a ``complex``.

    Raises:
        ValueError: If a part is not finite or the amplitude is zero.

    References:
        [EQ-MEAS-SIG-130]. No mathematical equation is evaluated.

    """
    z = complex(value)
    require_finite_real(z.real, name=name)
    require_finite_real(z.imag, name=name)
    if z == 0.0:
        raise ValueError(f"{name} must not be zero")
    return z


@_equation("EQ-MEAS-SIG-131")
def _outer(left: Sequence[float], right: Sequence[float]) -> Matrix:
    """Return the outer product ``left right'``.

    Args:
        left: Column vector.
        right: Row vector.

    Returns:
        The matrix with entries ``left_i right_j``.

    References:
        [EQ-MEAS-SIG-131]. No mathematical equation is evaluated.

    """
    return tuple(tuple(a * b for b in right) for a in left)


@_equation("EQ-MEAS-SIG-130")
def _calibration(
    calibration: tuple[float, float], covariance: Sequence[Sequence[float]]
) -> tuple[float, float, Matrix]:
    """Validate the calibration of the reference sensor.

    Args:
        calibration: ``(g, gamma)``, the gain (positive) and phase of the
            reference sensor at the test frequency.
        covariance: ``2 x 2`` covariance of ``(g, gamma)``.

    Returns:
        ``(g, gamma, covariance)``.

    Raises:
        ValueError: If the gain is not positive or the covariance is invalid.

    References:
        [EQ-MEAS-SIG-130]. No mathematical equation is evaluated.

    """
    if len(calibration) != 2:
        raise ValueError("calibration must be (gain, phase)")
    gain = require_finite_real(calibration[0], name="calibration gain")
    phase = require_finite_real(calibration[1], name="calibration phase")
    if not gain > 0.0:
        raise ValueError("the calibration gain must be positive")
    return gain, phase, _covariance(covariance, 2, "calibration_covariance")


@_equation("EQ-MEAS-SIG-131")
def _put(target: list[list[float]], row: int, col: int, block: Matrix) -> None:
    """Add a block and its transpose to a symmetric matrix under construction.

    Args:
        target: Square matrix of lists, modified in place.
        row: First row of the block.
        col: First column of the block.
        block: Rectangular block.

    References:
        [EQ-MEAS-SIG-131]. No mathematical equation is evaluated.

    """
    for i, line in enumerate(block):
        for j, value in enumerate(line):
            target[row + i][col + j] += value
            if row != col:
                target[col + j][row + i] += value


@_equation("EQ-MEAS-SIG-131")
def _trace_product(left: Matrix, right: Matrix) -> float:
    """Return ``sum_ij left_ij right_ij``, the trace of ``left right'``.

    Args:
        left: Matrix.
        right: Matrix of the same shape.

    Returns:
        The sum of the entrywise products.

    References:
        [EQ-MEAS-SIG-131].

    """
    return math.fsum(
        a * b
        for row_a, row_b in zip(left, right, strict=True)
        for a, b in zip(row_a, row_b, strict=True)
    )


@_equation("EQ-MEAS-SIG-130")
def _congruence(a: Matrix, cov: Matrix) -> Matrix:
    """Return ``A cov A'``.

    Args:
        a: Matrix ``r x m``.
        cov: Matrix ``m x m``.

    Returns:
        The ``r x r`` product.

    References:
        [EQ-MEAS-SIG-130].

    """
    return matmul(matmul(a, cov), transpose(a))


@_equation("EQ-MEAS-SIG-130")
def _wrap(angle: float) -> float:
    """Return an angle wrapped to ``(-pi, pi]``.

    Args:
        angle: Angle in radians.

    Returns:
        The equivalent angle in ``(-pi, pi]``.

    References:
        [EQ-MEAS-SIG-130]. No mathematical equation is evaluated.

    """
    wrapped = math.fmod(angle, 2.0 * math.pi)
    if wrapped > math.pi:
        wrapped -= 2.0 * math.pi
    elif wrapped <= -math.pi:
        wrapped += 2.0 * math.pi
    return wrapped


@_equation("EQ-MEAS-SIG-130")
@_equation("EQ-MEAS-SIG-131")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "Correlated-input first-order covariance is background; the response "
        "estimator is local."
    ),
)
@_scientific_method(
    "uncertis.reference_response",
    operation="measurement.dynamics.reference_response_gain_phase",
)
def reference_response(
    z_device: complex,
    z_reference: complex,
    covariance_fit: Sequence[Sequence[float]],
    *,
    calibration: tuple[float, float] = (1.0, 0.0),
    calibration_covariance: Sequence[Sequence[float]] = _ZERO_2,
) -> ReferenceResponse:
    """Return the response of a device against an uncertain reference.

    Args:
        z_device: Complex amplitude ``p_y + i q_y`` of the device fit.
        z_reference: Complex amplitude ``p_r + i q_r`` of the reference fit.
        covariance_fit: ``4 x 4`` covariance of ``(p_y, q_y, p_r, q_r)``,
            including the cross-covariance of the two fits.
        calibration: ``(g, gamma)``, gain and phase of the reference sensor
            at the test frequency, with ``z_r = G x`` for the true input
            ``x``.
        calibration_covariance: ``2 x 2`` covariance of ``(g, gamma)``,
            independent of the fits.

    Returns:
        A :class:`ReferenceResponse`.

    Raises:
        ValueError: If an amplitude is zero or not finite, a covariance is
            not symmetric with non-negative variances, or the gain is not
            positive.

    Equation:
        [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-131].

    References:
        [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-131], [REF-JCGM-100-2008].

    """
    zy = _complex(z_device, "z_device")
    zr = _complex(z_reference, "z_reference")
    cov_fit = _covariance(covariance_fit, 4, "covariance_fit")
    g, gamma, cov_cal = _calibration(calibration, calibration_covariance)
    ry, rr = abs(zy), abs(zr)
    gry, gphy, hry, hphy = _polar_derivatives(zy.real, zy.imag)
    grr, gphr, hrr, hphr = _polar_derivatives(zr.real, zr.imag)
    s = 1.0 / rr
    gs = tuple(-v * s * s for v in grr)
    hs = tuple(
        tuple(2.0 * a * b * s**3 - h * s * s for b, h in zip(grr, row, strict=True))
        for a, row in zip(grr, hrr, strict=True)
    )
    magnitude = g * ry * s
    jac_m = (
        *(g * s * v for v in gry),
        *(g * ry * v for v in gs),
        ry * s,
        0.0,
    )
    jac_p = (*gphy, *(-v for v in gphr), 0.0, 1.0)
    hess_m = [[0.0] * 6 for _ in range(6)]
    _put(hess_m, 0, 0, tuple(tuple(g * s * v for v in row) for row in hry))
    _put(hess_m, 2, 2, tuple(tuple(g * ry * v for v in row) for row in hs))
    _put(hess_m, 0, 2, tuple(tuple(g * v for v in row) for row in _outer(gry, gs)))
    _put(hess_m, 4, 0, (tuple(s * v for v in gry),))
    _put(hess_m, 4, 2, (tuple(ry * v for v in gs),))
    hess_p = [[0.0] * 6 for _ in range(6)]
    _put(hess_p, 0, 0, hphy)
    _put(hess_p, 2, 2, tuple(tuple(-v for v in row) for row in hphr))
    sigma = [[0.0] * 6 for _ in range(6)]
    for i in range(4):
        for j in range(4):
            sigma[i][j] = cov_fit[i][j]
    for i in range(2):
        for j in range(2):
            sigma[4 + i][4 + j] = cov_cal[i][j]
    sigma_m = tuple(tuple(row) for row in sigma)
    jac = (jac_m, jac_p)
    fit_part = _congruence(tuple(row[:4] for row in jac), cov_fit)
    cal_part = _congruence(tuple(row[4:] for row in jac), cov_cal)
    hessian_m = tuple(tuple(row) for row in hess_m)
    hessian_p = tuple(tuple(row) for row in hess_p)
    response = g * zy / zr * complex(math.cos(gamma), math.sin(gamma))
    return ReferenceResponse(
        response=response,
        gain=magnitude,
        phase=_wrap(
            gamma + math.atan2(zy.imag, zy.real) - math.atan2(zr.imag, zr.real)
        ),
        names=_THETA,
        jacobian=jac,
        covariance=_congruence(jac, sigma_m),
        covariance_fit=fit_part,
        covariance_calibration=cal_part,
        hessian_gain=hessian_m,
        hessian_phase=hessian_p,
        bias_gain=0.5 * _trace_product(hessian_m, sigma_m),
        bias_phase=0.5 * _trace_product(hessian_p, sigma_m),
    )


@_equation("EQ-MEAS-SIG-132")
@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The matched reference-response estimator and an exactly known input "
        "trace were not located in the guide."
    ),
)
@_scientific_method(
    "uncertis.known_reference_response",
    operation="measurement.dynamics.reference_response_gain_phase",
)
def known_reference_response(
    z_device: complex,
    covariance_device: Sequence[Sequence[float]],
    z_reference: complex,
) -> KnownReferenceResponse:
    """Return the response of a device against an exactly known reference.

    The reference amplitude ``z_ref`` is a constant, so ``H = z_y / z_ref`` is
    linear in ``(p_y, q_y)``. With ``w = 1 / z_ref = a + i b`` the real and
    imaginary parts of ``H`` are ``a p - b q`` and ``b p + a q``; their
    covariance is ``K S K'`` with ``K = [[a, -b], [b, a]]``, and the delta
    method on ``(|H|, arg H)`` finishes. This route does not use the polar
    chain of :func:`reference_response` and is its limit for a reference of
    zero uncertainty.

    Args:
        z_device: Complex amplitude ``p_y + i q_y`` of the device fit.
        covariance_device: ``2 x 2`` covariance of ``(p_y, q_y)``.
        z_reference: The known complex amplitude of the true input.

    Returns:
        A :class:`KnownReferenceResponse`.

    Raises:
        ValueError: If an amplitude is zero or not finite or the covariance
            is invalid.

    Equation:
        [EQ-MEAS-SIG-132].

    References:
        [EQ-MEAS-SIG-132], [REF-JCGM-100-2008].

    """
    zy = _complex(z_device, "z_device")
    zref = _complex(z_reference, "z_reference")
    cov = _covariance(covariance_device, 2, "covariance_device")
    w = 1.0 / zref
    h = zy * w
    a, b = w.real, w.imag
    k = ((a, -b), (b, a))
    modulus = abs(h)
    polar = (
        (h.real / modulus, h.imag / modulus),
        (-h.imag / modulus**2, h.real / modulus**2),
    )
    jac = matmul(polar, k)
    # Bias: |H| = |w| R_y, with Hess R_y = (I - u u') / R_y.
    ry = abs(zy)
    ux, uy = zy.real / ry, zy.imag / ry
    hess = (
        ((1.0 - ux * ux) / ry, -ux * uy / ry),
        (-ux * uy / ry, (1.0 - uy * uy) / ry),
    )
    return KnownReferenceResponse(
        response=h,
        gain=modulus,
        phase=math.atan2(h.imag, h.real),
        covariance=_congruence(jac, cov),
        bias_gain=0.5 * abs(w) * _trace_product(hess, cov),
    )


@_equation("EQ-MEAS-SIG-132")
def _residuals(
    times: Sequence[float], values: Sequence[float], fit: SineFit, omega: float
) -> list[float]:
    """Return the residuals of a sine fit.

    Args:
        times: Sampling times.
        values: Samples.
        fit: The fit of ``values`` at ``omega``.
        omega: Angular frequency.

    Returns:
        ``y - X theta`` at every sample.

    References:
        [EQ-MEAS-SIG-132]. No mathematical equation is evaluated.

    """
    design = _design(times, (omega,), True)
    return [
        v - math.fsum(x * c for x, c in zip(row, fit.coefficients, strict=True))
        for row, v in zip(design, values, strict=True)
    ]


@_equation("EQ-MEAS-SIG-093")
@_equation("EQ-MEAS-SIG-130")
@_equation("EQ-MEAS-SIG-132")
@_scientific_method(
    "uncertis.sine_reference_response",
    operation="measurement.dynamics.reference_frequency_response",
)
def sine_reference_response(
    times: Sequence[float],
    device: Sequence[float],
    reference: Sequence[float],
    omega: float,
    *,
    noise_device: float | None = None,
    noise_reference: float | None = None,
    noise_correlation: float | None = 0.0,
    calibration: tuple[float, float] = (1.0, 0.0),
    calibration_covariance: Sequence[Sequence[float]] = _ZERO_2,
) -> SineReferenceResponse:
    """Return the response of a device from two simultaneous sine records.

    Both records are fitted by ``c + p sin(w t) + q cos(w t)`` at the known
    ``omega``. With white noises of standard deviations ``s_y`` and ``s_r`` and
    correlation ``rho``, and ``B`` the ``(p, q)`` block of ``(X' X)^-1``, the
    covariance of ``(p_y, q_y, p_r, q_r)`` is ``[[s_y^2 B, rho s_y s_r B],
    [rho s_y s_r B, s_r^2 B]]`` [EQ-MEAS-SIG-132]; it is passed to
    :func:`reference_response`.

    Args:
        times: Sampling times, common to both records.
        device: Output of the device under test.
        reference: Output of the reference sensor.
        omega: Known angular frequency, positive.
        noise_device: Noise standard deviation of the device record, or
            ``None`` to estimate it from the residuals with ``N - 3`` degrees
            of freedom.
        noise_reference: The same for the reference record.
        noise_correlation: Correlation of the two noises in ``[-1, 1]``, or
            ``None`` to estimate it from the residuals.
        calibration: ``(g, gamma)`` of the reference sensor.
        calibration_covariance: ``2 x 2`` covariance of ``(g, gamma)``.

    Returns:
        A :class:`SineReferenceResponse`.

    Raises:
        ValueError: If the records differ in length, there are too few
            samples, a standard deviation is negative, the correlation
            is outside ``[-1, 1]`` or the fit is degenerate.

    Equation:
        [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-132].

    References:
        [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-132].

    """
    t = as_vector(times, name="times")
    y = as_vector(device, name="device")
    r = as_vector(reference, name="reference")
    if not len(t) == len(y) == len(r):
        raise ValueError("times, device and reference must have equal length")
    fit_y = sine_fit(t, y, (omega,))
    fit_r = sine_fit(t, r, (omega,))
    dof = len(t) - 3
    if dof < 1:
        raise ValueError("at least four samples are required")
    res_y = _residuals(t, y, fit_y, omega)
    res_r = _residuals(t, r, fit_r, omega)
    ss_y = math.fsum(v * v for v in res_y)
    ss_r = math.fsum(v * v for v in res_r)
    sy = _noise(noise_device, ss_y, dof, "noise_device")
    sr = _noise(noise_reference, ss_r, dof, "noise_reference")
    if noise_correlation is None:
        cross = math.fsum(a * b for a, b in zip(res_y, res_r, strict=True))
        denominator = math.sqrt(ss_y * ss_r)
        rho = cross / denominator if denominator > 0.0 else 0.0
    else:
        rho = require_finite_real(noise_correlation, name="noise_correlation")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("noise_correlation must lie in [-1, 1]")
    gain = sine_fit_gain(t, (omega,))
    gram_inverse = matmul(gain, transpose(gain))
    block = tuple(tuple(gram_inverse[1 + i][1 + j] for j in range(2)) for i in range(2))
    cov = tuple(
        tuple(
            (sy * sy, rho * sy * sr, rho * sy * sr, sr * sr)[2 * (i // 2) + j // 2]
            * block[i % 2][j % 2]
            for j in range(4)
        )
        for i in range(4)
    )
    result = reference_response(
        complex(fit_y.coefficients[1], fit_y.coefficients[2]),
        complex(fit_r.coefficients[1], fit_r.coefficients[2]),
        cov,
        calibration=calibration,
        calibration_covariance=calibration_covariance,
    )
    return SineReferenceResponse(
        result=result,
        device_fit=fit_y,
        reference_fit=fit_r,
        noise_device=sy,
        noise_reference=sr,
        noise_correlation=rho,
        dof=dof,
    )


@_equation("EQ-MEAS-SIG-132")
def _noise(value: float | None, rss: float, dof: int, name: str) -> float:
    """Return a given or estimated white-noise standard deviation.

    Args:
        value: The given standard deviation, or ``None``.
        rss: Residual sum of squares of the fit.
        dof: Residual degrees of freedom.
        name: Name for the message.

    Returns:
        ``value``, or ``sqrt(rss / dof)`` when ``value`` is ``None``.

    Raises:
        ValueError: If the given value is negative.

    References:
        [EQ-MEAS-SIG-132].

    """
    if value is None:
        return math.sqrt(rss / dof)
    sd = require_finite_real(value, name=name)
    if not sd >= 0.0:
        raise ValueError(f"{name} must not be negative")
    return sd
