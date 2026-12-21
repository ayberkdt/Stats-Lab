"""Uncertain time delay and timing jitter in a dynamic calibration.

A dynamic calibration compares the output of a device with a reference signal
sampled at nominal times ``t_n``. When the time base carries an error ``e``,
the sample that is recorded at ``t_n`` is ``x(t_n + e)``. Two situations are
treated, with the same formulas and a different correlation of ``e`` between
samples:

- an **uncertain delay**: one error ``e`` (mean zero, standard deviation
  ``u``) common to all samples, so the effect is fully correlated in time;
- **timing jitter**: independent errors ``e_n`` (mean zero, standard
  deviation ``sigma``), so the effect is uncorrelated between samples.

Derived here (Taylor expansion in ``e``, moments of a zero-mean Gaussian
error ``E e^2 = s^2``, ``E e^4 = 3 s^4``, ``E e^6 = 15 s^6``): with the
derivatives ``x', x'', x'''`` at the nominal times,

- first order: ``x(t + e) - x(t) ~ e x'(t)``, so the covariance of the effect
  is ``s^2 x'(t) x'(s)`` for a common error and ``s^2 x'(t)^2`` on the
  diagonal for independent errors; the bias is zero;
- second order: bias ``s^2 x''(t) / 2``, covariance ``s^2 x'_t x'_s + s^4
  (x''_t x''_s / 2 + (x'_t x'''_s + x'''_t x'_s) / 2)`` and covariance with
  the error ``Cov(x(t + e), e) = s^2 x' + s^4 x''' / 2``
  [EQ-MEAS-SIG-082]. The Gaussian assumption is used only through the moments
  above.

For a sum of sinusoids ``x(t) = sum_k A_k sin(omega_k t + phi_k)`` and a
Gaussian error the moments are exact (derived here, from ``E cos(c + kappa
e) = cos(c) exp(-kappa^2 s^2 / 2)``): the mean is the signal with every
component attenuated by ``exp(-omega_k^2 s^2 / 2)``, the covariance has a
closed form in the pairs of components and the covariance with the error is
``s^2 sum A_k omega_k exp(-omega_k^2 s^2 / 2) cos(omega_k t + phi_k)``
(Stein's identity) [EQ-MEAS-SIG-083]. A delay of the whole record moves the
phase of a component by ``omega s`` to first order.

Sampled records are handled for periodic band-limited signals (a whole
number of cycles in the record, no content at the Nyquist bin): the spectral
derivative and the exact fractional shift multiply the discrete Fourier
transform by ``(i omega)^p`` and by ``exp(i omega shift)`` [EQ-MEAS-SIG-084].
No filtering of a non-periodic record or band-limited interpolation of a
record with a leakage is attempted.

The time unit is whatever the caller uses; ``sd`` and the derivatives must be
in the same unit. Nothing here estimates the delay; see
:mod:`uncertis.measurement.dynamics.timing_transient` for that.

Complexity: ``O(N^2 K^2)`` for the exact covariance of ``N`` times and ``K``
components, ``O(N^2)`` for the first- and second-order covariance and for the
spectral operations (direct transform for a length that is not a power of
two).

References:
    [EQ-MEAS-SIG-082], [EQ-MEAS-SIG-083], [EQ-MEAS-SIG-084],
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.signal.signal import dft, idft
from uncertis.numerics.linalg import Matrix, Vector, as_vector

__all__ = [
    "Sinusoid",
    "TimingMoments",
    "delay_phase_uncertainty",
    "jitter_amplitude_factor",
    "periodic_shift",
    "sinusoid_samples",
    "sinusoid_timing_moments",
    "spectral_derivative",
    "timing_error_moments",
]

_NYQUIST_TOLERANCE = 1e-9
_CORRELATIONS = ("independent", "common")


@dataclass(frozen=True)
class Sinusoid:
    """One component ``A sin(omega t + phi)`` of a test signal.

    Attributes:
        amplitude: Amplitude ``A``.
        omega: Angular frequency ``omega`` in radians per time unit.
        phase: Phase ``phi`` in radians.

    References:
        [EQ-MEAS-SIG-083].

    """

    amplitude: float
    omega: float
    phase: float = 0.0


@dataclass(frozen=True)
class TimingMoments:
    """Bias, covariance and covariance with the timing error of ``x(t + e)``.

    Attributes:
        bias: ``E x(t_n + e) - x(t_n)`` per time.
        covariance: Covariance matrix of the sampled values caused by the
            timing error (diagonal for independent errors).
        error_covariance: ``Cov(x(t_n + e_n), e_n)`` per time, with the
            error that acts on that sample (the common error for a delay).
        correlation: ``"independent"`` (jitter) or ``"common"`` (delay).
        order: ``1`` for the first-order formulas, ``2`` for the second-order
            ones, ``0`` for the exact Gaussian moments of sinusoids.

    References:
        [EQ-MEAS-SIG-082], [EQ-MEAS-SIG-083].

    """

    bias: Vector
    covariance: Matrix
    error_covariance: Vector
    correlation: str
    order: int

    @property
    @_equation("EQ-MEAS-SIG-082")
    def variance(self) -> Vector:
        """Return the diagonal of the covariance.

        Returns:
            The variance of the effect at every time.

        References:
            [EQ-MEAS-SIG-082].

        """
        return tuple(row[i] for i, row in enumerate(self.covariance))


@_equation("EQ-MEAS-SIG-082")
def _check_correlation(correlation: str) -> None:
    """Refuse an unknown correlation structure.

    Args:
        correlation: Structure name.

    Raises:
        ValueError: If it is neither ``"independent"`` nor ``"common"``.

    References:
        [EQ-MEAS-SIG-082]. No mathematical equation is evaluated.

    """
    if correlation not in _CORRELATIONS:
        raise ValueError("correlation must be 'independent' or 'common'")


@_equation("EQ-MEAS-SIG-082")
def _check_sd(sd: float) -> float:
    """Return a validated non-negative standard deviation.

    Args:
        sd: Standard deviation of the timing error.

    Returns:
        ``sd`` as a float.

    Raises:
        ValueError: If it is negative or not finite.

    References:
        [EQ-MEAS-SIG-082]. No mathematical equation is evaluated.

    """
    value = require_finite_real(sd, name="sd")
    if value < 0.0:
        raise ValueError("sd must be non-negative")
    return value


@_equation("EQ-MEAS-SIG-083")
@_scientific_method(
    "uncertis.sinusoid_samples", operation="measurement.dynamics.sinusoid_evaluation"
)
def sinusoid_samples(
    components: Sequence[Sinusoid], times: Sequence[float], order: int = 0
) -> Vector:
    """Return a sum of sinusoids or one of its derivatives at the given times.

    The ``p``-th derivative of ``A sin(omega t + phi)`` is ``A omega^p
    sin(omega t + phi + p pi / 2)``.

    Args:
        components: The sinusoids.
        times: Evaluation times.
        order: Derivative order, 0 to 3.

    Returns:
        The values, one per time.

    Raises:
        ValueError: If the order is outside 0 to 3 or a value is not finite.

    Equation:
        [EQ-MEAS-SIG-083].

    References:
        [EQ-MEAS-SIG-083].

    """
    if order not in (0, 1, 2, 3):
        raise ValueError("order must be 0, 1, 2 or 3")
    t = as_vector(times, name="times")
    for c in components:
        require_finite_real(c.amplitude, name="amplitude")
        require_finite_real(c.omega, name="omega")
        require_finite_real(c.phase, name="phase")
    shifts = (0.0, 1.0, 2.0, 3.0)[order] * math.pi / 2.0
    return tuple(
        math.fsum(
            c.amplitude * c.omega**order * math.sin(c.omega * tt + c.phase + shifts)
            for c in components
        )
        for tt in t
    )


@_equation("EQ-MEAS-SIG-082")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, Eq. (10) and Note",
    review="equation_read",
    relation="background",
    note=(
        "Addresses Taylor propagation and neglected nonlinear terms; the "
        "timing-specific bias calculation is local."
    ),
)
@_scientific_method(
    "uncertis.timing_error_moments",
    operation="measurement.timing.derivative_timing_error_moments",
)
def timing_error_moments(
    derivatives: Sequence[Sequence[float]],
    sd: float,
    *,
    correlation: str = "independent",
    order: int = 1,
) -> TimingMoments:
    """Return the bias and covariance of ``x(t + e)`` from derivatives of ``x``.

    Order 1 uses ``x'`` only (no bias); order 2 uses ``x', x'', x'''`` and adds
    the bias ``s^2 x'' / 2``, the ``s^4`` terms of the covariance and of the
    covariance with the error [EQ-MEAS-SIG-082].

    Args:
        derivatives: ``(x', x'', x''')`` at the nominal times (at least ``x'``
            for order 1 and all three for order 2), equal lengths.
        sd: Standard deviation ``s`` of the timing error, in the unit of the
            times at which the derivatives were taken.
        correlation: ``"independent"`` for jitter or ``"common"`` for a delay
            common to all samples.
        order: ``1`` or ``2``.

    Returns:
        A :class:`TimingMoments`.

    Raises:
        ValueError: If the order, correlation or standard deviation is
            invalid or too few derivatives are given.

    Equation:
        [EQ-MEAS-SIG-082].

    References:
        [REF-JCGM-100-2008].

    """
    _check_correlation(correlation)
    s = _check_sd(sd)
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    need = 1 if order == 1 else 3
    if len(derivatives) < need:
        raise ValueError(f"order {order} needs {need} derivative record(s)")
    d = [as_vector(v, name="derivative") for v in derivatives[:need]]
    n = len(d[0])
    if any(len(v) != n for v in d):
        raise ValueError("derivative records must have equal lengths")
    if n == 0:
        raise ValueError("derivative records must be non-empty")
    d1 = d[0]
    zero = (0.0,) * n
    d2, d3 = (d[1], d[2]) if order == 2 else (zero, zero)
    s2 = s * s
    s4 = s2 * s2

    def pair(i: int, j: int) -> float:
        """Return the covariance of the effect at times ``i`` and ``j``.

        Args:
            i: First time index.
            j: Second time index.

        Returns:
            ``s^2 x'_i x'_j + s^4 (x''_i x''_j + x'_i x'''_j + x'''_i x'_j) / 2``
            (the ``s^4`` part only at order 2).

        References:
            [EQ-MEAS-SIG-082].

        """
        return s2 * d1[i] * d1[j] + s4 * (
            0.5 * d2[i] * d2[j] + 0.5 * (d1[i] * d3[j] + d3[i] * d1[j])
        )

    cov = tuple(
        tuple(
            pair(i, j) if (correlation == "common" or i == j) else 0.0 for j in range(n)
        )
        for i in range(n)
    )
    return TimingMoments(
        bias=tuple(0.5 * s2 * v for v in d2),
        covariance=cov,
        error_covariance=tuple(s2 * d1[i] + 0.5 * s4 * d3[i] for i in range(n)),
        correlation=correlation,
        order=order,
    )


@_equation("EQ-MEAS-SIG-083")
@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Section 5.1.2 is a Taylor-based uncertainty law and does not establish "
        "this exact Gaussian timing-moment formula."
    ),
)
@_scientific_method(
    "uncertis.sinusoid_timing_moments",
    operation="measurement.timing.sinusoid_timing_error_moments",
)
def sinusoid_timing_moments(
    components: Sequence[Sinusoid],
    times: Sequence[float],
    sd: float,
    *,
    correlation: str = "independent",
) -> TimingMoments:
    """Return the exact Gaussian-error moments of a sum of sinusoids.

    The mean of ``x(t + e)`` is ``sum A_k exp(-omega_k^2 s^2 / 2) sin(omega_k t
    + phi_k)``. For the pair ``(k, l)`` with ``alpha = omega_k t + phi_k`` and
    ``beta = omega_l t' + phi_l`` the covariance of the values at ``t`` and
    ``t'`` (common error) is the sum over pairs of ``A_k A_l / 2 *
    exp(-(omega_k^2 + omega_l^2) s^2 / 2) [cos(alpha - beta) expm1(omega_k
    omega_l s^2) - cos(alpha + beta) expm1(-omega_k omega_l s^2)]``, which
    does not lose digits to cancellation for small ``s``
    [EQ-MEAS-SIG-083].

    Args:
        components: The sinusoids.
        times: Nominal times.
        sd: Standard deviation ``s`` of the Gaussian timing error.
        correlation: ``"independent"`` keeps the diagonal, ``"common"`` the
            full covariance.

    Returns:
        A :class:`TimingMoments` with ``order = 0``.

    Raises:
        ValueError: If the correlation or standard deviation is invalid or a
            value is not finite.

    Equation:
        [EQ-MEAS-SIG-083].

    References:
        [REF-JCGM-100-2008].

    """
    _check_correlation(correlation)
    s = _check_sd(sd)
    t = as_vector(times, name="times")
    comps = tuple(components)
    for c in comps:
        require_finite_real(c.amplitude, name="amplitude")
        require_finite_real(c.omega, name="omega")
        require_finite_real(c.phase, name="phase")
    s2 = s * s
    clean = sinusoid_samples(comps, t, 0)
    mean = tuple(
        math.fsum(
            c.amplitude
            * math.exp(-0.5 * c.omega**2 * s2)
            * math.sin(c.omega * tt + c.phase)
            for c in comps
        )
        for tt in t
    )

    def pair(i: int, j: int) -> float:
        """Return the exact covariance of the values at times ``i`` and ``j``.

        Args:
            i: First time index.
            j: Second time index.

        Returns:
            The covariance for a common Gaussian error.

        References:
            [EQ-MEAS-SIG-083].

        """
        terms = []
        for ck in comps:
            alpha = ck.omega * t[i] + ck.phase
            for cl in comps:
                beta = cl.omega * t[j] + cl.phase
                w = ck.omega * cl.omega * s2
                weight = (
                    0.5
                    * ck.amplitude
                    * cl.amplitude
                    * math.exp(-0.5 * (ck.omega**2 + cl.omega**2) * s2)
                )
                terms.append(
                    weight
                    * (
                        math.cos(alpha - beta) * math.expm1(w)
                        - math.cos(alpha + beta) * math.expm1(-w)
                    )
                )
        return math.fsum(terms)

    n = len(t)
    cov = tuple(
        tuple(
            pair(i, j) if (correlation == "common" or i == j) else 0.0 for j in range(n)
        )
        for i in range(n)
    )
    error_cov = tuple(
        s2
        * math.fsum(
            c.amplitude
            * c.omega
            * math.exp(-0.5 * c.omega**2 * s2)
            * math.cos(c.omega * tt + c.phase)
            for c in comps
        )
        for tt in t
    )
    return TimingMoments(
        bias=tuple(m - v for m, v in zip(mean, clean, strict=True)),
        covariance=cov,
        error_covariance=error_cov,
        correlation=correlation,
        order=0,
    )


@_equation("EQ-MEAS-SIG-083")
@_scientific_method(
    "uncertis.jitter_amplitude_factor",
    operation="measurement.dynamics.jitter_attenuation",
)
def jitter_amplitude_factor(omega: float, sd: float) -> float:
    """Return the factor ``exp(-omega^2 s^2 / 2)`` on the mean of a sinusoid.

    The mean of ``A sin(omega t + phi + omega e)`` over a Gaussian error ``e``
    is the sinusoid times this factor, so an amplitude fitted by linear least
    squares to jittered samples is biased low by it [EQ-MEAS-SIG-083].

    Args:
        omega: Angular frequency.
        sd: Standard deviation of the timing error.

    Returns:
        The factor in ``(0, 1]``.

    Raises:
        ValueError: If a value is not finite or ``sd`` is negative.

    Equation:
        [EQ-MEAS-SIG-083].

    References:
        [EQ-MEAS-SIG-083].

    """
    w = require_finite_real(omega, name="omega")
    s = _check_sd(sd)
    return math.exp(-0.5 * w * w * s * s)


@_equation("EQ-MEAS-SIG-082")
@_scientific_method(
    "uncertis.delay_phase_uncertainty",
    operation="measurement.dynamics.timing_phase_uncertainty",
)
def delay_phase_uncertainty(omega: float, sd: float) -> float:
    """Return the first-order phase uncertainty ``omega s`` of a delay error.

    A common timing error ``e`` moves the phase of a component at ``omega``
    by ``omega e`` and leaves its amplitude unchanged [EQ-MEAS-SIG-082].

    Args:
        omega: Angular frequency.
        sd: Standard deviation of the delay error.

    Returns:
        ``|omega| s`` in radians.

    Raises:
        ValueError: If a value is not finite or ``sd`` is negative.

    Equation:
        [EQ-MEAS-SIG-082].

    References:
        [EQ-MEAS-SIG-082].

    """
    return abs(require_finite_real(omega, name="omega")) * _check_sd(sd)


@_equation("EQ-MEAS-SIG-084")
def _signed_bins(n: int) -> list[int]:
    """Return the signed frequency index of every discrete Fourier bin.

    Args:
        n: Record length.

    Returns:
        ``m_k = k`` for ``k <= n // 2`` and ``k - n`` otherwise (the Nyquist
        bin of an even length is reported as ``+ n // 2``).

    References:
        [EQ-MEAS-SIG-084].

    """
    return [k if k <= n // 2 else k - n for k in range(n)]


@_equation("EQ-MEAS-SIG-084")
def _spectrum(samples: Sequence[float]) -> tuple[list[complex], int]:
    """Return the transform of a real record and refuse Nyquist content.

    Args:
        samples: Real samples.

    Returns:
        The spectrum and the record length.

    Raises:
        ValueError: If the record has fewer than two samples or has content
            at the Nyquist bin larger than ``1e-9`` of the largest bin.

    References:
        [EQ-MEAS-SIG-084].

    """
    x = as_vector(samples, name="samples")
    n = len(x)
    if n < 2:
        raise ValueError("at least two samples are required")
    spec = list(dft(x))
    if n % 2 == 0:
        peak = max(abs(v) for v in spec)
        if peak > 0.0 and abs(spec[n // 2]) > _NYQUIST_TOLERANCE * peak:
            raise ValueError(
                "the record has content at the Nyquist bin: it is not "
                "band-limited and has no unique derivative or shift"
            )
    return spec, n


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-MEAS-SIG-084")
@_scientific_method(
    "uncertis.spectral_derivative", operation="measurement.signal.periodic_derivative"
)
def spectral_derivative(samples: Sequence[float], dt: float, order: int = 1) -> Vector:
    """Return the derivative of a periodic band-limited record.

    The bin ``k`` of the transform is multiplied by ``(i 2 pi m / (N dt))^p``
    with the signed index ``m`` of the bin; the result is exact for samples of
    a signal with a whole number of cycles in the record and no component
    at or above the Nyquist frequency [EQ-MEAS-SIG-084].

    Args:
        samples: Real samples of one period (or a whole number of periods).
        dt: Sample spacing.
        order: Derivative order, a positive integer.

    Returns:
        The derivative at the sample times.

    Raises:
        ValueError: If ``dt`` is not positive, the order is not a positive
            integer, or the record has content at the Nyquist bin.

    Equation:
        [EQ-MEAS-SIG-084].

    References:
        [EQ-MEAS-SIG-084], [EQ-MEAS-SIG-001].

    """
    h = require_finite_real(dt, name="dt")
    if h <= 0.0:
        raise ValueError("dt must be positive")
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    spec, n = _spectrum(samples)
    bins = _signed_bins(n)
    scaled = [
        v * (2j * math.pi * m / (n * h)) ** order
        for v, m in zip(spec, bins, strict=True)
    ]
    return tuple(v.real for v in idft(scaled))


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-MEAS-SIG-084")
@_scientific_method(
    "uncertis.periodic_shift", operation="measurement.timing.periodic_sample_shift"
)
def periodic_shift(samples: Sequence[float], shift: float) -> Vector:
    """Return ``x(t_n + shift)`` of a periodic band-limited record, exactly.

    The bin with signed index ``m`` is multiplied by ``exp(2 pi i m shift / N)``
    where ``shift`` is in units of the sample spacing; for a signal with a
    whole number of cycles in the record and no content at the Nyquist bin
    the shifted samples equal the signal evaluated at the shifted times
    [EQ-MEAS-SIG-084].

    Args:
        samples: Real samples of one period (or a whole number of periods).
        shift: Shift in sample spacings (any real number, positive moves the
            sampling instants later).

    Returns:
        The shifted samples.

    Raises:
        ValueError: If the shift is not finite or the record has content at
            the Nyquist bin.

    Equation:
        [EQ-MEAS-SIG-084].

    References:
        [EQ-MEAS-SIG-084], [EQ-MEAS-SIG-001].

    """
    d = require_finite_real(shift, name="shift")
    spec, n = _spectrum(samples)
    bins = _signed_bins(n)
    moved = [
        v * cmath.exp(2j * math.pi * m * d / n) for v, m in zip(spec, bins, strict=True)
    ]
    return tuple(v.real for v in idft(moved))
