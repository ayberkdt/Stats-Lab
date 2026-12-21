"""Irregular-sampling spectra, cross-spectra, STFT, multitaper and sensor dynamics.

This module extends :mod:`uncertis.measurement.signal.signal` with the spectral and
dynamic items of work package 10 that the kernels there do not cover:

- the Lomb-Scargle periodogram for unevenly sampled data, with either the
  classical (zero-mean, Scargle time offset) or the floating-mean
  (least-squares offset) model [EQ-MEAS-SIG-009];
- cross power spectral density and magnitude-squared coherence by Welch
  averaging [EQ-MEAS-SIG-010];
- the short-time Fourier transform with its window and hop recorded, and
  overlap-add reconstruction [EQ-MEAS-SIG-011];
- a multitaper estimate with orthonormal *sine* tapers (not the Slepian
  DPSS tapers) [EQ-MEAS-SIG-012];
- chi-square confidence intervals of the overlapping Allan deviation from
  the equivalent degrees of freedom of NIST SP 1065 Table 5, and the lag-1
  autocorrelation identification of the power-law noise type
  [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-014];
- the second-order sensor: step and frequency response, the dynamic error of
  a sinusoid and the exact zero-order-hold state-space discretization
  [EQ-MEAS-SIG-015], [EQ-MEAS-SIG-016], [EQ-MEAS-SIG-017].

Conventions. Frequencies are in hertz unless a name says ``omega``
(radians per second). Spectral densities are one-sided, in quantity squared
per hertz. The cross-spectrum is ``E[conj(X) Y]``, so its phase is
``arg(Y / X)`` and a delayed ``y`` has a negative phase. Nothing here
reconstructs a signal outside the sampled band, and the FFT is never applied
to irregular data.

Complexity. :func:`lomb_scargle` is ``O(N F)`` for ``N`` samples and ``F``
frequencies; the Welch-type routines cost one transform per segment (the
radix-2 FFT for power-of-two lengths, the ``O(L^2)`` direct sum otherwise).
All code is pure Python and no performance claim is made.

References:
    [EQ-MEAS-SIG-009], [EQ-MEAS-SIG-010], [EQ-MEAS-SIG-011],
    [EQ-MEAS-SIG-012], [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-014],
    [EQ-MEAS-SIG-015], [EQ-MEAS-SIG-016], [EQ-MEAS-SIG-017].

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
from uncertis.measurement.signal.signal import (
    dft,
    hann_window,
    idft,
    stability_estimate,
)
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "AllanInterval",
    "CrossSpectrum",
    "LombScargle",
    "MultitaperDensity",
    "NoiseIdentification",
    "SecondOrderSensor",
    "ShortTimeFourier",
    "SinusoidDynamicError",
    "ZohSecondOrder",
    "allan_confidence_interval",
    "allan_deviation_interval",
    "allan_edf",
    "cross_spectrum",
    "identify_noise_lag1",
    "lomb_scargle",
    "multitaper_psd",
    "sine_tapers",
    "stft",
]

_EPS = 1e-12
_NOISE_TYPES = {2: "W PM", 1: "F PM", 0: "W FM", -1: "F FM", -2: "RW FM"}


@_source("REF-WELCH-1967", where=None, relation="background")
def _floats(values: Sequence[float], name: str) -> list[float]:
    """Return finite floats from a sequence.

    Args:
        values: Input values.
        name: Argument name for diagnostics.

    Returns:
        A list of finite floats.

    References:
        [REF-WELCH-1967]. No mathematical equation is evaluated.

    """
    return [require_finite_real(v, name=name) for v in values]


@_source("REF-WELCH-1967", where=None, relation="background")
def _positive(value: float, name: str) -> float:
    """Return a finite positive float.

    Args:
        value: Candidate value.
        name: Argument name for diagnostics.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not positive.

    References:
        [REF-WELCH-1967]. No mathematical equation is evaluated.

    """
    v = require_finite_real(value, name=name)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


# ------------------------------------------------------------ Lomb-Scargle


@dataclass(frozen=True)
class LombScargle:
    """Lomb-Scargle periodogram of unevenly sampled data.

    Attributes:
        frequencies: Trial frequencies, hertz.
        power: ``Delta SS / 2`` in squared data units, where ``Delta SS`` is
            the reduction of the sum of squares about the mean by the
            fitted sinusoid. On even sampling at a Fourier frequency
            ``0 < k fs / N < fs / 2`` it equals ``|X_k|^2 / N``.
        fraction: ``Delta SS`` divided by the sum of squares about the mean,
            in ``[0, 1]`` (the variance fraction explained).
        floating_mean: ``True`` if a constant was fitted together with the
            sinusoid at every frequency; ``False`` for the classical form
            (sample mean removed once, Scargle's time offset).
        n: Number of samples.
        sum_squares: ``sum (y - mean)^2``.

    ``nan`` marks a frequency where the model is degenerate (for example
    the Nyquist frequency of even sampling, where the sine regressor is
    identically zero).

    References:
        [EQ-MEAS-SIG-009].

    """

    frequencies: tuple[float, ...]
    power: tuple[float, ...]
    fraction: tuple[float, ...]
    floating_mean: bool
    n: int
    sum_squares: float


@_equation("EQ-MEAS-SIG-009")
@_source("REF-LOMB-1976", where=None, relation="background")
@_source("REF-SCARGLE-1982", where=None, relation="background")
@_scientific_method("uncertis.lomb_scargle", operation="measurement.signal.periodogram")
def lomb_scargle(
    t: Sequence[float],
    y: Sequence[float],
    frequencies: Sequence[float],
    *,
    floating_mean: bool = True,
) -> LombScargle:
    """Return the Lomb-Scargle periodogram of unevenly sampled data.

    With ``y' = y - mean(y)`` and angular frequency ``omega = 2 pi f``:

    - classical (``floating_mean=False``): the model ``a cos omega (t - tau)
      + b sin omega (t - tau)`` with
      ``tan 2 omega tau = sum sin 2 omega t / sum cos 2 omega t`` fitted to
      ``y'``; the two terms are orthogonal, so
      ``Delta SS = (sum y' c)^2 / sum c^2 + (sum y' s)^2 / sum s^2``;
    - floating mean: the least-squares fit of
      ``c0 + a cos omega t + b sin omega t`` to ``y``, solved by the
      normal equations after eliminating ``c0``.

    In both cases ``power = Delta SS / 2``. The samples may be in any order.
    The result is not a power *density*; do not integrate it as one.

    Args:
        t: Sample times (seconds), at least three, not all equal.
        y: Data, same length, not constant.
        frequencies: Trial frequencies in hertz, positive.
        floating_mean: Fit a constant offset at every frequency.

    Returns:
        The :class:`LombScargle`.

    Raises:
        ValueError: If lengths differ, fewer than three samples are given,
            the times are all equal, the data are constant, or a frequency
            is not positive.

    Equation:
        [EQ-MEAS-SIG-009].

    References:
        [EQ-MEAS-SIG-009], [REF-LOMB-1976], [REF-SCARGLE-1982].

    """
    times = _floats(t, "t")
    data = _floats(y, "y")
    n = len(times)
    if n != len(data) or n < 3:
        raise ValueError("t and y need the same length, at least three")
    if max(times) == min(times):
        raise ValueError("the sample times must not all be equal")
    freqs = [_positive(f, "frequency") for f in frequencies]
    mean = sum(data) / n
    yc = [v - mean for v in data]
    ss0 = sum(v * v for v in yc)
    if ss0 == 0.0:
        raise ValueError("the data must not be constant")
    power: list[float] = []
    fraction: list[float] = []
    for f in freqs:
        omega = 2.0 * math.pi * f
        if floating_mean:
            dss = _floating_reduction(times, yc, omega)
        else:
            dss = _classical_reduction(times, yc, omega)
        power.append(0.5 * dss)
        fraction.append(dss / ss0)
    return LombScargle(
        tuple(freqs), tuple(power), tuple(fraction), floating_mean, n, ss0
    )


@_equation("EQ-MEAS-SIG-009")
@_source("REF-SCARGLE-1982", where=None, relation="background")
def _classical_reduction(times: list[float], yc: list[float], omega: float) -> float:
    """Return ``Delta SS`` of the classical Lomb-Scargle model.

    Args:
        times: Sample times.
        yc: Mean-removed data.
        omega: Angular frequency, radians per second.

    Returns:
        The reduction of the sum of squares, or ``nan`` if degenerate.

    References:
        [EQ-MEAS-SIG-009], [REF-SCARGLE-1982].

    """
    n = len(times)
    s2 = sum(math.sin(2.0 * omega * v) for v in times)
    c2 = sum(math.cos(2.0 * omega * v) for v in times)
    tau = math.atan2(s2, c2) / (2.0 * omega)
    cc = ss = yc_c = yc_s = 0.0
    for tv, yv in zip(times, yc, strict=True):
        arg = omega * (tv - tau)
        c = math.cos(arg)
        s = math.sin(arg)
        cc += c * c
        ss += s * s
        yc_c += yv * c
        yc_s += yv * s
    if cc <= _EPS * n or ss <= _EPS * n:
        return math.nan
    return yc_c * yc_c / cc + yc_s * yc_s / ss


@_equation("EQ-MEAS-SIG-009")
@_source("REF-LOMB-1976", where=None, relation="background")
def _floating_reduction(times: list[float], yc: list[float], omega: float) -> float:
    """Return ``Delta SS`` of the floating-mean sinusoid fit.

    Args:
        times: Sample times.
        yc: Mean-removed data.
        omega: Angular frequency, radians per second.

    Returns:
        The reduction of the sum of squares, or ``nan`` if degenerate.

    References:
        [EQ-MEAS-SIG-009], [REF-LOMB-1976].

    """
    n = len(times)
    sc = ss = scc = sss = scs = syc = sys_ = 0.0
    for tv, yv in zip(times, yc, strict=True):
        c = math.cos(omega * tv)
        s = math.sin(omega * tv)
        sc += c
        ss += s
        scc += c * c
        sss += s * s
        scs += c * s
        syc += yv * c
        sys_ += yv * s
    a11 = scc - sc * sc / n
    a22 = sss - ss * ss / n
    a12 = scs - sc * ss / n
    det = a11 * a22 - a12 * a12
    if a11 <= _EPS * n or a22 <= _EPS * n or det <= 1e-10 * a11 * a22:
        return math.nan
    return (syc * (a22 * syc - a12 * sys_) + sys_ * (a11 * sys_ - a12 * syc)) / det


# ---------------------------------------------------- cross-PSD, coherence


@dataclass(frozen=True)
class CrossSpectrum:
    """One-sided cross-spectrum and coherence by Welch averaging.

    Attributes:
        frequencies: Bin frequencies ``k fs / L``, hertz.
        cross_density: ``E[conj(X) Y]`` per bin, one-sided, in the product
            of the two data units per hertz.
        density_x: One-sided PSD of ``x``.
        density_y: One-sided PSD of ``y``.
        coherence: ``|S_xy|^2 / (S_xx S_yy)`` per bin; ``nan`` where a
            denominator is zero or when fewer than two segments were
            averaged (a single segment gives one identically).
        phase: ``arg S_xy`` in radians, ``arg(Y / X)``; ``nan`` where
            ``S_xy`` is zero.
        fs: Sampling frequency, hertz.
        segment_length: Samples per segment.
        n_segments: Number of averaged segments.
        dof: ``2 K`` for non-overlapping segments, ``nan`` with overlap.

    References:
        [EQ-MEAS-SIG-010].

    """

    frequencies: tuple[float, ...]
    cross_density: tuple[complex, ...]
    density_x: tuple[float, ...]
    density_y: tuple[float, ...]
    coherence: tuple[float, ...]
    phase: tuple[float, ...]
    fs: float
    segment_length: int
    n_segments: int
    dof: float


@_equation("EQ-MEAS-SIG-003")
@_equation("EQ-MEAS-SIG-010")
@_source("REF-WELCH-1967", where=None, relation="background")
@_scientific_method(
    "uncertis.cross_spectrum", operation="measurement.signal.cross_spectral_density"
)
def cross_spectrum(
    x: Sequence[float],
    y: Sequence[float],
    fs: float,
    *,
    segment_length: int | None = None,
    overlap: int = 0,
    window: Sequence[float] | None = None,
    detrend: str = "none",
) -> CrossSpectrum:
    """Return the cross-PSD and coherence of two records by Welch averaging.

    Per segment ``X`` and ``Y`` are the transforms of the windowed pieces;
    the estimates are the segment means of ``|X|^2``, ``|Y|^2`` and
    ``conj(X) Y``, scaled by ``1 / (fs sum w^2)`` and doubled for interior
    bins as in :func:`uncertis.measurement.signal.signal.welch_psd`. The coherence
    ``|S_xy|^2 / (S_xx S_yy)`` is biased upward for few segments: for
    independent Gaussian noise and ``K`` non-overlapping rectangular
    segments its mean is ``1 / K``.

    Args:
        x: First record, uniformly sampled.
        y: Second record, same length and sampling.
        fs: Sampling frequency, hertz, positive.
        segment_length: Samples per segment (default: the whole record).
        overlap: Samples shared by consecutive segments.
        window: Window of length ``segment_length`` (default rectangular).
        detrend: ``"none"`` or ``"mean"`` (each segment).

    Returns:
        The :class:`CrossSpectrum`.

    Raises:
        ValueError: If the records differ in length or an option is invalid.

    Equation:
        [EQ-MEAS-SIG-010].

    References:
        [EQ-MEAS-SIG-010], [EQ-MEAS-SIG-003], [REF-WELCH-1967].

    """
    xs = _floats(x, "x")
    ys = _floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    rate = _positive(fs, "fs")
    length = len(xs) if segment_length is None else int(segment_length)
    if length < 2 or length > len(xs):
        raise ValueError("segment_length must be in [2, len(x)]")
    if not 0 <= overlap < length:
        raise ValueError("overlap must be in [0, segment_length)")
    if detrend not in ("none", "mean"):
        raise ValueError("detrend must be 'none' or 'mean'")
    w = [1.0] * length if window is None else _floats(window, "window")
    if len(w) != length:
        raise ValueError("window length must equal segment_length")
    s2 = sum(v * v for v in w)
    if s2 == 0.0:
        raise ValueError("window must not be zero")
    starts = range(0, len(xs) - length + 1, length - overlap)
    n_bins = length // 2 + 1
    axx = [0.0] * n_bins
    ayy = [0.0] * n_bins
    axy = [0j] * n_bins
    for start in starts:
        sx = xs[start : start + length]
        sy = ys[start : start + length]
        if detrend == "mean":
            mx = sum(sx) / length
            my = sum(sy) / length
            sx = [v - mx for v in sx]
            sy = [v - my for v in sy]
        fx = dft([a * b for a, b in zip(sx, w, strict=True)])
        fy = dft([a * b for a, b in zip(sy, w, strict=True)])
        for k in range(n_bins):
            axx[k] += abs(fx[k]) ** 2
            ayy[k] += abs(fy[k]) ** 2
            axy[k] += fx[k].conjugate() * fy[k]
    count = len(starts)
    last_interior = (length - 1) // 2
    base = 1.0 / (rate * s2 * count)
    pxx: list[float] = []
    pyy: list[float] = []
    pxy: list[complex] = []
    coh: list[float] = []
    phase: list[float] = []
    for k in range(n_bins):
        two = 2.0 if 1 <= k <= last_interior else 1.0
        pxx.append(axx[k] * base * two)
        pyy.append(ayy[k] * base * two)
        pxy.append(axy[k] * base * two)
        den = axx[k] * ayy[k]
        if count >= 2 and den > 0.0:
            coh.append(abs(axy[k]) ** 2 / den)
        else:
            coh.append(math.nan)
        phase.append(cmath.phase(axy[k]) if abs(axy[k]) > 0.0 else math.nan)
    return CrossSpectrum(
        tuple(k * rate / length for k in range(n_bins)),
        tuple(pxy),
        tuple(pxx),
        tuple(pyy),
        tuple(coh),
        tuple(phase),
        rate,
        length,
        count,
        2.0 * count if overlap == 0 else math.nan,
    )


# -------------------------------------------------------------------- STFT


@dataclass(frozen=True)
class ShortTimeFourier:
    """Short-time Fourier transform with its window and hop recorded.

    Attributes:
        frames: One-sided spectra ``X_0 .. X_(L//2)`` of each windowed
            frame (no scale factor).
        times: Frame centre times ``(start + L / 2) / fs``, seconds.
        frequencies: Bin frequencies, hertz.
        window: The window samples used.
        hop: Samples between frame starts.
        fs: Sampling frequency, hertz.
        n_samples: Length of the analysed record.

    Samples after the last full frame are not analysed.

    References:
        [EQ-MEAS-SIG-011].

    """

    frames: tuple[tuple[complex, ...], ...]
    times: tuple[float, ...]
    frequencies: tuple[float, ...]
    window: tuple[float, ...]
    hop: int
    fs: float
    n_samples: int

    @_equation("EQ-MEAS-SIG-001")
    @_equation("EQ-MEAS-SIG-011")
    def frame_energy(self, index: int) -> float:
        """Return ``(1/L) sum_k |X_k|^2`` of one frame from its one-sided bins.

        By Parseval this equals ``sum_j (w_j x_j)^2`` of that frame.

        Args:
            index: Frame number.

        Returns:
            The frame energy in squared data units.

        Equation:
            [EQ-MEAS-SIG-011].

        References:
            [EQ-MEAS-SIG-011], [EQ-MEAS-SIG-001].

        """
        spec = self.frames[index]
        length = len(self.window)
        last_interior = (length - 1) // 2
        total = abs(spec[0]) ** 2
        for k in range(1, last_interior + 1):
            total += 2.0 * abs(spec[k]) ** 2
        if length % 2 == 0:
            total += abs(spec[length // 2]) ** 2
        return total / length

    @_equation("EQ-MEAS-SIG-001")
    @_equation("EQ-MEAS-SIG-011")
    def reconstruct(self) -> tuple[float, ...]:
        """Return the overlap-add reconstruction of the analysed record.

        Each frame is inverse-transformed, multiplied by the window again
        and summed; the sum is divided by ``sum w^2`` of the overlapping
        frames. Samples where that denominator is zero (for example the
        first sample under a periodic Hann window) are ``nan``.

        Returns:
            ``(K - 1) hop + L`` values, ``K`` the number of frames.

        Equation:
            [EQ-MEAS-SIG-011].

        References:
            [EQ-MEAS-SIG-011], [EQ-MEAS-SIG-001].

        """
        length = len(self.window)
        total = (len(self.frames) - 1) * self.hop + length
        num = [0.0] * total
        den = [0.0] * total
        for i, spec in enumerate(self.frames):
            full = list(spec)
            for k in range(length // 2 + 1, length):
                full.append(spec[length - k].conjugate())
            seg = idft(full)
            start = i * self.hop
            for j in range(length):
                num[start + j] += self.window[j] * seg[j].real
                den[start + j] += self.window[j] ** 2
        limit = _EPS * max(v * v for v in self.window)
        return tuple(
            a / b if b > limit else math.nan for a, b in zip(num, den, strict=True)
        )


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-MEAS-SIG-011")
@_source("REF-HARRIS-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.stft", operation="measurement.signal.short_time_fourier_transform"
)
def stft(
    x: Sequence[float],
    fs: float,
    segment_length: int,
    *,
    hop: int | None = None,
    window: Sequence[float] | None = None,
) -> ShortTimeFourier:
    """Return the short-time Fourier transform of a uniformly sampled record.

    Frame ``i`` is the transform of ``w_j x_(i hop + j)``, ``j = 0 .. L - 1``;
    only full frames are formed.

    Args:
        x: Real samples.
        fs: Sampling frequency, hertz.
        segment_length: Frame length ``L``, at least 2.
        hop: Samples between frame starts (default ``L // 2``).
        window: Window of length ``L`` (default periodic Hann).

    Returns:
        The :class:`ShortTimeFourier`, holding the window and hop used.

    Raises:
        ValueError: If the record is shorter than one frame or an option is
            invalid.

    Equation:
        [EQ-MEAS-SIG-011].

    References:
        [EQ-MEAS-SIG-011], [EQ-MEAS-SIG-001], [REF-HARRIS-1978].

    """
    data = _floats(x, "x")
    rate = _positive(fs, "fs")
    length = int(segment_length)
    if length < 2 or length > len(data):
        raise ValueError("segment_length must be in [2, len(x)]")
    step = length // 2 if hop is None else int(hop)
    if step < 1:
        raise ValueError("hop must be at least 1")
    w = hann_window(length) if window is None else tuple(_floats(window, "window"))
    if len(w) != length:
        raise ValueError("window length must equal segment_length")
    if all(v == 0.0 for v in w):
        raise ValueError("window must not be zero")
    frames: list[tuple[complex, ...]] = []
    times: list[float] = []
    for start in range(0, len(data) - length + 1, step):
        seg = [a * b for a, b in zip(data[start : start + length], w, strict=True)]
        frames.append(dft(seg)[: length // 2 + 1])
        times.append((start + 0.5 * length) / rate)
    freqs = tuple(k * rate / length for k in range(length // 2 + 1))
    return ShortTimeFourier(
        tuple(frames), tuple(times), freqs, tuple(w), step, rate, len(data)
    )


# --------------------------------------------------------------- multitaper


@dataclass(frozen=True)
class MultitaperDensity:
    """Multitaper one-sided power spectral density.

    Attributes:
        frequencies: Bin frequencies ``k fs / N``, hertz.
        density: One-sided density, quantity squared per hertz.
        fs: Sampling frequency, hertz.
        n_tapers: Number of tapers ``K`` averaged with equal weights.
        taper_family: ``"sine"``; the Slepian (DPSS) tapers are not
            implemented.
        dof: Nominal ``2 K`` degrees of freedom of an interior bin; the
            tapered estimates are only approximately independent, so this
            is a label and not a proven value.

    References:
        [EQ-MEAS-SIG-012].

    """

    frequencies: tuple[float, ...]
    density: tuple[float, ...]
    fs: float
    n_tapers: int
    taper_family: str
    dof: float


@_equation("EQ-MEAS-SIG-012")
@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.sine_tapers", operation="measurement.signal.spectral_tapers"
)
def sine_tapers(length: int, count: int) -> tuple[tuple[float, ...], ...]:
    """Return orthonormal sine tapers.

    ``w_k(n) = sqrt(2 / (N + 1)) sin(pi k (n + 1) / (N + 1))``,
    ``n = 0 .. N - 1``, ``k = 1 .. K``. They satisfy
    ``sum_n w_j(n) w_k(n) = delta_jk``.

    Args:
        length: Number of samples ``N``, at least 4.
        count: Number of tapers ``K``, between 1 and ``N // 2``.

    Returns:
        ``K`` tapers of length ``N``.

    Raises:
        ValueError: If ``length`` or ``count`` is out of range.

    Equation:
        [EQ-MEAS-SIG-012].

    References:
        [EQ-MEAS-SIG-012], [REF-THOMSON-1982], [REF-PERCIVAL-WALDEN-1993].

    """
    if length < 4:
        raise ValueError("length must be at least 4")
    if not 1 <= count <= length // 2:
        raise ValueError("count must be in [1, length // 2]")
    amp = math.sqrt(2.0 / (length + 1))
    return tuple(
        tuple(
            amp * math.sin(math.pi * k * (n + 1) / (length + 1)) for n in range(length)
        )
        for k in range(1, count + 1)
    )


@_equation("EQ-MEAS-SIG-012")
@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.multitaper_psd", operation="measurement.signal.power_spectral_density"
)
def multitaper_psd(
    x: Sequence[float],
    fs: float,
    *,
    n_tapers: int = 4,
    detrend: str = "mean",
) -> MultitaperDensity:
    """Return the sine-taper multitaper PSD of one uniformly sampled record.

    ``S_k = (1/K) sum_j |sum_n w_j(n) x_n e^(-2 pi i k n / N)|^2 / fs``,
    doubled for interior bins. The tapers are orthonormal, so for white
    noise of variance ``sigma^2`` the interior level is
    ``2 sigma^2 / fs``. Equal weights are used (no adaptive weighting).

    Args:
        x: Real samples.
        fs: Sampling frequency, hertz.
        n_tapers: Number of sine tapers.
        detrend: ``"mean"`` (remove the sample mean) or ``"none"``.

    Returns:
        The :class:`MultitaperDensity`.

    Raises:
        ValueError: If an option or the taper count is invalid.

    Equation:
        [EQ-MEAS-SIG-012].

    References:
        [EQ-MEAS-SIG-012], [REF-THOMSON-1982], [REF-PERCIVAL-WALDEN-1993].

    """
    data = _floats(x, "x")
    rate = _positive(fs, "fs")
    if detrend not in ("none", "mean"):
        raise ValueError("detrend must be 'none' or 'mean'")
    n = len(data)
    tapers = sine_tapers(n, n_tapers)
    if detrend == "mean":
        mean = sum(data) / n
        data = [v - mean for v in data]
    n_bins = n // 2 + 1
    acc = [0.0] * n_bins
    for taper in tapers:
        spec = dft([a * b for a, b in zip(data, taper, strict=True)])
        for k in range(n_bins):
            acc[k] += abs(spec[k]) ** 2
    last_interior = (n - 1) // 2
    scale = 1.0 / (rate * n_tapers)
    density = tuple(
        a * scale * (2.0 if 1 <= k <= last_interior else 1.0) for k, a in enumerate(acc)
    )
    freqs = tuple(k * rate / n for k in range(n_bins))
    return MultitaperDensity(freqs, density, rate, n_tapers, "sine", 2.0 * n_tapers)


# ----------------------------------------------- Allan intervals, noise type


@_equation("EQ-MEAS-SIG-013")
@_source(
    "REF-RILEY-2008",
    where="Table 5",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (doi.org). Earlier locator: "
        "Equations (44) and (45) and Table 5."
    ),
)
@_scientific_method(
    "uncertis.allan_edf",
    operation="measurement.signal.allan_equivalent_degrees_of_freedom",
)
def allan_edf(n_phase: int, m: int, alpha: int) -> float:
    """Return the equivalent degrees of freedom of the overlapping Allan variance.

    The approximation formulae of NIST SP 1065 Table 5, with ``N`` the number
    of phase data points (``len(y) + 1`` for ``len(y)`` frequency values),
    ``m`` the averaging factor and ``alpha`` the power-law exponent of the
    frequency noise (2 W PM, 1 F PM, 0 W FM, -1 F FM, -2 RW FM):

    - W PM: ``(N + 1)(N - 2m) / (2 (N - m))``;
    - F PM: ``exp(sqrt(ln((N - 1) / (2m)) ln((2m + 1)(N - 1) / 4)))``;
    - W FM: ``[3 (N - 1) / (2m) - 2 (N - 2) / N] 4 m^2 / (4 m^2 + 5)``;
    - F FM: ``2 (N - 2)^2 / (2.3 N - 4.9)`` for ``m = 1``,
      ``5 N^2 / (4 m (N + 3m))`` for ``m > 1``;
    - RW FM: ``(N - 2) / m * ((N - 1)^2 - 3 m (N - 1) + 4 m^2) / (N - 3)^2``.

    SP 1065 states that these simple empirical forms are superseded by
    Greenhall's full algorithm, which is in
    :mod:`uncertis.measurement.signal.greenhall_edf`; they are the
    approximation the handbook says may still be used.

    Args:
        n_phase: Number of phase data points ``N``, at least 4.
        m: Averaging factor, at least 1, with ``2 m < N``.
        alpha: One of 2, 1, 0, -1, -2.

    Returns:
        The equivalent degrees of freedom.

    Raises:
        ValueError: If an argument is out of range or the formula is not
            positive.

    Equation:
        [EQ-MEAS-SIG-013].

    References:
        [EQ-MEAS-SIG-013], [REF-RILEY-2008].

    """
    n = int(n_phase)
    if alpha not in _NOISE_TYPES:
        raise ValueError("alpha must be one of 2, 1, 0, -1, -2")
    if n < 4 or m < 1 or 2 * m >= n:
        raise ValueError("need N >= 4, m >= 1 and 2 m < N")
    if alpha == 2:
        edf = (n + 1) * (n - 2 * m) / (2.0 * (n - m))
    elif alpha == 1:
        first = math.log((n - 1) / (2.0 * m))
        second = math.log((2 * m + 1) * (n - 1) / 4.0)
        if first <= 0.0 or second <= 0.0:
            raise ValueError("flicker PM formula needs (N - 1) > 2 m")
        edf = math.exp(math.sqrt(first * second))
    elif alpha == 0:
        edf = (
            (3.0 * (n - 1) / (2.0 * m) - 2.0 * (n - 2) / n)
            * 4.0
            * m
            * m
            / (4.0 * m * m + 5.0)
        )
    elif alpha == -1:
        if m == 1:
            edf = 2.0 * (n - 2) ** 2 / (2.3 * n - 4.9)
        else:
            edf = 5.0 * n * n / (4.0 * m * (n + 3.0 * m))
    else:
        edf = (
            (n - 2)
            / m
            * ((n - 1) ** 2 - 3.0 * m * (n - 1) + 4.0 * m * m)
            / (n - 3) ** 2
        )
    if not edf > 0.0:
        raise ValueError("the degrees-of-freedom formula is not positive here")
    return edf


@_equation("EQ-MEAS-SIG-013")
@_source(
    "REF-RILEY-2008",
    where="Equations (44) and (45) and Table 5",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.allan_confidence_interval",
    operation="measurement.signal.deviation_confidence_interval",
)
def allan_confidence_interval(
    deviation: float, edf: float, confidence: float = math.erf(1.0 / math.sqrt(2.0))
) -> tuple[float, float]:
    """Return the chi-square confidence interval of a deviation.

    With ``chi2 = edf s^2 / sigma^2`` distributed as chi-square on ``edf``
    degrees of freedom, the double-sided interval for the true variance is
    ``[edf s^2 / q_hi, edf s^2 / q_lo]`` where ``q_hi`` and ``q_lo`` are the
    chi-square quantiles at cumulative probabilities ``(1 + c) / 2`` and
    ``(1 - c) / 2``. The deviation limits are the square roots.

    Args:
        deviation: The estimated deviation ``s``, non-negative.
        edf: Equivalent degrees of freedom, positive (need not be integer).
        confidence: Double-sided coverage ``c`` in ``(0, 1)``; the default
            is the one-sigma coverage 0.6827.

    Returns:
        ``(lower, upper)`` deviation limits.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-MEAS-SIG-013].

    References:
        [EQ-MEAS-SIG-013], [REF-RILEY-2008].

    """
    s = require_finite_real(deviation, name="deviation")
    dof = _positive(edf, "edf")
    c = require_finite_real(confidence, name="confidence")
    if s < 0.0 or not 0.0 < c < 1.0:
        raise ValueError("deviation must be >= 0 and confidence in (0, 1)")
    law = ChiSquare(dof)
    q_hi = law.quantile(0.5 * (1.0 + c))
    q_lo = law.quantile(0.5 * (1.0 - c))
    return s * math.sqrt(dof / q_hi), s * math.sqrt(dof / q_lo)


@dataclass(frozen=True)
class NoiseIdentification:
    """Result of the lag-1 autocorrelation noise identification.

    Attributes:
        p: The estimate ``-2 (delta + d)`` of the exponent ``alpha`` for
            frequency data (``alpha = p + 2`` for phase data).
        alpha: ``p`` rounded to the nearest integer and limited to
            ``[-2, 2]``.
        noise_type: Name of ``alpha``: ``W PM``, ``F PM``, ``W FM``,
            ``F FM`` or ``RW FM``.
        d: Number of first differences taken.
        delta: ``r1 / (1 + r1)`` of the last (stationary) series.
        r1: Lag-1 autocorrelation of the last series.
        n_used: Length of the last series.

    References:
        [EQ-MEAS-SIG-014].

    """

    p: float
    alpha: int
    noise_type: str
    d: int
    delta: float
    r1: float
    n_used: int


@_equation("EQ-MEAS-SIG-014")
@_source(
    "REF-RILEY-2008",
    where="Section 5.5.6, Figure 21",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (doi.org). Earlier locator: "
        "Section 5.5."
    ),
)
@_scientific_method(
    "uncertis.identify_noise_lag1",
    operation="measurement.signal.noise_type_identification",
)
def identify_noise_lag1(
    z: Sequence[float], *, dmin: int = 0, dmax: int = 2
) -> NoiseIdentification:
    """Identify the dominant power-law noise by the lag-1 autocorrelation.

    The algorithm of NIST SP 1065 Figure 21 for tau-averaged **frequency**
    data ``z``: compute ``r1 = sum (z_i - zbar)(z_(i+1) - zbar) /
    sum (z_i - zbar)^2`` and ``delta = r1 / (1 + r1)``; stop if
    ``d >= dmin`` and (``delta < 0.25`` or ``d >= dmax``) with
    ``p = -2 (delta + d)``, otherwise replace ``z`` by its first differences
    and repeat. The handbook sets ``dmax = 2`` for an Allan analysis and
    notes that about 30 or more points are needed.

    Args:
        z: Frequency data averaged over the tau of interest.
        dmin: Minimum number of differences.
        dmax: Maximum number of differences.

    Returns:
        The :class:`NoiseIdentification`.

    Raises:
        ValueError: If the data are constant at some stage or too short
            (fewer than three points when a lag-1 value is needed).

    Equation:
        [EQ-MEAS-SIG-014].

    References:
        [EQ-MEAS-SIG-014], [REF-RILEY-2008].

    """
    series = _floats(z, "z")
    if dmin < 0 or dmax < dmin:
        raise ValueError("need 0 <= dmin <= dmax")
    d = 0
    while True:
        n = len(series)
        if n < 3:
            raise ValueError("too few data for the lag-1 autocorrelation")
        mean = sum(series) / n
        dev = [v - mean for v in series]
        den = sum(v * v for v in dev)
        if den == 0.0:
            raise ValueError("the series is constant")
        r1 = sum(dev[i] * dev[i + 1] for i in range(n - 1)) / den
        if 1.0 + r1 <= 0.0:
            raise ValueError("lag-1 autocorrelation is -1; delta is undefined")
        delta = r1 / (1.0 + r1)
        if d >= dmin and (delta < 0.25 or d >= dmax):
            p = -2.0 * (delta + d)
            alpha = max(-2, min(2, round(p)))
            return NoiseIdentification(p, alpha, _NOISE_TYPES[alpha], d, delta, r1, n)
        series = [series[i + 1] - series[i] for i in range(n - 1)]
        d += 1


@dataclass(frozen=True)
class AllanInterval:
    """Overlapping Allan deviation with a chi-square confidence interval.

    Attributes:
        m: Averaging factor.
        tau: Averaging time ``m tau0``.
        deviation: Overlapping Allan deviation.
        lower: Lower limit of the deviation.
        upper: Upper limit of the deviation.
        confidence: Double-sided coverage of the interval.
        edf: Equivalent degrees of freedom used.
        alpha: Noise exponent used (2, 1, 0, -1, -2).
        alpha_source: ``"given"`` or ``"lag1"`` (identified from the data).
        n_phase: Number of phase points ``N``.

    The interval assumes the stated noise type and the SP 1065 Table 5
    approximation of the degrees of freedom; it excludes drift, outliers
    and gaps, which must be removed beforehand.

    References:
        [EQ-MEAS-SIG-013].

    """

    m: int
    tau: float
    deviation: float
    lower: float
    upper: float
    confidence: float
    edf: float
    alpha: int
    alpha_source: str
    n_phase: int


@_equation("EQ-MEAS-SIG-013")
@_equation("EQ-MEAS-SIG-014")
@_source(
    "REF-RILEY-2008",
    where="Section 5.2.4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.allan_deviation_interval",
    operation="measurement.allan.deviation_interval",
)
def allan_deviation_interval(
    y: Sequence[float],
    tau0: float,
    m: int,
    *,
    alpha: int | None = None,
    confidence: float = math.erf(1.0 / math.sqrt(2.0)),
) -> AllanInterval:
    """Return the overlapping Allan deviation and its confidence interval.

    The deviation is :func:`uncertis.measurement.signal.signal.stability_estimate`
    with the ``oavar`` estimator. If ``alpha`` is not given, the noise type
    is identified by :func:`identify_noise_lag1` on the non-overlapping
    ``m``-sample averages of ``y`` (``dmax = 2``); then the degrees of
    freedom come from :func:`allan_edf` and the limits from
    :func:`allan_confidence_interval`.

    Args:
        y: Fractional frequency values, each averaged over ``tau0``.
        tau0: Basic sampling interval, positive.
        m: Averaging factor.
        alpha: Noise exponent (2, 1, 0, -1, -2) or ``None`` to identify it.
        confidence: Double-sided coverage.

    Returns:
        The :class:`AllanInterval`.

    Raises:
        ValueError: If the data are too few for the averaging factor or the
            noise identification fails.

    Equation:
        [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-014].

    References:
        [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-014], [REF-RILEY-2008, Section 5.2.4].

    """
    data = _floats(y, "y")
    est = stability_estimate(data, tau0, m, "oavar")
    source = "given"
    if alpha is None:
        blocks = len(data) // m
        avg = [sum(data[i * m : (i + 1) * m]) / m for i in range(blocks)]
        alpha_use = identify_noise_lag1(avg, dmax=2).alpha
        source = "lag1"
    else:
        alpha_use = alpha
    n_phase = len(data) + 1
    edf = allan_edf(n_phase, m, alpha_use)
    lo, hi = allan_confidence_interval(est.deviation, edf, confidence)
    return AllanInterval(
        m, est.tau, est.deviation, lo, hi, confidence, edf, alpha_use, source, n_phase
    )


# ------------------------------------------------------- second-order sensor


@_equation("EQ-MEAS-SIG-017")
def _expm(matrix: list[list[float]]) -> list[list[float]]:
    """Return the matrix exponential by scaling and squaring.

    Args:
        matrix: Square matrix as rows.

    Returns:
        ``exp(matrix)``: a Taylor series of 24 terms on the matrix scaled to
        infinity norm at most 1/2, squared back.

    References:
        [EQ-MEAS-SIG-017]. The series is the definition of the exponential.

    """
    n = len(matrix)
    norm = max(sum(abs(v) for v in row) for row in matrix)
    squarings = 0 if norm <= 0.5 else math.ceil(math.log2(norm / 0.5))
    scale = 2.0**-squarings
    a = [[v * scale for v in row] for row in matrix]

    def mul(p: list[list[float]], q: list[list[float]]) -> list[list[float]]:
        """Return the matrix product ``p q``.

        Args:
            p: Left factor.
            q: Right factor.

        Returns:
            The product.

        References:
            [EQ-MEAS-SIG-017]. Plain matrix multiplication.

        """
        return [
            [sum(p[i][k] * q[k][j] for k in range(n)) for j in range(n)]
            for i in range(n)
        ]

    result = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    term = [row[:] for row in result]
    for k in range(1, 25):
        term = [[v / k for v in row] for row in mul(term, a)]
        result = [
            [r + t for r, t in zip(rr, tr, strict=True)]
            for rr, tr in zip(result, term, strict=True)
        ]
    for _ in range(squarings):
        result = mul(result, result)
    return result


@dataclass(frozen=True)
class ZohSecondOrder:
    """Exact zero-order-hold discretization of a second-order sensor.

    State ``(z, dz/dt)``; ``s_(k+1) = Ad s_k + Bd x_k`` with the input held
    over each interval and ``s_k`` the state at ``t = k dt``.

    Attributes:
        ad: ``exp(A dt)`` as ``((a11, a12), (a21, a22))``.
        bd: Input vector ``(b1, b2)``.
        dt: Sampling interval.

    References:
        [EQ-MEAS-SIG-017].

    """

    ad: tuple[tuple[float, float], tuple[float, float]]
    bd: tuple[float, float]
    dt: float

    @_equation("EQ-MEAS-SIG-017")
    def run(
        self, inputs: Sequence[float], initial: tuple[float, float] = (0.0, 0.0)
    ) -> tuple[float, ...]:
        """Return the output ``z_0 .. z_n`` for ``n`` held inputs.

        Args:
            inputs: Held input values ``x_0 .. x_(n-1)``.
            initial: Initial state ``(z_0, dz/dt_0)``.

        Returns:
            ``n + 1`` outputs, the first being ``initial[0]``.

        Equation:
            [EQ-MEAS-SIG-017].

        References:
            [EQ-MEAS-SIG-017].

        """
        s1, s2 = initial
        out = [s1]
        (a11, a12), (a21, a22) = self.ad
        b1, b2 = self.bd
        for x in _floats(inputs, "inputs"):
            s1, s2 = a11 * s1 + a12 * s2 + b1 * x, a21 * s1 + a22 * s2 + b2 * x
            out.append(s1)
        return tuple(out)


@dataclass(frozen=True)
class SinusoidDynamicError:
    """Steady-state error of a sensor driven by a sinusoid.

    Attributes:
        frequency_hz: Input frequency.
        gain: ``|H(j omega)|``.
        phase: ``arg H(j omega)`` in radians (negative is a lag).
        gain_ratio: ``|H| / K`` against the static gain ``K``.
        relative_error: ``|H / K - 1|``, the amplitude of the dynamic error
            relative to the ideal output ``K x(t)``.
        error_amplitude: ``A |H - K|`` for an input amplitude ``A``.

    References:
        [EQ-MEAS-SIG-016].

    """

    frequency_hz: float
    gain: float
    phase: float
    gain_ratio: float
    relative_error: float
    error_amplitude: float


@dataclass(frozen=True)
class SecondOrderSensor:
    """Second-order sensor ``z'' + 2 zeta omega_n z' + omega_n^2 z = K omega_n^2 x``.

    Attributes:
        omega_n: Natural angular frequency, rad/s, positive.
        zeta: Damping ratio, positive.
        gain: Static gain ``K`` (output units per input unit).

    Initial conditions are ``z = 0`` and ``z' = 0`` unless stated.

    References:
        [EQ-MEAS-SIG-015].

    """

    omega_n: float
    zeta: float
    gain: float = 1.0

    @_equation("EQ-MEAS-SIG-015")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If ``omega_n`` or ``zeta`` is not positive or any
                value is not finite.

        References:
            [EQ-MEAS-SIG-015]. No mathematical equation is evaluated.

        """
        _positive(self.omega_n, "omega_n")
        _positive(self.zeta, "zeta")
        require_finite_real(self.gain, name="gain")

    @property
    @_equation("EQ-MEAS-SIG-015")
    def natural_frequency_hz(self) -> float:
        """Return ``omega_n / (2 pi)`` in hertz.

        Returns:
            The natural frequency in hertz.

        References:
            [EQ-MEAS-SIG-015].

        """
        return self.omega_n / (2.0 * math.pi)

    @property
    @_equation("EQ-MEAS-SIG-015")
    def regime(self) -> str:
        """Return ``underdamped``, ``critical`` or ``overdamped``.

        Returns:
            The damping regime from ``zeta`` against 1.

        References:
            [EQ-MEAS-SIG-015].

        """
        if self.zeta < 1.0 - 1e-8:
            return "underdamped"
        if self.zeta > 1.0 + 1e-8:
            return "overdamped"
        return "critical"

    @_equation("EQ-MEAS-SIG-015")
    @_scientific_method(
        "uncertis.second_order_sensor.overshoot",
        operation="measurement.dynamics.step_overshoot",
    )
    def overshoot(self) -> float:
        """Return the fractional step overshoot ``exp(-pi zeta / sqrt(1 - zeta^2))``.

        Returns:
            The overshoot above the final value, relative to it; zero when
            ``zeta >= 1``.

        Equation:
            [EQ-MEAS-SIG-015].

        References:
            [EQ-MEAS-SIG-015].

        """
        if self.zeta >= 1.0:
            return 0.0
        return math.exp(-math.pi * self.zeta / math.sqrt(1.0 - self.zeta**2))

    @_equation("EQ-MEAS-SIG-015")
    @_scientific_method(
        "uncertis.second_order_sensor.step_response",
        operation="measurement.dynamics.step_output",
    )
    def step_response(self, t: float, level: float = 1.0) -> float:
        """Return the response at time ``t`` to a step of height ``level``.

        Zero initial state. With ``K`` the gain and ``wn`` ``omega_n``:

        - ``zeta < 1``: ``K [1 - e^(-zeta wn t) (cos wd t +
          zeta / sqrt(1 - zeta^2) sin wd t)]``, ``wd = wn sqrt(1 - zeta^2)``;
        - ``zeta = 1``: ``K [1 - e^(-wn t) (1 + wn t)]``;
        - ``zeta > 1``: ``K [1 - (s2 e^(s1 t) - s1 e^(s2 t)) / (s2 - s1)]``,
          ``s = -wn (zeta -+ sqrt(zeta^2 - 1))``.

        The critical form is used within 1e-8 of ``zeta = 1``, where the
        other two lose accuracy to cancellation.

        Args:
            t: Time in seconds; negative times give zero.
            level: Step height in input units.

        Returns:
            The output.

        Equation:
            [EQ-MEAS-SIG-015].

        References:
            [EQ-MEAS-SIG-015].

        """
        time = require_finite_real(t, name="t")
        lvl = require_finite_real(level, name="level")
        if time <= 0.0:
            return 0.0
        wn, z = self.omega_n, self.zeta
        regime = self.regime
        if regime == "critical":
            core = 1.0 - math.exp(-wn * time) * (1.0 + wn * time)
        elif regime == "underdamped":
            wd = wn * math.sqrt(1.0 - z * z)
            core = 1.0 - math.exp(-z * wn * time) * (
                math.cos(wd * time) + z / math.sqrt(1.0 - z * z) * math.sin(wd * time)
            )
        else:
            r = math.sqrt(z * z - 1.0)
            s1 = -wn * (z - r)
            s2 = -wn * (z + r)
            core = 1.0 - (s2 * math.exp(s1 * time) - s1 * math.exp(s2 * time)) / (
                s2 - s1
            )
        return self.gain * lvl * core

    @_equation("EQ-MEAS-SIG-015")
    @_scientific_method(
        "uncertis.second_order_sensor.frequency_response",
        operation="measurement.dynamics.transfer_evaluation",
    )
    def frequency_response(self, f_hz: float) -> complex:
        """Return ``H(j omega) = K wn^2 / (wn^2 - omega^2 + 2 j zeta wn omega)``.

        Args:
            f_hz: Frequency in hertz, non-negative.

        Returns:
            The complex response (output phasor per input phasor).

        Raises:
            ValueError: If the frequency is negative.

        Equation:
            [EQ-MEAS-SIG-015].

        References:
            [EQ-MEAS-SIG-015].

        """
        f = require_finite_real(f_hz, name="f_hz")
        if f < 0.0:
            raise ValueError("f_hz must be non-negative")
        w = 2.0 * math.pi * f
        wn = self.omega_n
        return self.gain * wn * wn / complex(wn * wn - w * w, 2.0 * self.zeta * wn * w)

    @_equation("EQ-MEAS-SIG-015")
    @_equation("EQ-MEAS-SIG-016")
    @_scientific_method(
        "uncertis.second_order_sensor.sinusoid_error",
        operation="measurement.dynamics.sinusoid_tracking_error",
    )
    def sinusoid_error(
        self, f_hz: float, amplitude: float = 1.0
    ) -> SinusoidDynamicError:
        """Return the steady-state dynamic error for ``x = A sin(2 pi f t)``.

        The steady-state output is ``A |H| sin(omega t + arg H)``. Against
        the ideal ``K x(t)`` the error is a sinusoid of amplitude
        ``A |H - K|``.

        Args:
            f_hz: Input frequency, hertz, non-negative.
            amplitude: Input amplitude ``A``.

        Returns:
            The :class:`SinusoidDynamicError`.

        Equation:
            [EQ-MEAS-SIG-016].

        References:
            [EQ-MEAS-SIG-016], [EQ-MEAS-SIG-015].

        """
        amp = require_finite_real(amplitude, name="amplitude")
        h = self.frequency_response(f_hz)
        k = self.gain
        ratio = abs(h) / abs(k) if k != 0.0 else math.nan
        rel = abs(h / k - 1.0) if k != 0.0 else math.nan
        return SinusoidDynamicError(
            f_hz, abs(h), cmath.phase(h), ratio, rel, abs(amp) * abs(h - k)
        )

    @_equation("EQ-MEAS-SIG-017")
    def zoh(self, dt: float) -> ZohSecondOrder:
        """Return the exact zero-order-hold discretization at interval ``dt``.

        ``exp([[A, B], [0, 0]] dt) = [[Ad, Bd], [0, 1]]`` with
        ``A = [[0, 1], [-wn^2, -2 zeta wn]]`` and ``B = [0, K wn^2]``;
        the matrix exponential is a scaled Taylor series.

        Args:
            dt: Sampling interval, seconds, positive.

        Returns:
            The :class:`ZohSecondOrder`.

        Equation:
            [EQ-MEAS-SIG-017].

        References:
            [EQ-MEAS-SIG-017].

        """
        h = _positive(dt, "dt")
        wn = self.omega_n
        aug = [
            [0.0, h, 0.0],
            [-wn * wn * h, -2.0 * self.zeta * wn * h, self.gain * wn * wn * h],
            [0.0, 0.0, 0.0],
        ]
        e = _expm(aug)
        return ZohSecondOrder(
            ((e[0][0], e[0][1]), (e[1][0], e[1][1])), (e[0][2], e[1][2]), h
        )
