"""Spectra, Allan-family stability and the uncertainty of an autocorrelated mean.

Offline kernels for uniformly sampled records, standard library only:

- the discrete Fourier transform of a record of any length with a stated
  convention, a direct reference, the inverse and the Parseval residual
  [EQ-MEAS-SIG-001]; the sums are computed by
  :mod:`uncertis.numerics.transforms` (a power of two by its radix-2
  kernel, any other length by the kernel its planner chooses), which also
  has the other scale conventions and plans that are kept;
- the periodic Hann window with its coherent gain and equivalent noise
  bandwidth [EQ-MEAS-SIG-002];
- one-sided power spectral densities in quantity squared per hertz by the
  periodogram and Welch's averaged segments [EQ-MEAS-SIG-003];
- the exact zero-order-hold discretization of a first-order sensor with a
  stable ``expm1`` gain [EQ-MEAS-SIG-004];
- seven frequency-stability estimators of NIST SP 1065 (non-overlapping,
  overlapping and modified Allan, time deviation, non-overlapping and
  overlapping Hadamard, total deviation) [EQ-MEAS-SIG-005],
  [EQ-MEAS-SIG-006];
- the exact Gaussian likelihood of an ARMA model with a constant mean and
  the standard uncertainty of that mean when the readings are
  autocorrelated (NIST TN 1900 example E20) [EQ-MEAS-SIG-007],
  [EQ-MEAS-SIG-008].

Conventions: frequencies are in hertz (cycles per unit time), ``X_k =
sum_n x_n exp(-2 pi i k n / N)`` without a forward scale factor, and
frequency-stability data are fractional frequency values ``y_i`` averaged
over ``tau0``; the phase (time-error) series is ``x_0 = 0``,
``x_(i+1) = x_i + tau0 y_i``.

Not provided here, but available in other modules: irregular sampling
(Lomb-Scargle), cross-spectra and multitaper estimates are in
:mod:`uncertis.measurement.signal.spectral` and
:mod:`uncertis.measurement.signal.multitaper`; filters with covariance are in
:mod:`uncertis.measurement.dynamics.dynamic_calibration` and deconvolution is in
:mod:`uncertis.measurement.dynamics.deconvolution_regularized`. Do not apply the FFT
to irregularly sampled data.

References:
    [REF-COOLEY-TUKEY-1965], [REF-HARRIS-1978], [REF-WELCH-1967],
    [REF-ALLAN-1966], [REF-RILEY-2008], [REF-POSSOLO-2015],
    [REF-BROCKWELL-DAVIS-2016].

"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries, integer_at_least, known_number
from uncertis.measurement.signal.instruments import FirstOrderSensor
from uncertis.numerics import transforms as _transforms
from uncertis.numerics.optimize import minimize_nelder_mead

__all__ = [
    "ArmaMeanFit",
    "SpectralDensity",
    "StabilityEstimate",
    "WindowConstants",
    "arma_mean_fit",
    "continuous_first_order_step",
    "dft",
    "first_order_step_response",
    "hann_window",
    "idft",
    "long_run_mean_uncertainty",
    "parseval_residual",
    "rfft",
    "stability_estimate",
    "stability_suite",
    "welch_psd",
    "window_constants",
    "zoh_first_order",
]

_SMALLEST_NORMAL = sys.float_info.min
_EST_NAMES = ("avar", "oavar", "mvar", "hvar", "ohvar", "totvar")
_SUITE_NAMES = {
    "ADEV": "avar",
    "OADEV": "oavar",
    "MDEV": "mvar",
    "HDEV": "hvar",
    "OHDEV": "ohvar",
    "TOTDEV": "totvar",
}


# ------------------------------------------------------------------ DFT


@_source("REF-COOLEY-TUKEY-1965", where=None, relation="background")
def _floats(values: Sequence[float], name: str) -> list[float]:
    """Return finite floats from a sequence.

    Args:
        values: Input values.
        name: Argument name for diagnostics.

    Returns:
        A list of finite floats.

    References:
        [REF-COOLEY-TUKEY-1965]. No mathematical equation is evaluated.

    """
    return [require_finite_real(v, name=name) for v in values]


@_source("REF-COOLEY-TUKEY-1965", where=None, relation="background")
def _complex_samples(values: Sequence[complex], name: str) -> list[complex]:
    """Return finite complex numbers from a non-empty sequence.

    Args:
        values: Input values, anything ``complex`` accepts.
        name: Argument name for diagnostics.

    Returns:
        A list of finite complex numbers.

    Raises:
        ValueError: If the sequence is empty or holds a non-finite value.

    References:
        [REF-COOLEY-TUKEY-1965]. No mathematical equation is evaluated.

    """
    data = [complex(v) for v in values]
    if not data:
        raise ValueError(f"{name} must be non-empty")
    if any(not (math.isfinite(v.real) and math.isfinite(v.imag)) for v in data):
        raise ValueError(f"{name} must be finite")
    return data


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-NUM-FFT-007")
def _transform_method(n: int, method: str) -> str:
    """Return the method of ``uncertis.numerics.transforms`` for a selector.

    ``"fft"`` is the radix-2 transform and ``"direct"`` the defining sum, as
    they always were. ``"auto"`` is the radix-2 transform for a power-of-two
    length, as before, and for every other length the kernel that the
    transform package plans (mixed radix for a smooth length, Bluestein's
    algorithm otherwise), where it used to be the defining sum.

    Args:
        n: Transform length, at least one.
        method: ``"auto"``, ``"direct"`` or ``"fft"``.

    Returns:
        ``"radix2"``, ``"direct"`` or ``"auto"``.

    Raises:
        ValueError: If the selector is unknown, or ``"fft"`` is requested
            for a length that is not a power of two.

    References:
        [EQ-MEAS-SIG-001], [EQ-NUM-FFT-007]. No mathematical equation is
        evaluated.

    """
    if method not in ("auto", "direct", "fft"):
        raise ValueError("method must be 'auto', 'direct' or 'fft'")
    pow2 = n & (n - 1) == 0
    if method == "fft" and not pow2:
        raise ValueError("the radix-2 FFT needs a power-of-two length")
    if method == "direct":
        return "direct"
    return "radix2" if pow2 else "auto"


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-NUM-FFT-006")
def _hermitian_half(spectrum: list[complex]) -> list[complex] | None:
    """Return bins ``0 .. N // 2`` of an exactly Hermitian spectrum.

    Args:
        spectrum: ``N`` finite coefficients.

    Returns:
        The first ``N // 2 + 1`` coefficients when ``X_k == conj(X_(N-k))``
        holds exactly for every ``k`` (so that bin 0 and, for even ``N``,
        bin ``N / 2`` are real): the spectrum of a real record. ``None``
        otherwise.

    References:
        [EQ-MEAS-SIG-001], [EQ-NUM-FFT-006]. No mathematical equation is
        evaluated.

    """
    n = len(spectrum)
    if spectrum[0].imag != 0.0:
        return None
    if n % 2 == 0 and spectrum[n // 2].imag != 0.0:
        return None
    for k in range(1, (n + 1) // 2):
        if spectrum[k] != spectrum[n - k].conjugate():
            return None
    return spectrum[: n // 2 + 1]


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-NUM-FFT-007")
@_source("REF-COOLEY-TUKEY-1965", where=None, relation="background")
@_scientific_method("uncertis.dft", operation="measurement.signal.fourier_transform")
def dft(x: Sequence[complex], *, method: str = "auto") -> tuple[complex, ...]:
    """Return the discrete Fourier transform ``X_k = sum_n x_n e^(-2 pi i k n / N)``.

    No scale factor is applied in the forward direction; the inverse
    divides by ``N``. The sums are computed by
    :mod:`uncertis.numerics.transforms`, whose kernels cost ``O(N log N)``
    at every length. The spectrum of a real record is Hermitian exactly:
    bin 0 and, for even ``N``, bin ``N / 2`` have a zero imaginary part and
    bin ``N - k`` is the conjugate of bin ``k``.

    Args:
        x: Samples, non-empty.
        method: ``"auto"`` (a fast transform at every length: radix-2 for a
            power of two, mixed radix or Bluestein's algorithm otherwise),
            ``"direct"`` (the defining sum, ``O(N^2)``, any length) or
            ``"fft"`` (radix-2 only; refuses a length that is not a power
            of two).

    Returns:
        The ``N`` complex coefficients, bin ``k`` at ``k fs / N`` hertz.

    Raises:
        ValueError: If ``x`` is empty or non-finite, the method is unknown,
            or ``"fft"`` is requested for a length that is not a power of two.
        OverflowError: If a coefficient is larger than the largest binary64
            number; ``inf`` and ``nan`` are never returned for finite input.

    Equation:
        [EQ-MEAS-SIG-001].

    References:
        [EQ-MEAS-SIG-001], [EQ-NUM-FFT-007], [REF-COOLEY-TUKEY-1965].

    """
    data = _complex_samples(x, "x")
    chosen = _transform_method(len(data), method)
    if chosen == "auto" and all(value.imag == 0.0 for value in data):
        # A real record goes to the real kernel, half the work, and the
        # other half of the spectrum is its conjugate: the symmetry is then
        # exact, as it is for the defining sum and for the radix-2 kernel,
        # where a complex kernel of another length leaves rounding in the
        # imaginary part of the Nyquist bin.
        half = _transforms.rfft([value.real for value in data])
        mirror = half[(len(data) - 1) // 2 : 0 : -1]
        return half + tuple(value.conjugate() for value in mirror)
    return _transforms.fft(data, method=chosen)


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-NUM-FFT-007")
@_scientific_method(
    "uncertis.idft", operation="measurement.signal.discrete_fourier_transform"
)
def idft(spectrum: Sequence[complex], *, method: str = "auto") -> tuple[complex, ...]:
    """Return the inverse transform ``x_n = (1/N) sum_k X_k e^(+2 pi i k n / N)``.

    The inverse of an exactly Hermitian spectrum (that of a real record)
    has zero imaginary parts, exactly, at every length that is not a power
    of two and with ``"direct"``; the radix-2 kernel leaves rounding there,
    as it always did.

    Args:
        spectrum: Coefficients ``X_k``, non-empty.
        method: As for :func:`dft`.

    Returns:
        The ``N`` complex samples.

    Raises:
        ValueError: As for :func:`dft`.
        OverflowError: If a sample is larger than the largest binary64
            number. A sample that is representable is returned even when the
            sum before the division by ``N`` is not.

    Equation:
        [EQ-MEAS-SIG-001].

    References:
        [EQ-MEAS-SIG-001], [EQ-NUM-FFT-007].

    """
    # The refusals keep the wording they had, which names the argument
    # ``x`` of the forward transform.
    data = _complex_samples(spectrum, "x")
    chosen = _transform_method(len(data), method)
    if chosen == "auto":
        half = _hermitian_half(data)
        if half is not None:
            samples = _transforms.irfft(half, len(data))
            return tuple(complex(value) for value in samples)
    return _transforms.ifft(data, method=chosen)


@_equation("EQ-MEAS-SIG-001")
@_equation("EQ-NUM-FFT-006")
@_scientific_method(
    "uncertis.signal.rfft", operation="measurement.signal.discrete_fourier_transform"
)
def rfft(x: Sequence[float]) -> tuple[complex, ...]:
    """Return the ``N // 2 + 1`` non-negative-frequency bins of a real signal.

    Bin ``0`` (DC) and, for even ``N``, bin ``N / 2`` (Nyquist) are real; the
    remaining bins are paired with their conjugates at ``N - k``.

    Args:
        x: Real samples, non-empty.

    Returns:
        Coefficients ``X_0 .. X_(N//2)``.

    Raises:
        ValueError: If ``x`` is empty or non-finite.
        OverflowError: If a coefficient is larger than the largest binary64
            number.

    Equation:
        [EQ-MEAS-SIG-001].

    References:
        [EQ-MEAS-SIG-001], [EQ-NUM-FFT-006].

    """
    data = _floats(x, "x")
    if not data:
        raise ValueError("x must be non-empty")
    return _transforms.rfft(data, method=_transform_method(len(data), "auto"))


@_equation("EQ-MEAS-SIG-001")
def _parseval_scaled(
    x: Sequence[float], spectrum: Sequence[complex] | None = None
) -> tuple[float, float, int]:
    """Return the Parseval residual and energy of ``x / 2^e`` and the exponent.

    The signal is multiplied by the power of two ``2^-e`` that brings its
    largest magnitude into ``[1/2, 1)``; this is exact, and the scaled energies
    can neither underflow nor overflow.

    Args:
        x: Real samples, finite and non-empty.
        spectrum: Optional spectrum of ``x`` to test instead of ``dft(x)``,
            given at the original scale.

    Returns:
        ``(residual, energy, e)`` with ``energy = sum |x_n 2^-e|^2`` and
        ``residual = energy - (1/N) sum |X_k 2^-e|^2``; the energy and the
        residual of ``x`` itself are ``2^(2 e)`` times these.

    Raises:
        ValueError: If ``x`` is empty or non-finite.

    Equation:
        [EQ-MEAS-SIG-001].

    References:
        [EQ-MEAS-SIG-001].

    """
    data = _floats(x, "x")
    largest = max((abs(v) for v in data), default=0.0)
    exponent = math.frexp(largest)[1] if largest > 0.0 else 0
    scaled = [math.ldexp(v, -exponent) for v in data]
    if spectrum is None:
        spec = dft(scaled)
    else:
        spec = tuple(
            complex(math.ldexp(c.real, -exponent), math.ldexp(c.imag, -exponent))
            for c in map(complex, spectrum)
        )
    energy = sum(v * v for v in scaled)
    return energy - sum(abs(c) ** 2 for c in spec) / len(scaled), energy, exponent


@_equation("EQ-MEAS-SIG-001")
@_scientific_method(
    "uncertis.parseval_residual",
    operation="measurement.signal.energy_conservation_check",
)
def parseval_residual(x: Sequence[float]) -> float:
    """Return ``sum |x_n|^2 - (1/N) sum |X_k|^2`` for a real signal.

    The residual is zero up to rounding for the convention of :func:`dft`.
    It is evaluated on the signal multiplied by the exact power of two that
    brings its largest magnitude into ``[1/2, 1)`` and multiplied back, so
    neither energy underflows or overflows during the computation. The
    result is absolute, in the unit of the squared signal; a signal whose
    energy is not a finite normal double is refused because a residual
    reported in that unit would be rounded to zero (or overflow) whatever the
    spectrum. A residual below the smallest subnormal is rounded to zero.

    Args:
        x: Real samples.

    Returns:
        The residual, in the unit of the squared signal.

    Raises:
        ValueError: If ``x`` is empty or non-finite, or if its energy
            ``sum |x_n|^2`` is not representable as a finite normal double.

    Equation:
        [EQ-MEAS-SIG-001].

    References:
        [EQ-MEAS-SIG-001].

    """
    residual, energy, exponent = _parseval_scaled(x)
    if energy == 0.0:
        return 0.0
    try:
        true_energy = math.ldexp(energy, 2 * exponent)
    except OverflowError:
        true_energy = math.inf
    if not sys.float_info.min <= true_energy < math.inf:
        raise ValueError(
            "the signal energy is not representable as a normal double; "
            "the absolute Parseval residual cannot be reported in its unit"
        )
    return math.ldexp(residual, 2 * exponent)


# --------------------------------------------------------------- windows


@dataclass(frozen=True)
class WindowConstants:
    """Gains of a window of length ``N``.

    Attributes:
        coherent_gain: ``sum w / N``; the amplitude a sinusoid keeps.
        power_gain: ``sum w^2 / N``.
        enbw_bins: Equivalent noise bandwidth in bins,
            ``N sum w^2 / (sum w)^2``.

    References:
        [EQ-MEAS-SIG-002].

    """

    coherent_gain: float
    power_gain: float
    enbw_bins: float


@_equation("EQ-MEAS-SIG-002")
@_source("REF-HARRIS-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.hann_window", operation="measurement.signal.spectral_window"
)
def hann_window(n: int, *, periodic: bool = True) -> tuple[float, ...]:
    """Return the Hann window ``0.5 - 0.5 cos(2 pi j / D)``.

    Args:
        n: Length, at least 2.
        periodic: ``D = n`` (spectral analysis) when true, ``D = n - 1``
            (symmetric, filter design) when false.

    Returns:
        The window samples ``j = 0 .. n - 1``.

    Raises:
        ValueError: If ``n < 2``.

    Equation:
        [EQ-MEAS-SIG-002].

    References:
        [EQ-MEAS-SIG-002], [REF-HARRIS-1978].

    """
    if n < 2:
        raise ValueError("n must be at least 2")
    d = n if periodic else n - 1
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * j / d) for j in range(n))


@_equation("EQ-MEAS-SIG-002")
@_source("REF-HARRIS-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.window_constants", operation="measurement.signal.window_gains"
)
def window_constants(window: Sequence[float]) -> WindowConstants:
    """Return the coherent gain, power gain and ENBW of a window.

    Args:
        window: Window samples, with a non-zero sum.

    Returns:
        The :class:`WindowConstants`.

    Raises:
        ValueError: If the window is empty or sums to zero.

    Equation:
        [EQ-MEAS-SIG-002].

    References:
        [EQ-MEAS-SIG-002], [REF-HARRIS-1978].

    """
    w = _floats(window, "window")
    if not w:
        raise ValueError("window must be non-empty")
    s1 = sum(w)
    if s1 == 0.0:
        raise ValueError("window must have a non-zero sum")
    s2 = sum(v * v for v in w)
    n = len(w)
    return WindowConstants(s1 / n, s2 / n, n * s2 / (s1 * s1))


# ------------------------------------------------------------------- PSD


@dataclass(frozen=True)
class SpectralDensity:
    """One-sided power spectral density.

    Attributes:
        frequencies: Bin frequencies ``k fs / L`` in hertz,
            ``k = 0 .. L // 2``.
        density: Density in quantity squared per hertz. Bins 1 up to the
            last interior bin carry the factor 2 of the one-sided
            convention; DC and (for even ``L``) Nyquist do not.
        fs: Sampling frequency, hertz.
        segment_length: Samples per segment ``L``.
        n_segments: Number of averaged segments.
        enbw_hz: Equivalent noise bandwidth of the window, hertz.
        dof: Approximate degrees of freedom ``2 K`` of an interior bin for
            non-overlapping segments; ``nan`` with overlap, where the
            segments are correlated and no value is claimed.

    References:
        [EQ-MEAS-SIG-003].

    """

    frequencies: tuple[float, ...]
    density: tuple[float, ...]
    fs: float
    segment_length: int
    n_segments: int
    enbw_hz: float
    dof: float

    @property
    @_equation("EQ-MEAS-SIG-003")
    def power(self) -> float:
        """Return ``sum density * df``, the signal power (mean square).

        Returns:
            The integral of the one-sided density over ``[0, fs / 2]`` with
            bin width ``fs / L``; for a rectangular window and no
            detrending it equals the mean square of the segments exactly.

        References:
            [EQ-MEAS-SIG-003].

        """
        return sum(self.density) * self.fs / self.segment_length


@_equation("EQ-MEAS-SIG-003")
@_source("REF-HARRIS-1978", where=None, relation="background")
@_source("REF-WELCH-1967", where=None, relation="background")
@_scientific_method(
    "uncertis.welch_psd", operation="measurement.signal.power_spectral_density"
)
def welch_psd(
    x: Sequence[float],
    fs: float,
    *,
    segment_length: int | None = None,
    overlap: int = 0,
    window: Sequence[float] | None = None,
    detrend: str = "none",
) -> SpectralDensity:
    """Return the one-sided PSD by Welch's average of modified periodograms.

    Per segment ``S_k = |X_k|^2 / (fs sum w^2)``, doubled for the interior
    bins; the estimate is the mean over segments. With one segment, a
    rectangular window and no detrending this is the periodogram.

    Samples whose largest magnitude lies outside ``[1e-100, 1e100]`` are
    multiplied by an exact power of two before the transform and the density
    is multiplied back, so the squared bins neither underflow nor overflow;
    a bin that overflows, or a spectrum whose largest bin is below the
    smallest normal double, is refused. With ``detrend="none"`` a large
    constant offset is carried through the rounding of every bin of the
    transform, so the non-DC bins lose accuracy in proportion to the offset;
    ``detrend="mean"`` removes it.

    Args:
        x: Real samples, uniformly spaced at ``1 / fs`` seconds.
        fs: Sampling frequency, hertz, positive.
        segment_length: Samples per segment (default: the whole record).
        overlap: Samples shared by consecutive segments, below the length.
        window: Window of length ``segment_length`` (default rectangular).
        detrend: ``"none"`` or ``"mean"`` (subtract each segment mean).

    Returns:
        The :class:`SpectralDensity`.

    Raises:
        ValueError: If a length, overlap, window, ``fs`` or ``detrend`` is
            invalid, a bin of the density exceeds the double range, or the
            largest bin of the density falls below the smallest normal double.

    Equation:
        [EQ-MEAS-SIG-003].

    References:
        [EQ-MEAS-SIG-003], [REF-WELCH-1967], [REF-HARRIS-1978].

    """
    data = _floats(x, "x")
    rate = require_finite_real(fs, name="fs")
    if rate <= 0.0:
        raise ValueError("fs must be positive")
    length = len(data) if segment_length is None else int(segment_length)
    if length < 2 or length > len(data):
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
    exponent = 0
    peak = max((abs(v) for v in data), default=0.0)
    if peak > 0.0 and not 1e-100 <= peak <= 1e100:
        exponent = math.frexp(peak)[1]
        data = [math.ldexp(v, -exponent) for v in data]
    step = length - overlap
    starts = range(0, len(data) - length + 1, step)
    n_bins = length // 2 + 1
    acc = [0.0] * n_bins
    for start in starts:
        seg = data[start : start + length]
        if detrend == "mean":
            mean = sum(seg) / length
            seg = [v - mean for v in seg]
        spec = dft([a * b for a, b in zip(seg, w, strict=True)])
        for k in range(n_bins):
            acc[k] += abs(spec[k]) ** 2
    count = len(starts)
    last_interior = (length - 1) // 2
    scale = 1.0 / (rate * s2 * count)
    unscaled = [
        a * scale * (2.0 if 1 <= k <= last_interior else 1.0) for k, a in enumerate(acc)
    ]
    if exponent:
        density_list = []
        for k, value in enumerate(unscaled):
            try:
                density_list.append(math.ldexp(value, 2 * exponent))
            except OverflowError:
                raise ValueError(
                    f"the density of bin {k} exceeds the largest finite double"
                ) from None
        if max(unscaled) > 0.0 and max(density_list) < _SMALLEST_NORMAL:
            raise ValueError(
                "the density is not representable: its largest bin is below the "
                "smallest normal double at this amplitude"
            )
        density = tuple(density_list)
    else:
        density = tuple(unscaled)
    freqs = tuple(k * rate / length for k in range(n_bins))
    wc = window_constants(w)
    return SpectralDensity(
        freqs,
        density,
        rate,
        length,
        count,
        wc.enbw_bins * rate / length,
        2.0 * count if overlap == 0 else math.nan,
    )


# --------------------------------------------------- first-order sensor


@dataclass(frozen=True)
class ZohFirstOrder:
    """Exact discrete form ``z_(k+1) = a z_k + b x_k`` of a first-order sensor.

    Attributes:
        a: Pole ``exp(-dt / tau)``.
        b: Input gain ``1 - a``, evaluated as ``-expm1(-dt / tau)``.

    References:
        [EQ-MEAS-SIG-004].

    """

    a: float
    b: float


@_equation("EQ-MEAS-INST-004")
@_equation("EQ-MEAS-SIG-004")
@_scientific_method(
    "uncertis.zoh_first_order", operation="measurement.signal.zoh_discretization"
)
def zoh_first_order(tau: float, dt: float) -> ZohFirstOrder:
    """Return the exact zero-order-hold coefficients of ``tau z' + z = x``.

    Args:
        tau: Time constant, positive.
        dt: Sampling interval, positive.

    Returns:
        ``a = exp(-dt / tau)`` and ``b = -expm1(-dt / tau)``, which keeps
        full precision for ``dt << tau`` where ``1 - a`` cancels.

    Raises:
        ValueError: If ``tau`` or ``dt`` is not positive.

    Equation:
        [EQ-MEAS-SIG-004].

    References:
        [EQ-MEAS-SIG-004], [EQ-MEAS-INST-004].

    """
    sensor = FirstOrderSensor(tau, dt)
    return ZohFirstOrder(sensor.pole, sensor.hold_gain)


@_equation("EQ-MEAS-SIG-004")
@_scientific_method(
    "uncertis.continuous_first_order_step",
    operation="measurement.signal.first_order_step_response",
)
def continuous_first_order_step(t: float, tau: float, level: float = 1.0) -> float:
    """Return the continuous step response ``level (1 - exp(-t / tau))``.

    Args:
        t: Time since the step, non-negative.
        tau: Time constant, positive.
        level: Step height.

    Returns:
        The response from rest at time ``t``.

    Equation:
        [EQ-MEAS-SIG-004].

    References:
        [EQ-MEAS-SIG-004].

    """
    if t < 0.0 or tau <= 0.0:
        raise ValueError("t must be non-negative and tau positive")
    return -level * math.expm1(-t / tau)


@_equation("EQ-MEAS-INST-004")
@_equation("EQ-MEAS-SIG-004")
@_scientific_method(
    "uncertis.first_order_step_response",
    operation="measurement.signal.sampled_step_response",
)
def first_order_step_response(
    tau: float, dt: float, n: int, *, level: float = 1.0, initial: float = 0.0
) -> tuple[float, ...]:
    """Return the sampled response ``z_0 .. z_(n-1)`` to a held step.

    The input is ``level`` for all ``k >= 0`` and ``z_0 = initial``. The
    simulation is :meth:`FirstOrderSensor.run`; sample ``z_k`` is the
    state at ``t = k dt``, equal to the continuous response there.

    Args:
        tau: Time constant, positive.
        dt: Sampling interval, positive.
        n: Number of samples.
        level: Step height.
        initial: ``z_0``.

    Returns:
        The ``n`` outputs.

    Equation:
        [EQ-MEAS-SIG-004].

    References:
        [EQ-MEAS-SIG-004], [EQ-MEAS-INST-004].

    """
    sensor = FirstOrderSensor(tau, dt, initial)
    return sensor.run([level] * n)


# ----------------------------------------------------- stability family


@dataclass(frozen=True)
class StabilityEstimate:
    """One frequency-stability estimate.

    Attributes:
        estimator: ``avar``, ``oavar``, ``mvar``, ``hvar``, ``ohvar`` or
            ``totvar``.
        m: Averaging factor, ``tau = m tau0``.
        tau: Averaging time.
        variance: The variance estimate.
        deviation: Its square root.
        n_terms: Number of squared differences averaged. For the
            overlapping and total forms they are correlated, so this is
            not an effective degrees of freedom.

    References:
        [EQ-MEAS-SIG-005].

    """

    estimator: str
    m: int
    tau: float
    variance: float
    deviation: float
    n_terms: int


@_equation("EQ-MEAS-SIG-005")
def _phase_from_frequency(y: Sequence[float], tau0: float) -> list[float]:
    """Return the phase series ``x_0 = 0``, ``x_(i+1) = x_i + tau0 y_i``.

    The mean frequency is removed first; the second and third differences
    used by the estimators are unchanged by a linear phase.

    Args:
        y: Fractional frequency values.
        tau0: Sampling interval.

    Returns:
        ``len(y) + 1`` phase values.

    References:
        [EQ-MEAS-SIG-005].

    """
    mean = sum(y) / len(y)
    x = [0.0]
    for v in y:
        x.append(x[-1] + tau0 * (v - mean))
    return x


@_equation("EQ-MEAS-SIG-005")
def _difference_sum(x: list[float], m: int, order: int, stride: int) -> list[float]:
    """Return the order-2 or order-3 differences of ``x`` at spacing ``m``.

    Args:
        x: Phase values.
        m: Spacing between the points of a difference.
        order: 2 (``x_(i+2m) - 2 x_(i+m) + x_i``) or 3.
        stride: Step between consecutive starts.

    Returns:
        The differences for starts ``0, stride, 2 stride, ...``.

    References:
        [EQ-MEAS-SIG-005].

    """
    n = len(x)
    out = []
    if order == 2:
        for i in range(0, n - 2 * m, stride):
            out.append(x[i + 2 * m] - 2.0 * x[i + m] + x[i])
    else:
        for i in range(0, n - 3 * m, stride):
            out.append(x[i + 3 * m] - 3.0 * x[i + 2 * m] + 3.0 * x[i + m] - x[i])
    return out


@_equation("EQ-MEAS-SIG-006")
def _total_terms(x: list[float], m: int) -> list[float]:
    """Return the second differences of the reflected series for total variance.

    The phase series is extended by odd reflection about both end points,
    ``x*_(1-j) = 2 x_1 - x_(1+j)`` and ``x*_(N+j) = 2 x_N - x_(N-j)``, for
    as many points as the differences at spacing ``m`` reach.

    Args:
        x: Phase values ``x_1 .. x_N`` (zero-based list).
        m: Averaging factor.

    Returns:
        The ``N - 2`` differences ``x*_(i-m) - 2 x*_i + x*_(i+m)`` for
        ``i = 2 .. N - 1``.

    References:
        [EQ-MEAS-SIG-006].

    """
    n = len(x)
    ext = m - 1
    left = [2.0 * x[0] - x[j] for j in range(ext, 0, -1)]
    right = [2.0 * x[-1] - x[n - 1 - j] for j in range(1, ext + 1)]
    z = left + x + right
    off = ext
    return [z[off + i - m] - 2.0 * z[off + i] + z[off + i + m] for i in range(1, n - 1)]


@_equation("EQ-MEAS-SIG-005")
@_equation("EQ-MEAS-SIG-006")
@_source("REF-ALLAN-1966", where=None, relation="background")
@_source("REF-RILEY-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.stability_estimate", operation="measurement.signal.frequency_stability"
)
def stability_estimate(
    y: Sequence[float], tau0: float, m: int, estimator: str
) -> StabilityEstimate:
    """Return one frequency-stability estimate of fractional frequency data.

    With ``x`` the phase series (``N + 1`` points for ``N`` frequency values)
    and ``tau = m tau0``:

    - ``avar``: non-overlapping Allan,
      ``sum (x_((i+2)m) - 2 x_((i+1)m) + x_(im))^2 / (2 tau^2 (M - 1))``,
      ``M = N // m``;
    - ``oavar``: the same second difference at every start,
      divided by ``2 tau^2 (N - 2m + 1)``;
    - ``mvar``: the second differences summed over ``m`` consecutive starts,
      ``sum_j (sum_(i=j)^(j+m-1) D_i)^2 / (2 m^2 tau^2 (N - 3m + 2))``
      with ``D_i = x_(i+2m) - 2 x_(i+m) + x_i``;
    - ``hvar``, ``ohvar``: third differences
      ``x_(i+3m) - 3 x_(i+2m) + 3 x_(i+m) - x_i`` over non-overlapping or
      all starts, divided by ``6 tau^2`` times ``M - 2`` or
      ``N - 3m + 1``;
    - ``totvar``: the second differences of the reflected phase series
      divided by ``2 tau^2 (N_x - 2)`` with ``N_x = N + 1`` phase points.

    The time deviation is ``tau * mdev / sqrt(3)`` (:func:`stability_suite`).

    Args:
        y: Fractional frequency values, each averaged over ``tau0``.
        tau0: Basic sampling interval, positive.
        m: Averaging factor, at least 1, small enough that at least one
            term exists (and, for non-overlapping forms, two or three).
        estimator: One of ``avar``, ``oavar``, ``mvar``, ``hvar``,
            ``ohvar``, ``totvar``.

    Returns:
        The :class:`StabilityEstimate`.

    Raises:
        ValueError: If the estimator is unknown, the data are not finite, or
            ``m`` leaves too few terms.

    Equation:
        [EQ-MEAS-SIG-005], [EQ-MEAS-SIG-006].

    References:
        [EQ-MEAS-SIG-005], [EQ-MEAS-SIG-006], [REF-RILEY-2008],
        [REF-ALLAN-1966].

    """
    if estimator not in _EST_NAMES:
        raise ValueError(f"estimator must be one of {_EST_NAMES}")
    data = _floats(y, "y")
    dt = require_finite_real(tau0, name="tau0")
    if dt <= 0.0 or m < 1:
        raise ValueError("tau0 must be positive and m at least 1")
    x = _phase_from_frequency(data, dt)
    tau = m * dt
    if estimator in ("avar", "hvar"):
        order = 2 if estimator == "avar" else 3
        diffs = _difference_sum(x[::m], 1, order, 1)
        factor = 2.0 if order == 2 else 6.0
    elif estimator in ("oavar", "ohvar"):
        order = 2 if estimator == "oavar" else 3
        diffs = _difference_sum(x, m, order, 1)
        factor = 2.0 if order == 2 else 6.0
    elif estimator == "mvar":
        d = _difference_sum(x, m, 2, 1)
        diffs = []
        if len(d) >= m:
            run = sum(d[:m])
            diffs.append(run)
            for j in range(m, len(d)):
                run += d[j] - d[j - m]
                diffs.append(run)
        diffs = [v / m for v in diffs]
        factor = 2.0
    else:
        diffs = _total_terms(x, m)
        factor = 2.0
    count = len(diffs)
    if count < 1:
        raise ValueError("too few data for this averaging factor")
    variance = sum(v * v for v in diffs) / (factor * tau * tau * count)
    return StabilityEstimate(estimator, m, tau, variance, math.sqrt(variance), count)


@_equation("EQ-MEAS-SIG-005")
@_equation("EQ-MEAS-SIG-006")
@_source("REF-RILEY-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.stability_suite", operation="measurement.signal.stability_deviations"
)
def stability_suite(y: Sequence[float], tau0: float, m: int) -> dict[str, float]:
    """Return the seven SP 1065 deviations at one averaging factor.

    Args:
        y: Fractional frequency values.
        tau0: Basic sampling interval.
        m: Averaging factor.

    Returns:
        A mapping ``ADEV``, ``OADEV``, ``MDEV``, ``TDEV``, ``HDEV``,
        ``OHDEV``, ``TOTDEV``; ``TDEV = tau MDEV / sqrt(3)``.

    Equation:
        [EQ-MEAS-SIG-005], [EQ-MEAS-SIG-006].

    References:
        [EQ-MEAS-SIG-005], [EQ-MEAS-SIG-006], [REF-RILEY-2008].

    """
    out = {
        label: stability_estimate(y, tau0, m, name).deviation
        for label, name in _SUITE_NAMES.items()
    }
    out["TDEV"] = m * tau0 * out["MDEV"] / math.sqrt(3.0)
    return dict(sorted(out.items(), key=lambda kv: _ORDER[kv[0]]))


_ORDER = {
    "ADEV": 0,
    "OADEV": 1,
    "MDEV": 2,
    "TDEV": 3,
    "HDEV": 4,
    "OHDEV": 5,
    "TOTDEV": 6,
}


# ---------------------------------------------- autocorrelated mean (ARMA)


@dataclass(frozen=True)
class ArmaMeanFit:
    """Exact Gaussian ARMA fit of a record and the uncertainty of its mean.

    The model is ``x_t - mu = sum_i phi_i (x_(t-i) - mu) + e_t +
    sum_j theta_j e_(t-j)``, ``e_t ~ N(0, sigma^2)``.

    Attributes:
        mean: Generalized least-squares mean ``mu`` at the estimate.
        ar: Autoregressive coefficients ``phi``.
        ma: Moving-average coefficients ``theta``.
        sigma: Maximum-likelihood innovation standard deviation.
        u_mean: ``sigma / sqrt(1' R^-1 1)``: standard uncertainty of the
            mean conditional on the ARMA parameters (their own uncertainty
            is not included).
        u_naive: ``s / sqrt(n)`` of independent readings.
        ratio: ``u_mean / u_naive``.
        long_run_u: ``sigma |1 + sum theta| / (|1 - sum phi| sqrt(n))``.
        log_likelihood: Maximized Gaussian log-likelihood.
        aicc: Corrected Akaike criterion with ``p + q + 2`` parameters;
            record it, because the order is a model-selection result.
        evaluations: Objective evaluations used.
        converged: Whether the simplex met its tolerance.

    References:
        [EQ-MEAS-SIG-007], [EQ-MEAS-SIG-008].

    """

    mean: float
    ar: tuple[float, ...]
    ma: tuple[float, ...]
    sigma: float
    u_mean: float
    u_naive: float
    ratio: float
    long_run_u: float
    log_likelihood: float
    aicc: float
    evaluations: int
    converged: bool


@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
def _stable(coefs: Sequence[float]) -> bool:
    """Return whether ``1 - sum c_i z^i`` has all roots outside the unit circle.

    The step-down (Schur-Cohn) recursion must give every reflection
    coefficient strictly inside ``(-1, 1)``.

    Args:
        coefs: Polynomial coefficients ``c_1 .. c_p``.

    Returns:
        ``True`` when stationary (AR) or invertible (MA).

    References:
        [REF-BROCKWELL-DAVIS-2016].

    """
    c = list(coefs)
    while c:
        k = c[-1]
        if abs(k) >= 1.0:
            return False
        p = len(c)
        if p == 1:
            break
        d = 1.0 - k * k
        c = [(c[i] + k * c[p - 2 - i]) / d for i in range(p - 1)]
    return True


@_equation("EQ-MEAS-SIG-007")
@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
def _arma_gamma(ar: Sequence[float], ma: Sequence[float], n: int) -> list[float] | None:
    """Return autocovariances ``gamma(0..n-1)`` for unit innovation variance.

    The psi weights are accumulated until they are negligible and
    ``gamma(h) = sum_j psi_j psi_(j+h)``.

    Args:
        ar: AR coefficients.
        ma: MA coefficients.
        n: Number of lags.

    Returns:
        The autocovariances, or ``None`` when the weights do not decay.

    References:
        [EQ-MEAS-SIG-007], [REF-BROCKWELL-DAVIS-2016].

    """
    p, q = len(ar), len(ma)
    psi = [1.0]
    limit = 20000
    while len(psi) < limit:
        j = len(psi)
        v = ma[j - 1] if 1 <= j <= q else 0.0
        for i in range(1, min(p, j) + 1):
            v += ar[i - 1] * psi[j - i]
        psi.append(v)
        if j > max(p, q) and max(abs(t) for t in psi[-(p + 1) :]) < 1e-18:
            break
    else:
        return None
    total = len(psi)
    return [
        sum(psi[j] * psi[j + h] for j in range(total - h)) if h < total else 0.0
        for h in range(n)
    ]


@_equation("EQ-MEAS-SIG-007")
@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
def _levinson_forms(
    gamma: Sequence[float], x: Sequence[float]
) -> tuple[float, float, float, float] | None:
    """Return ``x'R^-1 x``, ``1'R^-1 x``, ``1'R^-1 1`` and ``log det R``.

    Durbin-Levinson prediction of ``x`` and of a vector of ones from their
    past gives the whitened innovations, whose products are the quadratic
    forms of the inverse Toeplitz matrix; ``O(n^2)``.

    Args:
        gamma: Autocovariances ``gamma(0..n-1)``.
        x: The record.

    Returns:
        ``(a, b, c, logdet)`` or ``None`` when ``R`` is not positive definite.

    References:
        [EQ-MEAS-SIG-007], [REF-BROCKWELL-DAVIS-2016].

    """
    n = len(x)
    v = gamma[0]
    if not v > 0.0:
        return None
    a = x[0] * x[0] / v
    b = x[0] / v
    c = 1.0 / v
    logdet = math.log(v)
    phi: list[float] = []
    for t in range(1, n):
        num = gamma[t] - sum(phi[j] * gamma[t - 1 - j] for j in range(t - 1))
        k = num / v
        phi = [phi[j] - k * phi[t - 2 - j] for j in range(t - 1)] + [k]
        v *= 1.0 - k * k
        if not v > 0.0:
            return None
        ex = x[t] - sum(phi[j] * x[t - 1 - j] for j in range(t))
        e1 = 1.0 - sum(phi)
        a += ex * ex / v
        b += ex * e1 / v
        c += e1 * e1 / v
        logdet += math.log(v)
    return a, b, c, logdet


@_equation("EQ-MEAS-SIG-007")
@_equation("EQ-MEAS-SIG-008")
@_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
@_source(
    "REF-POSSOLO-2015",
    where="Example E20, p. 66",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Gaussian ARMA observation equation and an example of "
        "maximum-likelihood fitting. The exact likelihood algorithm is outside "
        "this example."
    ),
)
@_scientific_method(
    "uncertis.arma_mean_fit", operation="stats.time_series.mean_uncertainty_fit"
)
def arma_mean_fit(
    x: Sequence[float],
    *,
    ar_order: int = 1,
    ma_order: int = 2,
    start: Sequence[float] | None = None,
    tolerance: float = 1e-14,
    max_evaluations: int = 5000,
) -> ArmaMeanFit:
    """Fit an ARMA model by exact Gaussian likelihood and return the mean's ``u``.

    The covariance of the record is ``sigma^2 R`` with the Toeplitz matrix
    ``R`` of the model (psi weights). For given ``phi`` and ``theta`` the
    mean ``mu = 1'R^-1 x / 1'R^-1 1`` and ``sigma^2 = (x - mu)'R^-1
    (x - mu) / n`` are profiled out; ``-2 log L = n log sigma^2 + log det R
    + n (1 + log 2 pi)`` is minimized over the coefficients by Nelder-Mead,
    with non-stationary or non-invertible points refused. Then
    ``u(mu) = sigma / sqrt(1'R^-1 1)``.

    Args:
        x: Readings at equal intervals (subtract a large offset first to
            keep the arithmetic well conditioned; it only shifts the mean).
        ar_order: ``p``, non-negative.
        ma_order: ``q``, non-negative.
        start: Starting ``(phi_1..phi_p, theta_1..theta_q)``; default
            ``phi_i = 0.5 / p`` and ``theta_j = 0``.
        tolerance: Simplex tolerance on the objective.
        max_evaluations: Objective evaluation limit.

    Returns:
        The :class:`ArmaMeanFit`.

    Raises:
        ValueError: If the record is too short for the model, non-finite,
            the start is not stationary and invertible, or the readings are
            constant.

    Equation:
        [EQ-MEAS-SIG-007], [EQ-MEAS-SIG-008].

    References:
        [EQ-MEAS-SIG-007], [EQ-MEAS-SIG-008], [REF-POSSOLO-2015],
        [REF-BROCKWELL-DAVIS-2016].

    """
    known_number(tolerance, "tolerance")
    integer_at_least(max_evaluations, "max_evaluations", 0)
    data = _floats(x, "x")
    n = len(data)
    p, q = int(ar_order), int(ma_order)
    if p < 0 or q < 0 or n < p + q + 4:
        raise ValueError("orders must be non-negative and the record long enough")
    mean0 = sum(data) / n
    s2 = sum((v - mean0) ** 2 for v in data) / (n - 1)
    if s2 == 0.0:
        raise ValueError("readings are constant")
    centred = [v - mean0 for v in data]
    k_par = p + q
    if start is None:
        theta0 = [0.5 / p] * p + [0.0] * q if p else [0.0] * q
    else:
        theta0 = [float(v) for v in start]
        if len(theta0) != k_par:
            raise ValueError("start must have p + q values")
    if not (_stable(theta0[:p]) and _stable([-v for v in theta0[p:]])):
        raise ValueError("start must be stationary and invertible")

    def forms(par: Sequence[float]) -> tuple[float, float, float, float] | None:
        """Return the quadratic forms of the model at ``par``, or ``None``.

        References:
            [EQ-MEAS-SIG-007]. Evaluates the profiled likelihood pieces.

        """
        ar, ma = list(par[:p]), list(par[p:])
        if not (_stable(ar) and _stable([-v for v in ma])):
            return None
        gamma = _arma_gamma(ar, ma, n)
        return None if gamma is None else _levinson_forms(gamma, centred)

    def objective(par: Sequence[float]) -> float:
        """Return ``n log sigma^2 + log det R`` at ``par`` (``inf`` if invalid).

        References:
            [EQ-MEAS-SIG-007]. Evaluates the concentrated likelihood.

        """
        f = forms(par)
        if f is None:
            return math.inf
        a, b, c, logdet = f
        q_form = a - b * b / c
        if not q_form > 0.0:
            return math.inf
        return n * math.log(q_form / n) + logdet

    if k_par:
        res = minimize_nelder_mead(
            objective,
            theta0,
            initial_step=0.2,
            tolerance=tolerance,
            max_evaluations=max_evaluations,
        )
        par = list(res.x)
        evaluations, converged = res.evaluations, res.converged
    else:
        par, evaluations, converged = [], 1, True
    f = forms(par)
    if f is None:
        raise ValueError("no valid ARMA fit found")
    a, b, c, logdet = f
    mu_hat = b / c
    sigma2 = (a - b * b / c) / n
    sigma = math.sqrt(sigma2)
    u_mean = sigma / math.sqrt(c)
    u_naive = math.sqrt(s2 / n)
    ar_hat, ma_hat = tuple(par[:p]), tuple(par[p:])
    long_run = long_run_mean_uncertainty(ar_hat, ma_hat, sigma, n)
    loglik = -0.5 * (n * math.log(sigma2) + logdet + n * (1.0 + math.log(2 * math.pi)))
    npar = k_par + 2
    aicc = -2.0 * loglik + 2.0 * npar
    if n - npar - 1 > 0:
        aicc += 2.0 * npar * (npar + 1) / (n - npar - 1)
    return ArmaMeanFit(
        mean0 + mu_hat,
        ar_hat,
        ma_hat,
        sigma,
        u_mean,
        u_naive,
        u_mean / u_naive,
        long_run,
        loglik,
        aicc,
        evaluations,
        converged,
    )


@_equation("EQ-MEAS-SIG-008")
@_source(
    "REF-POSSOLO-2015",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Example E20 reports an ARMA fit and numerical standard uncertainty. It "
        "does not give this general zero-frequency large-sample variance "
        "formula."
    ),
)
@_scientific_method(
    "uncertis.long_run_mean_uncertainty",
    operation="measurement.signal.autocorrelated_mean_uncertainty",
)
def long_run_mean_uncertainty(
    ar: Sequence[float], ma: Sequence[float], sigma: float, n: int
) -> float:
    """Return ``sigma |1 + sum theta| / (|1 - sum phi| sqrt(n))``.

    The large-``n`` standard uncertainty of the mean of an ARMA process:
    the long-run variance ``sigma^2 (1 + sum theta)^2 / (1 - sum phi)^2``
    divided by ``n``.

    Args:
        ar: AR coefficients ``phi``.
        ma: MA coefficients ``theta``.
        sigma: Innovation standard deviation.
        n: Number of readings.

    Returns:
        The approximate standard uncertainty of the mean.

    Raises:
        ValueError: If ``1 - sum phi`` is zero or ``n < 1``.

    Equation:
        [EQ-MEAS-SIG-008].

    References:
        [EQ-MEAS-SIG-008], [REF-POSSOLO-2015].

    """
    finite_entries((ar, ma, sigma), "the coefficients and sigma")
    den = 1.0 - sum(ar)
    if den == 0.0 or n < 1:
        raise ValueError("1 - sum(phi) must be non-zero and n positive")
    return sigma * abs(1.0 + sum(ma)) / (abs(den) * math.sqrt(n))
