"""Harmonic F-test and jackknife intervals of the multitaper estimate.

Two classical tools that sit on the eigencoefficients of the Slepian tapers
of :mod:`uncertis.measurement.signal.multitaper`. Neither Thomson (1982) nor
Thomson and Chave (1991) was read for this module (the bibliography entry of
the first records that only its abstract was consulted), so both are stated
here as classical and **not read**, derived below and checked by independent
routes in the tests; no page or equation number is attributed to anyone.

Harmonic F-test [EQ-MEAS-SIG-100]. The eigencoefficient of taper ``k`` at
frequency ``f`` is ``y_k(f) = sum_n v_k(n) x_n e^(-2 pi i f n)``. A complex
exponential ``mu e^(2 pi i f0 n)`` gives ``y_k(f0) = mu U_k`` with the taper
sum ``U_k = sum_n v_k(n)``, which is real and vanishes for the odd tapers.
Around ``f0`` the eigencoefficients of the noise are taken as ``K`` equally
distributed, independent, circular complex normal variables of variance
``S(f0)``, so the model is the complex regression ``y_k = mu U_k + e_k``
through the origin with the least-squares solution

``mu_hat = sum_k U_k y_k / sum_k U_k^2``,
``SSR = sum_k |y_k|^2 - |mu_hat|^2 sum_k U_k^2``,
``F = (K - 1) |mu_hat|^2 sum_k U_k^2 / SSR``.

Under ``mu = 0`` the numerator is ``S/2`` times a ``chi^2`` variable with
two degrees of freedom and ``SSR`` is ``S/2`` times a ``chi^2`` variable with
``2 (K - 1)`` degrees of freedom, independent, so ``F`` has the ``F(2,
2K - 2)`` law, whose upper tail is ``(1 + F / (K - 1))^-(K - 1)``. The
statistic does not need the level ``S`` of the noise: it is estimated by the
residual ``SSR / (K - 1)``. For a real sinusoid ``a cos(2 pi f0 n + phi)``
the coefficient is ``mu = (a / 2) e^(i phi)`` up to the mirror component at
``-f0`` (negligible away from zero and the Nyquist frequency), so the
amplitude is ``2 |mu_hat|`` and the phase ``arg mu_hat``. The law is exact
for independent circular eigencoefficients; for real Gaussian records the
eigencoefficients are exactly uncorrelated across tapers but their
pseudo-covariance ``sigma^2 sum_n v_j(n) v_k(n) e^(-4 pi i f n)`` is not
zero, and the noise spectrum is not flat inside the band, so the size is
approximate and is measured in the tests, not asserted.

Power [EQ-MEAS-SIG-101]. With ``mu != 0`` the statistic follows the noncentral
``F'(2, 2K - 2; delta)`` law with ``delta = 2 |mu|^2 sum_k U_k^2 / S(f0)``,
whose upper tail is a Poisson mixture of binomial tails (derived below).

Jackknife of the log estimate [EQ-MEAS-SIG-102]. For the weighted estimate
``S = sum_k w_k y_k`` (``sum w = 1``) the ``K`` delete-one-taper estimates
are ``S_(j) = sum_(k != j) w_k y_k / sum_(k != j) w_k``. With
``l = ln S``, ``l_(j) = ln S_(j)`` and ``l_(.)`` their mean,

``l_J = K l - (K - 1) l_(.)``,
``Var_J = (K - 1) / K sum_j (l_(j) - l_(.))^2``,

and the interval is ``exp(l_J +- t_(K-1, 1-alpha/2) sqrt(Var_J))``. The
variance is the variance of the mean of the pseudo-values ``K l - (K - 1)
l_(j)``. This treats the ``K`` delete-one estimates as the basis of a
jackknife of ``K`` equally informative eigenspectra, which holds for equal
weights and as an approximation for unequal ones.

Complexity: ``O(N K F)`` for ``F`` explicit frequencies and ``O(K N log N)``
for the bin grid, plus ``O(K B)`` for ``B`` bins in the jackknife. No
performance claim is made.

References:
    [EQ-MEAS-SIG-018], [EQ-MEAS-SIG-019], [EQ-MEAS-SIG-100],
    [EQ-MEAS-SIG-101], [EQ-MEAS-SIG-102], [REF-THOMSON-1982],
    [REF-PERCIVAL-WALDEN-1993].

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
from uncertis.measurement.signal.multitaper import SlepianTapers, slepian_tapers
from uncertis.measurement.signal.signal import dft
from uncertis.stats.inference import student_t_quantile

__all__ = [
    "HarmonicFTest",
    "JackknifeEstimate",
    "JackknifeSpectrum",
    "harmonic_f_critical",
    "harmonic_f_pvalue",
    "harmonic_f_power",
    "harmonic_f_test",
    "harmonic_noncentrality",
    "jackknife_log_estimate",
    "jackknife_multitaper_psd",
]


@dataclass(frozen=True)
class HarmonicFTest:
    """The harmonic F-test of one record at a set of frequencies.

    Attributes:
        frequencies: Tested frequencies, hertz.
        f_statistic: ``F`` at every frequency (infinite when the residual
            is exactly zero).
        p_value: Upper tail of ``F(2, 2K - 2)`` at the statistic.
        coefficient: ``mu_hat`` of the complex line ``mu e^(2 pi i f n)``
            per sample, with ``n`` counted from zero.
        amplitude: ``2 |mu_hat|``, the amplitude of a real sinusoid.
        phase: ``arg mu_hat`` in radians, the phase ``phi`` of
            ``a cos(2 pi f n / fs + phi)``.
        noise_level: ``SSR / (K - 1)``, the estimate of the noise spectrum
            per sample at the frequency after removing the line.
        taper_sums: ``U_k = sum_n v_k(n)``.
        n_tapers: Number of tapers ``K``.
        dof: Degrees of freedom ``(2, 2K - 2)`` of the reference law.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.

    References:
        [EQ-MEAS-SIG-100].

    """

    frequencies: tuple[float, ...]
    f_statistic: tuple[float, ...]
    p_value: tuple[float, ...]
    coefficient: tuple[complex, ...]
    amplitude: tuple[float, ...]
    phase: tuple[float, ...]
    noise_level: tuple[float, ...]
    taper_sums: tuple[float, ...]
    n_tapers: int
    dof: tuple[int, int]
    fs: float
    nw: float


@dataclass(frozen=True)
class JackknifeEstimate:
    """Delete-one-taper jackknife of the log of one weighted estimate.

    Attributes:
        estimate: ``S = sum_k w_k y_k``.
        log_estimate: ``ln S``.
        delete_one: The estimates ``S_(j)`` without taper ``j``.
        log_jackknife: ``l_J = K l - (K - 1) l_(.)``.
        log_variance: ``Var_J`` of the jackknife log estimate.
        dof: ``K - 1``.

    References:
        [EQ-MEAS-SIG-102].

    """

    estimate: float
    log_estimate: float
    delete_one: tuple[float, ...]
    log_jackknife: float
    log_variance: float
    dof: int


@dataclass(frozen=True)
class JackknifeSpectrum:
    """Multitaper one-sided density with jackknife confidence intervals.

    Attributes:
        frequencies: Bin frequencies ``k fs / N``, hertz.
        density: One-sided density of the weighted estimate.
        jackknife_density: ``exp(l_J)`` in density units.
        lower: Lower limit of the interval, density units.
        upper: Upper limit of the interval, density units.
        log_variance: ``Var_J`` of the log estimate at every bin.
        level: Coverage level of the interval.
        dof: Degrees of freedom ``K - 1`` of the Student-t quantile.
        weights: Normalized taper weights.
        n_tapers: Number of tapers ``K``.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.

    References:
        [EQ-MEAS-SIG-102].

    """

    frequencies: tuple[float, ...]
    density: tuple[float, ...]
    jackknife_density: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    log_variance: tuple[float, ...]
    level: float
    dof: int
    weights: tuple[float, ...]
    n_tapers: int
    fs: float
    nw: float


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive(value: float, name: str) -> float:
    """Return a validated positive finite real.

    Args:
        value: Number to check.
        name: Argument name for the message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is not positive.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    out = require_finite_real(value, name=name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


@_equation("EQ-MEAS-SIG-018")
def _tapers_for(
    n: int, nw: float, n_tapers: int | None, tapers: SlepianTapers | None
) -> SlepianTapers:
    """Return the tapers of a record, computed or supplied.

    Args:
        n: Record length.
        nw: Time-half-bandwidth product used when computing.
        n_tapers: Number of tapers used when computing.
        tapers: Optional precomputed tapers of length ``n``.

    Returns:
        The :class:`SlepianTapers`.

    Raises:
        ValueError: If the supplied tapers have another length.

    References:
        [EQ-MEAS-SIG-018].

    """
    if tapers is None:
        return slepian_tapers(n, nw, n_tapers)
    if tapers.length != n:
        raise ValueError("tapers must have the length of the record")
    return tapers


@_equation("EQ-MEAS-SIG-019")
def _detrended(x: Sequence[float], detrend: str) -> list[float]:
    """Return the record as floats, with the mean removed on request.

    Args:
        x: Real samples.
        detrend: ``"mean"`` or ``"none"``.

    Returns:
        The samples.

    Raises:
        ValueError: If the option is invalid.

    References:
        [EQ-MEAS-SIG-019].

    """
    if detrend not in ("none", "mean"):
        raise ValueError("detrend must be 'none' or 'mean'")
    data = [require_finite_real(v, name="x") for v in x]
    if detrend == "mean" and data:
        mean = math.fsum(data) / len(data)
        data = [v - mean for v in data]
    return data


@_equation("EQ-MEAS-SIG-100")
@_scientific_method(
    "uncertis.harmonic_f_pvalue", operation="stats.inference.f_test_p_value"
)
def harmonic_f_pvalue(f_statistic: float, n_tapers: int) -> float:
    """Return the upper tail of ``F(2, 2K - 2)`` in closed form.

    ``P(F >= f) = (1 + f / (K - 1))^-(K - 1)``, because the numerator has
    two degrees of freedom.

    Args:
        f_statistic: Statistic, non-negative (``inf`` gives zero).
        n_tapers: Number of tapers ``K >= 2``.

    Returns:
        The tail probability.

    Raises:
        ValueError: If ``K < 2`` or the statistic is negative or not a number.

    Equation:
        [EQ-MEAS-SIG-100].

    References:
        [EQ-MEAS-SIG-100].

    """
    k = int(n_tapers)
    if k < 2:
        raise ValueError("n_tapers must be at least 2")
    f = float(f_statistic)
    if math.isnan(f) or f < 0.0:
        raise ValueError("f_statistic must be non-negative")
    if math.isinf(f):
        return 0.0
    return math.exp(-(k - 1) * math.log1p(f / (k - 1)))


@_equation("EQ-MEAS-SIG-100")
@_scientific_method(
    "uncertis.harmonic_f_critical", operation="stats.inference.critical_value"
)
def harmonic_f_critical(n_tapers: int, level: float) -> float:
    """Return the ``F`` value whose upper tail equals ``level``.

    Inverts :func:`harmonic_f_pvalue`: ``f = (K - 1)(level^(-1/(K-1)) - 1)``.

    Args:
        n_tapers: Number of tapers ``K >= 2``.
        level: Tail probability strictly inside ``(0, 1)``.

    Returns:
        The critical value.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-MEAS-SIG-100].

    References:
        [EQ-MEAS-SIG-100].

    """
    k = int(n_tapers)
    if k < 2:
        raise ValueError("n_tapers must be at least 2")
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between zero and one")
    return (k - 1) * math.expm1(-math.log(p) / (k - 1))


@_equation("EQ-MEAS-SIG-100")
def _eigencoefficients(
    data: Sequence[float],
    tapers: SlepianTapers,
    bins: Sequence[int] | None,
    freqs: Sequence[float] | None,
) -> list[list[complex]]:
    """Return ``y_k(f)`` indexed ``[k][frequency]``.

    Args:
        data: The record.
        tapers: The tapers.
        bins: DFT bin indices (``f = i / N``), used when ``freqs`` is None.
        freqs: Frequencies in cycles per sample; the direct sum is used.

    Returns:
        The eigencoefficients.

    References:
        [EQ-MEAS-SIG-100].

    """
    n = len(data)
    out: list[list[complex]] = []
    for taper in tapers.tapers:
        weighted = [a * b for a, b in zip(data, taper, strict=True)]
        if freqs is None:
            assert bins is not None
            spec = dft(weighted)
            out.append([complex(spec[i]) for i in bins])
        else:
            row = []
            for f in freqs:
                step = cmath.exp(-2j * math.pi * f)
                phase = 1.0 + 0.0j
                acc = 0.0 + 0.0j
                for k in range(n):
                    if k % 64 == 0:
                        phase = cmath.exp(-2j * math.pi * f * k)
                    acc += weighted[k] * phase
                    phase *= step
                row.append(acc)
            out.append(row)
    return out


@_equation("EQ-MEAS-SIG-100")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.harmonic_f_test", operation="measurement.signal.harmonic_line_detection"
)
def harmonic_f_test(
    x: Sequence[float],
    fs: float = 1.0,
    *,
    nw: float = 4.0,
    n_tapers: int | None = None,
    frequencies: Sequence[float] | None = None,
    detrend: str = "mean",
    tapers: SlepianTapers | None = None,
) -> HarmonicFTest:
    """Return the harmonic F-test of a record at given frequencies.

    The eigencoefficients ``y_k(f)`` of the Slepian tapers are regressed on
    the taper sums ``U_k``; the statistic, the amplitude and the phase are
    those of [EQ-MEAS-SIG-100]. With no frequencies given the interior DFT
    bins ``1 .. (N - 1) // 2`` are tested (the zero and Nyquist bins are
    excluded because the eigencoefficients are real there and the model of
    a complex line does not apply). The test is classical (Thomson 1982,
    not read) and the null law is approximate for real records.

    Args:
        x: Real samples.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.
        n_tapers: Number of tapers (default ``floor(2 NW) - 1``, at least 2).
        frequencies: Frequencies in hertz, strictly between 0 and ``fs/2``;
            the DFT interior bins when omitted.
        detrend: ``"mean"`` or ``"none"``.
        tapers: Precomputed tapers of the record length.

    Returns:
        The :class:`HarmonicFTest`.

    Raises:
        ValueError: If an option is invalid, fewer than two tapers are used,
            a frequency is outside ``(0, fs/2)`` or the record is too short.

    Equation:
        [EQ-MEAS-SIG-100].

    References:
        [EQ-MEAS-SIG-100], [REF-THOMSON-1982].

    """
    rate = _positive(fs, "fs")
    data = _detrended(x, detrend)
    n = len(data)
    basis = _tapers_for(n, nw, n_tapers, tapers)
    k_count = len(basis.tapers)
    if k_count < 2:
        raise ValueError("at least two tapers are required")
    if frequencies is None:
        bins = list(range(1, (n - 1) // 2 + 1))
        freqs_hz = tuple(i * rate / n for i in bins)
        coeffs = _eigencoefficients(data, basis, bins, None)
    else:
        freqs_hz = tuple(
            require_finite_real(f, name="frequencies") for f in frequencies
        )
        for f in freqs_hz:
            if not 0.0 < f < 0.5 * rate:
                raise ValueError("frequencies must lie strictly between 0 and fs / 2")
        coeffs = _eigencoefficients(data, basis, None, [f / rate for f in freqs_hz])
    sums = tuple(math.fsum(t) for t in basis.tapers)
    usq = math.fsum(u * u for u in sums)
    stat: list[float] = []
    pval: list[float] = []
    mus: list[complex] = []
    amp: list[float] = []
    pha: list[float] = []
    noise: list[float] = []
    for col in range(len(freqs_hz)):
        y = [coeffs[k][col] for k in range(k_count)]
        mu = sum(u * v for u, v in zip(sums, y, strict=True)) / usq
        ssr = math.fsum(abs(v - mu * u) ** 2 for u, v in zip(sums, y, strict=True))
        # The direct residual sum keeps its relative accuracy when the line
        # dominates; it equals ``sum |y|^2 - |mu|^2 sum U^2`` (Pythagoras).
        f_val = math.inf if ssr <= 0.0 else (k_count - 1) * abs(mu) ** 2 * usq / ssr
        stat.append(f_val)
        pval.append(harmonic_f_pvalue(f_val, k_count))
        mus.append(mu)
        amp.append(2.0 * abs(mu))
        pha.append(cmath.phase(mu))
        noise.append(ssr / (k_count - 1))
    return HarmonicFTest(
        freqs_hz,
        tuple(stat),
        tuple(pval),
        tuple(mus),
        tuple(amp),
        tuple(pha),
        tuple(noise),
        sums,
        k_count,
        (2, 2 * k_count - 2),
        rate,
        basis.nw,
    )


@_equation("EQ-MEAS-SIG-101")
@_scientific_method(
    "uncertis.harmonic_noncentrality", operation="measurement.signal.line_noncentrality"
)
def harmonic_noncentrality(
    amplitude: float, taper_sums: Sequence[float], noise_level: float
) -> float:
    """Return ``delta = 2 |mu|^2 sum_k U_k^2 / S`` for a real sinusoid.

    With ``|mu| = a / 2`` this is ``a^2 sum_k U_k^2 / (2 S)``.

    Args:
        amplitude: Amplitude ``a`` of the sinusoid.
        taper_sums: The taper sums ``U_k``.
        noise_level: Two-sided noise spectrum per sample at the frequency,
            ``S > 0``.

    Returns:
        The noncentrality parameter.

    Raises:
        ValueError: If the noise level is not positive.

    Equation:
        [EQ-MEAS-SIG-101].

    References:
        [EQ-MEAS-SIG-101].

    """
    a = require_finite_real(amplitude, name="amplitude")
    s = _positive(noise_level, "noise_level")
    usq = math.fsum(require_finite_real(u, name="taper_sums") ** 2 for u in taper_sums)
    return a * a * usq / (2.0 * s)


@_equation("EQ-MEAS-SIG-101")
@_scientific_method("uncertis.harmonic_f_power", operation="stats.inference.test_power")
def harmonic_f_power(n_tapers: int, noncentrality: float, level: float) -> float:
    """Return ``P(F' > c)`` for the noncentral ``F'(2, 2K - 2; delta)``.

    ``c`` is the critical value of :func:`harmonic_f_critical` at ``level``.
    ``F' = (K - 1) A / B`` with ``A`` a gamma variable of shape ``1 + J``,
    ``J`` Poisson with mean ``delta / 2``, and ``B`` an independent gamma
    variable of shape ``K - 1``, so ``P(F' > c) = sum_j Pois(j; delta/2)
    P(Beta(K - 1, 1 + j) < x)`` with ``x = 1 / (1 + c / (K - 1)) = level^(1/
    (K-1))`` and, for integer shapes, ``P(Beta(a, b) < x) = P(Bin(a + b - 1,
    x) >= a)``.

    Args:
        n_tapers: Number of tapers ``K >= 2``.
        noncentrality: ``delta >= 0``.
        level: Size of the test, inside ``(0, 1)``.

    Returns:
        The power (the size when ``delta = 0``).

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-MEAS-SIG-101].

    References:
        [EQ-MEAS-SIG-101].

    """
    k = int(n_tapers)
    if k < 2:
        raise ValueError("n_tapers must be at least 2")
    delta = require_finite_real(noncentrality, name="noncentrality")
    if delta < 0.0:
        raise ValueError("noncentrality must be non-negative")
    alpha = require_finite_real(level, name="level")
    if not 0.0 < alpha < 1.0:
        raise ValueError("level must lie strictly between zero and one")
    x = math.exp(math.log(alpha) / (k - 1))
    lx = math.log(x)
    l1x = math.log1p(-x)
    a = k - 1
    mean = 0.5 * delta
    j_max = int(mean + 12.0 * math.sqrt(mean) + 60.0)
    total = 0.0
    for j in range(j_max + 1):
        if mean == 0.0:
            log_w = 0.0 if j == 0 else -math.inf
        else:
            log_w = -mean + j * math.log(mean) - math.lgamma(j + 1)
        if log_w == -math.inf:
            continue
        n = k + j - 1
        tail = math.fsum(
            math.exp(
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                + i * lx
                + (n - i) * l1x
            )
            for i in range(a, n + 1)
        )
        total += math.exp(log_w) * tail
    return min(1.0, total)


@_equation("EQ-MEAS-SIG-102")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.jackknife_log_estimate",
    operation="measurement.signal.log_spectral_jackknife",
)
def jackknife_log_estimate(
    eigenspectra: Sequence[float], weights: Sequence[float] | None = None
) -> JackknifeEstimate:
    """Return the delete-one-taper jackknife of ``ln sum_k w_k y_k``.

    Args:
        eigenspectra: The ``K >= 2`` non-negative values ``y_k`` at one
            frequency.
        weights: Non-negative weights (normalized internally); equal when
            omitted.

    Returns:
        The :class:`JackknifeEstimate`.

    Raises:
        ValueError: If fewer than two values are given, a value or weight is
            negative, the weights do not sum to a positive number, or an
            estimate (the full one or a delete-one one) is zero.

    Equation:
        [EQ-MEAS-SIG-102].

    References:
        [EQ-MEAS-SIG-102], [REF-THOMSON-1982].

    """
    y = [require_finite_real(v, name="eigenspectra") for v in eigenspectra]
    k = len(y)
    if k < 2:
        raise ValueError("at least two eigenspectra are required")
    if any(v < 0.0 for v in y):
        raise ValueError("eigenspectra must be non-negative")
    if weights is None:
        w = [1.0] * k
    else:
        w = [require_finite_real(v, name="weights") for v in weights]
        if len(w) != k:
            raise ValueError("weights must have one entry per eigenspectrum")
        if any(v < 0.0 for v in w):
            raise ValueError("weights must be non-negative")
    wsum = math.fsum(w)
    if not wsum > 0.0:
        raise ValueError("weights must have a positive sum")
    full = math.fsum(a * b for a, b in zip(w, y, strict=True)) / wsum
    if not full > 0.0:
        raise ValueError("the estimate is zero")
    deleted: list[float] = []
    for j in range(k):
        den = wsum - w[j]
        num = math.fsum(w[i] * y[i] for i in range(k) if i != j)
        if not den > 0.0 or not num > 0.0:
            raise ValueError("a delete-one estimate is zero")
        deleted.append(num / den)
    logs = [math.log(v) for v in deleted]
    mean_log = math.fsum(logs) / k
    log_full = math.log(full)
    log_j = k * log_full - (k - 1) * mean_log
    var_j = (k - 1) / k * math.fsum((v - mean_log) ** 2 for v in logs)
    return JackknifeEstimate(full, log_full, tuple(deleted), log_j, var_j, k - 1)


@_equation("EQ-MEAS-SIG-019")
@_equation("EQ-MEAS-SIG-102")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.jackknife_multitaper_psd",
    operation="measurement.signal.spectral_density_interval",
)
def jackknife_multitaper_psd(
    x: Sequence[float],
    fs: float,
    *,
    nw: float = 4.0,
    n_tapers: int | None = None,
    weights: str = "equal",
    level: float = 0.95,
    detrend: str = "mean",
    tapers: SlepianTapers | None = None,
) -> JackknifeSpectrum:
    """Return the multitaper density with delete-one-taper jackknife limits.

    At every bin ``0 .. N // 2`` the eigenspectra ``y_k = |y_k(f)|^2`` of
    :func:`harmonic_f_test`'s coefficients are combined as in
    :func:`uncertis.measurement.slepian_multitaper_psd` (one-sided density,
    interior bins doubled) and :func:`jackknife_log_estimate` gives the
    bias-corrected log estimate and its variance; the interval is
    ``exp(l_J +- t sqrt(Var_J))`` with the Student-t quantile of ``K - 1``
    degrees of freedom. The zero and Nyquist bins use the same formula,
    although the eigencoefficients are real there.

    Args:
        x: Real samples.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.
        n_tapers: Number of tapers (default ``floor(2 NW) - 1``, at least 2).
        weights: ``"equal"`` or ``"eigenvalue"``.
        level: Two-sided coverage level inside ``(0, 1)``.
        detrend: ``"mean"`` or ``"none"``.
        tapers: Precomputed tapers of the record length.

    Returns:
        The :class:`JackknifeSpectrum`.

    Raises:
        ValueError: If an option is invalid, fewer than two tapers are used
            or an estimate at some bin is exactly zero.

    Equation:
        [EQ-MEAS-SIG-102].

    References:
        [EQ-MEAS-SIG-102], [EQ-MEAS-SIG-019], [REF-THOMSON-1982].

    """
    rate = _positive(fs, "fs")
    if weights not in ("equal", "eigenvalue"):
        raise ValueError("weights must be 'equal' or 'eigenvalue'")
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between zero and one")
    data = _detrended(x, detrend)
    n = len(data)
    basis = _tapers_for(n, nw, n_tapers, tapers)
    k_count = len(basis.tapers)
    if k_count < 2:
        raise ValueError("at least two tapers are required")
    raw = [1.0] * k_count if weights == "equal" else list(basis.eigenvalues)
    total = math.fsum(raw)
    if not total > 0.0:
        raise ValueError("taper weights must have a positive sum")
    wts = tuple(r / total for r in raw)
    n_bins = n // 2 + 1
    coeffs = _eigencoefficients(data, basis, list(range(n_bins)), None)
    quant = student_t_quantile(0.5 * (1.0 + p), k_count - 1)
    last_interior = (n - 1) // 2
    dens: list[float] = []
    jdens: list[float] = []
    lows: list[float] = []
    ups: list[float] = []
    lvar: list[float] = []
    for i in range(n_bins):
        scale = (2.0 if 1 <= i <= last_interior else 1.0) / rate
        est = jackknife_log_estimate(
            [abs(coeffs[k][i]) ** 2 for k in range(k_count)], wts
        )
        half = quant * math.sqrt(est.log_variance)
        dens.append(est.estimate * scale)
        jdens.append(math.exp(est.log_jackknife) * scale)
        lows.append(math.exp(est.log_jackknife - half) * scale)
        ups.append(math.exp(est.log_jackknife + half) * scale)
        lvar.append(est.log_variance)
    return JackknifeSpectrum(
        tuple(i * rate / n for i in range(n_bins)),
        tuple(dens),
        tuple(jdens),
        tuple(lows),
        tuple(ups),
        tuple(lvar),
        p,
        k_count - 1,
        wts,
        k_count,
        rate,
        basis.nw,
    )
