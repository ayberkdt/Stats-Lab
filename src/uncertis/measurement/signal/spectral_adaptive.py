"""Thomson adaptive weighting of the multitaper spectral estimate.

The Slepian multitaper density of :mod:`uncertis.measurement.signal.multitaper`
averages the ``K`` eigenspectra ``y_k(f) = |sum_n v_k(n) x_n e^(-2 pi i f n)|^2``
with fixed weights (equal or proportional to the concentration eigenvalue
``lambda_k``). The higher tapers leak more, so at a frequency where the
spectrum is far below the level of the rest of the record their eigenspectra
are biased upward by the out-of-band power ``(1 - lambda_k) sigma^2``. The
adaptive form lets the weights depend on the frequency and on the current
estimate ``S`` of the spectrum there:

``d_k(f)^2 = lambda_k S^2 / (lambda_k S + (1 - lambda_k) sigma^2)^2`` and
``S = sum_k d_k^2 y_k / sum_k d_k^2``,

iterated from a start value to a fixed point, with the effective degrees of
freedom ``nu = 2 (sum d_k^2)^2 / sum d_k^4`` [EQ-MEAS-SIG-090],
[EQ-MEAS-SIG-091]. ``sigma^2`` is the variance of the process (the total
power), which is where the broadband bias of an eigenspectrum comes from.

Status of the formulas. The weights and the iteration are the classical
adaptive weighting of Thomson (1982). That paper was not read for this module
(its bibliography entry records that only the abstract was consulted), so the
two formulas are stated here as the classical form and checked by
independent routes in the tests rather than attributed to a page. Two
properties are exact and are tested: for a white spectrum ``S = sigma^2`` the
weights are ``d_k^2 = lambda_k``, so the converged estimate is the
eigenvalue-weighted average, and for ``lambda_k = 1`` they are equal. The
estimate is a weighted average of the eigenspectra and so is biased by the
non-linearity of the data-dependent weights; the bias and variance on known
AR(1) and AR(2) spectra are measured, not derived (population form, using the
exact expectation of an eigenspectrum of a stationary process
[EQ-MEAS-SIG-092], and seeded simulation).

Units. The estimate is returned both per sample (``S`` with ``E y = sigma^2``
for white noise) and as the one-sided density of the multitaper module,
``2 S / fs`` at interior bins and ``S / fs`` at the zero and Nyquist bins.

Complexity: ``O(K)`` per iteration per bin, so ``O(K B I)`` for ``B`` bins
and ``I`` iterations, on top of the ``K`` tapered transforms. No performance
claim is made.

References:
    [EQ-MEAS-SIG-019], [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091],
    [EQ-MEAS-SIG-092], [REF-THOMSON-1982], [REF-PERCIVAL-WALDEN-1993].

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
from uncertis.core._checks import integer_at_least, known_number
from uncertis.measurement.signal.multitaper import SlepianTapers, slepian_tapers
from uncertis.measurement.signal.signal import dft
from uncertis.numerics.linalg import lu_solve

__all__ = [
    "AdaptiveBin",
    "AdaptiveSpectrum",
    "adaptive_combine",
    "adaptive_multitaper_psd",
    "adaptive_weight_squares",
    "ar_autocovariance",
    "ar_spectrum",
    "eigenspectrum_expectation",
]

_TINY = 1e-300


@dataclass(frozen=True)
class AdaptiveBin:
    """The adaptive estimate at one frequency.

    Attributes:
        estimate: Fixed-point estimate ``S`` per sample.
        weights: Normalized squared weights ``d_k^2 / sum d_j^2`` (sum one).
        dof: Effective degrees of freedom ``2 (sum d^2)^2 / sum d^4``.
        iterations: Iterations used.
        converged: Whether the relative change fell below the tolerance.

    References:
        [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091].

    """

    estimate: float
    weights: tuple[float, ...]
    dof: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class AdaptiveSpectrum:
    """Adaptive multitaper one-sided density of one record.

    Attributes:
        frequencies: Bin frequencies ``k fs / N``, hertz.
        density: One-sided density, quantity squared per hertz.
        per_sample: The estimate ``S`` per sample at every bin.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.
        n_tapers: Number of tapers.
        variance: The ``sigma^2`` of the weights.
        eigenvalues: Concentration eigenvalues of the tapers.
        eigenspectra: ``y_k`` per sample, indexed ``[k][bin]``.
        weights: Normalized squared weights, indexed ``[k][bin]``.
        dof: Effective degrees of freedom per bin (halved at the zero and
            Nyquist bins, where the transform of a real record is real).
        iterations: Iterations per bin.
        converged: Whether every bin converged.

    References:
        [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091].

    """

    frequencies: tuple[float, ...]
    density: tuple[float, ...]
    per_sample: tuple[float, ...]
    fs: float
    nw: float
    n_tapers: int
    variance: float
    eigenvalues: tuple[float, ...]
    eigenspectra: tuple[tuple[float, ...], ...]
    weights: tuple[tuple[float, ...], ...]
    dof: tuple[float, ...]
    iterations: tuple[int, ...]
    converged: bool


@_equation("EQ-MEAS-SIG-090")
def _check_eigenvalues(eigenvalues: Sequence[float]) -> tuple[float, ...]:
    """Return validated concentration eigenvalues.

    Args:
        eigenvalues: Values in ``(0, 1]``, at least one.

    Returns:
        The values as a tuple of floats.

    Raises:
        ValueError: If there is none or one is outside ``(0, 1]``.

    References:
        [EQ-MEAS-SIG-090]. No mathematical equation is evaluated.

    """
    lam = tuple(require_finite_real(v, name="eigenvalues") for v in eigenvalues)
    if not lam:
        raise ValueError("eigenvalues must not be empty")
    if any(not 0.0 < v <= 1.0 for v in lam):
        raise ValueError("eigenvalues must lie in (0, 1]")
    return lam


@_equation("EQ-MEAS-SIG-090")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.adaptive_weight_squares",
    operation="measurement.signal.adaptive_spectral_weights",
)
def adaptive_weight_squares(
    eigenvalues: Sequence[float], level: float, variance: float
) -> tuple[float, ...]:
    """Return the squared adaptive weights ``d_k^2`` at a spectral level.

    ``d_k^2 = lambda_k S^2 / (lambda_k S + (1 - lambda_k) sigma^2)^2``. For
    ``S = sigma^2`` this is ``lambda_k`` exactly; for all ``lambda_k = 1`` it
    is one.

    Args:
        eigenvalues: Concentration eigenvalues in ``(0, 1]``.
        level: Spectral level ``S >= 0`` per sample.
        variance: Process variance ``sigma^2 >= 0``.

    Returns:
        ``d_k^2`` per taper (all zero when both ``S`` and ``sigma^2`` are
        zero, in which case the caller must choose its own fallback).

    Raises:
        ValueError: If an eigenvalue is outside ``(0, 1]`` or a level is
            negative.

    Equation:
        [EQ-MEAS-SIG-090].

    References:
        [EQ-MEAS-SIG-090], [REF-THOMSON-1982].

    """
    lam = _check_eigenvalues(eigenvalues)
    s = require_finite_real(level, name="level")
    v = require_finite_real(variance, name="variance")
    if s < 0.0 or v < 0.0:
        raise ValueError("level and variance must be non-negative")
    out = []
    for lk in lam:
        den = lk * s + (1.0 - lk) * v
        out.append(0.0 if den <= 0.0 else lk * s * s / (den * den))
    return tuple(out)


@_equation("EQ-MEAS-SIG-090")
@_equation("EQ-MEAS-SIG-091")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.adaptive_combine",
    operation="measurement.signal.adaptive_multitaper_estimate",
)
def adaptive_combine(
    eigenspectra: Sequence[float],
    eigenvalues: Sequence[float],
    variance: float,
    *,
    tol: float = 1e-12,
    max_iter: int = 1000,
) -> AdaptiveBin:
    """Return the adaptive estimate at one frequency by fixed-point iteration.

    Starting from ``S = (y_0 + y_1) / 2`` (``y_0`` for one taper) the
    weights ``d_k^2`` of :func:`adaptive_weight_squares` and the average
    ``S = sum d_k^2 y_k / sum d_k^2`` are alternated until the relative
    change of ``S`` is at most ``tol``. A zero total weight (all
    eigenspectra zero with zero variance) falls back to the
    eigenvalue-weighted average.

    Args:
        eigenspectra: ``y_k >= 0`` per taper, same order as ``eigenvalues``.
        eigenvalues: Concentration eigenvalues in ``(0, 1]``.
        variance: Process variance ``sigma^2`` (per sample).
        tol: Relative convergence tolerance, positive.
        max_iter: Iteration limit, at least one.

    Returns:
        An :class:`AdaptiveBin`.

    Raises:
        ValueError: If the lengths differ, a value is invalid, ``tol`` is not
            positive or ``max_iter < 1``.

    Equation:
        [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091].

    References:
        [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091], [REF-THOMSON-1982].

    """
    lam = _check_eigenvalues(eigenvalues)
    y = tuple(require_finite_real(v, name="eigenspectra") for v in eigenspectra)
    if len(y) != len(lam):
        raise ValueError("eigenspectra and eigenvalues must have equal length")
    if any(v < 0.0 for v in y):
        raise ValueError("eigenspectra must be non-negative")
    eps = require_finite_real(tol, name="tol")
    if eps <= 0.0:
        raise ValueError("tol must be positive")
    if int(max_iter) < 1:
        raise ValueError("max_iter must be at least one")
    sig2 = require_finite_real(variance, name="variance")
    if sig2 < 0.0:
        raise ValueError("variance must be non-negative")
    level = 0.5 * (y[0] + y[1]) if len(y) > 1 else y[0]
    d2 = adaptive_weight_squares(lam, level, sig2)
    converged = False
    used = 0
    while used < int(max_iter):
        used += 1
        d2 = adaptive_weight_squares(lam, level, sig2)
        total = math.fsum(d2)
        if total <= _TINY:
            d2 = lam
            total = math.fsum(d2)
        new = math.fsum(w * v for w, v in zip(d2, y, strict=True)) / total
        done = abs(new - level) <= eps * max(abs(new), _TINY)
        level = new
        if done:
            converged = True
            break
    d2 = adaptive_weight_squares(lam, level, sig2)
    total = math.fsum(d2)
    if total <= _TINY:
        d2 = lam
        total = math.fsum(d2)
    weights = tuple(w / total for w in d2)
    dof = 2.0 / math.fsum(w * w for w in weights)
    return AdaptiveBin(level, weights, dof, used, converged)


@_equation("EQ-MEAS-SIG-090")
@_equation("EQ-MEAS-SIG-091")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.adaptive_multitaper_psd",
    operation="measurement.signal.power_spectral_density",
)
def adaptive_multitaper_psd(
    x: Sequence[float],
    fs: float,
    *,
    nw: float = 4.0,
    n_tapers: int | None = None,
    detrend: str = "mean",
    variance: float | None = None,
    tapers: SlepianTapers | None = None,
    tol: float = 1e-12,
    max_iter: int = 1000,
) -> AdaptiveSpectrum:
    """Return the Thomson adaptive multitaper density of one record.

    The eigenspectra are those of
    :func:`uncertis.measurement.slepian_multitaper_psd` (before weighting);
    each bin then gets the fixed point of :func:`adaptive_combine`.

    Args:
        x: Real samples.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.
        n_tapers: Number of tapers (default ``floor(2 NW) - 1``).
        detrend: ``"mean"`` or ``"none"``.
        variance: Process variance ``sigma^2`` per sample. By default the
            mean square of the (detrended) record.
        tapers: Precomputed tapers of the record length.
        tol: Relative convergence tolerance per bin.
        max_iter: Iteration limit per bin.

    Returns:
        An :class:`AdaptiveSpectrum`.

    Raises:
        ValueError: If an option is invalid, the supplied tapers have
            another length or the record has zero variance with no
            ``variance`` given.

    Equation:
        [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091].

    References:
        [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091], [REF-THOMSON-1982].

    """
    known_number(nw, "nw")
    if n_tapers is not None:
        integer_at_least(n_tapers, "n_tapers", 0)
    data = [require_finite_real(v, name="x") for v in x]
    rate = require_finite_real(fs, name="fs")
    if rate <= 0.0:
        raise ValueError("fs must be positive")
    if detrend not in ("none", "mean"):
        raise ValueError("detrend must be 'none' or 'mean'")
    n = len(data)
    if tapers is None:
        basis = slepian_tapers(n, nw, n_tapers)
    elif tapers.length != n:
        raise ValueError("tapers must have the length of the record")
    else:
        basis = tapers
    if detrend == "mean":
        mean = math.fsum(data) / n
        data = [v - mean for v in data]
    if variance is None:
        sig2 = math.fsum(v * v for v in data) / n
        if sig2 <= 0.0:
            raise ValueError("the record has zero variance; give variance")
    else:
        sig2 = require_finite_real(variance, name="variance")
        if sig2 < 0.0:
            raise ValueError("variance must be non-negative")
    n_bins = n // 2 + 1
    k_count = len(basis.tapers)
    ey: list[tuple[float, ...]] = []
    for taper in basis.tapers:
        spec = dft([a * b for a, b in zip(data, taper, strict=True)])
        ey.append(tuple(abs(spec[i]) ** 2 for i in range(n_bins)))
    last_interior = (n - 1) // 2
    per_sample = []
    weights: list[list[float]] = [[] for _ in range(k_count)]
    dofs = []
    iters = []
    ok = True
    for i in range(n_bins):
        bin_ = adaptive_combine(
            [ey[k][i] for k in range(k_count)],
            basis.eigenvalues,
            sig2,
            tol=tol,
            max_iter=max_iter,
        )
        per_sample.append(bin_.estimate)
        for k in range(k_count):
            weights[k].append(bin_.weights[k])
        interior = 1 <= i <= last_interior
        dofs.append(bin_.dof if interior else 0.5 * bin_.dof)
        iters.append(bin_.iterations)
        ok = ok and bin_.converged
    density = tuple(
        s / rate * (2.0 if 1 <= i <= last_interior else 1.0)
        for i, s in enumerate(per_sample)
    )
    return AdaptiveSpectrum(
        tuple(i * rate / n for i in range(n_bins)),
        density,
        tuple(per_sample),
        rate,
        basis.nw,
        k_count,
        sig2,
        basis.eigenvalues,
        tuple(ey),
        tuple(tuple(w) for w in weights),
        tuple(dofs),
        tuple(iters),
        ok,
    )


@_equation("EQ-MEAS-SIG-092")
@_scientific_method(
    "uncertis.ar_autocovariance",
    operation="measurement.signal.autoregressive_autocovariance",
)
def ar_autocovariance(
    coefficients: Sequence[float], noise_variance: float, max_lag: int
) -> tuple[float, ...]:
    """Return the autocovariances ``gamma(0..K)`` of a stationary AR process.

    ``x_t = sum_j phi_j x_(t-j) + e_t`` with ``Var e = s2``. The Yule-Walker
    equations ``gamma(k) - sum_j phi_j gamma(k - j) = s2 [k = 0]`` for
    ``k = 0 .. p`` are solved as a linear system in ``gamma(0..p)`` (with
    ``gamma(-k) = gamma(k)``) and the recursion ``gamma(k) = sum_j phi_j
    gamma(k - j)`` continues beyond ``p``. Stationarity is not checked; an
    invalid polynomial gives a singular or meaningless system.

    Args:
        coefficients: ``phi_1 .. phi_p`` (at least one).
        noise_variance: ``s2 > 0``.
        max_lag: Largest lag ``K >= 0``.

    Returns:
        ``gamma(0) .. gamma(K)``.

    Raises:
        ValueError: If the inputs are invalid or the system is singular.

    Equation:
        [EQ-MEAS-SIG-092].

    References:
        [EQ-MEAS-SIG-092].

    """
    phi = [require_finite_real(v, name="coefficients") for v in coefficients]
    if not phi:
        raise ValueError("coefficients must not be empty")
    s2 = require_finite_real(noise_variance, name="noise_variance")
    if s2 <= 0.0:
        raise ValueError("noise_variance must be positive")
    if int(max_lag) < 0:
        raise ValueError("max_lag must be non-negative")
    p = len(phi)
    mat = [[0.0] * (p + 1) for _ in range(p + 1)]
    rhs = [0.0] * (p + 1)
    rhs[0] = s2
    for k in range(p + 1):
        mat[k][k] += 1.0
        for j in range(1, p + 1):
            mat[k][abs(k - j)] -= phi[j - 1]
    gamma = list(lu_solve(tuple(tuple(r) for r in mat), tuple(rhs)))
    for k in range(p + 1, int(max_lag) + 1):
        gamma.append(math.fsum(phi[j - 1] * gamma[k - j] for j in range(1, p + 1)))
    return tuple(gamma[: int(max_lag) + 1])


@_equation("EQ-MEAS-SIG-092")
@_scientific_method(
    "uncertis.ar_spectrum", operation="measurement.signal.autoregressive_spectrum"
)
def ar_spectrum(
    coefficients: Sequence[float], noise_variance: float, frequency: float
) -> float:
    """Return the two-sided spectrum ``s2 / |1 - sum phi_j e^(-2 pi i f j)|^2``.

    Args:
        coefficients: ``phi_1 .. phi_p``.
        noise_variance: ``s2 > 0``.
        frequency: ``f`` in cycles per sample.

    Returns:
        The spectrum per sample, whose integral over ``f`` in
        ``[-1/2, 1/2]`` is ``gamma(0)``.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-SIG-092].

    References:
        [EQ-MEAS-SIG-092].

    """
    phi = [require_finite_real(v, name="coefficients") for v in coefficients]
    s2 = require_finite_real(noise_variance, name="noise_variance")
    f = require_finite_real(frequency, name="frequency")
    if s2 <= 0.0:
        raise ValueError("noise_variance must be positive")
    z = 1.0 - sum(c * cmath.exp(-2j * math.pi * f * (j + 1)) for j, c in enumerate(phi))
    return s2 / abs(z) ** 2


@_equation("EQ-MEAS-SIG-092")
@_scientific_method(
    "uncertis.eigenspectrum_expectation",
    operation="measurement.signal.expected_eigenspectrum",
)
def eigenspectrum_expectation(
    autocovariance: Sequence[float], taper: Sequence[float], frequency: float
) -> float:
    """Return ``E y(f)`` of one eigenspectrum of a stationary process.

    ``E |sum_n v_n x_n e^(-2 pi i f n)|^2 = sum_(m,n) v_m v_n gamma(m - n)
    cos(2 pi f (m - n)) = a(0) gamma(0) + 2 sum_(h >= 1) a(h) gamma(h)
    cos(2 pi f h)`` with the taper autocorrelation ``a(h) = sum_n v_n
    v_(n+h)`` [EQ-MEAS-SIG-092].

    Args:
        autocovariance: ``gamma(0 .. N - 1)`` at least ``N`` values.
        taper: The taper ``v`` of length ``N``.
        frequency: ``f`` in cycles per sample.

    Returns:
        The expectation per sample.

    Raises:
        ValueError: If the autocovariance is shorter than the taper.

    Equation:
        [EQ-MEAS-SIG-092].

    References:
        [EQ-MEAS-SIG-092].

    """
    v = [require_finite_real(a, name="taper") for a in taper]
    g = [require_finite_real(a, name="autocovariance") for a in autocovariance]
    n = len(v)
    if len(g) < n:
        raise ValueError("autocovariance must have at least len(taper) values")
    f = require_finite_real(frequency, name="frequency")
    total = math.fsum(a * a for a in v) * g[0]
    for h in range(1, n):
        a_h = math.fsum(v[i] * v[i + h] for i in range(n - h))
        total += 2.0 * a_h * g[h] * math.cos(2.0 * math.pi * f * h)
    return total
