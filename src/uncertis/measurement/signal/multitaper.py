"""Slepian multitaper spectra and moment-matched intervals of stability deviations.

Two extensions of :mod:`uncertis.measurement.signal.spectral` for work package 10:

- the discrete prolate spheroidal (Slepian) tapers, computed as eigenvectors
  of the symmetric tridiagonal matrix that commutes with the band-limiting
  matrix (Percival and Walden), together with their concentration
  eigenvalues, and the multitaper power spectral density built from them
  [EQ-MEAS-SIG-018], [EQ-MEAS-SIG-019];
- confidence intervals of the modified Allan, Hadamard and total deviations
  from a chi-square law whose degrees of freedom are matched to the first two
  moments of the variance estimate, which is an exact quadratic form of the
  data [EQ-MEAS-SIG-020].

The moment-matched degrees of freedom here are derived from the estimator
itself for a stated noise covariance (white frequency noise by default) and
are not SP 1065 values. The SP 1065 formulae that can be implemented exactly
(total and modified total variance, overlapping Allan) are in
:mod:`uncertis.measurement.signal.allan_edf` as a separate option; Greenhall's
algorithm is in :mod:`uncertis.measurement.signal.greenhall_edf`.
Thomson's adaptive weighting of the tapers is in
:mod:`uncertis.measurement.signal.spectral_adaptive`.

Conventions. ``NW`` is the time-half-bandwidth product, ``W = NW / N``
the half bandwidth in cycles per sample, so the resolution bandwidth is
``2 W fs`` hertz. Tapers have unit energy; a taper of even index is
symmetric and of odd index antisymmetric about the record centre. Spectral
densities are one-sided, in quantity squared per hertz.

Complexity. The ``K`` tapers cost ``O(K N)`` for the bisection and inverse
iteration plus ``O(K N^2)`` for the concentration eigenvalues. The interval
degrees of freedom build the quadratic form of the estimator with
``O(n^2)`` evaluations of the estimator (``n`` data) and, for a covariance
other than the identity, an ``O(n^3)`` product. All code is pure Python and
no performance claim is made.

References:
    [EQ-MEAS-SIG-018], [EQ-MEAS-SIG-019], [EQ-MEAS-SIG-020],
    [REF-PERCIVAL-WALDEN-1993], [REF-THOMSON-1982], [REF-RILEY-2008],
    [REF-SATTERTHWAITE-1946].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.signal.signal import dft, stability_estimate
from uncertis.measurement.signal.spectral import allan_confidence_interval

__all__ = [
    "DeviationInterval",
    "SlepianSpectrum",
    "SlepianTapers",
    "deviation_edf",
    "deviation_interval",
    "slepian_concentration",
    "slepian_multitaper_psd",
    "slepian_tapers",
]

_EPS = 2.220446049250313e-16
_DEVIATION_ESTIMATORS = ("avar", "oavar", "mvar", "hvar", "ohvar", "totvar")
_MAX_QUADRATIC_N = 250


@_equation("EQ-MEAS-SIG-018")
def _positive(value: float, name: str) -> float:
    """Return a positive finite float.

    Args:
        value: Candidate value.
        name: Argument name for diagnostics.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not finite and positive.

    References:
        [EQ-MEAS-SIG-018]. No mathematical equation is evaluated.

    """
    out = require_finite_real(value, name=name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


# ------------------------------------------------------- Slepian tapers


@dataclass(frozen=True)
class SlepianTapers:
    """Discrete prolate spheroidal sequences of one length and bandwidth.

    Attributes:
        length: Number of samples ``N``.
        nw: Time-half-bandwidth product ``NW``.
        half_bandwidth: ``W = NW / N``, cycles per sample.
        tapers: ``K`` unit-energy tapers, index ``k = 0 .. K - 1`` in order
            of decreasing concentration. The sign is fixed so that an even
            taper has a positive sum and an odd taper has a positive
            first moment about the centre.
        eigenvalues: Concentration eigenvalues
            ``lambda_k = int_(-W)^W |V_k(f)|^2 df`` of the band-limiting
            matrix, evaluated from the definition for each taper.
        tridiagonal_eigenvalues: The eigenvalues of the tridiagonal matrix
            that the tapers solve, in the same order.
        max_residual: Largest absolute entry of
            ``T v_k - theta_k v_k`` over the tapers, a convergence check.

    References:
        [EQ-MEAS-SIG-018].

    """

    length: int
    nw: float
    half_bandwidth: float
    tapers: tuple[tuple[float, ...], ...]
    eigenvalues: tuple[float, ...]
    tridiagonal_eigenvalues: tuple[float, ...]
    max_residual: float


@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
def _sturm_count(diag: Sequence[float], off_sq: Sequence[float], x: float) -> int:
    """Count the eigenvalues of a symmetric tridiagonal matrix below ``x``.

    The signs of the pivots of ``T - x I`` in an LDL' factorization give the
    inertia (Sylvester); a vanishing pivot is replaced by a tiny number.

    Args:
        diag: Diagonal entries.
        off_sq: Squared off-diagonal entries, ``off_sq[i]`` coupling rows
            ``i - 1`` and ``i`` (``off_sq[0]`` is unused).
        x: Shift.

    Returns:
        The number of eigenvalues strictly below ``x``.

    References:
        [REF-PERCIVAL-WALDEN-1993]. No mathematical equation is evaluated.

    """
    count = 0
    q = diag[0] - x
    if q < 0.0:
        count += 1
    for i in range(1, len(diag)):
        if q == 0.0:
            q = 1e-300
        q = diag[i] - x - off_sq[i] / q
        if q < 0.0:
            count += 1
    return count


@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
def _kth_smallest(
    diag: Sequence[float], off_sq: Sequence[float], j: int, lo: float, hi: float
) -> float:
    """Return the ``j``-th smallest eigenvalue (1-based) by bisection.

    Args:
        diag: Diagonal entries.
        off_sq: Squared off-diagonal entries as in :func:`_sturm_count`.
        j: Rank of the eigenvalue, ``1 .. N``.
        lo: A lower bound of the spectrum.
        hi: An upper bound of the spectrum.

    Returns:
        The eigenvalue to a few units of rounding in the spectral norm.

    References:
        [REF-PERCIVAL-WALDEN-1993]. No mathematical equation is evaluated.

    """
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if _sturm_count(diag, off_sq, mid) >= j:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
def _solve_shifted(
    diag: Sequence[float],
    off: Sequence[float],
    shift: float,
    rhs: Sequence[float],
    floor: float,
) -> list[float]:
    """Solve ``(T - shift I) x = rhs`` for a symmetric tridiagonal ``T``.

    Gaussian elimination with partial pivoting that keeps the second
    superdiagonal created by row exchanges. A zero pivot is replaced by
    ``floor``, which is what inverse iteration needs near an eigenvalue.

    Args:
        diag: Diagonal of ``T``.
        off: Off-diagonal of ``T`` (``off[i]`` couples rows ``i`` and ``i + 1``).
        shift: Spectral shift.
        rhs: Right-hand side.
        floor: Replacement magnitude for an exactly zero pivot.

    Returns:
        The solution vector.

    References:
        [REF-PERCIVAL-WALDEN-1993]. No mathematical equation is evaluated.

    """
    n = len(diag)
    d = [v - shift for v in diag]
    dl = list(off)
    du = list(off)
    du2 = [0.0] * max(n - 2, 0)
    b = list(rhs)
    for i in range(n - 1):
        if abs(d[i]) >= abs(dl[i]):
            if d[i] == 0.0:
                d[i] = floor
            fact = dl[i] / d[i]
            d[i + 1] -= fact * du[i]
            b[i + 1] -= fact * b[i]
        else:
            fact = d[i] / dl[i]
            d[i] = dl[i]
            tmp = d[i + 1]
            d[i + 1] = du[i] - fact * tmp
            if i < n - 2:
                du2[i] = du[i + 1]
                du[i + 1] = -fact * du2[i]
            du[i] = tmp
            b[i], b[i + 1] = b[i + 1], b[i] - fact * b[i + 1]
    if d[n - 1] == 0.0:
        d[n - 1] = floor
    b[n - 1] /= d[n - 1]
    if n > 1:
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2]
    for i in range(n - 3, -1, -1):
        b[i] = (b[i] - du[i] * b[i + 1] - du2[i] * b[i + 2]) / d[i]
    return b


@_equation("EQ-MEAS-SIG-018")
@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.slepian_concentration",
    operation="measurement.signal.taper_energy_concentration",
)
def slepian_concentration(taper: Sequence[float], half_bandwidth: float) -> float:
    """Return the in-band energy fraction of a unit-energy taper.

    ``lambda = v' A v`` with ``A_(mn) = sin(2 pi W (m - n)) / (pi (m - n))``
    and ``A_nn = 2 W``, evaluated through the autocorrelation of the taper:
    ``lambda = 2 W r_0 + 2 sum_(t >= 1) r_t sin(2 pi W t) / (pi t)``. This is
    the fraction of the energy of the taper that lies in ``|f| <= W``.

    Args:
        taper: Taper values.
        half_bandwidth: ``W`` in cycles per sample, in ``(0, 1/2)``.

    Returns:
        The concentration, in ``[0, 1]`` for a unit-energy taper.

    Raises:
        ValueError: If the taper is empty or ``W`` is out of range.

    Equation:
        [EQ-MEAS-SIG-018].

    References:
        [EQ-MEAS-SIG-018], [REF-PERCIVAL-WALDEN-1993].

    """
    v = [require_finite_real(a, name="taper") for a in taper]
    w = require_finite_real(half_bandwidth, name="half_bandwidth")
    if not v or not 0.0 < w < 0.5:
        raise ValueError("taper must be non-empty and W in (0, 1/2)")
    n = len(v)
    total = 2.0 * w * math.fsum(a * a for a in v)
    for lag in range(1, n):
        r = math.fsum(v[i] * v[i + lag] for i in range(n - lag))
        total += 2.0 * r * math.sin(2.0 * math.pi * w * lag) / (math.pi * lag)
    return total


@_equation("EQ-MEAS-SIG-018")
@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.slepian_tapers", operation="measurement.signal.spectral_taper_design"
)
def slepian_tapers(length: int, nw: float, count: int | None = None) -> SlepianTapers:
    """Return the Slepian tapers as eigenvectors of the Percival-Walden matrix.

    With ``W = NW / N`` the symmetric tridiagonal matrix ``T`` has diagonal
    ``((N - 1 - 2 n) / 2)^2 cos(2 pi W)``, ``n = 0 .. N - 1``, and
    off-diagonal ``n (N - n) / 2`` between rows ``n - 1`` and ``n``. It
    commutes with the band-limiting matrix of :func:`slepian_concentration`
    and its eigenvalues have the same order, so the eigenvector of the
    ``k``-th largest eigenvalue is the ``k``-th taper. The largest ``K``
    eigenvalues are found by Sturm bisection and the eigenvectors by
    inverse iteration with deflation against the earlier tapers; no dense
    eigen solver is involved. The concentration eigenvalues are then
    computed from the definition.

    Args:
        length: Number of samples ``N``, at least 4.
        nw: Time-half-bandwidth product, with ``W = NW / N`` in ``(0, 1/4)``
            (the ordering argument needs ``cos(2 pi W) > 0``).
        count: Number of tapers ``K`` (default ``floor(2 NW) - 1``, the
            usual choice whose concentrations stay close to one), at most
            ``N``.

    Returns:
        The :class:`SlepianTapers`.

    Raises:
        ValueError: If an argument is out of range or the inverse iteration
            leaves a residual above ``1e-8`` of the matrix norm.

    Equation:
        [EQ-MEAS-SIG-018].

    References:
        [EQ-MEAS-SIG-018], [REF-PERCIVAL-WALDEN-1993].

    """
    n = int(length)
    product = _positive(nw, "nw")
    if n < 4:
        raise ValueError("length must be at least 4")
    w = product / n
    if not w < 0.25:
        raise ValueError("NW / N must be below 1/4")
    k_count = max(int(math.floor(2.0 * product)) - 1, 1) if count is None else count
    if not 1 <= k_count <= n:
        raise ValueError("count must be in [1, N]")
    cos_term = math.cos(2.0 * math.pi * w)
    diag = [((n - 1 - 2 * i) / 2.0) ** 2 * cos_term for i in range(n)]
    off = [(i + 1) * (n - 1 - i) / 2.0 for i in range(n - 1)]
    off_sq = [0.0] + [a * a for a in off]
    radius = max(
        abs(diag[i]) + (off[i] if i < n - 1 else 0.0) + (off[i - 1] if i > 0 else 0.0)
        for i in range(n)
    )
    floor = radius * _EPS
    vectors: list[list[float]] = []
    thetas: list[float] = []
    residual = 0.0
    for k in range(k_count):
        theta = _kth_smallest(diag, off_sq, n - k, -radius, radius)
        start = [math.sin(12.9898 * (i + 1) + 78.233 * (k + 1)) + 0.5 for i in range(n)]
        vec = start
        for _ in range(4):
            vec = _solve_shifted(diag, off, theta, vec, floor)
            for prev in vectors:
                proj = math.fsum(a * b for a, b in zip(vec, prev, strict=True))
                vec = [a - proj * b for a, b in zip(vec, prev, strict=True)]
            scale = math.sqrt(math.fsum(a * a for a in vec))
            vec = [a / scale for a in vec]
        tv = [
            diag[i] * vec[i]
            + (off[i] * vec[i + 1] if i < n - 1 else 0.0)
            + (off[i - 1] * vec[i - 1] if i > 0 else 0.0)
            for i in range(n)
        ]
        rayleigh = math.fsum(a * b for a, b in zip(vec, tv, strict=True))
        res = max(abs(a - rayleigh * b) for a, b in zip(tv, vec, strict=True))
        if res > 1e-8 * radius:
            raise ValueError("inverse iteration did not converge for a taper")
        if k % 2 == 0:
            sign = 1.0 if math.fsum(vec) >= 0.0 else -1.0
        else:
            moment = math.fsum((i - 0.5 * (n - 1)) * a for i, a in enumerate(vec))
            sign = 1.0 if moment >= 0.0 else -1.0
        vec = [sign * a for a in vec]
        vectors.append(vec)
        thetas.append(rayleigh)
        residual = max(residual, res)
    lambdas = tuple(slepian_concentration(v, w) for v in vectors)
    return SlepianTapers(
        n,
        product,
        w,
        tuple(tuple(v) for v in vectors),
        lambdas,
        tuple(thetas),
        residual,
    )


# ------------------------------------------------------ multitaper PSD


@dataclass(frozen=True)
class SlepianSpectrum:
    """Multitaper one-sided power spectral density with Slepian tapers.

    Attributes:
        frequencies: Bin frequencies ``k fs / N``, hertz.
        density: One-sided density, quantity squared per hertz.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.
        n_tapers: Number of tapers ``K``.
        weights: Normalized taper weights (sum one).
        eigenvalues: Concentration eigenvalues of the tapers used.
        resolution_hz: Resolution bandwidth ``2 W fs``, hertz.
        dof: Nominal degrees of freedom of an interior bin,
            ``2 (sum w)^2 / sum w^2``; the tapered spectra are only
            approximately independent, so this is a label and not a proven
            value, and it ignores the leakage of the weighted tapers.

    References:
        [EQ-MEAS-SIG-019].

    """

    frequencies: tuple[float, ...]
    density: tuple[float, ...]
    fs: float
    nw: float
    n_tapers: int
    weights: tuple[float, ...]
    eigenvalues: tuple[float, ...]
    resolution_hz: float
    dof: float


@_equation("EQ-MEAS-SIG-019")
@_source("REF-PERCIVAL-WALDEN-1993", where=None, relation="background")
@_source("REF-THOMSON-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.slepian_multitaper_psd", operation="measurement.signal.multitaper_psd"
)
def slepian_multitaper_psd(
    x: Sequence[float],
    fs: float,
    *,
    nw: float = 4.0,
    n_tapers: int | None = None,
    weights: str = "equal",
    detrend: str = "mean",
    tapers: SlepianTapers | None = None,
) -> SlepianSpectrum:
    """Return the Slepian multitaper PSD of one uniformly sampled record.

    ``S_k(f) = |sum_n v_k(n) x_n e^(-2 pi i f n)|^2 / fs`` per taper,
    combined as ``sum_k w_k S_k`` and doubled for the interior bins of the
    one-sided density. The tapers have unit energy, so for white noise of
    variance ``sigma^2`` the interior level is ``2 sigma^2 / fs`` for any
    weights that sum to one, which is the normalization of
    FX-10-PSD-WHITE.

    Args:
        x: Real samples.
        fs: Sampling frequency, hertz.
        nw: Time-half-bandwidth product.
        n_tapers: Number of tapers (default ``floor(2 NW) - 1``).
        weights: ``"equal"`` or ``"eigenvalue"`` (``w_k`` proportional to the
            concentration eigenvalue ``lambda_k``).
        detrend: ``"mean"`` (remove the sample mean) or ``"none"``.
        tapers: Precomputed :class:`SlepianTapers` of the record length, to
            avoid recomputing them for many records (``nw`` and
            ``n_tapers`` are then taken from it).

    Returns:
        The :class:`SlepianSpectrum`.

    Raises:
        ValueError: If an option is invalid, the record is too short or the
            supplied tapers have another length.

    Equation:
        [EQ-MEAS-SIG-019].

    References:
        [EQ-MEAS-SIG-019], [REF-PERCIVAL-WALDEN-1993], [REF-THOMSON-1982].

    """
    data = [require_finite_real(v, name="x") for v in x]
    rate = _positive(fs, "fs")
    if weights not in ("equal", "eigenvalue"):
        raise ValueError("weights must be 'equal' or 'eigenvalue'")
    if detrend not in ("none", "mean"):
        raise ValueError("detrend must be 'none' or 'mean'")
    n = len(data)
    if tapers is None:
        basis = slepian_tapers(n, nw, n_tapers)
    elif tapers.length != n:
        raise ValueError("tapers must have the length of the record")
    else:
        basis = tapers
    k_count = len(basis.tapers)
    if weights == "equal":
        raw = [1.0] * k_count
    else:
        raw = list(basis.eigenvalues)
    total = math.fsum(raw)
    if not total > 0.0:
        raise ValueError("taper weights must have a positive sum")
    wts = tuple(r / total for r in raw)
    if detrend == "mean":
        mean = sum(data) / n
        data = [v - mean for v in data]
    n_bins = n // 2 + 1
    acc = [0.0] * n_bins
    for weight, taper in zip(wts, basis.tapers, strict=True):
        spec = dft([a * b for a, b in zip(data, taper, strict=True)])
        for i in range(n_bins):
            acc[i] += weight * abs(spec[i]) ** 2
    last_interior = (n - 1) // 2
    density = tuple(
        a / rate * (2.0 if 1 <= i <= last_interior else 1.0) for i, a in enumerate(acc)
    )
    freqs = tuple(i * rate / n for i in range(n_bins))
    dof = 2.0 * math.fsum(wts) ** 2 / math.fsum(a * a for a in wts)
    return SlepianSpectrum(
        freqs,
        density,
        rate,
        basis.nw,
        k_count,
        wts,
        basis.eigenvalues,
        2.0 * basis.half_bandwidth * rate,
        dof,
    )


# --------------------------------- moment-matched deviation intervals


@_equation("EQ-MEAS-SIG-020")
def _quadratic_form(n: int, m: int, estimator: str) -> list[list[float]]:
    """Return the symmetric matrix ``Q`` with ``variance = y' Q y``.

    Every variance of :func:`uncertis.measurement.signal.signal.stability_estimate`
    is a quadratic form of the frequency data, so
    ``Q_ii = f(e_i)`` and ``Q_ij = (f(e_i + e_j) - f(e_i) - f(e_j)) / 2``
    (polarization), with ``tau0 = 1``.

    Args:
        n: Number of frequency values.
        m: Averaging factor.
        estimator: One of the names accepted by ``stability_estimate``.

    Returns:
        The dense ``n x n`` matrix.

    References:
        [EQ-MEAS-SIG-020]. No mathematical equation is evaluated beyond the
        polarization identity.

    """

    def value(vec: list[float]) -> float:
        """Return the variance estimate of one data vector.

        Args:
            vec: Fractional frequency values.

        Returns:
            The estimated variance with ``tau0 = 1``.

        References:
            [EQ-MEAS-SIG-020]. No mathematical equation is evaluated.

        """
        return stability_estimate(vec, 1.0, m, estimator).variance

    diag = []
    for i in range(n):
        unit = [0.0] * n
        unit[i] = 1.0
        diag.append(value(unit))
    q = [[0.0] * n for _ in range(n)]
    for i in range(n):
        q[i][i] = diag[i]
        for j in range(i + 1, n):
            pair = [0.0] * n
            pair[i] = 1.0
            pair[j] = 1.0
            q[i][j] = q[j][i] = 0.5 * (value(pair) - diag[i] - diag[j])
    return q


@_equation("EQ-MEAS-SIG-020")
@_source("REF-RILEY-2008", where=None, relation="background")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. The original match for the "
        "degrees-of-freedom approximation underlying the spectral estimate was "
        "not confirmed."
    ),
)
@_scientific_method(
    "uncertis.deviation_edf", operation="measurement.signal.variance_estimate_edf"
)
def deviation_edf(
    n: int,
    m: int,
    estimator: str,
    *,
    covariance: Sequence[Sequence[float]] | None = None,
) -> float:
    """Return the moment-matched degrees of freedom of a variance estimate.

    The estimate is ``V = y' Q y``. For Gaussian ``y`` with covariance
    ``S`` its mean is ``tr(Q S)`` and its variance ``2 tr((Q S)^2)``, so the
    chi-square law with the same two moments has
    ``edf = tr(Q S)^2 / tr((Q S)^2)``. With ``S`` the identity (white
    frequency noise, the default) this is the Satterthwaite matching for
    that noise type; it is not a value from NIST SP 1065 and not Greenhall's
    algorithm, and for another noise type it is only as good as the
    covariance supplied.

    Args:
        n: Number of frequency values.
        m: Averaging factor.
        estimator: One of ``avar``, ``oavar``, ``mvar``, ``hvar``,
            ``ohvar``, ``totvar``.
        covariance: Optional ``n x n`` covariance ``S`` of the frequency
            values (default the identity).

    Returns:
        The equivalent degrees of freedom.

    Raises:
        ValueError: If an argument is out of range, ``n`` exceeds 250, the
            covariance is not an ``n x n`` finite matrix, or the matched
            moments are not positive.

    Equation:
        [EQ-MEAS-SIG-020].

    References:
        [EQ-MEAS-SIG-020], [REF-SATTERTHWAITE-1946], [REF-RILEY-2008].

    """
    count = int(n)
    if estimator not in _DEVIATION_ESTIMATORS:
        raise ValueError(f"estimator must be one of {_DEVIATION_ESTIMATORS}")
    if not 2 <= count <= _MAX_QUADRATIC_N:
        raise ValueError(f"n must be in [2, {_MAX_QUADRATIC_N}]")
    q = _quadratic_form(count, m, estimator)
    if covariance is None:
        mean = math.fsum(q[i][i] for i in range(count))
        sq = math.fsum(q[i][j] ** 2 for i in range(count) for j in range(count))
    else:
        s = [
            [require_finite_real(v, name="covariance") for v in row]
            for row in covariance
        ]
        if len(s) != count or any(len(row) != count for row in s):
            raise ValueError("covariance must be n x n")
        prod = [
            [math.fsum(q[i][k] * s[k][j] for k in range(count)) for j in range(count)]
            for i in range(count)
        ]
        mean = math.fsum(prod[i][i] for i in range(count))
        sq = math.fsum(
            prod[i][j] * prod[j][i] for i in range(count) for j in range(count)
        )
    if not (mean > 0.0 and sq > 0.0):
        raise ValueError("the matched moments are not positive")
    return mean * mean / sq


@dataclass(frozen=True)
class DeviationInterval:
    """Chi-square interval of one deviation with moment-matched degrees of freedom.

    Attributes:
        estimator: The variance estimator name.
        m: Averaging factor.
        tau: Averaging time ``m tau0``.
        deviation: The estimated deviation.
        edf: Equivalent degrees of freedom used.
        edf_source: ``"moment-matched"`` when computed here, ``"supplied"``
            when the caller gave ``edf``.
        lower: Lower limit of the deviation.
        upper: Upper limit of the deviation.
        confidence: Double-sided coverage.
        noise_model: ``"white FM"`` for the identity covariance,
            ``"supplied covariance"`` otherwise, ``"unspecified"`` when the
            degrees of freedom were supplied.

    References:
        [EQ-MEAS-SIG-020].

    """

    estimator: str
    m: int
    tau: float
    deviation: float
    edf: float
    edf_source: str
    lower: float
    upper: float
    confidence: float
    noise_model: str


@_equation("EQ-MEAS-SIG-020")
@_source(
    "REF-RILEY-2008",
    where="Section 5.3.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. No source location was "
        "verified for the approximation used to form this deviation interval."
    ),
)
@_scientific_method(
    "uncertis.deviation_interval", operation="measurement.signal.stability_interval"
)
def deviation_interval(
    y: Sequence[float],
    tau0: float,
    m: int,
    estimator: str,
    confidence: float = math.erf(1.0 / math.sqrt(2.0)),
    *,
    covariance: Sequence[Sequence[float]] | None = None,
    edf: float | None = None,
) -> DeviationInterval:
    """Return the deviation of a record with a chi-square interval.

    The deviation is that of
    :func:`uncertis.measurement.signal.signal.stability_estimate`; the interval is
    ``[s sqrt(edf / q_hi), s sqrt(edf / q_lo)]`` of
    :func:`uncertis.measurement.signal.spectral.allan_confidence_interval`. The
    interval assumes Gaussian noise of the stated covariance and a record
    free of drift, outliers and gaps. The time deviation interval is the
    modified-deviation interval times ``tau / sqrt(3)``.

    Args:
        y: Fractional frequency values, each averaged over ``tau0``.
        tau0: Basic sampling interval, positive.
        m: Averaging factor.
        estimator: One of ``avar``, ``oavar``, ``mvar``, ``hvar``,
            ``ohvar``, ``totvar``.
        confidence: Double-sided coverage, default one sigma.
        covariance: Optional covariance of the data for the degrees of
            freedom (default the identity, white FM).
        edf: Degrees of freedom to use instead of the moment-matched value,
            for example from an external source.

    Returns:
        The :class:`DeviationInterval`.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-MEAS-SIG-020].

    References:
        [EQ-MEAS-SIG-020], [REF-SATTERTHWAITE-1946], [REF-RILEY-2008, Section 5.3.2].

    """
    est = stability_estimate(y, tau0, m, estimator)
    if edf is None:
        dof = deviation_edf(len(y), m, estimator, covariance=covariance)
        source = "moment-matched"
        model = "white FM" if covariance is None else "supplied covariance"
    else:
        dof = _positive(edf, "edf")
        source = "supplied"
        model = "unspecified"
    lower, upper = allan_confidence_interval(est.deviation, dof, confidence)
    return DeviationInterval(
        estimator,
        m,
        est.tau,
        est.deviation,
        dof,
        source,
        lower,
        upper,
        confidence,
        model,
    )
