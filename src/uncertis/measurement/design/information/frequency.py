"""Finite-horizon and frequency-domain information of a transfer function.

Experimental.

A discrete transfer function with known orders is identified from one record
of length ``T`` with coloured Gaussian noise and a zero-mean stationary
random input that does not depend on the parameters. Two models are covered
(``TransferFunctionModel``): the ARX model ``A(q) y = B(q) u + w`` with an
equation error ``w`` that is a stationary ARMA process, and the
output-error model ``y = B(q)/F(q) u + v`` with an output noise ``v`` that is
a stationary ARMA process. The noise law is known; the unknowns are the
coefficients ``theta = (a_1, ..., a_na, b_0, ..., b_(nb-1))`` of the
denominator and the numerator, where ``b_j`` multiplies ``q^-(nk + j)``.

- The exact information of the record is
  ``I_ij = E[d_i eps' S_w^-1 d_j eps]`` with ``eps = A y - B u`` (ARX) or
  ``eps = y - B/F u`` (output error), that is ``tr(S_w^-1 M_j S_u M_i')`` plus,
  for the ARX model, ``tr(S_w^-1 N_j S_w N_i')``, where the ``M`` and ``N``
  are lower-triangular Toeplitz matrices of impulse responses [EQ-MEAS-DES-071].
- The asymptotic information per sample is the Whittle-type integral
  ``(1/2 pi) int Re(M_i conj M_j) Phi_u / Phi_w + Re(N_i conj N_j) d omega``
  [EQ-MEAS-DES-072]. The exact information divided by ``T`` tends to it, with
  a gap that falls roughly like ``1 / T`` in the tests
  [EQ-MEAS-DES-073].
- The score and the conditional log-likelihood of one record are computed from
  regressors by recursion, without the Toeplitz matrices, and the score has
  mean zero and covariance ``I`` [EQ-MEAS-DES-074].
- Candidate input spectra (a multisine with given lines, or filtered noise)
  with equal power are ranked by the D and the A criterion of the exact
  information, and the frequency sets of a multisine can be enumerated
  [EQ-MEAS-DES-075].

All of it is derived here. The classical results that the frequency-domain
limit relies on (the Toeplitz product limit of Grenander and Szego and the
Whittle approximation) were not read for this module and are used only as the
statement that the tests check numerically.

Common pitfalls:
    - The input must have zero mean and be independent of the noise; the
      information uses only its second moments. A multisine is the
      random-phase second moment (its sinusoids have independent uniform
      phases), not one deterministic record: a record with fixed phases has a
      different, record-specific information.
    - The record starts at rest: ``y`` and ``u`` are zero before the first
      sample, and the noise is stationary from the first sample. This is the
      model that the exact information refers to; a record cut from a
      longer stationary run has a different likelihood.
    - Inputs of unequal power are not comparable by their information; give
      the candidates the same ``power``.
    - The asymptotic information needs a stable ``A`` (or ``F``) and an
      invertible noise model; the exact information does not need either.
    - The criteria are local in ``theta``, like every Fisher design.

Layer: ``design`` (5); only ``uncertis.numerics.linalg`` and
``design.covariance_design`` are used.

Guide: docs/foundations/measurement-and-calibration.md

References:
    [EQ-MEAS-DES-070], [EQ-MEAS-DES-071], [EQ-MEAS-DES-072],
    [EQ-MEAS-DES-073], [EQ-MEAS-DES-074], [EQ-MEAS-DES-075],
    [REF-BROCKWELL-DAVIS-2016], [REF-PUKELSHEIM-2006].

"""

from __future__ import annotations

import cmath
import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.measurement.design.information.covariance import DesignScore, _score
from uncertis.numerics.linalg import (
    Matrix,
    cholesky,
    inverse_spd,
    matmul,
)

__all__ = [
    "ArmaNoise",
    "InformationGap",
    "InputSpectrum",
    "TransferFunctionModel",
    "arma_input",
    "convergence_gaps",
    "multisine_frequency_sets",
    "multisine_input",
    "rank_input_spectra",
]

_TWO_PI = 2.0 * math.pi
_LOG_TWO_PI = math.log(_TWO_PI)
_MAX_SERIES = 200000
_MAX_SETS = 20000


@_equation("EQ-MEAS-DES-070")
def _check_stable(coefficients: Sequence[float], name: str) -> None:
    """Raise unless ``1 + c_1 z^-1 + ...`` has all its roots inside the circle.

    Args:
        coefficients: The coefficients ``c_1, c_2, ...`` after the leading one.
        name: Label for the error message.

    Raises:
        ValueError: If a root has modulus of one or more (the step-down
            recursion meets a reflection coefficient of modulus one or more).

    References:
        [EQ-MEAS-DES-070]. The Schur-Cohn step-down test (classical, not
        read). No mathematical equation is evaluated beyond that test.

    """
    current = [float(c) for c in coefficients]
    while current:
        order = len(current)
        reflection = current[-1]
        if not abs(reflection) < 1.0:
            raise ValueError(f"{name} must have all roots inside the unit circle")
        if order == 1:
            return
        scale = 1.0 - reflection * reflection
        current = [
            (current[i] - reflection * current[order - 2 - i]) / scale
            for i in range(order - 1)
        ]


@_equation("EQ-MEAS-DES-071")
def _series_div(
    numerator: Sequence[float], denominator: Sequence[float], length: int
) -> list[float]:
    """Return the first ``length`` coefficients of ``numerator / denominator``.

    Args:
        numerator: Polynomial coefficients in ``q^-1``.
        denominator: Polynomial coefficients in ``q^-1`` with a leading one.
        length: Number of coefficients wanted.

    Returns:
        The power series of the ratio in ``q^-1``.

    References:
        [EQ-MEAS-DES-071]. Long division of power series (classical).

    """
    out: list[float] = []
    for n in range(length):
        value = numerator[n] if n < len(numerator) else 0.0
        for k in range(1, min(n, len(denominator) - 1) + 1):
            value -= denominator[k] * out[n - k]
        out.append(value)
    return out


@_equation("EQ-MEAS-DES-071")
def _series_mul(
    left: Sequence[float], right: Sequence[float], length: int
) -> list[float]:
    """Return the first ``length`` coefficients of a product of series.

    Args:
        left: First series.
        right: Second series.
        length: Number of coefficients wanted.

    Returns:
        The truncated Cauchy product.

    References:
        [EQ-MEAS-DES-071]. Product of power series (classical).

    """
    out = [0.0] * length
    for i, a in enumerate(left[:length]):
        if a == 0.0:
            continue
        for j, b in enumerate(right[: length - i]):
            out[i + j] += a * b
    return out


@_equation("EQ-MEAS-DES-071")
def _shift(series: Sequence[float], lag: int, length: int) -> list[float]:
    """Return ``q^-lag`` times a series, truncated to ``length``.

    Args:
        series: Power series in ``q^-1``.
        lag: Non-negative delay.
        length: Number of coefficients wanted.

    Returns:
        The delayed series.

    References:
        [EQ-MEAS-DES-071]. No mathematical equation is evaluated.

    """
    out = [0.0] * length
    for n in range(lag, length):
        if n - lag < len(series):
            out[n] = series[n - lag]
    return out


@_equation("EQ-MEAS-DES-071")
def _toeplitz_lower(series: Sequence[float], size: int) -> Matrix:
    """Return the lower-triangular Toeplitz matrix of an impulse response.

    Args:
        series: Impulse response.
        size: Matrix size.

    Returns:
        The matrix with entry ``(r, c) = series[r - c]`` for ``r >= c``.

    References:
        [EQ-MEAS-DES-071]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(
            series[r - c] if r >= c and r - c < len(series) else 0.0
            for c in range(size)
        )
        for r in range(size)
    )


@_equation("EQ-MEAS-DES-070")
def _toeplitz_symmetric(covariance: Sequence[float], size: int) -> Matrix:
    """Return the symmetric Toeplitz matrix of an autocovariance.

    Args:
        covariance: Autocovariances at lags ``0, 1, ...``.
        size: Matrix size.

    Returns:
        The matrix with entry ``(r, c) = covariance[|r - c|]``.

    References:
        [EQ-MEAS-DES-070]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(covariance[abs(r - c)] for c in range(size)) for r in range(size)
    )


@_equation("EQ-MEAS-DES-072")
def _poly_at(coefficients: Sequence[float], omega: float) -> complex:
    """Evaluate ``sum_k c_k exp(-i k omega)``.

    Args:
        coefficients: Coefficients of ``q^-k``.
        omega: Angular frequency.

    Returns:
        The frequency response of the polynomial.

    References:
        [EQ-MEAS-DES-072]. No mathematical equation is evaluated beyond the
        sum.

    """
    return sum(
        (c * cmath.exp(-1j * k * omega) for k, c in enumerate(coefficients)),
        0j,
    )


@_equation("EQ-MEAS-DES-074")
def _lfilter(
    numerator: Sequence[float], denominator: Sequence[float], signal: Sequence[float]
) -> list[float]:
    """Run the difference equation ``den * y = num * x`` from rest.

    Args:
        numerator: Coefficients of ``q^-k`` in the numerator.
        denominator: Coefficients of ``q^-k`` with a leading one.
        signal: Input sequence ``x``.

    Returns:
        The output sequence ``y`` of the same length.

    References:
        [EQ-MEAS-DES-074]. The recursion of a linear difference equation.

    """
    out: list[float] = []
    for t in range(len(signal)):
        value = 0.0
        for k, c in enumerate(numerator):
            if t - k >= 0:
                value += c * signal[t - k]
        for k in range(1, len(denominator)):
            if t - k >= 0:
                value -= denominator[k] * out[t - k]
        out.append(value)
    return out


@dataclass(frozen=True)
class ArmaNoise:
    """Stationary Gaussian ARMA noise ``D(q) v = C(q) e`` with known law.

    Args:
        ar: Coefficients ``d_1, ..., d_p`` of ``D = 1 + d_1 q^-1 + ...``.
        ma: Coefficients ``c_1, ..., c_r`` of ``C = 1 + c_1 q^-1 + ...``.
        variance: Variance ``sigma^2`` of the white innovation ``e``.

    Raises:
        ValueError: If the variance is not positive and finite or ``D`` or
            ``C`` has a root on or outside the unit circle.

    References:
        [EQ-MEAS-DES-070], [REF-BROCKWELL-DAVIS-2016]. No mathematical
        equation is evaluated at construction.

    """

    ar: tuple[float, ...] = ()
    ma: tuple[float, ...] = ()
    variance: float = 1.0

    @_equation("EQ-MEAS-DES-070")
    def __post_init__(self) -> None:
        """Validate the coefficients.

        Raises:
            ValueError: As the class.

        References:
            [EQ-MEAS-DES-070]. No mathematical equation is evaluated.

        """
        if not (self.variance > 0.0 and math.isfinite(self.variance)):
            raise ValueError("variance must be positive and finite")
        _check_stable(self.ar, "the autoregressive polynomial")
        _check_stable(self.ma, "the moving-average polynomial")

    @_equation("EQ-MEAS-DES-070")
    @_source("REF-BROCKWELL-DAVIS-2016", where=None, relation="background")
    @_scientific_method(
        "uncertis.arma_noise.autocovariance",
        operation="measurement.design.stationary_autocovariance",
    )
    def autocovariance(self, lags: int) -> tuple[float, ...]:
        """Return the autocovariances at lags ``0, ..., lags - 1``.

        Args:
            lags: Number of lags, at least one.

        Returns:
            ``sigma^2 sum_j psi_j psi_(j+k)`` with ``psi`` the impulse
            response of ``C / D``, summed until the response is below 1e-17.

        Raises:
            ValueError: If ``lags`` is not positive or the response does not
                decay within 200000 terms.

        References:
            [EQ-MEAS-DES-070]. The moving-average representation of a causal
            ARMA process (classical, [REF-BROCKWELL-DAVIS-2016] not read
            here); checked in the tests against the closed forms of AR(1) and
            ARMA(1,1) and against the spectrum.

        """
        if lags < 1:
            raise ValueError("lags must be at least one")
        denominator = (1.0, *self.ar)
        numerator = (1.0, *self.ma)
        psi: list[float] = []
        quiet = 0
        need = len(self.ar) + len(self.ma) + 2
        while quiet < need:
            n = len(psi)
            if n > _MAX_SERIES:
                raise ValueError("the impulse response does not decay")
            value = numerator[n] if n < len(numerator) else 0.0
            for k in range(1, min(n, len(denominator) - 1) + 1):
                value -= denominator[k] * psi[n - k]
            psi.append(value)
            quiet = quiet + 1 if abs(value) < 1e-17 else 0
        total = len(psi)
        out = []
        for k in range(lags):
            if k >= total:
                out.append(0.0)
                continue
            out.append(
                self.variance
                * math.fsum(a * b for a, b in zip(psi, psi[k:], strict=False))
            )
        return tuple(out)

    @_equation("EQ-MEAS-DES-070")
    def spectrum(self, omega: float) -> float:
        """Return the spectral density ``Phi(omega) = sum_k gamma_k e^(-i k omega)``.

        Args:
            omega: Angular frequency.

        Returns:
            ``sigma^2 |C(e^(i omega))|^2 / |D(e^(i omega))|^2``.

        References:
            [EQ-MEAS-DES-070]. The spectrum of a filtered white noise
            (classical, not read).

        """
        c = abs(_poly_at((1.0, *self.ma), omega)) ** 2
        d = abs(_poly_at((1.0, *self.ar), omega)) ** 2
        return self.variance * c / d


@dataclass(frozen=True)
class InputSpectrum:
    """Second-order law of a zero-mean stationary input.

    Build one with :func:`arma_input` (filtered noise) or
    :func:`multisine_input` (random-phase sinusoids).

    Attributes:
        name: Label of the candidate.
        power: Variance ``r_u(0)`` of the input.
        noise: The ARMA law of filtered noise, or ``None`` for a multisine.
        frequencies: Angular frequencies in ``(0, pi)`` of a multisine, or
            empty for filtered noise.

    References:
        [EQ-MEAS-DES-070]. No mathematical equation is evaluated at
        construction.

    """

    name: str
    power: float
    noise: ArmaNoise | None = None
    frequencies: tuple[float, ...] = ()

    @_equation("EQ-MEAS-DES-070")
    def autocovariance(self, lags: int) -> tuple[float, ...]:
        """Return the autocovariance of the input at lags ``0, ..., lags - 1``.

        Args:
            lags: Number of lags.

        Returns:
            For filtered noise, the ARMA autocovariance (scaled to the
            power); for a multisine ``(P / M) sum_m cos(omega_m k)``.

        References:
            [EQ-MEAS-DES-070]. The second moment of a random-phase
            multisine (derived here: independent uniform phases make the
            cross terms vanish).

        """
        if self.noise is not None:
            return self.noise.autocovariance(lags)
        count = len(self.frequencies)
        return tuple(
            self.power / count * math.fsum(math.cos(w * k) for w in self.frequencies)
            for k in range(lags)
        )

    @_equation("EQ-MEAS-DES-072")
    def spectral_average(
        self, function: Callable[[float], float], grid: int = 2048
    ) -> float:
        """Integrate a function against the spectral measure of the input.

        Args:
            function: Real function of the angular frequency, even in it.
            grid: Number of uniform grid points on ``[0, 2 pi)`` for filtered
                noise.

        Returns:
            ``(1/2 pi) int f(omega) Phi_u(omega) d omega`` for filtered noise
            (a uniform average over the grid), and
            ``(P / M) sum_m f(omega_m)`` for a multisine.

        References:
            [EQ-MEAS-DES-072]. The trapezoid rule on a full period, which
            is exact up to a geometrically small error for the analytic
            integrands used here (checked by doubling the grid in the
            tests).

        """
        if self.noise is None:
            count = len(self.frequencies)
            return self.power / count * math.fsum(function(w) for w in self.frequencies)
        noise = self.noise
        points = (_TWO_PI * m / grid for m in range(grid))
        return math.fsum(function(w) * noise.spectrum(w) for w in points) / grid

    @_equation("EQ-MEAS-DES-074")
    def sample(self, horizon: int, rng: random.Random) -> list[float]:
        """Draw one input record of the given length.

        Args:
            horizon: Record length.
            rng: Seeded generator.

        Returns:
            A Gaussian vector with the Toeplitz covariance of the input
            (Cholesky construction) for filtered noise, or
            ``sum_m sqrt(2 P / M) cos(omega_m t + phi_m)`` with independent
            uniform phases for a multisine.

        References:
            [EQ-MEAS-DES-074]. The Cholesky construction of a normal vector
            and the random-phase sinusoid.

        """
        if self.noise is not None:
            lower = cholesky(_toeplitz_symmetric(self.autocovariance(horizon), horizon))
            z = [rng.gauss(0.0, 1.0) for _ in range(horizon)]
            return [
                math.fsum(lower[i][j] * z[j] for j in range(i + 1))
                for i in range(horizon)
            ]
        phases = [rng.uniform(0.0, _TWO_PI) for _ in self.frequencies]
        amplitude = math.sqrt(2.0 * self.power / len(self.frequencies))
        return [
            amplitude
            * math.fsum(
                math.cos(w * t + p)
                for w, p in zip(self.frequencies, phases, strict=True)
            )
            for t in range(horizon)
        ]


@_equation("EQ-MEAS-DES-070")
@_scientific_method(
    "uncertis.arma_input", operation="measurement.design.input_signal_construction"
)
def arma_input(
    name: str,
    power: float,
    ar: Sequence[float] = (),
    ma: Sequence[float] = (),
) -> InputSpectrum:
    """Return filtered white noise scaled to a given power.

    Args:
        name: Candidate label.
        power: Required variance of the input, positive.
        ar: Autoregressive coefficients ``d_1, ...``.
        ma: Moving-average coefficients ``c_1, ...``.

    Returns:
        The input spectrum whose innovation variance makes ``r_u(0)`` equal
        to ``power``.

    Raises:
        ValueError: If ``power`` is not positive and finite, or the
            polynomials are not stable.

    References:
        [EQ-MEAS-DES-070]. The power of the unit-variance filtered noise is
        ``gamma_0`` of the ARMA; the innovation variance is ``power`` divided
        by it.

    """
    if not (power > 0.0 and math.isfinite(power)):
        raise ValueError("power must be positive and finite")
    unit = ArmaNoise(tuple(ar), tuple(ma), 1.0)
    scale = power / unit.autocovariance(1)[0]
    return InputSpectrum(name, float(power), ArmaNoise(tuple(ar), tuple(ma), scale), ())


@_equation("EQ-MEAS-DES-070")
@_scientific_method(
    "uncertis.multisine_input", operation="measurement.design.input_signal_construction"
)
def multisine_input(
    name: str, power: float, frequencies: Sequence[float]
) -> InputSpectrum:
    """Return a random-phase multisine of equal-amplitude lines.

    Args:
        name: Candidate label.
        power: Required variance of the input, positive.
        frequencies: Distinct angular frequencies in ``(0, pi)``.

    Returns:
        The input spectrum with power ``P / M`` on each line.

    Raises:
        ValueError: If there is no frequency, one is outside ``(0, pi)`` or
            two coincide.

    References:
        [EQ-MEAS-DES-070]. No mathematical equation is evaluated.

    """
    lines = tuple(float(w) for w in frequencies)
    if not lines:
        raise ValueError("at least one frequency is needed")
    if not (power > 0.0 and math.isfinite(power)):
        raise ValueError("power must be positive and finite")
    if any(not 0.0 < w < math.pi for w in lines) or len(set(lines)) != len(lines):
        raise ValueError("frequencies must be distinct and inside (0, pi)")
    return InputSpectrum(name, float(power), None, lines)


@dataclass(frozen=True)
class InformationGap:
    """Gap between the scaled exact information and its frequency limit.

    Attributes:
        horizon: Record length ``T``.
        gap: ``||I_T / T - I_inf||_F / ||I_inf||_F``.

    References:
        [EQ-MEAS-DES-073]. No mathematical equation is evaluated.

    """

    horizon: int
    gap: float


@dataclass(frozen=True)
class TransferFunctionModel:
    """ARX or output-error model of known orders.

    Args:
        kind: ``"arx"`` for ``A y = B u + w`` or ``"oe"`` for
            ``y = B / F u + v``.
        na: Number of coefficients ``a_1, ..., a_na`` of the denominator.
        nb: Number of numerator coefficients ``b_0, ..., b_(nb-1)``.
        nk: Delay in samples of the numerator, ``B = q^-nk (b_0 + b_1 q^-1
            + ...)``.

    Raises:
        ValueError: If the kind is unknown, ``na < 0``, ``nb < 1`` or
            ``nk < 0``.

    References:
        [EQ-MEAS-DES-071], [REF-BROCKWELL-DAVIS-2016]. No mathematical
        equation is evaluated at construction.

    """

    kind: str
    na: int
    nb: int
    nk: int = 1

    @_equation("EQ-MEAS-DES-071")
    def __post_init__(self) -> None:
        """Validate the orders.

        Raises:
            ValueError: As the class.

        References:
            [EQ-MEAS-DES-071]. No mathematical equation is evaluated.

        """
        if self.kind not in ("arx", "oe"):
            raise ValueError("kind must be 'arx' or 'oe'")
        if self.na < 0 or self.nb < 1 or self.nk < 0:
            raise ValueError("need na >= 0, nb >= 1 and nk >= 0")

    @property
    @_equation("EQ-MEAS-DES-071")
    def n_parameters(self) -> int:
        """Return the number of parameters ``na + nb``.

        Returns:
            ``p``.

        References:
            [EQ-MEAS-DES-071]. No mathematical equation is evaluated.

        """
        return self.na + self.nb

    @_equation("EQ-MEAS-DES-071")
    def _split(self, theta: Sequence[float]) -> tuple[list[float], list[float]]:
        """Return the denominator and numerator coefficient lists.

        Args:
            theta: Parameter vector of length ``na + nb``.

        Returns:
            ``(1, a_1, ..., a_na)`` and ``(0, ..., 0, b_0, ..., b_(nb-1))``
            with ``nk`` leading zeros.

        Raises:
            ValueError: If the length is wrong or a value is not finite.

        References:
            [EQ-MEAS-DES-071]. No mathematical equation is evaluated.

        """
        values = [float(v) for v in theta]
        if len(values) != self.n_parameters:
            raise ValueError(f"theta needs {self.n_parameters} values")
        if not all(math.isfinite(v) for v in values):
            raise ValueError("theta must be finite")
        denominator = [1.0, *values[: self.na]]
        numerator = [0.0] * self.nk + values[self.na :]
        return denominator, numerator

    @_equation("EQ-MEAS-DES-071")
    def _series(
        self, theta: Sequence[float], length: int
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Return impulse responses of the signal and noise sensitivities.

        Args:
            theta: Parameter vector.
            length: Number of impulse-response terms.

        Returns:
            Two lists with one series per parameter: ``M_i`` (the
            sensitivity of the residual to the input) and ``N_i`` (to the
            noise; all zero for the output-error model).

        References:
            [EQ-MEAS-DES-071]. ARX: ``M_i = q^-k B / A`` for ``a_k`` and
            ``-q^-(nk+j)`` for ``b_j``, ``N_i = q^-k / A`` for ``a_k``.
            Output error: ``M_i = -q^-k B / F^2`` and ``q^-(nk+j) / F`` and
            ``N_i = 0``. Derived here by differentiating the residual.

        """
        a, b = self._split(theta)
        m: list[list[float]] = []
        n: list[list[float]] = []
        zero = [0.0] * length
        if self.kind == "arx":
            gain = _series_div(b, a, length)
            inverse_a = _series_div((1.0,), a, length)
            for k in range(1, self.na + 1):
                m.append(_shift(gain, k, length))
                n.append(_shift(inverse_a, k, length))
            for j in range(self.nb):
                unit = [0.0] * length
                if self.nk + j < length:
                    unit[self.nk + j] = -1.0
                m.append(unit)
                n.append(list(zero))
            return m, n
        a_squared = _series_mul(a, a, len(a) * 2)
        base = _series_div(b, a_squared, length)
        inverse_a = _series_div((1.0,), a, length)
        for k in range(1, self.na + 1):
            m.append([-v for v in _shift(base, k, length)])
            n.append(list(zero))
        for j in range(self.nb):
            m.append(_shift(inverse_a, self.nk + j, length))
            n.append(list(zero))
        return m, n

    @_equation("EQ-MEAS-DES-072")
    def _responses(
        self, theta: Sequence[float], omega: float
    ) -> tuple[list[complex], list[complex]]:
        """Return the frequency responses of the sensitivities.

        Args:
            theta: Parameter vector.
            omega: Angular frequency.

        Returns:
            The responses of ``M_i`` and ``N_i`` at ``e^(i omega)``.

        References:
            [EQ-MEAS-DES-072]. The same sensitivities as :meth:`_series`,
            evaluated as rational functions of ``z^-1 = e^(-i omega)``
            instead of as impulse responses.

        """
        a, b = self._split(theta)
        z = [
            cmath.exp(-1j * k * omega)
            for k in range(max(self.na, self.nk + self.nb) + 1)
        ]
        a_w = _poly_at(a, omega)
        b_w = _poly_at(b, omega)
        m: list[complex] = []
        n: list[complex] = []
        if self.kind == "arx":
            for k in range(1, self.na + 1):
                m.append(z[k] * b_w / a_w)
                n.append(z[k] / a_w)
            for j in range(self.nb):
                m.append(-z[self.nk + j])
                n.append(0j)
            return m, n
        for k in range(1, self.na + 1):
            m.append(-z[k] * b_w / a_w**2)
            n.append(0j)
        for j in range(self.nb):
            m.append(z[self.nk + j] / a_w)
            n.append(0j)
        return m, n

    @_equation("EQ-MEAS-DES-071")
    def information(
        self,
        theta: Sequence[float],
        horizon: int,
        input_spectrum: InputSpectrum,
        noise: ArmaNoise,
    ) -> Matrix:
        """Return the exact Fisher information of one record.

        Args:
            theta: Parameter vector.
            horizon: Record length ``T``, at least one.
            input_spectrum: Law of the input.
            noise: Law of the noise.

        Returns:
            The ``p`` by ``p`` matrix ``I_ij = tr(S_w^-1 M_j S_u M_i')``
            plus, for the ARX model, ``tr(S_w^-1 N_j S_w N_i')``.

        Raises:
            ValueError: If ``horizon`` is not positive or ``theta`` is
                invalid.

        References:
            [EQ-MEAS-DES-071]. Derived here from the residual
            ``eps = A y - B u`` (ARX) or ``y - B/F u``, which is linear in
            ``theta`` so that the information is ``E[d_i eps' S_w^-1 d_j
            eps]``; checked at 1e-10 against the dense Gaussian information
            of the stacked ``(u, y)`` in the tests.

        """
        if horizon < 1:
            raise ValueError("horizon must be at least one")
        m_series, n_series = self._series(theta, horizon)
        sigma_u = _toeplitz_symmetric(input_spectrum.autocovariance(horizon), horizon)
        sigma_w = _toeplitz_symmetric(noise.autocovariance(horizon), horizon)
        weight = inverse_spd(sigma_w)
        p = self.n_parameters
        m_mats = [_toeplitz_lower(s, horizon) for s in m_series]
        q_signal = [matmul(matmul(weight, mat), sigma_u) for mat in m_mats]
        result = [
            [
                math.fsum(
                    m_mats[i][r][c] * q_signal[j][r][c]
                    for r in range(horizon)
                    for c in range(r + 1)
                )
                for j in range(p)
            ]
            for i in range(p)
        ]
        if self.kind == "arx" and self.na > 0:
            n_mats = [_toeplitz_lower(s, horizon) for s in n_series]
            q_noise = [matmul(matmul(weight, mat), sigma_w) for mat in n_mats]
            for i in range(self.na):
                for j in range(self.na):
                    result[i][j] += math.fsum(
                        n_mats[i][r][c] * q_noise[j][r][c]
                        for r in range(horizon)
                        for c in range(r + 1)
                    )
        return tuple(
            tuple(0.5 * (result[i][j] + result[j][i]) for j in range(p))
            for i in range(p)
        )

    @_equation("EQ-MEAS-DES-072")
    def asymptotic_information(
        self,
        theta: Sequence[float],
        input_spectrum: InputSpectrum,
        noise: ArmaNoise,
        grid: int = 2048,
    ) -> Matrix:
        """Return the frequency-domain information per sample.

        Args:
            theta: Parameter vector.
            input_spectrum: Law of the input.
            noise: Law of the noise.
            grid: Number of grid points of the noise integral and of the
                integral against a filtered-noise input.

        Returns:
            ``(1/2 pi) int Re(M_i conj M_j) Phi_u / Phi_w d omega`` plus, for
            the ARX model, ``(1/2 pi) int Re(N_i conj N_j) d omega``.

        Raises:
            ValueError: If the denominator ``A`` (or ``F``) has a root on or
                outside the unit circle, or ``grid`` is below 16.

        References:
            [EQ-MEAS-DES-072]. Derived here as the limit of
            ``I_T / T`` (the Toeplitz product limit is classical and not
            read); checked in the tests against the exact information at
            growing horizons and against closed forms.

        """
        if grid < 16:
            raise ValueError("grid must be at least 16")
        a, _ = self._split(theta)
        _check_stable(a[1:], "the denominator")
        p = self.n_parameters
        out = [[0.0] * p for _ in range(p)]
        for i in range(p):
            for j in range(i, p):

                def signal_term(w: float, i: int = i, j: int = j) -> float:
                    """Return ``Re(M_i conj M_j) / Phi_w`` at one frequency.

                    Args:
                        w: Angular frequency.
                        i: First parameter index.
                        j: Second parameter index.

                    Returns:
                        The real integrand without the input spectrum.

                    References:
                        [EQ-MEAS-DES-072]. Evaluation of the integrand.

                    """
                    m, _ = self._responses(theta, w)
                    return (m[i] * m[j].conjugate()).real / noise.spectrum(w)

                value = input_spectrum.spectral_average(signal_term, grid)
                if self.kind == "arx" and i < self.na and j < self.na:
                    points = (_TWO_PI * k / grid for k in range(grid))
                    value += (
                        math.fsum(
                            (
                                self._responses(theta, w)[1][i]
                                * self._responses(theta, w)[1][j].conjugate()
                            ).real
                            for w in points
                        )
                        / grid
                    )
                out[i][j] = value
                out[j][i] = value
        return tuple(tuple(row) for row in out)

    @_equation("EQ-MEAS-DES-074")
    def _residual_regressors(
        self, theta: Sequence[float], u: Sequence[float], y: Sequence[float]
    ) -> tuple[list[float], list[list[float]]]:
        """Return the residual and its derivatives along one record.

        Args:
            theta: Parameter vector.
            u: Input record.
            y: Output record of the same length.

        Returns:
            ``eps`` and the list of ``d eps / d theta_i``, all by difference
            equations from rest.

        Raises:
            ValueError: If the records differ in length.

        References:
            [EQ-MEAS-DES-074]. ARX: ``eps = A y - B u`` with ``d eps / d a_k
            = y_(t-k)`` and ``d eps / d b_j = -u_(t-nk-j)``. Output error:
            ``eps = y - (B/F) u`` with ``d eps / d f_k = (B / F^2) u_(t-k)``
            and ``d eps / d b_j = -(1/F) u_(t-nk-j)``. Computed from the data
            without any Toeplitz matrix.

        """
        if len(u) != len(y):
            raise ValueError("u and y must have the same length")
        horizon = len(u)
        a, b = self._split(theta)

        def delayed(signal: Sequence[float], lag: int) -> list[float]:
            """Return a signal delayed by ``lag`` samples from rest.

            Args:
                signal: Sequence.
                lag: Delay in samples.

            Returns:
                The delayed sequence of the same length.

            References:
                [EQ-MEAS-DES-074]. No mathematical equation is evaluated.

            """
            return [signal[t - lag] if t >= lag else 0.0 for t in range(horizon)]

        if self.kind == "arx":
            filtered_y = _lfilter(a, (1.0,), y)
            filtered_u = _lfilter(b, (1.0,), u)
            eps = [p - q for p, q in zip(filtered_y, filtered_u, strict=True)]
            derivatives = [delayed(y, k) for k in range(1, self.na + 1)]
            derivatives += [
                [-v for v in delayed(u, self.nk + j)] for j in range(self.nb)
            ]
            return eps, derivatives
        output = _lfilter(b, a, u)
        eps = [p - q for p, q in zip(y, output, strict=True)]
        base = _lfilter(b, _series_mul(a, a, len(a) * 2), u)
        derivatives = [delayed(base, k) for k in range(1, self.na + 1)]
        inverse_u = _lfilter((1.0,), a, u)
        derivatives += [
            [-v for v in delayed(inverse_u, self.nk + j)] for j in range(self.nb)
        ]
        return eps, derivatives

    @_equation("EQ-MEAS-DES-074")
    def log_likelihood(
        self,
        theta: Sequence[float],
        u: Sequence[float],
        y: Sequence[float],
        noise: ArmaNoise,
    ) -> float:
        """Return the log-density of ``y`` given ``u``.

        Args:
            theta: Parameter vector.
            u: Input record.
            y: Output record.
            noise: Law of the noise.

        Returns:
            ``-T/2 ln(2 pi) - 1/2 ln det S_w - 1/2 eps' S_w^-1 eps``; the
            Jacobian of ``y -> eps`` is one for both models.

        References:
            [EQ-MEAS-DES-074]. The Gaussian log-density of the residual.

        """
        eps, _ = self._residual_regressors(theta, u, y)
        horizon = len(eps)
        sigma_w = _toeplitz_symmetric(noise.autocovariance(horizon), horizon)
        lower = cholesky(sigma_w)
        weight = inverse_spd(sigma_w)
        quad = math.fsum(
            eps[r] * weight[r][c] * eps[c]
            for r in range(horizon)
            for c in range(horizon)
        )
        log_det = 2.0 * math.fsum(math.log(lower[i][i]) for i in range(horizon))
        return -0.5 * (horizon * _LOG_TWO_PI + log_det + quad)

    @_equation("EQ-MEAS-DES-071")
    @_equation("EQ-MEAS-DES-074")
    def score(
        self,
        theta: Sequence[float],
        u: Sequence[float],
        y: Sequence[float],
        noise: ArmaNoise,
    ) -> tuple[float, ...]:
        """Return ``d log L / d theta`` for one record.

        Args:
            theta: Parameter vector.
            u: Input record.
            y: Output record.
            noise: Law of the noise.

        Returns:
            ``-(d_i eps)' S_w^-1 eps`` for every parameter ``i``.

        References:
            [EQ-MEAS-DES-074]. At the true parameter its mean is zero and its
            covariance is the information of [EQ-MEAS-DES-071]; checked by
            finite differences of the log-likelihood and by seeded
            simulation.

        """
        eps, derivatives = self._residual_regressors(theta, u, y)
        horizon = len(eps)
        weight = inverse_spd(
            _toeplitz_symmetric(noise.autocovariance(horizon), horizon)
        )
        w_eps = [
            math.fsum(weight[r][c] * eps[c] for c in range(horizon))
            for r in range(horizon)
        ]
        return tuple(
            -math.fsum(d[t] * w_eps[t] for t in range(horizon)) for d in derivatives
        )

    @_equation("EQ-MEAS-DES-074")
    def simulate(
        self,
        theta: Sequence[float],
        horizon: int,
        input_spectrum: InputSpectrum,
        noise: ArmaNoise,
        rng: random.Random,
    ) -> tuple[list[float], list[float]]:
        """Draw one input and output record from rest.

        Args:
            theta: Parameter vector.
            horizon: Record length.
            input_spectrum: Law of the input.
            noise: Law of the noise.
            rng: Seeded generator.

        Returns:
            ``(u, y)``: the input and the output produced by the difference
            equation with the noise from the stationary ARMA law.

        References:
            [EQ-MEAS-DES-074]. The Cholesky construction of the noise and the
            difference equation of the model.

        """
        a, b = self._split(theta)
        u = input_spectrum.sample(horizon, rng)
        lower = cholesky(_toeplitz_symmetric(noise.autocovariance(horizon), horizon))
        z = [rng.gauss(0.0, 1.0) for _ in range(horizon)]
        w = [
            math.fsum(lower[i][j] * z[j] for j in range(i + 1)) for i in range(horizon)
        ]
        if self.kind == "arx":
            drive = [p + q for p, q in zip(_lfilter(b, (1.0,), u), w, strict=True)]
            return u, _lfilter((1.0,), a, drive)
        clean = _lfilter(b, a, u)
        return u, [p + q for p, q in zip(clean, w, strict=True)]


@_equation("EQ-MEAS-DES-071")
@_equation("EQ-MEAS-DES-072")
@_equation("EQ-MEAS-DES-073")
@_scientific_method(
    "uncertis.convergence_gaps",
    operation="measurement.design.information_convergence_gap",
)
def convergence_gaps(
    model: TransferFunctionModel,
    theta: Sequence[float],
    input_spectrum: InputSpectrum,
    noise: ArmaNoise,
    horizons: Sequence[int],
    grid: int = 2048,
) -> tuple[InformationGap, ...]:
    """Measure how far the scaled exact information is from its limit.

    Args:
        model: Transfer-function model.
        theta: Parameter vector.
        input_spectrum: Law of the input.
        noise: Law of the noise.
        horizons: Record lengths to evaluate.
        grid: Grid of the frequency-domain integral.

    Returns:
        One :class:`InformationGap` per horizon.

    Raises:
        ValueError: If there is no horizon.

    References:
        [EQ-MEAS-DES-073]. The relative Frobenius gap between
        ``I_T / T`` of [EQ-MEAS-DES-071] and the limit of
        [EQ-MEAS-DES-072]; a measurement, not a rate.

    """
    integer_at_least(grid, "grid", 0)
    if not horizons:
        raise ValueError("at least one horizon is needed")
    limit = model.asymptotic_information(theta, input_spectrum, noise, grid)
    norm = math.sqrt(math.fsum(v * v for row in limit for v in row))
    out = []
    for horizon in horizons:
        exact = model.information(theta, horizon, input_spectrum, noise)
        diff = math.sqrt(
            math.fsum(
                (exact[i][j] / horizon - limit[i][j]) ** 2
                for i in range(len(limit))
                for j in range(len(limit))
            )
        )
        out.append(InformationGap(int(horizon), diff / norm))
    return tuple(out)


@_equation("EQ-MEAS-DES-075")
@_scientific_method(
    "uncertis.multisine_frequency_sets",
    operation="measurement.design.multisine_frequency_selection",
)
def multisine_frequency_sets(
    grid: Sequence[float], lines: int
) -> tuple[tuple[float, ...], ...]:
    """Enumerate every set of multisine frequencies from a grid.

    Args:
        grid: Candidate angular frequencies in ``(0, pi)``.
        lines: Number of lines in each multisine.

    Returns:
        All ``C(len(grid), lines)`` increasing subsets.

    Raises:
        ValueError: If ``lines`` is not in ``1..len(grid)`` or there are
            more than 20000 subsets.

    References:
        [EQ-MEAS-DES-075]. Exhaustive enumeration of subsets; no equation is
        evaluated.

    """
    if not 1 <= lines <= len(grid):
        raise ValueError("lines must be between 1 and the grid size")
    if math.comb(len(grid), lines) > _MAX_SETS:
        raise ValueError("more than 20000 frequency sets")
    return tuple(itertools.combinations(sorted(grid), lines))


@_equation("EQ-MEAS-DES-071")
@_equation("EQ-MEAS-DES-072")
@_equation("EQ-MEAS-DES-075")
@_equation("EQ-MEAS-SRC-021")
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.rank_input_spectra", operation="measurement.design.input_spectrum_ranking"
)
def rank_input_spectra(
    model: TransferFunctionModel,
    theta: Sequence[float],
    candidates: Sequence[InputSpectrum],
    noise: ArmaNoise,
    horizon: int,
    *,
    criterion: str = "D",
    asymptotic: bool = False,
) -> tuple[DesignScore, ...]:
    """Order candidate input spectra by a criterion of the information.

    Args:
        model: Transfer-function model.
        theta: Parameter vector at which the information is local.
        candidates: Input spectra of equal power.
        noise: Law of the noise.
        horizon: Record length of the exact information.
        criterion: ``"D"`` (largest ``ln det I`` first) or ``"A"`` (smallest
            ``tr(I^-1)`` first).
        asymptotic: Use the frequency-domain information per sample instead
            of the exact one.

    Returns:
        One :class:`~uncertis.measurement.design.DesignScore` per candidate, best first;
        ties keep the input order. A singular information has ``D = -inf``
        and ``A = inf``.

    Raises:
        ValueError: If there is no candidate, the criterion is unknown or the
            powers differ.

    References:
        [EQ-MEAS-DES-075], [REF-PUKELSHEIM-2006]. The criteria are those of
        ``design.rank_designs`` ([EQ-MEAS-SRC-021]) applied to the
        information of [EQ-MEAS-DES-071] or [EQ-MEAS-DES-072].

    """
    integer_at_least(horizon, "horizon")
    if not candidates:
        raise ValueError("at least one candidate input is needed")
    if criterion not in ("D", "A"):
        raise ValueError("criterion must be 'D' or 'A'")
    powers = {c.power for c in candidates}
    if max(powers) - min(powers) > 1e-12 * max(powers):
        raise ValueError("candidates must have equal power")
    scores = []
    for candidate in candidates:
        if asymptotic:
            info = model.asymptotic_information(theta, candidate, noise)
        else:
            info = model.information(theta, horizon, candidate, noise)
        scores.append(_score(candidate.name, info))
    if criterion == "D":
        scores.sort(key=lambda s: -s.d_value)
    else:
        scores.sort(key=lambda s: s.a_value)
    return tuple(scores)
