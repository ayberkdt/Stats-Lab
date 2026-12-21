"""Regularized deconvolution from an impulse response, Wiener and uncertain operator.

This module adds three items of work package 10 on top of the Tikhonov
deconvolution of :mod:`uncertis.measurement.dynamics.dynamic_calibration`, which it
imports and does not change:

- :func:`regularized_deconvolution` builds the convolution matrix of an
  impulse response, calls the existing Tikhonov routine (regularization
  parameter fixed, by the discrepancy principle or by generalized
  cross-validation) and, when the true signal is known, reports the
  regularization bias and the decomposition of the mean squared error into
  sampling variance and squared bias [EQ-MEAS-SIG-060];
- :func:`wiener_deconvolution` is the frequency-domain filter for a circular
  convolution with a stated signal spectrum and noise spectrum; with white
  spectra it is the Tikhonov estimate with ``L = I`` and
  ``lambda = 1 / sigma_x`` in whitened units [EQ-MEAS-SIG-061];
- :func:`uncertain_operator_deconvolution` propagates the covariance of the
  impulse-response coefficients to the deconvolved signal to first order,
  adds it to the noise covariance and returns the cross-covariance between
  the signal estimate and the coefficients [EQ-MEAS-SIG-062],
  [EQ-MEAS-SIG-063].

Conventions. The model is ``y = H x + e`` with the causal lower-triangular
Toeplitz operator ``H[i][j] = h[i - j]`` of
:func:`uncertis.measurement.dynamics.dynamic_calibration.convolution_matrix`, a record
of ``N`` samples and zero signal before the first sample. The Wiener filter
uses the circular convolution (periodic extension) instead, because only a
circulant operator is diagonalized by the discrete Fourier transform. A
spectrum here means the eigenvalues of a circulant covariance matrix: the
signal and noise spectra at bin ``k`` are ``sum_j c_j exp(-2 pi i j k / N)``
for the first column ``c`` of the covariance, so that white noise of variance
``s^2`` has the flat spectrum ``s^2`` at every bin; the spectra of real
signals are symmetric, ``S_k = S_(N-k)``.

Scope and limits. The regularization parameter is held fixed in the first-order
propagation: its dependence on the uncertain coefficients (through the
discrepancy or the cross-validation criterion) is not propagated. The Jacobian
is evaluated at the measured data, so the covariance it gives is a plug-in
value; the model error of the operator beyond the stated coefficient covariance
and the regularization bias are not in it. Nothing is claimed outside the band
the regularized estimate resolves. The routines are pure Python; the dense
solves cost ``O(N^3)`` and the Wiener filter ``O(N^2)`` for a length that is
not a power of two.

References:
    [EQ-MEAS-SIG-024], [EQ-MEAS-SIG-060], [EQ-MEAS-SIG-061],
    [EQ-MEAS-SIG-062], [EQ-MEAS-SIG-063].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics.dynamic_calibration import (
    Deconvolution,
    convolution_matrix,
    deconvolution_penalty,
    tikhonov_deconvolution,
)
from uncertis.measurement.signal.signal import dft, idft
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    inverse_spd,
    matmul,
    matvec,
    sandwich,
    transpose,
)

__all__ = [
    "RegularizedDeconvolution",
    "UncertainOperatorDeconvolution",
    "WienerDeconvolution",
    "circulant_matrix",
    "regularized_deconvolution",
    "uncertain_operator_deconvolution",
    "wiener_deconvolution",
]

_SYMMETRY_TOLERANCE = 1e-9
_IMAGINARY_TOLERANCE = 1e-9


@_equation("EQ-MEAS-SIG-061")
@_scientific_method(
    "uncertis.circulant_matrix",
    operation="measurement.signal.circulant_convolution_matrix",
)
def circulant_matrix(impulse_response: Sequence[float], size: int) -> Matrix:
    """Return the circulant matrix of a periodic convolution.

    ``C[i][j] = h[(i - j) mod N]``, so that ``C x`` is the circular
    convolution of ``x`` with the impulse response ``h`` padded by zeros to
    length ``N``.

    Args:
        impulse_response: ``h_0, h_1, ...``, at most ``size`` values.
        size: Period ``N`` (rows and columns).

    Returns:
        The ``size`` by ``size`` matrix.

    Raises:
        ValueError: If ``size`` is not positive or the response is longer
            than the period.

    Equation:
        [EQ-MEAS-SIG-061].

    References:
        [EQ-MEAS-SIG-061].

    """
    h = as_vector(impulse_response, name="impulse_response")
    if size < 1:
        raise ValueError("size must be positive")
    if len(h) > size:
        raise ValueError("the impulse response is longer than the period")
    padded = tuple(h) + (0.0,) * (size - len(h))
    return tuple(
        tuple(padded[(i - j) % size] for j in range(size)) for i in range(size)
    )


@dataclass(frozen=True)
class RegularizedDeconvolution:
    """Tikhonov deconvolution of a sampled signal with its error decomposition.

    Attributes:
        deconvolution: The result of
            :func:`uncertis.measurement.dynamics.dynamic_calibration.tikhonov_deconvolution`
            (estimate, sampling covariance, resolution matrix, parameter).
        sampling_variance: ``trace(G S G')``, the total sampling variance.
        bias: ``(R - I) x`` for the supplied true signal, else ``None``.
        squared_bias: ``||(R - I) x||^2``, else ``None``.
        mean_squared_error: ``trace(G S G') + ||(R - I) x||^2``, the expected
            squared error ``E ||x_hat - x||^2`` for the supplied true signal,
            else ``None``.

    References:
        [EQ-MEAS-SIG-060].

    """

    deconvolution: Deconvolution
    sampling_variance: float
    bias: Vector | None
    squared_bias: float | None
    mean_squared_error: float | None


@_equation("EQ-MEAS-SIG-024")
@_equation("EQ-MEAS-SIG-060")
@_scientific_method(
    "uncertis.regularized_deconvolution",
    operation="measurement.inverse.signal_deconvolution",
)
def regularized_deconvolution(
    impulse_response: Sequence[float],
    data: Sequence[float],
    *,
    true_signal: Sequence[float] | None = None,
    sigma: float | None = None,
    covariance: Sequence[Sequence[float]] | None = None,
    regularization: float | None = None,
    method: str = "discrepancy_principle",
    penalty: str = "identity",
    safety_factor: float = 1.0,
    points: int = 60,
    max_samples: int = 400,
) -> RegularizedDeconvolution:
    """Deconvolve a sampled signal through a known impulse response.

    The operator is the causal convolution matrix of the impulse response on
    the record length; the estimate, its covariance and the choice of the
    parameter are those of
    :func:`uncertis.measurement.dynamics.dynamic_calibration.tikhonov_deconvolution`.
    When the true signal is given, the regularization bias ``(R - I) x`` and
    the decomposition ``E ||x_hat - x||^2 = trace(G S G') + ||(R - I) x||^2``
    are added (derived here).

    Args:
        impulse_response: ``h_0, h_1, ...`` with ``h_0 != 0`` for a square
            invertible operator.
        data: Measured output ``y``; its length sets the record length.
        true_signal: A hypothetical or known true input ``x`` of the same
            length, or ``None``.
        sigma: Noise standard deviation of independent noise.
        covariance: Full noise covariance (instead of ``sigma``).
        regularization: Fixed ``lambda >= 0`` in whitened units, or ``None``
            to choose it by ``method``.
        method: ``"discrepancy_principle"`` or
            ``"generalized_cross_validation"``.
        penalty: ``"identity"``, ``"first_difference"`` or
            ``"second_difference"``.
        safety_factor: ``tau >= 1`` of the discrepancy principle.
        points: Size of the parameter grid.
        max_samples: Largest accepted record length.

    Returns:
        :class:`RegularizedDeconvolution`.

    Raises:
        ValueError: If a shape or option is invalid or the existing routine
            refuses the problem.

    Equation:
        [EQ-MEAS-SIG-060].

    References:
        [EQ-MEAS-SIG-060], [EQ-MEAS-SIG-024].

    """
    y = as_vector(data, name="data")
    operator = convolution_matrix(impulse_response, len(y))
    result = tikhonov_deconvolution(
        operator,
        y,
        sigma=sigma,
        covariance=covariance,
        regularization=regularization,
        method=method,
        penalty=penalty,
        safety_factor=safety_factor,
        points=points,
        max_samples=max_samples,
    )
    total = sum(result.covariance[i][i] for i in range(len(y)))
    if true_signal is None:
        return RegularizedDeconvolution(result, total, None, None, None)
    bias = result.bias_at(true_signal)
    squared = sum(b * b for b in bias)
    return RegularizedDeconvolution(result, total, bias, squared, total + squared)


@dataclass(frozen=True)
class WienerDeconvolution:
    """Frequency-domain Wiener deconvolution of a circular convolution.

    Attributes:
        estimate: The deconvolved real signal.
        filter: ``W_k = conj(H_k) S_x(k) / (|H_k|^2 S_x(k) + S_n(k))``.
        response: ``W_k H_k``, the transfer function from the true signal to
            the expected estimate (the resolution in the frequency domain).
        sampling_spectrum: ``|W_k|^2 S_n(k)``, the spectrum of the
            estimate's sampling covariance for a fixed true signal.
        error_spectrum: ``S_x S_n / (|H|^2 S_x + S_n)``, the spectrum of the
            posterior covariance of the signal for Gaussian priors.
        transfer: ``H_k``, the discrete Fourier transform of the impulse
            response padded to the record length.

    References:
        [EQ-MEAS-SIG-061].

    """

    estimate: Vector
    filter: tuple[complex, ...]
    response: tuple[complex, ...]
    sampling_spectrum: Vector
    error_spectrum: Vector
    transfer: tuple[complex, ...]

    @property
    @_equation("EQ-MEAS-SIG-061")
    def sampling_variance(self) -> float:
        """Return the sampling variance of one sample of the estimate.

        Returns:
            The mean of ``sampling_spectrum`` (the diagonal of the circulant
            sampling covariance).

        References:
            [EQ-MEAS-SIG-061].

        """
        return sum(self.sampling_spectrum) / len(self.sampling_spectrum)

    @property
    @_equation("EQ-MEAS-SIG-061")
    def posterior_variance(self) -> float:
        """Return the posterior variance of one sample of the signal.

        Returns:
            The mean of ``error_spectrum`` (the diagonal of the circulant
            posterior covariance for Gaussian priors).

        References:
            [EQ-MEAS-SIG-061].

        """
        return sum(self.error_spectrum) / len(self.error_spectrum)

    @_equation("EQ-MEAS-SIG-061")
    def bias_at(self, reference: Sequence[float]) -> Vector:
        """Return the bias ``(W H - 1) X`` of the estimate for a true signal.

        Args:
            reference: A hypothetical true signal of the record length.

        Returns:
            ``E x_hat - x`` for that signal.

        Raises:
            ValueError: If the length is wrong.

        Equation:
            [EQ-MEAS-SIG-061].

        References:
            [EQ-MEAS-SIG-061].

        """
        x = as_vector(reference, name="reference")
        if len(x) != len(self.filter):
            raise ValueError("reference has the wrong length")
        spectrum = dft(x)
        shifted = [(r - 1.0) * s for r, s in zip(self.response, spectrum, strict=True)]
        return tuple(v.real for v in idft(shifted))


@_equation("EQ-MEAS-SIG-061")
def _spectrum(value: float | Sequence[float], size: int, name: str) -> Vector:
    """Return a spectrum as a vector of ``size`` non-negative symmetric values.

    Args:
        value: A scalar (flat spectrum) or one value per bin.
        size: Number of bins.
        name: Argument name for messages.

    Returns:
        The spectrum.

    Raises:
        ValueError: If the length is wrong, a value is negative or not
            finite, or the spectrum is not symmetric ``S_k = S_(N-k)``.

    References:
        [EQ-MEAS-SIG-061].

    """
    if isinstance(value, Sequence):
        values = as_vector(value, name=name)
        if len(values) != size:
            raise ValueError(f"{name} must have one value per bin")
    else:
        values = (require_finite_real(value, name=name),) * size
    scale = max(values)
    if min(values) < 0.0:
        raise ValueError(f"{name} must be non-negative")
    for k in range(1, size):
        if abs(values[k] - values[size - k]) > _SYMMETRY_TOLERANCE * max(scale, 1e-300):
            raise ValueError(f"{name} must be symmetric for a real signal")
    return values


@_equation("EQ-MEAS-SIG-024")
@_equation("EQ-MEAS-SIG-061")
@_scientific_method(
    "uncertis.wiener_deconvolution",
    operation="measurement.dynamics.regularized_deconvolution",
)
def wiener_deconvolution(
    impulse_response: Sequence[float],
    data: Sequence[float],
    signal_spectrum: float | Sequence[float],
    noise_spectrum: float | Sequence[float],
) -> WienerDeconvolution:
    """Deconvolve a periodic record by the Wiener filter of stated spectra.

    The model is the circular convolution ``y = C x + e`` with ``x ~ (0, C_x)``
    and ``e ~ (0, C_n)``, both circulant with the given spectra (eigenvalues).
    The linear estimate of least mean squared error is applied bin by bin,
    ``X_k = W_k Y_k`` with ``W_k = conj(H_k) S_x / (|H_k|^2 S_x + S_n)``
    (derived here); for Gaussian priors it is the posterior mean. With
    ``S_x = sigma_x^2`` and ``S_n = sigma^2`` it equals the Tikhonov estimate
    with ``L = I`` and ``lambda = 1 / sigma_x`` in whitened units for the
    matrix of :func:`circulant_matrix`.

    Args:
        impulse_response: ``h_0, h_1, ...`` (at most the record length).
        data: Measured periodic record ``y``.
        signal_spectrum: Spectrum of the signal prior, a scalar (white) or
            one non-negative value per bin, symmetric.
        noise_spectrum: Spectrum of the noise, a scalar (white) or one
            positive value per bin, symmetric.

    Returns:
        :class:`WienerDeconvolution`.

    Raises:
        ValueError: If a length is inconsistent, a spectrum is negative or
            not symmetric, or a noise spectrum value is not positive.

    Equation:
        [EQ-MEAS-SIG-061].

    References:
        [EQ-MEAS-SIG-061], [EQ-MEAS-SIG-024].

    """
    y = as_vector(data, name="data")
    n = len(y)
    h = as_vector(impulse_response, name="impulse_response")
    if len(h) > n:
        raise ValueError("the impulse response is longer than the record")
    sx = _spectrum(signal_spectrum, n, "signal_spectrum")
    sn = _spectrum(noise_spectrum, n, "noise_spectrum")
    if min(sn) <= 0.0:
        raise ValueError("noise_spectrum must be positive")
    transfer = dft(tuple(h) + (0.0,) * (n - len(h)))
    spectrum = dft(y)
    filt: list[complex] = []
    response: list[complex] = []
    sampling: list[float] = []
    error: list[float] = []
    for k in range(n):
        power = abs(transfer[k]) ** 2
        denominator = power * sx[k] + sn[k]
        w = transfer[k].conjugate() * sx[k] / denominator
        filt.append(w)
        response.append(w * transfer[k])
        sampling.append(abs(w) ** 2 * sn[k])
        error.append(sx[k] * sn[k] / denominator)
    estimate = idft([w * s for w, s in zip(filt, spectrum, strict=True)])
    scale = max(max(abs(v) for v in estimate), 1e-300)
    if max(abs(v.imag) for v in estimate) > _IMAGINARY_TOLERANCE * scale:
        raise ValueError("the estimate is not real; check the spectra")
    return WienerDeconvolution(
        estimate=tuple(v.real for v in estimate),
        filter=tuple(filt),
        response=tuple(response),
        sampling_spectrum=tuple(sampling),
        error_spectrum=tuple(error),
        transfer=transfer,
    )


@dataclass(frozen=True)
class UncertainOperatorDeconvolution:
    """Deconvolved signal with the noise and the operator contributions.

    Attributes:
        deconvolution: The Tikhonov result for the nominal operator.
        jacobian: ``J = d x_hat / d h`` (``N`` by ``p``) at fixed data, noise
            covariance and regularization parameter.
        noise_covariance: ``G S G'``, the sampling covariance from the noise.
        operator_covariance: ``J U J'``, the contribution of the
            coefficient covariance ``U``.
        total_covariance: The sum of the two (the noise and the coefficients
            are independent).
        cross_covariance: ``Cov(x_hat, h_hat) = J U`` (``N`` by ``p``).
        impulse_covariance: The coefficient covariance ``U``.
        flags: Caution flags.

    References:
        [EQ-MEAS-SIG-062], [EQ-MEAS-SIG-063].

    """

    deconvolution: Deconvolution
    jacobian: Matrix
    noise_covariance: Matrix
    operator_covariance: Matrix
    total_covariance: Matrix
    cross_covariance: Matrix
    impulse_covariance: Matrix
    flags: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-SIG-062")
    def estimate(self) -> Vector:
        """Return the deconvolved signal.

        Returns:
            ``x_hat``.

        References:
            [EQ-MEAS-SIG-062].

        """
        return self.deconvolution.estimate

    @property
    @_equation("EQ-MEAS-SIG-063")
    def standard_uncertainties(self) -> Vector:
        """Return the standard uncertainties including the operator.

        Returns:
            Square roots of the diagonal of ``total_covariance``.

        References:
            [EQ-MEAS-SIG-063].

        """
        return tuple(
            math.sqrt(max(self.total_covariance[i][i], 0.0))
            for i in range(len(self.total_covariance))
        )

    @property
    @_equation("EQ-MEAS-SIG-063")
    def joint_covariance(self) -> Matrix:
        """Return the covariance of ``(x_hat, h_hat)`` as one block matrix.

        Returns:
            ``[[total, J U], [U J', U]]`` of size ``N + p``.

        References:
            [EQ-MEAS-SIG-063].

        """
        n = len(self.total_covariance)
        p = len(self.impulse_covariance)
        top = tuple(
            tuple(self.total_covariance[i]) + tuple(self.cross_covariance[i])
            for i in range(n)
        )
        bottom = tuple(
            tuple(self.cross_covariance[i][j] for i in range(n))
            + tuple(self.impulse_covariance[j])
            for j in range(p)
        )
        return top + bottom


@_equation("EQ-MEAS-SIG-063")
def _symmetric_matrix(
    values: Sequence[Sequence[float]], size: int, name: str
) -> Matrix:
    """Return a symmetric matrix with non-negative diagonal and valid correlations.

    Args:
        values: Candidate matrix.
        size: Required order.
        name: Argument name for messages.

    Returns:
        The matrix as nested tuples.

    Raises:
        ValueError: If the shape is wrong, the matrix is not symmetric or a
            correlation exceeds one in magnitude.

    References:
        [EQ-MEAS-SIG-063].

    """
    matrix = as_matrix(values, name=name)
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError(f"{name} must be {size} by {size}")
    scale = max(max(abs(v) for v in row) for row in matrix)
    for i in range(size):
        if matrix[i][i] < 0.0:
            raise ValueError(f"{name} must have a non-negative diagonal")
        for j in range(i):
            if abs(matrix[i][j] - matrix[j][i]) > _SYMMETRY_TOLERANCE * max(
                scale, 1e-300
            ):
                raise ValueError(f"{name} must be symmetric")
            bound = math.sqrt(matrix[i][i] * matrix[j][j])
            if abs(matrix[i][j]) > bound * (1.0 + 1e-9) + 1e-300:
                raise ValueError(f"{name} has a correlation above one")
    return matrix


@_equation("EQ-MEAS-SIG-024")
@_equation("EQ-MEAS-SIG-062")
@_equation("EQ-MEAS-SIG-063")
@_scientific_method(
    "uncertis.uncertain_operator_deconvolution",
    operation="measurement.inverse.deconvolution_operator_uncertainty",
)
def uncertain_operator_deconvolution(
    impulse_response: Sequence[float],
    impulse_covariance: Sequence[Sequence[float]],
    data: Sequence[float],
    *,
    sigma: float | None = None,
    covariance: Sequence[Sequence[float]] | None = None,
    regularization: float | None = None,
    method: str = "discrepancy_principle",
    penalty: str = "identity",
    safety_factor: float = 1.0,
    points: int = 60,
    max_samples: int = 400,
) -> UncertainOperatorDeconvolution:
    """Propagate the uncertainty of the impulse response into the deconvolution.

    The estimate ``x_hat(h) = A^-1 H' W y`` with ``A = H' W H + lambda^2 L'L``
    and ``W = S^-1`` is differentiated with respect to each coefficient
    ``h_k`` at fixed data and fixed ``lambda`` (derived here):
    ``d x_hat / d h_k = A^-1 (T_k' W r - H' W T_k x_hat)`` with the residual
    ``r = y - H x_hat`` and the shift matrix ``T_k = d H / d h_k``
    (ones on the ``k``-th subdiagonal). With the coefficient covariance ``U``
    independent of the noise, ``Cov x_hat = G S G' + J U J'`` and
    ``Cov(x_hat, h_hat) = J U``.

    Args:
        impulse_response: Nominal coefficients ``h_0 .. h_(p-1)``, ``p`` at
            most the record length.
        impulse_covariance: ``p`` by ``p`` covariance ``U`` of the
            coefficient estimate (symmetric, may be singular).
        data: Measured output ``y``; its length sets the record length.
        sigma: Noise standard deviation of independent noise.
        covariance: Full noise covariance (instead of ``sigma``).
        regularization: Fixed ``lambda >= 0`` in whitened units, or ``None``
            to choose it by ``method`` for the nominal operator.
        method: ``"discrepancy_principle"`` or
            ``"generalized_cross_validation"``.
        penalty: ``"identity"``, ``"first_difference"`` or
            ``"second_difference"``.
        safety_factor: ``tau >= 1`` of the discrepancy principle.
        points: Size of the parameter grid.
        max_samples: Largest accepted record length.

    Returns:
        :class:`UncertainOperatorDeconvolution`; its flags include
        ``regularization_held_fixed`` whenever the parameter was chosen from
        the data.

    Raises:
        ValueError: If the coefficient vector is longer than the record, the
            covariance is not symmetric or has a correlation above one, or
            the existing Tikhonov routine refuses the problem.

    Equation:
        [EQ-MEAS-SIG-062], [EQ-MEAS-SIG-063].

    References:
        [EQ-MEAS-SIG-062], [EQ-MEAS-SIG-063], [EQ-MEAS-SIG-024].

    """
    h = as_vector(impulse_response, name="impulse_response")
    y = as_vector(data, name="data")
    n, p = len(y), len(h)
    if p > n:
        raise ValueError("the impulse response is longer than the record")
    u = _symmetric_matrix(impulse_covariance, p, "impulse_covariance")
    operator = convolution_matrix(h, n)
    base = tikhonov_deconvolution(
        operator,
        y,
        sigma=sigma,
        covariance=covariance,
        regularization=regularization,
        method=method,
        penalty=penalty,
        safety_factor=safety_factor,
        points=points,
        max_samples=max_samples,
    )
    if sigma is not None:
        weight: Matrix = tuple(
            tuple(1.0 / (sigma * sigma) if i == j else 0.0 for j in range(n))
            for i in range(n)
        )
    else:
        assert covariance is not None
        weight = inverse_spd(as_matrix(covariance, name="covariance"))
    lam = base.regularization
    ht = transpose(operator)
    wh = matmul(weight, operator)
    normal = matmul(ht, wh)
    smooth = deconvolution_penalty(penalty, n)
    gram = None if smooth is None else matmul(transpose(smooth), smooth)
    a = tuple(
        tuple(
            normal[i][j]
            + lam * lam * ((1.0 if i == j else 0.0) if gram is None else gram[i][j])
            for j in range(n)
        )
        for i in range(n)
    )
    a_inverse = inverse_spd(a)
    x_hat = base.estimate
    residual = tuple(yi - hi for yi, hi in zip(y, matvec(operator, x_hat), strict=True))
    w_residual = matvec(weight, residual)
    whT = transpose(wh)
    columns: list[Vector] = []
    for k in range(p):
        shifted = tuple(x_hat[i - k] if i >= k else 0.0 for i in range(n))
        first = tuple(w_residual[j + k] if j + k < n else 0.0 for j in range(n))
        second = matvec(whT, shifted)
        rhs = tuple(f - s for f, s in zip(first, second, strict=True))
        columns.append(matvec(a_inverse, rhs))
    jacobian: Matrix = tuple(tuple(columns[k][i] for k in range(p)) for i in range(n))
    operator_cov = sandwich(jacobian, u)
    total = tuple(
        tuple(a_ij + b_ij for a_ij, b_ij in zip(r1, r2, strict=True))
        for r1, r2 in zip(base.covariance, operator_cov, strict=True)
    )
    cross = matmul(jacobian, u)
    flags = list(base.flags)
    if base.method != "fixed":
        flags.append("regularization_held_fixed")
    return UncertainOperatorDeconvolution(
        deconvolution=base,
        jacobian=jacobian,
        noise_covariance=base.covariance,
        operator_covariance=operator_cov,
        total_covariance=total,
        cross_covariance=cross,
        impulse_covariance=u,
        flags=tuple(flags),
    )
