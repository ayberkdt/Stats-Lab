"""Least-squares design of an FIR deconvolution filter and its uncertainty.

A sensor with the frequency response ``H(e^{jw})`` (``w`` in radians per
sample) distorts the quantity ``x`` it measures. An FIR filter
``G(e^{jw}) = sum_(k=0)^N g_k e^{-jwk}`` applied to the output estimates
``x`` with a delay of ``d`` samples when ``G`` approximates the target
``D(w) = L(w) e^{-jwd} / H(e^{jw})``, the inverse of the sensor, delayed and
multiplied by a real low-pass magnitude ``L``. This module provides, for a
stated frequency grid ``w_i`` in ``[0, pi]`` with positive weights ``q_i``:

- the real filter taps minimizing ``sum_i q_i |G(w_i) - D(w_i)|^2``, from the
  normal equations ``M g = r`` with ``M_kl = sum q_i cos(w_i (k - l))`` and
  ``r_k = sum q_i Re(e^{j w_i k} D_i)``, together with the weighted
  residual computed directly and the minimum read off the normal equations,
  ``sum q |D|^2 - r' g`` [EQ-MEAS-SIG-160];
- the propagation of the covariance of the sensor parameters to the taps to
  first order, ``dg / d theta_j = M^-1 dr / d theta_j`` with the derivative
  of the target ``dD / d theta_j = -D dlnH / d theta_j``, and the logarithmic
  derivatives of the response of a rational sensor (numerator and denominator
  coefficients) and of a second-order sensor (natural angular frequency,
  damping ratio and gain) [EQ-MEAS-SIG-161];
- the estimated input of a record, its covariance from the data noise and
  from the taps (through the existing FIR covariance routine of
  :mod:`probstat.measurement.dynamic_calibration`) and an error budget that
  splits the mean squared error into the bias (the estimate from a noise-free
  record against the delayed truth), the data-noise part and the coefficient
  part [EQ-MEAS-SIG-162];
- the noise gain ``sum g_k^2`` of the taps and the relative weighted residual
  ``sum q |G - D|^2 / sum q |D|^2`` as the diagnostics of an ill-posed inverse
  [EQ-MEAS-SIG-163].

What is derived, what is classical and what was read. Every formula above
(the normal equations of a real least-squares fit to a complex target, the
minimum, the derivative of the taps with respect to the sensor parameters,
the logarithmic derivatives, the error budget) is derived here and is checked
in ``tests/test_deconvolution_filter_design.py`` by independent routes: an
exact rational solve of the normal equations, a direct evaluation of the
weighted residual, central differences of the redesign, exact recovery of an
inverse that is itself an FIR filter, the time-domain filtering of exact
steady-state sinusoids against the frequency-domain gain, and seeded
simulation within Monte Carlo standard errors. The Butterworth magnitude
``1 / sqrt(1 + (w / w_c)^(2p))`` used as a low-pass is classical and was not
read. The law of propagation of uncertainty for a linear map is that of
[REF-JCGM-100-2008]. The filter-design equations of [REF-EICHSTAEDT-2010]
were not read, so nothing here is attributed to that paper and its own
procedure is not implemented; the design is a plain weighted least-squares
fit of an FIR response to a stated target on a stated grid.

Conditions and limits. The result is the best fit on the grid only: between
grid points the response is not constrained, and a grid much coarser than the
filter length leaves the taps ill-determined. The normal matrix is decided
singular by one rule everywhere in the module: a pivot of its Cholesky
factorization whose square does not exceed ``1e-12`` times the corresponding
diagonal entry of the matrix raises ``ValueError``. A sensor response whose
modulus at a grid point where the low-pass is not zero is at most ``1e-9``
times its largest modulus on the grid makes the target undefined and is
refused. A sensor with a zero close to the unit circle is not refused but makes
the target peak sharply near that frequency: without a low-pass a filter of
fixed order cannot follow the peak and the relative weighted residual rises
toward one (the design then does not deconvolve); a low-pass that is small
there keeps the target bounded and the relative residual small, at the price of
a bias outside the passband. The noise gain of the taps is reported but is not
monotone in the closeness of the zero for a fixed order. Linearization of the
taps in the sensor parameters is a first-order statement: it is exact only in
the limit of small parameter uncertainty and nothing here bounds its error.
Parameter errors are taken independent of the data errors, and the data noise
is taken as a known covariance.

Complexity. The design costs ``O(G N)`` for the right-hand side and
``O(N^3)`` for the factorization with ``G`` grid points and ``N + 1`` taps;
the pure-Python code makes no performance claim.

References:
    [EQ-MEAS-SIG-160], [EQ-MEAS-SIG-161], [EQ-MEAS-SIG-162],
    [EQ-MEAS-SIG-163], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass

from probstat.foundations import require_finite_real
from probstat.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky_solve,
    sandwich,
)

from .dynamic_calibration import FilterCovariance, fir_filter_covariance
from .spectral import SecondOrderSensor

__all__ = [
    "DeconvolutionFilterDesign",
    "FilterCoefficientUncertainty",
    "InputErrorBudget",
    "SensorResponse",
    "aligned_reference",
    "butterworth_lowpass",
    "design_deconvolution_filter",
    "filter_coefficient_uncertainty",
    "frequency_grid",
    "input_error_budget",
    "rational_sensor_response",
    "second_order_sensor_response",
]

_PIVOT_FLOOR = 1e-12
_RESPONSE_FLOOR = 1e-9
_SYMMETRY_TOLERANCE = 1e-10
_INTEGER_TOLERANCE = 1e-12


@dataclass(frozen=True)
class SensorResponse:
    """Frequency response of a sensor with its logarithmic derivatives.

    Attributes:
        frequencies: Frequencies in radians per sample, in ``[0, pi]``.
        response: ``H(w_i)``, one complex value per frequency.
        log_derivatives: ``dlnH / d theta_j`` at ``w_i``; one row per
            frequency, one entry per parameter.
        parameters: Names of the parameters in the order of the columns.

    References:
        [EQ-MEAS-SIG-161].

    """

    frequencies: Vector
    response: tuple[complex, ...]
    log_derivatives: tuple[tuple[complex, ...], ...]
    parameters: tuple[str, ...]


@dataclass(frozen=True)
class DeconvolutionFilterDesign:
    """A least-squares FIR deconvolution filter with its fit diagnostics.

    Attributes:
        coefficients: Taps ``g_0 .. g_N``.
        order: ``N``.
        delay: Delay ``d`` of the target in samples.
        frequencies: Grid ``w_i`` in radians per sample.
        weights: Positive weights ``q_i``.
        lowpass: Real low-pass magnitudes ``L_i`` of the target.
        sensor_response: ``H(w_i)``.
        target: ``D_i = L_i e^{-j w_i d} / H_i`` (zero where ``L_i`` is zero).
        response: Achieved response ``G(w_i)``.
        weighted_residual: ``sum q_i |G_i - D_i|^2`` computed directly.
        normal_equation_minimum: ``sum q_i |D_i|^2 - r' g`` from the normal
            equations; it equals ``weighted_residual`` up to rounding.
        target_energy: ``sum q_i |D_i|^2``.
        noise_gain: ``sum g_k^2``, the variance of the output of the filter
            for unit-variance white input noise.
        normal_matrix: ``M``.
        right_hand_side: ``r``.

    References:
        [EQ-MEAS-SIG-160], [EQ-MEAS-SIG-163].

    """

    coefficients: Vector
    order: int
    delay: float
    frequencies: Vector
    weights: Vector
    lowpass: Vector
    sensor_response: tuple[complex, ...]
    target: tuple[complex, ...]
    response: tuple[complex, ...]
    weighted_residual: float
    normal_equation_minimum: float
    target_energy: float
    noise_gain: float
    normal_matrix: Matrix
    right_hand_side: Vector

    @property
    def relative_residual(self) -> float:
        """Return ``weighted_residual / target_energy`` (zero for a zero target).

        Returns:
            The share of the target energy that the filter does not follow.

        References:
            [EQ-MEAS-SIG-163].

        """
        if self.target_energy == 0.0:
            return 0.0
        return self.weighted_residual / self.target_energy


@dataclass(frozen=True)
class FilterCoefficientUncertainty:
    """First-order uncertainty of the taps from the sensor parameters.

    Attributes:
        jacobian: ``dg_k / d theta_j``, one row per tap.
        covariance: ``J S_theta J'``.

    References:
        [EQ-MEAS-SIG-161].

    """

    jacobian: Matrix
    covariance: Matrix

    @property
    def standard_uncertainties(self) -> Vector:
        """Return the square roots of the diagonal of the covariance.

        Returns:
            One standard uncertainty per tap.

        References:
            [EQ-MEAS-SIG-161].

        """
        return tuple(
            math.sqrt(max(row[i], 0.0)) for i, row in enumerate(self.covariance)
        )


@dataclass(frozen=True)
class InputErrorBudget:
    """Mean squared error of an estimated input split into its parts.

    Attributes:
        estimate: Filter output from the supplied record (valid samples).
        reference: The values the estimate should equal.
        bias: ``estimate - reference``.
        noise_variance: Diagonal of the covariance from the data noise.
        coefficient_variance: Diagonal of the covariance from the taps.
        mean_squared_error: ``bias^2 + noise_variance + coefficient_variance``
            per sample.
        rms_bias: Root mean square of the bias.
        rms_noise: Root mean square standard uncertainty from the data noise.
        rms_coefficient: The same for the taps.
        rms_error: Root of the mean of ``mean_squared_error``; its square is
            the sum of the three squared parts.
        covariance: The :class:`FilterCovariance` the variances come from.

    References:
        [EQ-MEAS-SIG-162].

    """

    estimate: Vector
    reference: Vector
    bias: Vector
    noise_variance: Vector
    coefficient_variance: Vector
    mean_squared_error: Vector
    rms_bias: float
    rms_noise: float
    rms_coefficient: float
    rms_error: float
    covariance: FilterCovariance


def _frequencies(values: Sequence[float]) -> Vector:
    """Return a validated frequency grid in ``[0, pi]``.

    Args:
        values: Frequencies in radians per sample.

    Returns:
        The grid as a tuple of floats.

    Raises:
        ValueError: If the grid is empty or a value is outside ``[0, pi]``.

    References:
        [EQ-MEAS-SIG-160]. No mathematical equation is evaluated.

    """
    grid = as_vector(values, name="frequencies")
    if not grid:
        raise ValueError("frequencies must not be empty")
    if any(w < 0.0 or w > math.pi for w in grid):
        raise ValueError("frequencies must lie in [0, pi] radians per sample")
    return grid


def frequency_grid(count: int) -> Vector:
    """Return ``count`` equally spaced midpoints of ``(0, pi)``.

    ``w_i = pi (i + 1/2) / count``; the endpoints ``0`` and ``pi`` are not
    used, so every point has the same weight in the midpoint rule.

    Args:
        count: Number of grid points, at least one.

    Returns:
        The frequencies in radians per sample.

    Raises:
        ValueError: If ``count`` is below one.

    Equation:
        [EQ-MEAS-SIG-160].

    References:
        [EQ-MEAS-SIG-160].

    """
    if count < 1:
        raise ValueError("count must be at least one")
    return tuple(math.pi * (i + 0.5) / count for i in range(count))


def butterworth_lowpass(
    frequencies: Sequence[float], cutoff: float, order: int
) -> Vector:
    """Return the Butterworth magnitude ``1 / sqrt(1 + (w / w_c)^(2 p))``.

    A real, zero-phase magnitude; the delay of the design carries the phase.
    The Butterworth magnitude is classical and was not read here.

    Args:
        frequencies: Frequencies in radians per sample.
        cutoff: The half-power angular frequency ``w_c`` in ``(0, pi]``.
        order: The exponent ``p``, a positive integer.

    Returns:
        One magnitude per frequency, in ``(0, 1]``.

    Raises:
        ValueError: If the cutoff is outside ``(0, pi]`` or ``order`` is
            below one.

    Equation:
        [EQ-MEAS-SIG-160].

    References:
        [EQ-MEAS-SIG-160].

    """
    grid = _frequencies(frequencies)
    wc = require_finite_real(cutoff, name="cutoff")
    if not 0.0 < wc <= math.pi:
        raise ValueError("cutoff must lie in (0, pi]")
    if order < 1:
        raise ValueError("order must be at least one")
    return tuple(1.0 / math.sqrt(1.0 + (w / wc) ** (2 * order)) for w in grid)


def rational_sensor_response(
    numerator: Sequence[float],
    denominator: Sequence[float],
    frequencies: Sequence[float],
) -> SensorResponse:
    """Return the response of ``B(z) / A(z)`` and its log-derivatives.

    ``B = sum_m b_m z^-m`` and ``A = 1 + sum_(m >= 1) a_m z^-m`` on
    ``z = e^{jw}``. The parameters are ``(b_0 .. b_p, a_1 .. a_q)`` and
    ``dlnH / d b_m = e^{-jwm} / B``, ``dlnH / d a_m = -e^{-jwm} / A``.

    Args:
        numerator: ``b_0 .. b_p``.
        denominator: ``(1, a_1 .. a_q)``; the first entry must be exactly one.
        frequencies: Grid in radians per sample.

    Returns:
        The :class:`SensorResponse`.

    Raises:
        ValueError: If the denominator is not monic, ``A`` vanishes at a grid
            point or ``B`` is within ``1e-9`` of its coefficient scale of
            zero at one (the logarithmic derivative is then undefined).

    Equation:
        [EQ-MEAS-SIG-161].

    References:
        [EQ-MEAS-SIG-161].

    """
    b = as_vector(numerator, name="numerator")
    a = as_vector(denominator, name="denominator")
    grid = _frequencies(frequencies)
    if a[0] != 1.0:
        raise ValueError("denominator[0] must be exactly 1 (monic form)")
    scale_b = math.fsum(abs(v) for v in b)
    scale_a = math.fsum(abs(v) for v in a)
    values: list[complex] = []
    rows: list[tuple[complex, ...]] = []
    for w in grid:
        num = sum(v * cmath.exp(-1j * w * m) for m, v in enumerate(b))
        den = sum(v * cmath.exp(-1j * w * m) for m, v in enumerate(a))
        if abs(den) <= _RESPONSE_FLOOR * scale_a:
            raise ValueError("denominator vanishes at a grid frequency")
        if abs(num) <= _RESPONSE_FLOOR * scale_b:
            raise ValueError("numerator vanishes at a grid frequency")
        values.append(num / den)
        rows.append(
            tuple(cmath.exp(-1j * w * m) / num for m in range(len(b)))
            + tuple(-cmath.exp(-1j * w * m) / den for m in range(1, len(a)))
        )
    names = tuple(f"b{m}" for m in range(len(b))) + tuple(
        f"a{m}" for m in range(1, len(a))
    )
    return SensorResponse(grid, tuple(values), tuple(rows), names)


def second_order_sensor_response(
    sensor: SecondOrderSensor, frequencies: Sequence[float], sampling_rate: float
) -> SensorResponse:
    """Return the response of a second-order sensor and its log-derivatives.

    The continuous response ``H(j W) = K wn^2 / P``, ``P = wn^2 - W^2 +
    2 j zeta wn W``, is read at ``W = w * sampling_rate`` (angular frequency
    in rad/s for ``w`` in rad/sample); the effect of sampling the output is
    not modelled, so the inputs are taken band-limited. The parameters are
    ``(omega_n, zeta, gain)`` with ``dlnH / dK = 1 / K``,
    ``dlnH / d wn = 2 / wn - (2 wn + 2 j zeta W) / P`` and
    ``dlnH / d zeta = -2 j wn W / P``.

    Args:
        sensor: The sensor.
        frequencies: Grid in radians per sample.
        sampling_rate: Samples per second, positive.

    Returns:
        The :class:`SensorResponse`.

    Raises:
        ValueError: If the sampling rate is not positive or the gain is zero.

    Equation:
        [EQ-MEAS-SIG-161].

    References:
        [EQ-MEAS-SIG-161], [EQ-MEAS-SIG-015].

    """
    grid = _frequencies(frequencies)
    fs = require_finite_real(sampling_rate, name="sampling_rate")
    if fs <= 0.0:
        raise ValueError("sampling_rate must be positive")
    if sensor.gain == 0.0:
        raise ValueError("the sensor gain must not be zero")
    wn, zeta, gain = sensor.omega_n, sensor.zeta, sensor.gain
    values: list[complex] = []
    rows: list[tuple[complex, ...]] = []
    for w in grid:
        big_w = w * fs
        pole = complex(wn * wn - big_w * big_w, 2.0 * zeta * wn * big_w)
        values.append(sensor.frequency_response(big_w / (2.0 * math.pi)))
        rows.append(
            (
                2.0 / wn - complex(2.0 * wn, 2.0 * zeta * big_w) / pole,
                -2j * wn * big_w / pole,
                complex(1.0 / gain),
            )
        )
    return SensorResponse(grid, tuple(values), tuple(rows), ("omega_n", "zeta", "gain"))


def _factor(matrix: Matrix) -> Matrix:
    """Return the Cholesky factor, refusing a pivot below the module floor.

    Args:
        matrix: Symmetric matrix.

    Returns:
        The lower factor padded with zeros above the diagonal.

    Raises:
        ValueError: If a pivot square is not above ``1e-12`` times the
            diagonal entry of the matrix at the same position.

    References:
        [EQ-MEAS-SIG-160]. No mathematical equation is evaluated.

    """
    size = len(matrix)
    rows: list[list[float]] = []
    for r in range(size):
        current: list[float] = []
        for c in range(r):
            partial = math.fsum(
                x * y for x, y in zip(current, rows[c][:c], strict=True)
            )
            current.append((matrix[r][c] - partial) / rows[c][c])
        remainder = matrix[r][r] - math.fsum(x * x for x in current)
        if not remainder > _PIVOT_FLOOR * matrix[r][r]:
            raise ValueError(
                "the normal matrix is singular to the module threshold "
                "(grid too coarse or too narrow for the filter order)"
            )
        current.append(math.sqrt(remainder))
        rows.append(current)
    return tuple(tuple(c) + (0.0,) * (size - i - 1) for i, c in enumerate(rows))


def _target(
    response: Sequence[complex], frequencies: Vector, delay: float, low: Vector
) -> tuple[complex, ...]:
    """Return ``D_i = L_i e^{-j w_i d} / H_i`` and refuse a vanishing ``H_i``.

    Args:
        response: ``H_i``.
        frequencies: ``w_i``.
        delay: ``d``.
        low: ``L_i``.

    Returns:
        The target values, zero where ``L_i`` is zero.

    Raises:
        ValueError: If ``|H_i|`` is at most ``1e-9`` times the largest
            modulus at a point where ``L_i`` is not zero.

    Equation:
        [EQ-MEAS-SIG-160].

    References:
        [EQ-MEAS-SIG-160].

    """
    peak = max(abs(h) for h in response)
    if peak == 0.0:
        raise ValueError("the sensor response is zero on the whole grid")
    out: list[complex] = []
    for w, h, level in zip(frequencies, response, low, strict=True):
        if level == 0.0:
            out.append(0j)
            continue
        if abs(h) <= _RESPONSE_FLOOR * peak:
            raise ValueError(
                "the sensor response vanishes at a grid frequency where the "
                "low-pass is not zero; lower the cutoff"
            )
        out.append(level * cmath.exp(-1j * w * delay) / h)
    return tuple(out)


def design_deconvolution_filter(
    frequencies: Sequence[float],
    response: Sequence[complex],
    order: int,
    delay: float = 0.0,
    *,
    weights: Sequence[float] | None = None,
    lowpass: Sequence[float] | None = None,
) -> DeconvolutionFilterDesign:
    """Return the least-squares FIR approximation of the delayed inverse.

    Minimizes ``sum_i q_i |G(w_i) - D(w_i)|^2`` over real taps
    ``g_0 .. g_N`` with ``D = L e^{-jwd} / H``. With ``A_ik = e^{-j w_i k}``
    the real problem is ``min || sqrt(q) (Re and Im of A g - D) ||``; its
    normal equations are ``M g = r`` with ``M_kl = sum q_i cos(w_i (k - l))``
    and ``r_k = sum q_i Re(e^{j w_i k} D_i)``, and the minimum is
    ``sum q |D|^2 - r' g``.

    Args:
        frequencies: Grid in radians per sample, in ``[0, pi]``.
        response: Sampled sensor response ``H(w_i)``.
        order: Filter order ``N`` (``N + 1`` taps), non-negative.
        delay: Delay ``d`` in samples, non-negative.
        weights: Positive weights ``q_i``; default all one.
        lowpass: Non-negative real magnitudes ``L_i``; default all one.

    Returns:
        The :class:`DeconvolutionFilterDesign`.

    Raises:
        ValueError: If a shape or value is invalid, the target is undefined
            (see the module docstring) or the normal matrix is singular to the
            module threshold.

    Equation:
        [EQ-MEAS-SIG-160], [EQ-MEAS-SIG-163].

    References:
        [EQ-MEAS-SIG-160], [EQ-MEAS-SIG-163].

    """
    grid = _frequencies(frequencies)
    count = len(grid)
    h = tuple(complex(v) for v in response)
    if len(h) != count:
        raise ValueError("response must have one value per frequency")
    if order < 0:
        raise ValueError("order must be non-negative")
    d = require_finite_real(delay, name="delay")
    if d < 0.0:
        raise ValueError("delay must be non-negative")
    q = (1.0,) * count if weights is None else as_vector(weights, name="weights")
    if len(q) != count or any(v <= 0.0 for v in q):
        raise ValueError("weights must be positive, one per frequency")
    low = (1.0,) * count if lowpass is None else as_vector(lowpass, name="lowpass")
    if len(low) != count or any(v < 0.0 for v in low):
        raise ValueError("lowpass must be non-negative, one per frequency")
    target = _target(h, grid, d, low)
    taps = order + 1
    cosines = tuple(
        math.fsum(qi * math.cos(w * tau) for qi, w in zip(q, grid, strict=True))
        for tau in range(taps)
    )
    normal = tuple(tuple(cosines[abs(k - m)] for m in range(taps)) for k in range(taps))
    rhs = tuple(
        math.fsum(
            qi * (cmath.exp(1j * w * k) * di).real
            for qi, w, di in zip(q, grid, target, strict=True)
        )
        for k in range(taps)
    )
    g = cholesky_solve(_factor(normal), rhs)
    achieved = tuple(
        sum(gk * cmath.exp(-1j * w * k) for k, gk in enumerate(g)) for w in grid
    )
    energy = math.fsum(qi * abs(di) ** 2 for qi, di in zip(q, target, strict=True))
    residual = math.fsum(
        qi * abs(gi - di) ** 2 for qi, gi, di in zip(q, achieved, target, strict=True)
    )
    minimum = energy - math.fsum(r * c for r, c in zip(rhs, g, strict=True))
    return DeconvolutionFilterDesign(
        coefficients=g,
        order=order,
        delay=d,
        frequencies=grid,
        weights=q,
        lowpass=low,
        sensor_response=h,
        target=target,
        response=achieved,
        weighted_residual=residual,
        normal_equation_minimum=minimum,
        target_energy=energy,
        noise_gain=math.fsum(c * c for c in g),
        normal_matrix=normal,
        right_hand_side=rhs,
    )


def filter_coefficient_uncertainty(
    design: DeconvolutionFilterDesign,
    log_derivatives: Sequence[Sequence[complex]],
    parameter_covariance: Sequence[Sequence[float]],
) -> FilterCoefficientUncertainty:
    """Propagate the covariance of the sensor parameters to the taps.

    The matrix ``M`` and the weights do not depend on the sensor, so
    ``dg / d theta_j = M^-1 dr / d theta_j`` with
    ``dr_k / d theta_j = -sum_i q_i Re(e^{j w_i k} D_i dlnH_i / d theta_j)``.
    The covariance of the taps is ``J S_theta J'``. This is the first-order
    (linearized) statement only.

    Args:
        design: A design made from the same sensor response.
        log_derivatives: ``dlnH / d theta_j`` per frequency (rows) and
            parameter (columns), as in :class:`SensorResponse`.
        parameter_covariance: Covariance ``S_theta`` of the parameters,
            symmetric within ``1e-10`` of its largest entry.

    Returns:
        The :class:`FilterCoefficientUncertainty`.

    Raises:
        ValueError: If a shape is wrong, the covariance is not symmetric or
            has a negative variance, or the normal matrix is singular to the
            module threshold.

    Equation:
        [EQ-MEAS-SIG-161].

    References:
        [EQ-MEAS-SIG-161], [REF-JCGM-100-2008].

    """
    count = len(design.frequencies)
    if len(log_derivatives) != count:
        raise ValueError("log_derivatives needs one row per frequency")
    width = len(log_derivatives[0])
    if width < 1 or any(len(row) != width for row in log_derivatives):
        raise ValueError("log_derivatives rows must have equal, positive length")
    cov = as_matrix(parameter_covariance, name="parameter_covariance", square=True)
    if len(cov) != width:
        raise ValueError(f"parameter_covariance must be {width} by {width}")
    scale = max(abs(v) for row in cov for v in row)
    for i in range(width):
        if cov[i][i] < 0.0:
            raise ValueError("parameter_covariance has a negative variance")
        for j in range(i + 1, width):
            if abs(cov[i][j] - cov[j][i]) > _SYMMETRY_TOLERANCE * scale:
                raise ValueError("parameter_covariance must be symmetric")
    lower = _factor(design.normal_matrix)
    taps = design.order + 1
    columns: list[Vector] = []
    for j in range(width):
        drhs = tuple(
            -math.fsum(
                qi * (cmath.exp(1j * w * k) * di * row[j]).real
                for qi, w, di, row in zip(
                    design.weights,
                    design.frequencies,
                    design.target,
                    log_derivatives,
                    strict=True,
                )
            )
            for k in range(taps)
        )
        columns.append(cholesky_solve(lower, drhs))
    jac = tuple(tuple(columns[j][k] for j in range(width)) for k in range(taps))
    return FilterCoefficientUncertainty(jac, sandwich(jac, cov))


def aligned_reference(
    design: DeconvolutionFilterDesign, true_input: Sequence[float]
) -> Vector:
    """Return the true input aligned with the valid outputs of the filter.

    Output ``n`` of the filter estimates ``x_(n - d)``; the valid outputs
    start at ``n = N``, so the reference is ``x_(N + m - d)`` for
    ``m = 0 .. len - N - 1``.

    Args:
        design: The design, whose delay must be a whole number of samples
            not above the order.
        true_input: The true input samples ``x_0, x_1, ...``.

    Returns:
        The reference values.

    Raises:
        ValueError: If the delay is not a whole number, exceeds the order or
            the record is not longer than the order.

    Equation:
        [EQ-MEAS-SIG-162].

    References:
        [EQ-MEAS-SIG-162].

    """
    x = as_vector(true_input, name="true_input")
    shift = round(design.delay)
    if abs(design.delay - shift) > _INTEGER_TOLERANCE:
        raise ValueError("the delay must be a whole number of samples")
    if shift > design.order:
        raise ValueError("the delay must not exceed the filter order")
    if len(x) <= design.order:
        raise ValueError("the record must be longer than the filter order")
    return tuple(x[design.order + m - shift] for m in range(len(x) - design.order))


def input_error_budget(
    design: DeconvolutionFilterDesign,
    measured: Sequence[float],
    reference: Sequence[float],
    noise_covariance: Sequence[Sequence[float]],
    *,
    coefficient_covariance: Sequence[Sequence[float]] | None = None,
) -> InputErrorBudget:
    """Split the error of the estimated input into bias, noise and taps.

    The filter is applied to ``measured`` in valid mode through
    :func:`probstat.measurement.dynamic_calibration.fir_filter_covariance`
    with the data covariance and, when given, the covariance of the taps. For
    a budget of the expected error pass the noise-free record as ``measured``:
    the bias is then ``estimate - reference`` of that record and the tap
    Jacobian is taken at it.

    Args:
        design: The design.
        measured: Sensor output samples ``y_0 .. y_(M-1)``.
        reference: Values the estimate should equal, one per valid output
            (see :func:`aligned_reference`).
        noise_covariance: ``M`` by ``M`` covariance of the data noise.
        coefficient_covariance: Optional covariance of the taps (for example
            from :func:`filter_coefficient_uncertainty`).

    Returns:
        The :class:`InputErrorBudget`.

    Raises:
        ValueError: If a shape is wrong.

    Equation:
        [EQ-MEAS-SIG-162].

    References:
        [EQ-MEAS-SIG-162], [EQ-MEAS-SIG-021].

    """
    result = fir_filter_covariance(
        design.coefficients,
        measured,
        noise_covariance,
        coefficient_covariance=coefficient_covariance,
        mode="valid",
    )
    ref = as_vector(reference, name="reference")
    if len(ref) != len(result.output):
        raise ValueError("reference needs one value per valid output")
    bias = tuple(e - r for e, r in zip(result.output, ref, strict=True))
    noise_var = tuple(row[i] for i, row in enumerate(result.input_covariance))
    coef_var = tuple(row[i] for i, row in enumerate(result.coefficient_covariance))
    mse = tuple(
        b * b + n + c for b, n, c in zip(bias, noise_var, coef_var, strict=True)
    )
    count = len(bias)
    return InputErrorBudget(
        estimate=result.output,
        reference=ref,
        bias=bias,
        noise_variance=noise_var,
        coefficient_variance=coef_var,
        mean_squared_error=mse,
        rms_bias=math.sqrt(math.fsum(b * b for b in bias) / count),
        rms_noise=math.sqrt(math.fsum(noise_var) / count),
        rms_coefficient=math.sqrt(math.fsum(coef_var) / count),
        rms_error=math.sqrt(math.fsum(mse) / count),
        covariance=result,
    )
