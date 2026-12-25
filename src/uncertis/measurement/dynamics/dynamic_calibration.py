"""Filter covariance, dynamic calibration of a second-order sensor and deconvolution.

This module adds three items of work package 10 to
:mod:`uncertis.measurement.signal.spectral` and
:mod:`uncertis.measurement.signal.signal`:

- the exact output covariance of an FIR filter and of a first- or
  second-order IIR filter written as a state-space recursion, given the full
  covariance of the input signal, with the uncertainty of the filter
  coefficients propagated to first order [EQ-MEAS-SIG-021],
  [EQ-MEAS-SIG-022];
- dynamic calibration of a second-order sensor, that is the natural
  frequency, the damping ratio and the static gain with their covariance,
  from a measured step response or from sinusoidal gain and phase data
  [EQ-MEAS-SIG-023];
- Tikhonov-regularized deconvolution of a known linear sensor: the estimate,
  its sampling covariance, the resolution matrix and the regularization bias
  as separate quantities, the parameter chosen by the discrepancy principle
  or by generalized cross-validation in whitened units, and the exact inverse
  of the first-order sensor as the closed-form reference
  [EQ-MEAS-SIG-024], [EQ-MEAS-SIG-025].

Conventions. Samples are indexed ``n = 0 .. N - 1`` at a uniform spacing and
a filter is causal: ``y_n`` depends on ``x_m`` with ``m <= n``. The signal
before ``n = 0`` is zero (zero boundary), so the first outputs are a
transient; ``mode="valid"`` of the FIR routine drops them. The filter
``y_n = sum_k b_k x_(n-k) - sum_j a_j y_(n-j)`` has the denominator
``(1, a_1, a_2)`` and the numerator ``(b_0, b_1, ...)``. The sampled output of
a held-input sensor is taken at the end of the interval, so that
``y_n`` contains ``x_n`` (``b_0 != 0``); the operator of a deconvolution is
then square and lower triangular with a non-zero diagonal. Phases are in
radians and negative for a lag; frequencies are in hertz unless a name says
``omega``. The coefficient errors are taken independent of the signal errors;
the covariance of a coefficient vector is a full matrix over the numerator
followed by ``a_1 .. a_n``. A filter is never stabilized: an unstable
denominator is flagged and the covariance is still returned.

Complexity and memory. The filter matrix is dense: ``O(N^2)`` memory and
``O(N^2 n)`` work for an order-``n`` filter; ``max_samples`` (default 2000)
refuses larger records. The calibration fits cost one residual evaluation per
data point and parameter; the deconvolution costs ``O(N^3)`` for the
covariance and the resolution matrix. The code is pure Python and no
performance claim is made. Nothing here claims a reconstruction outside the
sampled band or beyond what the regularized estimate resolves.

References:
    [EQ-MEAS-SIG-021], [EQ-MEAS-SIG-022], [EQ-MEAS-SIG-023],
    [EQ-MEAS-SIG-024], [EQ-MEAS-SIG-025].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least, known_number
from uncertis.inverse.linear.regularization import (
    discrepancy_principle,
    generalized_cross_validation,
    tikhonov,
)
from uncertis.measurement._shared import add as _add
from uncertis.measurement.dynamics._shared import wrap as _wrap
from uncertis.measurement.signal.signal import zoh_first_order
from uncertis.measurement.signal.spectral import SecondOrderSensor
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    inverse_spd,
    matmul,
    matvec,
    sandwich,
    solve_lower,
    transpose,
)
from uncertis.numerics.optimize import least_squares

__all__ = [
    "Deconvolution",
    "DynamicCalibrationFit",
    "FilterCovariance",
    "calibrate_second_order_frequency",
    "calibrate_second_order_step",
    "convolution_matrix",
    "deconvolution_penalty",
    "filter_matrix",
    "fir_filter_covariance",
    "first_order_exact_inverse",
    "iir_filter_covariance",
    "tikhonov_deconvolution",
]

_SYMMETRY_TOLERANCE = 1e-10
_MAX_ORDER = 2


@_equation("EQ-MEAS-SIG-021")
def _covariance(values: Sequence[Sequence[float]], size: int, name: str) -> Matrix:
    """Return a validated symmetric covariance matrix of the given size.

    Args:
        values: Rows of the matrix.
        size: Required number of rows and columns.
        name: Argument name for error messages.

    Returns:
        The matrix as a tuple of float rows.

    Raises:
        ValueError: If the shape is wrong, the matrix is not symmetric within
            ``1e-10`` of its largest entry, or a variance is negative.

    References:
        [EQ-MEAS-SIG-021]. No mathematical equation is evaluated.

    """
    matrix = as_matrix(values, name=name, square=True)
    if len(matrix) != size:
        raise ValueError(f"{name} must be {size} by {size}")
    scale = max(abs(v) for row in matrix for v in row)
    for i in range(size):
        if matrix[i][i] < 0.0:
            raise ValueError(f"{name} has a negative variance")
        for j in range(i + 1, size):
            if abs(matrix[i][j] - matrix[j][i]) > _SYMMETRY_TOLERANCE * scale:
                raise ValueError(f"{name} must be symmetric")
    return matrix


@_equation("EQ-MEAS-SIG-021")
def _zero_matrix(rows: int, cols: int) -> Matrix:
    """Return a ``rows`` by ``cols`` matrix of zeros.

    Args:
        rows: Number of rows.
        cols: Number of columns.

    Returns:
        The zero matrix.

    References:
        [EQ-MEAS-SIG-021]. No mathematical equation is evaluated.

    """
    return tuple((0.0,) * cols for _ in range(rows))


@_equation("EQ-MEAS-SIG-021")
def _check_samples(size: int, max_samples: int) -> None:
    """Refuse a record whose dense filter matrix would be too large.

    Args:
        size: Number of samples.
        max_samples: Largest accepted number of samples.

    Raises:
        ValueError: If ``size`` exceeds ``max_samples``.

    References:
        [EQ-MEAS-SIG-021]. No mathematical equation is evaluated.

    """
    if size > max_samples:
        raise ValueError(
            f"{size} samples exceed max_samples = {max_samples}: the dense filter "
            "matrix needs O(N^2) memory"
        )


@dataclass(frozen=True)
class FilterCovariance:
    """Output of a filter with its covariance and the parts that make it up.

    Attributes:
        output: Filter output ``y``, one value per retained sample.
        covariance: Total output covariance
            ``H S_x H' + Phi P_0 Phi' + J S_theta J'``.
        input_covariance: The part ``H S_x H'`` from the signal.
        coefficient_covariance: The part ``J S_theta J'`` from the
            coefficients (zero when none was supplied).
        initial_covariance: The part ``Phi P_0 Phi'`` from the initial state
            (zero for an FIR filter or a known initial state).
        filter_matrix: ``H``, the rows of the retained outputs.
        coefficient_jacobian: ``J = dy / d theta`` at the signal and the
            coefficients, one column per coefficient.
        poles: Poles of the denominator (empty for an FIR filter).
        stable: Whether every pole lies strictly inside the unit circle.
        start_index: Index of the first retained output in the full record.

    References:
        [EQ-MEAS-SIG-021], [EQ-MEAS-SIG-022].

    """

    output: Vector
    covariance: Matrix
    input_covariance: Matrix
    coefficient_covariance: Matrix
    initial_covariance: Matrix
    filter_matrix: Matrix
    coefficient_jacobian: Matrix
    poles: tuple[complex, ...]
    stable: bool
    start_index: int

    @property
    @_equation("EQ-MEAS-SIG-021")
    def standard_uncertainties(self) -> Vector:
        """Return the square roots of the diagonal of the total covariance.

        Returns:
            One standard uncertainty per retained output.

        References:
            [EQ-MEAS-SIG-021].

        """
        return tuple(
            math.sqrt(max(row[i], 0.0)) for i, row in enumerate(self.covariance)
        )


@_equation("EQ-MEAS-SIG-021")
@_scientific_method(
    "uncertis.convolution_matrix",
    operation="measurement.signal.causal_convolution_operator",
)
def convolution_matrix(
    impulse_response: Sequence[float], size: int, rows: int | None = None
) -> Matrix:
    """Return the lower-triangular Toeplitz matrix of an impulse response.

    ``H[i][j] = h[i - j]`` for ``0 <= i - j < len(h)`` and zero otherwise, so
    that ``H x`` is the causal convolution with zero signal before the start.

    Args:
        impulse_response: ``h_0, h_1, ...``.
        size: Number of input samples (columns).
        rows: Number of output samples; defaults to ``size``.

    Returns:
        The ``rows`` by ``size`` matrix.

    Raises:
        ValueError: If ``size`` or ``rows`` is not positive.

    Equation:
        [EQ-MEAS-SIG-021].

    References:
        [EQ-MEAS-SIG-021].

    """
    h = as_vector(impulse_response, name="impulse_response")
    n_out = size if rows is None else rows
    if size < 1 or n_out < 1:
        raise ValueError("size and rows must be positive")
    return tuple(
        tuple(h[i - j] if 0 <= i - j < len(h) else 0.0 for j in range(size))
        for i in range(n_out)
    )


@_equation("EQ-MEAS-SIG-022")
def _denominator(denominator: Sequence[float]) -> Vector:
    """Return the tail ``(a_1 .. a_n)`` of a monic denominator of order 0 to 2.

    Args:
        denominator: ``(1, a_1, ..., a_n)``.

    Returns:
        ``(a_1, ..., a_n)``.

    Raises:
        ValueError: If the first entry is not exactly one or the order
            exceeds two.

    References:
        [EQ-MEAS-SIG-022]. No mathematical equation is evaluated.

    """
    den = as_vector(denominator, name="denominator")
    if den[0] != 1.0:
        raise ValueError("denominator[0] must be exactly 1 (monic form)")
    if len(den) - 1 > _MAX_ORDER:
        raise ValueError("only first- and second-order denominators are supported")
    return den[1:]


@_equation("EQ-MEAS-SIG-022")
def _poles(tail: Vector) -> tuple[complex, ...]:
    """Return the roots of ``z^n + a_1 z^(n-1) + ... + a_n``.

    Args:
        tail: ``(a_1, ..., a_n)`` with ``n`` at most two.

    Returns:
        The poles, none for ``n = 0``.

    References:
        [EQ-MEAS-SIG-022].

    """
    if not tail:
        return ()
    if len(tail) == 1:
        return (complex(-tail[0]),)
    a1, a2 = tail
    root = cmath.sqrt(a1 * a1 - 4.0 * a2)
    return ((-a1 + root) / 2.0, (-a1 - root) / 2.0)


@_equation("EQ-MEAS-SIG-022")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
def _iir_matrix(numerator: Vector, tail: Vector, size: int) -> Matrix:
    """Return ``H`` built row by row from the state-space recursion.

    State ``s`` of dimension ``n`` (transposed direct form II):
    ``y_t = b_0 x_t + s_t[0]`` and
    ``s_(t+1)[i] = b_(i+1) x_t - a_(i+1) y_t + s_t[i+1]``. Each state
    component is kept as its row of dependence on the whole input, so that
    row ``t`` of ``H`` is ``b_0 e_t + S_t[0]``.

    Args:
        numerator: ``(b_0, ...)`` with at most ``n + 1`` entries.
        tail: ``(a_1, ..., a_n)``.
        size: Number of samples.

    Returns:
        The ``size`` by ``size`` lower-triangular matrix.

    Raises:
        ValueError: If the numerator is longer than ``n + 1``.

    Equation:
        [EQ-MEAS-SIG-022].

    References:
        [EQ-MEAS-SIG-022], [REF-LINK-ELSTER-2009].

    """
    n = len(tail)
    if len(numerator) > n + 1:
        raise ValueError("numerator longer than the order of the denominator + 1")
    b = list(numerator) + [0.0] * (n + 1 - len(numerator))
    state = [[0.0] * size for _ in range(n)]
    rows: list[Vector] = []
    for t in range(size):
        first = list(state[0]) if n else [0.0] * size
        first[t] += b[0]
        rows.append(tuple(first))
        new_state: list[list[float]] = []
        for i in range(n):
            nxt = list(state[i + 1]) if i + 1 < n else [0.0] * size
            row_i = nxt
            coefficient = b[i + 1] - tail[i] * b[0]
            row_i[t] += coefficient
            for j in range(size):
                row_i[j] -= tail[i] * state[0][j]
            new_state.append(row_i)
        state = new_state
    return tuple(rows)


@_equation("EQ-MEAS-SIG-021")
@_equation("EQ-MEAS-SIG-022")
@_scientific_method(
    "uncertis.filter_matrix", operation="measurement.dynamics.linear_filter_operator"
)
def filter_matrix(
    numerator: Sequence[float], denominator: Sequence[float], size: int
) -> Matrix:
    """Return the causal filter matrix ``H`` with ``y = H x`` for zero initial state.

    A denominator ``(1,)`` is an FIR filter and gives the Toeplitz matrix of
    the taps; a first- or second-order denominator is evaluated by the
    state-space recursion of :func:`iir_filter_covariance`, with no use of the
    impulse response.

    Args:
        numerator: ``(b_0, b_1, ...)``.
        denominator: ``(1, a_1, ..., a_n)`` with ``n`` at most two.
        size: Number of samples.

    Returns:
        The ``size`` by ``size`` lower-triangular matrix.

    Raises:
        ValueError: If the denominator is not monic of order at most two or
            ``size`` is not positive.

    Equation:
        [EQ-MEAS-SIG-022].

    References:
        [EQ-MEAS-SIG-021], [EQ-MEAS-SIG-022].

    """
    if size < 1:
        raise ValueError("size must be positive")
    num = as_vector(numerator, name="numerator")
    tail = _denominator(denominator)
    if not tail:
        return convolution_matrix(num, size)
    return _iir_matrix(num, tail, size)


@_equation("EQ-MEAS-SIG-021")
@_source("REF-ELSTER-LINK-2008", where=None, relation="background")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.fir_filter_covariance",
    operation="measurement.dynamics.filter_uncertainty_propagation",
)
def fir_filter_covariance(
    coefficients: Sequence[float],
    signal: Sequence[float],
    signal_covariance: Sequence[Sequence[float]],
    *,
    coefficient_covariance: Sequence[Sequence[float]] | None = None,
    mode: str = "same",
    max_samples: int = 2000,
) -> FilterCovariance:
    """Apply an FIR filter to a signal and return the exact output covariance.

    ``y_n = sum_(k=0)^(L-1) b_k x_(n-k)`` with zero signal before the start.
    With the full signal covariance ``S_x`` and the coefficient covariance
    ``S_b`` the covariance is ``B S_x B' + J S_b J'`` where ``B`` is the
    Toeplitz matrix of the taps and ``J[n][k] = x_(n-k)`` the Jacobian with
    respect to the taps; the signal and the taps are taken independent, so the
    second term is the first-order contribution of the coefficients.

    Args:
        coefficients: Taps ``b_0 .. b_(L-1)``.
        signal: Samples ``x_0 .. x_(N-1)``.
        signal_covariance: ``N`` by ``N`` covariance of the signal.
        coefficient_covariance: Optional ``L`` by ``L`` covariance of the taps.
        mode: ``"same"`` keeps the ``N`` outputs including the start-up
            transient; ``"valid"`` keeps the outputs from index ``L - 1`` on.
        max_samples: Largest accepted ``N`` (memory guard).

    Returns:
        :class:`FilterCovariance`.

    Raises:
        ValueError: If a shape or the mode is invalid or ``N`` exceeds
            ``max_samples``.

    Equation:
        [EQ-MEAS-SIG-021].

    References:
        [EQ-MEAS-SIG-021], [REF-ELSTER-LINK-2008], [REF-LINK-ELSTER-2009].

    """
    integer_at_least(max_samples, "max_samples", 0)
    taps = as_vector(coefficients, name="coefficients")
    x = as_vector(signal, name="signal")
    n, length = len(x), len(taps)
    _check_samples(n, max_samples)
    sx = _covariance(signal_covariance, n, "signal_covariance")
    if mode not in ("same", "valid"):
        raise ValueError("mode must be 'same' or 'valid'")
    start = 0 if mode == "same" else length - 1
    if start >= n:
        raise ValueError("signal shorter than the filter in valid mode")
    full = convolution_matrix(taps, n)
    h = full[start:]
    jac = tuple(
        tuple(x[t - k] if t - k >= 0 else 0.0 for k in range(length))
        for t in range(start, n)
    )
    rows = n - start
    in_cov = sandwich(h, sx)
    if coefficient_covariance is None:
        co_cov = _zero_matrix(rows, rows)
    else:
        co_cov = sandwich(jac, _covariance(coefficient_covariance, length, "taps"))
    return FilterCovariance(
        output=matvec(h, x),
        covariance=_add(in_cov, co_cov),
        input_covariance=in_cov,
        coefficient_covariance=co_cov,
        initial_covariance=_zero_matrix(rows, rows),
        filter_matrix=h,
        coefficient_jacobian=jac,
        poles=(),
        stable=True,
        start_index=start,
    )


@_equation("EQ-MEAS-SIG-022")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
def _iir_run(
    numerator: Vector, tail: Vector, x: Vector, state: Vector
) -> tuple[Vector, Matrix]:
    """Run the recursion and its tangent recursion in every coefficient.

    Args:
        numerator: ``(b_0 .. b_M)`` with ``M <= n``.
        tail: ``(a_1 .. a_n)``.
        x: Input samples.
        state: Initial state ``s_0``.

    Returns:
        The outputs ``y`` and the Jacobian ``dy_t / d theta`` (one column per
        entry of ``numerator`` followed by ``tail``).

    References:
        [EQ-MEAS-SIG-022], [REF-LINK-ELSTER-2009].

    """
    n = len(tail)
    m = len(numerator)
    b = list(numerator) + [0.0] * (n + 1 - m)
    count = m + n
    s = list(state)
    ds = [[0.0] * count for _ in range(n)]
    out: list[float] = []
    jac: list[Vector] = []
    for xt in x:
        s_first = s[0] if n else 0.0
        yt = b[0] * xt + s_first
        dy = list(ds[0]) if n else [0.0] * count
        dy[0] += xt
        out.append(yt)
        jac.append(tuple(dy))
        new_s: list[float] = []
        new_ds: list[list[float]] = []
        for i in range(n):
            new_s.append(
                b[i + 1] * xt - tail[i] * yt + (s[i + 1] if i + 1 < n else 0.0)
            )
            row = list(ds[i + 1]) if i + 1 < n else [0.0] * count
            if i + 1 < m:
                row[i + 1] += xt
            row[m + i] -= yt
            for p in range(count):
                row[p] -= tail[i] * dy[p]
            new_ds.append(row)
        s, ds = new_s, new_ds
    return tuple(out), tuple(jac)


@_equation("EQ-MEAS-SIG-022")
@_source("REF-ELSTER-LINK-2008", where=None, relation="background")
@_source("REF-LINK-ELSTER-2009", where=None, relation="background")
@_scientific_method(
    "uncertis.iir_filter_covariance",
    operation="measurement.dynamics.filter_uncertainty_propagation",
)
def iir_filter_covariance(
    numerator: Sequence[float],
    denominator: Sequence[float],
    signal: Sequence[float],
    signal_covariance: Sequence[Sequence[float]],
    *,
    coefficient_covariance: Sequence[Sequence[float]] | None = None,
    initial_state: Sequence[float] | None = None,
    initial_state_covariance: Sequence[Sequence[float]] | None = None,
    max_samples: int = 2000,
) -> FilterCovariance:
    """Apply a first- or second-order IIR filter and return the output covariance.

    The filter is the state-space recursion of Link and Elster (transposed
    direct form II, state dimension ``n``)::

        y_t = b_0 x_t + s_t[0]
        s_(t+1)[i] = b_(i+1) x_t - a_(i+1) y_t + s_t[i+1]

    Each state component is carried as its linear dependence on the whole
    input, which gives the exact matrix ``H`` and so the covariance
    ``H S_x H'`` for any (correlated) signal covariance. An uncertain initial
    state with covariance ``P_0`` adds ``Phi P_0 Phi'`` with
    ``Phi_t = e_0' A^t``; the uncertain coefficients add ``J S_theta J'`` with
    ``J`` the forward-mode derivative of the recursion with respect to
    ``theta = (b_0 .. b_M, a_1 .. a_n)`` (including their effect through the
    initial state), taken independent of the signal. The filter is not
    stabilized: poles and a ``stable`` flag are returned.

    Args:
        numerator: ``(b_0 .. b_M)``, at most ``n + 1`` entries.
        denominator: ``(1, a_1)`` or ``(1, a_1, a_2)``.
        signal: Samples ``x_0 .. x_(N-1)``.
        signal_covariance: ``N`` by ``N`` covariance of the signal.
        coefficient_covariance: Optional covariance of ``theta`` (numerator
            first, then ``a_1 .. a_n``).
        initial_state: Mean of the initial state (zeros by default).
        initial_state_covariance: Optional ``n`` by ``n`` covariance of the
            initial state, independent of the signal.
        max_samples: Largest accepted ``N`` (memory guard).

    Returns:
        :class:`FilterCovariance`.

    Raises:
        ValueError: If a shape is wrong, the denominator is not monic of
            order one or two, or ``N`` exceeds ``max_samples``.

    Equation:
        [EQ-MEAS-SIG-022].

    References:
        [EQ-MEAS-SIG-022], [REF-LINK-ELSTER-2009], [REF-ELSTER-LINK-2008].

    """
    integer_at_least(max_samples, "max_samples", 0)
    num = as_vector(numerator, name="numerator")
    tail = _denominator(denominator)
    if not tail:
        raise ValueError("use fir_filter_covariance for an FIR filter")
    x = as_vector(signal, name="signal")
    n_samples, order = len(x), len(tail)
    _check_samples(n_samples, max_samples)
    sx = _covariance(signal_covariance, n_samples, "signal_covariance")
    s0 = (
        (0.0,) * order
        if initial_state is None
        else as_vector(initial_state, name="initial_state")
    )
    if len(s0) != order:
        raise ValueError("initial_state must have one entry per pole")
    h = _iir_matrix(num, tail, n_samples)
    out, jac = _iir_run(num, tail, x, s0)
    # Phi_t = e_0' A^t; (r A)[0] = -sum_i a_(i+1) r_i and (r A)[j] = r_(j-1).
    row = [1.0] + [0.0] * (order - 1)
    phi: list[Vector] = []
    for _ in range(n_samples):
        phi.append(tuple(row))
        row = [-sum(a * r for a, r in zip(tail, row, strict=True))] + row[:-1]
    in_cov = sandwich(h, sx)
    zero = _zero_matrix(n_samples, n_samples)
    co_cov = (
        zero
        if coefficient_covariance is None
        else sandwich(
            jac, _covariance(coefficient_covariance, len(num) + order, "theta")
        )
    )
    init_cov = (
        zero
        if initial_state_covariance is None
        else sandwich(
            tuple(phi), _covariance(initial_state_covariance, order, "initial")
        )
    )
    poles = _poles(tail)
    return FilterCovariance(
        output=out,
        covariance=_add(_add(in_cov, co_cov), init_cov),
        input_covariance=in_cov,
        coefficient_covariance=co_cov,
        initial_covariance=init_cov,
        filter_matrix=h,
        coefficient_jacobian=jac,
        poles=poles,
        stable=all(abs(p) < 1.0 for p in poles),
        start_index=0,
    )


@dataclass(frozen=True)
class DynamicCalibrationFit:
    """Second-order sensor parameters fitted to a dynamic calibration record.

    Attributes:
        omega_n: Natural angular frequency, rad/s.
        zeta: Damping ratio.
        gain: Static gain ``K``.
        covariance: ``3 x 3`` covariance of ``(omega_n, zeta, gain)``:
            ``(J'J)^-1`` of the whitened residuals, times the estimated
            variance when the noise level was not given.
        sigma: Noise standard deviation used (1 when a covariance was given
            or for the frequency fit, whose residuals are whitened).
        sigma_estimated: Whether ``sigma`` was estimated from the residuals.
        degrees_of_freedom: Number of residuals minus three.
        rms_residual: Root mean square of the unwhitened-scale residual
            ``sqrt(sum r^2 / count)`` of the whitened residuals.
        converged: Whether Levenberg-Marquardt met a stopping tolerance.
        iterations: Iterations used.
        kind: ``"step"`` or ``"frequency"``.

    References:
        [EQ-MEAS-SIG-023].

    """

    omega_n: float
    zeta: float
    gain: float
    covariance: Matrix
    sigma: float
    sigma_estimated: bool
    degrees_of_freedom: int
    rms_residual: float
    converged: bool
    iterations: int
    kind: str

    @property
    @_equation("EQ-MEAS-SIG-023")
    def standard_uncertainties(self) -> Vector:
        """Return ``(u(omega_n), u(zeta), u(K))``.

        Returns:
            Square roots of the covariance diagonal.

        References:
            [EQ-MEAS-SIG-023].

        """
        return tuple(math.sqrt(max(self.covariance[i][i], 0.0)) for i in range(3))

    @property
    @_equation("EQ-MEAS-SIG-023")
    def correlation(self) -> Matrix:
        """Return the correlation matrix of the three parameters.

        Returns:
            ``C_ij / sqrt(C_ii C_jj)``.

        References:
            [EQ-MEAS-SIG-023].

        """
        u = self.standard_uncertainties
        return tuple(
            tuple(self.covariance[i][j] / (u[i] * u[j]) for j in range(3))
            for i in range(3)
        )

    @property
    @_equation("EQ-MEAS-SIG-015")
    def sensor(self) -> SecondOrderSensor:
        """Return the fitted :class:`SecondOrderSensor`.

        Returns:
            The sensor with the fitted parameters.

        References:
            [EQ-MEAS-SIG-015].

        """
        return SecondOrderSensor(self.omega_n, self.zeta, self.gain)


@_equation("EQ-MEAS-SIG-023")
def _log_covariance(cov_p: Matrix, wn: float, zeta: float) -> Matrix:
    """Convert a covariance in ``(ln wn, ln zeta, K)`` to ``(wn, zeta, K)``.

    Args:
        cov_p: Covariance of the log-parametrization.
        wn: Natural frequency at the solution.
        zeta: Damping ratio at the solution.

    Returns:
        ``D C D`` with ``D = diag(wn, zeta, 1)``.

    References:
        [EQ-MEAS-SIG-023].

    """
    scale = (wn, zeta, 1.0)
    return tuple(
        tuple(scale[i] * cov_p[i][j] * scale[j] for j in range(3)) for i in range(3)
    )


@_equation("EQ-MEAS-SIG-023")
@_source("REF-MORE-1978", where=None, relation="background")
def _fit(
    residual_function: Callable[[Sequence[float]], Vector],
    start: Vector,
    tolerance: float,
    max_iterations: int,
) -> tuple[Vector, Vector, Matrix, bool, int]:
    """Run Levenberg-Marquardt on the log-parametrized problem.

    Args:
        residual_function: Callable taking ``(ln wn, ln zeta, K)``.
        start: Starting ``(wn, zeta, K)``.
        tolerance: Stopping tolerance.
        max_iterations: Iteration limit.

    Returns:
        Solution ``(wn, zeta, K)``, residuals, covariance factor
        ``(J'J)^-1`` in the natural parameters, ``converged`` and iterations.

    Raises:
        ValueError: If the start is not positive in ``wn`` and ``zeta``.

    References:
        [EQ-MEAS-SIG-023], [REF-MORE-1978].

    """
    wn0, z0, k0 = start
    if not (wn0 > 0.0 and z0 > 0.0):
        raise ValueError("start needs positive omega_n and zeta")
    result = least_squares(
        residual_function,
        (math.log(wn0), math.log(z0), k0),
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    wn, zeta, gain = math.exp(result.x[0]), math.exp(result.x[1]), result.x[2]
    jt = transpose(result.jacobian)
    cov_p = inverse_spd(matmul(jt, result.jacobian))
    return (
        (wn, zeta, gain),
        result.residuals,
        _log_covariance(cov_p, wn, zeta),
        (result.converged),
        result.iterations,
    )


@_equation("EQ-MEAS-SIG-015")
@_equation("EQ-MEAS-SIG-023")
@_source("REF-SEBER-WILD-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.calibrate_second_order_step",
    operation="measurement.dynamics.sensor_calibration",
)
def calibrate_second_order_step(
    times: Sequence[float],
    response: Sequence[float],
    *,
    level: float = 1.0,
    sigma: float | None = None,
    covariance: Sequence[Sequence[float]] | None = None,
    start: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> DynamicCalibrationFit:
    """Fit ``(omega_n, zeta, K)`` to a measured step response from rest.

    The model is the step response of
    :meth:`SecondOrderSensor.step_response` to a step of height ``level`` at
    time zero from zero initial state. The residuals ``(z_i - model_i)`` are
    whitened by the noise standard deviation or the Cholesky factor of the
    noise covariance and minimized by Levenberg-Marquardt over
    ``(ln omega_n, ln zeta, K)`` (so positivity is kept), with the covariance
    ``(J' J)^-1`` of the whitened residual Jacobian mapped back to
    ``(omega_n, zeta, K)``. When neither ``sigma`` nor ``covariance`` is given
    the noise variance is estimated as ``rss / (m - 3)`` and multiplies the
    covariance. The input level and the time origin are taken exact.

    Args:
        times: Sample times in seconds, non-negative.
        response: Measured outputs at those times.
        level: Step height in input units.
        sigma: Known noise standard deviation (independent noise).
        covariance: Known ``m`` by ``m`` noise covariance (instead of ``sigma``).
        start: Starting ``(omega_n, zeta, K)``; a rough guess from the record
            is used when omitted.
        tolerance: Levenberg-Marquardt tolerance.
        max_iterations: Iteration limit.

    Returns:
        :class:`DynamicCalibrationFit`; check ``converged``.

    Raises:
        ValueError: If the data are too few, ``sigma`` and ``covariance`` are
            both given, or the start is invalid.

    Equation:
        [EQ-MEAS-SIG-023].

    References:
        [EQ-MEAS-SIG-023], [EQ-MEAS-SIG-015], [REF-SEBER-WILD-2003].

    """
    t = as_vector(times, name="times")
    z = as_vector(response, name="response")
    m = len(t)
    if len(z) != m or m < 4:
        raise ValueError("need at least four equally many times and responses")
    lvl = require_finite_real(level, name="level")
    if lvl == 0.0:
        raise ValueError("level must be non-zero")
    if sigma is not None and covariance is not None:
        raise ValueError("give sigma or covariance, not both")
    if start is None:
        tail = max(1, m // 10)
        k0 = sum(z[-tail:]) / tail / lvl
        half = next((t[i] for i in range(m) if z[i] >= 0.5 * k0 * lvl), t[m // 4])
        start_values: Vector = (1.5 / max(half, 1e-12), 0.7, k0)
    else:
        start_values = as_vector(start, name="start")
        if len(start_values) != 3:
            raise ValueError("start must be (omega_n, zeta, K)")
    chol = (
        cholesky(_covariance(covariance, m, "covariance"))
        if covariance is not None
        else None
    )
    if sigma is not None and not require_finite_real(sigma, name="sigma") > 0.0:
        raise ValueError("sigma must be positive")

    def whiten(raw: Vector) -> Vector:
        """Divide the raw residual by the noise scale or its Cholesky factor.

        References:
            [EQ-MEAS-SIG-023]. No mathematical equation is evaluated.

        """
        if chol is not None:
            return solve_lower(chol, raw)
        if sigma is not None:
            return tuple(v / sigma for v in raw)
        return raw

    def residual(p: Sequence[float]) -> Vector:
        """Return the whitened residual ``data - model`` at ``(ln wn, ln z, K)``.

        References:
            [EQ-MEAS-SIG-023], [EQ-MEAS-SIG-015].

        """
        sensor = SecondOrderSensor(math.exp(p[0]), math.exp(p[1]), p[2])
        return whiten(
            tuple(
                zi - sensor.step_response(ti, lvl) for ti, zi in zip(t, z, strict=True)
            )
        )

    (wn, zeta, gain), res, cov, converged, iterations = _fit(
        residual, start_values, tolerance, max_iterations
    )
    dof = m - 3
    rss = sum(r * r for r in res)
    estimated = sigma is None and covariance is None
    if estimated:
        s2 = rss / dof
        cov = tuple(tuple(v * s2 for v in row) for row in cov)
        used = math.sqrt(s2)
    else:
        used = 1.0 if sigma is None else float(sigma)
    return DynamicCalibrationFit(
        wn,
        zeta,
        gain,
        cov,
        used,
        estimated,
        dof,
        math.sqrt(rss / m),
        converged,
        iterations,
        "step",
    )


@_equation("EQ-MEAS-SIG-023")
def _per_point(value: float | Sequence[float], count: int, name: str) -> Vector:
    """Return a scalar or a sequence as a positive vector of ``count`` values.

    Args:
        value: One standard deviation or one per point.
        count: Number of points.
        name: Argument name for error messages.

    Returns:
        The standard deviations, all positive.

    Raises:
        ValueError: If a value is not positive or the length is wrong.

    References:
        [EQ-MEAS-SIG-023]. No mathematical equation is evaluated.

    """
    if isinstance(value, Sequence):
        out = as_vector(value, name=name)
    else:
        out = (require_finite_real(value, name=name),) * count
    if len(out) != count or any(v <= 0.0 for v in out):
        raise ValueError(f"{name} must be positive, one per frequency")
    return out


@_equation("EQ-MEAS-SIG-015")
@_equation("EQ-MEAS-SIG-023")
@_source("REF-ELSTER-LINK-2008", where=None, relation="background")
@_scientific_method(
    "uncertis.calibrate_second_order_frequency",
    operation="measurement.dynamics.sensor_calibration",
)
def calibrate_second_order_frequency(
    frequencies_hz: Sequence[float],
    gain_ratio: Sequence[float],
    phase: Sequence[float],
    *,
    sigma_gain: float | Sequence[float],
    sigma_phase: float | Sequence[float],
    start: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> DynamicCalibrationFit:
    """Fit ``(omega_n, zeta, K)`` to sinusoidal amplitude-ratio and phase data.

    At each frequency the measured output-to-input amplitude ratio is
    compared with ``|H(j omega)|`` and the measured phase with
    ``arg H(j omega)`` of :meth:`SecondOrderSensor.frequency_response`; the
    phase residual is wrapped to ``(-pi, pi]``. Both data kinds enter with
    their own standard deviation, so the residual vector is already whitened
    and the covariance is ``(J' J)^-1`` with no estimated scale. The gain and
    the phase errors are taken independent; the input frequency is exact.

    Args:
        frequencies_hz: Input frequencies, hertz, positive.
        gain_ratio: Measured amplitude ratio ``|H|`` at each frequency.
        phase: Measured phase in radians (negative for a lag).
        sigma_gain: Standard deviation of the amplitude ratio, one or per point.
        sigma_phase: Standard deviation of the phase in radians.
        start: Starting ``(omega_n, zeta, K)``; derived from the data if omitted.
        tolerance: Levenberg-Marquardt tolerance.
        max_iterations: Iteration limit.

    Returns:
        :class:`DynamicCalibrationFit`; check ``converged``.

    Raises:
        ValueError: If fewer than two frequencies are given or a shape or
            standard deviation is invalid.

    Equation:
        [EQ-MEAS-SIG-023].

    References:
        [EQ-MEAS-SIG-023], [EQ-MEAS-SIG-015], [REF-ELSTER-LINK-2008].

    """
    f = as_vector(frequencies_hz, name="frequencies_hz")
    g = as_vector(gain_ratio, name="gain_ratio")
    ph = as_vector(phase, name="phase")
    m = len(f)
    if m < 2 or len(g) != m or len(ph) != m or any(v <= 0.0 for v in f):
        raise ValueError("need at least two positive frequencies with gain and phase")
    sg = _per_point(sigma_gain, m, "sigma_gain")
    sp = _per_point(sigma_phase, m, "sigma_phase")
    if start is None:
        order = sorted(range(m), key=lambda i: f[i])
        crossing = next(
            (
                (order[i], order[i + 1])
                for i in range(m - 1)
                if ph[order[i]] > -math.pi / 2 >= ph[order[i + 1]]
            ),
            None,
        )
        if crossing is None:
            f_n = math.sqrt(f[order[0]] * f[order[-1]])
        else:
            i0, i1 = crossing
            w = (ph[i0] + math.pi / 2) / (ph[i0] - ph[i1])
            f_n = math.exp(math.log(f[i0]) + w * (math.log(f[i1]) - math.log(f[i0])))
        start_values: Vector = (2.0 * math.pi * f_n, 0.7, g[order[0]])
    else:
        start_values = as_vector(start, name="start")
        if len(start_values) != 3:
            raise ValueError("start must be (omega_n, zeta, K)")

    def residual(p: Sequence[float]) -> Vector:
        """Return whitened gain and wrapped-phase residuals.

        References:
            [EQ-MEAS-SIG-023], [EQ-MEAS-SIG-015].

        """
        sensor = SecondOrderSensor(math.exp(p[0]), math.exp(p[1]), p[2])
        gains: list[float] = []
        phases: list[float] = []
        for i in range(m):
            h = sensor.frequency_response(f[i])
            gains.append((g[i] - abs(h)) / sg[i])
            phases.append(_wrap(ph[i] - cmath.phase(h)) / sp[i])
        return tuple(gains + phases)

    (wn, zeta, gain), res, cov, converged, iterations = _fit(
        residual, start_values, tolerance, max_iterations
    )
    rss = sum(r * r for r in res)
    return DynamicCalibrationFit(
        wn,
        zeta,
        gain,
        cov,
        1.0,
        False,
        2 * m - 3,
        math.sqrt(rss / (2 * m)),
        converged,
        iterations,
        "frequency",
    )


@_equation("EQ-MEAS-SIG-004")
@_equation("EQ-MEAS-SIG-025")
@_scientific_method(
    "uncertis.first_order_exact_inverse",
    operation="measurement.dynamics.sensor_inverse",
)
def first_order_exact_inverse(
    outputs: Sequence[float], tau: float, dt: float, *, sigma: float | None = None
) -> tuple[Vector, Vector | None]:
    """Return the exact input of a first-order sensor from its sampled output.

    The sampled output obeys ``y_n = a y_(n-1) + b x_n`` with ``y_(-1) = 0``,
    ``a = exp(-dt / tau)`` and ``b = 1 - a`` (the held input of interval ``n``
    acts on the sample at its end), so the unregularized inverse is the
    difference equation ``x_n = (y_n - a y_(n-1)) / b``. For independent
    output noise of standard deviation ``sigma`` the variances are
    ``sigma^2 / b^2`` at ``n = 0`` and ``sigma^2 (1 + a^2) / b^2`` after, and
    the estimates of neighbouring samples have covariance ``-a sigma^2 / b^2``.

    Args:
        outputs: ``y_0 .. y_(N-1)``.
        tau: Time constant, positive.
        dt: Sampling interval, positive.
        sigma: Optional noise standard deviation of the outputs.

    Returns:
        The inputs and, when ``sigma`` is given, their standard uncertainties.

    Equation:
        [EQ-MEAS-SIG-025].

    References:
        [EQ-MEAS-SIG-025], [EQ-MEAS-SIG-004].

    """
    y = as_vector(outputs, name="outputs")
    zoh = zoh_first_order(tau, dt)
    a, b = zoh.a, zoh.b
    x = tuple((y[n] - (a * y[n - 1] if n else 0.0)) / b for n in range(len(y)))
    if sigma is None:
        return x, None
    s = require_finite_real(sigma, name="sigma")
    u = tuple(s * math.sqrt(1.0 + (a * a if n else 0.0)) / b for n in range(len(y)))
    return x, u


@_equation("EQ-MEAS-SIG-024")
@_source(
    "REF-HANSEN-2008",
    where="Sections 2.2 and 2.7.1, Eqs. (2.6), (2.39)",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the general penalty operator and its role in Tikhonov "
        "regularization. The named sensor-specific penalty options are local."
    ),
)
@_scientific_method(
    "uncertis.deconvolution_penalty", operation="measurement.inverse.smoothness_penalty"
)
def deconvolution_penalty(kind: str, size: int) -> Matrix | None:
    """Return the penalty matrix ``L`` of a named smoothness norm.

    Args:
        kind: ``"identity"`` (returns ``None``, meaning ``L = I``),
            ``"first_difference"`` (``(N - 1) x N``, rows ``(-1, 1)``) or
            ``"second_difference"`` (``(N - 2) x N``, rows ``(1, -2, 1)``).
        size: Number of unknowns ``N``.

    Returns:
        The matrix, or ``None`` for the identity.

    Raises:
        ValueError: If the kind is unknown or ``size`` is too small.

    Equation:
        [EQ-MEAS-SIG-024].

    References:
        [EQ-MEAS-SIG-024], [REF-HANSEN-2008].

    """
    if kind == "identity":
        return None
    if kind == "first_difference" and size >= 2:
        return tuple(
            tuple(-1.0 if j == i else 1.0 if j == i + 1 else 0.0 for j in range(size))
            for i in range(size - 1)
        )
    if kind == "second_difference" and size >= 3:
        return tuple(
            tuple(
                1.0 if j in (i, i + 2) else -2.0 if j == i + 1 else 0.0
                for j in range(size)
            )
            for i in range(size - 2)
        )
    raise ValueError("unknown penalty kind or too few unknowns")


@dataclass(frozen=True)
class Deconvolution:
    """Regularized estimate of the input of a known linear sensor.

    The three sources of error are kept apart: ``covariance`` is the sampling
    covariance ``G S G'`` of the estimate for the given noise,
    ``resolution`` ``R = G H`` and ``bias_estimate`` describe the
    regularization bias, and the model error is not included.

    Attributes:
        estimate: ``x_hat = G y``.
        covariance: Sampling covariance of ``x_hat``.
        gain_matrix: ``G = (H' S^-1 H + lambda^2 L'L)^-1 H' S^-1``.
        resolution: ``R = G H``; ``E x_hat = R x``.
        regularization: The parameter ``lambda`` (whitened units).
        method: ``"fixed"``, ``"discrepancy_principle"`` or
            ``"generalized_cross_validation"``.
        penalty: Name of the penalty matrix.
        residual_norm: ``||S^(-1/2) (H x_hat - y)||``.
        discrepancy_target: ``tau sqrt(m)`` for the discrepancy principle,
            otherwise ``None``.
        effective_dof: ``trace(R)``, the number of resolved degrees of
            freedom.
        bias_estimate: Plug-in ``(R - I) x_hat``; it uses the estimate in
            place of the unknown truth and so understates the bias.
        flags: Failure and caution flags.

    References:
        [EQ-MEAS-SIG-024].

    """

    estimate: Vector
    covariance: Matrix
    gain_matrix: Matrix
    resolution: Matrix
    regularization: float
    method: str
    penalty: str
    residual_norm: float
    discrepancy_target: float | None
    effective_dof: float
    bias_estimate: Vector
    flags: tuple[str, ...]

    @property
    @_equation("EQ-MEAS-SIG-024")
    def standard_uncertainties(self) -> Vector:
        """Return the sampling standard uncertainties of the estimate.

        Returns:
            Square roots of the covariance diagonal.

        References:
            [EQ-MEAS-SIG-024].

        """
        return tuple(
            math.sqrt(max(self.covariance[i][i], 0.0))
            for i in range(len(self.estimate))
        )

    @_equation("EQ-MEAS-SIG-024")
    def bias_at(self, reference: Sequence[float]) -> Vector:
        """Return the regularization bias ``(R - I) x`` for a reference input.

        Args:
            reference: A hypothetical true input ``x``.

        Returns:
            ``E x_hat - x`` for that input.

        Raises:
            ValueError: If the length is wrong.

        Equation:
            [EQ-MEAS-SIG-024].

        References:
            [EQ-MEAS-SIG-024].

        """
        x = as_vector(reference, name="reference")
        if len(x) != len(self.estimate):
            raise ValueError("reference has the wrong length")
        rx = matvec(self.resolution, x)
        return tuple(r - v for r, v in zip(rx, x, strict=True))


@_equation("EQ-INV-REG-001")
@_equation("EQ-INV-REG-003")
@_equation("EQ-INV-REG-005")
@_equation("EQ-MEAS-SIG-024")
@_source("REF-EICHSTAEDT-2010", where=None, relation="background")
@_source(
    "REF-HANSEN-2008",
    where="Section 2.7.1, Eq. (2.39)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the stacked inverse problem objective. The sensor dynamics and "
        "deconvolution input assembly are outside the manual."
    ),
)
@_scientific_method(
    "uncertis.tikhonov_deconvolution",
    operation="inverse.deconvolution.regularized_inverse",
)
def tikhonov_deconvolution(
    operator: Sequence[Sequence[float]],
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
) -> Deconvolution:
    """Estimate the input of a known linear sensor by Tikhonov regularization.

    The model is ``y = H x + e`` with ``e ~ (0, S)``. After whitening by the
    Cholesky factor of ``S`` the estimate minimizes
    ``||S^(-1/2)(H x - y)||^2 + lambda^2 ||L x||^2`` and is computed by the
    stacked QR of :func:`uncertis.inverse.linear.regularization.tikhonov`. When
    ``regularization`` is omitted ``lambda`` is chosen prospectively in whitened
    units, where the noise norm is ``sqrt(m)``: by the discrepancy principle
    ``||r(lambda)|| = tau sqrt(m)`` or by generalized cross-validation. The
    gain matrix ``G`` is formed from the regularized normal equations (used
    only for the covariance and the resolution matrix) and its product with the
    data is compared with the QR estimate; a relative gap above ``1e-6`` raises
    the flag ``normal_equations_inaccurate``.

    Args:
        operator: ``m`` by ``N`` matrix ``H`` of the sensor (see
            :func:`filter_matrix`, :func:`convolution_matrix`).
        data: Measured output ``y`` of length ``m``.
        sigma: Noise standard deviation (independent noise).
        covariance: Full ``m`` by ``m`` noise covariance (instead of ``sigma``).
        regularization: Fixed ``lambda >= 0``; ``0`` is the unregularized
            inverse and needs ``H`` of full column rank.
        method: ``"discrepancy_principle"`` or
            ``"generalized_cross_validation"`` when ``regularization`` is
            omitted.
        penalty: ``"identity"``, ``"first_difference"`` or
            ``"second_difference"``.
        safety_factor: ``tau >= 1`` of the discrepancy principle.
        points: Size of the ``lambda`` grid of the parameter search.
        max_samples: Largest accepted ``N`` (memory guard).

    Returns:
        :class:`Deconvolution`.

    Raises:
        ValueError: If neither or both of ``sigma`` and ``covariance`` are
            given, a shape or option is invalid, or the discrepancy target
            cannot be attained (data not distinguishable from noise).

    Equation:
        [EQ-MEAS-SIG-024].

    References:
        [EQ-MEAS-SIG-024], [EQ-INV-REG-001], [EQ-INV-REG-003],
        [EQ-INV-REG-005], [REF-HANSEN-2008], [REF-EICHSTAEDT-2010].

    """
    integer_at_least(max_samples, "max_samples", 0)
    known_number(safety_factor, "safety_factor")
    integer_at_least(points, "points", 0)
    h = as_matrix(operator, name="operator")
    y = as_vector(data, name="data")
    m, n = len(h), len(h[0])
    _check_samples(n, max_samples)
    if len(y) != m:
        raise ValueError("data length must equal the number of operator rows")
    if (sigma is None) == (covariance is None):
        raise ValueError("give exactly one of sigma and covariance")
    if sigma is not None:
        s = require_finite_real(sigma, name="sigma")
        if s <= 0.0:
            raise ValueError("sigma must be positive")
        cov: Matrix = tuple(
            tuple(s * s if i == j else 0.0 for j in range(m)) for i in range(m)
        )
        inv_cov: Matrix = tuple(
            tuple(1.0 / (s * s) if i == j else 0.0 for j in range(m)) for i in range(m)
        )
        hw: Matrix = tuple(tuple(v / s for v in row) for row in h)
        yw: Vector = tuple(v / s for v in y)
    else:
        assert covariance is not None
        cov = _covariance(covariance, m, "covariance")
        chol = cholesky(cov)
        inv_cov = inverse_spd(cov)
        columns = [
            solve_lower(chol, tuple(h[i][j] for i in range(m))) for j in range(n)
        ]
        hw = tuple(tuple(columns[j][i] for j in range(n)) for i in range(m))
        yw = solve_lower(chol, y)
    penalty_matrix = deconvolution_penalty(penalty, n)
    flags: list[str] = []
    target: float | None = None
    if regularization is not None:
        lam = require_finite_real(regularization, name="regularization")
        if lam < 0.0:
            raise ValueError("regularization must be non-negative")
        used = "fixed"
    elif method == "discrepancy_principle":
        target = safety_factor * math.sqrt(m)
        choice = discrepancy_principle(
            hw,
            yw,
            math.sqrt(m),
            safety_factor=safety_factor,
            penalty=penalty_matrix,
            points=points,
        )
        lam, used = choice.regularization, method
        if not choice.converged:
            flags.append("parameter_search_not_converged")
    elif method == "generalized_cross_validation":
        choice = generalized_cross_validation(
            hw, yw, penalty=penalty_matrix, points=points
        )
        lam, used = choice.regularization, method
        if not choice.converged:
            flags.append("parameter_search_not_converged")
        if choice.at_boundary:
            flags.append("gcv_minimum_at_grid_boundary")
    else:
        raise ValueError(
            "method must be discrepancy_principle or generalized_cross_validation"
        )
    solution = tikhonov(hw, yw, lam, penalty=penalty_matrix)
    ht = transpose(h)
    base = matmul(matmul(ht, inv_cov), h)
    normal = tuple(
        tuple(
            base[i][j] + lam * lam * _penalty_gram(penalty_matrix, i, j)
            for j in range(n)
        )
        for i in range(n)
    )
    gain = matmul(inverse_spd(normal), matmul(ht, inv_cov))
    resolution = matmul(gain, h)
    est = solution.solution
    via_gain = matvec(gain, y)
    gap = math.sqrt(sum((a - b) ** 2 for a, b in zip(via_gain, est, strict=True)))
    if gap > 1e-6 * max(math.sqrt(sum(v * v for v in est)), 1e-300):
        flags.append("normal_equations_inaccurate")
    if used != "fixed" and lam > 0.0 and solution.residual_norm > 3.0 * math.sqrt(m):
        flags.append("residual_exceeds_noise_level")
    rx = matvec(resolution, est)
    return Deconvolution(
        estimate=est,
        covariance=sandwich(gain, cov),
        gain_matrix=gain,
        resolution=resolution,
        regularization=lam,
        method=used,
        penalty=penalty,
        residual_norm=solution.residual_norm,
        discrepancy_target=target,
        effective_dof=sum(resolution[i][i] for i in range(n)),
        bias_estimate=tuple(r - v for r, v in zip(rx, est, strict=True)),
        flags=tuple(flags),
    )


@_equation("EQ-MEAS-SIG-024")
def _penalty_gram(penalty: Matrix | None, i: int, j: int) -> float:
    """Return entry ``(i, j)`` of ``L' L`` (the identity when ``penalty`` is None).

    Args:
        penalty: Penalty matrix ``L`` or ``None`` for the identity.
        i: Row index.
        j: Column index.

    Returns:
        ``sum_k L_ki L_kj``.

    References:
        [EQ-MEAS-SIG-024].

    """
    if penalty is None:
        return 1.0 if i == j else 0.0
    return sum(row[i] * row[j] for row in penalty)
