"""Steady-state delay and estimated autocorrelation for charts under AR(1) readings.

:mod:`uncertis.measurement.quality_control.monitor_delay_ar1` gives the conditional
expected delay ``CED(tau)`` of an EWMA or an upper one-sided CUSUM after ``tau``
in-control readings when the readings are a stationary unit-variance AR(1) process. This
module adds two things on the same Nystroem grid.

The steady-state (cyclical) delay is the limit of ``CED(tau)`` for a change
that comes after a very long in-control run. Given no signal up to ``tau``,
the (statistic, last noise value) pair follows the quasi-stationary law of
the in-control chain, which is the left Perron eigenvector of the in-control
matrix, so the steady-state delay is ``l g / l 1`` with ``l`` that eigenvector
and ``g`` the mean delay from each node (derived here, [EQ-MEAS-QC-060]). It is
found by power iteration. For the chart of one-step prediction errors the same
construction gives the independent-reading steady-state delay at ``phi = 0``.

The second part treats a control limit designed with an autocorrelation
``phi_hat`` estimated from a Phase I record. The in-control average run
length is then a function ``A(phi_hat) = ARL(L(phi_hat); phi)`` of the
estimate, with ``L(phi_hat)`` the limit that gives a target run length at
``phi_hat``. Averaging over the sampling law of ``phi_hat`` (a normal law of
the lag-one sample autocorrelation, [EQ-MEAS-QC-061]) by Gauss-Hermite
quadrature gives the mean and quantiles of the run length actually obtained
([EQ-MEAS-QC-062]), and an additive correction of the limit makes the mean run
length, or the mean false-alarm rate, equal to the target
([EQ-MEAS-QC-063]). All of it is derived here and checked by seeded
simulation in the tests.

Experimental (unreleased; ADR-0247).

References:
    [REF-BROOK-EVANS-1972], [REF-PAGE-1954], [REF-ROBERTS-1959]. Equations
    [EQ-MEAS-QC-060], [EQ-MEAS-QC-061], [EQ-MEAS-QC-062], [EQ-MEAS-QC-063].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _check_count
from uncertis.measurement.quality_control.monitor_delay_ar1 import (
    _RESIDUAL_QUAD,
    _RESIDUAL_SPAN,
    _check_cusum,
    _check_ewma,
    _check_phi,
    _check_span,
    _cusum_problem,
    _ewma_problem,
    _initial,
    _matrix,
    _Problem,
    _remaining,
    _residual_problem,
    _residual_shifts,
    cusum_arl_ar1,
    ewma_arl_ar1,
)
from uncertis.uq.modeling import gauss_hermite

__all__ = [
    "EstimatedLimitStudy",
    "cusum_estimated_phi_study",
    "cusum_limit_correction",
    "cusum_limit_for_arl_ar1",
    "cusum_residual_steady_delay",
    "cusum_steady_delay_ar1",
    "ewma_estimated_phi_study",
    "ewma_limit_correction",
    "ewma_limit_for_arl_ar1",
    "ewma_residual_steady_delay",
    "ewma_steady_delay_ar1",
    "lag_one_estimate_law",
]

_PHI_CAP = 0.95
_MIN_LIMIT = 0.05
_MAX_LIMIT = 12.0
_NORMAL = NormalDist()


@_equation("EQ-MEAS-QC-060")
def _left_vector(
    matrix: list[list[float]], start: list[float], tol: float, max_iter: int
) -> list[float]:
    """Return the left Perron vector of the in-control matrix.

    Args:
        matrix: The sub-stochastic matrix ``P`` of the in-control chain.
        start: Starting functional (the law after the first reading).
        tol: Relative sup-norm change at which the iteration stops.
        max_iter: Largest number of multiplications.

    Returns:
        The vector ``l`` with ``l P = rho l`` and ``sum(l) = 1``.

    Raises:
        ValueError: If the iteration has not converged or the in-control
            chain cannot stay in control.

    References:
        [EQ-MEAS-QC-060]. Power iteration ``l <- l P / sum(l P)``.

    """
    size = len(matrix)
    total = math.fsum(start)
    if total <= 0.0:
        raise ValueError("the chart signals at the first reading with certainty")
    vec = [v / total for v in start]
    for _ in range(max_iter):
        acc = [0.0] * size
        for weight, row in zip(vec, matrix, strict=True):
            if weight != 0.0:
                acc = [a + weight * p for a, p in zip(acc, row, strict=True)]
        norm = math.fsum(acc)
        if norm <= 0.0:
            raise ValueError("no probability of staying in control")
        acc = [a / norm for a in acc]
        change = max(abs(a - b) for a, b in zip(acc, vec, strict=True))
        vec = acc
        if change <= tol * max(abs(v) for v in vec):
            return vec
    raise ValueError("the quasi-stationary law did not converge; raise max_iter")


@_equation("EQ-MEAS-QC-052")
@_equation("EQ-MEAS-QC-060")
def _steady_delay(
    prob: _Problem,
    phi_cond: float,
    first_shift: float,
    later_shift: float,
    tol: float,
    max_iter: int,
) -> float:
    """Return the steady-state delay ``l g / l 1``.

    Args:
        prob: The problem.
        phi_cond: Coefficient in the conditional mean of the next noise.
        first_shift: Shift seen by the first changed reading.
        later_shift: Shift seen by every later reading.
        tol: Convergence tolerance of the power iteration.
        max_iter: Largest number of multiplications.

    Returns:
        The limit of the conditional expected delay as the number of
        in-control readings grows.

    References:
        [EQ-MEAS-QC-060]. Evaluates ``l g / l 1`` with ``g = u`` for equal
        shifts and ``g = 1 + P_first u`` otherwise (as in [EQ-MEAS-QC-052]).

    """
    pre = _matrix(prob, phi_cond, 0.0)
    rest = pre if later_shift == 0.0 else _matrix(prob, phi_cond, later_shift)
    u = _remaining(rest)
    if first_shift == later_shift:
        g = list(u)
    else:
        first = _matrix(prob, phi_cond, first_shift)
        g = [
            1.0 + math.fsum(a * b for a, b in zip(row, u, strict=True)) for row in first
        ]
    left = _left_vector(pre, _initial(prob, 0.0), tol, max_iter)
    num = math.fsum(a * b for a, b in zip(left, g, strict=True))
    den = math.fsum(left)
    return num / den


@_equation("EQ-MEAS-QC-060")
def _check_tol(tol: float, max_iter: int) -> None:
    """Validate the power-iteration controls.

    Args:
        tol: Tolerance.
        max_iter: Largest number of multiplications.

    Raises:
        ValueError: If ``tol`` is not in ``(0, 1)`` or ``max_iter < 1``.

    References:
        [EQ-MEAS-QC-060]. No mathematical equation is evaluated.

    """
    if not 0.0 < tol < 1.0:
        raise ValueError("tol must lie in (0, 1)")
    _check_count(max_iter, "max_iter", 1)


@_equation("EQ-MEAS-QC-060")
@_scientific_method(
    "uncertis.ewma_steady_delay_ar1",
    operation="measurement.quality_control.steady_state_delay",
)
def ewma_steady_delay_ar1(
    smoothing: float,
    width: float,
    *,
    phi: float,
    shift: float = 1.0,
    n_states: int = 14,
    n_z: int = 12,
    z_span: float = 6.0,
    quad: int = 48,
    tol: float = 1e-12,
    max_iter: int = 20000,
) -> float:
    """Steady-state detection delay of the EWMA under AR(1) readings.

    The delay is ``lim E[T - tau | T > tau]`` as the number ``tau`` of
    in-control readings before a sustained shift of the readings grows, with
    the statistic and last noise value at ``tau`` following the
    quasi-stationary law of the in-control chain.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift of the readings (either sign).
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value, at least 2.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.
        tol: Relative sup-norm change that stops the power iteration.
        max_iter: Largest number of power-iteration steps.

    Returns:
        The steady-state delay in readings. With ``shift = 0`` it is the mean
        remaining run length of an in-control chart that has been running a
        long time.

    Raises:
        ValueError: If a parameter is out of range or the iteration does not
            converge.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-060].

    """
    lam, big_l = _check_ewma(smoothing, width)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_tol(tol, max_iter)
    prob = _ewma_problem(
        lam,
        big_l,
        _check_count(n_states, "n_states", 1),
        _check_count(n_z, "n_z", 2),
        _check_span(z_span),
        _check_count(quad, "quad", 2),
    )
    return _steady_delay(prob, phi, delta, delta, tol, max_iter)


@_equation("EQ-MEAS-QC-060")
@_scientific_method(
    "uncertis.cusum_steady_delay_ar1",
    operation="measurement.quality_control.steady_detection_delay",
)
def cusum_steady_delay_ar1(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 1.0,
    n_states: int = 14,
    n_z: int = 12,
    z_span: float = 6.0,
    quad: int = 48,
    tol: float = 1e-12,
    max_iter: int = 20000,
) -> float:
    """Steady-state detection delay of the upper CUSUM under AR(1) readings.

    Args:
        k: Reference value, ``>= 0``.
        h: Threshold, ``> 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift of the readings; a positive value moves
            towards the signal.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value, at least 2.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.
        tol: Relative sup-norm change that stops the power iteration.
        max_iter: Largest number of power-iteration steps.

    Returns:
        The steady-state delay in readings.

    Raises:
        ValueError: If a parameter is out of range or the iteration does not
            converge.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-060].

    """
    allowance, threshold = _check_cusum(k, h)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_tol(tol, max_iter)
    prob = _cusum_problem(
        allowance,
        threshold,
        _check_count(n_states, "n_states", 1),
        _check_count(n_z, "n_z", 2),
        _check_span(z_span),
        _check_count(quad, "quad", 2),
    )
    return _steady_delay(prob, phi, delta, delta, tol, max_iter)


@_equation("EQ-MEAS-QC-053")
@_equation("EQ-MEAS-QC-060")
@_scientific_method(
    "uncertis.ewma_residual_steady_delay",
    operation="measurement.quality_control.steady_state_delay",
)
def ewma_residual_steady_delay(
    smoothing: float,
    width: float,
    *,
    phi: float,
    shift: float = 1.0,
    n_states: int = 24,
    tol: float = 1e-12,
    max_iter: int = 20000,
) -> float:
    """Steady-state delay of an EWMA chart of one-step prediction errors.

    The residuals are independent in control, so at ``phi = 0`` this is the
    steady-state delay of the EWMA of independent readings. After the change
    the first residual has mean ``shift / sqrt(1 - phi^2)`` and every later
    one ``shift (1 - phi) / sqrt(1 - phi^2)`` [EQ-MEAS-QC-053].

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``, known.
        shift: Sustained mean shift of the readings.
        n_states: Number of Chebyshev nodes of the statistic.
        tol: Relative sup-norm change that stops the power iteration.
        max_iter: Largest number of power-iteration steps.

    Returns:
        The steady-state delay in readings.

    Raises:
        ValueError: If a parameter is out of range or the iteration does not
            converge.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-060], [EQ-MEAS-QC-053].

    """
    lam, big_l = _check_ewma(smoothing, width)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_tol(tol, max_iter)
    first, later = _residual_shifts(phi, delta, 1)
    prob = _residual_problem(
        _ewma_problem(
            lam,
            big_l,
            _check_count(n_states, "n_states", 1),
            2,
            _RESIDUAL_SPAN,
            _RESIDUAL_QUAD,
        )
    )
    return _steady_delay(prob, 0.0, first, later, tol, max_iter)


@_equation("EQ-MEAS-QC-053")
@_equation("EQ-MEAS-QC-060")
@_scientific_method(
    "uncertis.cusum_residual_steady_delay",
    operation="measurement.quality_control.steady_detection_delay",
)
def cusum_residual_steady_delay(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 1.0,
    n_states: int = 24,
    tol: float = 1e-12,
    max_iter: int = 20000,
) -> float:
    """Steady-state delay of an upper CUSUM chart of one-step prediction errors.

    See :func:`ewma_residual_steady_delay` for the residual and its shift.

    Args:
        k: Reference value, ``>= 0``.
        h: Threshold, ``> 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``, known.
        shift: Sustained mean shift of the readings.
        n_states: Number of Chebyshev nodes of the statistic.
        tol: Relative sup-norm change that stops the power iteration.
        max_iter: Largest number of power-iteration steps.

    Returns:
        The steady-state delay in readings.

    Raises:
        ValueError: If a parameter is out of range or the iteration does not
            converge.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-060], [EQ-MEAS-QC-053].

    """
    allowance, threshold = _check_cusum(k, h)
    phi = _check_phi(phi)
    delta = require_finite_real(shift, name="shift")
    _check_tol(tol, max_iter)
    first, later = _residual_shifts(phi, delta, 1)
    prob = _residual_problem(
        _cusum_problem(
            allowance,
            threshold,
            _check_count(n_states, "n_states", 1),
            2,
            _RESIDUAL_SPAN,
            _RESIDUAL_QUAD,
        )
    )
    return _steady_delay(prob, 0.0, first, later, tol, max_iter)


@_equation("EQ-MEAS-QC-061")
@_scientific_method(
    "uncertis.lag_one_estimate_law",
    operation="measurement.quality_control.autocorrelation_estimate_distribution",
)
def lag_one_estimate_law(
    phi: float, n_readings: int, *, bias: float = 0.0
) -> tuple[
    float,
    float,
]:
    """Return the mean and standard deviation of the lag-one estimate.

    The sample lag-one autocorrelation of ``n`` readings of a stationary
    Gaussian AR(1) process is taken as normal with mean ``phi + bias`` and
    variance ``(1 - phi^2) / n`` (a classical large-sample result that was
    not read for this entry; the test compares it with seeded replication of
    the estimator).

    Args:
        phi: True lag-one autocorrelation in ``(-1, 1)``.
        n_readings: Length of the Phase I record, at least 3.
        bias: Added to the mean of the estimate (for example the small-sample
            bias, which the caller supplies).

    Returns:
        ``(mean, standard deviation)`` of the estimate.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-061].

    """
    phi = _check_phi(phi)
    count = _check_count(n_readings, "n_readings", 3)
    shift = require_finite_real(bias, name="bias")
    return phi + shift, math.sqrt((1.0 - phi * phi) / count)


@_equation("EQ-MEAS-QC-062")
def _illinois(
    func: Callable[[float], float], low: float, high: float, tol: float
) -> float:
    """Find a root of an increasing function in a bracket.

    Args:
        func: Function with ``func(low) < 0 < func(high)``.
        low: Left end of the bracket.
        high: Right end of the bracket.
        tol: Stop when ``|func| < tol`` or the bracket is shorter than
            ``1e-12``.

    Returns:
        The root.

    References:
        [EQ-MEAS-QC-062]. No mathematical equation is evaluated; the Illinois
        variant of regula falsi.

    """
    f_low, f_high = func(low), func(high)
    side = 0
    x = low
    for _ in range(200):
        x = (low * f_high - high * f_low) / (f_high - f_low)
        f_x = func(x)
        if abs(f_x) < tol or high - low < 1e-12:
            return x
        if f_x < 0.0:
            low, f_low = x, f_x
            if side == -1:
                f_high *= 0.5
            side = -1
        else:
            high, f_high = x, f_x
            if side == 1:
                f_low *= 0.5
            side = 1
    return x


@_equation("EQ-MEAS-QC-062")
def _bracket(
    func: Callable[[float], float], guess: float, floor: float, ceiling: float
) -> tuple[float, float]:
    """Bracket the root of an increasing function around a guess.

    Args:
        func: Increasing function.
        guess: Starting point.
        floor: Smallest allowed argument.
        ceiling: Largest allowed argument.

    Returns:
        ``(low, high)`` with ``func(low) < 0 < func(high)``.

    Raises:
        ValueError: If no sign change is found inside ``[floor, ceiling]``.

    References:
        [EQ-MEAS-QC-062]. No mathematical equation is evaluated.

    """
    guess = min(max(guess, floor), ceiling)
    step = 0.4
    low = high = guess
    f_guess = func(guess)
    if f_guess == 0.0:
        return guess - 1e-9, guess + 1e-9
    if f_guess < 0.0:
        low = guess
        while True:
            high = min(low + step, ceiling)
            if func(high) > 0.0:
                return low, high
            if high >= ceiling:
                raise ValueError("no root inside the allowed range")
            low, step = high, step * 2.0
    high = guess
    while True:
        low = max(high - step, floor)
        if func(low) < 0.0:
            return low, high
        if low <= floor:
            raise ValueError("no root inside the allowed range")
        high, step = low, step * 2.0


@dataclass(frozen=True)
class _Chart:
    """A chart family with the grid used to evaluate its run length.

    Attributes:
        kind: ``"ewma"`` or ``"cusum"``.
        param: ``lambda`` of the EWMA or ``k`` of the CUSUM.
        n_states: Statistic nodes.
        n_z: Noise nodes.
        z_span: Noise half-width.
        quad: Quadrature points per piece.

    References:
        [EQ-MEAS-QC-062]. No mathematical equation is evaluated.

    """

    kind: str
    param: float
    n_states: int
    n_z: int
    z_span: float
    quad: int

    @_equation("EQ-MEAS-QC-050")
    def arl(self, limit: float, phi: float) -> float:
        """Return the in-control average run length at a limit.

        Args:
            limit: ``L`` (EWMA) or ``h`` (CUSUM).
            phi: Autocorrelation of the readings.

        Returns:
            The run length from [EQ-MEAS-QC-050].

        References:
            [EQ-MEAS-QC-050].

        """
        if self.kind == "ewma":
            return ewma_arl_ar1(
                self.param,
                limit,
                phi=phi,
                n_states=self.n_states,
                n_z=self.n_z,
                z_span=self.z_span,
                quad=self.quad,
            )
        return cusum_arl_ar1(
            self.param,
            limit,
            phi=phi,
            n_states=self.n_states,
            n_z=self.n_z,
            z_span=self.z_span,
            quad=self.quad,
        )

    @_equation("EQ-MEAS-QC-062")
    def design(self, target: float, phi: float, guess: float) -> float:
        """Return the limit whose run length at ``phi`` equals the target.

        Args:
            target: Target in-control run length.
            phi: Autocorrelation used in the design.
            guess: Starting value for the secant iteration (and the bracket
                that replaces it if the secant leaves the allowed range).

        Returns:
            The limit.

        Raises:
            ValueError: If the target cannot be reached by a limit in range.

        References:
            [EQ-MEAS-QC-062]. Solves ``ARL(L; phi) = target`` (increasing in
            ``L``) on the log scale by the secant method, falling back to a
            bracketed Illinois iteration.

        """
        log_target = math.log(target)

        def func(limit: float) -> float:
            """Return ``log ARL(L) - log target``.

            Args:
                limit: Limit.

            Returns:
                The log difference.

            References:
                [EQ-MEAS-QC-062].

            """
            return math.log(max(self.arl(limit, phi), 1e-300)) - log_target

        x0, x1 = guess, guess + 0.05
        f0, f1 = func(x0), func(x1)
        for _ in range(12):
            if f1 == f0:
                break
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            if not _MIN_LIMIT <= x2 <= _MAX_LIMIT:
                break
            x0, f0, x1, f1 = x1, f1, x2, func(x2)
            if abs(f1) < 1e-10:
                return x1
        low, high = _bracket(func, guess, _MIN_LIMIT, _MAX_LIMIT)
        return _illinois(func, low, high, 1e-10)


@_equation("EQ-MEAS-QC-051")
def _make_chart(
    kind: str, param: float, n_states: int, n_z: int, z_span: float, quad: int
) -> _Chart:
    """Validate the grid and build a chart family.

    Args:
        kind: ``"ewma"`` or ``"cusum"``.
        param: ``lambda`` or ``k`` (already validated).
        n_states: Statistic nodes.
        n_z: Noise nodes.
        z_span: Noise half-width.
        quad: Quadrature points per piece.

    Returns:
        The chart family.

    References:
        [EQ-MEAS-QC-051]. No mathematical equation is evaluated.

    """
    return _Chart(
        kind,
        param,
        _check_count(n_states, "n_states", 1),
        _check_count(n_z, "n_z", 2),
        _check_span(z_span),
        _check_count(quad, "quad", 2),
    )


@_equation("EQ-MEAS-QC-062")
def _check_target(target_arl: float) -> float:
    """Validate a target run length.

    Args:
        target_arl: Target.

    Returns:
        The finite value above one.

    Raises:
        ValueError: If it is not above one.

    References:
        [EQ-MEAS-QC-062]. No mathematical equation is evaluated.

    """
    target = require_finite_real(target_arl, name="target_arl")
    if target <= 1.0:
        raise ValueError("target_arl must exceed 1")
    return target


@_equation("EQ-MEAS-QC-062")
@_scientific_method(
    "uncertis.ewma_limit_for_arl_ar1",
    operation="measurement.quality_control.control_limit_design",
)
def ewma_limit_for_arl_ar1(
    smoothing: float,
    target_arl: float,
    *,
    phi: float,
    n_states: int = 12,
    n_z: int = 10,
    z_span: float = 4.0,
    quad: int = 32,
) -> float:
    """Return the EWMA width ``L`` whose in-control run length is the target.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        target_arl: Wanted in-control average run length, above one.
        phi: Lag-one autocorrelation in ``(-1, 1)`` of the design.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        ``L`` with ``ewma_arl_ar1(smoothing, L, phi=phi) = target_arl`` on the
        given grid.

    Raises:
        ValueError: If a parameter is out of range or the target cannot be
            met with ``0.05 <= L <= 12``.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-062].

    """
    lam, _ = _check_ewma(smoothing, 1.0)
    chart = _make_chart("ewma", lam, n_states, n_z, z_span, quad)
    return chart.design(_check_target(target_arl), _check_phi(phi), 2.5)


@_equation("EQ-MEAS-QC-062")
@_scientific_method(
    "uncertis.cusum_limit_for_arl_ar1",
    operation="measurement.quality_control.arl_design_limit",
)
def cusum_limit_for_arl_ar1(
    k: float,
    target_arl: float,
    *,
    phi: float,
    n_states: int = 12,
    n_z: int = 10,
    z_span: float = 4.0,
    quad: int = 32,
) -> float:
    """Return the CUSUM threshold ``h`` whose in-control run length is the target.

    Args:
        k: Reference value, ``>= 0``.
        target_arl: Wanted in-control average run length, above one.
        phi: Lag-one autocorrelation in ``(-1, 1)`` of the design.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        ``h`` with ``cusum_arl_ar1(k, h, phi=phi) = target_arl`` on the given
        grid.

    Raises:
        ValueError: If a parameter is out of range or the target cannot be
            met with ``0.05 <= h <= 12``.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-062].

    """
    allowance, _ = _check_cusum(k, 1.0)
    chart = _make_chart("cusum", allowance, n_states, n_z, z_span, quad)
    return chart.design(_check_target(target_arl), _check_phi(phi), 3.0)


@dataclass(frozen=True)
class EstimatedLimitStudy:
    """In-control run length when the limit is designed with an estimated phi.

    Attributes:
        target_arl: Run length the limit is designed to give at the estimate.
        phi: True autocorrelation of the readings.
        n_readings: Length of the Phase I record.
        correction: Constant added to the designed limit.
        phi_hat: Quadrature nodes of the estimate, ascending.
        weights: Quadrature weights of the law of the estimate (sum one).
        limits: Limit used at each node, ``L(phi_hat) + correction``.
        arls: In-control run length at the true ``phi`` for each node.
        mean_arl: Mean run length over the law of the estimate.
        std_arl: Standard deviation of the run length over the law.
        mean_rate: Mean of ``1 / ARL`` over the law of the estimate.
        quantile_levels: Levels of the quantiles reported.
        quantile_arls: Quantiles of the run length over the law.

    References:
        [EQ-MEAS-QC-062]. No mathematical equation is evaluated.

    """

    target_arl: float
    phi: float
    n_readings: int
    correction: float
    phi_hat: tuple[float, ...]
    weights: tuple[float, ...]
    limits: tuple[float, ...]
    arls: tuple[float, ...]
    mean_arl: float
    std_arl: float
    mean_rate: float
    quantile_levels: tuple[float, ...]
    quantile_arls: tuple[float, ...]


@_equation("EQ-MEAS-QC-061")
def _law_nodes(mean: float, sd: float, count: int) -> tuple[list[float], list[float]]:
    """Return quadrature nodes and weights of the normal law of the estimate.

    Args:
        mean: Mean of the estimate.
        sd: Standard deviation of the estimate.
        count: Number of Gauss-Hermite nodes.

    Returns:
        The nodes ``mean + sd z_i`` (ascending) and the weights, which sum to
        one.

    Raises:
        ValueError: If a node lies outside ``(-0.95, 0.95)``, where the
            autocorrelation grid solution is not usable.

    References:
        [EQ-MEAS-QC-061]. Probabilists' Gauss-Hermite rule for ``E[A(X)]``,
        ``X ~ N(mean, sd^2)``, exact for polynomials of degree
        ``2 count - 1`` in ``X``.

    """
    z, w = gauss_hermite(count)
    xs = [mean + sd * v for v in z]
    if xs[0] <= -_PHI_CAP or xs[-1] >= _PHI_CAP:
        raise ValueError(
            "the quadrature nodes of the estimate leave (-0.95, 0.95); use a "
            "longer record or fewer n_law"
        )
    return xs, list(w)


@_equation("EQ-MEAS-QC-062")
def _study(
    chart: _Chart,
    target: float,
    phi: float,
    n_readings: int,
    bias: float,
    correction: float,
    n_law: int,
    levels: tuple[float, ...],
    designs: list[float] | None,
) -> EstimatedLimitStudy:
    """Evaluate the run-length law for limits designed at an estimate.

    Args:
        chart: Chart family and grid.
        target: Target run length at the estimate.
        phi: True autocorrelation.
        n_readings: Phase I record length.
        bias: Bias of the estimate.
        correction: Constant added to the designed limits.
        n_law: Gauss-Hermite nodes for the law of the estimate.
        levels: Quantile levels in ``(0, 1)``.
        designs: Designed limits at the nodes (without the correction), or
            ``None`` to compute them.

    Returns:
        The study.

    Raises:
        ValueError: If the run length is not increasing in the estimate, so
            that quantiles cannot be mapped.

    References:
        [EQ-MEAS-QC-062].

    """
    mean, sd = lag_one_estimate_law(phi, n_readings, bias=bias)
    nodes, weights = _law_nodes(mean, sd, n_law)
    if designs is None:
        designs = _designs(chart, target, nodes)
    limits = [d + correction for d in designs]
    if min(limits) < _MIN_LIMIT:
        raise ValueError("the correction makes a limit non-positive")
    arls = [chart.arl(lim, phi) for lim in limits]
    if any(b < a for a, b in pairwise(arls)):
        raise ValueError("the run length is not increasing in the estimate")
    mean_arl = math.fsum(w * a for w, a in zip(weights, arls, strict=True))
    var = math.fsum(w * (a - mean_arl) ** 2 for w, a in zip(weights, arls, strict=True))
    rate = math.fsum(w / a for w, a in zip(weights, arls, strict=True))
    quantiles = []
    for level in levels:
        at = min(max(mean + sd * _NORMAL.inv_cdf(level), -_PHI_CAP), _PHI_CAP)
        design = chart.design(target, at, designs[len(designs) // 2])
        quantiles.append(chart.arl(design + correction, phi))
    return EstimatedLimitStudy(
        target,
        phi,
        n_readings,
        correction,
        tuple(nodes),
        tuple(weights),
        tuple(limits),
        tuple(arls),
        mean_arl,
        math.sqrt(var),
        rate,
        levels,
        tuple(quantiles),
    )


@_equation("EQ-MEAS-QC-062")
def _designs(chart: _Chart, target: float, nodes: list[float]) -> list[float]:
    """Return the designed limits at the nodes of the estimate.

    Args:
        chart: Chart family and grid.
        target: Target run length.
        nodes: Estimates in ascending order.

    Returns:
        The limit for each node; each design starts at the limit extrapolated
        from the two previous nodes.

    References:
        [EQ-MEAS-QC-062]. Evaluates ``L(phi_hat)`` of the design equation.

    """
    out: list[float] = []
    guess = 2.5 if chart.kind == "ewma" else 3.0
    for index, node in enumerate(nodes):
        if index >= 2:
            slope = (out[-1] - out[-2]) / (nodes[index - 1] - nodes[index - 2])
            guess = out[-1] + slope * (node - nodes[index - 1])
        guess = chart.design(target, node, guess)
        out.append(guess)
    return out


@_equation("EQ-MEAS-QC-062")
def _check_levels(levels: tuple[float, ...]) -> tuple[float, ...]:
    """Validate quantile levels.

    Args:
        levels: Levels.

    Returns:
        The levels as a tuple.

    Raises:
        ValueError: If a level is not in ``(0, 1)``.

    References:
        [EQ-MEAS-QC-062]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(p, name="levels") for p in levels)
    if any(not 0.0 < p < 1.0 for p in out):
        raise ValueError("levels must lie in (0, 1)")
    return out


@_equation("EQ-MEAS-QC-062")
@_scientific_method(
    "uncertis.ewma_estimated_phi_study",
    operation="measurement.quality_control.estimated_limit_study",
)
def ewma_estimated_phi_study(
    smoothing: float,
    *,
    target_arl: float,
    phi: float,
    n_readings: int,
    bias: float = 0.0,
    correction: float = 0.0,
    n_law: int = 9,
    levels: tuple[float, ...] = (0.05, 0.5, 0.95),
    n_states: int = 12,
    n_z: int = 10,
    z_span: float = 4.0,
    quad: int = 32,
) -> EstimatedLimitStudy:
    """In-control run length of an EWMA whose limit uses an estimated phi.

    The limit is ``L(phi_hat)`` plus ``correction``, with ``L`` the width that
    gives ``target_arl`` at ``phi_hat``. The run length actually obtained is
    ``ewma_arl_ar1`` at the true ``phi``, averaged over the normal law of
    ``phi_hat`` of :func:`lag_one_estimate_law`.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        target_arl: Run length the design gives at the estimate.
        phi: True lag-one autocorrelation in ``(-1, 1)``.
        n_readings: Length of the Phase I record.
        bias: Added to the mean of the estimate.
        correction: Constant added to the designed width.
        n_law: Gauss-Hermite nodes for the law of the estimate.
        levels: Quantile levels of the run length, in ``(0, 1)``.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The study.

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-062].

    """
    lam, _ = _check_ewma(smoothing, 1.0)
    chart = _make_chart("ewma", lam, n_states, n_z, z_span, quad)
    return _study(
        chart,
        _check_target(target_arl),
        _check_phi(phi),
        _check_count(n_readings, "n_readings", 3),
        require_finite_real(bias, name="bias"),
        require_finite_real(correction, name="correction"),
        _check_count(n_law, "n_law", 2),
        _check_levels(levels),
        None,
    )


@_equation("EQ-MEAS-QC-062")
def cusum_estimated_phi_study(
    k: float,
    *,
    target_arl: float,
    phi: float,
    n_readings: int,
    bias: float = 0.0,
    correction: float = 0.0,
    n_law: int = 9,
    levels: tuple[float, ...] = (0.05, 0.5, 0.95),
    n_states: int = 12,
    n_z: int = 10,
    z_span: float = 4.0,
    quad: int = 32,
) -> EstimatedLimitStudy:
    """In-control run length of a CUSUM whose threshold uses an estimated phi.

    See :func:`ewma_estimated_phi_study`; the threshold is ``h(phi_hat)`` plus
    ``correction``.

    Args:
        k: Reference value, ``>= 0``.
        target_arl: Run length the design gives at the estimate.
        phi: True lag-one autocorrelation in ``(-1, 1)``.
        n_readings: Length of the Phase I record.
        bias: Added to the mean of the estimate.
        correction: Constant added to the designed threshold.
        n_law: Gauss-Hermite nodes for the law of the estimate.
        levels: Quantile levels of the run length, in ``(0, 1)``.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The study.

    Raises:
        ValueError: If a parameter is out of range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-062].

    """
    allowance, _ = _check_cusum(k, 1.0)
    chart = _make_chart("cusum", allowance, n_states, n_z, z_span, quad)
    return _study(
        chart,
        _check_target(target_arl),
        _check_phi(phi),
        _check_count(n_readings, "n_readings", 3),
        require_finite_real(bias, name="bias"),
        require_finite_real(correction, name="correction"),
        _check_count(n_law, "n_law", 2),
        _check_levels(levels),
        None,
    )


@_equation("EQ-MEAS-QC-063")
def _correction(
    chart: _Chart,
    target: float,
    phi: float,
    n_readings: int,
    bias: float,
    n_law: int,
    criterion: str,
) -> float:
    """Solve for the additive correction that meets the target in expectation.

    Args:
        chart: Chart family and grid.
        target: Target run length.
        phi: True (planning) autocorrelation.
        n_readings: Phase I record length.
        bias: Bias of the estimate.
        n_law: Gauss-Hermite nodes.
        criterion: ``"arl"`` for ``E[A] = target`` or ``"rate"`` for
            ``E[1 / A] = 1 / target``.

    Returns:
        The correction ``c``.

    Raises:
        ValueError: If the criterion is unknown or no correction is found.

    References:
        [EQ-MEAS-QC-063]. Root of ``E[A_c] / T - 1`` (or ``1 - T E[1 / A_c]``),
        increasing in ``c``.

    """
    if criterion not in ("arl", "rate"):
        raise ValueError("criterion must be 'arl' or 'rate'")
    mean, sd = lag_one_estimate_law(phi, n_readings, bias=bias)
    nodes, weights = _law_nodes(mean, sd, n_law)
    designs = _designs(chart, target, nodes)

    def func(c: float) -> float:
        """Return the criterion residual at a correction.

        Args:
            c: Additive correction.

        Returns:
            ``E[A_c] / T - 1`` or ``1 - T E[1 / A_c]``.

        References:
            [EQ-MEAS-QC-063].

        """
        arls = [chart.arl(max(d + c, _MIN_LIMIT), phi) for d in designs]
        if criterion == "arl":
            mean_arl = math.fsum(w * a for w, a in zip(weights, arls, strict=True))
            return mean_arl / target - 1.0
        rate = math.fsum(w / a for w, a in zip(weights, arls, strict=True))
        return 1.0 - target * rate

    low, high = _bracket(func, 0.0, _MIN_LIMIT - min(designs), _MAX_LIMIT)
    return _illinois(func, low, high, 1e-10)


@_equation("EQ-MEAS-QC-063")
@_scientific_method(
    "uncertis.ewma_limit_correction",
    operation="measurement.quality_control.limit_correction",
)
def ewma_limit_correction(
    smoothing: float,
    *,
    target_arl: float,
    phi: float,
    n_readings: int,
    criterion: str = "arl",
    bias: float = 0.0,
    n_law: int = 9,
    n_states: int = 12,
    n_z: int = 10,
    z_span: float = 4.0,
    quad: int = 32,
) -> float:
    """Return the constant added to the EWMA width that meets the target.

    The width used is ``L(phi_hat) + c``. With ``criterion = "arl"`` the
    constant makes the mean in-control run length over the law of the estimate
    equal ``target_arl``; with ``"rate"`` it makes the mean false-alarm rate
    ``E[1 / ARL]`` equal ``1 / target_arl``. The constant depends on the
    planning value ``phi`` and on ``n_readings``.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        target_arl: Target in-control run length.
        phi: Planning value of the true autocorrelation.
        n_readings: Length of the Phase I record.
        criterion: ``"arl"`` or ``"rate"``.
        bias: Added to the mean of the estimate.
        n_law: Gauss-Hermite nodes for the law of the estimate.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The correction ``c`` (negative when the estimate makes the run length
        too long on average, positive when too short).

    Raises:
        ValueError: If a parameter is out of range or no correction exists in
            the allowed range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-063].

    """
    lam, _ = _check_ewma(smoothing, 1.0)
    chart = _make_chart("ewma", lam, n_states, n_z, z_span, quad)
    return _correction(
        chart,
        _check_target(target_arl),
        _check_phi(phi),
        _check_count(n_readings, "n_readings", 3),
        require_finite_real(bias, name="bias"),
        _check_count(n_law, "n_law", 2),
        criterion,
    )


@_equation("EQ-MEAS-QC-063")
@_scientific_method(
    "uncertis.cusum_limit_correction",
    operation="measurement.quality_control.limit_correction",
)
def cusum_limit_correction(
    k: float,
    *,
    target_arl: float,
    phi: float,
    n_readings: int,
    criterion: str = "arl",
    bias: float = 0.0,
    n_law: int = 9,
    n_states: int = 12,
    n_z: int = 10,
    z_span: float = 4.0,
    quad: int = 32,
) -> float:
    """Return the constant added to the CUSUM threshold that meets the target.

    See :func:`ewma_limit_correction`; the threshold used is ``h(phi_hat) + c``.

    Args:
        k: Reference value, ``>= 0``.
        target_arl: Target in-control run length.
        phi: Planning value of the true autocorrelation.
        n_readings: Length of the Phase I record.
        criterion: ``"arl"`` or ``"rate"``.
        bias: Added to the mean of the estimate.
        n_law: Gauss-Hermite nodes for the law of the estimate.
        n_states: Number of Chebyshev nodes of the statistic.
        n_z: Number of Chebyshev nodes of the last noise value.
        z_span: Half-width of the noise range of the integral.
        quad: Gauss-Legendre points per integration piece.

    Returns:
        The correction ``c``.

    Raises:
        ValueError: If a parameter is out of range or no correction exists in
            the allowed range.
            A grid too coarse for the chain (a discretised run length below one)
            is refused, as is a limit search that meets one; a value that is
            returned is not certified converged, so compare two grids.

    References:
        [EQ-MEAS-QC-063].

    """
    allowance, _ = _check_cusum(k, 1.0)
    chart = _make_chart("cusum", allowance, n_states, n_z, z_span, quad)
    return _correction(
        chart,
        _check_target(target_arl),
        _check_phi(phi),
        _check_count(n_readings, "n_readings", 3),
        require_finite_real(bias, name="bias"),
        _check_count(n_law, "n_law", 2),
        criterion,
    )
