"""Box-Jenkins identification of a transfer function and a noise model.

The Box-Jenkins model of a record ``(y, u)`` is ``y_t = q^-k B(q) / F(q) u_t +
C(q) / D(q) e_t`` with white ``e``. The four polynomials are ``B(q) = b_1 + ..
+ b_nb q^-(nb-1)``, ``F(q) = 1 + f_1 q^-1 + .. + f_nf q^-nf``, ``C(q) = 1 +
c_1 q^-1 + .. + c_nc q^-nc`` and ``D(q) = 1 + d_1 q^-1 + .. + d_nd q^-nd``;
the transfer function and the noise model share no parameter, which is what
distinguishes the structure from ARX and ARMAX (``F = D = A``, not provided
here as a constrained fit) and generalizes the output-error model of
:func:`uncertis.measurement.dynamics.armax.output_error_fit` (``nc = nd = 0``).

**Prediction error** (derived here). With ``w = q^-k B / F u`` simulated from
rest, ``v_t = y_t - w_t`` and the noise ``v = (C / D) e``, the one-step
prediction error is ``e = (D / C) v``, computed by the recursion ``e_t = v_t +
sum_j d_j v_(t-j) - sum_i c_i e_(t-i)`` with every sample before ``t = 0``
equal to zero. For a record generated from rest by the model with the true
parameters, the recursion returns the generating innovations up to rounding
(checked in the tests) [EQ-MEAS-SIG-140]. The first ``discard`` errors can be
left out of the criterion ``sum e_t^2``; the recursion itself always starts
at ``t = 0``.

**Sensitivities** (derived here). Differentiating ``C e = D v`` gives, with
each column a linear recursion through ``1 / C`` of a source: for ``b_j`` and
``f_i`` the source is ``-D`` applied to the derivative of the simulated
output ``w`` (the output-error sensitivities of
:func:`uncertis.measurement.dynamics.armax.output_error_fit`), for ``c_l`` the source
is ``-e_(t-l)`` and for ``d_l`` the source is ``+v_(t-l)``. The analytic
Jacobian equals central finite differences of the prediction error in the
tests [EQ-MEAS-SIG-141].

**Fit.** Gauss-Newton with step halving minimizes ``sum e_t^2``: each step
solves ``J delta = -e`` by Householder QR and is halved until the criterion
does not increase and ``F`` and ``D`` are stable and ``C`` is minimum phase
(all roots inside the unit circle); a start or an ``initial`` vector that
violates this is refused, and the iteration is refused when no step helps or
when it has not converged. A step is accepted when the criterion does not
increase (no relative slack) and convergence means that the largest component
of the full, undamped Gauss-Newton step is at most ``tolerance``, or that the
decrease predicted by the linearization, ``||J delta||^2``, is at most
``16 eps`` times the criterion while the line search ends on a step too small
to change the parameters in floating point or finds no decrease down to
``2^-30`` (the
criterion cannot resolve the step: the
iterate is stationary to rounding and the last full step may exceed
``tolerance``; measured on Linux at 4.7e-9 for an over-parametrized
candidate). When the admissibility test alone cuts a step to at most
``tolerance`` while the full step is larger, the iterate lies on the stability
boundary, is not stationary and has no valid covariance, and the fit is
refused. Measured, not assumed: on the 12
candidates that carry ``C`` or ``D`` of a 16-candidate grid of one seeded
record, an acceptance with a relative slack of ``1e-14`` left 4 candidates
without convergence to ``tolerance = 1e-10`` in 200 iterations (the slack lets
overshoots through), whereas acceptance without slack reached it for all 12
in 8 to 84 iterations (procedure in ADR-0311). The cause of the
overshoot was not analysed beyond that switch. The covariance
is ``s^2 (J^T J)^-1`` with ``s^2 = SSE / (n - p)`` at the final estimate, and
the intervals use Student's t on ``n - p`` degrees of freedom as a
finite-sample convention, as in the other fits of this package
[EQ-MEAS-SIG-142].

**Start.** Unless ``initial`` is given, ``(b, f)`` is the output-error fit
``OE(nb, nf)`` of the same record and sample range, ``c`` is zero, and ``d``
is the least-squares AR(nd) fit of the output-error residual ``v`` over the
whole record
(``v_t = -sum d_j v_(t-j) + e_t`` for ``t >= nd``) [EQ-MEAS-SIG-142]. With
``nc = nd = 0`` this start is already the output-error solution, so the
Gauss-Newton loop takes one step that moves it by rounding only; the tests
also start from a displaced vector to run the iteration itself.

**Order selection.** :func:`select_box_jenkins_order` fits every ``(nb, nc,
nd, nf)`` of a grid and scores AIC, AICc and BIC with
:func:`uncertis.measurement.dynamics.output_error_order.output_error_criteria` on the
prediction-error sum of squares of a common sample, so that the conventions
(the noise variance is counted only in AICc, a floor for noise-free records,
ties to fewer coefficients) are those of
:func:`uncertis.measurement.dynamics.output_error_order.select_output_error_order`,
which it reproduces for ``nc = nd = 0`` [EQ-MEAS-SIG-143]. The criteria are
classical and were not read here. A candidate whose fit is refused is listed
in ``failures``.

Classical and not read: the Box-Jenkins structure and the prediction-error
method are textbook material that was not consulted in this work; every
formula above is written out and derived here and is checked in the tests by
a recursion for the innovations, finite differences, a scalar profile
minimization, a dense covariance and seeded simulations. Not claimed: a
proof of consistency or asymptotic normality (the Wald intervals are
validated by one seeded coverage study only), an ARMAX fit with ``F = D``
imposed, identifiability beyond the rank check of the sensitivity matrix, and
global optimality of the Gauss-Newton limit (it is a local minimizer found
from the start described above).

Complexity: ``O(iterations n p (nf + nc + nd + p))`` time for one fit and
``O(n p)`` memory.

References:
    [EQ-MEAS-SIG-052], [EQ-MEAS-SIG-133], [EQ-MEAS-SIG-140],
    [EQ-MEAS-SIG-141], [EQ-MEAS-SIG-142], [EQ-MEAS-SIG-143].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics._shared import grid as _grid
from uncertis.measurement.dynamics.armax import (
    _check_orders,
    _check_rank,
    _intervals,
    _names,
    _oe_simulate,
    _series,
    _standard_errors,
    output_error_fit,
)
from uncertis.measurement.dynamics.output_error_order import (
    OutputErrorCriteria,
    output_error_criteria,
)
from uncertis.measurement.signal.signal import _stable
from uncertis.numerics.linalg import householder_qr

__all__ = [
    "BoxJenkinsCandidate",
    "BoxJenkinsFit",
    "BoxJenkinsOrderSelection",
    "box_jenkins_fit",
    "box_jenkins_prediction_errors",
    "box_jenkins_sensitivities",
    "select_box_jenkins_order",
]

_DIVERGED = 1e100


@dataclass(frozen=True)
class BoxJenkinsFit:
    """A fitted Box-Jenkins model.

    Attributes:
        nb: Number of ``b`` coefficients.
        nf: Number of ``f`` coefficients.
        nc: Number of ``c`` coefficients.
        nd: Number of ``d`` coefficients.
        delay: Input delay ``k`` in samples.
        b: Estimates ``b_1 .. b_nb``.
        f: Estimates ``f_1 .. f_nf``.
        c: Estimates ``c_1 .. c_nc``.
        d: Estimates ``d_1 .. d_nd``.
        covariance: ``s^2 (J^T J)^-1`` of ``(b, f, c, d)``.
        residual_variance: ``s^2 = SSE / (n - p)``.
        residuals: Prediction errors at the used samples.
        n_rows: Number of samples in the criterion.
        dof: ``n - p``.
        iterations: Number of Gauss-Newton iterations.
        last_change: Largest step component of the last iteration.
        f_stable: Whether ``F`` has all roots inside the unit circle.
        d_stable: Whether ``D`` has all roots inside the unit circle.
        minimum_phase: Whether ``C`` has all roots inside the unit circle.
        min_relative_pivot: Smallest ``|R_jj| / ||J_j||`` of the last QR.
        names: Parameter names ``b1 ..``, ``f1 ..``, ``c1 ..``, ``d1 ..``.
        start: The starting vector ``(b, f, c, d)``.

    References:
        [EQ-MEAS-SIG-142].

    """

    nb: int
    nf: int
    nc: int
    nd: int
    delay: int
    b: tuple[float, ...]
    f: tuple[float, ...]
    c: tuple[float, ...]
    d: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    residual_variance: float
    residuals: tuple[float, ...]
    n_rows: int
    dof: int
    iterations: int
    last_change: float
    f_stable: bool
    d_stable: bool
    minimum_phase: bool
    min_relative_pivot: float
    names: tuple[str, ...]
    start: tuple[float, ...]

    @property
    @_equation("EQ-MEAS-SIG-142")
    def theta(self) -> tuple[float, ...]:
        """Return the parameter vector ``(b, f, c, d)``.

        Returns:
            The concatenation of ``b``, ``f``, ``c`` and ``d``.

        References:
            [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

        """
        return self.b + self.f + self.c + self.d

    @property
    @_equation("EQ-MEAS-SIG-142")
    def standard_errors(self) -> tuple[float, ...]:
        """Return the standard errors, the square roots of the diagonal.

        Returns:
            One standard error per parameter.

        References:
            [EQ-MEAS-SIG-142].

        """
        return _standard_errors(self.covariance)

    @_equation("EQ-MEAS-SIG-142")
    def intervals(self, level: float = 0.95) -> tuple[tuple[float, float], ...]:
        """Return Student-t confidence intervals of the parameters.

        Args:
            level: Two-sided confidence level in ``(0, 1)``.

        Returns:
            ``(low, high)`` per parameter.

        Raises:
            ValueError: If ``level`` is not in ``(0, 1)``.

        References:
            [EQ-MEAS-SIG-142].

        """
        return _intervals(self.theta, self.standard_errors, self.dof, level)


_ROUNDING_DECREASE = 16.0 * 2.0**-52
"""Relative decrease of the criterion below which a step is rounding noise."""


@_equation("EQ-MEAS-SIG-142")
def _split(
    theta: Sequence[float], orders: tuple[int, int, int, int]
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Split ``(b, f, c, d)`` into its four coefficient lists.

    Args:
        theta: Parameter vector.
        orders: ``(nb, nf, nc, nd)``.

    Returns:
        ``(b, f, c, d)``.

    References:
        [EQ-MEAS-SIG-142]. No mathematical equation is evaluated.

    """
    nb, nf, nc, nd = orders
    t = list(theta)
    return (
        t[:nb],
        t[nb : nb + nf],
        t[nb + nf : nb + nf + nc],
        t[nb + nf + nc : nb + nf + nc + nd],
    )


@_equation("EQ-MEAS-SIG-142")
def _admissible(theta: Sequence[float], orders: tuple[int, int, int, int]) -> bool:
    """Return whether ``F`` and ``D`` are stable and ``C`` is minimum phase.

    Args:
        theta: Parameter vector ``(b, f, c, d)``.
        orders: ``(nb, nf, nc, nd)``.

    Returns:
        ``True`` when all three polynomials have their roots inside the unit
        circle.

    References:
        [EQ-MEAS-SIG-142].

    """
    _, f, c, d = _split(theta, orders)
    return all(_stable([-v for v in poly]) for poly in (f, c, d))


@_equation("EQ-MEAS-SIG-140")
@_equation("EQ-MEAS-SIG-141")
def _run_inverse_c(source: Sequence[float], c: Sequence[float]) -> list[float]:
    """Return ``x`` with ``x_t = s_t - sum_i c_i x_(t-i)``, ``x`` zero before 0.

    Args:
        source: The source ``s``.
        c: ``c_1 .. c_nc``.

    Returns:
        The filtered series, ``s / C``.

    Raises:
        ValueError: If the recursion diverges (``C`` not minimum phase).

    References:
        [EQ-MEAS-SIG-140], [EQ-MEAS-SIG-141].

    """
    out: list[float] = []
    for t, value in enumerate(source):
        for i, coefficient in enumerate(c, start=1):
            if t - i >= 0:
                value -= coefficient * out[t - i]
        if not abs(value) < _DIVERGED:
            raise ValueError(
                "the prediction-error recursion diverged: the C polynomial is "
                "not minimum phase"
            )
        out.append(value)
    return out


@_equation("EQ-MEAS-SIG-140")
def _times_d(series: Sequence[float], d: Sequence[float]) -> list[float]:
    """Return ``x_t + sum_j d_j x_(t-j)``, the series multiplied by ``D``.

    Args:
        series: The series ``x``, zero before index 0.
        d: ``d_1 .. d_nd``.

    Returns:
        The product ``D x``.

    References:
        [EQ-MEAS-SIG-140].

    """
    out = list(series)
    for t in range(len(out)):
        for j, coefficient in enumerate(d, start=1):
            if t - j >= 0:
                out[t] += coefficient * series[t - j]
    return out


@_equation("EQ-MEAS-SIG-140")
@_equation("EQ-MEAS-SIG-141")
def _bj_evaluate(
    ys: Sequence[float],
    us: Sequence[float],
    theta: Sequence[float],
    orders: tuple[int, int, int, int],
    delay: int,
    *,
    sensitivities: bool,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Return the noise ``v``, the prediction errors and their Jacobian rows.

    Args:
        ys: Output samples.
        us: Input samples.
        theta: Parameter vector ``(b, f, c, d)``.
        orders: ``(nb, nf, nc, nd)``.
        delay: Input delay.
        sensitivities: Whether to compute ``d e_t / d theta``.

    Returns:
        ``(v, e, J)``; ``J`` has one row per sample and is empty when
        ``sensitivities`` is false.

    Raises:
        ValueError: If the recursion diverges.

    Equation:
        [EQ-MEAS-SIG-140], [EQ-MEAS-SIG-141].

    References:
        [EQ-MEAS-SIG-140], [EQ-MEAS-SIG-141].

    """
    nb, nf, nc, nd = orders
    n = len(ys)
    _, _, c, d = _split(theta, orders)
    w, jac = _oe_simulate(us, theta[: nb + nf], nb, delay, sensitivities=sensitivities)
    v = [ys[t] - w[t] for t in range(n)]
    e = _run_inverse_c(_times_d(v, d), c)
    if not sensitivities:
        return v, e, []
    columns: list[list[float]] = []
    for m in range(nb + nf):
        minus_dw = [-jac[t][m] for t in range(n)]
        columns.append(_run_inverse_c(_times_d(minus_dw, d), c))
    for lag in range(1, nc + 1):
        source = [-e[t - lag] if t >= lag else 0.0 for t in range(n)]
        columns.append(_run_inverse_c(source, c))
    for lag in range(1, nd + 1):
        source = [v[t - lag] if t >= lag else 0.0 for t in range(n)]
        columns.append(_run_inverse_c(source, c))
    rows = [[col[t] for col in columns] for t in range(n)]
    return v, e, rows


@_equation("EQ-MEAS-SIG-140")
def _check_series(
    y: Sequence[float], u: Sequence[float], delay: int
) -> tuple[list[float], list[float]]:
    """Return the validated output and input.

    Args:
        y: Output samples.
        u: Input samples.
        delay: Input delay, already validated.

    Returns:
        ``(ys, us)`` as float lists of the same length.

    Raises:
        ValueError: If a sample is not finite or the lengths differ.

    References:
        [EQ-MEAS-SIG-140]. No mathematical equation is evaluated.

    """
    ys, us = _series(y, "y"), _series(u, "u")
    if len(ys) != len(us):
        raise ValueError("y and u must have the same length")
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
        raise ValueError("delay must be a non-negative integer")
    return ys, us


@_equation("EQ-MEAS-SIG-140")
@_scientific_method(
    "uncertis.box_jenkins_prediction_errors",
    operation="measurement.dynamics.prediction_errors",
)
def box_jenkins_prediction_errors(
    y: Sequence[float],
    u: Sequence[float],
    b: Sequence[float],
    f: Sequence[float],
    c: Sequence[float],
    d: Sequence[float],
    delay: int = 1,
) -> tuple[float, ...]:
    """Return the one-step prediction errors of a Box-Jenkins model.

    The simulated output ``w = q^-k B / F u`` starts from rest, ``v = y - w``
    and ``e = (D / C) v`` with every sample before index 0 equal to zero.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        b: ``b_1 .. b_nb``, at least one.
        f: ``f_1 .. f_nf``.
        c: ``c_1 .. c_nc``.
        d: ``d_1 .. d_nd``.
        delay: Input delay in samples, at least 0.

    Returns:
        ``e_0 .. e_(N-1)``.

    Raises:
        ValueError: If the series are invalid, ``b`` is empty, a coefficient
            is not finite or the recursion diverges.

    Equation:
        [EQ-MEAS-SIG-140].

    References:
        [EQ-MEAS-SIG-140].

    """
    ys, us = _check_series(y, u, delay)
    theta = _series([*b, *f, *c, *d], "coefficient")
    if not b:
        raise ValueError("b needs at least one coefficient")
    orders = (len(b), len(f), len(c), len(d))
    return tuple(_bj_evaluate(ys, us, theta, orders, delay, sensitivities=False)[1])


@_equation("EQ-MEAS-SIG-141")
@_scientific_method(
    "uncertis.box_jenkins_sensitivities",
    operation="measurement.dynamics.prediction_error_jacobian",
)
def box_jenkins_sensitivities(
    y: Sequence[float],
    u: Sequence[float],
    b: Sequence[float],
    f: Sequence[float],
    c: Sequence[float],
    d: Sequence[float],
    delay: int = 1,
) -> tuple[tuple[float, ...], ...]:
    """Return the Jacobian ``d e_t / d (b, f, c, d)`` of the prediction errors.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        b: ``b_1 .. b_nb``, at least one.
        f: ``f_1 .. f_nf``.
        c: ``c_1 .. c_nc``.
        d: ``d_1 .. d_nd``.
        delay: Input delay in samples, at least 0.

    Returns:
        One row per sample, the columns in the order ``(b, f, c, d)``.

    Raises:
        ValueError: If the series are invalid, ``b`` is empty, a coefficient
            is not finite or the recursion diverges.

    Equation:
        [EQ-MEAS-SIG-141].

    References:
        [EQ-MEAS-SIG-141].

    """
    ys, us = _check_series(y, u, delay)
    theta = _series([*b, *f, *c, *d], "coefficient")
    if not b:
        raise ValueError("b needs at least one coefficient")
    orders = (len(b), len(f), len(c), len(d))
    rows = _bj_evaluate(ys, us, theta, orders, delay, sensitivities=True)[2]
    return tuple(tuple(row) for row in rows)


@_equation("EQ-MEAS-SIG-142")
def _ar_start(v: Sequence[float], nd: int, rank_tolerance: float) -> list[float]:
    """Return the least-squares AR(nd) coefficients ``d`` of a series.

    The regression is ``v_t = -sum d_j v_(t-j) + e_t`` for ``t >= nd``.

    Args:
        v: The output-error residual.
        nd: Order, at least 1.
        rank_tolerance: Relative pivot threshold of the QR factorization.

    Returns:
        ``d_1 .. d_nd``.

    Raises:
        ValueError: If the series is too short or the regression is rank
            deficient.

    Equation:
        [EQ-MEAS-SIG-142].

    References:
        [EQ-MEAS-SIG-142].

    """
    rows = [tuple(-v[t - j] for j in range(1, nd + 1)) for t in range(nd, len(v))]
    if len(rows) <= nd:
        raise ValueError("the record is too short for the AR start of D")
    qr = householder_qr(tuple(rows), rank_tolerance=rank_tolerance)
    _check_rank(qr, [f"d{j}" for j in range(1, nd + 1)], "AR start regression")
    return list(qr.solve(tuple(v[nd:])))


@_equation("EQ-MEAS-SIG-052")
@_equation("EQ-MEAS-SIG-140")
@_equation("EQ-MEAS-SIG-141")
@_equation("EQ-MEAS-SIG-142")
@_scientific_method(
    "uncertis.box_jenkins_fit", operation="measurement.dynamics.nonlinear_model_fit"
)
def box_jenkins_fit(
    y: Sequence[float],
    u: Sequence[float],
    nb: int,
    nf: int,
    nc: int,
    nd: int,
    delay: int = 1,
    *,
    discard: int = 0,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iter: int = 100,
    rank_tolerance: float = 1e-10,
) -> BoxJenkinsFit:
    """Fit ``y = q^-k B / F u + C / D e`` by minimizing the squared prediction error.

    The criterion is ``sum e_t^2`` over ``t >= discard`` of the prediction
    errors of :func:`box_jenkins_prediction_errors`. Each Gauss-Newton step
    solves ``J delta = -e`` by Householder QR with the sensitivities of
    :func:`box_jenkins_sensitivities` and is halved until the criterion does
    not increase and ``F`` and ``D`` stay stable and ``C`` minimum phase. The
    start is the output-error fit with ``c = 0`` and the AR(nd) fit of its
    residual for ``d`` unless ``initial`` is given. The covariance is ``s^2
    (J^T J)^-1`` [EQ-MEAS-SIG-142].

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        nb: Number of ``b`` coefficients, at least 1.
        nf: Number of ``f`` coefficients, at least 0.
        nc: Number of ``c`` coefficients, at least 0.
        nd: Number of ``d`` coefficients, at least 0.
        delay: Input delay in samples, at least 0.
        discard: Number of leading samples left out of the criterion.
        initial: Optional start ``(b, f, c, d)``.
        tolerance: Largest accepted Gauss-Newton step at convergence.
        max_iter: Maximum number of Gauss-Newton iterations.
        rank_tolerance: Relative pivot threshold of the QR factorization.

    Returns:
        A :class:`BoxJenkinsFit`.

    Raises:
        ValueError: If the data or orders are invalid, the start (or the
            output-error fit that provides it) is refused, the start has an
            unstable ``F`` or ``D`` or a ``C`` that is not minimum phase, the
            sensitivity matrix is rank deficient, no step decreases the
            criterion, or the iteration has not converged after ``max_iter``
            iterations.

    Equation:
        [EQ-MEAS-SIG-140], [EQ-MEAS-SIG-141], [EQ-MEAS-SIG-142].

    References:
        [EQ-MEAS-SIG-052], [EQ-MEAS-SIG-142].

    """
    _check_orders(
        (
            ("nb", nb, 1),
            ("nf", nf, 0),
            ("nc", nc, 0),
            ("nd", nd, 0),
            ("discard", discard, 0),
        ),
        delay,
        tolerance,
        max_iter,
    )
    ys, us = _check_series(y, u, delay)
    orders = (nb, nf, nc, nd)
    p = nb + nf + nc + nd
    n = len(ys) - discard
    if n <= p:
        raise ValueError("more samples than parameters are required")
    names = _names(("b", nb), ("f", nf), ("c", nc), ("d", nd))
    if initial is None:
        oe = output_error_fit(
            ys,
            us,
            nb,
            nf,
            delay,
            discard=discard,
            tolerance=tolerance,
            max_iter=max_iter,
            rank_tolerance=rank_tolerance,
        )
        theta = list(oe.theta) + [0.0] * nc
        if nd:
            w, _ = _oe_simulate(us, oe.theta, nb, delay, sensitivities=False)
            ar = _ar_start([ys[t] - w[t] for t in range(len(ys))], nd, rank_tolerance)
            theta += ar
    else:
        theta = _series(initial, "initial")
        if len(theta) != p:
            raise ValueError("initial must have nb + nf + nc + nd entries")
    if not _admissible(theta, orders):
        raise ValueError(
            "the starting F or D polynomial is not stable or C is not minimum "
            "phase; pass `initial`"
        )
    start = tuple(theta)

    def criterion(candidate: Sequence[float]) -> float:
        """Return the sum of squared prediction errors over the used samples.

        Args:
            candidate: Parameter vector ``(b, f, c, d)``.

        Returns:
            ``sum e_t^2`` for ``t >= discard``, ``inf`` when the recursion
            diverges.

        References:
            [EQ-MEAS-SIG-140].

        """
        try:
            _, e, _ = _bj_evaluate(
                ys, us, candidate, orders, delay, sensitivities=False
            )
        except ValueError:
            return math.inf
        return math.fsum(e[t] ** 2 for t in range(discard, len(ys)))

    sse = criterion(theta)
    if not math.isfinite(sse):
        raise ValueError("the prediction errors of the start diverge")
    iterations = 0
    while True:
        _, e, rows = _bj_evaluate(ys, us, theta, orders, delay, sensitivities=True)
        qr = householder_qr(
            tuple(tuple(r) for r in rows[discard:]), rank_tolerance=rank_tolerance
        )
        _check_rank(qr, names, "sensitivity matrix")
        delta = qr.solve(tuple(-e[t] for t in range(discard, len(ys))))
        change = max(abs(dx) for dx in delta)
        if change <= tolerance:
            break
        if iterations >= max_iter:
            raise ValueError(
                f"Gauss-Newton did not converge in {max_iter} iterations "
                f"(last full step {change:.3g})"
            )
        used = rows[discard:]
        predicted = math.fsum(
            math.fsum(r * dx for r, dx in zip(row, delta, strict=True)) ** 2
            for row in used
        )
        step, inadmissible, stalled = 1.0, False, False
        while True:
            cand = [x + step * dx for x, dx in zip(theta, delta, strict=True)]
            if _admissible(cand, orders):
                cand_sse = criterion(cand)
                if cand_sse <= sse:
                    stalled = (
                        tuple(cand) == tuple(theta)
                        and predicted <= _ROUNDING_DECREASE * sse
                    )
                    break
            else:
                inadmissible = True
            step *= 0.5
            if step < 2.0**-30:
                if predicted <= _ROUNDING_DECREASE * sse:
                    stalled = True
                    break
                raise ValueError("no Gauss-Newton step decreases the criterion")
        if stalled:
            break
        if inadmissible and step * change <= tolerance:
            raise ValueError(
                "the iteration stopped on the stability boundary of F, D or C "
                "(the admissibility test, not the criterion, limits the step; "
                f"full step {change:.3g}): the estimate is not stationary and "
                "has no valid covariance"
            )
        theta, sse = cand, cand_sse
        iterations += 1
    resid = tuple(e[discard:])
    dof = n - p
    s2 = math.fsum(r * r for r in resid) / dof
    ginv = qr.gram_inverse()
    pivots = [
        abs(qr.r[j][j]) / qr.column_norms[j] if qr.column_norms[j] > 0.0 else 0.0
        for j in range(p)
    ]
    b_hat, f_hat, c_hat, d_hat = _split(theta, orders)
    return BoxJenkinsFit(
        nb=nb,
        nf=nf,
        nc=nc,
        nd=nd,
        delay=delay,
        b=tuple(b_hat),
        f=tuple(f_hat),
        c=tuple(c_hat),
        d=tuple(d_hat),
        covariance=tuple(tuple(s2 * ginv[i][j] for j in range(p)) for i in range(p)),
        residual_variance=s2,
        residuals=resid,
        n_rows=n,
        dof=dof,
        iterations=iterations,
        last_change=change,
        f_stable=_stable([-v for v in f_hat]),
        d_stable=_stable([-v for v in d_hat]),
        minimum_phase=_stable([-v for v in c_hat]),
        min_relative_pivot=min(pivots),
        names=names,
        start=start,
    )


@dataclass(frozen=True)
class BoxJenkinsCandidate:
    """One fitted candidate order with its criteria.

    Attributes:
        orders: ``(nb, nc, nd, nf)``.
        criteria: The criteria on the common sample.
        fit: The fitted Box-Jenkins model.

    References:
        [EQ-MEAS-SIG-143].

    """

    orders: tuple[int, int, int, int]
    criteria: OutputErrorCriteria
    fit: BoxJenkinsFit


@dataclass(frozen=True)
class BoxJenkinsOrderSelection:
    """The result of an order search.

    Attributes:
        delay: The input delay used for every candidate.
        discard: Leading samples left out of every criterion.
        n_rows: Number of samples in each criterion.
        rss_floor: The floor of the sum of squares (``0`` when disabled).
        candidates: The fitted candidates in grid order.
        failures: ``(orders, message)`` of every refused candidate.
        best_aic: Candidate with the smallest AIC.
        best_aicc: Candidate with the smallest AICc.
        best_bic: Candidate with the smallest BIC.

    References:
        [EQ-MEAS-SIG-143].

    """

    delay: int
    discard: int
    n_rows: int
    rss_floor: float
    candidates: tuple[BoxJenkinsCandidate, ...]
    failures: tuple[tuple[tuple[int, int, int, int], str], ...]
    best_aic: BoxJenkinsCandidate
    best_aicc: BoxJenkinsCandidate
    best_bic: BoxJenkinsCandidate

    @_equation("EQ-MEAS-SIG-143")
    def selected(self, criterion: str) -> tuple[int, int, int, int]:
        """Return the orders ``(nb, nc, nd, nf)`` chosen by one criterion.

        Args:
            criterion: ``"aic"``, ``"aicc"`` or ``"bic"``.

        Returns:
            ``(nb, nc, nd, nf)`` of the best candidate.

        Raises:
            ValueError: If the criterion is unknown.

        References:
            [EQ-MEAS-SIG-143]. No mathematical equation is evaluated.

        """
        best = {"aic": self.best_aic, "aicc": self.best_aicc, "bic": self.best_bic}
        if criterion not in best:
            raise ValueError("criterion must be 'aic', 'aicc' or 'bic'")
        return best[criterion].orders


@_equation("EQ-MEAS-SIG-143")
def _pick(
    candidates: Sequence[BoxJenkinsCandidate], criterion: str
) -> BoxJenkinsCandidate:
    """Return the candidate with the smallest value of one criterion.

    Args:
        candidates: Fitted candidates.
        criterion: ``"aic"``, ``"aicc"`` or ``"bic"``.

    Returns:
        The minimizer, ties broken by fewer coefficients and then grid order.

    References:
        [EQ-MEAS-SIG-143]. No mathematical equation is evaluated.

    """
    return min(
        candidates,
        key=lambda cand: (getattr(cand.criteria, criterion), cand.criteria.p),
    )


@_equation("EQ-MEAS-SIG-133")
@_equation("EQ-MEAS-SIG-143")
@_scientific_method(
    "uncertis.select_box_jenkins_order",
    operation="measurement.dynamics.model_order_selection",
)
def select_box_jenkins_order(
    y: Sequence[float],
    u: Sequence[float],
    nb_max: int,
    nc_max: int,
    nd_max: int,
    nf_max: int,
    delay: int = 1,
    *,
    nb_min: int = 1,
    nc_min: int = 0,
    nd_min: int = 0,
    nf_min: int = 0,
    discard: int = 0,
    resolution: float = 1e-8,
    tolerance: float = 1e-10,
    max_iter: int = 100,
) -> BoxJenkinsOrderSelection:
    """Select the orders ``(nb, nc, nd, nf)`` of a Box-Jenkins model.

    Every combination on the grid is fitted by :func:`box_jenkins_fit` with
    the same ``delay`` and ``discard`` and scored by AIC, AICc and BIC from
    the prediction-error sum of squares, through
    :func:`uncertis.measurement.dynamics.output_error_order.output_error_criteria`.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        nb_max: Largest number of ``b`` coefficients.
        nc_max: Largest number of ``c`` coefficients.
        nd_max: Largest number of ``d`` coefficients.
        nf_max: Largest number of ``f`` coefficients.
        delay: Input delay in samples, at least 0.
        nb_min: Smallest number of ``b`` coefficients, at least 1.
        nc_min: Smallest number of ``c`` coefficients.
        nd_min: Smallest number of ``d`` coefficients.
        nf_min: Smallest number of ``f`` coefficients.
        discard: Leading samples left out of every criterion.
        resolution: Relative root mean square below which a residual counts as
            zero; ``0`` disables the floor.
        tolerance: Convergence tolerance of the Gauss-Newton iteration.
        max_iter: Iteration cap of the Gauss-Newton iteration.

    Returns:
        A :class:`BoxJenkinsOrderSelection`.

    Raises:
        ValueError: If the bounds, series or ``resolution`` are invalid or no
            candidate can be fitted.

    Equation:
        [EQ-MEAS-SIG-143].

    References:
        [EQ-MEAS-SIG-133], [EQ-MEAS-SIG-143].

    """
    if nb_min < 1:
        raise ValueError("nb_min must be at least 1")
    res = require_finite_real(resolution, name="resolution")
    if res < 0.0:
        raise ValueError("resolution must not be negative")
    ys, us = _check_series(y, u, delay)
    if isinstance(discard, bool) or not isinstance(discard, int) or discard < 0:
        raise ValueError("discard must be a non-negative integer")
    n = len(ys) - discard
    if n <= 0:
        raise ValueError("discard leaves no samples")
    energy = math.fsum(v * v for v in ys[discard:]) / n
    floor = n * res * res * energy
    grid = [
        (b, c, d, f)
        for b in _grid(nb_min, nb_max, "nb")
        for c in _grid(nc_min, nc_max, "nc")
        for d in _grid(nd_min, nd_max, "nd")
        for f in _grid(nf_min, nf_max, "nf")
    ]
    candidates: list[BoxJenkinsCandidate] = []
    failures: list[tuple[tuple[int, int, int, int], str]] = []
    for orders in grid:
        try:
            fit = box_jenkins_fit(
                ys,
                us,
                orders[0],
                orders[3],
                orders[1],
                orders[2],
                delay,
                discard=discard,
                tolerance=tolerance,
                max_iter=max_iter,
            )
            rss = math.fsum(r * r for r in fit.residuals)
            crit = output_error_criteria(rss, n, len(fit.theta), rss_floor=floor)
        except ValueError as exc:
            failures.append((orders, str(exc)))
            continue
        candidates.append(BoxJenkinsCandidate(orders, crit, fit))
    if not candidates:
        raise ValueError("no candidate order could be fitted: " + failures[0][1])
    return BoxJenkinsOrderSelection(
        delay=delay,
        discard=discard,
        n_rows=n,
        rss_floor=floor,
        candidates=tuple(candidates),
        failures=tuple(failures),
        best_aic=_pick(candidates, "aic"),
        best_aicc=_pick(candidates, "aicc"),
        best_bic=_pick(candidates, "bic"),
    )
