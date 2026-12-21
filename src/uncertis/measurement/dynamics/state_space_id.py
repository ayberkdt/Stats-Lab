"""Prediction-error identification of state-space models in innovations form.

The model of a scalar input ``u`` and scalar output ``y`` is ``x_(k+1) = A x_k
+ B u_k + K e_k``, ``y_k = C x_k + D u_k + e_k`` with white innovations ``e``
and the observer (observable) canonical form of order ``n``::

    A = [-a_1 1 0 .. 0; -a_2 0 1 .. 0; ..; -a_(n-1) 0 .. 1; -a_n 0 .. 0],
    C = [1 0 .. 0],  B = (B_1 .. B_n)^T,  K = (K_1 .. K_n)^T,

so the free parameters are ``theta = (a, B, K)`` (``3 n``) and, when a direct
feedthrough is requested, ``D`` as well (``3 n + 1``).

**Canonical form and ARMAX map** (derived here). The first state obeys ``x_1(k)
= -sum_i a_i x_1(k-i) + sum_i B_i u(k-i) + sum_i K_i e(k-i)`` (the ``i``-th
state equation is delayed by ``i - 1`` samples and substituted into the
first). With ``y = x_1 + D u + e`` this is the ARMAX equation ``A(q) y =
Bn(q) u + Cn(q) e`` with ``A(q) = 1 + sum a_i q^-i``, ``Bn(q) = D A(q) + sum
B_i q^-i`` and ``Cn(q) = A(q) + sum K_i q^-i``: ``b_0 = D``, ``b_i = B_i + D
a_i``, ``c_i = a_i + K_i`` (an ARMAX(n, n, n) model of input delay 1 for ``D =
0`` and of delay 0 with ``n + 1`` numerator coefficients otherwise;
:func:`state_space_to_armax` and :func:`armax_to_state_space` are the two
directions) [EQ-MEAS-SIG-150]. The matrix ``A - K C`` has first column ``-(a_i +
K_i)`` and ones on the superdiagonal, so its characteristic polynomial is ``z^n
+ c_1 z^(n-1) + .. + c_n``: the predictor is stable exactly when ``Cn`` is
minimum phase.

**Identifiability** (classical, not read, not proved here; the construction is
checked numerically on one random system in the tests). A pair ``(A, C)`` with
scalar output that is observable is similar, by the matrix that maps its
observability matrix to that of the canonical pair, to the canonical form, and
the canonical ``a`` is the characteristic polynomial of ``A``; the canonical
``B`` and ``K`` follow from the Markov parameters ``h_i = C A^(i-1) B`` and
``m_i = C A^(i-1) K`` by ``B_i = sum_(j < i) a_j h_(i-j)`` (``a_0 = 1``), the
same convolution of ``a`` with ``h`` vanishing beyond ``i = n`` (the
Cayley-Hamilton theorem). So the parameters are a function of the pair of
transfer functions ``(G, H)``. The numerical symptom of a common factor of
``A(q)``, ``Bn(q)`` and ``Cn(q)`` (an order above the true one) is a rank
deficient Jacobian, which the fit refuses at the final estimate; the
tests do not prove injectivity of the parametrization.

**Prediction error** (derived here). With ``x^_0 = 0`` the steady-state
predictor is ``x^_(k+1) = (A - K C) x^_k + (B - K D) u_k + K y_k`` and ``e_k =
y_k - C x^_k - D u_k``; in canonical form ``x^_(k+1),i = -a_i x^_k,1 + x^_k,(i+1) +
B_i u_k + K_i e_k`` (``x^_(n+1) = 0``). The predictor is exactly the ARMAX
recursion with every sample before ``k = 0`` equal to zero (checked in the
tests to rounding against an ARMAX recursion and against
:func:`uncertis.measurement.dynamics.box_jenkins.box_jenkins_prediction_errors` with
``F = D = A``). A parameter vector whose ``A - K C`` has an eigenvalue on or
outside the unit circle is refused, never evaluated, up to rounding: the test
is the Schur-Cohn recursion on the floating-point coefficients of ``z^n + sum
c_i z^(n-i)``, and coefficients built from a root exactly on the circle can
land just inside (measured by the reviewer on 5576 of 20000 such polynomials)
[EQ-MEAS-SIG-151].

**Sensitivities** (derived here, two ways). Differentiating the predictor
with ``F = A - K C`` and ``G = B - K D`` gives ``d x^_(k+1) / d theta_j = F d
x^_k / d theta_j + r_j``, ``d x^_0 / d theta_j = 0``, ``d e_k / d theta_j =
-(d x^_k / d theta_j)_1`` (minus ``u_k`` more for ``D``), with the source
``r_j`` equal to ``-x^_k,1`` in row ``j`` for ``a_j``, ``u_k`` in row ``j`` for
``B_j``, ``e_k`` in row ``j`` for ``K_j`` (``-x^_k,1 - D u_k + y_k`` collapses
to ``e_k``) and ``-u_k K`` for ``D``. Because ``F`` has first column ``-c`` and
ones on the superdiagonal, the first component of the response to a source
``r`` is ``(sum_i q^-i r_i) / Cn(q)``, so each column is a delayed copy of
one of three scalar signals ``zx = x^_1 / Cn``, ``zu = u / Cn``, ``ze = e /
Cn``: ``d e / d a_j = zx(k-j)``, ``d e / d B_j = -zu(k-j)``, ``d e / d K_j =
-ze(k-j)`` and ``d e / d D = -(A / Cn) u``. The module implements the scalar
form; the tests compare it with the state-space recursion above, written
separately, at relative ``1e-11`` and with central differences
[EQ-MEAS-SIG-152].

**Fit.** Gauss-Newton with step halving on ``sum e_k^2``: each step solves ``J
delta = -e`` and is halved until the criterion does not increase (no relative
slack) and the predictor is stable. Convergence means that the full, undamped
step has largest component at most ``tolerance`` (testing the halved step would
report convergence when the stability test shrinks the step to nothing), or
that the decrease predicted by the linearization, ``||J delta||^2``, is at most
``16 eps`` times the criterion while the line search ends on a step too small
to change the parameters in floating point or finds no decrease down to
``2^-30``: the
criterion can then no longer resolve a step, the iterate is stationary to
rounding and ``last_change`` may exceed ``tolerance`` (measured on Linux: 8.2e-10
for an order-2 fit whose steps reach 2.6e-11 on Windows). When
the stability test cuts an iteration's step to at most ``tolerance`` while the
full step is larger, the iterate is on the stability boundary of ``A - K C``,
is not stationary and has no valid Wald covariance: the fit is refused with a
message that says so (an order above the true one tends to do this, as the
roots of ``Cn`` pile up on the unit circle). The fit is also refused when no
step of at least ``2^-30`` of the full step decreases the criterion, when ``J``
is rank deficient at the estimate or when ``max_iter`` is reached. The step is
computed from the normal equations ``J^T J delta = -J^T e`` by Cholesky (much
cheaper than a QR factorization of the ``N x p`` matrix); when ``J^T J`` is not
positive definite in floating point the Householder QR of ``J`` is used instead
and refuses a rank-deficient ``J``. The rank test and the covariance at the
final estimate always use the QR. The start is the ARX fit of the same record
(``c = 0``, i.e. ``K = -a``, for which ``A - K C`` is nilpotent, so the
predictor of the start is stable) mapped by :func:`armax_to_state_space`,
unless ``initial`` is given; the ARX regression itself can be refused (for
example a rank-deficient regression for a single-sinusoid input), and the fit
then raises a ``ValueError`` that says the start came from the ARX fit. The
start is biased for coloured disturbance and is only a start. The covariance is
``s^2 (J^T J)^-1`` with ``s^2 = SSE / (n_rows - p)`` and Student-t intervals on
``n_rows - p`` degrees of freedom, as in :func:`uncertis.measurement.
box_jenkins.box_jenkins_fit` [EQ-MEAS-SIG-153].

**Order selection.** :func:`select_state_space_order` fits ``n = n_min ..
n_max`` on one common sample and scores AIC, AICc and BIC with :func:`uncertis.
measurement.output_error_order.output_error_criteria` on the prediction-error
sum of squares with ``p = 3 n (+ 1)``, the conventions of :func:`uncertis.
measurement.box_jenkins.select_box_jenkins_order`; a candidate whose fit is
refused is listed in ``failures`` (an order above the true one has a common
factor in ``a``, ``Bn`` and ``Cn`` and is expected to be refused or poorly
conditioned) [EQ-MEAS-SIG-154]. The criteria are classical and were not read.

Not provided: subspace methods (N4SID, MOESP, CVA), a multivariable output or
input, other canonical forms (the Kalman gain is a free parameter, so there is
no Riccati equation), a delay search, non-zero initial states, a refusal of
unstable ``A`` (only the predictor must be stable), closed-loop records, and
any proof of consistency or asymptotic normality of the estimate (classical,
not read; the Wald intervals are checked by one seeded study).

Checked in ``tests/test_state_space_id.py`` (each by an independent route):
the matrix layout and ``det(z I - (A - K C))`` (hand matrices, dense LU), the
ARMAX map (impulse responses by power-series division, inverse map), the
canonical construction on one random 3 x 3 system (Faddeev-LeVerrier and
Markov parameters), the prediction errors (an ARMAX recursion, the
``box_jenkins`` recursion with ``F = D = A``, a dense-matrix predictor, exact
recovery of generating innovations), the Jacobian (state recursion and central
differences), the ``n = 1``, ``D = 0`` fit (an independent ARMAX(1, 1, 1)
minimization with finite-difference Jacobians, equal estimates, sums of
squares, predictions and covariance), stationarity, the dense covariance and
the local minimum, the fit with ``D`` and ``discard``, 40 seeded records of a
second-order model (estimates within 4 reported standard errors, a lower
bound on the coverage, two-sided ratio of the spread to the reported errors), 12 seeded
records of order selection on a grid with a candidate above the true order
(score of every fitted candidate, and the boundary case that must be refused),
and the refusals (unstable predictor, bad integers, short or unexcited
records, non-convergence).

Classical and not read: the innovations form, the observability and
identifiability of the canonical form, the prediction-error method. Derived
here and tested by independent routes: the ARMAX map, the predictor, the
sensitivities, the start and the use of the criteria.

Complexity: per iteration ``O(N n)`` for the three scalar filters and the
state recursion, ``O(N p)`` to build the Jacobian and ``O(N p^2)`` for the Gram
matrix of the normal equations; one Householder QR (``O(N p^2)``) at the
estimate, ``O(N p)`` memory.

References:
    [EQ-MEAS-SIG-050], [EQ-MEAS-SIG-133], [EQ-MEAS-SIG-142],
    [EQ-MEAS-SIG-150], [EQ-MEAS-SIG-151], [EQ-MEAS-SIG-152],
    [EQ-MEAS-SIG-153], [EQ-MEAS-SIG-154].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.dynamics.armax import (
    _check_rank,
    _intervals,
    _series,
    _standard_errors,
)
from uncertis.measurement.dynamics.arx import arx_fit
from uncertis.measurement.dynamics.output_error_order import (
    OutputErrorCriteria,
    output_error_criteria,
)
from uncertis.measurement.signal.signal import _stable
from uncertis.numerics.linalg import cholesky, cholesky_solve, householder_qr

__all__ = [
    "StateSpaceCandidate",
    "StateSpaceFit",
    "StateSpaceOrderSelection",
    "armax_to_state_space",
    "canonical_state_space",
    "select_state_space_order",
    "state_space_fit",
    "state_space_predictor_stable",
    "state_space_prediction_errors",
    "state_space_sensitivities",
    "state_space_to_armax",
]

_DIVERGED = 1e100


_ROUNDING_DECREASE = 16.0 * 2.0**-52
"""Relative decrease of the criterion below which a step is rounding noise."""


@_equation("EQ-MEAS-SIG-150")
def _check_int(value: int, name: str, low: int) -> None:
    """Refuse a value that is not an integer of at least ``low``.

    Args:
        value: The value to check.
        name: Name for the message.
        low: Smallest accepted value.

    Raises:
        ValueError: If the value is a bool, not an integer or below ``low``.

    References:
        [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer of at least {low}")


@_equation("EQ-MEAS-SIG-150")
def _check_flag(value: bool, name: str) -> None:
    """Refuse a value that is not a bool.

    Args:
        value: The value to check.
        name: Name for the message.

    Raises:
        ValueError: If the value is not a bool.

    References:
        [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

    """
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")


@_equation("EQ-MEAS-SIG-153")
def _check_tolerance(tolerance: float) -> None:
    """Refuse a tolerance that is not positive and finite.

    Args:
        tolerance: The tolerance.

    Raises:
        ValueError: If it is not a positive finite real number.

    References:
        [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

    """
    value = require_finite_real(tolerance, name="tolerance")
    if not value > 0.0:
        raise ValueError("tolerance must be positive and finite")


@_equation("EQ-MEAS-SIG-150")
def _predictor_polynomial(a: Sequence[float], k: Sequence[float]) -> list[float]:
    """Return ``c_i = a_i + K_i``, the predictor polynomial.

    Args:
        a: ``a_1 .. a_n``.
        k: ``K_1 .. K_n``.

    Returns:
        ``(a_i + K_i)``.

    References:
        [EQ-MEAS-SIG-150].

    """
    return [x + y for x, y in zip(a, k, strict=True)]


@_equation("EQ-MEAS-SIG-150")
@_scientific_method(
    "uncertis.state_space_predictor_stable",
    operation="stats.model.predictor_stability_check",
)
def state_space_predictor_stable(a: Sequence[float], k: Sequence[float]) -> bool:
    """Return whether ``A - K C`` has all eigenvalues inside the unit circle.

    The characteristic polynomial of ``A - K C`` in canonical form is ``z^n +
    sum_i (a_i + K_i) z^(n-i)``; its roots are tested by the Schur-Cohn
    recursion of :mod:`uncertis.measurement.signal.signal`.

    Args:
        a: ``a_1 .. a_n``.
        k: ``K_1 .. K_n``, the same length.

    Returns:
        ``True`` when every eigenvalue has modulus below one.

    Raises:
        ValueError: If the lengths differ or an entry is not finite.

    Equation:
        [EQ-MEAS-SIG-150].

    References:
        [EQ-MEAS-SIG-150].

    """
    if len(a) != len(k):
        raise ValueError("a and K must have the same length")
    poly = _predictor_polynomial(_series(a, "a"), _series(k, "K"))
    return _stable([-v for v in poly])


@_equation("EQ-MEAS-SIG-150")
@_scientific_method(
    "uncertis.canonical_state_space",
    operation="measurement.dynamics.state_space_realization",
)
def canonical_state_space(
    a: Sequence[float],
    b: Sequence[float],
    k: Sequence[float],
    d: float = 0.0,
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    float,
]:
    """Return the matrices ``(A, B, K, C, D)`` of the observer canonical form.

    Args:
        a: ``a_1 .. a_n``, the first column of ``A`` is ``-a``.
        b: ``B_1 .. B_n``.
        k: ``K_1 .. K_n``.
        d: Direct feedthrough.

    Returns:
        ``(A, B, K, C, D)`` with ``A`` as rows.

    Raises:
        ValueError: If the lengths differ, are zero or an entry is not finite.

    Equation:
        [EQ-MEAS-SIG-150].

    References:
        [EQ-MEAS-SIG-150].

    """
    av, bv, kv = _series(a, "a"), _series(b, "B"), _series(k, "K")
    n = len(av)
    if n < 1 or len(bv) != n or len(kv) != n:
        raise ValueError("a, B and K must have the same positive length")
    feed = require_finite_real(d, name="D")
    matrix = tuple(
        tuple(-av[i] if j == 0 else (1.0 if j == i + 1 else 0.0) for j in range(n))
        for i in range(n)
    )
    c = tuple(1.0 if j == 0 else 0.0 for j in range(n))
    return matrix, tuple(bv), tuple(kv), c, feed


@_equation("EQ-MEAS-SIG-050")
@_equation("EQ-MEAS-SIG-150")
@_scientific_method(
    "uncertis.state_space_to_armax", operation="stats.model.armax_equivalence_map"
)
def state_space_to_armax(
    a: Sequence[float],
    b: Sequence[float],
    k: Sequence[float],
    d: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], int]:
    """Return the ARMAX parameters ``(a, b, c, delay)`` of a canonical model.

    The model is ``A(q) y = q^-delay Bn(q) u + Cn(q) e`` with ``Bn = b_1 + b_2
    q^-1 + ..``: ``c_i = a_i + K_i``; for ``d = 0`` the delay is 1 and ``b_i =
    B_i``; otherwise the delay is 0 and ``b = (d, B_1 + d a_1, .., B_n + d
    a_n)``.

    Args:
        a: ``a_1 .. a_n``.
        b: ``B_1 .. B_n``.
        k: ``K_1 .. K_n``.
        d: Direct feedthrough.

    Returns:
        ``(a, b, c, delay)`` in the convention of
        :func:`uncertis.measurement.dynamics.armax.armax_fit`.

    Raises:
        ValueError: If the lengths differ, are zero or an entry is not finite.

    Equation:
        [EQ-MEAS-SIG-150].

    References:
        [EQ-MEAS-SIG-050], [EQ-MEAS-SIG-150].

    """
    _, bv, kv, _, feed = canonical_state_space(a, b, k, d)
    av = tuple(_series(a, "a"))
    c = tuple(_predictor_polynomial(av, kv))
    if feed == 0.0:
        return av, bv, c, 1
    numerator = (feed, *(bv[i] + feed * av[i] for i in range(len(av))))
    return av, numerator, c, 0


@_equation("EQ-MEAS-SIG-050")
@_equation("EQ-MEAS-SIG-150")
@_scientific_method(
    "uncertis.armax_to_state_space",
    operation="measurement.dynamics.state_space_realization",
)
def armax_to_state_space(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    delay: int,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float]:
    """Return the canonical ``(a, B, K, D)`` of an ARMAX(n, n, n) model.

    This is the inverse of :func:`state_space_to_armax`: with delay 1 and
    ``n`` numerator coefficients ``D = 0`` and ``B_i = b_i``; with delay 0 and
    ``n + 1`` numerator coefficients ``D = b_1`` and ``B_i = b_(i+1) - D a_i``;
    always ``K_i = c_i - a_i``.

    Args:
        a: ``a_1 .. a_n``.
        b: Numerator coefficients (``n`` for delay 1, ``n + 1`` for delay 0).
        c: ``c_1 .. c_n``.
        delay: 1 or 0.

    Returns:
        ``(a, B, K, D)``.

    Raises:
        ValueError: If the delay is not 0 or 1, a length does not fit or an
            entry is not finite.

    Equation:
        [EQ-MEAS-SIG-150].

    References:
        [EQ-MEAS-SIG-050], [EQ-MEAS-SIG-150].

    """
    av, bv, cv = _series(a, "a"), _series(b, "b"), _series(c, "c")
    n = len(av)
    _check_int(delay, "delay", 0)
    if delay > 1 or n < 1 or len(cv) != n:
        raise ValueError("delay must be 0 or 1 and a, c must have equal length")
    if delay == 1:
        if len(bv) != n:
            raise ValueError("delay 1 needs n numerator coefficients")
        feed, bk = 0.0, tuple(bv)
    else:
        if len(bv) != n + 1:
            raise ValueError("delay 0 needs n + 1 numerator coefficients")
        feed = bv[0]
        bk = tuple(bv[i + 1] - feed * av[i] for i in range(n))
    return tuple(av), bk, tuple(cv[i] - av[i] for i in range(n)), feed


@_equation("EQ-MEAS-SIG-151")
@_equation("EQ-MEAS-SIG-152")
def _evaluate(
    ys: Sequence[float],
    us: Sequence[float],
    theta: Sequence[float],
    n: int,
    feed: bool,
    *,
    sensitivities: bool,
) -> tuple[list[float], list[list[float]]]:
    """Return the prediction errors and optionally their Jacobian columns.

    The errors come from the state recursion of the predictor; the Jacobian
    from three scalar filters through ``1 / Cn(q)``: with ``zx = x^_1 / Cn``,
    ``zu = u / Cn`` and ``ze = e / Cn`` (zero past), column ``a_j`` is
    ``zx(k - j)``, column ``B_j`` is ``-zu(k - j)``, column ``K_j`` is
    ``-ze(k - j)`` and column ``D`` is ``-(zu(k) + sum_i a_i zu(k - i))``.

    Args:
        ys: Output samples.
        us: Input samples.
        theta: ``(a, B, K)`` and, when ``feed``, ``D``.
        n: Order.
        feed: Whether ``D`` is a parameter.
        sensitivities: Whether to compute ``d e_k / d theta``.

    Returns:
        ``(e, columns)``; ``columns`` holds one list of ``N`` derivatives per
        parameter and is empty when ``sensitivities`` is false.

    Raises:
        ValueError: If the recursion diverges.

    Equation:
        [EQ-MEAS-SIG-151], [EQ-MEAS-SIG-152].

    References:
        [EQ-MEAS-SIG-151], [EQ-MEAS-SIG-152].

    """
    a, bb, kk = theta[:n], theta[n : 2 * n], theta[2 * n : 3 * n]
    d = theta[3 * n] if feed else 0.0
    c = _predictor_polynomial(a, kk)
    x = [0.0] * n
    errors: list[float] = []
    zx: list[float] = []
    zu: list[float] = []
    ze: list[float] = []
    for t, (yk, uk) in enumerate(zip(ys, us, strict=True)):
        e = yk - x[0] - d * uk
        if not abs(e) < _DIVERGED:
            raise ValueError("the prediction-error recursion diverged")
        errors.append(e)
        if sensitivities:
            for series, value in ((zx, x[0]), (zu, uk), (ze, e)):
                for i, ci in enumerate(c, start=1):
                    if t - i >= 0:
                        value -= ci * series[t - i]
                series.append(value)
        x = [
            -a[i] * x[0] + (x[i + 1] if i + 1 < n else 0.0) + bb[i] * uk + kk[i] * e
            for i in range(n)
        ]
    if not sensitivities:
        return errors, []
    count = len(ys)

    def shifted(series: list[float], lag: int) -> list[float]:
        """Return ``series(t - lag)`` with zeros before the start.

        Args:
            series: A filtered signal.
            lag: Lag in samples, at least 0.

        Returns:
            The delayed signal of the same length.

        References:
            [EQ-MEAS-SIG-152]. No mathematical equation is evaluated.

        """
        return [0.0] * lag + series[: count - lag] if lag < count else [0.0] * count

    columns = [shifted(zx, j) for j in range(1, n + 1)]
    columns += [[-v for v in shifted(zu, j)] for j in range(1, n + 1)]
    columns += [[-v for v in shifted(ze, j)] for j in range(1, n + 1)]
    if feed:
        lagged = [shifted(zu, i) for i in range(1, n + 1)]
        columns.append(
            [
                -(zu[t] + math.fsum(a[i] * lagged[i][t] for i in range(n)))
                for t in range(count)
            ]
        )
    return errors, columns


@_equation("EQ-MEAS-SIG-151")
def _check_record(
    y: Sequence[float], u: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Return the validated output and input.

    Args:
        y: Output samples.
        u: Input samples.

    Returns:
        ``(ys, us)`` as float lists of equal length.

    Raises:
        ValueError: If a sample is not finite or the lengths differ.

    References:
        [EQ-MEAS-SIG-151]. No mathematical equation is evaluated.

    """
    ys, us = _series(y, "y"), _series(u, "u")
    if len(ys) != len(us):
        raise ValueError("y and u must have the same length")
    return ys, us


@_equation("EQ-MEAS-SIG-150")
@_equation("EQ-MEAS-SIG-151")
def _check_model(
    a: Sequence[float], b: Sequence[float], k: Sequence[float], d: float
) -> tuple[list[float], int]:
    """Return the parameter vector and order, refusing an unstable predictor.

    Args:
        a: ``a_1 .. a_n``.
        b: ``B_1 .. B_n``.
        k: ``K_1 .. K_n``.
        d: Feedthrough.

    Returns:
        ``((a, B, K, D), n)``.

    Raises:
        ValueError: If the lengths differ, an entry is not finite or ``A - K C``
            has an eigenvalue on or outside the unit circle.

    References:
        [EQ-MEAS-SIG-150], [EQ-MEAS-SIG-151].

    """
    av, bv, kv = _series(a, "a"), _series(b, "B"), _series(k, "K")
    n = len(av)
    if n < 1 or len(bv) != n or len(kv) != n:
        raise ValueError("a, B and K must have the same positive length")
    feed = require_finite_real(d, name="D")
    if not state_space_predictor_stable(av, kv):
        raise ValueError(
            "the predictor A - K C has an eigenvalue on or outside the unit circle"
        )
    return [*av, *bv, *kv, feed], n


@_equation("EQ-MEAS-SIG-151")
@_scientific_method(
    "uncertis.state_space_prediction_errors",
    operation="stats.model.innovations_prediction_error",
)
def state_space_prediction_errors(
    y: Sequence[float],
    u: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
    k: Sequence[float],
    d: float = 0.0,
) -> tuple[float, ...]:
    """Return the one-step prediction errors of a canonical innovations model.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        a: ``a_1 .. a_n``.
        b: ``B_1 .. B_n``.
        k: ``K_1 .. K_n``.
        d: Direct feedthrough.

    Returns:
        ``e_0 .. e_(N-1)`` of the predictor started at ``x^_0 = 0``.

    Raises:
        ValueError: If the series or parameters are invalid or ``A - K C`` has
            an eigenvalue on or outside the unit circle.

    Equation:
        [EQ-MEAS-SIG-151].

    References:
        [EQ-MEAS-SIG-151].

    """
    ys, us = _check_record(y, u)
    theta, n = _check_model(a, b, k, d)
    return tuple(_evaluate(ys, us, theta, n, True, sensitivities=False)[0])


@_equation("EQ-MEAS-SIG-152")
@_scientific_method(
    "uncertis.state_space_sensitivities",
    operation="stats.model.prediction_error_sensitivities",
)
def state_space_sensitivities(
    y: Sequence[float],
    u: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
    k: Sequence[float],
    d: float = 0.0,
) -> tuple[tuple[float, ...], ...]:
    """Return the Jacobian ``d e_k / d (a, B, K, D)`` by filtering.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        a: ``a_1 .. a_n``.
        b: ``B_1 .. B_n``.
        k: ``K_1 .. K_n``.
        d: Direct feedthrough.

    Returns:
        One row per sample, the columns ``(a, B, K, D)``; the last column is the
        derivative with respect to ``D``.

    Raises:
        ValueError: If the series or parameters are invalid or ``A - K C`` has
            an eigenvalue on or outside the unit circle.

    Equation:
        [EQ-MEAS-SIG-152].

    References:
        [EQ-MEAS-SIG-152].

    """
    ys, us = _check_record(y, u)
    theta, n = _check_model(a, b, k, d)
    return tuple(
        tuple(row)
        for row in zip(
            *_evaluate(ys, us, theta, n, True, sensitivities=True)[1], strict=True
        )
    )


@dataclass(frozen=True)
class StateSpaceFit:
    """A fitted state-space model in canonical innovations form.

    Attributes:
        order: State dimension ``n``.
        feedthrough: Whether ``D`` was estimated (otherwise ``D = 0``).
        a: Estimates ``a_1 .. a_n``.
        b: Estimates ``B_1 .. B_n``.
        k: Estimates ``K_1 .. K_n``.
        d: Estimate of ``D`` (``0.0`` when not estimated).
        covariance: ``s^2 (J^T J)^-1`` of ``(a, B, K)`` and ``D`` if estimated.
        residual_variance: ``s^2 = SSE / (n_rows - p)``.
        residuals: Prediction errors at the used samples.
        n_rows: Number of samples in the criterion.
        dof: ``n_rows - p``.
        iterations: Number of Gauss-Newton iterations.
        last_change: Largest step component of the last iteration.
        predictor_stable: Whether ``A - K C`` is stable (always true for a
            returned fit).
        a_stable: Whether ``A`` itself is stable (informational: the model may
            describe an unstable plant with a stable predictor).
        min_relative_pivot: Smallest ``|R_jj| / ||J_j||`` of the last QR.
        names: Parameter names ``a1 ..``, ``B1 ..``, ``K1 ..`` and ``D``.
        start: The starting vector.

    References:
        [EQ-MEAS-SIG-153].

    """

    order: int
    feedthrough: bool
    a: tuple[float, ...]
    b: tuple[float, ...]
    k: tuple[float, ...]
    d: float
    covariance: tuple[tuple[float, ...], ...]
    residual_variance: float
    residuals: tuple[float, ...]
    n_rows: int
    dof: int
    iterations: int
    last_change: float
    predictor_stable: bool
    a_stable: bool
    min_relative_pivot: float
    names: tuple[str, ...]
    start: tuple[float, ...]

    @property
    @_equation("EQ-MEAS-SIG-153")
    def theta(self) -> tuple[float, ...]:
        """Return the parameter vector ``(a, B, K)`` and ``D`` if estimated.

        Returns:
            The concatenation.

        References:
            [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

        """
        return self.a + self.b + self.k + ((self.d,) if self.feedthrough else ())

    @property
    @_equation("EQ-MEAS-SIG-153")
    def standard_errors(self) -> tuple[float, ...]:
        """Return the standard errors, the square roots of the diagonal.

        Returns:
            One standard error per parameter.

        References:
            [EQ-MEAS-SIG-153].

        """
        return _standard_errors(self.covariance)

    @_equation("EQ-MEAS-SIG-153")
    def intervals(self, level: float = 0.95) -> tuple[tuple[float, float], ...]:
        """Return Student-t confidence intervals of the parameters.

        Args:
            level: Two-sided confidence level in ``(0, 1)``.

        Returns:
            ``(low, high)`` per parameter.

        Raises:
            ValueError: If ``level`` is not in ``(0, 1)``.

        References:
            [EQ-MEAS-SIG-153].

        """
        return _intervals(self.theta, self.standard_errors, self.dof, level)

    @_equation("EQ-MEAS-SIG-150")
    def matrices(
        self,
    ) -> tuple[
        tuple[tuple[float, ...], ...],
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        float,
    ]:
        """Return the fitted ``(A, B, K, C, D)``.

        Returns:
            The matrices of :func:`canonical_state_space`.

        References:
            [EQ-MEAS-SIG-150]. No mathematical equation is evaluated.

        """
        return canonical_state_space(self.a, self.b, self.k, self.d)


@_equation("EQ-MEAS-SIG-153")
def _names(n: int, feed: bool) -> tuple[str, ...]:
    """Return the parameter names.

    Args:
        n: Order.
        feed: Whether ``D`` is a parameter.

    Returns:
        ``a1 ..``, ``B1 ..``, ``K1 ..`` and ``D``.

    References:
        [EQ-MEAS-SIG-153]. No mathematical equation is evaluated.

    """
    names = [f"a{i}" for i in range(1, n + 1)]
    names += [f"B{i}" for i in range(1, n + 1)]
    names += [f"K{i}" for i in range(1, n + 1)]
    return tuple(names + (["D"] if feed else []))


@_equation("EQ-MEAS-SIG-029")
@_equation("EQ-MEAS-SIG-150")
@_equation("EQ-MEAS-SIG-153")
def _arx_start(
    ys: Sequence[float],
    us: Sequence[float],
    n: int,
    feed: bool,
    rank_tolerance: float,
) -> list[float]:
    """Return the ARX start ``(a, B, K = -a)`` and ``D`` of a record.

    Args:
        ys: Output samples.
        us: Input samples.
        n: Order.
        feed: Whether ``D`` is a parameter.
        rank_tolerance: Relative pivot threshold of the QR factorization.

    Returns:
        The starting vector.

    Raises:
        ValueError: If the ARX regression is refused (the message says so).

    References:
        [EQ-MEAS-SIG-029], [EQ-MEAS-SIG-150], [EQ-MEAS-SIG-153].

    """
    try:
        arx = arx_fit(
            ys,
            us,
            n,
            n + 1 if feed else n,
            0 if feed else 1,
            rank_tolerance=rank_tolerance,
        )
    except ValueError as exc:
        raise ValueError(
            f"the ARX fit that provides the start was refused ({exc}); pass `initial`"
        ) from exc
    a, bk, kk, d = armax_to_state_space(arx.a, arx.b, [0.0] * n, 0 if feed else 1)
    return [*a, *bk, *kk, d] if feed else [*a, *bk, *kk]


@_equation("EQ-MEAS-SIG-153")
def _gauss_newton_step(
    columns: Sequence[Sequence[float]],
    errors: Sequence[float],
    names: Sequence[str],
    rank_tolerance: float,
) -> list[float]:
    """Return the Gauss-Newton step ``delta`` that minimizes ``||J delta + e||``.

    The step solves the normal equations ``J^T J delta = -J^T e`` by Cholesky,
    which costs a small fraction of a QR factorization of the ``N x p``
    matrix; if ``J^T J`` is not positive definite in floating point the
    Householder QR of ``J`` decides (it refuses a rank-deficient ``J``). The
    rank test and the covariance at the final estimate always use the QR.

    Args:
        columns: Columns of the Jacobian at the used samples.
        errors: Prediction errors at the used samples.
        names: Parameter names for the rank message.
        rank_tolerance: Relative pivot threshold of the QR factorization.

    Returns:
        The step.

    Raises:
        ValueError: If the Cholesky factorization fails and the QR finds a
            dependent column.

    Equation:
        [EQ-MEAS-SIG-153].

    References:
        [EQ-MEAS-SIG-153].

    """
    p = len(columns)
    gram = [
        [math.fsum(map(mul, columns[i], columns[j])) for j in range(p)]
        for i in range(p)
    ]
    rhs = tuple(-math.fsum(map(mul, columns[i], errors)) for i in range(p))
    try:
        return list(cholesky_solve(cholesky(tuple(tuple(r) for r in gram)), rhs))
    except ValueError:
        qr = householder_qr(
            tuple(zip(*columns, strict=True)), rank_tolerance=rank_tolerance
        )
        _check_rank(qr, names, "sensitivity matrix")
        return list(qr.solve(tuple(-v for v in errors)))


@_equation("EQ-MEAS-SIG-142")
@_equation("EQ-MEAS-SIG-151")
@_equation("EQ-MEAS-SIG-152")
@_equation("EQ-MEAS-SIG-153")
@_scientific_method(
    "uncertis.state_space_fit", operation="stats.inference.state_space_identification"
)
def state_space_fit(
    y: Sequence[float],
    u: Sequence[float],
    order: int,
    *,
    feedthrough: bool = False,
    discard: int = 0,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iter: int = 100,
    rank_tolerance: float = 1e-10,
) -> StateSpaceFit:
    """Fit a canonical innovations-form state-space model by prediction error.

    Each Gauss-Newton step solves ``J delta = -e`` for the sensitivities of
    :func:`state_space_sensitivities` (normal equations by Cholesky, Householder
    QR if they are not positive definite) and is halved until the criterion
    ``sum e_k^2`` (over ``k >= discard``) does not increase and ``A - K C`` is
    stable. Convergence means that the full, undamped step has largest component
    at most ``tolerance``, or that the decrease predicted by the linearization
    is at most ``16 eps`` times the criterion while the line search ends on a
    step too small to change the parameters or finds no decrease
    (stationary to rounding; ``last_change`` is then the full step, which may
    exceed ``tolerance``); an iteration whose
    step is cut to at most ``tolerance`` by the stability test while the full
    step is larger is refused as stopped on the stability boundary. The start
    is the mapped ARX fit unless ``initial`` is given. The covariance is
    ``s^2 (J^T J)^-1`` [EQ-MEAS-SIG-153].

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        order: State dimension ``n``, at least 1.
        feedthrough: Whether to estimate a direct term ``D``.
        discard: Number of leading samples left out of the criterion.
        initial: Optional start ``(a, B, K)`` and ``D`` if ``feedthrough``.
        tolerance: Largest accepted Gauss-Newton step at convergence.
        max_iter: Maximum number of Gauss-Newton iterations, at least 1.
        rank_tolerance: Relative pivot threshold of the QR factorization.

    Returns:
        A :class:`StateSpaceFit`.

    Raises:
        ValueError: If an argument is invalid (a bool or non-integer count, a
            negative count), the record is too short, the start (or the ARX fit
            that provides it) is refused or has an unstable predictor, the
            sensitivity matrix is rank deficient, no step (of at least 2^-30 of
            the full step) decreases the criterion, the iteration stops on the
            stability boundary of ``A - K C``, or it has not converged.

    Equation:
        [EQ-MEAS-SIG-151], [EQ-MEAS-SIG-152], [EQ-MEAS-SIG-153].

    References:
        [EQ-MEAS-SIG-142], [EQ-MEAS-SIG-153].

    """
    _check_int(order, "order", 1)
    _check_flag(feedthrough, "feedthrough")
    _check_int(discard, "discard", 0)
    _check_int(max_iter, "max_iter", 1)
    _check_tolerance(tolerance)
    ys, us = _check_record(y, u)
    n = order
    p = 3 * n + (1 if feedthrough else 0)
    rows_used = len(ys) - discard
    if rows_used <= p:
        raise ValueError("more samples than parameters are required")
    names = _names(n, feedthrough)
    if initial is None:
        theta = _arx_start(ys, us, n, feedthrough, rank_tolerance)
    else:
        theta = _series(initial, "initial")
        if len(theta) != p:
            raise ValueError("initial must have 3 * order (+ 1) entries")
    if not state_space_predictor_stable(theta[:n], theta[2 * n : 3 * n]):
        raise ValueError("the starting predictor A - K C is not stable; pass `initial`")
    start = tuple(theta)

    def criterion(candidate: Sequence[float]) -> float:
        """Return the sum of squared prediction errors over the used samples.

        Args:
            candidate: Parameter vector.

        Returns:
            ``sum e_k^2`` for ``k >= discard``, ``inf`` if the recursion
            diverges.

        References:
            [EQ-MEAS-SIG-151].

        """
        try:
            e, _ = _evaluate(ys, us, candidate, n, feedthrough, sensitivities=False)
        except ValueError:
            return math.inf
        return math.fsum(v * v for v in e[discard:])

    sse = criterion(theta)
    if not math.isfinite(sse):
        raise ValueError("the prediction errors of the start diverge")
    iterations = 0
    while True:
        e, cols = _evaluate(ys, us, theta, n, feedthrough, sensitivities=True)
        delta = _gauss_newton_step(
            [c[discard:] for c in cols], e[discard:], names, rank_tolerance
        )
        change = max(abs(dx) for dx in delta)
        if change <= tolerance:
            break
        if iterations >= max_iter:
            raise ValueError(
                f"Gauss-Newton did not converge in {max_iter} iterations "
                f"(last full step {change:.3g})"
            )
        used = [c[discard:] for c in cols]
        predicted = math.fsum(
            math.fsum(col[k] * dx for col, dx in zip(used, delta, strict=True)) ** 2
            for k in range(len(used[0]))
        )
        step, unstable, stalled = 1.0, False, False
        while True:
            cand = [x + step * dx for x, dx in zip(theta, delta, strict=True)]
            if state_space_predictor_stable(cand[:n], cand[2 * n : 3 * n]):
                cand_sse = criterion(cand)
                if cand_sse <= sse:
                    stalled = (
                        tuple(cand) == tuple(theta)
                        and predicted <= _ROUNDING_DECREASE * sse
                    )
                    break
            else:
                unstable = True
            step *= 0.5
            if step < 2.0**-30:
                if predicted <= _ROUNDING_DECREASE * sse:
                    stalled = True
                    break
                raise ValueError("no Gauss-Newton step decreases the criterion")
        if stalled:
            break
        if unstable and step * change <= tolerance:
            raise ValueError(
                "the iteration stopped on the stability boundary of the "
                "predictor A - K C (the stability test, not the criterion, "
                f"limits the step; full step {change:.3g}): the estimate is "
                "not stationary and has no valid covariance; try a smaller order"
            )
        theta, sse = cand, cand_sse
        iterations += 1
    qr = householder_qr(
        tuple(zip(*[c[discard:] for c in cols], strict=True)),
        rank_tolerance=rank_tolerance,
    )
    _check_rank(qr, names, "sensitivity matrix")
    resid = tuple(e[discard:])
    dof = rows_used - p
    s2 = math.fsum(r * r for r in resid) / dof
    ginv = qr.gram_inverse()
    pivots = [
        abs(qr.r[j][j]) / qr.column_norms[j] if qr.column_norms[j] > 0.0 else 0.0
        for j in range(p)
    ]
    a_hat, b_hat, k_hat = theta[:n], theta[n : 2 * n], theta[2 * n : 3 * n]
    return StateSpaceFit(
        order=n,
        feedthrough=feedthrough,
        a=tuple(a_hat),
        b=tuple(b_hat),
        k=tuple(k_hat),
        d=theta[3 * n] if feedthrough else 0.0,
        covariance=tuple(tuple(s2 * ginv[i][j] for j in range(p)) for i in range(p)),
        residual_variance=s2,
        residuals=resid,
        n_rows=rows_used,
        dof=dof,
        iterations=iterations,
        last_change=change,
        predictor_stable=state_space_predictor_stable(a_hat, k_hat),
        a_stable=_stable([-v for v in a_hat]),
        min_relative_pivot=min(pivots),
        names=names,
        start=start,
    )


@dataclass(frozen=True)
class StateSpaceCandidate:
    """One fitted candidate order with its criteria.

    Attributes:
        order: The state dimension.
        criteria: The criteria on the common sample.
        fit: The fitted model.

    References:
        [EQ-MEAS-SIG-154].

    """

    order: int
    criteria: OutputErrorCriteria
    fit: StateSpaceFit


@dataclass(frozen=True)
class StateSpaceOrderSelection:
    """The result of an order search.

    Attributes:
        feedthrough: Whether ``D`` was estimated in every candidate.
        discard: Leading samples left out of every criterion.
        n_rows: Number of samples in each criterion.
        rss_floor: The floor of the sum of squares (``0`` when disabled).
        candidates: The fitted candidates in order of ``n``.
        failures: ``(order, message)`` of every refused candidate.
        best_aic: Candidate with the smallest AIC.
        best_aicc: Candidate with the smallest AICc.
        best_bic: Candidate with the smallest BIC.

    References:
        [EQ-MEAS-SIG-154].

    """

    feedthrough: bool
    discard: int
    n_rows: int
    rss_floor: float
    candidates: tuple[StateSpaceCandidate, ...]
    failures: tuple[tuple[int, str], ...]
    best_aic: StateSpaceCandidate
    best_aicc: StateSpaceCandidate
    best_bic: StateSpaceCandidate

    @_equation("EQ-MEAS-SIG-154")
    def selected(self, criterion: str) -> int:
        """Return the order chosen by one criterion.

        Args:
            criterion: ``"aic"``, ``"aicc"`` or ``"bic"``.

        Returns:
            The state dimension of the best candidate.

        Raises:
            ValueError: If the criterion is unknown.

        References:
            [EQ-MEAS-SIG-154]. No mathematical equation is evaluated.

        """
        best = {"aic": self.best_aic, "aicc": self.best_aicc, "bic": self.best_bic}
        if criterion not in best:
            raise ValueError("criterion must be 'aic', 'aicc' or 'bic'")
        return best[criterion].order


@_equation("EQ-MEAS-SIG-133")
@_equation("EQ-MEAS-SIG-154")
@_scientific_method(
    "uncertis.select_state_space_order",
    operation="measurement.dynamics.state_space_order_selection",
)
def select_state_space_order(
    y: Sequence[float],
    u: Sequence[float],
    n_max: int,
    *,
    n_min: int = 1,
    feedthrough: bool = False,
    discard: int = 0,
    resolution: float = 1e-8,
    tolerance: float = 1e-10,
    max_iter: int = 100,
) -> StateSpaceOrderSelection:
    """Select the state dimension ``n`` by AIC, AICc and BIC.

    Every ``n`` from ``n_min`` to ``n_max`` is fitted by
    :func:`state_space_fit` with the same ``discard`` and scored on the
    prediction-error sum of squares of the common sample with ``p = 3 n (+ 1)`` through
    :func:`uncertis.measurement.dynamics.output_error_order.output_error_criteria`; ties
    go to the smaller ``n``.

    Args:
        y: Output samples.
        u: Input samples, the same length as ``y``.
        n_max: Largest order, at least ``n_min``.
        n_min: Smallest order, at least 1.
        feedthrough: Whether every candidate estimates ``D``.
        discard: Leading samples left out of every criterion.
        resolution: Relative root mean square below which a residual counts as
            zero; ``0`` disables the floor.
        tolerance: Convergence tolerance of the Gauss-Newton iteration.
        max_iter: Iteration cap of the Gauss-Newton iteration.

    Returns:
        A :class:`StateSpaceOrderSelection`.

    Raises:
        ValueError: If an argument is invalid or no candidate can be fitted.

    Equation:
        [EQ-MEAS-SIG-154].

    References:
        [EQ-MEAS-SIG-133], [EQ-MEAS-SIG-154].

    """
    _check_int(n_min, "n_min", 1)
    _check_int(n_max, "n_max", 1)
    if n_max < n_min:
        raise ValueError("n_max must be at least n_min")
    _check_flag(feedthrough, "feedthrough")
    _check_int(discard, "discard", 0)
    res = require_finite_real(resolution, name="resolution")
    if res < 0.0:
        raise ValueError("resolution must not be negative")
    ys, us = _check_record(y, u)
    rows_used = len(ys) - discard
    if rows_used <= 0:
        raise ValueError("discard leaves no samples")
    energy = math.fsum(v * v for v in ys[discard:]) / rows_used
    floor = rows_used * res * res * energy
    candidates: list[StateSpaceCandidate] = []
    failures: list[tuple[int, str]] = []
    for n in range(n_min, n_max + 1):
        try:
            fit = state_space_fit(
                ys,
                us,
                n,
                feedthrough=feedthrough,
                discard=discard,
                tolerance=tolerance,
                max_iter=max_iter,
            )
            rss = math.fsum(r * r for r in fit.residuals)
            crit = output_error_criteria(
                rss, rows_used, len(fit.theta), rss_floor=floor
            )
        except ValueError as exc:
            failures.append((n, str(exc)))
            continue
        candidates.append(StateSpaceCandidate(n, crit, fit))
    if not candidates:
        raise ValueError("no candidate order could be fitted: " + failures[0][1])

    def pick(criterion: str) -> StateSpaceCandidate:
        """Return the candidate with the smallest value of one criterion.

        Args:
            criterion: ``"aic"``, ``"aicc"`` or ``"bic"``.

        Returns:
            The minimizer, ties going to the smaller order.

        References:
            [EQ-MEAS-SIG-154]. No mathematical equation is evaluated.

        """
        return min(
            candidates,
            key=lambda cand: (getattr(cand.criteria, criterion), cand.order),
        )

    return StateSpaceOrderSelection(
        feedthrough=feedthrough,
        discard=discard,
        n_rows=rows_used,
        rss_floor=floor,
        candidates=tuple(candidates),
        failures=tuple(failures),
        best_aic=pick("aic"),
        best_aicc=pick("aicc"),
        best_bic=pick("bic"),
    )
