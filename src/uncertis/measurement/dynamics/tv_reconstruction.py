"""Total-variation regularized reconstruction of a sampled signal.

The estimate of a signal ``x`` of ``N`` samples from data ``y = H x + e`` is

``x_hat = argmin_x  (1/2) ||y - H x||^2 + lambda ||D x||_1``,

with the forward difference ``(D x)_i = x_(i+1) - x_i`` (``i = 0 .. N-2``) and
a weight ``lambda >= 0`` that multiplies an unsquared penalty
[EQ-MEAS-SIG-070]. ``H`` is the identity (denoising), the causal convolution
matrix of an impulse response (deconvolution of a sampled sensor, the operator
of :func:`uncertis.measurement.dynamics.dynamic_calibration.convolution_matrix`) or any
matrix of ``N`` columns whose action on the constant signal is not zero. The
data are taken as given: scale the rows by the inverse noise standard
deviation first when the noise is not unit.

Algorithm (derived here). With the splitting ``z = D x`` and the scaled dual
``u`` the alternating-direction iteration with a fixed ``rho > 0`` is

``x <- (H'H + rho D'D)^-1 (H'y + rho D'(z - u))``,
``z <- soft(D x + u, lambda / rho)``, ``u <- u + D x - z``.

The matrix is positive definite exactly when ``H 1 != 0`` and is factored once
(Cholesky). The residuals ``r = D x - z`` and ``s = rho D'(z_new - z_old)``
are the violations of primal feasibility and of stationarity, and the
iteration stops when both are below a stated tolerance
[EQ-MEAS-SIG-070]. Optionally the support found (the signs of ``z``) is
polished: on that pattern the problem is a small smooth least-squares problem
in the segment levels, solved exactly, and the polished point is kept only if
its optimality certificate is not worse.

Optimality certificate (derived here). The problem is convex, so ``x`` is a
solution if and only if some ``w`` with ``w_i = sign((D x)_i)`` where
``(D x)_i != 0`` and ``|w_i| <= 1`` elsewhere satisfies
``H'(y - H x) = lambda D' w``. Because ``D'`` has the null space ``{0}`` and
range equal to the zero-sum vectors, ``w`` is the negative cumulative sum of
``H'(y - H x) / lambda``, and the only other condition is that the total sum
vanishes. :func:`tv_certificate` computes ``w`` and reports the three
violations in units of ``w`` [EQ-MEAS-SIG-071]; the check does not depend on
the algorithm that produced ``x``.

Noiseless piecewise-constant data (derived here). For ``H = I`` and ``y``
constant on segments with nonzero jumps, a weight small enough to keep every
jump gives ``x_k = c_k - lambda (s_(k-1,k) - s_(k,k+1)) / L_k`` on a segment of
length ``L_k`` and level ``c_k``, with ``s`` the sign of the jump at a segment
boundary and zero at the two ends of the record [EQ-MEAS-SIG-072]. The jump
set is recovered exactly and the level error is ``O(lambda / L_k)``;
:func:`tv_piecewise_constant_solution` returns this closed form.

Relation to Tikhonov. The Tikhonov problem of
:func:`uncertis.measurement.dynamics.dynamic_calibration.tikhonov_deconvolution`
penalizes the squared two-norm of ``L x``; no weight makes it equal to the
total-variation problem because the penalty ``|.|`` is not quadratic. Both
estimates tend to the least-squares solution of ``H x = y`` as the weight tends
to zero, which is the only point where they coincide; for a positive weight the
total-variation estimate has exact zeros in ``D x`` (flat segments) and the
Tikhonov estimate does not.

Scope. The solver is dense (``O(N^3)`` once, ``O(N^2)`` per iteration), the
weight is chosen by the caller, the bias that total variation introduces
(a loss of contrast of order ``lambda / L`` on a segment of length ``L``) is not
corrected and no uncertainty of the estimate is computed.

Complexity: ``O(m N^2 + N^3)`` setup, ``O(N^2)`` per iteration.

References:
    [EQ-MEAS-SIG-070], [EQ-MEAS-SIG-071], [EQ-MEAS-SIG-072].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import known_number
from uncertis.measurement.dynamics.dynamic_calibration import convolution_matrix
from uncertis.numerics.linalg import cholesky, cholesky_solve

__all__ = [
    "TvCertificate",
    "TvReconstruction",
    "tv_certificate",
    "tv_objective",
    "tv_piecewise_constant_solution",
    "tv_reconstruction",
]

_ZERO_TOLERANCE = 1e-9
_POLISH_ACCEPT = 1e-12
_CONSTANT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class TvCertificate:
    """The subgradient certificate of a total-variation solution.

    Attributes:
        dual: The vector ``w_1 .. w_(N-1)`` with ``H'(y - H x) = lambda D' w``
            (the negative cumulative sum of ``H'(y - H x) / lambda``).
        stationarity: ``|w_N|``, the size of the total sum of
            ``H'(y - H x) / lambda``; zero when the constant direction is
            stationary.
        sign_violation: Largest ``|w_i - sign((D x)_i)|`` over the jumps with
            ``|(D x)_i|`` above the zero tolerance.
        bound_violation: Largest ``max(|w_i| - 1, 0)`` over the other
            entries.
        zero_tolerance: Threshold below which a difference counts as zero.

    References:
        [EQ-MEAS-SIG-071].

    """

    dual: tuple[float, ...]
    stationarity: float
    sign_violation: float
    bound_violation: float
    zero_tolerance: float

    @property
    @_equation("EQ-MEAS-SIG-071")
    def max_violation(self) -> float:
        """Return the largest of the three violations.

        Returns:
            ``max(stationarity, sign_violation, bound_violation)``.

        References:
            [EQ-MEAS-SIG-071]. No mathematical equation is evaluated.

        """
        return max(self.stationarity, self.sign_violation, self.bound_violation)

    @_equation("EQ-MEAS-SIG-071")
    def satisfied(self, tolerance: float) -> bool:
        """Return whether every violation is at most ``tolerance``.

        Args:
            tolerance: Accepted violation in units of ``w``.

        Returns:
            ``True`` when ``max_violation <= tolerance``.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-SIG-071]. No mathematical equation is evaluated.

        """
        known_number(tolerance, "tolerance")
        return self.max_violation <= tolerance


@dataclass(frozen=True)
class TvReconstruction:
    """A total-variation reconstruction.

    Attributes:
        x: The estimate.
        weight: The weight ``lambda``.
        objective: ``(1/2) ||y - H x||^2 + lambda ||D x||_1``.
        data_misfit: ``(1/2) ||y - H x||^2``.
        total_variation: ``||D x||_1``.
        jumps: Indices ``i`` with ``|(D x)_i|`` above the zero tolerance
            (a jump between sample ``i`` and ``i + 1``).
        iterations: Number of alternating-direction iterations (0 when the
            weight is zero).
        rho: The penalty parameter used.
        primal_residual: ``max |D x - z|`` at the last iteration.
        dual_residual: ``max |rho D'(z_new - z_old)|`` at the last iteration.
        polished: Whether the polished point replaced the iterate.
        certificate: The subgradient certificate of ``x``.

    References:
        [EQ-MEAS-SIG-070], [EQ-MEAS-SIG-071].

    """

    x: tuple[float, ...]
    weight: float
    objective: float
    data_misfit: float
    total_variation: float
    jumps: tuple[int, ...]
    iterations: int
    rho: float
    primal_residual: float
    dual_residual: float
    polished: bool
    certificate: TvCertificate


@_equation("EQ-MEAS-SIG-070")
def _differences(x: Sequence[float]) -> list[float]:
    """Return the forward differences ``x_(i+1) - x_i``.

    Args:
        x: A signal.

    Returns:
        ``N - 1`` differences.

    References:
        [EQ-MEAS-SIG-070].

    """
    return [x[i + 1] - x[i] for i in range(len(x) - 1)]


@_equation("EQ-MEAS-SIG-070")
def _difference_adjoint(q: Sequence[float]) -> list[float]:
    """Return ``D' q`` for ``q`` of length ``N - 1``.

    Args:
        q: A vector of ``N - 1`` entries.

    Returns:
        ``(D' q)_j = q_(j-1) - q_j`` with ``q_(-1) = q_(N-1) = 0``.

    References:
        [EQ-MEAS-SIG-070].

    """
    n = len(q) + 1
    return [
        (q[j - 1] if j >= 1 else 0.0) - (q[j] if j <= n - 2 else 0.0) for j in range(n)
    ]


@_equation("EQ-MEAS-SIG-070")
def _soft(v: float, kappa: float) -> float:
    """Return the soft threshold ``sign(v) max(|v| - kappa, 0)``.

    Args:
        v: A value.
        kappa: Threshold, at least 0.

    Returns:
        The shrunken value; exactly zero when ``|v| <= kappa``.

    References:
        [EQ-MEAS-SIG-070].

    """
    if v > kappa:
        return v - kappa
    if v < -kappa:
        return v + kappa
    return 0.0


@_equation("EQ-MEAS-SIG-070")
def _operator_matrix(
    n: int,
    impulse_response: Sequence[float] | None,
    operator: Sequence[Sequence[float]] | None,
) -> tuple[tuple[float, ...], ...]:
    """Return the dense operator ``H`` with ``n`` columns.

    Args:
        n: Number of unknowns.
        impulse_response: Causal impulse response, or ``None``.
        operator: A matrix with ``n`` columns, or ``None``.

    Returns:
        ``H``; the identity when both arguments are ``None``.

    Raises:
        ValueError: If both are given, or the matrix is ragged, not finite
            or has the wrong width.

    References:
        [EQ-MEAS-SIG-070]. No mathematical equation is evaluated.

    """
    if impulse_response is not None and operator is not None:
        raise ValueError("give an impulse response or an operator, not both")
    if impulse_response is not None:
        return convolution_matrix(impulse_response, n)
    if operator is None:
        return tuple(tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n))
    rows = tuple(
        tuple(require_finite_real(v, name="operator") for v in row) for row in operator
    )
    if not rows or any(len(row) != n for row in rows):
        raise ValueError("the operator must have one column per data sample")
    return rows


@_equation("EQ-MEAS-SIG-070")
def _hty(h: Sequence[Sequence[float]], y: Sequence[float]) -> list[float]:
    """Return ``H' y``.

    Args:
        h: Operator with ``m`` rows.
        y: Vector of ``m`` entries.

    Returns:
        ``H' y``.

    References:
        [EQ-MEAS-SIG-070].

    """
    n = len(h[0])
    return [math.fsum(h[i][j] * y[i] for i in range(len(h))) for j in range(n)]


@_equation("EQ-MEAS-SIG-070")
def _apply(h: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    """Return ``H x``.

    Args:
        h: Operator.
        x: Vector of ``N`` entries.

    Returns:
        ``H x``.

    References:
        [EQ-MEAS-SIG-070].

    """
    return [math.fsum(a * b for a, b in zip(row, x, strict=True)) for row in h]


@_equation("EQ-MEAS-SIG-070")
def _check_signal(y: Sequence[float]) -> list[float]:
    """Return the data as finite floats.

    Args:
        y: Data samples.

    Returns:
        The data as a list.

    Raises:
        ValueError: If there are fewer than two samples or a value is not
            finite.

    References:
        [EQ-MEAS-SIG-070]. No mathematical equation is evaluated.

    """
    values = [require_finite_real(v, name="y") for v in y]
    if len(values) < 2:
        raise ValueError("at least two samples are required")
    return values


@_equation("EQ-MEAS-SIG-070")
@_scientific_method(
    "uncertis.tv_objective", operation="inverse.regularization.total_variation_value"
)
def tv_objective(
    x: Sequence[float],
    y: Sequence[float],
    weight: float,
    *,
    impulse_response: Sequence[float] | None = None,
    operator: Sequence[Sequence[float]] | None = None,
) -> float:
    """Return ``(1/2) ||y - H x||^2 + weight ||D x||_1``.

    Args:
        x: A candidate signal.
        y: Data.
        weight: Non-negative weight.
        impulse_response: Causal impulse response defining ``H``.
        operator: A matrix ``H``; with neither argument ``H = I``.

    Returns:
        The objective value.

    Raises:
        ValueError: If the weight is negative, the data are invalid or the
            operator does not fit.

    Equation:
        [EQ-MEAS-SIG-070].

    References:
        [EQ-MEAS-SIG-070].

    """
    xs = _check_signal(x)
    ys = [require_finite_real(v, name="y") for v in y]
    if weight < 0.0 or not math.isfinite(weight):
        raise ValueError("weight must be finite and non-negative")
    h = _operator_matrix(len(xs), impulse_response, operator)
    if len(h) != len(ys):
        raise ValueError("y must have one entry per row of the operator")
    fitted = _apply(h, xs)
    misfit = 0.5 * math.fsum((a - b) ** 2 for a, b in zip(ys, fitted, strict=True))
    return misfit + weight * math.fsum(abs(d) for d in _differences(xs))


@_equation("EQ-MEAS-SIG-071")
@_scientific_method(
    "uncertis.tv_certificate", operation="measurement.dynamics.tv_optimality_check"
)
def tv_certificate(
    x: Sequence[float],
    y: Sequence[float],
    weight: float,
    *,
    impulse_response: Sequence[float] | None = None,
    operator: Sequence[Sequence[float]] | None = None,
    zero_tolerance: float | None = None,
) -> TvCertificate:
    """Return the subgradient certificate of a candidate solution.

    The vector ``w`` is the negative cumulative sum of
    ``H'(y - H x) / weight``; ``x`` is a solution when the total sum vanishes,
    ``w_i`` equals the sign of every jump and ``|w_i| <= 1`` where there is no
    jump. The three violations are returned in units of ``w``.

    Args:
        x: Candidate solution.
        y: Data.
        weight: Positive weight ``lambda``.
        impulse_response: Causal impulse response defining ``H``.
        operator: A matrix ``H``; with neither argument ``H = I``.
        zero_tolerance: A difference of at most this size counts as zero;
            default ``1e-9 max(1, max |x|)``.

    Returns:
        A :class:`TvCertificate`.

    Raises:
        ValueError: If the weight is not positive, or the data or operator
            are invalid.

    Equation:
        [EQ-MEAS-SIG-071].

    References:
        [EQ-MEAS-SIG-071].

    """
    xs = _check_signal(x)
    n = len(xs)
    ys = [require_finite_real(v, name="y") for v in y]
    if not weight > 0.0 or not math.isfinite(weight):
        raise ValueError("the certificate needs a positive finite weight")
    h = _operator_matrix(n, impulse_response, operator)
    if len(h) != len(ys):
        raise ValueError("y must have one entry per row of the operator")
    fitted = _apply(h, xs)
    g = _hty(h, [a - b for a, b in zip(ys, fitted, strict=True)])
    scale = max(1.0, max(abs(v) for v in xs))
    tol = _ZERO_TOLERANCE * scale if zero_tolerance is None else zero_tolerance
    dual: list[float] = []
    running = 0.0
    for j in range(n - 1):
        running -= g[j] / weight
        dual.append(running)
    total = running - g[n - 1] / weight
    sign_viol = 0.0
    bound_viol = 0.0
    for d, w in zip(_differences(xs), dual, strict=True):
        if abs(d) > tol:
            sign_viol = max(sign_viol, abs(w - math.copysign(1.0, d)))
        else:
            bound_viol = max(bound_viol, abs(w) - 1.0)
    return TvCertificate(
        dual=tuple(dual),
        stationarity=abs(total),
        sign_violation=sign_viol,
        bound_violation=max(bound_viol, 0.0),
        zero_tolerance=tol,
    )


@_equation("EQ-MEAS-SIG-070")
def _segments(signs: Sequence[int]) -> list[list[int]]:
    """Return the index groups of samples joined by zero differences.

    Args:
        signs: ``N - 1`` entries; a nonzero entry is a jump.

    Returns:
        Lists of consecutive sample indices.

    References:
        [EQ-MEAS-SIG-070]. No mathematical equation is evaluated.

    """
    groups: list[list[int]] = [[0]]
    for i, s in enumerate(signs):
        if s != 0:
            groups.append([])
        groups[-1].append(i + 1)
    return groups


@_equation("EQ-MEAS-SIG-070")
def _polish(
    weight: float,
    signs: Sequence[int],
    gram: Sequence[Sequence[float]],
    hty: Sequence[float],
) -> list[float] | None:
    """Solve the problem exactly on a fixed sign pattern of the jumps.

    On the pattern ``s`` (``s_i = 0`` for a flat step) the signal is constant
    on each segment and the objective is smooth in the segment levels ``v``:
    ``(1/2) ||y - H M v||^2 + lambda s' D M v`` with ``M`` the segment
    indicator matrix; its stationary point solves ``(M'H'H M) v = M'H'y -
    lambda M'D's``.

    Args:
        weight: Weight ``lambda``.
        signs: Jump signs ``s``.
        gram: ``H'H``.
        hty: ``H'y``.

    Returns:
        The signal, or ``None`` when the reduced matrix is not positive
        definite.

    Equation:
        [EQ-MEAS-SIG-070].

    References:
        [EQ-MEAS-SIG-070].

    """
    groups = _segments(signs)
    reduced = tuple(
        tuple(math.fsum(gram[i][j] for i in a for j in b) for b in groups)
        for a in groups
    )
    pull = _difference_adjoint([float(s) for s in signs])
    rhs = tuple(
        math.fsum(hty[i] for i in a) - weight * math.fsum(pull[i] for i in a)
        for a in groups
    )
    try:
        levels = cholesky_solve(cholesky(reduced), rhs)
    except ValueError:
        return None
    out = [0.0] * (len(signs) + 1)
    for a, level in zip(groups, levels, strict=True):
        for i in a:
            out[i] = level
    return out


@_equation("EQ-MEAS-SIG-070")
@_equation("EQ-MEAS-SIG-071")
@_scientific_method(
    "uncertis.tv_reconstruction",
    operation="inverse.regularization.total_variation_reconstruction",
)
def tv_reconstruction(
    y: Sequence[float],
    weight: float,
    *,
    impulse_response: Sequence[float] | None = None,
    operator: Sequence[Sequence[float]] | None = None,
    rho: float = 1.0,
    tolerance: float = 1e-10,
    max_iter: int = 20000,
    polish: bool = True,
) -> TvReconstruction:
    """Reconstruct a signal by total-variation regularized least squares.

    Minimizes ``(1/2) ||y - H x||^2 + weight ||D x||_1`` by the
    alternating-direction iteration of the module description, stops when the
    primal and dual residuals are below ``tolerance`` (relative to the size of
    the iterates, at least 1), optionally polishes the support and always
    computes the subgradient certificate of the returned point. A weight of
    zero returns the least-squares solution of ``H x = y`` directly.

    Args:
        y: Data, ``m`` samples.
        weight: Non-negative weight ``lambda`` on the unsquared penalty.
        impulse_response: Causal impulse response defining ``H``
            (``m = N`` samples).
        operator: A matrix ``H`` with ``N`` columns; with neither argument
            ``H = I``.
        rho: Penalty parameter of the iteration, positive.
        tolerance: Residual tolerance of the stopping rule, positive.
        max_iter: Maximum number of iterations.
        polish: Whether to try the exact solve on the found sign pattern.

    Returns:
        A :class:`TvReconstruction`.

    Raises:
        ValueError: If an argument is invalid, ``H'H + rho D'D`` is not
            positive definite (the operator annihilates constants), or the
            iteration has not converged after ``max_iter`` iterations.

    Equation:
        [EQ-MEAS-SIG-070], [EQ-MEAS-SIG-071].

    References:
        [EQ-MEAS-SIG-070].

    """
    ys = _check_signal(y)
    if impulse_response is not None:
        n = len(ys)
    elif operator is not None:
        n = len(operator[0]) if len(operator) else 0
    else:
        n = len(ys)
    if weight < 0.0 or not math.isfinite(weight):
        raise ValueError("weight must be finite and non-negative")
    if not rho > 0.0 or not tolerance > 0.0 or max_iter < 1:
        raise ValueError("rho and tolerance must be positive and max_iter at least 1")
    h = _operator_matrix(n, impulse_response, operator)
    if len(h) != len(ys):
        raise ValueError("y must have one entry per row of the operator")
    hty = _hty(h, ys)
    gram = [
        [math.fsum(h[r][i] * h[r][j] for r in range(len(h))) for j in range(n)]
        for i in range(n)
    ]

    def certify(point: Sequence[float], lam: float) -> TvCertificate:
        """Return the certificate of ``point`` for this operator.

        Args:
            point: A candidate signal.
            lam: The weight to certify against.

        Returns:
            The certificate.

        References:
            [EQ-MEAS-SIG-071].

        """
        return tv_certificate(
            point, ys, lam, impulse_response=impulse_response, operator=operator
        )

    if weight == 0.0:
        try:
            x0 = cholesky_solve(cholesky(tuple(map(tuple, gram))), tuple(hty))
        except ValueError as exc:
            raise ValueError("H'H is not positive definite") from exc
        x_list = list(x0)
        cert = certify(x_list, 1.0)
        return _result(x_list, ys, 0.0, h, 0, rho, 0.0, 0.0, False, cert)
    on_constants = [math.fsum(row) for row in h]
    size = max(abs(v) for row in h for v in row)
    if max(abs(v) for v in on_constants) <= _CONSTANT_TOLERANCE * size * n:
        raise ValueError(
            "H'H + rho D'D is not positive definite: the operator "
            "annihilates constant signals"
        )
    system = [row[:] for row in gram]
    for i in range(n):
        system[i][i] += rho * (1.0 if i in (0, n - 1) else 2.0)
        if i + 1 < n:
            system[i][i + 1] -= rho
            system[i + 1][i] -= rho
    try:
        lower = cholesky(tuple(map(tuple, system)))
    except ValueError as exc:
        raise ValueError(
            "H'H + rho D'D is not positive definite: the operator "
            "annihilates constant signals"
        ) from exc
    z = [0.0] * (n - 1)
    u = [0.0] * (n - 1)
    x = [0.0] * n
    r_norm = s_norm = math.inf
    iterations = 0
    while iterations < max_iter:
        pull = _difference_adjoint([a - b for a, b in zip(z, u, strict=True)])
        x = list(
            cholesky_solve(
                lower, tuple(a + rho * b for a, b in zip(hty, pull, strict=True))
            )
        )
        dx = _differences(x)
        z_new = [_soft(a + b, weight / rho) for a, b in zip(dx, u, strict=True)]
        u = [a + b - c for a, b, c in zip(u, dx, z_new, strict=True)]
        r_norm = max(abs(a - b) for a, b in zip(dx, z_new, strict=True))
        s_vec = _difference_adjoint(
            [rho * (a - b) for a, b in zip(z_new, z, strict=True)]
        )
        s_norm = max(abs(v) for v in s_vec)
        z = z_new
        iterations += 1
        scale_p = max(1.0, max(abs(v) for v in dx), max(abs(v) for v in z))
        scale_d = max(1.0, rho * max(abs(v) for v in _difference_adjoint(u)))
        if r_norm <= tolerance * scale_p and s_norm <= tolerance * scale_d:
            break
    else:
        raise ValueError(
            f"the iteration did not converge in {max_iter} iterations "
            f"(primal residual {r_norm:.3g}, dual residual {s_norm:.3g})"
        )
    cert = certify(x, weight)
    polished = False
    if polish:
        signs = [0 if v == 0.0 else (1 if v > 0.0 else -1) for v in z]
        candidate = _polish(weight, signs, gram, hty)
        if candidate is not None:
            cert_c = certify(candidate, weight)
            if cert_c.max_violation <= max(cert.max_violation, _POLISH_ACCEPT):
                x, cert, polished = candidate, cert_c, True
    return _result(x, ys, weight, h, iterations, rho, r_norm, s_norm, polished, cert)


@_equation("EQ-MEAS-SIG-070")
def _result(
    x: Sequence[float],
    y: Sequence[float],
    weight: float,
    h: Sequence[Sequence[float]],
    iterations: int,
    rho: float,
    primal: float,
    dual: float,
    polished: bool,
    certificate: TvCertificate,
) -> TvReconstruction:
    """Assemble a :class:`TvReconstruction` from a solution.

    Args:
        x: The solution.
        y: Data.
        weight: The weight.
        h: The operator.
        iterations: Iteration count.
        rho: Penalty parameter.
        primal: Last primal residual.
        dual: Last dual residual.
        polished: Whether the polished point was kept.
        certificate: The certificate of ``x``.

    Returns:
        The result record.

    Equation:
        [EQ-MEAS-SIG-070].

    References:
        [EQ-MEAS-SIG-070].

    """
    fitted = _apply(h, x)
    misfit = 0.5 * math.fsum((a - b) ** 2 for a, b in zip(y, fitted, strict=True))
    diffs = _differences(x)
    tv = math.fsum(abs(d) for d in diffs)
    tol = certificate.zero_tolerance
    return TvReconstruction(
        x=tuple(x),
        weight=weight,
        objective=misfit + weight * tv,
        data_misfit=misfit,
        total_variation=tv,
        jumps=tuple(i for i, d in enumerate(diffs) if abs(d) > tol),
        iterations=iterations,
        rho=rho,
        primal_residual=primal,
        dual_residual=dual,
        polished=polished,
        certificate=certificate,
    )


@_equation("EQ-MEAS-SIG-072")
@_scientific_method(
    "uncertis.tv_piecewise_constant_solution",
    operation="measurement.dynamics.tv_denoising",
)
def tv_piecewise_constant_solution(
    y: Sequence[float], weight: float, *, tolerance: float = 0.0
) -> tuple[float, ...]:
    """Return the closed-form denoising solution for piecewise-constant data.

    For data constant on segments (consecutive entries differing by at most
    ``tolerance`` belong to one segment) the solution of the denoising problem
    ``H = I`` is ``x_k = c_k - weight (s_L - s_R) / L_k`` on a segment of
    length ``L_k`` and level ``c_k``, where ``s_L`` and ``s_R`` are the signs
    of the jumps into and out of the segment (0 at the ends of the record).

    Args:
        y: Piecewise-constant data.
        weight: Non-negative weight.
        tolerance: Largest difference counted as flat.

    Returns:
        The solution.

    Raises:
        ValueError: If the weight is negative, or so large that the formula
            would reverse or remove a jump (the closed form no longer holds).

    Equation:
        [EQ-MEAS-SIG-072].

    References:
        [EQ-MEAS-SIG-072].

    """
    ys = _check_signal(y)
    if weight < 0.0 or not math.isfinite(weight):
        raise ValueError("weight must be finite and non-negative")
    diffs = _differences(ys)
    signs = [0 if abs(d) <= tolerance else (1 if d > 0.0 else -1) for d in diffs]
    groups = _segments(signs)
    levels = [math.fsum(ys[i] for i in a) / len(a) for a in groups]
    shifts = []
    for a in groups:
        s_left = signs[a[0] - 1] if a[0] > 0 else 0
        s_right = signs[a[-1]] if a[-1] < len(ys) - 1 else 0
        shifts.append(weight * (s_left - s_right) / len(a))
    out = [0.0] * len(ys)
    for a, level, shift in zip(groups, levels, shifts, strict=True):
        for i in a:
            out[i] = level - shift
    for k in range(len(groups) - 1):
        jump = (levels[k + 1] - shifts[k + 1]) - (levels[k] - shifts[k])
        if jump * (levels[k + 1] - levels[k]) <= 0.0:
            raise ValueError("the weight is too large: a jump would vanish")
    return tuple(out)
