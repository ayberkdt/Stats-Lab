"""Opt-in checked nonlinear least squares (provisional).

``least_squares_checked`` runs the library's Levenberg-Marquardt solver and
follows it with an independent first-order check at the returned point: the
Jacobian is recomputed by checked central differences, its singular values
give the numerical rank, and the cosine between the residual and the
Jacobian columns is compared with the rounding level. Nothing is proved; the
check can refute a reported minimum and cannot confirm a global one. The
result fills :class:`~uncertis.numerics.evidence.NumericalEvidence`. The
modes are those of :mod:`uncertis.numerics.checked`.

References:
    [REF-HIGHAM-2002], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.checked import (
    _BINARY64_DIGITS,
    _EPS,
    _float_norm,
    _require_count,
    _require_mode,
    _require_tolerance,
)
from uncertis.numerics.evidence import NumericalEvidence, PrecisionStep
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
)
from uncertis.numerics.linalg.svd import singular_value_decomposition
from uncertis.numerics.optimize.finite_differences import checked_central_jacobian
from uncertis.numerics.optimize.least_squares.nonlinear_least_squares import (
    least_squares,
)
from uncertis.numerics.optimize.results import LeastSquaresResult

_SCOPE_LEAST_SQUARES = (
    "A local first-order check at the returned point with binary64 residuals; it "
    "does not show that the point is the global minimum, and model error is "
    "outside it."
)


@dataclass(frozen=True)
class CheckedLeastSquares:
    """Least-squares result with an independent first-order check (provisional).

    Args:
        result: The solver's own result object.
        x: The returned point.
        gradient_cosine: Largest cosine between the residual and a Jacobian
            column at ``x``; ``0.0`` for a zero residual; ``None`` when not
            evaluated.
        gauss_newton_step: Infinity norm of the least-squares solution of
            ``J d = -r`` restricted to the numerical rank; an estimate of the
            distance to a stationary point, valid locally and only when ``J``
            has full rank; ``None`` when not evaluated.
        jacobian_rank: Numerical rank of ``J`` or ``None``.
        jacobian_condition: 2-norm condition number of ``J`` (infinite for a
            singular one) or ``None``.
        covariance_valid: Whether Gauss-Newton standard errors may be trusted;
            see :func:`least_squares_checked` for the rule.
        covariance_reason: The reason, in words.
        evidence: The evidence record.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No equation is evaluated.

    """

    result: LeastSquaresResult
    x: tuple[float, ...]
    gradient_cosine: float | None
    gauss_newton_step: float | None
    jacobian_rank: int | None
    jacobian_condition: float | None
    covariance_valid: bool
    covariance_reason: str
    evidence: NumericalEvidence


@dataclass(frozen=True)
class _Diagnosis:
    """First-order diagnostics at one point of a least-squares solve.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No equation is evaluated.

    """

    usable: bool
    residual_norm: float | None
    cosine: float | None
    rank: int | None
    condition: float | None
    step: float | None
    jacobian_source: str
    warnings: tuple[str, ...]


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 10.3", relation="background")
def _gradient_cosine(jacobian: Matrix, r: Vector) -> float:
    """Return ``max_j |J_j' r| / (||J_j|| ||r||)`` over nonzero columns.

    Args:
        jacobian: ``m x n`` Jacobian.
        r: Residual of length ``m``.

    Returns:
        The largest cosine, or ``0.0`` when ``r`` or every column is zero.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 10.3]. No equation is evaluated.

    """
    peak = max(abs(v) for v in r)
    if peak == 0.0:
        return 0.0
    unit = [v / peak for v in r]
    unit_norm = math.hypot(*unit)
    best = 0.0
    for column in zip(*jacobian, strict=True):
        top = max(abs(v) for v in column)
        if top == 0.0:
            continue
        scaled = [v / top for v in column]
        norm = math.hypot(*scaled)
        if norm == 0.0:
            continue
        cosine = abs(math.fsum(map(mul, scaled, unit))) / (norm * unit_norm)
        best = max(best, cosine)
    return min(best, 1.0)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.5", relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Sections 10.2 and 10.3",
    relation="background",
)
def _diagnose(
    point: Vector,
    residual: Callable[[Vector], Sequence[float]],
    jacobian: Callable[[Vector], Sequence[Sequence[float]]] | None,
) -> _Diagnosis:
    """Re-evaluate the residual and Jacobian at ``point`` and check first order.

    Args:
        point: The point returned by the solver.
        residual: The (counting) residual function.
        jacobian: The caller's Jacobian, or ``None`` for checked differences.

    Returns:
        The diagnostics; ``usable=False`` with a warning when the residual or
        the Jacobian cannot be evaluated finitely.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Sections 10.2 and 10.3],
        [REF-GOLUB-VANLOAN-2013, Section 5.5].

    """
    source = "caller's analytic Jacobian" if jacobian else "checked central differences"
    try:
        r = as_vector(residual(point), name="residual")
    except (ValueError, ArithmeticError) as error:
        return _Diagnosis(
            False,
            None,
            None,
            None,
            None,
            None,
            source,
            (f"the residual could not be re-evaluated at the returned point: {error}",),
        )
    notes: list[str] = []
    try:
        if jacobian is not None:
            rows = as_matrix(jacobian(point), name="jacobian")
        else:
            checked = checked_central_jacobian(residual, point)
            rows = checked.jacobian
            if not checked.verified:
                notes.append(
                    "the difference Jacobian did not reach the plateau status in "
                    "every entry; its error is not under control"
                )
        if len(rows) != len(r) or len(rows[0]) != len(point):
            raise ValueError("the Jacobian shape does not match the residual")
        svd = singular_value_decomposition(rows)
    except (ValueError, ArithmeticError) as error:
        return _Diagnosis(
            False,
            math.hypot(*r),
            None,
            None,
            None,
            None,
            source,
            (f"the Jacobian could not be evaluated at the returned point: {error}",),
        )
    rank = svd.rank()
    sigma = svd.singular_values
    weights = [
        -math.fsum(row[i] * v for row, v in zip(svd.u, r, strict=True)) / sigma[i]
        for i in range(rank)
    ]
    steps = [
        math.fsum(weights[i] * svd.v[column][i] for i in range(rank))
        for column in range(len(point))
    ]
    return _Diagnosis(
        True,
        math.hypot(*r),
        _gradient_cosine(rows, r),
        rank,
        svd.condition_number,
        max(abs(v) for v in steps),
        source,
        tuple(notes),
    )


@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.3", relation="background")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 10.2", relation="background")
def _covariance_verdict(
    converged: bool, diagnosis: _Diagnosis, residuals: int, parameters: int
) -> tuple[bool, str]:
    """Decide whether Gauss-Newton standard errors may be trusted, with a reason.

    The rule: the solver reported convergence, the Jacobian has full numerical
    rank, ``condition * eps < 1e-3`` with ``eps = 2**-52``, and there are more
    residuals than parameters.

    Args:
        converged: The solver's own convergence flag.
        diagnosis: Diagnostics at the returned point.
        residuals: Number of residuals ``m``.
        parameters: Number of parameters ``n``.

    Returns:
        ``(valid, reason)``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 10.2], [REF-GOLUB-VANLOAN-2013,
        Section 5.3].

    """
    if not diagnosis.usable or diagnosis.rank is None or diagnosis.condition is None:
        return False, "not valid: the Jacobian at the returned point is unavailable"
    reasons = []
    if not converged:
        reasons.append("the solver did not report convergence")
    if diagnosis.rank < parameters:
        reasons.append(
            f"the Jacobian has numerical rank {diagnosis.rank} of {parameters} "
            "parameters (rank deficient)"
        )
    if not diagnosis.condition * _EPS < 1e-3:
        reasons.append(
            f"condition {diagnosis.condition:.3g} times eps is not below 1e-3"
        )
    if residuals <= parameters:
        reasons.append(
            f"{residuals} residuals for {parameters} parameters leave no degrees "
            "of freedom"
        )
    if reasons:
        return False, "not valid: " + "; ".join(reasons)
    return True, (
        f"valid: solver converged, Jacobian rank {diagnosis.rank} of {parameters}, "
        f"condition {diagnosis.condition:.3g} (condition * eps below 1e-3), "
        f"{residuals} residuals for {parameters} parameters"
    )


@_equation("EQ-OPT-LM-001")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 5.5, pp. 288-297",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the rank-deficient linearized least-squares calculation. The "
        "nonlinear optimality checker is separate."
    ),
)
@_source("REF-MORE-1978", where=None, relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 10.3, Eqs. (10.23)-(10.35)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the nonlinear least-squares iterations used for the candidate. "
        "The independent checking criteria need separate support."
    ),
)
@_scientific_method(
    "uncertis.least_squares_checked",
    operation="numerics.optimization.nonlinear_least_squares",
)
def least_squares_checked(
    residual: Callable[[Vector], Sequence[float]],
    initial: Sequence[float],
    *,
    jacobian: Callable[[Vector], Sequence[Sequence[float]]] | None = None,
    tolerance: float = 1e-8,
    mode: str = "checked",
    max_restarts: int = 2,
) -> CheckedLeastSquares:
    """Minimize ``0.5 ||r(x)||^2`` and check the answer independently (provisional).

    The solver is :func:`uncertis.numerics.optimize.least_squares` with the
    given ``tolerance``. Nothing here is proved: the strongest status is
    ``checked`` and the error kind is ``estimated``.

    ``"standard"``: the solver result only; the evidence has
    ``status="estimated"``, ``error_kind="not_available"`` and the solver's
    message as ``convergence_reason``.

    ``"checked"``: after the solve, independently of the solver's stopping
    test, the residual is evaluated once more at the returned point (a
    non-finite value gives ``limit_reached``); the Jacobian there is the
    caller's, or the central-difference Jacobian with an error estimate of
    :func:`~uncertis.numerics.optimize.checked_central_jacobian` (recorded in
    the method); ``gradient_cosine`` is ``max_j |J_j' r| / (||J_j|| ||r||)``
    over nonzero columns, ``0`` when ``r = 0``; rank and the 2-norm condition
    number come from the library SVD with the rank threshold
    ``max(m, n) eps sigma_max``; ``gauss_newton_step`` is the infinity norm of
    the least-squares solution ``d`` of ``J d = -r`` restricted to the
    numerical rank, the step a Gauss-Newton iteration would still take: an
    estimate of the distance to a stationary point, valid only locally and
    only when ``J`` has full rank.

    ``covariance_valid`` is ``True`` only when the solver reported
    convergence, the rank equals the number of parameters,
    ``condition * eps < 1e-3`` with ``eps = 2**-52``, and there are more
    residuals than parameters. This is a per-output validity: a point can be
    usable while its standard errors are not.

    The status is ``checked`` when the solver converged, the rank is full and
    ``gauss_newton_step <= tolerance * max(1, ||x||_inf)``; then
    ``error_value`` is ``gauss_newton_step``. Otherwise, while restarts remain
    and the Jacobian has full rank, the solver is run again from the returned
    point and the new point is kept only if ``gauss_newton_step`` decreased;
    each attempt is a step ``"restart k"`` of the history and the first
    attempt that does not improve ends the restarts. If the criterion is still
    unmet the status is ``limit_reached``. The status is never ``bounded``.

    ``"reference"`` is refused: a callback that returns binary64 values cannot
    support a statement stronger than ``checked``; more precision in the solver
    does not make the callback more accurate.

    Args:
        residual: Vector residual function with fixed output length.
        initial: Finite starting point.
        jacobian: Optional analytic Jacobian; central differences otherwise.
        tolerance: Tolerance of the solver and of the Gauss-Newton check, in
            ``(0, 1)``.
        mode: ``"standard"`` or ``"checked"``.
        max_restarts: Largest number of extra solver runs (``>= 0``).

    Returns:
        :class:`CheckedLeastSquares`.

    Raises:
        ValueError: If ``mode`` is ``"reference"`` or unknown, a numeric
            argument is invalid, or the solver refuses the problem.

    Equation:
        [EQ-OPT-LM-001].

    References:
        [REF-MORE-1978], [REF-NOCEDAL-WRIGHT-2006, Chapter 10],
        [REF-GOLUB-VANLOAN-2013, Section 5.5].

    """
    mode = _require_mode(mode)
    if mode == "reference":
        raise ValueError(
            "mode='reference' is not available for least squares: a callback that "
            "returns binary64 values cannot support a statement stronger than "
            "'checked'; more precision in the solver does not make the callback "
            "more accurate"
        )
    tol = _require_tolerance(tolerance)
    if tol is None:
        raise ValueError("tolerance must be a positive finite number")
    restarts = _require_count(max_restarts, "max_restarts", 0)
    calls = 0

    def counted(point: Vector) -> Sequence[float]:
        """Evaluate the residual and count the call.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. No equation is evaluated.

        """
        nonlocal calls
        calls += 1
        return residual(point)

    result = least_squares(counted, initial, jacobian=jacobian, tolerance=tol)
    n = len(result.x)
    m = len(result.residuals)
    if mode == "standard":
        evidence = NumericalEvidence(
            method="Levenberg-Marquardt; the solver's own diagnostics only",
            implementation="uncertis.numerics.optimize.least_squares.checked.least_squares_checked",
            dtype="binary64",
            requested_tolerance=tol,
            output_scale=max(1.0, _float_norm(result.x)),
            assumptions_checked=(),
            status="estimated",
            error_kind="not_available",
            error_value=None,
            residual=math.hypot(*result.residuals),
            condition_estimate=None,
            rank=None,
            convergence_reason=result.message,
            precision_history=(),
            fallback=None,
            counts={"residual_evaluations": calls},
            warnings=(),
            scope=_SCOPE_LEAST_SQUARES,
        )
        return CheckedLeastSquares(
            result,
            result.x,
            None,
            None,
            None,
            None,
            False,
            "not evaluated in standard mode",
            evidence,
        )
    diagnosis = _diagnose(result.x, counted, jacobian)

    def met(res: LeastSquaresResult, diag: _Diagnosis) -> bool:
        """Return whether the solver converged and the Gauss-Newton step is small.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 10.3]. No equation is evaluated.

        """
        return (
            diag.usable
            and res.converged
            and diag.rank == n
            and diag.step is not None
            and diag.step <= tol * max(1.0, _float_norm(res.x))
        )

    history = [
        PrecisionStep(
            "initial solve",
            _BINARY64_DIGITS,
            diagnosis.step,
            "estimated" if diagnosis.step is not None else "not_available",
            True,
        )
    ]
    attempt = 0
    while (
        not met(result, diagnosis)
        and attempt < restarts
        and diagnosis.usable
        and diagnosis.rank == n
        and diagnosis.step is not None
    ):
        attempt += 1
        try:
            again = least_squares(counted, result.x, jacobian=jacobian, tolerance=tol)
        except ValueError:
            break
        fresh = _diagnose(again.x, counted, jacobian)
        improved = (
            fresh.usable and fresh.step is not None and fresh.step < diagnosis.step
        )
        history.append(
            PrecisionStep(
                f"restart {attempt}",
                _BINARY64_DIGITS,
                fresh.step,
                "estimated" if fresh.step is not None else "not_available",
                improved,
            )
        )
        if not improved:
            break
        result, diagnosis = again, fresh
    point = result.x
    scale = max(1.0, _float_norm(point))
    valid, reason = _covariance_verdict(result.converged, diagnosis, m, n)
    warnings = list(diagnosis.warnings)
    if diagnosis.usable and not result.converged:
        warnings.append(f"the solver did not report convergence: {result.message}")
    if diagnosis.usable and diagnosis.rank is not None and diagnosis.rank < n:
        warnings.append(
            f"the Jacobian has numerical rank {diagnosis.rank} of {n}: the "
            "Gauss-Newton step is not a distance to a stationary point"
        )
    is_checked = met(result, diagnosis)
    if diagnosis.usable and not is_checked and not warnings:
        warnings.append(
            "the Gauss-Newton step exceeds the tolerance times the scale of the point"
        )
    has_step = diagnosis.usable and diagnosis.step is not None
    evidence = NumericalEvidence(
        method=(
            "Levenberg-Marquardt, then a first-order check with "
            f"{diagnosis.jacobian_source}"
        ),
        implementation="uncertis.numerics.optimize.least_squares.checked.least_squares_checked",
        dtype="binary64",
        requested_tolerance=tol,
        output_scale=scale,
        assumptions_checked=(
            ("the residual was re-evaluated at the returned point and is finite",)
            + (("the solver reported convergence",) if result.converged else ())
            + (("the Jacobian has full numerical rank",) if diagnosis.rank == n else ())
        )
        if diagnosis.usable
        else (),
        status="checked" if is_checked else "limit_reached",
        error_kind="estimated" if has_step else "not_available",
        error_value=diagnosis.step if has_step else None,
        residual=diagnosis.residual_norm,
        condition_estimate=diagnosis.condition,
        rank=diagnosis.rank,
        convergence_reason=result.message,
        precision_history=tuple(history),
        fallback=None,
        counts={"residual_evaluations": calls, "restarts": attempt},
        warnings=tuple(warnings),
        scope=_SCOPE_LEAST_SQUARES,
    )
    return CheckedLeastSquares(
        result,
        point,
        diagnosis.cosine,
        diagnosis.step,
        diagnosis.rank,
        diagnosis.condition,
        valid,
        reason,
        evidence,
    )


# --------------------------------------------------------------------------- #
# Standard normal upper tail.
# --------------------------------------------------------------------------- #
