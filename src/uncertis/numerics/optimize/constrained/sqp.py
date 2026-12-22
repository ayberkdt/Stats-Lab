"""Sequential quadratic programming for small nonlinear programs.

:func:`minimize_sqp` solves ``min f(x)`` subject to ``c(x) = 0``, ``g(x) <= 0``
and ``l <= x <= u`` (a :class:`NonlinearProblem`, one sign convention ``L = f +
lambda'c + nu'g``, ``nu >= 0``) by a line-search method that solves, at every
iterate, the quadratic program

    ``min_p  grad f' p + 1/2 p' B p``  subject to  ``c + Jc p = 0``,
    ``g + Jg p <= 0``  (the bounds are rows of ``g``),

with :func:`uncertis.numerics.optimize.solve_convex_qp` [EQ-OPT-SQP-001]. The
multipliers of the subproblem are the new multiplier estimates (same sign
convention, no conversion). It is a reference method: dense, small and
auditable, not a replacement for a production solver.

One iteration at ``(x, lambda, nu)``:

1. **Hessian.** By default ``B`` is a damped BFGS approximation of the Hessian
   of the Lagrangian: after a step ``s = x_+ - x`` with the new multipliers
   ``(lambda_+, nu_+)`` the gradient difference is ``y = grad_x L(x_+,
   lambda_+, nu_+) - grad_x L(x, lambda_+, nu_+)`` (the SAME multipliers at both
   points) and Powell's damping replaces ``y`` by ``r = theta y + (1 - theta)
   B s`` with ``theta = 1`` when ``s'y >= 0.2 s'Bs`` and ``theta = 0.8 s'Bs /
   (s'Bs - s'y)`` otherwise, so that ``s'r >= 0.2 s'Bs > 0`` and, in exact
   arithmetic, ``B`` stays positive definite; in floating point it is checked
   after every update (``lambda_min > 1e-10 lambda_max``) and reset to the
   identity, with a count, when the check fails [EQ-OPT-SQP-002]. The first
   update rescales ``B = I`` by
   ``r's / s's``. With ``hessian="exact"`` the exact Hessian of the Lagrangian
   (``NonlinearProblem.lagrangian_hessian``, including the curvature of the
   constraints) at the current multipliers is used; when it has an eigenvalue
   below ``-1e-9`` of its size it is CONVEXIFIED by a shift ``tau I`` (the QP
   solver needs a positive semidefinite matrix) and the shift is recorded in
   every iteration and in the result: the matrix of the subproblem is then not
   the exact Hessian, and the result says so [EQ-OPT-SQP-002].
2. **Subproblem.** If it is infeasible (the linearized constraints are
   inconsistent, which can happen at a point from which the nonlinear
   constraints are satisfiable), the iteration switches to the ELASTIC
   subproblem ``min grad f' p + 1/2 p'Bp + rho_e (sum u + sum v + sum w)``
   with ``c + Jc p = u - v``, ``g + Jg p <= w``, ``u, v, w >= 0``, which is
   always feasible, and bounded below when ``B`` is positive definite (with a
   singular exact ``B`` it can be unbounded: the subproblem is then retried with
   a recorded regularization shift); the elastic iterations are counted and listed
   in the result [EQ-OPT-SQP-001]. A QP-infeasible status is NEVER a statement
   about the nonlinear problem: only the exact Farkas vector of
   :class:`InfeasibilityCertificate` for constraints declared ``linear`` gives
   ``"infeasible_certified"``, anything else that ends with a positive violation
   is at most ``"suspected_infeasible"``.
3. **Globalization.** The l1 merit function ``phi(x) = f + rho (||c||_1 +
   ||[g]_+||_1)`` (bound rows included) is decreased by a backtracking line
   search with the Armijo test against the slope model ``D = grad f' p - rho
   (theta - theta_lin)``, ``theta = ||c||_1 + ||[g]_+||_1``, ``theta_lin =
   ||c + Jc p||_1 + ||[g + Jg p]_+||_1``, which is an upper bound of the true
   directional derivative whatever ``B`` is [EQ-OPT-SQP-003]. The penalty
   ``rho`` never decreases: it is raised above ``1.1`` times the largest
   multiplier of the subproblem and until ``q <= 0.9 rho (theta -
   theta_lin)`` with ``q = grad f' p + 1/2 p'Bp``, and in an elastic iteration
   to at least the elastic penalty; every change is recorded. A step with
   ``D >= 0`` is not a descent direction and is not line searched. A trial
   whose evaluation raises a domain error or is not finite is REJECTED like a
   trial with too little decrease, and the last valid state is kept.
4. **Second-order correction** (``second_order_correction=True``, the default;
   Maratos effect). When the full step is rejected by the merit test, one more
   QP is solved with the constraint data of the trial point,
   ``Jc d = Jc p - c(x + p)`` and ``Jg d <= Jg p - g(x + p)`` (Jacobians at
   ``x``: no new Jacobian), and the corrected full step ``d`` is tried against
   the same Armijo test with the slope ``D`` of ``p``; otherwise the
   backtracking along ``p`` continues. Accepted corrections are counted
   [EQ-OPT-SQP-003].
5. **Termination.** CONVERGENCE IS DECIDED ONLY ON THE KKT residual of the
   returned ``(x, lambda, nu)`` recomputed from fresh evaluations (stationarity,
   ``||c||``, ``[g]_+``, dual sign, ``|nu_i g_i|``); by default the UNSCALED maximum in
   the units of the problem, optionally the scaled one of
   :mod:`uncertis.numerics.optimize.constrained.nlp`. A small step alone never ends the
   run with success: a zero step with an unmet residual and unchanged multipliers is
   ``"stagnation"``. A failed line search resets a BFGS matrix to the identity once and
   then stops with ``"stagnation"``.

Scope and limits (no claim beyond them): the method is local; a nonconvex
problem gives a first-order (KKT) point, never a global minimizer, and no
second-order condition is checked; the convexification and the damped BFGS
matrix are not the exact Hessian; no convergence theorem is claimed for the
combination (merit function, damping, elastic mode, correction) as coded; the
penalty only increases, so an early large multiplier can slow later steps.
The returned class is :class:`SQPResult`, not ``NLPResult``, because the
fields of the latter (slacks, barrier residual and parameter, dual resets,
barrier history) have no meaning here; it carries the same KKT record
(:class:`NLPKKTResidual`), diagnostics and certificate classes. The method
solves the problem it is given and makes no statement that the solution map
is differentiable (``NLPDiagnostics.derivative_claim == "none"``).

Common pitfalls:
    - The multiplier of ``g(x) <= 0`` is ``nu >= 0`` with ``L = f + nu'g``: the
      QP multipliers are used as they are; for ``min (x - 2)^2`` with ``x <=
      1`` the result is ``nu = +2``, for ``min x^2 + y^2`` with ``x + y = 1`` it
      is ``lambda = -1``.
    - ``y`` of the BFGS update uses the new multipliers at BOTH points; a
      sign error there (``f - lambda'c``) leaves the method convergent on
      problems with linear constraints and slows or breaks it on the others.
    - ``converged`` is decided on the original KKT residual; a small QP step
      or a small merit decrease is not a convergence test.
    - An infeasible linearization is not an infeasible problem: ``min (x-2)^2``
      with ``x^2 = 1`` from ``x = 0`` has ``Jc = 0`` and an inconsistent QP at
      the start, and the elastic step recovers.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-OPT-SQP-001], [EQ-OPT-SQP-002], [EQ-OPT-SQP-003], [EQ-OPT-NLP-001],
    [EQ-OPT-NLP-004], [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006]. Sequential
    quadratic programming, Powell's damped BFGS update (Powell 1978), the l1
    merit function (Han 1977), and the elastic subproblem are classical, and so is
    the second-order correction against the Maratos effect (the effect is named
    after Maratos 1978; the origin of the correction is not claimed here);
    none was read for this work (the
    chapter on sequential quadratic programming of [REF-NOCEDAL-WRIGHT-2006]
    is the general reference, not read).

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import infinity_norm as _norm_inf
from uncertis.numerics.linalg.dense import Matrix, Vector, symmetric_eigen
from uncertis.numerics.optimize._objective_unit import (
    STALL_NOTE,
    UNIT_ONE,
    ObjectiveUnit,
    objective_size,
)
from uncertis.numerics.optimize.constrained.interior_point import (
    _active_diagnostics,
    _evaluate_all,
    _evaluate_values,
    _linear_certificate,
    _matvec,
    _norm1,
    _State,
    _violation_evidence,
)
from uncertis.numerics.optimize.constrained.nlp import (
    BudgetExhaustedError,
    CountedProblem,
    EvaluationCounts,
    InfeasibilityCertificate,
    NLPDiagnostics,
    NLPEvaluationError,
    NLPKKTResidual,
    NonlinearProblem,
    _constraint_scales,
    _kkt_from_data,
    _kkt_in_callers_unit,
    check_problem_derivatives,
)
from uncertis.numerics.optimize.convex.inequality_qp import (
    ConvexQPResult,
    solve_convex_qp,
)
from uncertis.numerics.optimize.results import OptimizationResult

__all__ = ["SQPRecord", "SQPResult", "minimize_sqp"]

_EPS = 2.0**-52
_ARMIJO = 1e-4
# Down to the rounding of x: a start very close to the minimiser of a small
# objective needs a first step of that size.
_MIN_STEP = 2.0**-53
_MAX_TRIALS = 54
_PSD_FLOOR = 1e-9
_QP_FAILED = ("max_iterations", "stagnation", "breakdown", "unsupported")


@_equation("EQ-OPT-SQP-001")
def _qp_not_finite(result: ConvexQPResult) -> bool:
    """Return whether a subproblem failed because its solution overflowed.

    References:
        [EQ-OPT-SQP-001]. No equation is evaluated.

    """
    return result.status == "breakdown" and result.stop_reason == "solution_not_finite"


@dataclass(frozen=True, slots=True)
class SQPRecord:
    """One iteration of the SQP method (accepted or not).

    Attributes:
        iteration: Iteration index (1 is the first step).
        objective: ``f`` at the start of the iteration.
        infeasibility: ``theta = ||c||_1 + ||[g]_+||_1`` there (unscaled, bound
            rows included).
        kkt_residual: The KKT measure that decides convergence at the start
            of the iteration (see ``kkt_residual`` of :func:`minimize_sqp`).
        penalty: The merit penalty ``rho`` in force after the iteration's
            update.
        merit: ``phi = f + rho theta`` at the start, with that ``rho``.
        merit_slope: The slope model ``D`` of the step (``nan`` without a
            step).
        merit_trial: ``phi`` at the accepted point (``nan`` if none).
        qp_status: Status of the subproblem (``"converged"``, or the status of
            the failed QP; for an elastic iteration the status of the elastic
            QP).
        qp_iterations: Active-set iterations of this iteration's QPs.
        elastic: Whether the elastic subproblem was used.
        elastic_penalty: ``rho_e`` of the elastic QP (``nan`` if not used).
        hessian_shift: Convexification shift ``tau`` added to an exact Hessian
            that is not positive semidefinite (zero for BFGS and for a
            positive semidefinite exact Hessian; a shift that only recovers
            a failed subproblem is ``qp_shift``).
        qp_shift: Regularization shift added after a subproblem failed
            (unbounded or refused) with the matrix as it was; zero otherwise.
            Not a convexification and not the exact Hessian.
        damped: Whether the BFGS update after this iteration used damping.
        step_norm: ``||p||_inf`` of the QP step.
        step_length: Accepted step length ``alpha`` (``1`` for a corrected
            step, ``0`` if the iteration was rejected).
        trials: Trial points evaluated (including the corrected one).
        second_order: Whether a second-order correction was accepted.
        accepted: Whether a step (or a multiplier-only update) was accepted.

    References:
        [EQ-OPT-SQP-003].

    """

    iteration: int
    objective: float
    infeasibility: float
    kkt_residual: float
    penalty: float
    merit: float
    merit_slope: float
    merit_trial: float
    qp_status: str
    qp_iterations: int
    elastic: bool
    elastic_penalty: float
    hessian_shift: float
    damped: bool
    step_norm: float
    step_length: float
    trials: int
    second_order: bool
    accepted: bool
    qp_shift: float = 0.0


@dataclass(frozen=True, slots=True)
class SQPResult(OptimizationResult):
    """Outcome of :func:`minimize_sqp`.

    Extends :class:`OptimizationResult`: ``x``, ``value`` (``f(x)``),
    ``gradient_norm`` (the Euclidean norm of the UNSCALED stationarity vector;
    the maximum norm is ``kkt.stationarity``), ``iterations`` (accepted steps),
    ``evaluations`` (all callback evaluations), ``converged`` (true only when
    ``status == "converged"``) and ``message``. A result for a start that
    could not be used holds ``nan`` in ``value`` and ``gradient_norm`` (compare
    two of them by ``repr``).

    Args:
        status: ``"converged"``, ``"max_iterations"``, ``"budget_exhausted"``,
            ``"stagnation"``, ``"breakdown"`` (a subproblem could not be
            solved even after a Hessian shift), ``"nonfinite"`` (also a step
            whose subproblem solution is not representable in double
            precision),
            ``"invalid_structure"``, ``"unsupported"``,
            ``"infeasible_certified"`` (only an exactly verified Farkas
            vector of linear constraints) or ``"suspected_infeasible"``.
        stop_reason: Short label (``"kkt"``, ``"max_iterations"``,
            ``"budget"``, ``"stagnation"``, ``"breakdown"``, ``"nonfinite"``,
            ``"structure"``, ``"unsupported"``, ``"certificate"``,
            ``"suspected_infeasible"``); ``message`` carries the sentence.
        equality_multipliers: ``lambda`` (``L = f + lambda'c + nu'g``).
        inequality_multipliers: ``nu >= 0`` of the user rows.
        lower_multipliers: ``nu_lo`` (length ``n``, zero without a bound).
        upper_multipliers: ``nu_up`` (length ``n``).
        kkt: Unscaled and scaled original KKT residuals at ``x`` (``None`` for
            an unusable start).
        counts: Evaluation counts.
        accepted_steps: Steps accepted (multiplier-only updates included).
        rejected_steps: Trial points rejected (domain failure or merit test).
        history: One :class:`SQPRecord` per iteration.
        qp_solves: Subproblems solved (corrections and retries included).
        qp_iterations: Their active-set iterations in total.
        qp_statuses: ``(status, count)`` pairs over all subproblems.
        elastic_iterations: Iterations that used the elastic subproblem.
        elastic_phases: ``(first, last)`` iteration of every run of elastic
            iterations.
        second_order_tried: Second-order corrections attempted.
        second_order_accepted: Second-order corrections accepted.
        hessian_kind: ``"damped_bfgs"`` or ``"exact"``.
        hessian_shifts: ``(iteration, tau)`` of every convexification shift.
        max_hessian_shift: Largest shift (zero if none).
        bfgs_updates: BFGS updates applied.
        bfgs_damped: Updates that used Powell damping.
        bfgs_skipped: Updates skipped (nonpositive curvature of ``B``).
        bfgs_resets: Resets of ``B`` to the identity after a failed line
            search.
        bfgs_guard_resets: Resets of ``B`` to the identity because the updated
            matrix failed the positive-definiteness check.
        qp_regularization_shifts: ``(iteration, tau)`` of every shift that
            recovered a failed subproblem (also in BFGS runs and for a
            positive semidefinite exact Hessian); distinct from
            ``hessian_shifts``.
        last_hessian: The matrix of the last subproblem (``B``, or the exact
            Hessian plus its shift; ``()`` if none was formed).
        penalty_history: ``(iteration, rho)`` at the start and at each increase.
        final_penalty: ``rho`` at the end.
        diagnostics: Degeneracy diagnostics (:class:`NLPDiagnostics`; the
            shifts are the Hessian shifts, the dual shift is zero).
        certificate: Exact Farkas vector or compensated evidence, or ``None``.
        infeasibility: ``max`` of the scaled violations at ``x``.
        equality_scales: Row scales of the equality rows used by ``kkt``.
        inequality_scales: Row scales of the stacked inequality rows.
        method: ``"sqp"``.
        objective_scale: Factor by which the run multiplied the objective: one,
            or the power of two chosen at the start when the objective is
            small and the problem states no scale [EQ-OPT-UNIT-001]. The
            residual that decides convergence is that of the multiplied
            problem; every other field is in the unit of the problem.

    References:
        [EQ-OPT-SQP-001], [EQ-OPT-NLP-001].

    """

    status: str
    stop_reason: str
    equality_multipliers: Vector
    inequality_multipliers: Vector
    lower_multipliers: Vector
    upper_multipliers: Vector
    kkt: NLPKKTResidual | None
    counts: EvaluationCounts
    accepted_steps: int
    rejected_steps: int
    history: tuple[SQPRecord, ...] = field(default_factory=tuple)
    qp_solves: int = 0
    qp_iterations: int = 0
    qp_statuses: tuple[tuple[str, int], ...] = ()
    elastic_iterations: int = 0
    elastic_phases: tuple[tuple[int, int], ...] = ()
    second_order_tried: int = 0
    second_order_accepted: int = 0
    hessian_kind: str = "damped_bfgs"
    hessian_shifts: tuple[tuple[int, float], ...] = ()
    max_hessian_shift: float = 0.0
    bfgs_updates: int = 0
    bfgs_damped: int = 0
    bfgs_skipped: int = 0
    bfgs_resets: int = 0
    bfgs_guard_resets: int = 0
    qp_regularization_shifts: tuple[tuple[int, float], ...] = ()
    last_hessian: Matrix = ()
    penalty_history: tuple[tuple[int, float], ...] = ()
    final_penalty: float = math.nan
    diagnostics: NLPDiagnostics | None = None
    certificate: InfeasibilityCertificate | None = None
    infeasibility: float = math.nan
    equality_scales: Vector = ()
    inequality_scales: Vector = ()
    method: str = "sqp"
    objective_scale: float = 1.0


_STOP_LABELS = {
    "converged": "kkt",
    "max_iterations": "max_iterations",
    "budget_exhausted": "budget",
    "stagnation": "stagnation",
    "breakdown": "breakdown",
    "nonfinite": "nonfinite",
    "invalid_structure": "structure",
    "unsupported": "unsupported",
    "infeasible_certified": "certificate",
    "suspected_infeasible": "suspected_infeasible",
}


class _QPLog:
    """Counters of the subproblems solved.

    References:
        [EQ-OPT-SQP-001]. No equation is evaluated.

    """

    @_equation("EQ-OPT-SQP-001")
    def __init__(self) -> None:
        """Start with no subproblem.

        References:
            [EQ-OPT-SQP-001]. No equation is evaluated.

        """
        self.solves = 0
        self.iterations = 0
        self.statuses: dict[str, int] = {}

    @_equation("EQ-OPT-SQP-001")
    def add(self, result: ConvexQPResult) -> ConvexQPResult:
        """Record one QP outcome and return it.

        References:
            [EQ-OPT-SQP-001]. No equation is evaluated.

        """
        self.solves += 1
        self.iterations += result.iterations + result.phase_one_iterations
        self.statuses[result.status] = self.statuses.get(result.status, 0) + 1
        return result

    @_equation("EQ-OPT-SQP-001")
    def table(self) -> tuple[tuple[str, int], ...]:
        """Return the sorted ``(status, count)`` pairs.

        References:
            [EQ-OPT-SQP-001]. No equation is evaluated.

        """
        return tuple(sorted(self.statuses.items()))


@dataclass(frozen=True, slots=True)
class _Step:
    """A subproblem solution: the step and the multipliers of its rows.

    References:
        [EQ-OPT-SQP-001]. No equation is evaluated.

    """

    p: Vector
    lam: Vector
    nu: Vector
    status: str
    elastic: bool
    elastic_penalty: float
    iterations: int


@dataclass(frozen=True, slots=True)
class _Head:
    """The data of one iteration that every record of it shares.

    References:
        [EQ-OPT-SQP-003]. No equation is evaluated.

    """

    iteration: int
    objective: float
    infeasibility: float
    kkt_residual: float
    penalty: float
    merit: float
    merit_slope: float
    qp_status: str
    qp_iterations: int
    elastic: bool
    elastic_penalty: float
    hessian_shift: float
    step_norm: float
    qp_shift: float

    @_equation("EQ-OPT-SQP-003")
    def record(
        self,
        step_length: float,
        trials: int,
        merit_trial: float,
        second_order: bool,
        damped: bool,
        accepted: bool,
    ) -> SQPRecord:
        """Return the :class:`SQPRecord` of the outcome of the iteration.

        References:
            [EQ-OPT-SQP-003]. No equation is evaluated.

        """
        return SQPRecord(
            self.iteration,
            self.objective,
            self.infeasibility,
            self.kkt_residual,
            self.penalty,
            self.merit,
            self.merit_slope,
            merit_trial,
            self.qp_status,
            self.qp_iterations,
            self.elastic,
            self.elastic_penalty,
            self.hessian_shift,
            damped,
            self.step_norm,
            step_length,
            trials,
            second_order,
            accepted,
            self.qp_shift,
        )


@_equation("EQ-OPT-SQP-003")
def _blend(lam: Vector, nu: Vector, step: _Step, alpha: float) -> tuple[Vector, Vector]:
    """Return ``(1 - a) (lambda, nu) + a (lambda_qp, nu_qp)``.

    References:
        [EQ-OPT-SQP-003]. No named equation is evaluated.

    """
    return (
        tuple(a + alpha * (b - a) for a, b in zip(lam, step.lam, strict=True)),
        tuple(a + alpha * (b - a) for a, b in zip(nu, step.nu, strict=True)),
    )


@_equation("EQ-OPT-SQP-003")
def _violation(c: Sequence[float], g: Sequence[float]) -> float:
    """Return ``||c||_1 + ||[g]_+||_1``.

    References:
        [EQ-OPT-SQP-003]. No named equation is evaluated.

    """
    return _norm1(c) + _norm1([max(v, 0.0) for v in g])


@_equation("EQ-OPT-SQP-002")
def _identity(n: int, scale: float = 1.0) -> Matrix:
    """Return ``scale * I``.

    References:
        [EQ-OPT-SQP-002]. No named equation is evaluated.

    """
    return tuple(tuple(scale if i == j else 0.0 for j in range(n)) for i in range(n))


@_equation("EQ-OPT-SQP-002")
def _shifted(h: Matrix, tau: float) -> Matrix:
    """Return ``H + tau I``.

    References:
        [EQ-OPT-SQP-002]. No named equation is evaluated.

    """
    return tuple(
        tuple(v + (tau if i == j else 0.0) for j, v in enumerate(row))
        for i, row in enumerate(h)
    )


@_equation("EQ-OPT-SQP-002")
def _convexify(w: Matrix) -> tuple[Matrix, float]:
    """Return a positive semidefinite matrix ``W + tau I`` and its shift.

    The matrix is symmetrised first. If its smallest eigenvalue is at least
    ``-1e-9 max(1, ||W||_max)`` no shift is applied (the QP solver accepts
    this); otherwise ``tau = -lambda_min + 1e-3 max(1, ||W||_max)``, so that the
    smallest eigenvalue of the result is positive. The shift is returned: the
    result is NOT the exact Hessian.

    References:
        [EQ-OPT-SQP-002]. No named equation is evaluated.

    """
    n = len(w)
    sym = tuple(tuple(0.5 * (w[i][j] + w[j][i]) for j in range(n)) for i in range(n))
    size = max(1.0, max((abs(v) for row in sym for v in row), default=0.0))
    low = symmetric_eigen(sym)[0][0]
    if low >= -_PSD_FLOOR * size:
        return sym, 0.0
    tau = -low + 1e-3 * size
    return _shifted(sym, tau), tau


@_equation("EQ-OPT-SQP-002")
def _is_positive_definite(b: Matrix) -> bool:
    """Return whether ``lambda_min(B) > 1e-10 lambda_max(B) > 0`` (finite).

    References:
        [EQ-OPT-SQP-002]. No named equation is evaluated.

    """
    if not all(math.isfinite(v) for row in b for v in row):
        return False
    try:
        values = symmetric_eigen(b)[0]
    except ValueError:
        return False
    return values[-1] > 0.0 and values[0] > 1e-10 * values[-1]


@_equation("EQ-OPT-SQP-002")
def _bfgs_update(b: Matrix, s: Vector, y: Vector) -> tuple[Matrix, bool, bool]:
    """Return ``(B_new, damped, skipped)`` of the damped BFGS update.

    ``r = theta y + (1 - theta) B s`` with ``theta = 1`` if ``s'y >= 0.2 s'Bs``
    and ``0.8 s'Bs / (s'Bs - s'y)`` otherwise, then ``B_new = B - Bs s'B /
    s'Bs + r r' / s'r``. ``s'r >= 0.2 s'Bs`` in both cases, so ``B_new`` is
    positive definite when ``B`` is. The update is skipped (``B`` returned) when
    ``s'Bs`` or ``s'r`` is not positive and finite.

    References:
        [EQ-OPT-SQP-002]. Powell (1978), classical, not read.

    """
    n = len(s)
    bs = tuple(_dot(row, s) for row in b)
    sbs = _dot(s, bs)
    sy = _dot(s, y)
    if not (math.isfinite(sbs) and math.isfinite(sy)) or sbs <= 0.0:
        return b, False, True
    theta = 1.0
    if sy < 0.2 * sbs:
        theta = 0.8 * sbs / (sbs - sy)
    r = tuple(theta * yi + (1.0 - theta) * bi for yi, bi in zip(y, bs, strict=True))
    sr = _dot(s, r)
    if not (math.isfinite(sr) and sr > 0.0):
        return b, False, True
    new = tuple(
        tuple(b[i][j] - bs[i] * bs[j] / sbs + r[i] * r[j] / sr for j in range(n))
        for i in range(n)
    )
    return new, theta < 1.0, False


@_equation("EQ-OPT-SQP-002")
def _first_scale(s: Vector, y: Vector) -> float:
    """Return the scale ``r's / s's`` of ``B = I`` for the first update.

    ``r`` is the damped difference against ``B = I`` (``theta`` as in
    :func:`_bfgs_update`). Returns ``1`` when the value is not positive and
    finite.

    References:
        [EQ-OPT-SQP-002]. Classical initial scaling, not read.

    """
    ss = _dot(s, s)
    sy = _dot(s, y)
    if ss <= 0.0:
        return 1.0
    theta = 1.0
    if sy < 0.2 * ss:
        theta = 0.8 * ss / (ss - sy)
    value = (theta * sy + (1.0 - theta) * ss) / ss
    return value if math.isfinite(value) and value > 0.0 else 1.0


@_equation("EQ-OPT-SQP-002")
def _gradient_difference(
    old: _State, new: _State, lam: Vector, nu: Vector, n: int
) -> Vector:
    """Return ``grad_x L(new) - grad_x L(old)`` at the same multipliers.

    ``L = f + lambda'c + nu'g`` over the stacked inequality rows (bound rows
    have constant Jacobians and cancel).

    References:
        [EQ-OPT-SQP-002]. No named equation is evaluated.

    """
    return tuple(
        math.fsum(
            [new.grad[j] - old.grad[j]]
            + [lam[i] * (new.jc[i][j] - old.jc[i][j]) for i in range(len(lam))]
            + [nu[i] * (new.jg[i][j] - old.jg[i][j]) for i in range(len(nu))]
        )
        for j in range(n)
    )


@_equation("EQ-OPT-SQP-001")
def _solve_plain(
    log: _QPLog,
    h: Matrix,
    grad: Vector,
    jc: Matrix,
    rhs_c: Vector,
    jg: Matrix,
    rhs_g: Vector,
    tolerance: float,
) -> ConvexQPResult:
    """Solve ``min grad'p + 1/2 p'Hp`` with ``Jc p = rhs_c`` and ``Jg p <= rhs_g``.

    References:
        [EQ-OPT-SQP-001]. No named equation is evaluated.

    """
    return log.add(
        solve_convex_qp(
            h,
            grad,
            jc if jc else None,
            rhs_c if jc else None,
            jg if jg else None,
            rhs_g if jg else None,
            tolerance=tolerance,
            psd_tolerance=1e-8,
        )
    )


@_equation("EQ-OPT-SQP-001")
def _solve_elastic(
    log: _QPLog,
    h: Matrix,
    grad: Vector,
    jc: Matrix,
    c: Vector,
    jg: Matrix,
    g: Vector,
    penalty: float,
    tolerance: float,
) -> ConvexQPResult:
    """Solve the elastic subproblem with penalty ``penalty``.

    Variables ``(p, u, v, w)``: ``min grad'p + 1/2 p'Hp + penalty (sum u + sum v
    + sum w)`` with ``Jc p - u + v = -c``, ``Jg p - w <= -g`` and ``u, v, w >=
    0``. The start ``p = 0``, ``u = [c]_+``, ``v = [-c]_+``, ``w = [g]_+`` is
    feasible, so the problem is always feasible. It is bounded below when ``H`` is
    positive definite; for a singular ``H`` a direction ``d`` with ``H d = 0``,
    ``Jc d = 0``, ``Jg d <= 0`` and ``grad'd < 0`` makes it unbounded (the caller
    retries with a shift).

    References:
        [EQ-OPT-SQP-001]. No named equation is evaluated.

    """
    n, m, p = len(grad), len(c), len(g)
    k = 2 * m + p
    size = n + k
    big = tuple(
        tuple(h[i][j] if i < n and j < n else 0.0 for j in range(size))
        for i in range(size)
    )
    linear = (*grad, *((penalty,) * k))
    eq_rows = tuple(
        (
            *jc[i],
            *(-1.0 if t == i else 0.0 for t in range(m)),
            *(1.0 if t == i else 0.0 for t in range(m)),
            *((0.0,) * p),
        )
        for i in range(m)
    )
    in_rows = tuple(
        (*jg[i], *((0.0,) * (2 * m)), *(-1.0 if t == i else 0.0 for t in range(p)))
        for i in range(p)
    ) + tuple(
        (*((0.0,) * n), *(-1.0 if t == j else 0.0 for t in range(k))) for j in range(k)
    )
    in_rhs = (*(-v for v in g), *((0.0,) * k))
    start = (
        *((0.0,) * n),
        *(max(v, 0.0) for v in c),
        *(max(-v, 0.0) for v in c),
        *(max(v, 0.0) for v in g),
    )
    return log.add(
        solve_convex_qp(
            big,
            linear,
            eq_rows if eq_rows else None,
            tuple(-v for v in c) if eq_rows else None,
            in_rows,
            in_rhs,
            x0=start,
            tolerance=tolerance,
            psd_tolerance=1e-8,
        )
    )


@_equation("EQ-OPT-UNIT-001")
def _record_in_callers_unit(record: SQPRecord, unit: ObjectiveUnit) -> SQPRecord:
    """Return a record of a run in ``unit`` in the unit of the problem.

    ``kkt_residual`` stays as measured, because it decided convergence.

    References:
        [EQ-OPT-UNIT-001].

    """
    if unit is UNIT_ONE:
        return record
    return replace(
        record,
        objective=unit.physical(record.objective),
        penalty=unit.physical(record.penalty),
        merit=unit.physical(record.merit),
        merit_slope=unit.physical(record.merit_slope),
        merit_trial=unit.physical(record.merit_trial),
        elastic_penalty=unit.physical(record.elastic_penalty),
        hessian_shift=unit.physical(record.hessian_shift),
        qp_shift=unit.physical(record.qp_shift),
    )


@_equation("EQ-OPT-SQP-001")
def _empty_result(
    problem: NonlinearProblem,
    counted: CountedProblem,
    x: Vector,
    status: str,
    reason: str,
    kind: str,
) -> SQPResult:
    """Return a result for a start that could not be used.

    References:
        [EQ-OPT-SQP-001]. No equation is evaluated.

    """
    n = problem.dimension
    return SQPResult(
        x=x,
        value=math.nan,
        gradient_norm=math.nan,
        iterations=0,
        evaluations=counted.counts.total,
        converged=False,
        message=reason,
        status=status,
        stop_reason=_STOP_LABELS[status],
        equality_multipliers=(0.0,) * counted.m,
        inequality_multipliers=(0.0,) * counted.p_user,
        lower_multipliers=(0.0,) * n,
        upper_multipliers=(0.0,) * n,
        kkt=None,
        counts=counted.counts,
        accepted_steps=0,
        rejected_steps=0,
        hessian_kind=kind,
    )


@_equation("EQ-OPT-SQP-001")
@_equation("EQ-OPT-SQP-002")
@_equation("EQ-OPT-SQP-003")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Sections 18.1 and 18.4, Algorithms 18.1, 18.3",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the local quadratic subproblem and a line-search SQP method. The "
        "library chooses its own merit and safeguards."
    ),
)
@_scientific_method(
    "uncertis.minimize_sqp", operation="numerics.optimize.nlp_minimization"
)
def minimize_sqp(  # noqa: C901 - one auditable loop
    problem: NonlinearProblem,
    x0: Sequence[float],
    *,
    equality_multipliers0: Sequence[float] | None = None,
    inequality_multipliers0: Sequence[float] | None = None,
    hessian: Literal["bfgs", "exact"] = "bfgs",
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    kkt_residual: Literal["unscaled", "scaled"] = "unscaled",
    second_order_correction: bool = True,
    initial_penalty: float = 1.0,
    elastic_penalty: float = 10.0,
    qp_tolerance: float = 1e-10,
    check_derivatives: bool = False,
    activity_tolerance: float = 1e-3,
    licq_tolerance: float = 1e-3,
) -> SQPResult:
    """Minimize a :class:`NonlinearProblem` by sequential quadratic programming.

    See the module text for the iteration. The returned multipliers follow
    ``L = f + lambda'c + nu'g`` with ``nu >= 0``, in the units of the problem.

    Args:
        problem: The problem. ``hessian="exact"`` needs every Hessian callback
            (otherwise the status is ``"unsupported"``; an approximation is
            never substituted for a missing exact Hessian).
        x0: Start (may violate the constraints and the bounds; must be inside
            the domain of the objective and the constraints).
        equality_multipliers0: Initial ``lambda`` (default zeros).
        inequality_multipliers0: Initial ``nu`` of the user rows (default
            zeros; must be nonnegative).
        hessian: ``"bfgs"`` (damped BFGS of the Lagrangian) or ``"exact"``
            (exact Lagrangian Hessian, convexified by a recorded shift).
        tolerance: Bound on the KKT measure.
        max_iterations: Maximum number of iterations (accepted or not).
        kkt_residual: ``"unscaled"`` (the maximum of the five unscaled
            components in the units of the problem) or ``"scaled"`` (the
            scaled measure ``NLPKKTResidual.max_scaled``).
        second_order_correction: Try one correction when the full step is
            rejected by the merit test.
        initial_penalty: Initial merit penalty ``rho`` (positive).
        elastic_penalty: Lower bound of the penalty of the elastic subproblem
            (positive); the penalty used is at least the current ``rho``.
        qp_tolerance: Tolerance passed to the subproblem solver.
        check_derivatives: Compare the callbacks with central differences at
            ``x0`` first and return ``"invalid_structure"`` on a mismatch.
        activity_tolerance: Threshold of the active-set classification of the
            diagnostics (scaled units).
        licq_tolerance: Smallest singular value of the start-normalised active
            Jacobian that still counts as full rank in the diagnostics.

    Returns:
        An :class:`SQPResult` with the last valid iterate (never an iterate
        from a rejected trial).

    Raises:
        ValueError: On an invalid argument or a wrong callback shape.
        TypeError: If ``max_iterations`` is not an integer.

    Equation:
        [EQ-OPT-SQP-001], [EQ-OPT-SQP-002], [EQ-OPT-SQP-003].

    References:
        [EQ-OPT-SQP-001], [EQ-OPT-SQP-002], [EQ-OPT-SQP-003],
        [REF-NOCEDAL-WRIGHT-2006].

    """
    if hessian not in ("bfgs", "exact"):
        raise ValueError("hessian must be 'bfgs' or 'exact'")
    if kkt_residual not in ("unscaled", "scaled"):
        raise ValueError("kkt_residual must be 'unscaled' or 'scaled'")
    for name, value in (
        ("tolerance", tolerance),
        ("initial_penalty", initial_penalty),
        ("elastic_penalty", elastic_penalty),
        ("qp_tolerance", qp_tolerance),
        ("activity_tolerance", activity_tolerance),
        ("licq_tolerance", licq_tolerance),
    ):
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be positive and finite")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    n = problem.dimension
    start = tuple(float(v) for v in x0)
    if len(start) != n or not all(math.isfinite(v) for v in start):
        raise ValueError("x0 must be finite with length dimension")
    counted = CountedProblem(problem)
    m, p_user, p = counted.m, counted.p_user, counted.p
    kind = "exact" if hessian == "exact" else "damped_bfgs"
    if hessian == "exact" and not problem.has_exact_hessian:
        return _empty_result(
            problem,
            counted,
            start,
            "unsupported",
            "exact Hessian callbacks missing (no approximation is substituted)",
            kind,
        )
    lam = (
        (0.0,) * m
        if equality_multipliers0 is None
        else tuple(float(v) for v in equality_multipliers0)
    )
    nu_user = (
        (0.0,) * p_user
        if inequality_multipliers0 is None
        else tuple(float(v) for v in inequality_multipliers0)
    )
    if len(lam) != m or len(nu_user) != p_user:
        raise ValueError("initial multipliers must match the constraint blocks")
    if any(not math.isfinite(v) for v in lam) or any(
        not (math.isfinite(v) and v >= 0.0) for v in nu_user
    ):
        raise ValueError("initial multipliers must be finite and nu nonnegative")
    nu = (*nu_user, *((0.0,) * (p - p_user)))
    if check_derivatives:
        try:
            check = check_problem_derivatives(problem, start, lam, nu_user)
        except NLPEvaluationError as error:
            return _empty_result(problem, counted, start, "nonfinite", str(error), kind)
        if not check.ok:
            return _empty_result(
                problem,
                counted,
                start,
                "invalid_structure",
                "derivative check failed",
                kind,
            )
    try:
        state = _evaluate_all(counted, start)
    except NLPEvaluationError as error:
        return _empty_result(
            problem,
            counted,
            start,
            "nonfinite",
            f"start is not evaluable: {error}",
            kind,
        )
    except BudgetExhaustedError:
        return _empty_result(
            problem,
            counted,
            start,
            "budget_exhausted",
            "budget exhausted at the start",
            kind,
        )

    te, ti = _constraint_scales(problem)
    raw_norms = [
        *(_norm_inf(r) for r in state.jc),
        *(_norm_inf(r) for r in state.jg),
    ]
    positive = [v for v in raw_norms if v > 0.0]
    spread = max(positive) / min(positive) if positive else 1.0
    start_norms = tuple(
        _norm_inf(tuple(t * v for v in r))
        for t, r in zip((*te, *ti), (*state.jc, *state.jg), strict=True)
    )
    labels = (
        *(f"g[{i}]" for i in range(p_user)),
        *(f"upper[{j}]" for j in counted.upper_index),
        *(f"lower[{j}]" for j in counted.lower_index),
    )
    omega = problem.objective_scale
    # A small objective is measured in a power of two; a scale stated by the
    # caller is kept. A start where f and its gradient vanish says nothing
    # about their size, which is then measured at the first stationary point.
    size = objective_size(state.f, state.grad, start) if omega == 1.0 else 1.0
    unit = ObjectiveUnit.of(size)
    counted.unit = unit
    state.f, state.grad = unit.scaled(state.f), unit.scaled_vector(state.grad)
    lam, nu = unit.scaled_vector(lam), unit.scaled_vector(nu)
    variable_scale = tuple(problem.variable_scale or (1.0,) * n)

    def kkt_of(st: _State, lam_v: Vector, nu_v: Vector) -> NLPKKTResidual:
        """Return the original KKT residual of the iterate (fresh data).

        References:
            [EQ-OPT-NLP-001]. No named equation is evaluated.

        """
        return _kkt_from_data(
            n=n,
            gradient=st.grad,
            equality=st.c,
            equality_jacobian=st.jc,
            equality_multipliers=lam_v,
            inequality=st.g,
            inequality_jacobian=st.jg,
            inequality_multipliers=nu_v,
            equality_scale=te,
            inequality_scale=ti,
            variable_scale=variable_scale,
            objective_scale=omega,
        )

    def measure_of(kkt: NLPKKTResidual) -> float:
        """Return the KKT measure that decides convergence.

        References:
            [EQ-OPT-NLP-001]. No named equation is evaluated.

        """
        return kkt.max_unscaled if kkt_residual == "unscaled" else kkt.max_scaled

    log = _QPLog()
    history: list[SQPRecord] = []
    accepted = rejected = 0
    rho = float(initial_penalty)
    penalty_history: list[tuple[int, float]] = [(0, rho)]
    b_mat: Matrix = _identity(n)
    first_update = True
    bfgs_updates = bfgs_damped = bfgs_skipped = bfgs_resets = 0
    shifts: list[tuple[int, float]] = []
    qp_shifts: list[tuple[int, float]] = []
    guard_resets = 0
    elastic_runs: list[list[int]] = []
    elastic_count = 0
    soc_tried = soc_accepted = 0
    reset_pending = False
    last_h: Matrix = ()
    status = "max_iterations"
    reason = "iteration limit reached"
    last_elastic = False
    iteration = 0
    try:
        while True:
            kkt = kkt_of(state, lam, nu)
            measure = measure_of(kkt)
            if measure <= tolerance and size == 0.0:
                size = objective_size(state.f, state.grad, state.x)
                unit = ObjectiveUnit.of(size)
                if unit is not UNIT_ONE:
                    counted.unit = unit
                    state.f = unit.scaled(state.f)
                    state.grad = unit.scaled_vector(state.grad)
                    lam, nu = unit.scaled_vector(lam), unit.scaled_vector(nu)
                    b_mat = _identity(n)
                    first_update = True
                    continue
            if measure <= tolerance:
                status, reason = (
                    "converged",
                    "KKT residual within tolerance (first-order conditions "
                    "only; no second-order condition is checked)",
                )
                break
            if not math.isfinite(measure):
                status, reason = "nonfinite", "the KKT residual is not finite"
                break
            if iteration >= max_iterations:
                break
            iteration += 1
            theta0 = _violation(state.c, state.g)

            # 1. The matrix of the subproblem.
            shift = 0.0
            if hessian == "exact":
                try:
                    w_raw = counted.lagrangian_hessian(state.x, lam, nu[:p_user])
                except NLPEvaluationError as error:
                    status, reason = "nonfinite", f"Hessian not evaluable: {error}"
                    break
                size = max(1.0, max(abs(v) for r in w_raw for v in r))
                asym = max(
                    abs(w_raw[i][j] - w_raw[j][i]) for i in range(n) for j in range(n)
                )
                if asym > 1e-8 * size:
                    status, reason = "invalid_structure", "Hessian is not symmetric"
                    break
                h_mat, shift = _convexify(w_raw)
            else:
                h_mat = b_mat

            # 2. The subproblem (plain, then retried with a shift, then elastic).
            step: _Step | None = None
            qp_overflow = False
            qp_status = "converged"
            qp_before = log.iterations
            tau_extra = 0.0
            hsize = max(1.0, max(abs(v) for r in h_mat for v in r))
            for attempt in range(4):
                tau_extra = (
                    0.0 if attempt == 0 else 1e-4 * 100.0 ** (attempt - 1) * hsize
                )
                h_try = h_mat if attempt == 0 else _shifted(h_mat, tau_extra)
                qp = _solve_plain(
                    log,
                    h_try,
                    state.grad,
                    state.jc,
                    tuple(-v for v in state.c),
                    state.jg,
                    tuple(-v for v in state.g),
                    qp_tolerance,
                )
                qp_status = qp.status
                if qp.status == "converged" and qp.x is not None:
                    assert qp.equality_multipliers is not None
                    assert qp.inequality_multipliers is not None
                    step = _Step(
                        qp.x,
                        qp.equality_multipliers,
                        qp.inequality_multipliers,
                        "converged",
                        False,
                        math.nan,
                        qp.iterations + qp.phase_one_iterations,
                    )
                    h_mat = h_try
                    break
                if _qp_not_finite(qp):
                    qp_overflow = True
                    break
                if qp.status in ("infeasible_certified", "suspected_infeasible"):
                    break
                if qp.status not in _QP_FAILED and qp.status != "unbounded_certified":
                    break
            elastic = False
            rho_e = math.nan
            if step is None and qp_status in (
                "infeasible_certified",
                "suspected_infeasible",
            ):
                elastic = True
                rho_e = max(rho, elastic_penalty)
                tau_extra = 0.0
                for attempt in range(4):
                    # A singular Hessian can leave the elastic QP unbounded
                    # (a descent direction with B d = 0, Jc d = 0, Jg d <= 0):
                    # retry with a recorded regularization shift.
                    tau_extra = (
                        0.0 if attempt == 0 else 1e-4 * 100.0 ** (attempt - 1) * hsize
                    )
                    h_el = h_mat if attempt == 0 else _shifted(h_mat, tau_extra)
                    eq = _solve_elastic(
                        log,
                        h_el,
                        state.grad,
                        state.jc,
                        state.c,
                        state.jg,
                        state.g,
                        rho_e,
                        qp_tolerance,
                    )
                    qp_status = eq.status
                    if eq.status == "converged" and eq.x is not None:
                        assert eq.equality_multipliers is not None
                        assert eq.inequality_multipliers is not None
                        step = _Step(
                            eq.x[:n],
                            eq.equality_multipliers,
                            eq.inequality_multipliers[:p],
                            "converged",
                            True,
                            rho_e,
                            eq.iterations + eq.phase_one_iterations,
                        )
                        h_mat = h_el
                        break
                    if _qp_not_finite(eq):
                        qp_overflow = True
                        break
                    if eq.status not in (*_QP_FAILED, "unbounded_certified"):
                        break
            if shift > 0.0:
                shifts.append((iteration, shift))
            if tau_extra > 0.0:
                qp_shifts.append((iteration, tau_extra))
            last_h = h_mat
            qp_iters = log.iterations - qp_before
            if step is None:
                history.append(
                    SQPRecord(
                        iteration,
                        state.f,
                        theta0,
                        measure,
                        rho,
                        state.f + rho * theta0,
                        math.nan,
                        math.nan,
                        qp_status,
                        qp_iters,
                        elastic,
                        rho_e,
                        shift,
                        False,
                        math.nan,
                        0.0,
                        0,
                        False,
                        False,
                        tau_extra,
                    )
                )
                if qp_overflow:
                    status, reason = (
                        "nonfinite",
                        "the step is not finite: the solution of the subproblem "
                        "is not representable in double precision",
                    )
                else:
                    status, reason = (
                        "breakdown",
                        f"the subproblem could not be solved (status {qp_status})",
                    )
                break
            if elastic:
                elastic_count += 1
                if elastic_runs and elastic_runs[-1][1] == iteration - 1:
                    elastic_runs[-1][1] = iteration
                else:
                    elastic_runs.append([iteration, iteration])
            last_elastic = elastic

            # 3. The merit model and the penalty.
            p_vec = step.p
            gp = _dot(state.grad, p_vec)
            hp = tuple(_dot(row, p_vec) for row in h_mat)
            pbp = _dot(p_vec, hp)
            c_lin = tuple(
                a + b for a, b in zip(state.c, _matvec(state.jc, p_vec), strict=True)
            )
            g_lin = tuple(
                a + b for a, b in zip(state.g, _matvec(state.jg, p_vec), strict=True)
            )
            theta_dec = theta0 - _violation(c_lin, g_lin)
            mult_top = max(_norm_inf(step.lam), _norm_inf(step.nu))
            # The multipliers of an elastic QP are bounded by its penalty (they
            # saturate at it), so the multiplier rule applies to plain steps only.
            rho_new = max(rho, rho_e if elastic else 1.1 * mult_top)
            q = gp + (0.5 * pbp if pbp > 0.0 else 0.0)
            if theta_dec > 1e-14 * max(1.0, theta0) and q > 0.9 * rho_new * theta_dec:
                rho_new = q / (0.9 * theta_dec) * (1.0 + 1e-9)
            if rho_new > rho:
                rho = rho_new
                penalty_history.append((iteration, rho))
            slope = gp - rho * theta_dec
            phi0 = state.f + rho * theta0
            p_norm = _norm_inf(p_vec)
            tiny = p_norm <= 1e-13 * (1.0 + _norm_inf(state.x))

            head = _Head(
                iteration,
                state.f,
                theta0,
                measure,
                rho,
                phi0,
                slope,
                qp_status,
                qp_iters,
                elastic,
                rho_e,
                shift,
                p_norm,
                tau_extra,
            )

            if tiny:
                # Zero step: only the multipliers move; unchanged ones are a stall.
                lam_new, nu_new = _blend(lam, nu, step, 1.0)
                change = max(
                    _norm_inf(tuple(a - b for a, b in zip(lam_new, lam, strict=True))),
                    _norm_inf(tuple(a - b for a, b in zip(nu_new, nu, strict=True))),
                )
                scale_m = max(1.0, _norm_inf(lam_new), _norm_inf(nu_new))
                if change <= 1e-14 * scale_m:
                    history.append(head.record(0.0, 0, math.nan, False, False, False))
                    status, reason = (
                        "stagnation",
                        "the step is zero and the multipliers do not change, "
                        "but the KKT residual is above the tolerance",
                    )
                    break
                history.append(head.record(1.0, 0, phi0, False, False, True))
                lam, nu = lam_new, nu_new
                accepted += 1
                continue

            # 4. Line search (with an optional second-order correction).
            accepted_state: _State | None = None
            used_soc = False
            alpha = 1.0
            alpha_eff = 1.0
            chosen: _Step = step
            trials = 0
            phi_acc = math.nan
            noise = 16.0 * _EPS * max(1.0, abs(phi0))
            # A slope within rounding of zero (|D| <= noise) is not a failure of
            # the direction: the test then is phi <= phi0 + noise.
            test_slope = min(slope, 0.0)
            if slope <= noise:
                while alpha >= _MIN_STEP and trials < _MAX_TRIALS:
                    trials += 1
                    trial_x = tuple(
                        a + alpha * b for a, b in zip(state.x, p_vec, strict=True)
                    )
                    try:
                        values = _evaluate_values(counted, trial_x)
                    except NLPEvaluationError:
                        rejected += 1
                        alpha *= 0.5
                        continue
                    phi = values[0] + rho * _violation(values[1], values[2])
                    if phi <= phi0 + _ARMIJO * alpha * test_slope + noise:
                        try:
                            accepted_state = _evaluate_all(counted, trial_x, values)
                        except NLPEvaluationError:
                            rejected += 1
                            alpha *= 0.5
                            continue
                        alpha_eff, phi_acc = alpha, phi
                        break
                    rejected += 1
                    if alpha == 1.0 and second_order_correction and not elastic:
                        # Second-order correction: constraint data of x + p.
                        soc_tried += 1
                        rhs_c = tuple(
                            a - b
                            for a, b in zip(
                                _matvec(state.jc, p_vec), values[1], strict=True
                            )
                        )
                        rhs_g = tuple(
                            a - b
                            for a, b in zip(
                                _matvec(state.jg, p_vec), values[2], strict=True
                            )
                        )
                        corr = _solve_plain(
                            log,
                            h_mat,
                            state.grad,
                            state.jc,
                            rhs_c,
                            state.jg,
                            rhs_g,
                            qp_tolerance,
                        )
                        if corr.status == "converged" and corr.x is not None:
                            assert corr.equality_multipliers is not None
                            assert corr.inequality_multipliers is not None
                            d_vec = corr.x
                            trial2 = tuple(
                                a + b for a, b in zip(state.x, d_vec, strict=True)
                            )
                            trials += 1
                            try:
                                values2 = _evaluate_values(counted, trial2)
                            except NLPEvaluationError:
                                values2 = None
                            if values2 is not None:
                                phi2 = values2[0] + rho * _violation(
                                    values2[1], values2[2]
                                )
                                if phi2 <= phi0 + _ARMIJO * test_slope + noise:
                                    try:
                                        accepted_state = _evaluate_all(
                                            counted, trial2, values2
                                        )
                                    except NLPEvaluationError:
                                        accepted_state = None
                                    if accepted_state is not None:
                                        used_soc = True
                                        soc_accepted += 1
                                        alpha_eff, phi_acc = 1.0, phi2
                                        chosen = _Step(
                                            d_vec,
                                            corr.equality_multipliers,
                                            corr.inequality_multipliers,
                                            "converged",
                                            False,
                                            math.nan,
                                            corr.iterations,
                                        )
                                        break
                                rejected += 1
                            else:
                                rejected += 1
                    alpha *= 0.5

            if accepted_state is None:
                history.append(head.record(0.0, trials, math.nan, False, False, False))
                why = (
                    "the QP step is not a descent direction of the merit function"
                    if slope > noise
                    else "the line search failed"
                )
                if hessian == "exact" or reset_pending:
                    status, reason = (
                        "stagnation",
                        why
                        + (
                            " after a reset of the Hessian approximation"
                            if reset_pending
                            else ""
                        ),
                    )
                    break
                reset_pending = True
                b_mat = _identity(n)
                first_update = True
                bfgs_resets += 1
                continue

            reset_pending = False
            lam_new, nu_new = _blend(lam, nu, chosen, alpha_eff)
            damped_used = False
            if hessian == "bfgs":
                y_vec = _gradient_difference(state, accepted_state, lam_new, nu_new, n)
                s_vec = tuple(
                    a - b for a, b in zip(accepted_state.x, state.x, strict=True)
                )
                if first_update:
                    scale0 = _first_scale(s_vec, y_vec)
                    b_mat = _identity(n, scale0)
                    first_update = False
                b_mat, damped_used, skipped = _bfgs_update(b_mat, s_vec, y_vec)
                if skipped:
                    bfgs_skipped += 1
                else:
                    bfgs_updates += 1
                    bfgs_damped += int(damped_used)
                if not _is_positive_definite(b_mat):
                    # Rounding can destroy the positive definiteness that the
                    # damping guarantees in exact arithmetic: restart.
                    b_mat = _identity(n)
                    first_update = True
                    guard_resets += 1
            history.append(
                head.record(alpha_eff, trials, phi_acc, used_soc, damped_used, True)
            )
            state = accepted_state
            lam, nu = lam_new, nu_new
            accepted += 1
    except BudgetExhaustedError:
        status, reason = "budget_exhausted", "evaluation budget exhausted"

    kkt = kkt_of(state, lam, nu)
    infeasibility = max(kkt.scaled_equality, kkt.scaled_inequality)
    violation = max(infeasibility, kkt.equality_violation, kkt.inequality_violation)
    if status == "converged" and not (measure_of(kkt) <= tolerance):
        status, reason = "stagnation", "original KKT residual not within tolerance"
    elif status == "stagnation" and violation <= tolerance:
        if measure_of(kkt) <= unit.stall_tolerance(tolerance):
            status, reason = "converged", STALL_NOTE
    certificate: InfeasibilityCertificate | None = None
    if status in ("max_iterations", "stagnation", "breakdown", "nonfinite"):
        try:
            certificate = _linear_certificate(counted, state.x)
        except (NLPEvaluationError, BudgetExhaustedError):
            certificate = None
        if certificate is not None and certificate.verification == "exact":
            status = "infeasible_certified"
            reason = "Farkas vector verified in exact rational arithmetic"
        elif certificate is not None:
            status = "suspected_infeasible"
            reason = (
                "Farkas evidence only: A'y is small but not exactly zero on the "
                "stored floats, so no proof (see certificate.box_radius)"
            )
        elif infeasibility > 100.0 * tolerance:
            try:
                point, minimizer = _violation_evidence(
                    counted, state.x, te, ti, max(start_norms, default=1.0)
                )
            except (NLPEvaluationError, BudgetExhaustedError):
                point, minimizer = None, False
            if minimizer:
                reason = (
                    f"{status} ({reason}); the violation is stationary at a "
                    f"positive value at x = {point} (the end point of the "
                    "Levenberg-Marquardt steps) and no probed direction "
                    "decreases it there (evidence of a local minimizer, not a "
                    "proof); no certificate"
                )
                status = "suspected_infeasible"
            elif point is not None:
                reason += (
                    f"; the violation is stationary at a positive value at x = "
                    f"{point}, but a probed direction decreases it there (not a "
                    "local minimizer): infeasibility is not suspected"
                )
    upper = [0.0] * n
    lower = [0.0] * n
    ub = p_user
    for j in counted.upper_index:
        upper[j] = nu[ub]
        ub += 1
    for j in counted.lower_index:
        lower[j] = nu[ub]
        ub += 1
    nu_hat = tuple(omega * v / t for v, t in zip(nu, ti, strict=True))
    max_shift = max((t for _, t in shifts), default=0.0)
    diagnostics = _active_diagnostics(
        state,
        nu_hat,
        te,
        ti,
        start_norms,
        labels,
        activity_tolerance,
        licq_tolerance,
        len({i for i, _ in (*shifts, *qp_shifts)}),
        max((t for _, t in (*shifts, *qp_shifts)), default=0.0),
        0.0,
        spread,
    )
    if status == "converged":
        if diagnostics.licq == "fails":
            reason += (
                "; LICQ fails at the returned point (the multipliers are not "
                "determined)"
            )
        if max_shift > 0.0:
            reason += (
                "; the subproblem used a CONVEXIFIED Hessian in some iterations "
                "(shifts recorded), not the exact one"
            )
        if qp_shifts:
            reason += (
                "; the subproblem needed a regularization shift in some "
                "iterations (qp_regularization_shifts)"
            )
    elif last_elastic and status in ("max_iterations", "stagnation"):
        reason += "; the last iteration used the elastic subproblem"
    kkt = _kkt_in_callers_unit(kkt, unit)
    lam, nu = unit.physical_vector(lam), unit.physical_vector(nu)
    return SQPResult(
        x=state.x,
        value=unit.physical(state.f),
        gradient_norm=kkt.stationarity_euclidean,
        iterations=accepted,
        evaluations=counted.counts.total,
        converged=status == "converged",
        message=reason,
        status=status,
        stop_reason=_STOP_LABELS[status],
        equality_multipliers=lam,
        inequality_multipliers=nu[:p_user],
        lower_multipliers=unit.physical_vector(lower),
        upper_multipliers=unit.physical_vector(upper),
        kkt=kkt,
        counts=counted.counts,
        accepted_steps=accepted,
        rejected_steps=rejected,
        history=tuple(_record_in_callers_unit(record, unit) for record in history),
        qp_solves=log.solves,
        qp_iterations=log.iterations,
        qp_statuses=log.table(),
        elastic_iterations=elastic_count,
        elastic_phases=tuple((a, b) for a, b in elastic_runs),
        second_order_tried=soc_tried,
        second_order_accepted=soc_accepted,
        hessian_kind=kind,
        hessian_shifts=tuple((i, unit.physical(t)) for i, t in shifts),
        max_hessian_shift=unit.physical(max_shift),
        bfgs_updates=bfgs_updates,
        bfgs_damped=bfgs_damped,
        bfgs_skipped=bfgs_skipped,
        bfgs_resets=bfgs_resets,
        bfgs_guard_resets=guard_resets,
        qp_regularization_shifts=tuple((i, unit.physical(t)) for i, t in qp_shifts),
        last_hessian=unit.physical_matrix(last_h),
        penalty_history=tuple((i, unit.physical(v)) for i, v in penalty_history),
        final_penalty=unit.physical(rho),
        diagnostics=diagnostics,
        certificate=certificate,
        infeasibility=infeasibility,
        equality_scales=te,
        inequality_scales=ti,
        objective_scale=omega * unit.factor,
    )
