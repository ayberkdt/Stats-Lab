"""Primal-dual barrier Newton method on sparse and matrix-free linear algebra.

:func:`minimize_interior_point_sparse` solves the same problem class as
:func:`uncertis.numerics.optimize.minimize_interior_point` (``min f(x)`` subject to
``c(x) = 0``, ``g(x) <= 0`` and ``l <= x <= u``, one sign convention
``L = f + lambda'c + nu'g``, ``nu >= 0``) but never forms a dense Jacobian or
Hessian. The problem is a :class:`SparseNonlinearProblem`: Jacobians and
Hessians are returned by callbacks as sparse matrices
(:class:`uncertis.numerics.linalg.CSRMatrix` or
:class:`uncertis.numerics.linalg.CSCMatrix`) or,
for the matrix-free route, as any object with ``matvec``, ``rmatvec`` and
``shape`` (a :class:`uncertis.numerics.linalg.LinearOperator`). The iteration, the merit
function, the fraction-to-boundary rule, the multiplier safeguard, the status
vocabulary and the KKT record are those of ``minimize_interior_point``
[EQ-OPT-NLP-002], [EQ-OPT-NLP-003]; only the solution of the reduced symmetric
system ``[W + Jg' Sigma Jg + delta I, Jc'; Jc, -gamma I] [dx; dlambda] =
[-r_d - Jg'(nu g + mu e)/s; -r_c]`` differs [EQ-OPT-IPSPARSE-001].

Two routes, chosen by ``route``:

``"sparse_ldl"``
    The reduced matrix is assembled in sparse form (the Hessian entries, the
    sparse product ``Jg' Sigma Jg`` accumulated row by row, the bound rows as
    diagonal entries, ``Jc`` and its transpose) and factored by
    :func:`uncertis.numerics.linalg.sparse_ldl_quasidefinite` in a static ordering
    (reverse Cuthill-McKee by default, reused from the first factorization)
    [EQ-LINALG-SPCHOL-004]. (Without equality rows the matrix is the primal block and
    :func:`uncertis.numerics.linalg.sparse_cholesky` is used: its factor proves the
    inertia.) The factorization certifies its blocks, so
    ``H + delta I`` positive definite and ``gamma > 0`` are PROVED by their own
    Cholesky factors and the inertia of the regularized matrix ``K`` is
    ``(n, m, 0)`` (``T``, the Newton matrix with ``gamma = 0``, has it only when
    ``Jc`` has full row rank). If the primal block is
    not positive definite the shift ``delta`` is raised by the rule of
    ``minimize_interior_point`` (``1e-4``, then by factors of 100 and 8, from
    ``max(last / 3, 1e-4)`` afterwards, the last shift being remembered after
    every factorization that used one) and EVERY attempt and shift is recorded.
    Because a quasi-definite matrix needs ``gamma > 0``, a small static dual
    regularization ``gamma`` (``dual_regularization``) is always present when
    there are equality rows; the step is then refined against the system with
    ``gamma = 0`` (the shift ``delta`` stays) for at most three steps, so the
    regularization does not bias the step; if the residual of that system is
    still above ``linear_residual_tolerance`` (a rank-deficient or inconsistent
    ``Jc``) the solve is recorded as not converged and the run stops with
    ``"stagnation"``. A matrix that is positive definite
    only on the null space of ``Jc`` is shifted until the whole block is
    positive definite: the shift is larger than the dense method needs
    (stated, not hidden).
``"matrix_free"``
    The reduced matrix is never assembled: its product is an operator
    (:class:`uncertis.numerics.linalg.SaddlePointOperator` over a sum of the Hessian
    parts, ``Jg' Sigma Jg`` as a composed operator and the bound rows as a
    diagonal operator) and the system is solved by
    :func:`uncertis.numerics.linalg.solve_saddle_point_minres` with a block diagonal
    split preconditioner (Jacobi on the primal block, with every diagonal entry
    at or below
    ``1e-8`` of the largest replaced by the largest (or by one if all are zero);
    the diagonal of ``gamma I + Jc D^-1 Jc'`` on the Schur block; both from the
    entries when the matrices are sparse, the contributions of an operator
    without a ``diagonal`` being absent). The inertia of an
    operator is unknown, so ONLY CONVEX PROBLEMS ARE ACCEPTED: the problem must
    declare ``convex=True`` (and a declared convex problem must have affine
    equality rows), and the curvature ``dx' W dx`` of every step is checked;
    a negative value contradicting the declaration stops the run with status
    ``"invalid_structure"``. A problem that is not declared convex is refused
    with status ``"unsupported"``. The solves are inexact: the record of every
    solve carries the Krylov iteration count and the relative residual of the
    system without ``gamma`` (up to three refinement steps), and a step is used
    only if that residual is within ``linear_residual_tolerance``. LIMIT: on
    problems with general inequality rows the route can stagnate at modest
    size (an isotonic regression with 39 two-entry rows at ``n = 40`` stops
    with ``"stagnation"``, see ADR-0439); only small convex cases and
    bound-constrained quadratic programs are tested.

Common to both: no ``n x n`` array is formed (the products ``Jg' Sigma Jg`` are
sparse, a diagonal is a vector), the stopping decision is ONLY the original
unscaled KKT residual (stationarity, ``||c||``, ``[g]_+``, dual sign,
``|nu_i g_i|``) of the returned ``(x, lambda, nu)`` in the units of
``minimize_interior_point`` with unit scales [EQ-OPT-NLP-001], and a trial with a
nonfinite or out-of-domain evaluation is rejected with the last valid state
kept. A Newton step that is not finite (it overflows although the gradient and the
Hessian are finite) ends the run with ``"nonfinite"`` and the last finite iterate:
on the direct route the solution of the factorized system is not finite, on the
matrix-free route the preconditioned right-hand side ``T rhs`` is not finite. An
operator product that overflows later inside the MINRES iteration is not
intercepted there: the operator layer refuses it with a ``ValueError``.

Scope and limits (no claim beyond them): exact Hessians are required (a linear
block may omit its Hessian: it is zero); no constraint or variable scaling and
no derivative check are offered (use the dense method for those); there is no
infeasibility certificate (a failed run ends in ``"stagnation"``,
``"max_iterations"`` or ``"singular"``, never in ``"infeasible_certified"``);
the diagnostics record is ``None`` (the active-set rank and LICQ are not
computed), the active and weakly active rows are listed on the result; a
nonconvex problem gives a first-order point only, as for the dense method; the
code is pure Python and the timings of the tests are not a speed claim.

Common pitfalls:
    - ``"sparse_ldl"`` shifts the whole primal block, so a problem that is
      positive definite only on ``null(Jc)`` records a shift ``delta > 0``
      where the dense method records none; read ``solves`` and
      ``max_primal_shift``.
    - The dual regularization ``gamma`` is not an inertia correction; it is
      always present with equality rows and is removed by refinement. The
      residual that remains is ``relative_residual`` of the solve record.
    - A dense row of ``Jc`` or ``Jg`` makes the reduced matrix an arrowhead
      and the fill of any ordering large; measure ``fill_in`` of the record.
    - The matrix-free route is for convex problems: ``convex=True`` is a
      declaration that the library cannot prove, the runtime curvature check
      only catches a violation along the steps taken.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-OPT-NLP-001], [EQ-OPT-NLP-002], [EQ-OPT-NLP-003], [EQ-OPT-IPSPARSE-001],
    [EQ-LINALG-SPCHOL-004], [EQ-LINALG-KKT-005], [REF-NOCEDAL-WRIGHT-2006]. The
    primal-dual barrier method and the inertia correction are classical and
    were not read for this work.

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import infinity_norm as _norm_inf
from uncertis.numerics.linalg.dense import Vector
from uncertis.numerics.linalg.kkt import SaddlePointOperator, solve_saddle_point_minres
from uncertis.numerics.linalg.operators import (
    BlockDiagonalOperator,
    ComposedOperator,
    DiagonalOperator,
    ScaledOperator,
    SumOperator,
    TransposedOperator,
    ZeroOperator,
)
from uncertis.numerics.linalg.sparse import CSCMatrix, CSRMatrix
from uncertis.numerics.linalg.sparse_factorization import (
    OrderingSpec,
    SparseCholeskyFactorization,
    SparseLDLFactorization,
    SymbolicFactorization,
    sparse_cholesky,
    sparse_ldl_quasidefinite,
)
from uncertis.numerics.optimize._objective_unit import (
    STALL_NOTE,
    UNIT_ONE,
    ObjectiveUnit,
    objective_size,
)
from uncertis.numerics.optimize.constrained.interior_point import (
    _EPS,
    _KAPPA_EPSILON,
    _KAPPA_SIGMA,
    _MAX_TRIALS,
    _MERIT_ETA,
    _MIN_STEP,
    _STOP_LABELS,
    _barrier_error,
    _bound_step,
    _merit_model,
    _norm1,
)
from uncertis.numerics.optimize.constrained.nlp import (
    BarrierRecord,
    BudgetExhaustedError,
    EvaluationCounts,
    NLPEvaluationError,
    NLPKKTResidual,
    NLPResult,
    _kkt_in_callers_unit,
)

__all__ = [
    "SparseConstraintBlock",
    "SparseInteriorPointResult",
    "SparseNonlinearProblem",
    "StepSolveRecord",
    "minimize_interior_point_sparse",
]

MatrixLike = CSRMatrix | CSCMatrix | object
"""A sparse matrix or any object with ``matvec``, ``rmatvec`` and ``shape``."""

_ROUTES = ("sparse_ldl", "matrix_free")
_DUAL_REGULARIZATION = 1e-10
_CURVATURE_TOLERANCE = 1e-8


class _ShapeError(ValueError):
    """A callback returned the wrong shape or length (a caller error).

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """


class _Breakdown(Exception):
    """The reduced system could not be given the right inertia.

    References:
        [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

    """


class _Unsupported(Exception):
    """The data given do not fit the chosen route.

    References:
        [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

    """


class _NotConvex(Exception):
    """A negative curvature along a step contradicts the declared convexity.

    References:
        [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

    """


@dataclass(frozen=True, slots=True)
class SparseConstraintBlock:
    """A block of equality or inequality rows with a sparse Jacobian.

    Args:
        kind: ``"equality"`` (``c(x) = 0``) or ``"inequality"`` (``g(x) <= 0``).
        size: Number of rows.
        value: ``x -> c(x)`` (or ``g(x)``), a sequence of ``size`` floats.
        jacobian: ``x -> J(x)`` with shape ``(size, n)``: a
            :class:`~uncertis.numerics.linalg.CSRMatrix` or ``CSCMatrix`` (required by
            the ``"sparse_ldl"`` route) or any operator with ``matvec``,
            ``rmatvec`` and ``shape``.
        hessian: ``(x, w) -> sum_i w_i grad^2 row_i(x)``, an ``n x n`` sparse
            matrix or operator. ``None`` is allowed only for ``linear=True``
            (the weighted Hessian is zero); otherwise the exact Lagrangian
            Hessian does not exist and the solver refuses.
        linear: Declares the rows affine. The declaration is not checked.
        name: Label.

    Raises:
        ValueError: On an inconsistent declaration.

    References:
        [EQ-OPT-NLP-001], [EQ-OPT-IPSPARSE-001].

    """

    kind: Literal["equality", "inequality"]
    size: int
    value: Callable[[Vector], Sequence[float]]
    jacobian: Callable[[Vector], MatrixLike]
    hessian: Callable[[Vector, Vector], MatrixLike] | None = None
    linear: bool = False
    name: str = ""

    @_equation("EQ-OPT-NLP-001")
    def __post_init__(self) -> None:
        """Validate the declaration.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        if self.kind not in ("equality", "inequality"):
            raise ValueError("kind must be 'equality' or 'inequality'")
        if (
            isinstance(self.size, bool)
            or not isinstance(self.size, int)
            or self.size < 1
        ):
            raise ValueError("size must be a positive integer")
        if not callable(self.value) or not callable(self.jacobian):
            raise ValueError("value and jacobian must be callables")
        if self.hessian is not None and not callable(self.hessian):
            raise ValueError("hessian must be a callable or None")


@dataclass(frozen=True, slots=True)
class SparseNonlinearProblem:
    """``min f(x)`` subject to ``c(x) = 0``, ``g(x) <= 0``, ``l <= x <= u``.

    The sparse counterpart of :class:`uncertis.numerics.optimize.NonlinearProblem`
    with the same sign convention ``L = f + lambda'c + nu'g``, ``nu >= 0``.

    Args:
        dimension: ``n``.
        objective: ``x -> f(x)``.
        gradient: ``x -> grad f(x)``.
        hessian: ``x -> grad^2 f(x)``: an ``n x n`` sparse matrix or operator
            (required by the solver; ``None`` makes it refuse with status
            ``"unsupported"``).
        equality: The block ``c(x) = 0`` (or ``None``).
        inequality: The block ``g(x) <= 0`` (or ``None``).
        lower: Lower bounds (``-inf`` for none), ``None`` for no bounds.
        upper: Upper bounds (``+inf`` for none), ``None`` for no bounds.
        convex: Declares the problem convex (``f`` convex, ``g`` convex rows,
            affine equality rows). Required by the ``"matrix_free"`` route;
            a declared convex problem with a nonlinear equality block is
            refused here.
        max_evaluations: Budget on the number of callback evaluations
            (``None`` for none).
        name: Label.

    Raises:
        ValueError: On inconsistent data.

    References:
        [EQ-OPT-NLP-001], [EQ-OPT-IPSPARSE-001].

    """

    dimension: int
    objective: Callable[[Vector], float]
    gradient: Callable[[Vector], Sequence[float]]
    hessian: Callable[[Vector], MatrixLike] | None = None
    equality: SparseConstraintBlock | None = None
    inequality: SparseConstraintBlock | None = None
    lower: Sequence[float] | None = None
    upper: Sequence[float] | None = None
    convex: bool = False
    max_evaluations: int | None = None
    name: str = ""

    @_equation("EQ-OPT-NLP-001")
    def __post_init__(self) -> None:
        """Validate and normalise the declaration.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        n = self.dimension
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("dimension must be a positive integer")
        if self.equality is not None and self.equality.kind != "equality":
            raise ValueError("equality must be an equality block")
        if self.inequality is not None and self.inequality.kind != "inequality":
            raise ValueError("inequality must be an inequality block")
        lo = (
            (-math.inf,) * n
            if self.lower is None
            else tuple(float(v) for v in self.lower)
        )
        up = (
            (math.inf,) * n
            if self.upper is None
            else tuple(float(v) for v in self.upper)
        )
        if len(lo) != n or len(up) != n:
            raise ValueError("bounds must have length dimension")
        if any(math.isnan(v) for v in (*lo, *up)):
            raise ValueError("bounds must not be NaN")
        if any(a > b for a, b in zip(lo, up, strict=True)):
            raise ValueError("a lower bound exceeds its upper bound")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", up)
        if not isinstance(self.convex, bool):
            raise ValueError("convex must be a bool")
        if self.convex and self.equality is not None and not self.equality.linear:
            raise ValueError(
                "a problem declared convex needs affine equality rows "
                "(equality.linear=True)"
            )
        if self.max_evaluations is not None and (
            isinstance(self.max_evaluations, bool)
            or not isinstance(self.max_evaluations, int)
            or self.max_evaluations < 1
        ):
            raise ValueError("max_evaluations must be a positive integer or None")

    @property
    @_equation("EQ-OPT-NLP-001")
    def has_exact_hessian(self) -> bool:
        """Return whether every Hessian the solver needs is available.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        if self.hessian is None:
            return False
        return all(
            b is None or b.hessian is not None or b.linear
            for b in (self.equality, self.inequality)
        )


@dataclass(frozen=True, slots=True)
class StepSolveRecord:
    """The linear solve of one Newton iteration.

    Attributes:
        iteration: Iteration number (counting rejected ones, as ``history``).
        route: ``"sparse_ldl"`` or ``"matrix_free"``.
        primal_shift: ``delta`` used (the inertia correction; ``0`` if none).
        dual_shift: ``gamma`` used (static regularization, ``0`` if none).
        attempts: Factorizations tried in this iteration (``"sparse_ldl"``;
            ``0`` for the matrix-free route).
        inertia: ``(positive, negative, zero)`` of the factored matrix
            ``K = [H + delta I, Jc'; Jc, -gamma I]``, the REGULARIZED matrix
            (proved by its factors), not of the Newton matrix ``T`` (``gamma =
            0``), which has the same inertia only if ``Jc`` has full row rank
            (``None`` for the matrix-free route, where it is unknown).
        factor_nnz: Stored entries of the factor ``L`` of the last attempt.
        fill_in: Fill-in of the ordering of the last attempt.
        flops: Numeric operations of the last attempt.
        refinement_steps: Accepted refinement steps (both routes).
        krylov_iterations: MINRES iterations (``"matrix_free"``; ``0``
            otherwise).
        relative_residual: ``||rhs - T z|| / ||rhs||`` of the system WITHOUT
            ``gamma`` (the one the step is meant to solve), maximum norm for
            ``"sparse_ldl"`` and Euclidean for ``"matrix_free"`` (``gamma`` is
            removed by refinement on both routes).
        ordering: Ordering label of the factorization (``"sparse_ldl"``).
        converged: Whether ``relative_residual`` is within the residual
            tolerance (``linear_residual_tolerance``, default ``1e-8``). A
            solve that fails it stops the run with status ``"stagnation"``.

    References:
        [EQ-OPT-IPSPARSE-001].

    """

    iteration: int
    route: str
    primal_shift: float
    dual_shift: float
    attempts: int
    inertia: tuple[int, int, int] | None
    factor_nnz: int
    fill_in: int
    flops: int
    refinement_steps: int
    krylov_iterations: int
    relative_residual: float
    ordering: str
    converged: bool


@dataclass(frozen=True, slots=True)
class SparseInteriorPointResult(NLPResult):
    """Outcome of :func:`minimize_interior_point_sparse`.

    Extends :class:`uncertis.numerics.optimize.NLPResult` (same fields, same
    meaning: ``status``, ``stop_reason``, the multipliers of
    ``L = f + lambda'c + nu'g``, ``kkt`` with unit scales, ``history`` of
    :class:`BarrierRecord`, ``counts``, ``accepted_steps``, ``rejected_steps``,
    ``dual_resets``). ``diagnostics`` is ``None``, ``certificate`` is ``None``
    and ``method`` is ``"primal_dual_interior_point_sparse_ldl"`` or
    ``"primal_dual_interior_point_matrix_free"``.

    Args:
        route: The route used.
        convex_declared: The declaration of the problem.
        solves: One :class:`StepSolveRecord` per Newton system solved.
        factorizations: Sparse factorizations attempted (all iterations).
        linear_solves: Triangular solves (with refinement) or MINRES runs.
        krylov_iterations: Total MINRES iterations.
        inertia_corrections: Iterations whose primal shift was positive.
        max_primal_shift: Largest ``delta`` used.
        dual_regularization: The static ``gamma`` of the run.
        active_inequalities: Labels of the active rows with a positive
            multiplier (``g[i]``, ``upper[j]``, ``lower[j]``).
        weakly_active: Labels of the active rows with a zero multiplier.

    References:
        [EQ-OPT-IPSPARSE-001].

    """

    route: str = "sparse_ldl"
    convex_declared: bool = False
    solves: tuple[StepSolveRecord, ...] = ()
    factorizations: int = 0
    linear_solves: int = 0
    krylov_iterations: int = 0
    inertia_corrections: int = 0
    max_primal_shift: float = 0.0
    dual_regularization: float = 0.0
    active_inequalities: tuple[str, ...] = ()
    weakly_active: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Counted evaluation
# ---------------------------------------------------------------------------


class _Counted:
    """A sparse problem wrapped with counts, a budget and domain handling.

    The bounds are appended to the user inequality rows in the order
    ``[g; x_j - u_j (finite u_j); l_j - x_j (finite l_j)]``, as in
    :class:`uncertis.numerics.optimize.constrained.nlp.CountedProblem`.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """

    @_equation("EQ-OPT-NLP-001")
    def __init__(self, problem: SparseNonlinearProblem) -> None:
        """Wrap ``problem`` with fresh counters.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        self.problem = problem
        self.n = problem.dimension
        self.m = 0 if problem.equality is None else problem.equality.size
        self.p_user = 0 if problem.inequality is None else problem.inequality.size
        assert problem.lower is not None and problem.upper is not None
        self.upper_index = tuple(
            j for j, v in enumerate(problem.upper) if math.isfinite(v)
        )
        self.lower_index = tuple(
            j for j, v in enumerate(problem.lower) if math.isfinite(v)
        )
        self.p = self.p_user + len(self.upper_index) + len(self.lower_index)
        self.unit = UNIT_ONE
        self._counts = {
            "objective": 0,
            "gradient": 0,
            "equality": 0,
            "inequality": 0,
            "jacobian": 0,
            "products": 0,
            "hessian": 0,
            "failures": 0,
        }

    @property
    @_equation("EQ-OPT-NLP-001")
    def counts(self) -> EvaluationCounts:
        """Return the counts so far.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return EvaluationCounts(**self._counts)

    @_equation("EQ-OPT-NLP-001")
    def _tick(self, kind: str) -> None:
        """Count one evaluation and enforce the budget.

        Raises:
            BudgetExhaustedError: If the budget would be exceeded.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        budget = self.problem.max_evaluations
        if budget is not None and self.counts.total + 1 > budget:
            raise BudgetExhaustedError("evaluation budget exhausted")
        self._counts[kind] += 1

    @_equation("EQ-OPT-NLP-001")
    def _guard(self, kind: str, call: Callable[[], object], size: int) -> Vector:
        """Run a value callback, turning domain errors into failures.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        self._tick(kind)
        try:
            raw = call()
            out = tuple(float(v) for v in raw)  # type: ignore[attr-defined]
            if len(out) != size:
                raise _ShapeError(f"{kind} must have length {size}, got {len(out)}")
            if not all(math.isfinite(v) for v in out):
                raise NLPEvaluationError(f"{kind} is not finite")
            return out
        except NLPEvaluationError:
            self._counts["failures"] += 1
            raise
        except _ShapeError:
            raise
        except (ValueError, ArithmeticError) as error:
            self._counts["failures"] += 1
            raise NLPEvaluationError(str(error)) from error

    @_equation("EQ-OPT-NLP-001")
    def _matrix(
        self, kind: str, call: Callable[[], MatrixLike], shape: tuple[int, int]
    ) -> MatrixLike:
        """Run a matrix callback, checking the shape, mapping domain errors.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        self._tick(kind)
        try:
            matrix = call()
            got = tuple(matrix.shape)  # type: ignore[attr-defined]
            if got != shape:
                raise _ShapeError(f"{kind} must have shape {shape}, got {got}")
            return matrix
        except NLPEvaluationError:
            self._counts["failures"] += 1
            raise
        except _ShapeError:
            raise
        except (ValueError, ArithmeticError) as error:
            self._counts["failures"] += 1
            raise NLPEvaluationError(str(error)) from error

    @_equation("EQ-OPT-NLP-001")
    def objective(self, x: Vector) -> float:
        """Return ``f(x)`` in the unit of the run.

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-UNIT-001].

        """
        return self.unit.scaled(
            self._guard("objective", lambda: (self.problem.objective(x),), 1)[0]
        )

    @_equation("EQ-OPT-NLP-001")
    def gradient(self, x: Vector) -> Vector:
        """Return ``grad f(x)`` in the unit of the run.

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-UNIT-001].

        """
        return self.unit.scaled_vector(
            self._guard("gradient", lambda: self.problem.gradient(x), self.n)
        )

    @_equation("EQ-OPT-NLP-001")
    def equality_values(self, x: Vector) -> Vector:
        """Return ``c(x)`` (empty without an equality block).

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.equality
        if block is None:
            return ()
        return self._guard("equality", lambda: block.value(x), block.size)

    @_equation("EQ-OPT-NLP-001")
    def inequality_user_values(self, x: Vector) -> Vector:
        """Return ``g(x)`` of the user block (empty without one).

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.inequality
        if block is None:
            return ()
        return self._guard("inequality", lambda: block.value(x), block.size)

    @_equation("EQ-OPT-NLP-001")
    def equality_jacobian(self, x: Vector) -> MatrixLike | None:
        """Return ``Jc(x)`` (``None`` without an equality block).

        Raises:
            NLPEvaluationError: Outside the domain.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.equality
        if block is None:
            return None
        return self._matrix("jacobian", lambda: block.jacobian(x), (block.size, self.n))

    @_equation("EQ-OPT-NLP-001")
    def inequality_jacobian(self, x: Vector) -> MatrixLike | None:
        """Return the user ``Jg(x)`` (``None`` without an inequality block).

        Raises:
            NLPEvaluationError: Outside the domain.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.inequality
        if block is None:
            return None
        return self._matrix("jacobian", lambda: block.jacobian(x), (block.size, self.n))

    @_equation("EQ-OPT-NLP-001")
    def hessian_parts(
        self, x: Vector, lam: Vector, nu_user: Vector
    ) -> list[MatrixLike]:
        """Return the matrices whose sum is the Lagrangian Hessian.

        The multipliers and the matrices are in the unit of the run.

        The objective Hessian and the weighted Hessian of each block that has
        one (a linear block without a callback contributes nothing).

        Raises:
            NLPEvaluationError: Outside the domain.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        problem = self.problem
        shape = (self.n, self.n)
        assert problem.hessian is not None
        hess = problem.hessian
        first = self._matrix("hessian", lambda: hess(x), shape)
        if self.unit is not UNIT_ONE:
            first = (
                first.scale(self.unit.factor)
                if isinstance(first, (CSRMatrix, CSCMatrix))
                else ScaledOperator(first, self.unit.factor)  # type: ignore[arg-type]
            )
        parts = [first]
        for block, weights in (
            (problem.equality, lam),
            (problem.inequality, nu_user),
        ):
            if block is not None and block.hessian is not None:
                parts.append(
                    self._matrix(
                        "hessian",
                        lambda b=block, w=weights: b.hessian(x, w),  # type: ignore[misc]
                        shape,
                    )
                )
        return parts


class _Rows:
    """The stacked inequality rows: user rows, upper bounds, lower bounds.

    No matrix is formed for the bound rows: ``x_j - u_j`` and ``l_j - x_j`` act
    by index.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """

    @_equation("EQ-OPT-NLP-001")
    def __init__(self, counted: _Counted) -> None:
        """Store the layout of the rows.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        problem = counted.problem
        assert problem.lower is not None and problem.upper is not None
        self.n = counted.n
        self.p_user = counted.p_user
        self.up = counted.upper_index
        self.lo = counted.lower_index
        self.upper = problem.upper
        self.lower = problem.lower
        self.p = counted.p

    @_equation("EQ-OPT-NLP-001")
    def values(self, g_user: Vector, x: Vector) -> Vector:
        """Return the stacked ``[g; x_j - u_j; l_j - x_j]``.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return (
            *g_user,
            *(x[j] - self.upper[j] for j in self.up),
            *(self.lower[j] - x[j] for j in self.lo),
        )

    @_equation("EQ-OPT-NLP-001")
    def matvec(self, jg: MatrixLike | None, v: Sequence[float]) -> Vector:
        """Return ``J v`` for the stacked Jacobian.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        user: Sequence[float] = () if jg is None else jg.matvec(v)  # type: ignore[attr-defined]
        return (*user, *(v[j] for j in self.up), *(-v[j] for j in self.lo))

    @_equation("EQ-OPT-NLP-001")
    def rmatvec(self, jg: MatrixLike | None, w: Sequence[float]) -> Vector:
        """Return ``J' w`` for the stacked Jacobian.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        pu = self.p_user
        out = [0.0] * self.n
        if jg is not None:
            out = list(jg.rmatvec(w[:pu]))  # type: ignore[attr-defined]
        k = pu
        for j in self.up:
            out[j] += w[k]
            k += 1
        for j in self.lo:
            out[j] -= w[k]
            k += 1
        return tuple(out)


# ---------------------------------------------------------------------------
# Linear algebra of the reduced system
# ---------------------------------------------------------------------------


class _StepData:
    """What the reduced system of one iteration is built from.

    References:
        [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

    """

    @_equation("EQ-OPT-IPSPARSE-001")
    def __init__(
        self,
        parts: list[MatrixLike],
        jc: MatrixLike | None,
        jg: MatrixLike | None,
        sigma_user: Vector,
        sigma_bound: Vector,
    ) -> None:
        """Store the Hessian parts, the Jacobians and the ``Sigma`` weights.

        ``sigma_bound`` has length ``n``: the total ``Sigma`` of the bound rows
        of each variable (zero for a free one).

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        self.parts = parts
        self.jc = jc
        self.jg = jg
        self.sigma_user = sigma_user
        self.sigma_bound = sigma_bound


@_equation("EQ-OPT-IPSPARSE-001")
def _as_csr(matrix: MatrixLike, what: str) -> CSRMatrix:
    """Return a CSR view of a sparse matrix, or refuse an operator.

    Raises:
        _Unsupported: If ``matrix`` is not a sparse matrix.

    References:
        [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

    """
    if isinstance(matrix, CSRMatrix):
        return matrix
    if isinstance(matrix, CSCMatrix):
        return matrix.to_csr()
    raise _Unsupported(
        f"the sparse_ldl route needs the entries of {what}: give a CSRMatrix "
        "or CSCMatrix, or use route='matrix_free'"
    )


@_equation("EQ-OPT-IPSPARSE-001")
def _rows_of(csr: CSRMatrix) -> list[tuple[Sequence[int], Sequence[float]]]:
    """Return ``(columns, values)`` of every row of a CSR matrix.

    References:
        [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

    """
    indptr, indices, data = csr.indptr, csr.indices, csr.data
    return [
        (indices[indptr[i] : indptr[i + 1]], data[indptr[i] : indptr[i + 1]])
        for i in range(csr.shape[0])
    ]


class _SparseLDLSystem:
    """The reduced system by the sparse quasi-definite LDL' with a recorded shift.

    References:
        [EQ-OPT-IPSPARSE-001], [EQ-LINALG-SPCHOL-004].

    """

    @_equation("EQ-OPT-IPSPARSE-001")
    def __init__(
        self,
        n: int,
        m: int,
        ordering: OrderingSpec,
        dual_regularization: float,
        residual_tolerance: float = 1e-8,
    ) -> None:
        """Store the sizes and the options.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        self.n, self.m = n, m
        self.ordering: OrderingSpec = ordering
        self.gamma = dual_regularization
        self.residual_tolerance = residual_tolerance
        self.last_delta = 0.0
        self.factorizations = 0
        self._symbolic: SymbolicFactorization | None = None
        self._upper: dict[tuple[int, int], float] = {}
        self._jc_rows: list[tuple[Sequence[int], Sequence[float]]] = []
        self._fact: object | None = None
        self._matrix: CSRMatrix | None = None
        self.delta = 0.0
        self.attempts = 0
        self.label = ""
        self._info: tuple[int, int, int, tuple[int, int, int]] = (0, 0, 0, (0, 0, 0))

    @_equation("EQ-OPT-IPSPARSE-001")
    def prepare(self, data: _StepData) -> None:
        """Assemble the upper triangle of ``W + Jg' Sigma Jg`` and the ``Jc`` rows.

        Every Hessian part is symmetrized as ``(W + W')/2`` after its asymmetry
        has been measured; only the upper triangle is stored and both triangles
        are emitted from the same float, so the assembled matrix is EXACTLY
        symmetric.

        Raises:
            _Unsupported: If a Hessian part or Jacobian is not a sparse matrix.
            ValueError: If a Hessian part is not symmetric (to ``1e-8``).

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        acc: dict[tuple[int, int], float] = {}
        for k, part in enumerate(data.parts):
            csr = _as_csr(part, f"Hessian part {k}")
            entries: dict[tuple[int, int], float] = {}
            for i, j, v in csr.to_triplets():
                entries[(i, j)] = entries.get((i, j), 0.0) + v
            size = max((abs(v) for v in entries.values()), default=0.0)
            for (i, j), v in entries.items():
                if i > j:
                    continue
                if abs(v - entries.get((j, i), 0.0)) > 1e-8 * max(1.0, size):
                    raise ValueError("Hessian is not symmetric")
            for (i, j), v in entries.items():
                key = (i, j) if i <= j else (j, i)
                acc[key] = acc.get(key, 0.0) + (v if i == j else 0.5 * v)
        if data.jg is not None:
            for (cols, vals), sigma in zip(
                _rows_of(_as_csr(data.jg, "the inequality Jacobian")),
                data.sigma_user,
                strict=True,
            ):
                for a in range(len(cols)):
                    for b in range(a, len(cols)):
                        ca, cb = cols[a], cols[b]
                        key = (ca, cb) if ca <= cb else (cb, ca)
                        acc[key] = acc.get(key, 0.0) + sigma * vals[a] * vals[b]
        for j, value in enumerate(data.sigma_bound):
            if value != 0.0:
                acc[(j, j)] = acc.get((j, j), 0.0) + value
        self._upper = acc
        self._jc_rows = (
            []
            if data.jc is None
            else _rows_of(_as_csr(data.jc, "the equality Jacobian"))
        )

    @_equation("EQ-OPT-IPSPARSE-001")
    def _assemble(self, delta: float, gamma: float) -> CSRMatrix:
        """Return ``[H + delta I, Jc'; Jc, -gamma I]`` as an exactly symmetric CSR.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        n, m = self.n, self.m
        size = n + m
        cols: list[list[int]] = [[] for _ in range(size)]
        vals: list[dict[int, float]] = [{} for _ in range(size)]
        for (i, j), v in self._upper.items():
            if i == j:
                vals[i][i] = v + delta
            else:
                vals[i][j] = v
                vals[j][i] = v
        for i in range(n):
            if i not in vals[i]:
                vals[i][i] = delta
        for r, (rc, rv) in enumerate(self._jc_rows):
            for c, v in zip(rc, rv, strict=True):
                vals[n + r][c] = v
                vals[c][n + r] = v
            vals[n + r][n + r] = -gamma
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        for row in vals:
            for c in sorted(row):
                indices.append(c)
                data.append(row[c])
            indptr.append(len(indices))
        del cols
        return CSRMatrix((size, size), indptr, indices, data)

    @_equation("EQ-LINALG-SPCHOL-004")
    @_equation("EQ-OPT-IPSPARSE-001")
    def factor(self) -> None:
        """Factor with the smallest primal shift tried that gives a proved inertia.

        The rule: ``delta = 0`` first; if the primal block is not certified
        positive definite, ``delta`` runs through ``max(last_delta / 3, 1e-4)``
        (``1e-4`` the first time), multiplied by 100 once when there was no
        earlier shift and by 8 afterwards, up to ``1e20``. Every attempt is
        counted. A failure of the dual block (not curable by ``delta``) stops
        at once.

        Raises:
            _Breakdown: If no shift gives the inertia ``(n, m, 0)``.

        References:
            [EQ-OPT-IPSPARSE-001], [EQ-LINALG-SPCHOL-004].

        """
        n, m, gamma = self.n, self.m, self.gamma
        last = self.last_delta
        delta = 0.0
        factor = 8.0
        self.attempts = 0
        while True:
            matrix = self._assemble(delta, gamma)
            result: SparseLDLFactorization | SparseCholeskyFactorization
            if m == 0:
                # no dual block: the matrix IS the primal block, and its
                # Cholesky factor proves the inertia (n, 0, 0) by itself
                try:
                    result = sparse_cholesky(
                        matrix, self.ordering, symbolic=self._symbolic
                    )
                except ValueError:  # the pattern changed: recompute the symbolic part
                    result = sparse_cholesky(matrix, self.ordering)
                self._symbolic = result.symbolic
                reason = f"Cholesky status {result.status!r}"
                inertia = (n, 0, 0)
            else:
                result = sparse_ldl_quasidefinite(
                    matrix, n, self.ordering, check_blocks=True
                )
                reason = result.reason
                inertia = result.inertia
            self.attempts += 1
            self.factorizations += 1
            if result.converged and inertia == (n, m, 0):
                self._fact = result
                self._matrix = matrix
                self.delta = delta
                self.label = result.symbolic.ordering
                self.ordering = result.symbolic.permutation
                self._info = (result.nnz, result.fill_in, result.flops, inertia)
                return
            if "dual block" in reason:
                raise _Breakdown(
                    f"the dual regularization gamma={gamma!r} is refused: {reason}"
                )
            if delta == 0.0:
                delta = max(last / 3.0, 1e-4) if last > 0.0 else 1e-4
                factor = 100.0 if last == 0.0 else 8.0
            else:
                delta *= factor
                factor = 8.0
            if delta > 1e20:
                raise _Breakdown("no primal shift gave the required inertia")

    @_equation("EQ-OPT-IPSPARSE-001")
    def solve(self, rhs: Vector) -> tuple[Vector, StepSolveRecord]:
        """Solve ``[H + delta I, Jc'; Jc, 0] z = rhs`` by the factor and refinement.

        The factor is that of the matrix with ``-gamma I``; the residual of each
        refinement step is taken against the system WITHOUT ``gamma`` (``T z =
        K z + gamma (0; z_dual)``), at most three steps, each accepted only if
        the residual in the maximum norm decreases.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        fact = self._fact
        matrix = self._matrix
        assert fact is not None and matrix is not None
        n, gamma = self.n, self.gamma

        def residual(z: Sequence[float]) -> list[float]:
            """Return ``rhs - T z`` for ``T`` the matrix with ``gamma = 0``.

            References:
                [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

            """
            kz = matrix.matvec(z)
            return [
                r - a - (gamma * z[i] if i >= n else 0.0)
                for i, (r, a) in enumerate(zip(rhs, kz, strict=True))
            ]

        z = list(fact.solve(rhs))  # type: ignore[attr-defined]
        scale = _norm_inf(rhs) + 1e-300
        steps = 0
        if all(math.isfinite(v) for v in z):
            res = residual(z)
            best = _norm_inf(res)
        else:
            res, best = [], math.inf
        for _ in range(3):
            if best <= 8.0 * _EPS * scale or not math.isfinite(best):
                break
            dz = fact.solve(res)  # type: ignore[attr-defined]
            candidate = [a + b for a, b in zip(z, dz, strict=True)]
            if not all(math.isfinite(v) for v in candidate):
                break
            new = residual(candidate)
            if not _norm_inf(new) < best:
                break
            z, res, best = candidate, new, _norm_inf(new)
            steps += 1
        nnz, fill, flops, inertia = self._info
        record = StepSolveRecord(
            iteration=0,
            route="sparse_ldl",
            primal_shift=self.delta,
            dual_shift=gamma,
            attempts=self.attempts,
            inertia=inertia,
            factor_nnz=nnz,
            fill_in=fill,
            flops=flops,
            refinement_steps=steps,
            krylov_iterations=0,
            relative_residual=best / scale,
            ordering=self.label,
            converged=best / scale <= self.residual_tolerance,
        )
        return tuple(z), record

    @_equation("EQ-OPT-IPSPARSE-001")
    def curvature_violation(self, dx: Vector) -> bool:
        """Return ``False``: the inertia is proved, no declaration is checked.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        return False


class KKTFactor(Protocol):
    """A factorized symmetric system that solves for right-hand sides.

    References:
        [EQ-OPT-IPSPARSE-001].

    """

    @_equation("EQ-OPT-IPSPARSE-001")
    def solve(self, rhs: Sequence[float]) -> Sequence[float]:
        """Return the solution for one right-hand side.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        ...


KKTFactorization = Callable[[CSRMatrix, int], KKTFactor | None]


class _StructuredSystem(_SparseLDLSystem):
    """The reduced system by a factorization that the caller supplies.

    The matrix is ``[H + delta I, Jc'; Jc, 0]`` without a dual shift. The shift
    ``delta`` is raised as in the general route until the factorization reports
    the inertia ``(n, m, 0)``.

    References:
        [EQ-OPT-IPSPARSE-001].

    """

    @_equation("EQ-OPT-IPSPARSE-001")
    def __init__(
        self,
        n: int,
        m: int,
        factorize: KKTFactorization,
        residual_tolerance: float,
    ) -> None:
        """Store the sizes and the factorization.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        super().__init__(n, m, "natural", 0.0, residual_tolerance)
        self._factorize = factorize
        self.label = "structured"

    @_equation("EQ-OPT-IPSPARSE-001")
    def factor(self) -> None:
        """Factor with the smallest primal shift tried that is accepted.

        Raises:
            _Breakdown: If no shift is accepted.

        References:
            [EQ-OPT-IPSPARSE-001]. The rule of the general route is used.

        """
        last = self.last_delta
        delta, factor = 0.0, 8.0
        self.attempts = 0
        while True:
            matrix = self._assemble(delta, 0.0)
            result = self._factorize(matrix, self.n)
            self.attempts += 1
            self.factorizations += 1
            if result is not None:
                self._fact, self._matrix, self.delta = result, matrix, delta
                self._info = (len(matrix.data), 0, 0, (self.n, self.m, 0))
                return
            if delta == 0.0:
                delta = max(last / 3.0, 1e-4) if last > 0.0 else 1e-4
                factor = 100.0 if last == 0.0 else 8.0
            else:
                delta *= factor
                factor = 8.0
            if delta > 1e20:
                raise _Breakdown("no primal shift gave the required inertia")


@_equation("EQ-OPT-IPSPARSE-001")
def _diagonal_of(matrix: MatrixLike, n: int) -> list[float] | None:
    """Return the diagonal of a sparse matrix or of an operator that has one.

    References:
        [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

    """
    if isinstance(matrix, (CSRMatrix, CSCMatrix)):
        return list(matrix.diagonal())
    attribute = getattr(matrix, "diagonal", None)
    if callable(attribute):
        values = list(attribute())
    elif attribute is not None:
        values = list(attribute)
    else:
        return None
    return values if len(values) == n else None


class _MatrixFreeSystem:
    """The reduced system as an operator, solved by preconditioned MINRES.

    References:
        [EQ-OPT-IPSPARSE-001], [EQ-LINALG-KKT-005].

    """

    @_equation("EQ-OPT-IPSPARSE-001")
    def __init__(
        self,
        n: int,
        m: int,
        dual_regularization: float,
        tolerance: float,
        residual_tolerance: float,
        max_iterations: int | None,
    ) -> None:
        """Store the sizes and the Krylov options.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        self.n, self.m = n, m
        self.gamma = dual_regularization
        self.tolerance = tolerance
        self.residual_tolerance = residual_tolerance
        self.max_iterations = max_iterations
        self.factorizations = 0
        self.last_delta = 0.0
        self.delta = 0.0
        self._saddle: SaddlePointOperator | None = None
        self._half: object | None = None
        self._half_diagonal: list[float] = []
        self._w: SumOperator | None = None

    @_equation("EQ-OPT-IPSPARSE-001")
    def prepare(self, data: _StepData) -> None:
        """Build the operator ``K`` and the block diagonal split preconditioner.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        n, m = self.n, self.m
        terms: list[object] = list(data.parts)
        self._w = SumOperator(terms)  # type: ignore[arg-type]
        h_terms: list[object] = [self._w]
        diag = [0.0] * n
        for part in data.parts:
            d = _diagonal_of(part, n)
            if d is not None:
                diag = [a + b for a, b in zip(diag, d, strict=True)]
        if data.jg is not None:
            sigma = DiagonalOperator(data.sigma_user, name="sigma")
            jg = data.jg
            h_terms.append(
                ComposedOperator([TransposedOperator(jg), sigma, jg])  # type: ignore[arg-type,list-item]
            )
            if isinstance(jg, (CSRMatrix, CSCMatrix)):
                for (cols, vals), s in zip(
                    _rows_of(_as_csr(jg, "the inequality Jacobian")),
                    data.sigma_user,
                    strict=True,
                ):
                    for c, v in zip(cols, vals, strict=True):
                        diag[c] += s * v * v
        if any(v != 0.0 for v in data.sigma_bound):
            h_terms.append(DiagonalOperator(data.sigma_bound, name="bound sigma"))
            diag = [a + b for a, b in zip(diag, data.sigma_bound, strict=True)]
        h_op = SumOperator(h_terms)  # type: ignore[arg-type]
        top = max(diag, default=0.0)
        floor = 1e-8 * top if top > 0.0 else 1.0
        d_h = [v if v > floor else (top if top > 0.0 else 1.0) for v in diag]
        jc = data.jc if data.jc is not None else ZeroOperator(0, n)
        self._saddle = SaddlePointOperator(
            h_op, jc, primal_shift=0.0, dual_shift=self.gamma
        )
        half_diagonal = [1.0 / math.sqrt(v) for v in d_h]
        blocks: list[object] = [DiagonalOperator(half_diagonal)]
        if m:
            d_s = [self.gamma] * m
            if isinstance(data.jc, (CSRMatrix, CSCMatrix)):
                for r, (cols, vals) in enumerate(
                    _rows_of(_as_csr(data.jc, "the equality Jacobian"))
                ):
                    d_s[r] += math.fsum(
                        v * v / d_h[c] for c, v in zip(cols, vals, strict=True)
                    )
            d_s = [v if v > 0.0 else 1.0 for v in d_s]
            half_dual = [1.0 / math.sqrt(v) for v in d_s]
            blocks.append(DiagonalOperator(half_dual))
            half_diagonal = [*half_diagonal, *half_dual]
        self._half_diagonal = half_diagonal
        self._half = (
            blocks[0] if len(blocks) == 1 else BlockDiagonalOperator(blocks)  # type: ignore[arg-type]
        )

    @_equation("EQ-OPT-IPSPARSE-001")
    def factor(self) -> None:
        """Do nothing: no factorization exists on this route.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """

    @_equation("EQ-LINALG-KKT-005")
    @_equation("EQ-OPT-IPSPARSE-001")
    def solve(self, rhs: Vector) -> tuple[Vector, StepSolveRecord]:
        """Solve the reduced system by MINRES with the block preconditioner.

        The step is the MINRES solution, followed by at most three refinement
        steps (a MINRES solve of the residual, kept only if the Euclidean
        residual decreases) when the residual of the system WITHOUT ``gamma``
        (``T z = K z + gamma (0; z_dual)``) is above the tolerance. The record's
        ``converged`` is the test ``relative residual <= residual_tolerance``
        for that residual (the MINRES stop label is not used).

        References:
            [EQ-OPT-IPSPARSE-001], [EQ-LINALG-KKT-005].

        """
        saddle = self._saddle
        assert saddle is not None
        n, gamma = self.n, self.gamma
        rhs_norm = math.hypot(*rhs)

        def run(vector: Sequence[float]) -> tuple[list[float], int]:
            """Solve ``K w = vector`` by MINRES; return ``w`` and the iterations.

            References:
                [EQ-OPT-IPSPARSE-001], [EQ-LINALG-KKT-005].

            """
            out = solve_saddle_point_minres(
                saddle,
                vector[:n],
                vector[n:],
                half_preconditioner=self._half,
                tolerance=self.tolerance,
                residual_tolerance=self.residual_tolerance,
                max_iterations=self.max_iterations,
            )
            return [*out.solution, *out.multipliers], out.krylov.iterations

        def residual(z: Sequence[float]) -> list[float]:
            """Return ``rhs - T z`` for ``T`` the matrix with ``gamma = 0``.

            References:
                [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

            """
            kz = saddle.matvec(z)
            return [
                r - a - (gamma * z[i] if i >= n else 0.0)
                for i, (r, a) in enumerate(zip(rhs, kz, strict=True))
            ]

        def preconditioned_fits(vector: Sequence[float]) -> bool:
            """Return whether ``T vector`` is finite (``T`` is the diagonal half).

            References:
                [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

            """
            return all(
                math.isfinite(d * v)
                for d, v in zip(self._half_diagonal, vector, strict=True)
            )

        if not preconditioned_fits(rhs):
            return (math.nan,) * len(rhs), StepSolveRecord(
                iteration=0,
                route="matrix_free",
                primal_shift=0.0,
                dual_shift=gamma,
                attempts=0,
                inertia=None,
                factor_nnz=0,
                fill_in=0,
                flops=0,
                refinement_steps=0,
                krylov_iterations=0,
                relative_residual=math.inf,
                ordering="",
                converged=False,
            )
        z, iterations = run(rhs)
        res = residual(z)
        best = math.hypot(*res)
        steps = 0
        limit = self.residual_tolerance * rhs_norm
        for _ in range(3):
            if best <= limit or not preconditioned_fits(res):
                break
            dz, more = run(res)
            iterations += more
            candidate = [a + b for a, b in zip(z, dz, strict=True)]
            new = residual(candidate)
            if math.hypot(*new) >= best:
                break
            z, res, best = candidate, new, math.hypot(*new)
            steps += 1
        relative = best / rhs_norm if rhs_norm > 0.0 else 0.0
        record = StepSolveRecord(
            iteration=0,
            route="matrix_free",
            primal_shift=0.0,
            dual_shift=gamma,
            attempts=0,
            inertia=None,
            factor_nnz=0,
            fill_in=0,
            flops=0,
            refinement_steps=steps,
            krylov_iterations=iterations,
            relative_residual=relative,
            ordering="",
            converged=relative <= self.residual_tolerance,
        )
        return tuple(z), record

    @_equation("EQ-OPT-IPSPARSE-001")
    def curvature_violation(self, dx: Vector) -> bool:
        """Return whether ``dx' W dx`` is negative beyond rounding.

        ``W`` is the Hessian of the Lagrangian (the ``Sigma`` terms are
        positive semidefinite by construction). The test is ``dx' W dx <
        -1e-8 ||dx|| ||W dx||``; a declared convex problem must not fail it.

        References:
            [EQ-OPT-IPSPARSE-001]. No equation is evaluated.

        """
        assert self._w is not None
        wdx = self._w.matvec(dx)
        curvature = _dot(dx, wdx)
        bound = _CURVATURE_TOLERANCE * math.sqrt(_dot(dx, dx) * _dot(wdx, wdx))
        return curvature < -bound - 1e-300


# ---------------------------------------------------------------------------
# KKT record
# ---------------------------------------------------------------------------


@_equation("EQ-OPT-NLP-001")
def _kkt_record(
    grad: Vector,
    c: Vector,
    jc: MatrixLike | None,
    lam: Vector,
    g_all: Vector,
    nu: Vector,
    rows: _Rows,
    jg: MatrixLike | None,
) -> NLPKKTResidual:
    """Return the original KKT residuals with unit scales.

    The formulas are those of
    :func:`uncertis.numerics.optimize.constrained.nlp._kkt_from_data` with ``omega = 1``
    and every row and variable scale equal to one (the stationarity vector comes from
    ``rmatvec`` products, no dense Jacobian).

    References:
        [EQ-OPT-NLP-001].

    """
    n = len(grad)
    jc_lam = jc.rmatvec(lam) if jc is not None else (0.0,) * n  # type: ignore[attr-defined]
    jg_nu = rows.rmatvec(jg, nu)
    total = [math.fsum((a, b, d)) for a, b, d in zip(grad, jc_lam, jg_nu, strict=True)]
    weighted = _norm_inf(total)
    gradient_size = _norm_inf(grad)
    l1_nu = math.fsum(abs(v) for v in nu)
    count = len(c) + len(g_all)
    s_d = (
        max(1.0, (math.fsum(abs(v) for v in lam) + l1_nu) / (100.0 * count))
        if count
        else 1.0
    )
    p = len(g_all)
    s_c = max(1.0, l1_nu / (100.0 * p)) if p else 1.0
    sign = max((max(-v, 0.0) for v in nu), default=0.0)
    comp = max((abs(v * w) for v, w in zip(g_all, nu, strict=True)), default=0.0)
    eq_violation = _norm_inf(c)
    in_violation = max((max(v, 0.0) for v in g_all), default=0.0)
    return NLPKKTResidual(
        stationarity=weighted,
        equality_violation=eq_violation,
        inequality_violation=in_violation,
        dual_sign_violation=sign,
        complementarity=comp,
        scaled_stationarity=weighted / s_d,
        scaled_equality=eq_violation,
        scaled_inequality=in_violation,
        scaled_dual_sign=sign / s_d,
        scaled_complementarity=comp / s_c,
        multiplier_scale=s_d,
        complementarity_scale=s_c,
        stationarity_euclidean=math.sqrt(math.fsum(v * v for v in total)),
        scaled_stationarity_relative=weighted / max(1.0, gradient_size),
    )


class _State:
    """The evaluation of the problem at one accepted point.

    References:
        [EQ-OPT-NLP-002]. No equation is evaluated.

    """

    @_equation("EQ-OPT-NLP-002")
    def __init__(
        self,
        x: Vector,
        f: float,
        grad: Vector,
        c: Vector,
        jc: MatrixLike | None,
        g_user: Vector,
        jg: MatrixLike | None,
    ) -> None:
        """Store the values at ``x``.

        References:
            [EQ-OPT-NLP-002]. No equation is evaluated.

        """
        self.x, self.f, self.grad = x, f, grad
        self.c, self.jc, self.g_user, self.jg = c, jc, g_user, jg


@_equation("EQ-OPT-NLP-002")
def _evaluate_values(counted: _Counted, x: Vector) -> tuple[float, Vector, Vector]:
    """Evaluate ``f``, ``c`` and the user ``g`` at ``x``.

    Raises:
        NLPEvaluationError: Outside the domain or non-finite.

    References:
        [EQ-OPT-NLP-002]. No equation is evaluated.

    """
    return (
        counted.objective(x),
        counted.equality_values(x),
        counted.inequality_user_values(x),
    )


@_equation("EQ-OPT-NLP-002")
def _evaluate_all(
    counted: _Counted,
    x: Vector,
    values: tuple[float, Vector, Vector] | None = None,
) -> _State:
    """Evaluate values (unless given), gradient and Jacobians at ``x``.

    Raises:
        NLPEvaluationError: Outside the domain or non-finite.

    References:
        [EQ-OPT-NLP-002]. No equation is evaluated.

    """
    f, c, g = _evaluate_values(counted, x) if values is None else values
    grad = counted.gradient(x)
    jc = counted.equality_jacobian(x)
    jg = counted.inequality_jacobian(x)
    return _State(x, f, grad, c, jc, g, jg)


@_equation("EQ-OPT-NLP-001")
def _empty_result(
    counted: _Counted,
    x: Vector,
    status: str,
    reason: str,
    route: str,
    convex: bool,
) -> SparseInteriorPointResult:
    """Return a result for a run that could not start.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """
    n = counted.n
    return SparseInteriorPointResult(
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
        slacks=(),
        kkt=None,
        barrier_residual=math.nan,
        mu=math.nan,
        counts=counted.counts,
        accepted_steps=0,
        rejected_steps=0,
        dual_resets=0,
        method=f"primal_dual_interior_point_{route}",
        route=route,
        convex_declared=convex,
    )


@_equation("EQ-OPT-IPSPARSE-001")
@_equation("EQ-OPT-NLP-002")
@_equation("EQ-OPT-NLP-003")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Sections 19.2-19.3, Algorithm 19.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the primal-dual barrier iteration. Sparse Jacobian storage and "
        "the library's reduced linear solver are implementation choices."
    ),
)
@_scientific_method(
    "uncertis.minimize_interior_point_sparse",
    operation="numerics.optimize.nlp_minimization",
)
def minimize_interior_point_sparse(  # noqa: C901 - one auditable loop
    problem: SparseNonlinearProblem,
    x0: Sequence[float],
    *,
    route: Literal["sparse_ldl", "matrix_free"] = "sparse_ldl",
    equality_multipliers0: Sequence[float] | None = None,
    inequality_multipliers0: Sequence[float] | None = None,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    mu0: float = 0.1,
    slack_floor: float = 1e-2,
    ordering: OrderingSpec = "rcm",
    dual_regularization: float | None = None,
    linear_tolerance: float = 1e-12,
    linear_residual_tolerance: float = 1e-8,
    linear_max_iterations: int | None = None,
    activity_tolerance: float = 1e-3,
    kkt_factorization: KKTFactorization | None = None,
) -> SparseInteriorPointResult:
    """Minimize a :class:`SparseNonlinearProblem` by a primal-dual barrier method.

    See the module text for the two routes. The returned multipliers follow
    ``L = f + lambda'c + nu'g`` with ``nu >= 0``; everything is in the units of
    the problem (no scaling).

    Args:
        problem: The problem (exact Hessian callbacks required).
        x0: Start (may violate the constraints; must be inside the domain of
            the objective and the constraints).
        route: ``"sparse_ldl"`` (sparse entries needed, any problem) or
            ``"matrix_free"`` (operators; ``problem.convex`` must be true).
        equality_multipliers0: Initial ``lambda`` (default zeros).
        inequality_multipliers0: Initial ``nu`` of the user rows (default
            ones; must be positive).
        tolerance: Bound on every SCALED original KKT component.
        max_iterations: Maximum number of iterations (accepted or not).
        mu0: Initial barrier parameter.
        slack_floor: Smallest initial slack.
        ordering: Ordering of the first factorization of ``"sparse_ldl"``
            (``"rcm"``, ``"min_degree"``, ``"natural"`` or a permutation); the
            permutation found is reused by the later factorizations.
        dual_regularization: The static ``gamma`` of the reduced matrix. The
            default is ``1e-10 max(1, max |Jc|)^2`` for ``"sparse_ldl"``
            (``gamma`` must be positive there) and ``0`` for
            ``"matrix_free"``.
        linear_tolerance: MINRES tolerance of the matrix-free route.
        linear_residual_tolerance: Acceptance bound of the matrix-free route
            for the relative residual of the original system.
        linear_max_iterations: MINRES iteration cap (default ``2 (n + m)``).
        activity_tolerance: Threshold of the active-set lists.
        kkt_factorization: A factorization for problems with a structure of their
            own, used in place of the general one on the route ``"sparse_ldl"``.
            It gets the matrix ``[H + delta I, Jc'; Jc, 0]`` with both triangles
            and ``n``, and returns an object with ``solve(rhs)``, or ``None``
            when the inertia is not ``(n, m, 0)``; ``delta`` is then raised.

    Returns:
        A :class:`SparseInteriorPointResult` with the last valid iterate (never
        an iterate from a rejected trial).

    Raises:
        ValueError: On an invalid argument or a wrong callback shape.
        TypeError: If ``max_iterations`` is not an integer.

    Equation:
        [EQ-OPT-IPSPARSE-001].

    References:
        [EQ-OPT-NLP-002], [EQ-OPT-NLP-003], [EQ-OPT-IPSPARSE-001],
        [REF-NOCEDAL-WRIGHT-2006].

    """
    if linear_max_iterations is not None:
        integer_at_least(linear_max_iterations, "linear_max_iterations", 0)
    known_number(activity_tolerance, "activity_tolerance")
    if route not in _ROUTES:
        raise ValueError("route must be 'sparse_ldl' or 'matrix_free'")
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError("tolerance must be positive and finite")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not (math.isfinite(mu0) and mu0 > 0.0):
        raise ValueError("mu0 must be positive and finite")
    if not (math.isfinite(slack_floor) and slack_floor > 0.0):
        raise ValueError("slack_floor must be positive and finite")
    if not (math.isfinite(linear_tolerance) and linear_tolerance > 0.0):
        raise ValueError("linear_tolerance must be positive and finite")
    if not (
        math.isfinite(linear_residual_tolerance) and linear_residual_tolerance > 0.0
    ):
        raise ValueError("linear_residual_tolerance must be positive and finite")
    if dual_regularization is not None and not (
        math.isfinite(dual_regularization) and dual_regularization >= 0.0
    ):
        raise ValueError("dual_regularization must be finite and nonnegative")
    n = problem.dimension
    start = tuple(float(v) for v in x0)
    if len(start) != n or not all(math.isfinite(v) for v in start):
        raise ValueError("x0 must be finite with length dimension")
    counted = _Counted(problem)
    m, p_user, p = counted.m, counted.p_user, counted.p
    convex = problem.convex
    if not problem.has_exact_hessian:
        return _empty_result(
            counted,
            start,
            "unsupported",
            "exact Hessian callbacks missing",
            route,
            convex,
        )
    if route == "matrix_free" and not convex:
        return _empty_result(
            counted,
            start,
            "unsupported",
            "the matrix-free route knows no inertia and accepts only problems "
            "declared convex (convex=True)",
            route,
            convex,
        )
    lam0 = (
        (0.0,) * m
        if equality_multipliers0 is None
        else tuple(float(v) for v in equality_multipliers0)
    )
    given_nu0 = (
        None
        if inequality_multipliers0 is None
        else tuple(float(v) for v in inequality_multipliers0)
    )
    nu0 = (1.0,) * p_user if given_nu0 is None else given_nu0
    if len(lam0) != m or len(nu0) != p_user:
        raise ValueError("initial multipliers must match the constraint blocks")
    if any(not (math.isfinite(v) and v > 0.0) for v in nu0):
        raise ValueError("initial inequality multipliers must be positive")
    if kkt_factorization is not None and route != "sparse_ldl":
        raise ValueError("kkt_factorization belongs to the route 'sparse_ldl'")
    if (
        route == "sparse_ldl"
        and dual_regularization == 0.0
        and m > 0
        and kkt_factorization is None
    ):
        raise ValueError(
            "the sparse_ldl route needs dual_regularization > 0 with equality rows"
        )

    try:
        state = _evaluate_all(counted, start)
    except NLPEvaluationError as error:
        return _empty_result(
            counted,
            start,
            "nonfinite",
            f"start is not evaluable: {error}",
            route,
            convex,
        )
    except BudgetExhaustedError:
        return _empty_result(
            counted,
            start,
            "budget_exhausted",
            "budget exhausted at the start",
            route,
            convex,
        )

    # A small objective is measured in a power of two. A start where f and its
    # gradient vanish says nothing about their size, which is then measured at
    # the first stationary point.
    size = objective_size(state.f, state.grad, start)
    unit = ObjectiveUnit.of(size)
    counted.unit = unit
    state.f, state.grad = unit.scaled(state.f), unit.scaled_vector(state.grad)
    lam0 = unit.scaled_vector(lam0)
    if given_nu0 is not None:
        nu0 = unit.scaled_vector(nu0)

    rows = _Rows(counted)
    labels = (
        *(f"g[{i}]" for i in range(p_user)),
        *(f"upper[{j}]" for j in counted.upper_index),
        *(f"lower[{j}]" for j in counted.lower_index),
    )
    if dual_regularization is not None:
        gamma = dual_regularization
    elif route == "sparse_ldl" and m:
        largest = 0.0
        if state.jc is not None:
            try:
                largest = max(
                    (abs(v) for v in _as_csr(state.jc, "the equality Jacobian").data),
                    default=0.0,
                )
            except _Unsupported:
                largest = 1.0
        gamma = _DUAL_REGULARIZATION * max(1.0, largest) ** 2
    else:
        gamma = 0.0
    system: _SparseLDLSystem | _MatrixFreeSystem
    if kkt_factorization is not None:
        gamma = 0.0
        system = _StructuredSystem(
            n, m, kkt_factorization, linear_residual_tolerance
        )
    elif route == "sparse_ldl":
        system = _SparseLDLSystem(n, m, ordering, gamma, linear_residual_tolerance)
    else:
        system = _MatrixFreeSystem(
            n,
            m,
            gamma,
            linear_tolerance,
            linear_residual_tolerance,
            linear_max_iterations,
        )

    g_all0 = rows.values(state.g_user, state.x)
    s = tuple(max(-v, slack_floor) for v in g_all0)
    lam = lam0
    nu_user0 = (1.0,) * p_user if given_nu0 is None else nu0
    nu = (*nu_user0, *((1.0,) * (p - p_user)))
    mu = mu0
    mu_min = tolerance / 10.0
    rho = 1.0
    history: list[BarrierRecord] = []
    solves: list[StepSolveRecord] = []
    accepted = rejected = resets = 0
    status = "max_iterations"
    reason = "iteration limit reached"
    reset_pending = False
    g_all = g_all0
    kkt = _kkt_record(state.grad, state.c, state.jc, lam, g_all, nu, rows, state.jg)
    barrier = math.inf
    iteration = 0
    linear_solves = 0
    krylov_total = 0
    try:
        while True:
            g_all = rows.values(state.g_user, state.x)
            kkt = _kkt_record(
                state.grad, state.c, state.jc, lam, g_all, nu, rows, state.jg
            )
            barrier = _barrier_error(kkt, state.c, g_all, s, nu, mu)
            if kkt.max_scaled <= tolerance and size == 0.0:
                size = objective_size(state.f, state.grad, state.x)
                unit = ObjectiveUnit.of(size)
                if unit is not UNIT_ONE:
                    counted.unit = unit
                    state.f = unit.scaled(state.f)
                    state.grad = unit.scaled_vector(state.grad)
                    lam, nu = unit.scaled_vector(lam), unit.scaled_vector(nu)
                    mu = mu0
                    continue
            if kkt.max_scaled <= tolerance:
                status, reason = (
                    "converged",
                    "scaled KKT residual within tolerance (first-order "
                    "conditions only; no second-order condition is checked)",
                )
                break
            if iteration >= max_iterations:
                break
            while barrier <= _KAPPA_EPSILON * mu and mu > mu_min:
                mu = max(mu_min, min(0.2 * mu, mu**1.5))
                barrier = _barrier_error(kkt, state.c, g_all, s, nu, mu)
            iteration += 1
            if reset_pending:
                nu = tuple(mu / v for v in s)
                resets += 1
            try:
                parts = counted.hessian_parts(state.x, lam, nu[:p_user])
            except NLPEvaluationError as error:
                status, reason = "nonfinite", f"Hessian not evaluable: {error}"
                break
            sigma = tuple(a / b for a, b in zip(nu, s, strict=True))
            sigma_bound = [0.0] * n
            k = p_user
            for j in counted.upper_index:
                sigma_bound[j] += sigma[k]
                k += 1
            for j in counted.lower_index:
                sigma_bound[j] += sigma[k]
                k += 1
            data = _StepData(
                parts, state.jc, state.jg, sigma[:p_user], tuple(sigma_bound)
            )
            try:
                system.prepare(data)
                system.factor()
                if system.delta > 0.0:
                    # as the dense method: remembered after every factorization
                    # that used a shift, accepted step or not
                    system.last_delta = system.delta
            except _Unsupported as error:
                status, reason = "unsupported", str(error)
                break
            except _Breakdown as error:
                status, reason = "singular", str(error)
                break
            except ValueError as error:
                status, reason = "invalid_structure", str(error)
                break
            rd = tuple(
                math.fsum(t)
                for t in zip(
                    state.grad,
                    state.jc.rmatvec(lam) if state.jc is not None else (0.0,) * n,  # type: ignore[attr-defined]
                    rows.rmatvec(state.jg, nu),
                    strict=True,
                )
            )
            weights = tuple(
                (a * b + mu) / c for a, b, c in zip(nu, g_all, s, strict=True)
            )
            correction = rows.rmatvec(state.jg, weights)
            rhs = (
                *(-a - b for a, b in zip(rd, correction, strict=True)),
                *(-v for v in state.c),
            )
            solution, record = system.solve(rhs)
            linear_solves += 1
            krylov_total += record.krylov_iterations
            record = replace(record, iteration=iteration)
            solves.append(record)
            if not all(math.isfinite(v) for v in solution):
                status, reason = "nonfinite", "the Newton step is not finite"
                break
            if not record.converged:
                status, reason = (
                    "stagnation",
                    "the linear solve did not meet its residual test: relative "
                    f"residual {record.relative_residual:.3e} of the system "
                    "without gamma after "
                    + (
                        f"{record.krylov_iterations} Krylov iterations"
                        if record.route == "matrix_free"
                        else f"{record.refinement_steps} refinement steps (the "
                        "step would only solve the regularized system; a "
                        "rank-deficient or inconsistent Jc is the usual cause)"
                    ),
                )
                break
            dx, dlam = solution[:n], solution[n:]
            if system.curvature_violation(dx):
                raise _NotConvex
            r_g = tuple(a + b for a, b in zip(g_all, s, strict=True))
            jg_dx = rows.matvec(state.jg, dx)
            ds = tuple(-a - b for a, b in zip(r_g, jg_dx, strict=True))
            dnu = tuple(
                -((a * b - mu) + a_nu * c) / a
                for a, b, a_nu, c in zip(s, nu, nu, ds, strict=True)
            )
            tau = max(0.99, 1.0 - mu)
            alpha_p = _bound_step(s, ds, tau)
            alpha_d = _bound_step(nu, dnu, tau)
            theta0 = _norm1(state.c) + _norm1(r_g)
            jc_dx = state.jc.matvec(dx) if state.jc is not None else ()  # type: ignore[attr-defined]
            theta_lin = _norm1(
                tuple(a + b for a, b in zip(state.c, jc_dx, strict=True))
            )
            theta_dec = _norm1(state.c) + _norm1(r_g) - theta_lin
            q = _dot(state.grad, dx) - mu * math.fsum(
                a / b for a, b in zip(ds, s, strict=True)
            )
            if theta_dec > 1e-14 and q > 0.0:
                rho = max(rho, 1.1 * q / (0.9 * theta_dec))
            model = _merit_model(q, rho, theta_dec)
            non_descent = model >= 0.0 and _norm_inf(dx) > 1e-12 * (
                1.0 + _norm_inf(state.x)
            )
            phi0 = state.f - mu * math.fsum(math.log(v) for v in s) + rho * theta0
            noise = 16.0 * _EPS * max(1.0, abs(phi0))
            alpha = alpha_p
            trials = 0
            accepted_state: _State | None = None
            new_s = s
            while not non_descent and alpha >= _MIN_STEP and trials < _MAX_TRIALS:
                trials += 1
                trial_x = tuple(a + alpha * b for a, b in zip(state.x, dx, strict=True))
                trial_s = tuple(a + alpha * b for a, b in zip(s, ds, strict=True))
                try:
                    values = _evaluate_values(counted, trial_x)
                except NLPEvaluationError:
                    rejected += 1
                    alpha *= 0.5
                    continue
                gt = rows.values(values[2], trial_x)
                theta = _norm1(values[1]) + _norm1(
                    tuple(a + b for a, b in zip(gt, trial_s, strict=True))
                )
                phi = (
                    values[0]
                    - mu * math.fsum(math.log(v) for v in trial_s)
                    + rho * theta
                )
                if phi <= phi0 + _MERIT_ETA * alpha * model + noise:
                    try:
                        accepted_state = _evaluate_all(counted, trial_x, values)
                    except NLPEvaluationError:
                        rejected += 1
                        alpha *= 0.5
                        continue
                    new_s = trial_s
                    break
                rejected += 1
                alpha *= 0.5
            if accepted_state is None:
                history.append(
                    BarrierRecord(
                        iteration,
                        mu,
                        barrier,
                        kkt.max_scaled,
                        state.f,
                        theta0,
                        0.0,
                        0.0,
                        record.primal_shift,
                        record.dual_shift,
                        trials,
                        False,
                    )
                )
                if reset_pending:
                    status, reason = (
                        "stagnation",
                        "no descent step after a dual reset"
                        if non_descent
                        else "line search failed after a dual reset",
                    )
                    break
                reset_pending = True
                continue
            reset_pending = False
            history.append(
                BarrierRecord(
                    iteration,
                    mu,
                    barrier,
                    kkt.max_scaled,
                    state.f,
                    theta0,
                    alpha,
                    alpha_d,
                    record.primal_shift,
                    record.dual_shift,
                    trials,
                    True,
                )
            )
            state = accepted_state
            s = new_s
            lam = tuple(a + alpha * b for a, b in zip(lam, dlam, strict=True))
            nu = tuple(
                min(
                    max(a + alpha_d * b, mu / (_KAPPA_SIGMA * v)), _KAPPA_SIGMA * mu / v
                )
                for a, b, v in zip(nu, dnu, s, strict=True)
            )
            accepted += 1
    except BudgetExhaustedError:
        status, reason = "budget_exhausted", "evaluation budget exhausted"
    except _NotConvex:
        status, reason = (
            "invalid_structure",
            "negative curvature dx' W dx along a Newton step contradicts convex=True",
        )
    g_all = rows.values(state.g_user, state.x)
    kkt = _kkt_record(state.grad, state.c, state.jc, lam, g_all, nu, rows, state.jg)
    barrier = _barrier_error(kkt, state.c, g_all, s, nu, mu)
    infeasibility = max(kkt.scaled_equality, kkt.scaled_inequality)
    if status == "converged" and not (kkt.max_scaled <= tolerance):
        status, reason = "stagnation", "original KKT residual not within tolerance"
    elif status == "stagnation" and infeasibility <= tolerance:
        if kkt.max_scaled <= unit.stall_tolerance(tolerance):
            status, reason = "converged", STALL_NOTE

    upper = [0.0] * n
    lower = [0.0] * n
    ub = p_user
    for j in counted.upper_index:
        upper[j] = nu[ub]
        ub += 1
    for j in counted.lower_index:
        lower[j] = nu[ub]
        ub += 1
    strong: list[str] = []
    weak: list[str] = []
    for label, value, multiplier in zip(labels, g_all, nu, strict=True):
        if value >= -activity_tolerance:
            (strong if multiplier > activity_tolerance else weak).append(label)
    shifts = [r.primal_shift for r in solves]
    kkt = _kkt_in_callers_unit(kkt, unit)
    return SparseInteriorPointResult(
        x=state.x,
        value=unit.physical(state.f),
        gradient_norm=kkt.stationarity_euclidean,
        iterations=accepted,
        evaluations=counted.counts.total,
        converged=status == "converged",
        message=reason,
        status=status,
        stop_reason=_STOP_LABELS[status],
        equality_multipliers=unit.physical_vector(lam),
        inequality_multipliers=unit.physical_vector(nu[:p_user]),
        lower_multipliers=unit.physical_vector(lower),
        upper_multipliers=unit.physical_vector(upper),
        slacks=s,
        kkt=kkt,
        barrier_residual=barrier,
        mu=mu,
        counts=counted.counts,
        accepted_steps=accepted,
        rejected_steps=rejected,
        dual_resets=resets,
        history=tuple(
            replace(record, objective=unit.physical(record.objective))
            for record in history
        ),
        objective_scale=unit.factor,
        diagnostics=None,
        certificate=None,
        infeasibility=infeasibility,
        method=f"primal_dual_interior_point_{route}",
        route=route,
        convex_declared=convex,
        solves=tuple(solves),
        factorizations=system.factorizations,
        linear_solves=linear_solves,
        krylov_iterations=krylov_total,
        inertia_corrections=sum(1 for v in shifts if v > 0.0),
        max_primal_shift=max(shifts, default=0.0),
        dual_regularization=gamma,
        active_inequalities=tuple(strong),
        weakly_active=tuple(weak),
    )
