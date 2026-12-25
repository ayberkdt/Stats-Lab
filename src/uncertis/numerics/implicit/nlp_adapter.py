"""Adapter from a nonlinear-program result to the map of its solution derivative.

:func:`uncertis.numerics.kkt_solution_map` differentiates a KKT point of
``min f(x, theta)`` subject to ``c(x, theta) = 0`` and ``g(x, theta) <= 0``.
This module builds its inputs from a nonlinear program in the form of
``uncertis.numerics.optimize.NonlinearProblem`` (the objective and constraint
blocks and the bounds ``l <= x <= u``) and the ``NLPResult`` of a solver, and
refuses, with a named reason, every result that must not be differentiated.
Nothing here is bound to one optimizer: the problem and the result are read
through the structural protocols :class:`NLPProblemLike` and
:class:`NLPResultLike` (the layer of ``numerics`` may not import
``optimization``), and any object with those attributes is accepted.

The parameter. The caller describes the problem family by a
:class:`ParametricNLP`: a function ``build(theta)`` that returns the problem
at ``theta`` and callbacks for the parameter derivatives. With ``x`` the
primal point, ``theta`` the parameters (length ``p``), ``w`` a weight vector
(the multipliers) the callbacks and their shapes are

* ``gradient_theta(x, theta) -> n x p``: ``d (grad_x f) / d theta``;
* ``equality_theta(x, theta) -> m x p``: ``d c / d theta`` (``None``: ``c``
  does not depend on ``theta``);
* ``inequality_theta(x, theta) -> q x p``: ``d g / d theta`` of the user rows
  (``None``: ``g`` does not depend on ``theta``);
* ``equality_mixed(x, w, theta) -> n x p``: ``d (Jc(x, theta)' w) / d theta``
  at a fixed ``w`` of length ``m`` (``None``: the Jacobian of ``c`` does not
  depend on ``theta``);
* ``inequality_mixed(x, w, theta) -> n x p``: the same for ``Jg`` and ``w``
  of length ``q``.

The bounds do not depend on ``theta``. The derivative of the Lagrangian
gradient passed to the solution map is the sum
``gradient_theta + equality_mixed(x, lambda) + inequality_mixed(x, nu)``
[EQ-IMPL-NLP-001]; forgetting the two mixed terms differentiates another
problem, and :func:`check_parameter_derivatives` and :func:`resolve_check`
catch that.

Gates (every refusal carries a status of the common list and a reason code):

* ``"not_converged"``: the solver status is not ``"converged"`` (the status
  is propagated; a status that says converged with ``converged = False`` is
  ``"invalid_structure"``);
* ``"nonfinite_result"`` / ``"nonfinite_products"``: a NaN or infinity in the
  result or in a callback value (status ``"nonfinite"``);
* ``"no_exact_hessian"``: the exact Lagrangian Hessian does not exist
  (``"unsupported"``: it is never replaced by an approximation);
* ``"multiplier_sign"``: an inequality or bound multiplier is negative beyond
  ``sign_tolerance`` in the scaled units (``"invalid_structure"``);
* ``"kkt_residual"``: the KKT residual recomputed here from fresh evaluations
  exceeds ``kkt_threshold`` (``"unsupported"``);
* ``"weakly_active"``: a row has a scaled primal margin ``-g t`` and a scaled
  dual margin ``omega nu / t`` that are both at most ``margin_tolerance``,
  or both above it with a KKT product within the threshold (an unresolved
  row) (``"nondifferentiable"``) [EQ-IMPL-NLP-002];
* ``"map_<status>"``: the solution map refused (singular KKT matrix, a
  second-order condition that fails, a breakdown, and so on).

The derivative is the derivative of the mathematical local solution map under
the assumptions of :mod:`uncertis.numerics.implicit.kkt`; it is not
the derivative of the iterations of the solver, and the result of a solver
that stopped at a loose tolerance is refused or differentiated only to that
accuracy. Batched directions (:meth:`NLPSolutionMap.jvp_many`,
:meth:`NLPSolutionMap.vjp_many`) reuse the one factorization of the KKT
matrix made when the map was built; :class:`AdapterCounts` reports the
factorizations and the linear solves apart from the evaluations of the
problem callbacks (a tangent or adjoint costs solves and no evaluation).

Common pitfalls:
    - A result whose ``equality_scales`` and ``inequality_scales`` are empty
      is read with the problem's own scales; pass the result of the solver
      that used ``constraint_scaling="row_norm"`` unchanged, since its scales
      are part of the record.
    - ``margin_tolerance`` is in scaled units and must be at least the
      accuracy of the solver: a weakly active constraint that a loose solve
      leaves with a multiplier of ``1e-7`` is classified active at
      ``margin_tolerance = 1e-8`` and weakly active at the default ``1e-6``.
    - ``jvp_many`` and ``vjp_many`` differentiate the same map: the first is
      the better route for few parameters, the second for few outputs.

Experimental: the module is new and registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-IMPL-NLP-001], [EQ-IMPL-NLP-002], [EQ-IMPL-NLP-003],
    [EQ-IMPL-KKT-001], [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, known_number
from uncertis.numerics.implicit._shared import is_sequence as _is_sequence
from uncertis.numerics.implicit.kkt import (
    FINITE_DIFFERENCE_STEPS,
    SOLUTION_DERIVATIVE_TOLERANCE,
    DotTestResult,
    FiniteDifferenceStudy,
    KKTPoint,
    KKTSolutionMap,
    ParametricKKTProblem,
    SolutionAdjoint,
    SolutionDerivativeCertificate,
    SolutionDerivativeInputError,
    SolutionTangent,
    finite_difference_study,
    kkt_solution_map,
)

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]

NLP_KKT_THRESHOLD = 1e-6
NLP_SIGN_TOLERANCE = 1e-8
NLP_MARGIN_TOLERANCE = 1e-6

_CONVERGED = "converged"

__all__ = [
    "NLP_KKT_THRESHOLD",
    "NLP_MARGIN_TOLERANCE",
    "NLP_SIGN_TOLERANCE",
    "AdapterCounts",
    "BatchedAdjoints",
    "BatchedTangents",
    "NLPBlockLike",
    "NLPGateReport",
    "NLPGoal",
    "NLPProblemLike",
    "NLPResultLike",
    "NLPSolutionAdjoint",
    "NLPSolutionMap",
    "NLPSolutionTangent",
    "ParameterDerivativeCheck",
    "ParametricNLP",
    "PrimalJacobian",
    "ResolveCheck",
    "ScaledKKTRecord",
    "check_parameter_derivatives",
    "nlp_solution_map",
    "resolve_check",
]


# ---------------------------------------------------------------------------
# Structural protocols of the problem and the result
# ---------------------------------------------------------------------------


class NLPBlockLike(Protocol):
    """A block of constraint rows, as ``ConstraintBlock`` of ``optimization``.

    References:
        [EQ-IMPL-NLP-001]. No equation is evaluated.

    """

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def size(self) -> int:
        """Return the number of rows.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def value(self) -> Callable[[Vector], Sequence[float]]:
        """Return the value callback ``x -> c(x)``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def jacobian(self) -> Callable[[Vector], Sequence[Sequence[float]]] | None:
        """Return the dense Jacobian callback or ``None``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def jvp(self) -> Callable[[Vector, Vector], Sequence[float]] | None:
        """Return the Jacobian-vector callback or ``None``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def vjp(self) -> Callable[[Vector, Vector], Sequence[float]] | None:
        """Return the transposed-vector callback or ``None``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def scale(self) -> Sequence[float] | None:
        """Return the row scales or ``None``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...


class NLPProblemLike(Protocol):
    """A nonlinear program, as ``NonlinearProblem`` of ``optimization``.

    References:
        [EQ-IMPL-NLP-001]. No equation is evaluated.

    """

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def dimension(self) -> int:
        """Return ``n``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def gradient(self) -> Callable[[Vector], Sequence[float]]:
        """Return ``x -> grad f(x)``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def equality(self) -> NLPBlockLike | None:
        """Return the equality block or ``None``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def inequality(self) -> NLPBlockLike | None:
        """Return the inequality block or ``None``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def lower(self) -> Sequence[float] | None:
        """Return the lower bounds (``-inf`` for none).

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def upper(self) -> Sequence[float] | None:
        """Return the upper bounds (``+inf`` for none).

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def variable_scale(self) -> Sequence[float] | None:
        """Return the variable scales.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def objective_scale(self) -> float:
        """Return the objective scale ``omega``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def has_exact_hessian(self) -> bool:
        """Return whether the exact Lagrangian Hessian exists.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @_equation("EQ-IMPL-NLP-001")
    def lagrangian_hessian(
        self,
        x: Sequence[float],
        equality_multipliers: Sequence[float] = (),
        inequality_multipliers: Sequence[float] = (),
    ) -> Sequence[Sequence[float]]:
        """Return ``grad^2 f + sum lambda_i grad^2 c_i + sum nu_i grad^2 g_i``.

        Args:
            x: Point.
            equality_multipliers: ``lambda``.
            inequality_multipliers: ``nu`` of the user rows.

        Returns:
            The ``n x n`` matrix.

        References:
            [EQ-IMPL-NLP-001].

        """
        ...


class NLPResultLike(Protocol):
    """A solver result, as ``NLPResult`` of ``optimization``.

    References:
        [EQ-IMPL-NLP-001]. No equation is evaluated.

    """

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def status(self) -> str:
        """Return the status of the common list.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def converged(self) -> bool:
        """Return the convergence flag.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def x(self) -> Sequence[float]:
        """Return the primal point.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def equality_multipliers(self) -> Sequence[float]:
        """Return ``lambda``.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def inequality_multipliers(self) -> Sequence[float]:
        """Return ``nu`` of the user inequality rows.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def lower_multipliers(self) -> Sequence[float]:
        """Return ``nu_lo`` (length ``n``).

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def upper_multipliers(self) -> Sequence[float]:
        """Return ``nu_up`` (length ``n``).

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def equality_scales(self) -> Sequence[float]:
        """Return the equality row scales used by the solve (may be empty).

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...

    @property
    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def inequality_scales(self) -> Sequence[float]:
        """Return the stacked inequality row scales (may be empty).

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        ...


# ---------------------------------------------------------------------------
# User description of the parameter dependence
# ---------------------------------------------------------------------------

ThetaMatrix = Callable[[Vector, Vector], Sequence[Sequence[float]]]
MixedMatrix = Callable[[Vector, Vector, Vector], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class ParametricNLP:
    """A family of nonlinear programs indexed by a parameter vector.

    Attributes:
        build: ``theta -> problem``, the problem at ``theta``.
        parameter_size: ``p``.
        gradient_theta: ``(x, theta) -> d (grad_x f) / d theta`` (``n x p``).
        equality_theta: ``(x, theta) -> d c / d theta`` (``m x p``) or
            ``None`` if ``c`` does not depend on ``theta``.
        inequality_theta: ``(x, theta) -> d g / d theta`` (``q x p``, user
            rows) or ``None``.
        equality_mixed: ``(x, w, theta) -> d (Jc' w) / d theta`` (``n x p``)
            at fixed ``w`` or ``None`` if ``Jc`` does not depend on ``theta``.
        inequality_mixed: The same for ``Jg``.

    References:
        [EQ-IMPL-NLP-001].

    """

    build: Callable[[Vector], NLPProblemLike]
    parameter_size: int
    gradient_theta: ThetaMatrix
    equality_theta: ThetaMatrix | None = None
    inequality_theta: ThetaMatrix | None = None
    equality_mixed: MixedMatrix | None = None
    inequality_mixed: MixedMatrix | None = None


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScaledKKTRecord:
    """KKT residuals of the result recomputed from fresh evaluations.

    The unscaled values are in the units of the problem; the scaled ones follow the
    convention of ``uncertis.numerics.optimize.constrained.nlp`` (row scales ``t``,
    objective scale ``omega``, multiplier scales ``s_d`` and ``s_c``), so that they can
    be compared with ``nlp_kkt_residual``.

    Attributes:
        stationarity: ``|grad f + Jc'lambda + Jg'nu|_inf`` over all rows.
        equality_violation: ``|c|_inf``.
        inequality_violation: ``max(0, g)`` over the stacked rows.
        dual_sign_violation: ``max(0, -nu)``.
        complementarity: ``max |nu g|``.
        scaled_stationarity: Stationarity divided by the multiplier scale.
        scaled_stationarity_relative: Gradient-relative scaled stationarity.
        scaled_equality: ``max t |c|``.
        scaled_inequality: ``max t [g]_+``.
        scaled_dual_sign: ``max [-nu_hat]_+ / s_d``.
        scaled_complementarity: ``max |nu_hat t g| / s_c``.
        max_scaled: The largest scaled component (``nan`` if any is).

    References:
        [EQ-IMPL-NLP-002].

    """

    stationarity: float
    equality_violation: float
    inequality_violation: float
    dual_sign_violation: float
    complementarity: float
    scaled_stationarity: float
    scaled_stationarity_relative: float
    scaled_equality: float
    scaled_inequality: float
    scaled_dual_sign: float
    scaled_complementarity: float
    max_scaled: float


@dataclass(frozen=True)
class NLPGateReport:
    """Evidence of the gates of an adapter call.

    Attributes:
        result_status: ``status`` of the solver result.
        kkt: Recomputed residuals (``None`` if a gate before them refused).
        reported_kkt: ``max_scaled`` of the solver's own record if it has one.
        min_scaled_multiplier: Smallest scaled inequality or bound multiplier
            ``omega nu / t`` (``None`` without inequality rows).
        active: Labels (``"g[i]"``, ``"upper[j]"``, ``"lower[j]"``) of rows
            that are strictly active.
        inactive: Labels of strictly inactive rows.
        weakly_active: Labels of rows with both margins below the thresholds.
        primal_margins: Scaled ``-g t`` of every stacked row.
        dual_margins: Scaled ``omega nu / t`` of every stacked row.
        kkt_threshold: Threshold of the recomputed KKT residual.
        sign_tolerance: Threshold of the multiplier sign.
        margin_tolerance: Threshold of both scaled margins.

    References:
        [EQ-IMPL-NLP-002].

    """

    result_status: str
    kkt: ScaledKKTRecord | None = None
    reported_kkt: float | None = None
    min_scaled_multiplier: float | None = None
    active: tuple[str, ...] = ()
    inactive: tuple[str, ...] = ()
    weakly_active: tuple[str, ...] = ()
    primal_margins: tuple[float, ...] = ()
    dual_margins: tuple[float, ...] = ()
    kkt_threshold: float = NLP_KKT_THRESHOLD
    sign_tolerance: float = NLP_SIGN_TOLERANCE
    margin_tolerance: float = NLP_MARGIN_TOLERANCE


@dataclass(frozen=True)
class AdapterCounts:
    """Linear-algebra counts apart from evaluations of the problem callbacks.

    Attributes:
        factorizations: Factorizations of the KKT matrix so far (one per map).
        solves: Linear solves with the factors, refinement included.
        auxiliary_solves: Solves of the condition estimate and the Newton test.
        gradient: Gradient evaluations (all made when the map was built).
        constraint_values: Constraint value evaluations.
        jacobian: Dense Jacobian callbacks.
        products: Jacobian-vector or transposed-vector callbacks.
        hessian: Lagrangian Hessian evaluations.
        parameter_callbacks: Calls of the user's parameter-derivative
            callbacks.

    References:
        [EQ-IMPL-NLP-003].

    """

    factorizations: int
    solves: int
    auxiliary_solves: int
    gradient: int
    constraint_values: int
    jacobian: int
    products: int
    hessian: int
    parameter_callbacks: int

    @property
    @_equation("EQ-IMPL-NLP-003")
    def evaluations(self) -> int:
        """Return the total number of problem-callback evaluations.

        Returns:
            Gradient, constraint, Jacobian, product, Hessian and parameter
            callback calls together (never solves).

        References:
            [EQ-IMPL-NLP-003]. No equation is evaluated.

        """
        return (
            self.gradient
            + self.constraint_values
            + self.jacobian
            + self.products
            + self.hessian
            + self.parameter_callbacks
        )


@dataclass(frozen=True)
class NLPSolutionTangent:
    """Tangent of the solution along a parameter direction, in the NLP layout.

    Attributes:
        status: ``"converged"`` or a refusal status.
        reason: Empty or the cause.
        dx: Derivative of the primal point.
        dequality_multipliers: Derivative of ``lambda``.
        dinequality_multipliers: Derivative of ``nu`` of the user rows (zero
            for inactive rows).
        dlower_multipliers: Derivative of ``nu_lo`` (length ``n``).
        dupper_multipliers: Derivative of ``nu_up`` (length ``n``).
        certificate: Evidence of the solution map.

    References:
        [EQ-IMPL-KKT-001].

    """

    status: str
    reason: str
    dx: Vector | None
    dequality_multipliers: Vector | None
    dinequality_multipliers: Vector | None
    dlower_multipliers: Vector | None
    dupper_multipliers: Vector | None
    certificate: SolutionDerivativeCertificate


@dataclass(frozen=True)
class NLPGoal:
    """Partial derivatives of an outer goal in the NLP layout.

    Attributes:
        x: ``Q_x`` (length ``n``).
        equality: ``Q_lambda`` (length ``m``) or ``None`` for zeros.
        inequality: ``Q_nu`` of the user rows (length ``q``) or ``None``.
        lower: ``Q_nu_lo`` (length ``n``) or ``None``; entries of infinite
            bounds are ignored.
        upper: ``Q_nu_up`` (length ``n``) or ``None``.
        theta: Explicit ``Q_theta`` (length ``p``) or ``None``.

    References:
        [EQ-IMPL-KKT-002].

    """

    x: Sequence[float]
    equality: Sequence[float] | None = None
    inequality: Sequence[float] | None = None
    lower: Sequence[float] | None = None
    upper: Sequence[float] | None = None
    theta: Sequence[float] | None = None


@dataclass(frozen=True)
class NLPSolutionAdjoint:
    """Gradient of an outer goal through the solution map.

    Attributes:
        status: ``"converged"`` or a refusal status.
        reason: Empty or the cause.
        gradient: ``Q_theta - R_theta' a`` (length ``p``) or ``None``.
        adjoint: The adjoint vector ``a`` of the stacked layout or ``None``.
        certificate: Evidence of the solution map.

    References:
        [EQ-IMPL-KKT-002].

    """

    status: str
    reason: str
    gradient: Vector | None
    adjoint: Vector | None
    certificate: SolutionDerivativeCertificate


@dataclass(frozen=True)
class BatchedTangents:
    """Tangents along several directions from one factorization.

    Attributes:
        status: ``"converged"`` if every tangent is, else the first failure.
        reason: Empty or the cause of that failure.
        tangents: One record per direction, in the order given.
        factorizations: Factorizations made by this call (zero: reused).
        solves: Linear solves made by this call.

    References:
        [EQ-IMPL-NLP-003].

    """

    status: str
    reason: str
    tangents: tuple[NLPSolutionTangent, ...]
    factorizations: int
    solves: int


@dataclass(frozen=True)
class BatchedAdjoints:
    """Adjoint gradients of several goals from one factorization.

    Attributes:
        status: ``"converged"`` if every adjoint is, else the first failure.
        reason: Empty or the cause of that failure.
        adjoints: One record per goal, in the order given.
        factorizations: Factorizations made by this call (zero: reused).
        solves: Linear solves made by this call.

    References:
        [EQ-IMPL-NLP-003].

    """

    status: str
    reason: str
    adjoints: tuple[NLPSolutionAdjoint, ...]
    factorizations: int
    solves: int


@dataclass(frozen=True)
class PrimalJacobian:
    """The matrix ``dx / d theta`` assembled by one of the two routes.

    Attributes:
        status: ``"converged"`` or a refusal status.
        reason: Empty or the cause.
        matrix: ``n`` rows of length ``p`` (``None`` if refused).
        route: ``"jvp"`` (``p`` tangents, columns) or ``"vjp"`` (``n``
            adjoints, rows).
        solves: Linear solves made by this call.
        factorizations: Factorizations made by this call.

    References:
        [EQ-IMPL-NLP-003].

    """

    status: str
    reason: str
    matrix: Matrix | None
    route: str
    solves: int
    factorizations: int


@dataclass(frozen=True)
class ParameterDerivativeCheck:
    """Agreement of the parameter callbacks with central differences.

    Attributes:
        gradient_error: Largest scaled error of ``gradient_theta``.
        equality_error: Largest scaled error of ``equality_theta`` (0 if none).
        inequality_error: Largest scaled error of ``inequality_theta``.
        lagrangian_error: Largest scaled error of the assembled derivative of
            the Lagrangian gradient (the three terms with the multipliers).
        step: Relative step used.
        tolerance: Accepted scaled error.
        ok: Whether every error is at most the tolerance.

    References:
        [EQ-IMPL-NLP-001].

    """

    gradient_error: float
    equality_error: float
    inequality_error: float
    lagrangian_error: float
    step: float
    tolerance: float
    ok: bool


@dataclass(frozen=True)
class ResolveCheck:
    """Finite-difference re-solve check of a primal derivative.

    Attributes:
        status: ``"converged"`` if the central difference of the re-solves
            agrees with the implicit derivative at the best accepted step,
            ``"breakdown"`` if it does not, ``"unsupported"`` if no re-solve
            was accepted, or the refusal status of the solution map.
        reason: Empty or the cause.
        study: The step study of ``finite_difference_study`` (``None`` if the
            map was refused).
        reference: The implicit derivative ``dx`` that was checked.
        resolves: Calls of the user's solver (every one from ``cold_start``).
        cold_start: The start used for every re-solve.
        base_branch: Active-set label of the base solution.
        branch_consistent: Whether every accepted re-solve had that label.

    References:
        [EQ-IMPL-KKT-006].

    """

    status: str
    reason: str
    study: FiniteDifferenceStudy | None
    reference: Vector | None
    resolves: int
    cold_start: Vector
    base_branch: tuple[str, ...] | None
    branch_consistent: bool


# ---------------------------------------------------------------------------
# Internal control flow
# ---------------------------------------------------------------------------


class _Gate(Exception):  # noqa: N818 - internal control flow, not an error
    """Internal signal carrying a refusal status, reason code and text.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(self, status: str, code: str, reason: str) -> None:
        """Store the refusal.

        Args:
            status: A status of the common list.
            code: Reason code.
            reason: Human-readable cause.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        super().__init__(reason)
        self.status = status
        self.code = code
        self.reason = reason


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _vector(what: str, values: object, size: int, *, finite: bool = True) -> Vector:
    """Return ``values`` as a float vector of a given length.

    Args:
        what: Name for the message.
        values: Candidate sequence.
        size: Required length.
        finite: Whether a NaN or infinity is a ``nonfinite`` refusal.

    Returns:
        The floats.

    Raises:
        _Gate: ``invalid_structure`` for a wrong shape or type, ``nonfinite``
            for a NaN or infinity when ``finite`` is true.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if not _is_sequence(values) or len(values) != size:  # type: ignore[arg-type]
        raise _Gate("invalid_structure", "invalid_shape", f"{what} must have {size}")
    out: list[float] = []
    for item in values:  # type: ignore[attr-defined]
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise _Gate("invalid_structure", "invalid_shape", f"{what} is not real")
        value = float(item)
        if finite and not math.isfinite(value):
            raise _Gate(
                "nonfinite", "nonfinite_products", f"{what} holds a non-finite value"
            )
        out.append(value)
    return tuple(out)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _matrix(what: str, rows: object, n_rows: int, n_cols: int) -> Matrix:
    """Return ``rows`` as a finite ``n_rows x n_cols`` float matrix.

    Args:
        what: Name for the message.
        rows: Candidate sequence of rows.
        n_rows: Required row count.
        n_cols: Required column count.

    Returns:
        The matrix.

    Raises:
        _Gate: As in :func:`_vector`.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if not _is_sequence(rows) or len(rows) != n_rows:  # type: ignore[arg-type]
        raise _Gate(
            "invalid_structure", "invalid_shape", f"{what} must have {n_rows} rows"
        )
    return tuple(_vector(what, row, n_cols) for row in rows)  # type: ignore[attr-defined]


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _call(what: str, function: Callable[..., Any], *args: object) -> Any:
    """Call a user callback, turning a domain error into a refusal.

    Args:
        what: Name for the message.
        function: The callback.
        *args: Its arguments.

    Returns:
        Whatever the callback returns.

    Raises:
        _Gate: ``nonfinite`` if the callback raises ``ValueError`` or
            ``ArithmeticError`` (a point outside its domain).

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    try:
        return function(*args)
    except (ValueError, ArithmeticError) as error:
        raise _Gate(
            "nonfinite", "nonfinite_products", f"{what} failed: {error}"
        ) from error


# ---------------------------------------------------------------------------
# Evaluation of the problem at one point (counted)
# ---------------------------------------------------------------------------


class _Evaluator:
    """Counted, validated evaluations of one problem, bounds stacked as rows.

    The stacked inequality rows are ``[g; x_j - u_j (finite u_j); l_j - x_j
    (finite l_j)]``, the order of ``CountedProblem`` in ``optimization``.

    References:
        [EQ-IMPL-NLP-001].

    """

    @_equation("EQ-IMPL-NLP-001")
    def __init__(self, problem: NLPProblemLike) -> None:
        """Read the shape of the problem and start the counters.

        Args:
            problem: The problem.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        self.problem = problem
        self.n = int(problem.dimension)
        eq, ineq = problem.equality, problem.inequality
        self.m = 0 if eq is None else int(eq.size)
        self.p_user = 0 if ineq is None else int(ineq.size)
        lower = self._bound("lower", problem.lower, -math.inf)
        upper = self._bound("upper", problem.upper, math.inf)
        self.upper_index = tuple(j for j, v in enumerate(upper) if math.isfinite(v))
        self.lower_index = tuple(j for j, v in enumerate(lower) if math.isfinite(v))
        self.upper = upper
        self.lower = lower
        self.p = self.p_user + len(self.upper_index) + len(self.lower_index)
        self.counts = {
            "gradient": 0,
            "constraint_values": 0,
            "jacobian": 0,
            "products": 0,
            "hessian": 0,
            "parameter_callbacks": 0,
        }

    @_equation("EQ-IMPL-NLP-001")
    def _bound(
        self, name: str, values: Sequence[float] | None, default: float
    ) -> tuple[float, ...]:
        """Return one side of the bounds, each side normalised on its own.

        Args:
            name: ``"lower"`` or ``"upper"`` for the message.
            values: The bound vector or ``None`` (no bound on this side).
            default: The infinite bound that stands for ``None``.

        Returns:
            ``n`` bounds.

        Raises:
            SolutionDerivativeInputError: If ``values`` has the wrong length.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        if values is None:
            return (default,) * self.n
        out = tuple(float(v) for v in values)
        if len(out) != self.n:
            raise SolutionDerivativeInputError(
                f"{name} bounds must have length {self.n}"
            )
        return out

    @_equation("EQ-IMPL-NLP-001")
    def gradient(self, x: Vector) -> Vector:
        """Return ``grad f(x)``.

        Args:
            x: Point.

        Returns:
            The gradient.

        Raises:
            _Gate: On a malformed or non-finite value.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        self.counts["gradient"] += 1
        return _vector("gradient", _call("gradient", self.problem.gradient, x), self.n)

    @_equation("EQ-IMPL-NLP-001")
    def equality_values(self, x: Vector) -> Vector:
        """Return ``c(x)`` (empty without an equality block).

        Args:
            x: Point.

        Returns:
            The values.

        Raises:
            _Gate: On a malformed or non-finite value.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        block = self.problem.equality
        if block is None:
            return ()
        self.counts["constraint_values"] += 1
        return _vector("equality", _call("equality", block.value, x), self.m)

    @_equation("EQ-IMPL-NLP-001")
    def inequality_values(self, x: Vector) -> Vector:
        """Return the stacked ``[g; x - u; l - x]``.

        Args:
            x: Point.

        Returns:
            The values.

        Raises:
            _Gate: On a malformed or non-finite value.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        block = self.problem.inequality
        user: Vector = ()
        if block is not None:
            self.counts["constraint_values"] += 1
            user = _vector(
                "inequality", _call("inequality", block.value, x), self.p_user
            )
        up = tuple(x[j] - self.upper[j] for j in self.upper_index)
        lo = tuple(self.lower[j] - x[j] for j in self.lower_index)
        return (*user, *up, *lo)

    @_equation("EQ-IMPL-NLP-001")
    def _dense(self, block: NLPBlockLike, x: Vector) -> Matrix:
        """Return the dense Jacobian of a block from its callbacks.

        Args:
            block: The constraint block.
            x: Point.

        Returns:
            ``block.size`` rows of length ``n``.

        Raises:
            _Gate: On a malformed or non-finite value or a block without a
                Jacobian source.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        n, size = self.n, int(block.size)
        if block.jacobian is not None:
            self.counts["jacobian"] += 1
            return _matrix("jacobian", _call("jacobian", block.jacobian, x), size, n)
        if block.jvp is not None:
            columns = []
            for j in range(n):
                unit = tuple(1.0 if i == j else 0.0 for i in range(n))
                self.counts["products"] += 1
                columns.append(_vector("jvp", _call("jvp", block.jvp, x, unit), size))
            return tuple(tuple(columns[j][i] for j in range(n)) for i in range(size))
        if block.vjp is not None:
            rows = []
            for i in range(size):
                unit = tuple(1.0 if k == i else 0.0 for k in range(size))
                self.counts["products"] += 1
                rows.append(_vector("vjp", _call("vjp", block.vjp, x, unit), n))
            return tuple(rows)
        raise _Gate("invalid_structure", "invalid_shape", "block has no Jacobian")

    @_equation("EQ-IMPL-NLP-001")
    def equality_jacobian(self, x: Vector) -> Matrix:
        """Return ``Jc(x)`` (empty without an equality block).

        Args:
            x: Point.

        Returns:
            The Jacobian rows.

        Raises:
            _Gate: As in :meth:`_dense`.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        block = self.problem.equality
        return () if block is None else self._dense(block, x)

    @_equation("EQ-IMPL-NLP-001")
    def inequality_jacobian(self, x: Vector) -> Matrix:
        """Return the Jacobian of the stacked inequality rows.

        Args:
            x: Point.

        Returns:
            The stacked Jacobian rows (bound rows are signed unit rows).

        Raises:
            _Gate: As in :meth:`_dense`.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        rows: list[Vector] = []
        block = self.problem.inequality
        if block is not None:
            rows.extend(self._dense(block, x))
        n = self.n
        for j in self.upper_index:
            rows.append(tuple(1.0 if i == j else 0.0 for i in range(n)))
        for j in self.lower_index:
            rows.append(tuple(-1.0 if i == j else 0.0 for i in range(n)))
        return tuple(rows)

    @_equation("EQ-IMPL-NLP-001")
    def hessian(self, x: Vector, lam: Vector, nu_user: Vector) -> Matrix:
        """Return the exact Lagrangian Hessian.

        Args:
            x: Point.
            lam: Equality multipliers.
            nu_user: Multipliers of the user inequality rows.

        Returns:
            The ``n x n`` matrix.

        Raises:
            _Gate: On a malformed or non-finite matrix.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        self.counts["hessian"] += 1
        rows = _call(
            "lagrangian_hessian", self.problem.lagrangian_hessian, x, lam, nu_user
        )
        return _matrix("lagrangian_hessian", rows, self.n, self.n)

    @_equation("EQ-IMPL-NLP-002")
    def row_scales(self, result: NLPResultLike) -> tuple[Vector, Vector]:
        """Return the row scales of the equality rows and of the stacked rows.

        Args:
            result: The solver result (its scales win when it has them).

        Returns:
            ``(t_eq, t_in)``.

        Raises:
            _Gate: If a scale is not positive and finite.

        References:
            [EQ-IMPL-NLP-002]. No equation is evaluated.

        """
        problem = self.problem
        eq_default = (
            ()
            if problem.equality is None
            else tuple(problem.equality.scale or (1.0,) * self.m)
        )
        user_default = (
            ()
            if problem.inequality is None
            else tuple(problem.inequality.scale or (1.0,) * self.p_user)
        )
        var = tuple(problem.variable_scale or (1.0,) * self.n)
        bounds = tuple(1.0 / var[j] for j in (*self.upper_index, *self.lower_index))
        in_default = (*user_default, *bounds)
        t_eq = tuple(result.equality_scales)
        t_in = tuple(result.inequality_scales)
        for name, got, want in (
            ("equality_scales", t_eq, self.m),
            ("inequality_scales", t_in, self.p),
        ):
            if len(got) not in (0, want):
                raise SolutionDerivativeInputError(
                    f"{name} must be empty or have length {want}, got {len(got)}"
                )
        t_eq = tuple(float(v) for v in (t_eq or eq_default))
        t_in = tuple(float(v) for v in (t_in or in_default))
        if any(not (math.isfinite(v) and v > 0.0) for v in (*t_eq, *t_in)):
            raise _Gate(
                "invalid_structure", "invalid_shape", "row scales must be positive"
            )
        return t_eq, t_in

    @_equation("EQ-IMPL-NLP-001")
    def stack(
        self, user: Sequence[float], lower: Sequence[float], upper: Sequence[float]
    ) -> Vector:
        """Stack inequality, lower and upper entries in the row order.

        Args:
            user: Entries of the user rows (length ``q``).
            lower: Entries per variable for the lower bounds (length ``n``).
            upper: Entries per variable for the upper bounds (length ``n``).

        Returns:
            ``[user; upper at the finite upper bounds; lower at the finite
            lower bounds]``.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        return (
            *user,
            *(upper[j] for j in self.upper_index),
            *(lower[j] for j in self.lower_index),
        )

    @_equation("EQ-IMPL-NLP-001")
    def unstack(self, stacked: Sequence[float]) -> tuple[Vector, Vector, Vector]:
        """Split stacked row entries into user, lower and upper parts.

        Args:
            stacked: Entries of the stacked rows.

        Returns:
            ``(user, lower, upper)`` with ``lower`` and ``upper`` of length
            ``n`` (zero where the bound is infinite).

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        q = self.p_user
        user = tuple(stacked[:q])
        up = stacked[q : q + len(self.upper_index)]
        lo = stacked[q + len(self.upper_index) :]
        upper = [0.0] * self.n
        lower = [0.0] * self.n
        for slot, j in enumerate(self.upper_index):
            upper[j] = up[slot]
        for slot, j in enumerate(self.lower_index):
            lower[j] = lo[slot]
        return user, tuple(lower), tuple(upper)

    @_equation("EQ-IMPL-NLP-001")
    def labels(self) -> tuple[str, ...]:
        """Return the label of every stacked row.

        Returns:
            ``"g[i]"``, ``"upper[j]"`` and ``"lower[j]"`` in row order.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        return (
            *(f"g[{i}]" for i in range(self.p_user)),
            *(f"upper[{j}]" for j in self.upper_index),
            *(f"lower[{j}]" for j in self.lower_index),
        )


@_equation("EQ-IMPL-NLP-002")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 12.3, Theorem 12.1",
    review="locator_checked",
    relation="background",
)
def _scaled_kkt(
    evaluator: _Evaluator,
    x: Vector,
    lam: Vector,
    nu: Vector,
    t_eq: Vector,
    t_in: Vector,
) -> tuple[ScaledKKTRecord, Vector, Vector, Matrix, Matrix, Vector]:
    """Recompute the KKT residuals of ``(x, lambda, nu)`` from fresh evaluations.

    Args:
        evaluator: The evaluator of the problem.
        x: Primal point.
        lam: Equality multipliers.
        nu: Multipliers of the STACKED inequality rows.
        t_eq: Equality row scales.
        t_in: Stacked inequality row scales.

    Returns:
        ``(record, grad, c, jc, jg_stacked, g_stacked)``.

    Raises:
        _Gate: If an evaluation fails.

    Equation:
        [EQ-IMPL-NLP-002].

    References:
        [EQ-IMPL-NLP-002], [REF-NOCEDAL-WRIGHT-2006].

    """
    problem = evaluator.problem
    n = evaluator.n
    grad = evaluator.gradient(x)
    c = evaluator.equality_values(x)
    jc = evaluator.equality_jacobian(x)
    g = evaluator.inequality_values(x)
    jg = evaluator.inequality_jacobian(x)
    total = [
        math.fsum(
            [grad[j]]
            + [jc[i][j] * lam[i] for i in range(len(c))]
            + [jg[i][j] * nu[i] for i in range(len(g))]
        )
        for j in range(n)
    ]
    omega = float(problem.objective_scale)
    var = tuple(problem.variable_scale or (1.0,) * n)
    stationarity = max((abs(v) for v in total), default=0.0)
    weighted = max((omega * var[j] * abs(total[j]) for j in range(n)), default=0.0)
    gradient_size = max((omega * var[j] * abs(grad[j]) for j in range(n)), default=0.0)
    eq_hat = [omega * v / t for v, t in zip(lam, t_eq, strict=True)]
    in_hat = [omega * v / t for v, t in zip(nu, t_in, strict=True)]
    rows = len(c) + len(g)
    l1 = math.fsum(abs(v) for v in eq_hat) + math.fsum(abs(v) for v in in_hat)
    s_d = max(1.0, l1 / (100.0 * rows)) if rows else 1.0
    s_c = max(1.0, math.fsum(abs(v) for v in in_hat) / (100.0 * len(g))) if g else 1.0
    sign_hat = max((max(-v, 0.0) for v in in_hat), default=0.0)
    comp_hat = max(
        (abs(h * t * v) for h, t, v in zip(in_hat, t_in, g, strict=True)), default=0.0
    )
    parts = (
        weighted / s_d,
        weighted / max(1.0, gradient_size),
        max((t * abs(v) for t, v in zip(t_eq, c, strict=True)), default=0.0),
        max((t * max(v, 0.0) for t, v in zip(t_in, g, strict=True)), default=0.0),
        sign_hat / s_d,
        comp_hat / s_c,
    )
    record = ScaledKKTRecord(
        stationarity=stationarity,
        equality_violation=max((abs(v) for v in c), default=0.0),
        inequality_violation=max((max(v, 0.0) for v in g), default=0.0),
        dual_sign_violation=max((max(-v, 0.0) for v in nu), default=0.0),
        complementarity=max(
            (abs(v * w) for v, w in zip(g, nu, strict=True)), default=0.0
        ),
        scaled_stationarity=parts[0],
        scaled_stationarity_relative=parts[1],
        scaled_equality=parts[2],
        scaled_inequality=parts[3],
        scaled_dual_sign=parts[4],
        scaled_complementarity=parts[5],
        max_scaled=math.nan if any(math.isnan(v) for v in parts) else max(parts),
    )
    return record, grad, c, jc, jg, g


@_equation("EQ-IMPL-NLP-002")
def _classify(
    g: Vector,
    nu: Vector,
    t_in: Vector,
    omega: float,
    primal_tolerance: float,
    dual_tolerance: float,
) -> tuple[
    tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], Vector, Vector
]:
    """Classify the stacked inequality rows by their two scaled margins.

    A row is active if ``-g t <= tau_p`` and ``omega nu / t > tau_d``, inactive
    in the converse case, weakly active if both are at most their thresholds
    and ``ambiguous`` if both are above (complementarity does not hold).

    Args:
        g: Values of the stacked rows.
        nu: Their multipliers.
        t_in: Their scales.
        omega: Objective scale.
        primal_tolerance: ``tau_p``.
        dual_tolerance: ``tau_d``.

    Returns:
        ``(active, inactive, weak, ambiguous, primal_margins, dual_margins)``.

    Equation:
        [EQ-IMPL-NLP-002].

    References:
        [EQ-IMPL-NLP-002].

    """
    primal = tuple(-v * t for v, t in zip(g, t_in, strict=True))
    dual = tuple(omega * v / t for v, t in zip(nu, t_in, strict=True))
    active: list[int] = []
    inactive: list[int] = []
    weak: list[int] = []
    ambiguous: list[int] = []
    for i, (a, b) in enumerate(zip(primal, dual, strict=True)):
        small_primal = a <= primal_tolerance
        small_dual = b <= dual_tolerance
        if small_primal and not small_dual:
            active.append(i)
        elif small_dual and not small_primal:
            inactive.append(i)
        elif small_primal and small_dual:
            weak.append(i)
        else:
            ambiguous.append(i)
    return (
        tuple(active),
        tuple(inactive),
        tuple(weak),
        tuple(ambiguous),
        primal,
        dual,
    )


# ---------------------------------------------------------------------------
# The adapted solution map
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Thresholds:
    """The thresholds of one adapter call.

    References:
        [EQ-IMPL-NLP-002]. No equation is evaluated.

    """

    kkt: float
    sign: float
    primal: float
    dual: float


class NLPSolutionMap:
    """The derivative of the solution of a nonlinear program, or its refusal.

    Build it with :func:`nlp_solution_map`. When ``status`` is not
    ``"converged"`` no derivative exists and every method returns the refusal
    with its reason; otherwise one factorization of the KKT matrix serves every
    direction and every goal.

    Attributes:
        status: ``"converged"`` or the refusal status of the common list.
        reason: Empty or the cause.
        reason_code: ``"ok"`` or the name of the gate that refused.
        report: Evidence of the gates (:class:`NLPGateReport`).
        solution_map: The underlying :class:`KKTSolutionMap` (``None`` if a
            gate refused before it was built).

    References:
        [EQ-IMPL-NLP-001], [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-002].

    """

    @_equation("EQ-IMPL-NLP-001")
    def __init__(
        self,
        *,
        status: str,
        reason: str,
        reason_code: str,
        report: NLPGateReport,
        solution_map: KKTSolutionMap | None,
        evaluator: _Evaluator | None,
        parameter_size: int,
        thresholds: _Thresholds,
        tolerance: float,
    ) -> None:
        """Store the pieces built by :func:`nlp_solution_map`.

        Args:
            status: Status of the map.
            reason: Cause of a refusal.
            reason_code: Name of the gate.
            report: Evidence of the gates.
            solution_map: The map of the KKT point, if reached.
            evaluator: The counted evaluator, if reached.
            parameter_size: ``p``.
            thresholds: The thresholds used.
            tolerance: Tolerance of the solves of the map.

        References:
            [EQ-IMPL-NLP-001]. No equation is evaluated.

        """
        self.status = status
        self.reason = reason
        self.reason_code = reason_code
        self.report = report
        self.solution_map = solution_map
        self._evaluator = evaluator
        self.parameter_size = parameter_size
        self._thresholds = thresholds
        self._tolerance = tolerance

    @property
    @_equation("EQ-IMPL-KKT-001")
    def certificate(self) -> SolutionDerivativeCertificate:
        """Return the certificate of the solution map with the current counts.

        Returns:
            The certificate of the underlying map, or a record of the refusal.

        References:
            [EQ-IMPL-KKT-001]. No equation is evaluated.

        """
        if self.solution_map is not None:
            return self.solution_map.certificate
        return SolutionDerivativeCertificate(
            status=self.status, reason=self.reason, tolerance=self._tolerance
        )

    @property
    @_equation("EQ-IMPL-NLP-003")
    def counts(self) -> AdapterCounts:
        """Return the factorization, solve and evaluation counts so far.

        Returns:
            An :class:`AdapterCounts`; a tangent or an adjoint changes the
            solve counts and never the evaluation counts.

        References:
            [EQ-IMPL-NLP-003]. No equation is evaluated.

        """
        cert = self.certificate
        counted = (
            {
                "gradient": 0,
                "constraint_values": 0,
                "jacobian": 0,
                "products": 0,
                "hessian": 0,
                "parameter_callbacks": 0,
            }
            if self._evaluator is None
            else self._evaluator.counts
        )
        return AdapterCounts(
            factorizations=cert.factorizations,
            solves=cert.solves,
            auxiliary_solves=cert.auxiliary_solves,
            **counted,
        )

    @_equation("EQ-IMPL-KKT-001")
    def jvp(self, direction: Sequence[float]) -> NLPSolutionTangent:
        """Return the derivative of the solution along a parameter direction.

        Args:
            direction: ``d`` of length ``p``.

        Returns:
            The derivative of ``x``, ``lambda``, ``nu`` (user rows) and of the
            bound multipliers, or the refusal.

        Raises:
            SolutionDerivativeInputError: On a malformed direction.

        Equation:
            [EQ-IMPL-KKT-001].

        References:
            [EQ-IMPL-KKT-001].

        """
        inner = self.solution_map
        ev = self._evaluator
        if inner is None or ev is None:
            if not _is_sequence(direction) or len(direction) != self.parameter_size:
                raise SolutionDerivativeInputError(
                    f"direction must have length {self.parameter_size}"
                )
            return NLPSolutionTangent(
                self.status,
                self.reason,
                None,
                None,
                None,
                None,
                None,
                self.certificate,
            )
        tangent: SolutionTangent = inner.jvp(direction)
        if tangent.dx is None or tangent.dnu is None or tangent.dlambda is None:
            return NLPSolutionTangent(
                tangent.status,
                tangent.reason,
                None,
                None,
                None,
                None,
                None,
                tangent.certificate,
            )
        user, lower, upper = ev.unstack(tangent.dnu)
        return NLPSolutionTangent(
            _CONVERGED,
            "",
            tangent.dx,
            tangent.dlambda,
            user,
            lower,
            upper,
            tangent.certificate,
        )

    @_equation("EQ-IMPL-KKT-002")
    def vjp(self, goal: NLPGoal) -> NLPSolutionAdjoint:
        """Return the gradient of an outer goal through the solution map.

        Args:
            goal: The partial derivatives of the goal in the NLP layout.

        Returns:
            ``Q_theta - R_theta' a`` with ``K' a = Q_z``, or the refusal.

        Raises:
            SolutionDerivativeInputError: On a goal of the wrong length.

        Equation:
            [EQ-IMPL-KKT-002].

        References:
            [EQ-IMPL-KKT-002].

        """
        inner, ev = self.solution_map, self._evaluator
        if inner is None or ev is None:
            return NLPSolutionAdjoint(
                self.status, self.reason, None, None, self.certificate
            )
        zeros_n = (0.0,) * ev.n
        zeros_q = (0.0,) * ev.p_user
        for name, values, size in (
            ("goal.x", goal.x, ev.n),
            ("goal.equality", goal.equality, ev.m),
            ("goal.inequality", goal.inequality, ev.p_user),
            ("goal.lower", goal.lower, ev.n),
            ("goal.upper", goal.upper, ev.n),
            ("goal.theta", goal.theta, self.parameter_size),
        ):
            if values is not None and (not _is_sequence(values) or len(values) != size):
                raise SolutionDerivativeInputError(f"{name} must have length {size}")
        stacked = ev.stack(
            zeros_q if goal.inequality is None else goal.inequality,
            zeros_n if goal.lower is None else goal.lower,
            zeros_n if goal.upper is None else goal.upper,
        )
        adjoint: SolutionAdjoint = inner.vjp(
            goal.x, goal.equality, stacked if ev.p else None, goal.theta
        )
        return NLPSolutionAdjoint(
            adjoint.status,
            adjoint.reason,
            adjoint.gradient,
            adjoint.adjoint,
            adjoint.certificate,
        )

    @_equation("EQ-IMPL-NLP-003")
    def jvp_many(self, directions: Sequence[Sequence[float]]) -> BatchedTangents:
        """Return the derivative along several directions with one factorization.

        Args:
            directions: Parameter directions, each of length ``p``.

        Returns:
            One tangent per direction in the given order, with the
            factorizations and solves that this call spent (zero
            factorizations: the factors of the map were reused).

        Raises:
            SolutionDerivativeInputError: On a malformed direction.

        Equation:
            [EQ-IMPL-NLP-003].

        References:
            [EQ-IMPL-NLP-003].

        """
        before = self.certificate
        tangents = tuple(self.jvp(d) for d in directions)
        after = self.certificate
        failed = next((t for t in tangents if t.status != _CONVERGED), None)
        return BatchedTangents(
            _CONVERGED if failed is None else failed.status,
            "" if failed is None else failed.reason,
            tangents,
            after.factorizations - before.factorizations,
            after.solves - before.solves,
        )

    @_equation("EQ-IMPL-NLP-003")
    def vjp_many(self, goals: Sequence[NLPGoal]) -> BatchedAdjoints:
        """Return the gradients of several goals with one factorization.

        Args:
            goals: Goals in the NLP layout.

        Returns:
            One adjoint per goal in the given order, with the factorizations
            and solves that this call spent.

        Raises:
            SolutionDerivativeInputError: On a goal of the wrong length.

        Equation:
            [EQ-IMPL-NLP-003].

        References:
            [EQ-IMPL-NLP-003].

        """
        before = self.certificate
        adjoints = tuple(self.vjp(goal) for goal in goals)
        after = self.certificate
        failed = next((a for a in adjoints if a.status != _CONVERGED), None)
        return BatchedAdjoints(
            _CONVERGED if failed is None else failed.status,
            "" if failed is None else failed.reason,
            adjoints,
            after.factorizations - before.factorizations,
            after.solves - before.solves,
        )

    @_equation("EQ-IMPL-NLP-003")
    def primal_jacobian(self, route: Literal["jvp", "vjp"] = "jvp") -> PrimalJacobian:
        """Assemble ``dx / d theta`` (``n x p``) by tangents or by adjoints.

        Args:
            route: ``"jvp"`` solves for the ``p`` unit directions and the
                tangents are the COLUMNS of the matrix; ``"vjp"`` solves for
                the ``n`` unit goals ``e_i`` on ``x`` and each gradient is a
                ROW. The two routes must agree [EQ-IMPL-NLP-003].

        Returns:
            The matrix and the solves spent, or the refusal.

        Raises:
            SolutionDerivativeInputError: On an unknown route.

        Equation:
            [EQ-IMPL-NLP-003].

        References:
            [EQ-IMPL-NLP-003].

        """
        if route not in ("jvp", "vjp"):
            raise SolutionDerivativeInputError("route must be 'jvp' or 'vjp'")
        ev = self._evaluator
        if self.solution_map is None or ev is None:
            return PrimalJacobian(self.status, self.reason, None, route, 0, 0)
        p, n = self.parameter_size, ev.n
        if route == "jvp":
            units = tuple(
                tuple(1.0 if i == k else 0.0 for i in range(p)) for k in range(p)
            )
            batch = self.jvp_many(units)
            if batch.status != _CONVERGED:
                return PrimalJacobian(
                    batch.status,
                    batch.reason,
                    None,
                    route,
                    batch.solves,
                    batch.factorizations,
                )
            columns = [t.dx or () for t in batch.tangents]
            matrix = tuple(tuple(columns[k][i] for k in range(p)) for i in range(n))
            return PrimalJacobian(
                _CONVERGED, "", matrix, route, batch.solves, batch.factorizations
            )
        goals = tuple(
            NLPGoal(tuple(1.0 if j == i else 0.0 for j in range(n))) for i in range(n)
        )
        adjoints = self.vjp_many(goals)
        if adjoints.status != _CONVERGED:
            return PrimalJacobian(
                adjoints.status,
                adjoints.reason,
                None,
                route,
                adjoints.solves,
                adjoints.factorizations,
            )
        rows = tuple(a.gradient or () for a in adjoints.adjoints)
        return PrimalJacobian(
            _CONVERGED, "", rows, route, adjoints.solves, adjoints.factorizations
        )

    @_equation("EQ-IMPL-KKT-004")
    def dot_test(self, *, tolerance: float = 1e-9) -> DotTestResult:
        """Check the tangent-adjoint dot identity on the KKT map.

        Args:
            tolerance: Accepted scaled difference.

        Returns:
            The result of the underlying map; a refusal carries its status.

        Equation:
            [EQ-IMPL-KKT-004].

        References:
            [EQ-IMPL-KKT-004].

        """
        if self.solution_map is None:
            return DotTestResult(self.status, None, None, None, tolerance)
        return self.solution_map.dot_test(tolerance=tolerance)


# ---------------------------------------------------------------------------
# Building the map: the gates
# ---------------------------------------------------------------------------


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _positive(name: str, value: float) -> float:
    """Return a positive finite float, else raise.

    Args:
        name: Argument name.
        value: Candidate.

    Returns:
        The value.

    Raises:
        SolutionDerivativeInputError: If it is not positive and finite.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SolutionDerivativeInputError(f"{name} must be a real number")
    if not (math.isfinite(value) and value > 0.0):
        raise SolutionDerivativeInputError(f"{name} must be positive and finite")
    return float(value)


@_equation("EQ-IMPL-NLP-001")
def _parametric_problem(
    parametric: ParametricNLP, evaluator: _Evaluator
) -> ParametricKKTProblem:
    """Return the callbacks of ``kkt_solution_map`` for one problem.

    Args:
        parametric: The family (its parameter callbacks are used).
        evaluator: The counted evaluator of the problem at the solved ``theta``.

    Returns:
        A :class:`ParametricKKTProblem` whose Lagrangian derivative is
        ``gradient_theta + equality_mixed(lambda) + inequality_mixed(nu)``.

    Equation:
        [EQ-IMPL-NLP-001].

    References:
        [EQ-IMPL-NLP-001].

    """
    n, m, q, p = evaluator.n, evaluator.m, evaluator.p_user, parametric.parameter_size
    rows_total = evaluator.p

    def theta_matrix(
        what: str, function: ThetaMatrix | None, rows: int, x: Vector, theta: Vector
    ) -> Matrix:
        """Return a parameter-derivative block (zeros if undeclared).

        Args:
            what: Name for messages.
            function: User callback or ``None``.
            rows: Number of rows.
            x: Primal point.
            theta: Parameters.

        Returns:
            The ``rows x p`` matrix.

        References:
            [EQ-IMPL-NLP-001].

        """
        if function is None:
            return tuple((0.0,) * p for _ in range(rows))
        evaluator.counts["parameter_callbacks"] += 1
        return _matrix(what, _call(what, function, x, theta), rows, p)

    def mixed(
        what: str,
        function: MixedMatrix | None,
        weights: Vector,
        x: Vector,
        theta: Vector,
    ) -> Matrix:
        """Return ``d (J' w) / d theta`` (zeros if undeclared).

        Args:
            what: Name for messages.
            function: User callback or ``None``.
            weights: Fixed weights ``w``.
            x: Primal point.
            theta: Parameters.

        Returns:
            The ``n x p`` matrix.

        References:
            [EQ-IMPL-NLP-001].

        """
        if function is None or len(weights) == 0:
            return tuple((0.0,) * p for _ in range(n))
        evaluator.counts["parameter_callbacks"] += 1
        return _matrix(what, _call(what, function, x, weights, theta), n, p)

    def gradient(x: Vector, theta: Vector) -> Vector:
        """Return ``grad f``.

        Args:
            x: Primal point.
            theta: Parameters (the problem is the one at the solved ``theta``).

        Returns:
            The gradient.

        References:
            [EQ-IMPL-NLP-001].

        """
        return evaluator.gradient(x)

    def hessian(x: Vector, lam: Vector, nu: Vector, theta: Vector) -> Matrix:
        """Return the exact Lagrangian Hessian (bound rows are linear).

        Args:
            x: Primal point.
            lam: Equality multipliers.
            nu: Stacked inequality multipliers.
            theta: Parameters.

        Returns:
            The Hessian.

        References:
            [EQ-IMPL-NLP-001].

        """
        return evaluator.hessian(x, lam, nu[:q])

    def lagrangian_mixed(x: Vector, lam: Vector, nu: Vector, theta: Vector) -> Matrix:
        """Return ``d (grad_x L) / d theta`` with the two mixed terms.

        Args:
            x: Primal point.
            lam: Equality multipliers.
            nu: Stacked inequality multipliers (inactive rows are zero).
            theta: Parameters.

        Returns:
            The ``n x p`` matrix.

        Equation:
            [EQ-IMPL-NLP-001].

        References:
            [EQ-IMPL-NLP-001].

        """
        base = theta_matrix("gradient_theta", parametric.gradient_theta, n, x, theta)
        eq = mixed("equality_mixed", parametric.equality_mixed, lam, x, theta)
        ineq = mixed("inequality_mixed", parametric.inequality_mixed, nu[:q], x, theta)
        return tuple(
            tuple(base[i][k] + eq[i][k] + ineq[i][k] for k in range(p))
            for i in range(n)
        )

    def equality_theta(x: Vector, theta: Vector) -> Matrix:
        """Return ``d c / d theta``.

        Args:
            x: Primal point.
            theta: Parameters.

        Returns:
            The ``m x p`` matrix.

        References:
            [EQ-IMPL-NLP-001].

        """
        return theta_matrix("equality_theta", parametric.equality_theta, m, x, theta)

    def inequality_theta(x: Vector, theta: Vector) -> Matrix:
        """Return ``d g / d theta`` of the stacked rows (bounds: zero).

        Args:
            x: Primal point.
            theta: Parameters.

        Returns:
            The stacked-row matrix.

        References:
            [EQ-IMPL-NLP-001].

        """
        user = theta_matrix(
            "inequality_theta", parametric.inequality_theta, q, x, theta
        )
        extra = tuple((0.0,) * p for _ in range(rows_total - q))
        return (*user, *extra)

    def equality_values(x: Vector, theta: Vector) -> Vector:
        """Return ``c(x)``.

        Args:
            x: Primal point.
            theta: Parameters.

        Returns:
            The values.

        References:
            [EQ-IMPL-NLP-001].

        """
        return evaluator.equality_values(x)

    def equality_jacobian(x: Vector, theta: Vector) -> Matrix:
        """Return ``Jc(x)``.

        Args:
            x: Primal point.
            theta: Parameters.

        Returns:
            The Jacobian.

        References:
            [EQ-IMPL-NLP-001].

        """
        return evaluator.equality_jacobian(x)

    def inequality_values(x: Vector, theta: Vector) -> Vector:
        """Return the stacked ``[g; x - u; l - x]``.

        Args:
            x: Primal point.
            theta: Parameters.

        Returns:
            The values.

        References:
            [EQ-IMPL-NLP-001].

        """
        return evaluator.inequality_values(x)

    def inequality_jacobian(x: Vector, theta: Vector) -> Matrix:
        """Return the stacked Jacobian.

        Args:
            x: Primal point.
            theta: Parameters.

        Returns:
            The Jacobian.

        References:
            [EQ-IMPL-NLP-001].

        """
        return evaluator.inequality_jacobian(x)

    return ParametricKKTProblem(
        gradient=gradient,
        lagrangian_hessian=hessian,
        lagrangian_mixed=lagrangian_mixed,
        equality=equality_values if m else None,
        equality_jacobian=equality_jacobian if m else None,
        equality_theta=equality_theta if m else None,
        inequality=inequality_values if rows_total else None,
        inequality_jacobian=inequality_jacobian if rows_total else None,
        inequality_theta=inequality_theta if rows_total else None,
    )


@_equation("EQ-IMPL-KKT-001")
@_equation("EQ-IMPL-NLP-001")
@_equation("EQ-IMPL-NLP-002")
@_scientific_method(
    "uncertis.nlp_solution_map", operation="numerics.implicit.nlp_solution_derivative"
)
def nlp_solution_map(  # noqa: C901 - one auditable sequence of gates
    parametric: ParametricNLP,
    theta: Sequence[float],
    result: NLPResultLike,
    *,
    kkt_threshold: float = NLP_KKT_THRESHOLD,
    sign_tolerance: float = NLP_SIGN_TOLERANCE,
    margin_tolerance: float = NLP_MARGIN_TOLERANCE,
    require_second_order: bool = True,
    tolerance: float = SOLUTION_DERIVATIVE_TOLERANCE,
    max_condition: float | None = None,
) -> NLPSolutionMap:
    """Build the derivative of the solution of a nonlinear program, or refuse.

    The gates run in this order and the first that fails refuses (see the
    module text): solver status, finiteness of the result, existence of the
    exact Hessian, multiplier sign (no callback is evaluated before this
    gate except the problem builder), the KKT residual recomputed here from
    fresh evaluations (where a non-finite product of the problem is found),
    the weakly active rows, and then the refusals of
    :func:`kkt_solution_map` itself (where a non-finite parameter callback is
    found). A derivative is produced only when every gate passed.

    Args:
        parametric: The problem family and its parameter derivatives.
        theta: The parameters at which ``result`` was computed.
        result: The solver result (``NLPResult`` or anything with its
            attributes).
        kkt_threshold: Largest accepted scaled KKT component of the recomputed
            residual (also the record tolerance of the solution map).
        sign_tolerance: Largest accepted ``-omega nu / t`` of an inequality or
            bound multiplier.
        margin_tolerance: ``tau``, one threshold for both scaled margins: a
            row is primal-active when ``-g t <= tau`` and has a multiplier
            when ``omega nu / t > tau``. One value serves both because the
            solution map classifies with a single tolerance and its dual-sign
            and complementarity fields share the same scales; separate
            thresholds would not be honoured by it.
        require_second_order: As in :func:`kkt_solution_map`.
        tolerance: Accepted scaled residual of every solve of the map.
        max_condition: As in :func:`kkt_solution_map`.

    Returns:
        An :class:`NLPSolutionMap`; check ``status`` before using it.

    Raises:
        SolutionDerivativeInputError: On a malformed ``theta``, a threshold that
            is not positive, or a result whose vectors have the wrong length.

    Equation:
        [EQ-IMPL-NLP-001], [EQ-IMPL-NLP-002].

    References:
        [EQ-IMPL-NLP-001], [EQ-IMPL-NLP-002], [EQ-IMPL-KKT-001].

    """
    if max_condition is not None:
        known_number(max_condition, "max_condition")
    thresholds = _Thresholds(
        _positive("kkt_threshold", kkt_threshold),
        _positive("sign_tolerance", sign_tolerance),
        _positive("margin_tolerance", margin_tolerance),
        _positive("margin_tolerance", margin_tolerance),
    )
    tol = _positive("tolerance", tolerance)
    p = int(parametric.parameter_size)
    if p < 1:
        raise SolutionDerivativeInputError("parameter_size must be positive")
    try:
        theta_v = _vector("theta", theta, p)
    except _Gate as gate:
        raise SolutionDerivativeInputError(gate.reason) from gate
    result_status = str(result.status)
    base = NLPGateReport(
        result_status,
        kkt_threshold=thresholds.kkt,
        sign_tolerance=thresholds.sign,
        margin_tolerance=thresholds.primal,
    )

    def refuse(
        status: str,
        code: str,
        reason: str,
        report: NLPGateReport = base,
        evaluator: _Evaluator | None = None,
    ) -> NLPSolutionMap:
        """Return the refusal of a gate.

        Args:
            status: Status of the common list.
            code: Name of the gate.
            reason: Cause.
            report: Evidence so far.
            evaluator: Evaluator so far.

        Returns:
            The refused map.

        References:
            [EQ-IMPL-NLP-002]. No equation is evaluated.

        """
        return NLPSolutionMap(
            status=status,
            reason=reason,
            reason_code=code,
            report=report,
            solution_map=None,
            evaluator=evaluator,
            parameter_size=p,
            thresholds=thresholds,
            tolerance=tol,
        )

    # Gate 1: the solver says converged.
    if result_status != _CONVERGED or not bool(result.converged):
        if result_status == _CONVERGED:
            return refuse(
                "invalid_structure",
                "not_converged",
                "the solver status is 'converged' but converged is False",
            )
        return refuse(
            result_status,
            "not_converged",
            f"the solver stopped with status {result_status!r}: an iterate that "
            "is not a converged solution is not differentiated",
        )
    problem = parametric.build(theta_v)
    ev = _Evaluator(problem)
    n = ev.n
    try:
        x = _vector("x", result.x, n, finite=False)
        lam = _vector(
            "equality_multipliers", result.equality_multipliers, ev.m, finite=False
        )
        nu_user = _vector(
            "inequality_multipliers",
            result.inequality_multipliers,
            ev.p_user,
            finite=False,
        )
        lo = _vector("lower_multipliers", result.lower_multipliers, n, finite=False)
        up = _vector("upper_multipliers", result.upper_multipliers, n, finite=False)
    except _Gate as gate:
        raise SolutionDerivativeInputError(gate.reason) from gate
    if not all(math.isfinite(v) for v in (*x, *lam, *nu_user, *lo, *up)):
        return refuse(
            "nonfinite", "nonfinite_result", "the result holds a NaN or infinity"
        )
    # Gate 2: the exact Lagrangian Hessian exists.
    if not problem.has_exact_hessian:
        return refuse(
            "unsupported",
            "no_exact_hessian",
            "the exact Lagrangian Hessian is not available; the solution "
            "derivative needs it and it is not approximated",
            evaluator=ev,
        )
    nu = ev.stack(nu_user, lo, up)
    omega = float(problem.objective_scale)
    reported = getattr(getattr(result, "kkt", None), "max_scaled", None)
    reported_value = float(reported) if isinstance(reported, int | float) else None
    try:
        t_eq, t_in = ev.row_scales(result)
        # Gate 3: the sign of the multipliers (scaled).
        scaled_nu = tuple(omega * v / t for v, t in zip(nu, t_in, strict=True))
        min_nu = min(scaled_nu, default=None)
        if min_nu is not None and min_nu < -thresholds.sign:
            report = NLPGateReport(
                result_status,
                None,
                reported_value,
                min_nu,
                kkt_threshold=thresholds.kkt,
                sign_tolerance=thresholds.sign,
                margin_tolerance=thresholds.primal,
            )
            return refuse(
                "invalid_structure",
                "multiplier_sign",
                f"an inequality or bound multiplier is negative (scaled "
                f"{min_nu:.3e}, tolerance {thresholds.sign:.1e}); a negative "
                "multiplier belongs to another sign convention or a wrong point",
                report,
                ev,
            )
        # Gate 4: the KKT residual recomputed from fresh evaluations (this is
        # also where a non-finite product is found).
        record, _grad, _c, _jc, _jg, g_stack = _scaled_kkt(ev, x, lam, nu, t_eq, t_in)
    except _Gate as gate:
        return refuse(gate.status, gate.code, gate.reason, evaluator=ev)
    active, inactive, weak, ambiguous, primal, dual = _classify(
        g_stack, nu, t_in, omega, thresholds.primal, thresholds.dual
    )
    labels = ev.labels()
    report = NLPGateReport(
        result_status,
        record,
        reported_value,
        min_nu,
        tuple(labels[i] for i in active),
        tuple(labels[i] for i in inactive),
        tuple(labels[i] for i in sorted((*weak, *ambiguous))),
        primal,
        dual,
        thresholds.kkt,
        thresholds.sign,
        thresholds.primal,
    )
    if not record.max_scaled <= thresholds.kkt:
        return refuse(
            "unsupported",
            "kkt_residual",
            f"the KKT residual recomputed from the result is "
            f"{record.max_scaled:.3e}, above the threshold "
            f"{thresholds.kkt:.1e}; the derivative of an unconverged point is "
            "not the derivative of the solution map",
            report,
            ev,
        )
    if ambiguous:
        return refuse(
            "nondifferentiable",
            "weakly_active",
            f"row(s) {tuple(labels[i] for i in ambiguous)} have a constraint "
            "value and a multiplier that are both above their margin "
            "thresholds while their product is within the KKT threshold: the "
            "solver stopped near a weakly active row and the active set is not "
            "resolved at this accuracy; no classical derivative is certified",
            report,
            ev,
        )
    # Gate 5: weakly active rows.
    if weak:
        return refuse(
            "nondifferentiable",
            "weakly_active",
            f"row(s) {tuple(labels[i] for i in weak)} are weakly active (scaled "
            f"primal margin at most {thresholds.primal:.1e} and scaled dual "
            f"margin at most {thresholds.dual:.1e}); the solution map may have "
            "different one-sided derivatives there and no classical "
            "derivative is certified",
            report,
            ev,
        )
    # The solution map, with scales that make its margins the adapter's; the
    # record is passed as it is (inactive multipliers included).
    point = KKTPoint(x, theta_v, lam, nu)
    primal_scales = tuple(1.0 / t for t in t_in) if ev.p else None
    dual_scales = tuple(t / omega for t in t_in) if ev.p else None
    map_problem = _parametric_problem(parametric, ev)
    try:
        inner = kkt_solution_map(
            map_problem,
            point,
            tolerance=tol,
            active_tolerance=thresholds.primal,
            kkt_tolerance=thresholds.kkt,
            require_second_order=require_second_order,
            primal_scales=primal_scales,
            dual_scales=dual_scales,
            max_condition=max_condition,
        )
    except _Gate as gate:
        return refuse(gate.status, gate.code, gate.reason, report, ev)
    if inner.status != _CONVERGED:
        code = (
            "nonfinite_products"
            if inner.status == "nonfinite"
            else f"map_{inner.status}"
        )
        return NLPSolutionMap(
            status=inner.status,
            reason=inner.reason,
            reason_code=code,
            report=report,
            solution_map=inner,
            evaluator=ev,
            parameter_size=p,
            thresholds=thresholds,
            tolerance=tol,
        )
    return NLPSolutionMap(
        status=_CONVERGED,
        reason="",
        reason_code="ok",
        report=report,
        solution_map=inner,
        evaluator=ev,
        parameter_size=p,
        thresholds=thresholds,
        tolerance=tol,
    )


# ---------------------------------------------------------------------------
# Checks of the user's callbacks and of the derivative by re-solves
# ---------------------------------------------------------------------------


@_equation("EQ-IMPL-NLP-001")
@_scientific_method(
    "uncertis.check_parameter_derivatives",
    operation="numerics.implicit.derivative_validation",
)
def check_parameter_derivatives(  # noqa: C901 - one table of four comparisons
    parametric: ParametricNLP,
    theta: Sequence[float],
    x: Sequence[float],
    equality_multipliers: Sequence[float] = (),
    inequality_multipliers: Sequence[float] = (),
    *,
    step: float = 1e-6,
    tolerance: float = 1e-5,
) -> ParameterDerivativeCheck:
    """Compare the parameter callbacks with central differences of the problem.

    At the fixed point ``x`` and fixed multipliers the problem is rebuilt at
    ``theta +- h e_k`` and ``d (grad f) / d theta``, ``d c / d theta``,
    ``d g / d theta`` and the derivative of the Lagrangian gradient
    ``grad f + Jc' lambda + Jg' nu`` (the three callbacks together) are
    differenced. A forgotten mixed term shows in ``lagrangian_error``.

    Args:
        parametric: The problem family.
        theta: Parameters.
        x: Primal point (inside the domain of every perturbed problem).
        equality_multipliers: ``lambda`` used for the mixed term.
        inequality_multipliers: ``nu`` of the user rows used for the mixed
            term.
        step: Relative step ``h = step max(1, |theta_k|)``.
        tolerance: Accepted scaled error.

    Returns:
        A :class:`ParameterDerivativeCheck`.

    Raises:
        SolutionDerivativeInputError: On malformed arguments.

    Equation:
        [EQ-IMPL-NLP-001].

    References:
        [EQ-IMPL-NLP-001].

    """
    h_rel = _positive("step", step)
    tol = _positive("tolerance", tolerance)
    p = int(parametric.parameter_size)
    try:
        theta_v = _vector("theta", theta, p)
        ev0 = _Evaluator(parametric.build(theta_v))
        n, m, q = ev0.n, ev0.m, ev0.p_user
        x_v = _vector("x", x, n)
        lam = _vector("equality_multipliers", equality_multipliers, m)
        nu = _vector("inequality_multipliers", inequality_multipliers, q)
    except _Gate as gate:
        raise SolutionDerivativeInputError(gate.reason) from gate

    def zeros(rows: int) -> Matrix:
        """Return a ``rows x p`` zero matrix.

        Args:
            rows: Number of rows.

        Returns:
            The matrix.

        References:
            No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL].

        """
        return tuple((0.0,) * p for _ in range(rows))

    def lagrangian_gradient(point: Vector) -> Vector:
        """Return ``grad f + Jc' lambda + Jg'_user nu`` at fixed multipliers.

        Args:
            point: Parameters.

        Returns:
            The vector.

        References:
            [EQ-IMPL-NLP-001].

        """
        ev = _Evaluator(parametric.build(point))
        grad = ev.gradient(x_v)
        jc = ev.equality_jacobian(x_v)
        jg = ev.inequality_jacobian(x_v)[:q]
        return tuple(
            math.fsum(
                [grad[j]]
                + [jc[i][j] * lam[i] for i in range(m)]
                + [jg[i][j] * nu[i] for i in range(q)]
            )
            for j in range(n)
        )

    errors = {"gradient": 0.0, "equality": 0.0, "inequality": 0.0, "lagrangian": 0.0}
    try:
        a_grad = _matrix(
            "gradient_theta", parametric.gradient_theta(x_v, theta_v), n, p
        )
        a_eq = zeros(m)
        if parametric.equality_theta is not None and m:
            a_eq = _matrix(
                "equality_theta", parametric.equality_theta(x_v, theta_v), m, p
            )
        a_in = zeros(q)
        if parametric.inequality_theta is not None and q:
            a_in = _matrix(
                "inequality_theta", parametric.inequality_theta(x_v, theta_v), q, p
            )
        mix_eq = zeros(n)
        if parametric.equality_mixed is not None and m:
            mix_eq = _matrix(
                "equality_mixed", parametric.equality_mixed(x_v, lam, theta_v), n, p
            )
        mix_in = zeros(n)
        if parametric.inequality_mixed is not None and q:
            mix_in = _matrix(
                "inequality_mixed", parametric.inequality_mixed(x_v, nu, theta_v), n, p
            )
        for k in range(p):
            h = h_rel * max(1.0, abs(theta_v[k]))
            plus = tuple(v + (h if i == k else 0.0) for i, v in enumerate(theta_v))
            minus = tuple(v - (h if i == k else 0.0) for i, v in enumerate(theta_v))
            evp = _Evaluator(parametric.build(plus))
            evm = _Evaluator(parametric.build(minus))
            table = (
                (
                    "gradient",
                    evp.gradient(x_v),
                    evm.gradient(x_v),
                    [r[k] for r in a_grad],
                ),
                (
                    "equality",
                    evp.equality_values(x_v),
                    evm.equality_values(x_v),
                    [r[k] for r in a_eq],
                ),
                (
                    "inequality",
                    evp.inequality_values(x_v)[:q],
                    evm.inequality_values(x_v)[:q],
                    [r[k] for r in a_in],
                ),
                (
                    "lagrangian",
                    lagrangian_gradient(plus),
                    lagrangian_gradient(minus),
                    [a_grad[i][k] + mix_eq[i][k] + mix_in[i][k] for i in range(n)],
                ),
            )
            for name, up, down, exact in table:
                numeric = [(a - b) / (2.0 * h) for a, b in zip(up, down, strict=True)]
                scale = max([1.0, *(abs(v) for v in exact), *(abs(v) for v in numeric)])
                err = max(
                    (abs(a - b) for a, b in zip(numeric, exact, strict=True)),
                    default=0.0,
                )
                errors[name] = max(errors[name], err / scale)
    except _Gate as gate:
        raise SolutionDerivativeInputError(gate.reason) from gate
    return ParameterDerivativeCheck(
        errors["gradient"],
        errors["equality"],
        errors["inequality"],
        errors["lagrangian"],
        h_rel,
        tol,
        all(v <= tol for v in errors.values()),
    )


@_equation("EQ-IMPL-NLP-002")
def _branch_label(
    parametric: ParametricNLP,
    theta: Vector,
    result: NLPResultLike,
    thresholds: _Thresholds,
) -> tuple[str, ...]:
    """Return the active-set label of a re-solve (strict and weak rows).

    Args:
        parametric: The problem family.
        theta: Parameters of the re-solve.
        result: Its result.
        thresholds: Margin thresholds of the base map.

    Returns:
        ``"a:<row>"`` for strictly active, ``"w:<row>"`` for weakly active and
        ``"x:<row>"`` for ambiguous rows, or ``("failed",)`` if the label could
        not be computed.

    References:
        [EQ-IMPL-NLP-002].

    """
    try:
        problem = parametric.build(theta)
        ev = _Evaluator(problem)
        x = _vector("x", result.x, ev.n, finite=False)
        lo = _vector("lower", result.lower_multipliers, ev.n, finite=False)
        up = _vector("upper", result.upper_multipliers, ev.n, finite=False)
        nu_user = _vector("nu", result.inequality_multipliers, ev.p_user, finite=False)
        nu = ev.stack(nu_user, lo, up)
        _t_eq, t_in = ev.row_scales(result)
        g = ev.inequality_values(x)
        active, _inactive, weak, ambiguous, _p, _d = _classify(
            g,
            nu,
            t_in,
            float(problem.objective_scale),
            thresholds.primal,
            thresholds.dual,
        )
    except _Gate:
        return ("failed",)
    labels = ev.labels()
    return (
        *(f"a:{labels[i]}" for i in active),
        *(f"w:{labels[i]}" for i in weak),
        *(f"x:{labels[i]}" for i in ambiguous),
    )


@_equation("EQ-IMPL-KKT-006")
@_scientific_method(
    "uncertis.resolve_check", operation="numerics.implicit.derivative_validation"
)
def resolve_check(
    solution_map: NLPSolutionMap,
    parametric: ParametricNLP,
    theta: Sequence[float],
    solve: Callable[[NLPProblemLike, Vector], NLPResultLike],
    cold_start: Sequence[float],
    direction: Sequence[float],
    *,
    steps: Sequence[float] = FINITE_DIFFERENCE_STEPS,
    tolerance: float = 1e-5,
    plateau_factor: float = 10.0,
) -> ResolveCheck:
    """Check a primal derivative against re-solves at ``theta +- h d``.

    Every re-solve (and the base solve) calls ``solve(problem, cold_start)``
    with the SAME start, so no warm start can carry the base solution into a
    perturbed solve; a re-solve that is not ``"converged"`` or whose active set
    differs from the base one is excluded from the study, and the study reports
    the plateau of steps. The implicit derivative checked is ``dx`` of
    ``solution_map.jvp(direction)``; the comparison is
    ``finite_difference_study`` with that derivative as the reference. The
    re-solves must be accurate to several orders below ``h |dx|``: a solver
    tolerance of ``1e-8`` supports steps down to about ``1e-4`` of ``theta``.

    Args:
        solution_map: The map under test (a refused map is not validated).
        parametric: The problem family.
        theta: The parameters of the map.
        solve: ``(problem, start) -> result`` of a fresh solve.
        cold_start: The start used for every solve.
        direction: Parameter direction ``d``.
        steps: Relative step grid of the study.
        tolerance: Agreement tolerance relative to ``max(1, |dx|)``.
        plateau_factor: As in ``finite_difference_study``.

    Returns:
        A :class:`ResolveCheck`.

    Raises:
        SolutionDerivativeInputError: On malformed arguments.

    Equation:
        [EQ-IMPL-KKT-006].

    References:
        [EQ-IMPL-KKT-006].

    """
    known_number(tolerance, "tolerance")
    known_number(plateau_factor, "plateau_factor")
    finite_entries((theta, direction), "theta and direction")
    try:
        start = _vector("cold_start", cold_start, len(cold_start))
    except _Gate as gate:
        raise SolutionDerivativeInputError(gate.reason) from gate
    tangent = solution_map.jvp(direction)
    if tangent.dx is None:
        return ResolveCheck(
            tangent.status, tangent.reason, None, None, 0, start, None, True
        )
    theta_v = tuple(float(v) for v in theta)
    results: dict[Vector, NLPResultLike] = {}
    resolves = 0
    thresholds = solution_map._thresholds  # noqa: SLF001 - same module

    def resolve(point: Vector) -> Sequence[float]:
        """Solve the problem at ``point`` from the cold start.

        Args:
            point: Parameters.

        Returns:
            The primal point.

        References:
            [EQ-IMPL-KKT-006].

        """
        nonlocal resolves
        resolves += 1
        outcome = solve(parametric.build(point), start)
        results[point] = outcome
        return tuple(float(v) for v in outcome.x)

    def accept(point: Vector, _x: Vector) -> bool:
        """Return whether the re-solve at ``point`` converged.

        Args:
            point: Parameters.
            _x: Its primal point (unused).

        Returns:
            ``True`` for a converged re-solve.

        References:
            [EQ-IMPL-KKT-006].

        """
        outcome = results[point]
        return outcome.status == _CONVERGED and bool(outcome.converged)

    def branch(point: Vector, _x: Vector) -> object:
        """Return the active-set label of the re-solve at ``point``.

        Args:
            point: Parameters.
            _x: Its primal point (unused).

        Returns:
            The label.

        References:
            [EQ-IMPL-KKT-006].

        """
        return _branch_label(parametric, point, results[point], thresholds)

    study = finite_difference_study(
        resolve,
        theta_v,
        direction,
        reference=tangent.dx,
        steps=steps,
        accept=accept,
        branch=branch,
        tolerance=tolerance,
        plateau_factor=plateau_factor,
    )
    base = results.get(theta_v)
    base_label = (
        None if base is None else _branch_label(parametric, theta_v, base, thresholds)
    )
    if study.agrees is None:
        status, reason = "unsupported", "no re-solve was accepted"
    elif study.agrees:
        status, reason = _CONVERGED, ""
    else:
        status = "breakdown"
        reason = (
            f"the best central difference differs from the implicit derivative "
            f"by {study.best_error:.3e}, above the tolerance {tolerance:.1e}"
        )
    return ResolveCheck(
        status,
        reason,
        study,
        tangent.dx,
        resolves,
        start,
        base_label,
        study.branch_consistent,
    )
