"""A small primal-dual barrier Newton method for nonlinear programs.

:func:`minimize_interior_point` solves ``min f(x)`` subject to ``c(x) = 0``,
``g(x) <= 0`` and ``l <= x <= u`` (a :class:`NonlinearProblem`, one sign
convention ``L = f + lambda'c + nu'g``, ``nu >= 0``) by the method of
primal-dual barrier Newton steps on the slack form ``g(x) + s = 0``, ``s > 0``,
``nu > 0`` [EQ-OPT-NLP-002]. It is a reference method: dense, small and
auditable, not a replacement for a production solver.

One iteration at the current ``(x, s, lambda, nu)`` and barrier parameter
``mu``:

1. the residuals ``r_d = grad f + Jc'lambda + Jg'nu``, ``r_c = c``,
   ``r_g = g + s`` and ``r_mu = S nu - mu e``;
2. elimination of ``ds`` and ``d nu`` leaves the symmetric system
   ``[W + Jg' Sigma Jg + delta I, Jc'; Jc, -gamma I] [dx; dlambda] = [-r_d -
   Jg'(nu g + mu e)/s; -r_c]`` with ``Sigma = diag(nu / s)`` and ``W`` the exact
   Lagrangian Hessian. It is factored by
   :func:`uncertis.numerics.linalg.symmetric_indefinite_factorization`; the inertia must
   be ``(n, m, 0)`` (positive definite on the null space of ``Jc``, full
   rank). If it is not, ``gamma`` and then ``delta`` are raised (by the rule
   documented in ``_factor_step``) and EVERY shift is recorded per iteration
   and in the diagnostics [EQ-OPT-NLP-002];
3. ``ds = -r_g - Jg dx`` and ``d nu = -(r_mu + nu ds) / s``;
4. fraction to the boundary: ``alpha_p`` is the largest step in ``(0, 1]``
   with ``s + alpha ds >= (1 - tau) s``, ``alpha_d`` the same for ``nu``,
   ``tau = max(0.99, 1 - mu)``;
5. a backtracking line search on the l1 merit function
   ``phi = f - mu sum log s + rho (||c||_1 + ||g + s||_1)`` with the Armijo
   test against the model ``D = grad f' dx - mu sum ds / s - rho theta_dec``
   (``theta_dec`` the decrease of the linearised violation, which may be
   negative when the dual shift ``gamma`` acts: ``D`` is not clipped, and it
   stays an upper bound of the true directional derivative), and ``rho`` raised
   until ``D <= -0.1 rho theta_dec`` [EQ-OPT-NLP-003]. A step with ``D >= 0``
   is NOT a descent direction: no line search is run on it, it counts as a
   failed line search (reset of ``nu``, then ``"stagnation"``). A trial whose
   objective or constraints raise a domain error or are not finite is
   REJECTED like a trial with too little decrease, and the last valid state
   is kept; ``lambda`` moves with
   ``alpha_p``, ``nu`` with ``alpha_d``, and ``nu`` is kept within a factor
   ``1e10`` of ``mu / s``. If the line search fails once, ``nu`` is reset to
   ``mu / s`` (counted) and the step is recomputed; a second failure stops
   with ``"stagnation"``.

The barrier parameter is decreased monotonically
(``mu <- max(tol / 10, min(0.2 mu, mu^1.5))``) whenever the scaled barrier residual is
at most ``10 mu``. The start need not be feasible: ``s`` starts at ``max(-g, floor)``
and the violation is part of the merit. CONVERGENCE IS DECIDED ONLY ON THE ORIGINAL KKT
residual (stationarity, ``||c||``, ``[g]_+``, dual sign, ``|nu_i g_i|``) of the returned
``(x, lambda, nu)`` within ``tolerance`` in the scaled units of
:mod:`uncertis.numerics.optimize.constrained.nlp`; the barrier residual is reported but
never accepted as optimality.

Opt-in filter route. ``globalization="filter"`` replaces the merit test of step 5 by the
filter line search of :mod:`uncertis.numerics.optimize.constrained.filter_line_search`
[EQ-OPT-FILTER-001]: a trial is judged on the pair ``(theta, phi)`` (scaled
infeasibility, barrier objective at the current ``mu``), accepted as an ``f`` step
(switching condition and Armijo decrease) or an ``h`` step (sufficient decrease of one
of the two, the filter grows), and when no step length above the minimal one is accepted
a feasibility restoration phase of damped Gauss-Newton steps on the violation runs from
the last valid iterate [EQ-OPT-FILTER-002]. The filter is emptied whenever ``mu``
changes. The result is then a
:class:`uncertis.numerics.optimize.constrained.filter_line_search.FilterNLPResult`. The
default ``globalization="merit"`` is the iteration described above, unchanged.

Opt-in variable scaling. ``variable_scaling=VariableScaling(scales)`` runs the whole
iteration in ``z = S^-1 x`` [EQ-NUM-SCALE-001]: the objective is ``f(S z)`` (gradient
``S grad f``, Hessian ``S H S``), a constraint row has the Jacobian ``J S``, the bounds
are ``l / S`` and ``u / S``, and every variable scale of the scaled problem is one, so
``S`` replaces ``variable_scale`` of the problem in the scaled residuals. The result is
mapped back: ``x = S z``; ``lambda`` and the multipliers of the constraint rows are
unchanged; a bound multiplier is divided by ``s_j`` and a bound slack multiplied by it;
``kkt`` is the residual of the ORIGINAL problem at ``x`` (with ``variable_scale = S``)
and ``converged`` needs both it and the residual of the scaled run within ``tolerance``.
A Farkas vector is checked again on the original rows. The report
(``result.variable_scaling``) holds ``z``, the scaled and the original residual. Without
the option nothing changes. The method is affine invariant up to its absolute
thresholds (the slack floor, the shifts of ``_factor_step``, ``mu0``, the step test),
so the gain is where those thresholds meet badly scaled rows or bounds. The option is
not combined with the filter route.

Opt-in second-order correction. ``second_order_correction=True`` follows a rejected
first trial point of the merit line search (the full fraction-to-boundary step) by one
corrected step. With the residual ``r = (c, g + s)`` of the stacked rows, the trial
point has ``r_trial`` and the corrected step solves the SAME factored system with
``r_soc = alpha r + r_trial`` in place of ``r``; if the corrected point passes the same
Armijo test (with the slope model of the original step) it is taken, otherwise the
backtracking goes on from the original step. For an affine row
``r_trial = (1 - alpha) r`` and the correction vanishes. It is the correction against
the Maratos effect (a full step near a solution that raises the merit function),
written from the rule that is classical for SQP and is applied here to the slack form;
the sources were not read (ADR-0461). The result is an :class:`InteriorPointResult`
that counts the corrections tried and accepted. Without the option nothing changes; not
combined with the filter.

Failure labels. A run that ends in ``"max_iterations"``, ``"stagnation"``,
``"singular"`` (no shift gave the inertia: the factorization broke down) or
``"nonfinite"`` keeps that label unless there is EVIDENCE of infeasibility: a checked
Farkas vector (``"infeasible_certified"``, or ``"suspected_infeasible"`` when only the
compensated check passes), or a violation that is stationary at a positive value AND
that no probed direction decreases AT THE STATIONARY POINT (the end point of the
Levenberg-Marquardt steps, not the last iterate; the test shared with
:func:`uncertis.numerics.optimize.constrained.sqp.minimize_sqp`, a local minimizer of
the violation up to the probes). A stationary violation that a probe decreases (a saddle
or maximum of the violation, as at the start ``x = 0`` of ``min x^2`` subject to
``1 - x^2 = 0``) is only noted in the message. Before ADR-0445 the probe was missing and
such runs were labelled ``"suspected_infeasible"`` although the problem is feasible.

Scope and limits (no claim beyond them): exact Hessian callbacks are required
(an approximation is never substituted); the default globalisation is a merit
function without a second-order correction or a restoration phase unless the opt-in
``second_order_correction`` is given (the filter route has a restoration phase and no
second-order correction), so the Maratos effect and some infeasible starts can end in
``"stagnation"`` or in many damped steps; no convergence theorem is claimed for the
correction as coded; a nonconvex
problem gives a first-order (KKT) point, never a global minimizer, and a saddle
point can be returned as ``"converged"`` (no second-order condition is
checked); an affine system declared ``linear`` that fails is searched for a
Farkas vector, and only a vector verified in exact rational arithmetic gives
``"infeasible_certified"``; a vector that is only approximately in the null
space, and a failure with a violation that is stationary at a positive value
and that no probe decreases there, give ``"suspected_infeasible"``
[EQ-OPT-NLP-004]. The method
solves the problem it is given: it makes no statement that the solution map
is differentiable (``NLPDiagnostics.derivative_claim == "none"``).

Common pitfalls:
    - ``converged`` after a small barrier residual alone would be wrong: at
      ``mu = 0.1`` the barrier solution of ``min (x-2)^2, x <= 1`` is
      ``x = 0.952...`` (a root of ``2 x^2 - 6 x + 3.9``), not ``1``.
    - A start outside ``log``'s domain raises ``"nonfinite"``; a trial outside
      it is rejected and the step shortened.
    - A Newton step that is not finite (it overflows although the gradient and
      the Hessian are finite) ends the run with ``"nonfinite"``, the last finite
      iterate and a message that says so.
    - A weakly active bound (``nu -> 0`` with ``g -> 0``) converges only at the
      rate of ``sqrt(mu)`` in the multiplier; the diagnostics list it.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-OPT-NLP-001], [EQ-OPT-NLP-002], [EQ-OPT-NLP-003], [EQ-OPT-NLP-004],
    [EQ-OPT-FILTER-001], [EQ-OPT-FILTER-002], [EQ-NUM-SCALE-001],
    [REF-NOCEDAL-WRIGHT-2006]. The
    primal-dual barrier method, the fraction-to-boundary rule and the
    multiplier safeguard are classical and were not read for this work.

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import infinity_norm as _norm_inf
from uncertis.numerics.implicit.scaling import ConstraintScaling, VariableScaling
from uncertis.numerics.linalg.dense import Matrix, Vector, solve_spd, symmetric_eigen
from uncertis.numerics.linalg.kkt import (
    SymmetricIndefiniteFactorization,
    assemble_kkt_matrix,
    symmetric_indefinite_factorization,
)
from uncertis.numerics.optimize.constrained.filter_line_search import (
    FeasibilityFilter,
    FilterNLPResult,
    FilterOptions,
    FilterStatistics,
    RestorationOutcome,
    restore_feasibility,
)
from uncertis.numerics.optimize.constrained.nlp import (
    BarrierRecord,
    BudgetExhaustedError,
    ConstraintBlock,
    CountedProblem,
    InfeasibilityCertificate,
    NLPDiagnostics,
    NLPEvaluationError,
    NLPKKTResidual,
    NLPResult,
    NonlinearProblem,
    _constraint_scales,
    _kkt_from_data,
    check_problem_derivatives,
    nlp_kkt_residual,
)

__all__ = [
    "InteriorPointResult",
    "SecondOrderStatistics",
    "VariableScalingReport",
    "minimize_interior_point",
]

_EPS = 2.0**-52
_KAPPA_EPSILON = 10.0
_KAPPA_SIGMA = 1e10
_MERIT_ETA = 1e-4
_MIN_STEP = 1e-10
_MAX_TRIALS = 60


class _Breakdown(Exception):
    """The reduced system could not be given the right inertia.

    References:
        [EQ-OPT-NLP-002]. No equation is evaluated.

    """


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _matvec(rows: Matrix, v: Sequence[float]) -> Vector:
    """Return ``J v``.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    return tuple(_dot(r, v) for r in rows)


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _rmatvec(rows: Matrix, w: Sequence[float], n: int) -> Vector:
    """Return ``J' w`` for ``J`` with ``n`` columns.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    return tuple(
        math.fsum(rows[i][j] * w[i] for i in range(len(rows))) for j in range(n)
    )


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _norm1(values: Sequence[float]) -> float:
    """Return the one-norm with compensated sums.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    return math.fsum(abs(v) for v in values)


@_equation("EQ-OPT-NLP-001")
def _scale_rows(rows: Matrix, scales: Sequence[float]) -> Matrix:
    """Return the rows multiplied by their scales.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """
    return tuple(tuple(t * v for v in r) for t, r in zip(scales, rows, strict=True))


@_equation("EQ-OPT-NLP-002")
def _bound_step(values: Sequence[float], steps: Sequence[float], tau: float) -> float:
    """Return the largest ``a`` in ``(0, 1]`` with ``v + a d >= (1 - tau) v``.

    References:
        [EQ-OPT-NLP-002]. No named equation is evaluated.

    """
    alpha = 1.0
    for v, d in zip(values, steps, strict=True):
        if d < 0.0:
            alpha = min(alpha, -tau * v / d)
    return alpha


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
        jc: Matrix,
        g: Vector,
        jg: Matrix,
    ) -> None:
        """Store the unscaled values at ``x``.

        References:
            [EQ-OPT-NLP-002]. No equation is evaluated.

        """
        self.x, self.f, self.grad = x, f, grad
        self.c, self.jc, self.g, self.jg = c, jc, g, jg


@_equation("EQ-OPT-NLP-002")
def _evaluate_values(
    counted: CountedProblem, x: Vector
) -> tuple[float, Vector, Vector]:
    """Evaluate ``f``, ``c`` and the stacked ``g`` at ``x``.

    Raises:
        NLPEvaluationError: Outside the domain or non-finite.

    References:
        [EQ-OPT-NLP-002]. No equation is evaluated.

    """
    return (
        counted.objective(x),
        counted.equality_values(x),
        counted.inequality_values(x),
    )


@_equation("EQ-OPT-NLP-002")
def _evaluate_all(
    counted: CountedProblem,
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


@_equation("EQ-OPT-NLP-002")
def _factor_step(
    h_tilde: Matrix,
    jc: Matrix,
    n: int,
    m: int,
    last_delta: float,
) -> tuple[SymmetricIndefiniteFactorization, Matrix, float, float]:
    """Factor the reduced system with the smallest shift tried that works.

    The rule: try ``(delta, gamma) = (0, 0)``. If the inertia is not
    ``(n, m, 0)`` and the factorization met a zero pivot or a zero eigenvalue
    (a rank-deficient ``Jc``), put ``gamma = 1e-8``; without a zero pivot the
    trouble is the curvature and ``gamma`` stays ``0``. If that is not enough
    raise ``delta`` from ``max(last_delta / 3, 1e-4)`` (from ``1e-4`` the
    first time) by the factor 8 (100 the first time) up to ``1e20``. The
    shifts that were used are returned and recorded.

    Returns:
        ``(factorization, matrix, delta, gamma)``.

    Raises:
        _Breakdown: If no shift up to ``1e20`` gives the inertia.

    References:
        [EQ-OPT-NLP-002]. No named equation is evaluated.

    """
    jacobian = jc if m else None

    def attempt(
        delta: float, gamma: float
    ) -> tuple[SymmetricIndefiniteFactorization, Matrix]:
        """Factor ``[H + delta I, Jc'; Jc, -gamma I]``.

        References:
            [EQ-OPT-NLP-002]. No named equation is evaluated.

        """
        matrix = assemble_kkt_matrix(
            h_tilde, jacobian, primal_shift=delta, dual_shift=gamma
        )
        return symmetric_indefinite_factorization(matrix), matrix

    def good(fact: SymmetricIndefiniteFactorization) -> bool:
        """Return whether the inertia is ``(n, m, 0)`` with no dropped column.

        References:
            [EQ-OPT-NLP-002]. No named equation is evaluated.

        """
        return fact.inertia == (n, m, 0) and fact.zero_pivots == 0

    fact, matrix = attempt(0.0, 0.0)
    if good(fact):
        return fact, matrix, 0.0, 0.0
    rank_trouble = fact.zero_pivots > 0 or fact.inertia[2] > 0
    gamma = 1e-8 if (m and rank_trouble) else 0.0
    delta = 0.0
    if gamma > 0.0:
        fact, matrix = attempt(0.0, gamma)
        if good(fact):
            return fact, matrix, 0.0, gamma
    delta = max(last_delta / 3.0, 1e-4) if last_delta > 0.0 else 1e-4
    factor = 100.0 if last_delta == 0.0 else 8.0
    while delta <= 1e20:
        fact, matrix = attempt(delta, gamma)
        if good(fact):
            return fact, matrix, delta, gamma
        delta *= factor
        factor = 8.0
    raise _Breakdown("no diagonal shift gave the required inertia")


@_equation("EQ-OPT-NLP-002")
def _solve_refined(
    fact: SymmetricIndefiniteFactorization, matrix: Matrix, rhs: Vector
) -> Vector:
    """Solve ``K z = rhs`` with up to three refinement steps.

    Refinement stops, keeping the last iterate, when a residual or a refined
    iterate is not finite; a first solution that is not finite (the step
    overflows) is therefore returned as it is, for the caller to refuse.

    References:
        [EQ-OPT-NLP-002]. No named equation is evaluated.

    """
    z = fact.solve(rhs)
    for _ in range(3):
        residual = _finite_residual(rhs, matrix, z)
        if residual is None:
            break
        if _norm_inf(residual) <= 8.0 * _EPS * (_norm_inf(rhs) + 1e-300):
            break
        step = fact.solve(residual)
        candidate = tuple(a + b for a, b in zip(z, step, strict=True))
        new = _finite_residual(rhs, matrix, candidate)
        if new is None or _norm_inf(new) >= _norm_inf(residual):
            break
        z = candidate
    return z


@_equation("EQ-OPT-NLP-002")
def _finite_residual(rhs: Vector, matrix: Matrix, z: Vector) -> Vector | None:
    """Return ``rhs - K z``, or ``None`` if a product or the sum is not finite.

    References:
        [EQ-OPT-NLP-002]. No named equation is evaluated.

    """
    out = []
    for r, row in zip(rhs, matrix, strict=True):
        terms = [-a * b for a, b in zip(row, z, strict=True)]
        if not all(math.isfinite(t) for t in terms):
            return None
        try:
            value = math.fsum([r, *terms])
        except OverflowError:
            return None
        out.append(value)
    return tuple(out)


@_equation("EQ-OPT-NLP-002")
def _barrier_error(
    kkt: NLPKKTResidual,
    c_hat: Vector,
    g_hat: Vector,
    s: Vector,
    nu: Vector,
    mu: float,
) -> float:
    """Return the scaled barrier residual (``s nu - mu`` for complementarity).

    References:
        [EQ-OPT-NLP-002]. No named equation is evaluated.

    """
    p = len(s)
    s_c = max(1.0, _norm1(nu) / (100.0 * p)) if p else 1.0
    return max(
        kkt.scaled_stationarity,
        _norm_inf(c_hat),
        _norm_inf([a + b for a, b in zip(g_hat, s, strict=True)]),
        max((abs(a * b - mu) for a, b in zip(s, nu, strict=True)), default=0.0) / s_c,
    )


@_equation("EQ-OPT-NLP-001")
def _active_diagnostics(
    state: _State,
    nu_hat: Vector,
    te: Vector,
    ti: Vector,
    start_norms: Vector,
    labels: tuple[str, ...],
    activity_tolerance: float,
    licq_tolerance: float,
    events: int,
    max_delta: float,
    max_gamma: float,
    spread: float,
) -> NLPDiagnostics:
    """Classify the active rows and measure the rank of their Jacobian.

    References:
        [EQ-OPT-NLP-001]. No named equation is evaluated.

    """
    n = len(state.x)
    g_hat = tuple(t * v for t, v in zip(ti, state.g, strict=True))
    strong: list[int] = []
    weak: list[int] = []
    for i, (g, nu) in enumerate(zip(g_hat, nu_hat, strict=True)):
        if g >= -activity_tolerance:
            (strong if nu > activity_tolerance else weak).append(i)
    rows: list[Vector] = [
        tuple(t * v for v in r) for t, r in zip(te, state.jc, strict=True)
    ]
    rows.extend(tuple(ti[i] * v for v in state.jg[i]) for i in (*strong, *weak))
    norms = [
        *start_norms[: len(te)],
        *(start_norms[len(te) + i] for i in (*strong, *weak)),
    ]
    normalised = [
        tuple(v / (nm if nm > 0.0 else 1.0) for v in r)
        for r, nm in zip(rows, norms, strict=True)
    ]
    k = len(normalised)
    rank = 0
    sigma_min = math.inf
    if k:
        gram = tuple(
            tuple(_dot(normalised[i], normalised[j]) for j in range(k))
            for i in range(k)
        )
        eigenvalues, _ = symmetric_eigen(gram)
        sigmas = [math.sqrt(max(v, 0.0)) for v in eigenvalues]
        sigma_min = min(sigmas)
        rank = sum(1 for v in sigmas if v > 1e-8)
    licq: Literal["holds", "fails"] = (
        "holds" if rank == k and (k == 0 or sigma_min > licq_tolerance) else "fails"
    )
    del n
    return NLPDiagnostics(
        active_inequalities=tuple(labels[i] for i in strong),
        weakly_active=tuple(labels[i] for i in weak),
        strict_complementarity=not weak,
        active_rank=rank,
        active_rows=k,
        active_sigma_min=sigma_min if k else math.nan,
        licq=licq,
        row_norm_spread=spread,
        regularization_events=events,
        max_primal_shift=max_delta,
        max_dual_shift=max_gamma,
    )


@_equation("EQ-OPT-NLP-004")
def _linear_certificate(
    counted: CountedProblem, start: Vector
) -> InfeasibilityCertificate | None:
    """Search for a checked Farkas certificate of an affine system.

    Applies only when every constraint block is declared ``linear`` (and checks
    the declaration at a second point). The sum of squared violations
    ``1/2 ||c||^2 + 1/2 ||[g]_+||^2`` is reduced by Gauss-Newton steps on the
    violated rows; at a stationary point with nonzero violation the violation
    vector ``y = (c, [g]_+)`` satisfies ``A'y = 0``, ``y_in >= 0`` and
    ``b'y = ||y||^2 > 0``. ``y`` is scaled by a power of two and verified in
    exact rational arithmetic on the stored floats, or else by compensated
    sums (see :class:`InfeasibilityCertificate`). ``None`` means that no
    certificate was found, not that the system is feasible.

    References:
        [EQ-OPT-NLP-004]. Classical (Farkas), not read.

    """
    problem = counted.problem
    for block in (problem.equality, problem.inequality):
        if block is not None and not block.linear:
            return None
    n = counted.n
    x0 = tuple(0.0 for _ in range(n))
    probe = tuple(0.37 + 0.11 * j for j in range(n))
    try:
        a_eq = counted.equality_jacobian(x0)
        b_eq = tuple(v for v in counted.equality_values(x0))
        a_in = counted.inequality_jacobian(x0)
        b_in_all = counted.inequality_values(x0)
        # The bound rows are affine by construction; the user rows were declared.
        eq_probe = counted.equality_values(probe)
        in_probe = counted.inequality_values(probe)
    except NLPEvaluationError:
        return None
    for rows, b, values in (
        (a_eq, b_eq, eq_probe),
        (a_in, b_in_all, in_probe),
    ):
        for i, row in enumerate(rows):
            model = math.fsum([b[i], *(v * w for v, w in zip(row, probe, strict=True))])
            if abs(model - values[i]) > 1e-9 * (1.0 + abs(values[i])):
                return None
    m, p = len(a_eq), len(a_in)
    x = list(start) if len(start) == n else list(x0)

    def violations(point: Sequence[float]) -> tuple[list[float], list[float]]:
        """Return ``(A_eq x + b_eq, A_in x + b_in)``.

        References:
            [EQ-OPT-NLP-004]. No named equation is evaluated.

        """
        return (
            [math.fsum([b_eq[i], _dot(a_eq[i], point)]) for i in range(m)],
            [math.fsum([b_in_all[i], _dot(a_in[i], point)]) for i in range(p)],
        )

    def objective(point: Sequence[float]) -> float:
        """Return ``1/2 ||c||^2 + 1/2 ||[g]_+||^2``.

        References:
            [EQ-OPT-NLP-004]. No named equation is evaluated.

        """
        ce, gi = violations(point)
        return 0.5 * math.fsum(v * v for v in ce) + 0.5 * math.fsum(
            max(v, 0.0) ** 2 for v in gi
        )

    for _ in range(400):
        ce, gi = violations(x)
        active: list[Vector] = [a_eq[i] for i in range(m)]
        resid = list(ce)
        for i in range(p):
            if gi[i] > 0.0:
                active.append(a_in[i])
                resid.append(gi[i])
        rows = tuple(active)
        if not rows:
            return None
        gradient = _rmatvec(tuple(rows), resid, n)
        size = max(_norm_inf(resid), 1e-300)
        if _norm_inf(gradient) <= 1e-14 * size * max(
            1.0, max(_norm_inf(r) for r in rows)
        ):
            break
        gram = tuple(
            tuple(
                math.fsum(rows[k][i] * rows[k][j] for k in range(len(rows)))
                + (1e-12 if i == j else 0.0)
                for j in range(n)
            )
            for i in range(n)
        )
        try:
            direction = solve_spd(gram, tuple(-v for v in gradient))
        except ValueError:
            return None
        base = objective(x)
        t = 1.0
        while t > 1e-12:
            trial = [a + t * d for a, d in zip(x, direction, strict=True)]
            if objective(trial) < base:
                x = trial
                break
            t *= 0.5
        else:
            break
    ce, gi = violations(x)
    y_eq = list(ce)
    y_in = [max(v, 0.0) for v in gi]
    top = max(_norm_inf(y_eq), _norm_inf(y_in))
    if top == 0.0:
        return None
    scale = 2.0 ** -math.frexp(top)[1]
    y_eq = [v * scale for v in y_eq]
    y_in = [v * scale for v in y_in]
    return _verify_certificate(a_eq, b_eq, a_in, b_in_all, y_eq, y_in, n)


@_equation("EQ-OPT-NLP-004")
def _violation_stationary_point(
    counted: CountedProblem, start: Vector, te: Vector, ti: Vector, reference: float
) -> Vector | None:
    """Return the stationary point of the violation reached from ``start``, or ``None``.

    Levenberg-Marquardt steps reduce ``1/2 ||(T c, [T g]_+)||^2`` from the
    last valid iterate (at most 200 steps). The answer is the END POINT of
    the steps (not ``start``, which can be far from it) when the
    value there is positive (above ``1e-6`` of the start value or ``1e-12``) and the
    gradient is below ``1e-6 ||r||`` times ``reference`` (the largest scaled
    row norm of the Jacobian at the START, so that a Jacobian that has
    collapsed is not mistaken for a stationary point by its own smallness):
    a local minimizer of the infeasibility, which suggests but does not prove
    that the problem is infeasible (another start may be feasible).

    Raises:
        NLPEvaluationError: If the evaluation fails.
        BudgetExhaustedError: If the budget is used up.

    References:
        [EQ-OPT-NLP-004]. No named equation is evaluated.

    """
    n = counted.n
    x = tuple(start)

    def measure(point: Vector) -> tuple[float, list[Vector], list[float]]:
        """Return the value, the active rows and the violation vector.

        References:
            [EQ-OPT-NLP-004]. No named equation is evaluated.

        """
        c = tuple(
            t * v for t, v in zip(te, counted.equality_values(point), strict=True)
        )
        g = tuple(
            t * v for t, v in zip(ti, counted.inequality_values(point), strict=True)
        )
        jc = _scale_rows(counted.equality_jacobian(point), te)
        jg = _scale_rows(counted.inequality_jacobian(point), ti)
        rows = [*jc, *(jg[i] for i, v in enumerate(g) if v > 0.0)]
        resid = [*c, *(v for v in g if v > 0.0)]
        return 0.5 * math.fsum(v * v for v in resid), rows, resid

    value, rows, resid = measure(x)
    initial = value
    damping = 1e-3
    for _ in range(200):
        if not rows:
            return None
        gradient = _rmatvec(tuple(rows), resid, n)
        if _norm_inf(gradient) <= 1e-6 * _norm_inf(resid) * reference:
            return x if value > max(1e-6 * initial, 1e-12) else None
        gram = tuple(
            tuple(
                math.fsum(r[i] * r[j] for r in rows) + (damping if i == j else 0.0)
                for j in range(n)
            )
            for i in range(n)
        )
        try:
            step = solve_spd(gram, tuple(-v for v in gradient))
        except ValueError:
            damping *= 10.0
            continue
        trial = tuple(a + b for a, b in zip(x, step, strict=True))
        try:
            new_value, new_rows, new_resid = measure(trial)
        except NLPEvaluationError:
            damping *= 10.0
            continue
        if new_value < value:
            x, value, rows, resid = trial, new_value, new_rows, new_resid
            damping = max(damping / 3.0, 1e-12)
        else:
            damping *= 10.0
            if damping > 1e12:
                break
    return None


@_equation("EQ-OPT-NLP-004")
def _rational_nullspace(
    columns: list[list[Fraction]], rows: int
) -> list[list[Fraction]]:
    """Return a basis of ``{z : M z = 0}`` for ``M`` given by its columns.

    ``M`` has ``rows`` rows and ``len(columns)`` columns; the elimination is
    Gauss-Jordan in exact rational arithmetic.

    References:
        [EQ-OPT-NLP-004]. No named equation is evaluated.

    """
    k = len(columns)
    matrix = [[columns[j][i] for j in range(k)] for i in range(rows)]
    pivots: list[int] = []
    r = 0
    for c in range(k):
        pivot = next((i for i in range(r, rows) if matrix[i][c] != 0), None)
        if pivot is None:
            continue
        matrix[r], matrix[pivot] = matrix[pivot], matrix[r]
        scale = matrix[r][c]
        matrix[r] = [v / scale for v in matrix[r]]
        for i in range(rows):
            if i != r and matrix[i][c] != 0:
                factor = matrix[i][c]
                matrix[i] = [
                    a - factor * b for a, b in zip(matrix[i], matrix[r], strict=True)
                ]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    basis: list[list[Fraction]] = []
    for free in range(k):
        if free in pivots:
            continue
        z = [Fraction(0)] * k
        z[free] = Fraction(1)
        for row, c in enumerate(pivots):
            z[c] = -matrix[row][free]
        basis.append(z)
    return basis


@_equation("EQ-OPT-NLP-004")
def _solve_rational(
    gram: list[list[Fraction]], rhs: list[Fraction]
) -> list[Fraction] | None:
    """Solve a small nonsingular rational system by Gaussian elimination.

    References:
        [EQ-OPT-NLP-004]. No named equation is evaluated.

    """
    size = len(rhs)
    aug = [[*gram[i], rhs[i]] for i in range(size)]
    for c in range(size):
        pivot = next((i for i in range(c, size) if aug[i][c] != 0), None)
        if pivot is None:
            return None
        aug[c], aug[pivot] = aug[pivot], aug[c]
        scale = aug[c][c]
        aug[c] = [v / scale for v in aug[c]]
        for i in range(size):
            if i != c and aug[i][c] != 0:
                factor = aug[i][c]
                aug[i] = [a - factor * b for a, b in zip(aug[i], aug[c], strict=True)]
    return [aug[i][size] for i in range(size)]


@_equation("EQ-OPT-NLP-004")
def _exact_farkas_vector(
    rows: list[Vector],
    offsets: Sequence[float],
    guess: Sequence[float],
    equality_count: int,
    n: int,
) -> list[Fraction] | None:
    """Return a rational ``y`` (``A'y = 0``, ``y_in >= 0``, ``b'y > 0``) or ``None``.

    The support is the rows where ``guess`` is nonzero (inequality rows where
    it is positive). The null space of ``A_S'`` is computed in exact rational
    arithmetic on the stored floats and ``guess`` is projected on it (least
    squares, exact); rows whose projected entry is negative leave the support
    and the projection is repeated.

    References:
        [EQ-OPT-NLP-004]. No named equation is evaluated.

    """
    support = [
        i for i, v in enumerate(guess) if (v != 0.0 if i < equality_count else v > 0.0)
    ]
    while support:
        columns = [[Fraction(rows[i][j]) for j in range(n)] for i in support]
        basis = _rational_nullspace(columns, n)
        if not basis:
            return None
        target = [Fraction(guess[i]) for i in support]
        gram = [
            [
                sum((a * b for a, b in zip(u, v, strict=True)), Fraction(0))
                for v in basis
            ]
            for u in basis
        ]
        rhs = [
            sum((a * b for a, b in zip(u, target, strict=True)), Fraction(0))
            for u in basis
        ]
        coefficients = _solve_rational(gram, rhs)
        if coefficients is None:
            return None
        values = [
            sum((coefficients[a] * basis[a][k] for a in range(len(basis))), Fraction(0))
            for k in range(len(support))
        ]
        negative = [
            support[k]
            for k, v in enumerate(values)
            if support[k] >= equality_count and v < 0
        ]
        if negative:
            support = [i for i in support if i not in negative]
            continue
        y = [Fraction(0)] * len(guess)
        for k, i in enumerate(support):
            y[i] = values[k]
        gap = sum((Fraction(offsets[i]) * y[i] for i in range(len(y))), Fraction(0))
        return y if gap > 0 else None
    return None


@_equation("EQ-OPT-NLP-004")
def _verify_certificate(
    a_eq: Matrix,
    b_eq: Vector,
    a_in: Matrix,
    b_in: Vector,
    y_eq: list[float],
    y_in: list[float],
    n: int,
) -> InfeasibilityCertificate | None:
    """Return an exact Farkas vector, else compensated evidence, else ``None``.

    The exact vector is a rational projection of ``(y_eq, y_in)`` on the null
    space of ``A'`` restricted to its support (see ``_exact_farkas_vector``).
    Failing that, the floats are checked with compensated sums and returned
    as ``verification == "compensated"`` (evidence, not a proof) with the
    radius of the box in which they exclude a feasible point.

    References:
        [EQ-OPT-NLP-004]. No named equation is evaluated.

    """
    if any(v < 0.0 for v in y_in):
        return None
    rows = [*a_eq, *a_in]
    offsets = [*b_eq, *b_in]
    m = len(a_eq)
    guess = [*y_eq, *y_in]
    exact = _exact_farkas_vector(rows, offsets, guess, m, n)
    if exact is not None:
        exact_total = sum(
            (Fraction(b) * v for b, v in zip(offsets, exact, strict=True)),
            Fraction(0),
        )
        floats = [float(v) for v in exact]
        residual = max(
            (
                abs(
                    sum(
                        (
                            Fraction(rows[i][j]) * Fraction(floats[i])
                            for i in range(len(rows))
                        ),
                        Fraction(0),
                    )
                )
                for j in range(n)
            ),
            default=Fraction(0),
        )
        return InfeasibilityCertificate(
            equality=tuple(floats[:m]),
            inequality=tuple(floats[m:]),
            gap=float(exact_total),
            stationarity=float(residual),
            verification="exact",
            exact_equality=tuple(exact[:m]),
            exact_inequality=tuple(exact[m:]),
        )
    y = guess
    stationarity = 0.0
    for j in range(n):
        terms = [rows[i][j] * y[i] for i in range(len(rows))]
        total = math.fsum(terms)
        size = math.fsum(abs(t) for t in terms)
        if abs(total) > 1e-10 * size:
            return None
        stationarity = max(stationarity, abs(total))
    gap_terms = [b * v for b, v in zip(offsets, y, strict=True)]
    gap = math.fsum(gap_terms)
    if not gap > 1e-6 * math.fsum(abs(t) for t in gap_terms):
        return None
    exact_gap = sum(
        (Fraction(b) * Fraction(v) for b, v in zip(offsets, y, strict=True)),
        Fraction(0),
    )
    residual_l1 = sum(
        (
            abs(
                sum(
                    (Fraction(rows[i][j]) * Fraction(y[i]) for i in range(len(rows))),
                    Fraction(0),
                )
            )
            for j in range(n)
        ),
        Fraction(0),
    )
    radius = (
        math.inf
        if residual_l1 == 0 or exact_gap <= 0
        else float(exact_gap / residual_l1)
    )
    if exact_gap <= 0:
        return None
    return InfeasibilityCertificate(
        equality=tuple(y[:m]),
        inequality=tuple(y[m:]),
        gap=gap,
        stationarity=stationarity,
        verification="compensated",
        box_radius=radius,
    )


@_equation("EQ-OPT-SQP-001")
def _no_probe_decreases(
    counted: CountedProblem, x: Vector, te: Vector, ti: Vector
) -> bool:
    """Return whether no probed step decreases the scaled violation at ``x``.

    The value is ``1/2 ||(T c, [T g]_+)||^2``; the probes are ``+-h e_j`` and
    ``+-h (1, ..., 1) / sqrt(n)`` with ``h = 1e-3 (1 + ||x||_inf)``. A probe
    outside the domain is skipped. ``True`` is evidence that ``x`` is not a
    maximum or saddle of the violation along those directions, not a proof of
    a local minimum.

    References:
        [EQ-OPT-SQP-001]. No named equation is evaluated.

    """
    n = len(x)

    def value(point: Vector) -> float:
        """Return the scaled violation.

        References:
            [EQ-OPT-SQP-001]. No named equation is evaluated.

        """
        c = tuple(
            t * v for t, v in zip(te, counted.equality_values(point), strict=True)
        )
        g = tuple(
            t * max(v, 0.0)
            for t, v in zip(ti, counted.inequality_values(point), strict=True)
        )
        return 0.5 * math.fsum(v * v for v in (*c, *g))

    base = value(x)
    h = 1e-3 * (1.0 + _norm_inf(x))
    directions = [tuple(1.0 if i == j else 0.0 for i in range(n)) for j in range(n)]
    directions.append(tuple(1.0 / math.sqrt(n) for _ in range(n)))
    for d in directions:
        for sign in (1.0, -1.0):
            trial = tuple(a + sign * h * b for a, b in zip(x, d, strict=True))
            try:
                if value(trial) < base * (1.0 - 1e-9):
                    return False
            except NLPEvaluationError:
                continue
    return True


@_equation("EQ-OPT-NLP-004")
def _violation_evidence(
    counted: CountedProblem, start: Vector, te: Vector, ti: Vector, reference: float
) -> tuple[Vector | None, bool]:
    """Return ``(point, minimizer)``: the stationary point and the probe verdict.

    ``point`` is the end point of :func:`_violation_stationary_point` (``None``
    if the violation is not stationary at a positive value there) and
    ``minimizer`` is true when no probed step decreases the violation AT THAT
    POINT. Used by ``minimize_interior_point`` and ``minimize_sqp``.

    Raises:
        NLPEvaluationError: If the evaluation fails.
        BudgetExhaustedError: If the budget is used up.

    References:
        [EQ-OPT-NLP-004]. No named equation is evaluated.

    """
    point = _violation_stationary_point(counted, start, te, ti, reference)
    if point is None:
        return None, False
    return point, _no_probe_decreases(counted, point, te, ti)


@_equation("EQ-OPT-FILTER-002")
def _restore_from(
    counted: CountedProblem,
    x: Vector,
    te: Vector,
    ti: Vector,
    omega: float,
    mu: float,
    floor_s: float,
    theta_entry: float,
    filt: FeasibilityFilter,
    reference: float,
) -> tuple[RestorationOutcome, Vector]:
    """Run one feasibility restoration phase from ``x`` and re-initialise ``s``.

    The residual of the phase is ``(T c, [T g]_+)`` (the violation as a
    function of ``x`` alone); the exit test evaluates the point with the slack
    ``s = max(-T g, floor_s)`` and asks for
    ``theta <= kappa_resto theta_entry`` and acceptance by the filter at
    ``(theta, phi)`` of that pair [EQ-OPT-FILTER-002].

    Returns:
        ``(outcome, slack)`` with the slack of the returned point.

    Raises:
        BudgetExhaustedError: If the evaluation budget is used up.

    References:
        [EQ-OPT-FILTER-002]. No named equation is evaluated beyond the rule.

    """
    options = filt.options

    def measure(point: Vector) -> tuple[list[float], list[Vector]]:
        """Return the violated scaled rows and their Jacobian rows.

        References:
            [EQ-OPT-FILTER-002]. No named equation is evaluated.

        """
        c = tuple(
            t * v for t, v in zip(te, counted.equality_values(point), strict=True)
        )
        g = tuple(
            t * v for t, v in zip(ti, counted.inequality_values(point), strict=True)
        )
        jc = _scale_rows(counted.equality_jacobian(point), te)
        jg = _scale_rows(counted.inequality_jacobian(point), ti)
        rows = [*jc, *(jg[i] for i, v in enumerate(g) if v > 0.0)]
        resid = [*c, *(v for v in g if v > 0.0)]
        return resid, rows

    def slack_of(point: Vector) -> tuple[float, Vector]:
        """Return ``(theta, s)`` of ``point`` with the re-initialised slack.

        References:
            [EQ-OPT-FILTER-002]. No named equation is evaluated.

        """
        f, c, g = _evaluate_values(counted, point)
        c_hat = tuple(t * v for t, v in zip(te, c, strict=True))
        g_hat = tuple(t * v for t, v in zip(ti, g, strict=True))
        slack = tuple(max(-v, floor_s) for v in g_hat)
        theta = _norm1(c_hat) + _norm1(
            tuple(a + b for a, b in zip(g_hat, slack, strict=True))
        )
        slack_phi = omega * f - mu * math.fsum(math.log(v) for v in slack)
        return theta, (slack_phi, *slack)

    def exit_test(point: Vector) -> bool:
        """Return whether ``point`` may leave the restoration phase.

        References:
            [EQ-OPT-FILTER-002]. No named equation is evaluated.

        """
        try:
            theta, packed = slack_of(point)
        except NLPEvaluationError:
            return False
        return theta <= options.kappa_resto * theta_entry and filt.acceptable(
            theta, packed[0]
        )

    outcome = restore_feasibility(
        measure,
        x,
        exit_test,
        max_steps=options.max_restoration_steps,
        reference=reference,
    )
    slack: Vector = ()
    if outcome.success:
        slack = slack_of(outcome.x)[1][1:]
    return outcome, slack


@_equation("EQ-OPT-FILTER-002")
def _least_squares_multipliers(
    state: _State, te: Vector, ti: Vector, omega: float, nu: Vector, lam: Vector
) -> Vector:
    """Return ``lambda`` minimising the scaled stationarity residual at ``state``.

    ``min_lambda ||omega grad f + Jc'lambda + Jg'nu||`` with the given ``nu``:
    the normal equations ``(Jc Jc' + 1e-10 I) lambda = -Jc (omega grad f +
    Jg'nu)``. The old ``lambda`` is returned if there is no equality row or
    the solve fails.

    References:
        [EQ-OPT-FILTER-002]. No named equation is evaluated.

    """
    m = len(te)
    if m == 0:
        return lam
    n = len(state.x)
    jc = _scale_rows(state.jc, te)
    jg = _scale_rows(state.jg, ti)
    base = tuple(
        math.fsum([omega * a, b])
        for a, b in zip(state.grad, _rmatvec(jg, nu, n), strict=True)
    )
    gram = tuple(
        tuple(_dot(jc[i], jc[j]) + (1e-10 if i == j else 0.0) for j in range(m))
        for i in range(m)
    )
    try:
        return tuple(solve_spd(gram, tuple(-_dot(r, base) for r in jc)))
    except ValueError:
        return lam


@_equation("EQ-OPT-NLP-003")
def _merit_model(q: float, rho: float, theta_dec: float) -> float:
    """Return the upper model ``q - rho theta_dec`` of the merit slope.

    ``theta_dec`` is the decrease of the linearised violation; it can be
    negative (the dual shift ``gamma`` can make the linearised violation
    larger), and then the model is LARGER than ``q``: it is not clipped at
    zero. A nonnegative model is not a descent direction.

    References:
        [EQ-OPT-NLP-003]. No named equation is evaluated.

    """
    return q - rho * theta_dec


_STOP_LABELS = {
    "converged": "kkt",
    "max_iterations": "max_iterations",
    "budget_exhausted": "budget",
    "stagnation": "stagnation",
    "nonfinite": "nonfinite",
    "singular": "singular",
    "invalid_structure": "structure",
    "unsupported": "unsupported",
    "infeasible_certified": "certificate",
    "suspected_infeasible": "suspected_infeasible",
}


@_equation("EQ-OPT-NLP-001")
def _empty_result(
    problem: NonlinearProblem,
    counted: CountedProblem,
    x: Vector,
    status: str,
    reason: str,
) -> NLPResult:
    """Return a result for a start that could not be used.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """
    n = problem.dimension
    return NLPResult(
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
    )


@dataclass(frozen=True, slots=True)
class SecondOrderStatistics:
    """Counts of the second-order correction of one run.

    Attributes:
        attempted: Iterations in which the first trial point was rejected and a
            corrected step was computed.
        accepted: Corrected steps that passed the merit test and were taken.

    References:
        [EQ-OPT-NLP-002]. No equation is evaluated.

    """

    attempted: int
    accepted: int


@dataclass(frozen=True, slots=True)
class VariableScalingReport:
    """What a run in the scaled variables ``z = S^-1 x`` reports about itself.

    Attributes:
        scales: The diagonal of ``S``.
        z: The final iterate in the scaled variables.
        scaled_kkt: The KKT residual of the scaled problem at ``z`` (the
            quantity the iteration decided on); ``None`` if the start was not
            usable.
        physical_kkt: The KKT residual of the original problem at ``x`` with the
            mapped multipliers and the mapped row scales (the same object as
            ``result.kkt``); ``None`` if it could not be evaluated.
        scaled_iterations: Accepted steps of the scaled run.

    References:
        [EQ-NUM-SCALE-001], [EQ-OPT-NLP-002].

    """

    scales: Vector
    z: Vector
    scaled_kkt: NLPKKTResidual | None
    physical_kkt: NLPKKTResidual | None
    scaled_iterations: int


@dataclass(frozen=True, slots=True)
class InteriorPointResult(NLPResult):
    """An :class:`NLPResult` of a run with an opt-in extension.

    Every field of :class:`NLPResult` keeps its meaning. ``variable_scaling`` is
    set by a run with ``variable_scaling`` and ``second_order`` by a run with
    ``second_order_correction=True``; the other one is ``None``.

    References:
        [EQ-OPT-NLP-002].

    """

    variable_scaling: VariableScalingReport | None = None
    second_order: SecondOrderStatistics | None = None

    @classmethod
    @_equation("EQ-OPT-NLP-002")
    def from_result(
        cls,
        result: NLPResult,
        *,
        variable_scaling: VariableScalingReport | None = None,
        second_order: SecondOrderStatistics | None = None,
    ) -> InteriorPointResult:
        """Return ``result`` as an :class:`InteriorPointResult`.

        References:
            [EQ-OPT-NLP-002]. No equation is evaluated.

        """
        data = {f.name: getattr(result, f.name) for f in fields(NLPResult)}
        if isinstance(result, InteriorPointResult):
            variable_scaling = variable_scaling or result.variable_scaling
            second_order = second_order or result.second_order
        return cls(**data, variable_scaling=variable_scaling, second_order=second_order)


@_equation("EQ-OPT-NLP-002")
@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _corrected_step(
    counted: CountedProblem,
    fact: SymmetricIndefiniteFactorization,
    matrix: Matrix,
    rhs: Vector,
    sigma: Vector,
    jg_h: Matrix,
    c_hat: Vector,
    r_g: Vector,
    alpha: float,
    c_trial: Vector,
    g_trial: Vector,
    s_trial: Vector,
    s: Vector,
    nu: Vector,
    mu: float,
    tau: float,
    x: Vector,
) -> (
    tuple[Vector, Vector, float, float, Vector, Vector, tuple[float, Vector, Vector]]
    | None
):
    """Return the second-order corrected step from a rejected first trial.

    The trial point ``(x + alpha dx, s + alpha ds)`` has the residual
    ``r_trial = [c_trial; g_trial + s_trial]`` (scaled rows). The corrected step
    solves the SAME factored system with the residual
    ``r_soc = alpha r + r_trial`` in place of ``r``: the equality rows of the
    right-hand side become ``-c_soc`` and, because ``d nu`` and ``ds`` were
    eliminated with ``r_g``, the stationarity rows change by
    ``Jg' Sigma (r_g - r_g_soc)``. For an affine constraint
    ``r_trial = (1 - alpha) r`` and ``r_soc = r``: the correction vanishes
    (derived here, ADR-0461).

    Returns:
        ``(x2, s2, alpha_p, alpha_d, dlam, dnu, values)`` of the corrected
        trial point and its step data, or ``None`` if the corrected step is not
        finite or its point is outside the domain.

    Raises:
        BudgetExhaustedError: If the evaluation budget is exhausted.

    References:
        [EQ-OPT-NLP-002], [REF-NOCEDAL-WRIGHT-2006].

    """
    n = len(x)
    c_soc = tuple(alpha * a + b for a, b in zip(c_hat, c_trial, strict=True))
    g_soc = tuple(
        alpha * a + (b + v) for a, b, v in zip(r_g, g_trial, s_trial, strict=True)
    )
    shift = _rmatvec(
        jg_h,
        tuple(w * (a - b) for w, a, b in zip(sigma, r_g, g_soc, strict=True)),
        n,
    )
    rhs_soc = (
        *(a + b for a, b in zip(rhs[:n], shift, strict=True)),
        *(-v for v in c_soc),
    )
    solution = _solve_refined(fact, matrix, rhs_soc)
    if not all(math.isfinite(v) for v in solution):
        return None
    dx2, dlam2 = solution[:n], solution[n:]
    ds2 = tuple(-a - b for a, b in zip(g_soc, _matvec(jg_h, dx2), strict=True))
    dnu2 = tuple(
        -((a * b - mu) + b * c) / a for a, b, c in zip(s, nu, ds2, strict=True)
    )
    alpha_p = _bound_step(s, ds2, tau)
    alpha_d = _bound_step(nu, dnu2, tau)
    x2 = tuple(a + alpha_p * b for a, b in zip(x, dx2, strict=True))
    s2 = tuple(a + alpha_p * b for a, b in zip(s, ds2, strict=True))
    try:
        values = _evaluate_values(counted, x2)
    except NLPEvaluationError:
        return None
    return x2, s2, alpha_p, alpha_d, dlam2, dnu2, values


@_equation("EQ-NUM-SCALE-001")
def _scaled_block(block: ConstraintBlock, scaling: VariableScaling) -> ConstraintBlock:
    """Return ``block`` as a function of ``z`` with ``x = S z``.

    The Jacobian is ``J S``, a product ``J v`` becomes ``J (S v)``, a product
    ``J' w`` becomes ``S J' w`` and the weighted Hessian ``S H S``.

    References:
        [EQ-NUM-SCALE-001]. No equation is evaluated.

    """
    to_x = scaling.to_physical
    jac, jvp, vjp, hess = block.jacobian, block.jvp, block.vjp, block.hessian
    return ConstraintBlock(
        block.kind,
        block.size,
        lambda z: block.value(to_x(z)),
        jacobian=None
        if jac is None
        else lambda z: scaling.jacobian_to_scaled(jac(to_x(z))),
        jvp=None if jvp is None else lambda z, v: jvp(to_x(z), to_x(v)),
        vjp=None
        if vjp is None
        else lambda z, w: scaling.gradient_to_scaled(vjp(to_x(z), w)),
        hessian=None
        if hess is None
        else lambda z, w: scaling.hessian_to_scaled(hess(to_x(z), w)),
        scale=block.scale,
        linear=block.linear,
        name=block.name,
    )


@_equation("EQ-NUM-SCALE-001")
def _scaled_problem(
    problem: NonlinearProblem, scaling: VariableScaling
) -> NonlinearProblem:
    """Return the problem in the variables ``z = S^-1 x``.

    The objective is ``f(S z)`` with gradient ``S grad f`` and Hessian
    ``S H S``, the bounds are ``l / S`` and ``u / S``, and every variable scale
    is one: ``S`` takes the place of the ``variable_scale`` of the problem, so
    the scaled stationarity of the new problem is ``omega s_j |r_j|``, that of
    the original problem with ``variable_scale = S``, and a bound row
    ``x_j - u_j`` of scale ``1 / s_j`` becomes ``z_j - u_j / s_j`` of scale one
    [EQ-NUM-SCALE-001].

    References:
        [EQ-NUM-SCALE-001]. No equation is evaluated.

    """
    to_x = scaling.to_physical
    hess = problem.hessian
    assert problem.lower is not None and problem.upper is not None
    s = scaling.scales
    return NonlinearProblem(
        problem.dimension,
        lambda z: problem.objective(to_x(z)),
        lambda z: scaling.gradient_to_scaled(problem.gradient(to_x(z))),
        hessian=None
        if hess is None
        else lambda z: scaling.hessian_to_scaled(hess(to_x(z))),
        equality=None
        if problem.equality is None
        else _scaled_block(problem.equality, scaling),
        inequality=None
        if problem.inequality is None
        else _scaled_block(problem.inequality, scaling),
        lower=tuple(v / a for v, a in zip(problem.lower, s, strict=True)),
        upper=tuple(v / a for v, a in zip(problem.upper, s, strict=True)),
        objective_scale=problem.objective_scale,
        max_evaluations=problem.max_evaluations,
        name=problem.name,
    )


@_equation("EQ-NUM-SCALE-001")
@_equation("EQ-OPT-NLP-002")
def _solve_scaled(
    problem: NonlinearProblem,
    start: Vector,
    scaling: VariableScaling,
    *,
    equality_multipliers0: Sequence[float] | None,
    inequality_multipliers0: Sequence[float] | None,
    tolerance: float,
    max_iterations: int,
    mu0: float,
    slack_floor: float,
    constraint_scaling: Literal["none", "row_norm"],
    check_derivatives: bool,
    activity_tolerance: float,
    licq_tolerance: float,
    second_order_correction: bool,
) -> NLPResult:
    """Run the iteration in ``z = S^-1 x`` and map the result back.

    The multipliers of the constraint blocks are unchanged by a change of the
    variables; a bound multiplier is divided by ``s_j`` (the bound row
    ``z_j <= u_j / s_j`` has the multiplier ``s_j`` times the multiplier of
    ``x_j <= u_j``); a bound slack is multiplied by ``s_j``. The returned
    ``kkt`` is recomputed on the ORIGINAL problem at ``x = S z`` (with
    ``variable_scale = S``, which replaces the ``variable_scale`` of the problem
    for the scaled residuals) with those multipliers and with row scales mapped
    so that the scaled violations are the ones of the scaled run; ``converged``
    needs both the scaled and the original
    residual within ``tolerance``; when the original residual cannot be
    evaluated, a scaled ``"converged"`` is reported as ``"stagnation"``, since
    only half of the condition is known. ``result.kkt`` is the residual of the
    original problem with ``S`` as the variable scale, so ``kkt.max_scaled`` is
    not comparable with that of an unscaled run (the unscaled components are
    the true ones). A Farkas vector found in the scaled rows is
    re-verified on the original rows (the scaled floats ``J S`` differ from
    ``J`` by rounding, and the exact check is on the stored floats). The
    ``history`` and ``diagnostics`` are those of the scaled run; ``counts``
    counts the evaluations of the run only: the extra evaluations that map the
    result back (the original residual and the check of a Farkas vector) are
    counted neither there nor against ``max_iterations``. (derived here,
    ADR-0461)

    References:
        [EQ-NUM-SCALE-001], [EQ-OPT-NLP-002].

    """
    scaled = _scaled_problem(problem, scaling)
    z0 = scaling.to_scaled(start)
    zres = minimize_interior_point(
        scaled,
        z0,
        equality_multipliers0=equality_multipliers0,
        inequality_multipliers0=inequality_multipliers0,
        tolerance=tolerance,
        max_iterations=max_iterations,
        mu0=mu0,
        slack_floor=slack_floor,
        constraint_scaling=constraint_scaling,
        check_derivatives=check_derivatives,
        activity_tolerance=activity_tolerance,
        licq_tolerance=licq_tolerance,
        second_order_correction=second_order_correction,
    )
    sc = scaling.scales
    x = scaling.to_physical(zres.x)
    counted = CountedProblem(problem)
    p_user = counted.p_user
    lower = tuple(v / a for v, a in zip(zres.lower_multipliers, sc, strict=True))
    upper = tuple(v / a for v, a in zip(zres.upper_multipliers, sc, strict=True))
    # Row scales of the stacked inequality rows: a bound row (x_j - u_j) / s_j
    # with scale t has the scale t / s_j on x_j - u_j.
    t_ineq = list(zres.inequality_scales)
    slacks = list(zres.slacks)
    row = p_user
    for j in (*counted.upper_index, *counted.lower_index):
        if row < len(t_ineq):
            t_ineq[row] = t_ineq[row] / sc[j]
        if row < len(slacks):
            slacks[row] = slacks[row] * sc[j]
        row += 1
    status, message = zres.status, zres.message
    certificate = zres.certificate
    physical: NLPKKTResidual | None = None
    if zres.kkt is not None:
        try:
            physical = nlp_kkt_residual(
                replace(problem, variable_scale=sc),
                x,
                zres.equality_multipliers,
                zres.inequality_multipliers,
                lower,
                upper,
                zres.equality_scales,
                tuple(t_ineq),
            )
        except (NLPEvaluationError, ValueError) as error:
            message += f"; the original residual could not be evaluated: {error}"
    if status == "converged" and physical is None:
        status = "stagnation"
        message = (
            "the scaled residual is within tolerance but the original residual "
            "is unknown" + message[len(zres.message) :]
        )
    if status == "converged" and physical is not None:
        if not (physical.max_scaled <= tolerance):
            status = "stagnation"
            message = (
                "the scaled residual is within tolerance but the residual of "
                f"the original problem is {physical.max_scaled:.3e}"
            )
    if status in ("infeasible_certified", "suspected_infeasible") and certificate:
        try:
            certificate = _linear_certificate(counted, x)
        except (NLPEvaluationError, BudgetExhaustedError):
            certificate = None
        if certificate is not None and certificate.verification == "exact":
            status = "infeasible_certified"
            message = (
                "Farkas vector verified in exact rational arithmetic on the "
                "original rows"
            )
        else:
            status = "suspected_infeasible"
            message += "; the Farkas vector is not exact on the original rows"
    infeasibility = (
        zres.infeasibility
        if physical is None
        else max(physical.scaled_equality, physical.scaled_inequality)
    )
    result = replace(
        zres,
        x=x,
        gradient_norm=(
            zres.gradient_norm if physical is None else physical.stationarity_euclidean
        ),
        converged=status == "converged",
        message=message,
        status=status,
        stop_reason=_STOP_LABELS[status],
        lower_multipliers=lower,
        upper_multipliers=upper,
        slacks=tuple(slacks),
        kkt=physical if physical is not None else zres.kkt,
        certificate=certificate,
        infeasibility=infeasibility,
        inequality_scales=tuple(t_ineq),
    )
    report = VariableScalingReport(
        scales=sc,
        z=zres.x,
        scaled_kkt=zres.kkt,
        physical_kkt=physical,
        scaled_iterations=zres.accepted_steps,
    )
    return InteriorPointResult.from_result(result, variable_scaling=report)


@_equation("EQ-OPT-NLP-002")
@_equation("EQ-OPT-NLP-003")
@_equation("EQ-OPT-NLP-004")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 19.2, Algorithm 19.1; Section 19.3",
    review="locator_checked",
    relation="background",
    note=(
        "Gives primal-dual barrier Newton iterations for nonlinear programs. "
        "The implementation's safeguarding and line search are local."
    ),
)
@_scientific_method(
    "uncertis.minimize_interior_point", operation="numerics.optimize.nlp_minimization"
)
def minimize_interior_point(  # noqa: C901 - one auditable loop
    problem: NonlinearProblem,
    x0: Sequence[float],
    *,
    equality_multipliers0: Sequence[float] | None = None,
    inequality_multipliers0: Sequence[float] | None = None,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    mu0: float = 0.1,
    slack_floor: float = 1e-2,
    constraint_scaling: Literal["none", "row_norm"] = "none",
    check_derivatives: bool = False,
    activity_tolerance: float = 1e-3,
    licq_tolerance: float = 1e-3,
    globalization: Literal["merit", "filter"] = "merit",
    filter_options: FilterOptions | None = None,
    variable_scaling: VariableScaling | None = None,
    second_order_correction: bool = False,
) -> NLPResult:
    """Minimize a :class:`NonlinearProblem` by a primal-dual barrier Newton method.

    See the module text for the iteration. The returned multipliers follow
    ``L = f + lambda'c + nu'g`` with ``nu >= 0``; ``x``, ``lambda`` and ``nu``
    are in the units of the problem whatever ``constraint_scaling`` is
    (the solve in scaled rows is mapped back by ``lambda = T lambda_hat``).

    Args:
        problem: The problem (exact Hessian callbacks required).
        x0: Start (may violate the constraints; must be inside the domain of
            the objective and the constraints).
        equality_multipliers0: Initial ``lambda`` (default zeros).
        inequality_multipliers0: Initial ``nu`` of the user rows (default
            ones; must be positive).
        tolerance: Bound on every SCALED original KKT component.
        max_iterations: Maximum number of iterations (accepted or not).
        mu0: Initial barrier parameter.
        slack_floor: Smallest initial slack (in scaled row units).
        constraint_scaling: ``"none"`` (use the block scales of the problem)
            or ``"row_norm"`` (divide each constraint row by the largest
            entry of its Jacobian row at the start).
        check_derivatives: Compare the callbacks with central differences at
            ``x0`` first and return ``"invalid_structure"`` on a mismatch.
        activity_tolerance: Threshold of the active-set classification of the
            diagnostics (scaled units).
        licq_tolerance: Smallest singular value of the start-normalised active
            Jacobian that still counts as full rank in the diagnostics.
        globalization: ``"merit"`` (default; the l1 merit line search
            described in the module text, unchanged) or ``"filter"`` (the
            opt-in filter line search with a feasibility restoration phase,
            :mod:`uncertis.numerics.optimize.constrained.filter_line_search`).
        filter_options: Margins of the filter route (defaults of
            :class:`FilterOptions`); only allowed with ``globalization="filter"``.
        variable_scaling: ``None`` (default; the iteration is unchanged) or a
            :class:`~uncertis.numerics.implicit.scaling.VariableScaling` ``S``:
            the iteration then runs in ``z = S^-1 x`` and the point, the
            multipliers, the slacks and the residuals are mapped back (see the
            module text). Not combined with ``globalization="filter"``.
        second_order_correction: ``False`` (default; unchanged) or ``True``: a
            rejected first trial point is followed by one corrected step
            (module text). Only with ``globalization="merit"``.

    Returns:
        An :class:`NLPResult` with the last valid iterate (never an iterate
        from a rejected trial); a :class:`FilterNLPResult` (a subclass with
        the filter counts) when ``globalization="filter"``; an
        :class:`InteriorPointResult` (a subclass with the scaling report and
        the correction counts) when ``variable_scaling`` or
        ``second_order_correction`` is used.

    Raises:
        ValueError: On an invalid argument or a wrong callback shape.
        TypeError: If ``variable_scaling`` is not a ``VariableScaling`` or
            ``second_order_correction`` is not a bool.

    Equation:
        [EQ-OPT-NLP-002], [EQ-OPT-NLP-003], [EQ-OPT-NLP-004].

    References:
        [EQ-OPT-NLP-002], [EQ-OPT-NLP-003], [REF-NOCEDAL-WRIGHT-2006].

    """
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
    if constraint_scaling not in ("none", "row_norm"):
        raise ValueError("constraint_scaling must be 'none' or 'row_norm'")
    if globalization not in ("merit", "filter"):
        raise ValueError("globalization must be 'merit' or 'filter'")
    if filter_options is not None and globalization != "filter":
        raise ValueError("filter_options needs globalization='filter'")
    if filter_options is not None and not isinstance(filter_options, FilterOptions):
        raise TypeError("filter_options must be a FilterOptions")
    if not isinstance(second_order_correction, bool):
        raise TypeError("second_order_correction must be a bool")
    if second_order_correction and globalization != "merit":
        raise ValueError("second_order_correction needs globalization='merit'")
    if variable_scaling is not None:
        if not isinstance(variable_scaling, VariableScaling):
            raise TypeError("variable_scaling must be a VariableScaling")
        if globalization != "merit":
            raise ValueError("variable_scaling needs globalization='merit'")
        if variable_scaling.dimension != problem.dimension:
            raise ValueError("variable_scaling must have one scale per variable")
    n = problem.dimension
    start = tuple(float(v) for v in x0)
    if len(start) != n or not all(math.isfinite(v) for v in start):
        raise ValueError("x0 must be finite with length dimension")
    if variable_scaling is not None:
        return _solve_scaled(
            problem,
            start,
            variable_scaling,
            equality_multipliers0=equality_multipliers0,
            inequality_multipliers0=inequality_multipliers0,
            tolerance=tolerance,
            max_iterations=max_iterations,
            mu0=mu0,
            slack_floor=slack_floor,
            constraint_scaling=constraint_scaling,
            check_derivatives=check_derivatives,
            activity_tolerance=activity_tolerance,
            licq_tolerance=licq_tolerance,
            second_order_correction=second_order_correction,
        )
    counted = CountedProblem(problem)
    m, p_user, p = counted.m, counted.p_user, counted.p
    use_filter = globalization == "filter"
    options = filter_options if filter_options is not None else FilterOptions()

    def empty(status: str, reason: str) -> NLPResult:
        """Return the result of a start that could not be used.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        result = _empty_result(problem, counted, start, status, reason)
        if not use_filter:
            return result
        return FilterNLPResult.from_result(result, FilterStatistics(*(0,) * 12))

    if not problem.has_exact_hessian:
        return empty("unsupported", "exact Hessian callbacks missing")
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
    if check_derivatives:
        try:
            check = check_problem_derivatives(problem, start, lam0, nu0)
        except NLPEvaluationError as error:
            return empty("nonfinite", str(error))
        if not check.ok:
            return empty("invalid_structure", "derivative check failed")

    try:
        state = _evaluate_all(counted, start)
    except NLPEvaluationError as error:
        return empty("nonfinite", f"start is not evaluable: {error}")
    except BudgetExhaustedError:
        return empty("budget_exhausted", "budget exhausted at the start")

    start_gradient = state.grad
    # Row scales T (equality, stacked inequality) and the start row norms.
    te_user, ti_user = _constraint_scales(problem)
    raw_norms = [
        *(_norm_inf(r) for r in state.jc),
        *(_norm_inf(r) for r in state.jg),
    ]
    positive = [v for v in raw_norms if v > 0.0]
    spread = max(positive) / min(positive) if positive else 1.0
    if constraint_scaling == "row_norm":
        te = tuple(1.0 / v if v > 0.0 else 1.0 for v in raw_norms[:m])
        ti = tuple(1.0 / v if v > 0.0 else 1.0 for v in raw_norms[m:])
    else:
        te, ti = te_user, ti_user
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
    scaling_e = ConstraintScaling(te, omega) if m else None
    scaling_i = ConstraintScaling(ti, omega) if p else None
    variable_scale = tuple(problem.variable_scale or (1.0,) * n)

    def physical(lam_hat: Vector, nu_hat: Vector) -> tuple[Vector, Vector]:
        """Map scaled multipliers back: ``lambda = T lambda_hat / omega``.

        References:
            [EQ-OPT-NLP-001]. No named equation is evaluated.

        """
        return (
            scaling_e.multipliers_to_physical(lam_hat) if scaling_e else (),
            scaling_i.multipliers_to_physical(nu_hat) if scaling_i else (),
        )

    def kkt_of(st: _State, lam_hat: Vector, nu_hat: Vector) -> NLPKKTResidual:
        """Return the original KKT residual of the current iterate.

        References:
            [EQ-OPT-NLP-001]. No named equation is evaluated.

        """
        lam_p, nu_p = physical(lam_hat, nu_hat)
        return _kkt_from_data(
            n=n,
            gradient=st.grad,
            equality=st.c,
            equality_jacobian=st.jc,
            equality_multipliers=lam_p,
            inequality=st.g,
            inequality_jacobian=st.jg,
            inequality_multipliers=nu_p,
            equality_scale=te,
            inequality_scale=ti,
            variable_scale=variable_scale,
            objective_scale=problem.objective_scale,
        )

    # Initial slacks and multipliers in scaled row units.
    g_hat0 = tuple(t * v for t, v in zip(ti, state.g, strict=True))
    s = tuple(max(-v, slack_floor) for v in g_hat0)
    lam = tuple(omega * v / t for v, t in zip(lam0, te, strict=True))
    nu_user_hat = (
        (1.0,) * p_user
        if given_nu0 is None
        else tuple(omega * v / t for v, t in zip(nu0, ti[:p_user], strict=True))
    )
    nu = (*nu_user_hat, *((1.0,) * (p - p_user)))
    mu = mu0
    mu_min = tolerance / 10.0
    rho = 1.0
    filt: FeasibilityFilter | None = None
    if use_filter:
        theta_start = math.fsum(
            abs(t * v) for t, v in zip(te, state.c, strict=True)
        ) + (math.fsum(abs(a + b) for a, b in zip(g_hat0, s, strict=True)))
        filt = FeasibilityFilter(options, theta_start)
        theta_tiny = 1e-12 * max(1.0, theta_start)
    f_steps = h_steps = filter_rej = condition_rej = 0
    soc_tried = soc_accepted = 0
    res_entries = res_exits = res_failures = res_steps = res_rejected = 0
    evidence_x: Vector | None = None
    last_delta = 0.0
    history: list[BarrierRecord] = []
    accepted = rejected = resets = events = 0
    max_delta = max_gamma = 0.0
    status = "max_iterations"
    reason = "iteration limit reached"
    reset_pending = False
    kkt = kkt_of(state, lam, nu)
    barrier = math.inf
    iteration = 0
    try:
        while True:
            c_hat = tuple(t * v for t, v in zip(te, state.c, strict=True))
            g_hat = tuple(t * v for t, v in zip(ti, state.g, strict=True))
            kkt = kkt_of(state, lam, nu)
            barrier = _barrier_error(kkt, c_hat, g_hat, s, nu, mu)
            if kkt.max_scaled <= tolerance:
                status, reason = (
                    "converged",
                    "scaled KKT residual within tolerance (first-order "
                    "conditions only; no second-order condition is checked)",
                )
                break
            if iteration >= max_iterations:
                break
            mu_before = mu
            while barrier <= _KAPPA_EPSILON * mu and mu > mu_min:
                mu = max(mu_min, min(0.2 * mu, mu**1.5))
                barrier = _barrier_error(kkt, c_hat, g_hat, s, nu, mu)
            if filt is not None and mu != mu_before:
                filt.reset()
            iteration += 1
            if reset_pending:
                nu = tuple(mu / v for v in s)
                resets += 1
            jc_h = _scale_rows(state.jc, te)
            jg_h = _scale_rows(state.jg, ti)
            lam_p, nu_p = physical(lam, nu)
            try:
                w_raw = counted.lagrangian_hessian(state.x, lam_p, nu_p[:p_user])
            except NLPEvaluationError as error:
                status, reason = "nonfinite", f"Hessian not evaluable: {error}"
                break
            w = tuple(tuple(omega * v for v in r) for r in w_raw)
            asym = max(abs(w[i][j] - w[j][i]) for i in range(n) for j in range(n))
            if asym > 1e-8 * max(1.0, max(abs(v) for r in w for v in r)):
                status, reason = "invalid_structure", "Hessian is not symmetric"
                break
            sigma = tuple(a / b for a, b in zip(nu, s, strict=True))
            h_tilde = tuple(
                tuple(
                    0.5 * (w[i][j] + w[j][i])
                    + math.fsum(sigma[k] * jg_h[k][i] * jg_h[k][j] for k in range(p))
                    for j in range(n)
                )
                for i in range(n)
            )
            rd = tuple(
                math.fsum([a, b, c])
                for a, b, c in zip(
                    tuple(omega * v for v in state.grad),
                    _rmatvec(jc_h, lam, n),
                    _rmatvec(jg_h, nu, n),
                    strict=True,
                )
            )
            weights = tuple(
                (a * b + mu) / c for a, b, c in zip(nu, g_hat, s, strict=True)
            )
            correction = _rmatvec(jg_h, weights, n)
            rhs = (
                *(-a - b for a, b in zip(rd, correction, strict=True)),
                *(-v for v in c_hat),
            )
            try:
                fact, matrix, delta, gamma = _factor_step(
                    h_tilde, jc_h, n, m, last_delta
                )
            except _Breakdown as error:
                status, reason = "singular", str(error)
                break
            if delta > 0.0 or gamma > 0.0:
                events += 1
                max_delta = max(max_delta, delta)
                max_gamma = max(max_gamma, gamma)
            if delta > 0.0:
                last_delta = delta
            solution = _solve_refined(fact, matrix, rhs)
            if not all(math.isfinite(v) for v in solution):
                status, reason = "nonfinite", "the Newton step is not finite"
                break
            dx, dlam = solution[:n], solution[n:]
            r_g = tuple(a + b for a, b in zip(g_hat, s, strict=True))
            jg_dx = _matvec(jg_h, dx)
            ds = tuple(-a - b for a, b in zip(r_g, jg_dx, strict=True))
            dnu = tuple(
                -((a * b - mu) + a_nu * c) / a
                for a, b, a_nu, c in zip(s, nu, nu, ds, strict=True)
            )
            tau = max(0.99, 1.0 - mu)
            alpha_p = _bound_step(s, ds, tau)
            alpha_d = _bound_step(nu, dnu, tau)
            # Merit model.
            theta0 = _norm1(c_hat) + _norm1(r_g)
            theta_lin = _norm1(
                tuple(a + b for a, b in zip(c_hat, _matvec(jc_h, dx), strict=True))
            )
            # The linearised step removes the whole slack residual r_g as well.
            theta_dec = _norm1(c_hat) + _norm1(r_g) - theta_lin
            q = omega * _dot(state.grad, dx) - mu * math.fsum(
                a / b for a, b in zip(ds, s, strict=True)
            )
            if theta_dec > 1e-14 and q > 0.0:
                rho = max(rho, 1.1 * q / (0.9 * theta_dec))
            model = _merit_model(q, rho, theta_dec)
            moved = _norm_inf(dx) > 1e-12 * (1.0 + _norm_inf(state.x))
            phi_barrier0 = omega * state.f - mu * math.fsum(math.log(v) for v in s)
            if filt is None:
                non_descent = model >= 0.0 and moved
                phi0 = phi_barrier0 + rho * theta0
                alpha_floor = _MIN_STEP
            else:
                # The filter test needs the slope q of the barrier objective
                # only; a direction with q >= 0 is still tried while theta0 > 0.
                non_descent = q >= 0.0 and theta0 <= theta_tiny and moved
                phi0 = phi_barrier0
                alpha_floor = filt.minimal_step(theta0, q, _MIN_STEP)
            noise = 16.0 * _EPS * max(1.0, abs(phi0))
            alpha = alpha_p
            trials = 0
            accepted_state: _State | None = None
            new_s = s
            kind: str | None = None
            while not non_descent and alpha >= alpha_floor and trials < _MAX_TRIALS:
                trials += 1
                trial_x = tuple(a + alpha * b for a, b in zip(state.x, dx, strict=True))
                trial_s = tuple(a + alpha * b for a, b in zip(s, ds, strict=True))
                try:
                    values = _evaluate_values(counted, trial_x)
                except NLPEvaluationError:
                    rejected += 1
                    alpha *= 0.5
                    continue
                ct = tuple(t * v for t, v in zip(te, values[1], strict=True))
                gt = tuple(t * v for t, v in zip(ti, values[2], strict=True))
                theta = _norm1(ct) + _norm1(
                    tuple(a + b for a, b in zip(gt, trial_s, strict=True))
                )
                phi = omega * values[0] - mu * math.fsum(math.log(v) for v in trial_s)
                if filt is None:
                    phi += rho * theta
                    ok = phi <= phi0 + _MERIT_ETA * alpha * model + noise
                else:
                    kind = filt.classify(
                        theta_k=theta0,
                        phi_k=phi0,
                        slope=q,
                        alpha=alpha,
                        theta=theta,
                        phi=phi,
                        noise=noise,
                    )
                    ok = kind is not None
                    if not ok:
                        if filt.acceptable(theta, phi):
                            condition_rej += 1
                        else:
                            filter_rej += 1
                if ok:
                    try:
                        accepted_state = _evaluate_all(counted, trial_x, values)
                    except NLPEvaluationError:
                        rejected += 1
                        alpha *= 0.5
                        continue
                    new_s = trial_s
                    if filt is not None:
                        if kind == "f":
                            f_steps += 1
                        else:
                            h_steps += 1
                            filt.augment(theta0, phi0)
                    break
                if second_order_correction and trials == 1 and moved:
                    soc_tried += 1
                    corrected = _corrected_step(
                        counted,
                        fact,
                        matrix,
                        rhs,
                        sigma,
                        jg_h,
                        c_hat,
                        r_g,
                        alpha,
                        ct,
                        gt,
                        trial_s,
                        s,
                        nu,
                        mu,
                        tau,
                        state.x,
                    )
                    if corrected is not None:
                        trials += 1
                        x2, s2, a2, ad2, dlam2, dnu2, values2 = corrected
                        ct2 = tuple(t * v for t, v in zip(te, values2[1], strict=True))
                        gt2 = tuple(t * v for t, v in zip(ti, values2[2], strict=True))
                        theta2 = _norm1(ct2) + _norm1(
                            tuple(a + b for a, b in zip(gt2, s2, strict=True))
                        )
                        phi2 = (
                            omega * values2[0]
                            - mu * math.fsum(math.log(v) for v in s2)
                            + rho * theta2
                        )
                        if phi2 <= phi0 + _MERIT_ETA * a2 * model + noise:
                            try:
                                accepted_state = _evaluate_all(counted, x2, values2)
                            except NLPEvaluationError:
                                accepted_state = None
                            if accepted_state is not None:
                                soc_accepted += 1
                                # The first trial was evaluated and refused by
                                # the merit test: it counts as rejected.
                                rejected += 1
                                new_s = s2
                                alpha, alpha_d = a2, ad2
                                dlam, dnu = dlam2, dnu2
                                break
                        rejected += 1
                rejected += 1
                alpha *= 0.5
            if accepted_state is None and filt is not None and theta0 > theta_tiny:
                res_entries += 1
                outcome, new_slack = _restore_from(
                    counted,
                    state.x,
                    te,
                    ti,
                    omega,
                    mu,
                    min(slack_floor, mu),
                    theta0,
                    filt,
                    max(start_norms, default=1.0),
                )
                res_steps += outcome.steps
                res_rejected += outcome.rejected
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
                        delta,
                        gamma,
                        outcome.steps,
                        False,
                    )
                )
                if not outcome.success:
                    res_failures += 1
                    if outcome.stationary:
                        # The evidence test below probes the stationary point
                        # that the restoration reached, not the (farther)
                        # last iterate.
                        evidence_x = outcome.x
                    status, reason = (
                        "stagnation",
                        f"filter line search failed and restoration failed: "
                        f"{outcome.reason}",
                    )
                    break
                res_exits += 1
                try:
                    state = _evaluate_all(counted, outcome.x)
                except NLPEvaluationError:
                    res_failures += 1
                    status, reason = (
                        "nonfinite",
                        "the restoration point could not be evaluated",
                    )
                    break
                s = new_slack
                nu = tuple(mu / v for v in s)
                lam = _least_squares_multipliers(state, te, ti, omega, nu, lam)
                reset_pending = False
                continue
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
                        delta,
                        gamma,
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
                    delta,
                    gamma,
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
    kkt = kkt_of(state, lam, nu)
    c_hat = tuple(t * v for t, v in zip(te, state.c, strict=True))
    g_hat = tuple(t * v for t, v in zip(ti, state.g, strict=True))
    barrier = _barrier_error(kkt, c_hat, g_hat, s, nu, mu)
    if status == "converged" and not (kkt.max_scaled <= tolerance):
        status, reason = "stagnation", "original KKT residual not within tolerance"

    certificate: InfeasibilityCertificate | None = None
    infeasibility = max(kkt.scaled_equality, kkt.scaled_inequality)
    if status in ("max_iterations", "stagnation", "singular", "nonfinite"):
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
            probe_x = state.x if evidence_x is None else evidence_x
            try:
                point, minimizer = _violation_evidence(
                    counted, probe_x, te, ti, max(start_norms, default=1.0)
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
    lam_p, nu_p = physical(lam, nu)
    nu_user = nu_p[:p_user]
    upper = [0.0] * n
    lower = [0.0] * n
    ub = p_user
    for j in counted.upper_index:
        upper[j] = nu_p[ub]
        ub += 1
    for j in counted.lower_index:
        lower[j] = nu_p[ub]
        ub += 1
    diagnostics = _active_diagnostics(
        state,
        nu,
        te,
        ti,
        start_norms,
        labels,
        activity_tolerance,
        licq_tolerance,
        events,
        max_delta,
        max_gamma,
        spread,
    )
    if status == "converged":
        weights = variable_scale
        size_start = max(
            omega * w * abs(v) for w, v in zip(weights, start_gradient, strict=True)
        )
        size_end = max(
            omega * w * abs(v) for w, v in zip(weights, state.grad, strict=True)
        )
        if max(size_start, size_end) <= tolerance:
            reason += (
                "; the scaled objective gradient is below the tolerance at the "
                "start and at the end, so the stationarity test says little: "
                "give objective_scale"
            )
    if status == "converged" and diagnostics.licq == "fails":
        reason += (
            "; LICQ fails at the returned point (the multipliers are not "
            "determined and the point may be only sqrt(tolerance)-accurate)"
        )
    result = NLPResult(
        x=state.x,
        value=state.f,
        gradient_norm=kkt.stationarity_euclidean,
        iterations=accepted,
        evaluations=counted.counts.total,
        converged=status == "converged",
        message=reason,
        status=status,
        stop_reason=_STOP_LABELS[status],
        equality_multipliers=lam_p,
        inequality_multipliers=nu_user,
        lower_multipliers=tuple(lower),
        upper_multipliers=tuple(upper),
        slacks=tuple(v / t for v, t in zip(s, ti, strict=True)),
        kkt=kkt,
        barrier_residual=barrier,
        mu=mu,
        counts=counted.counts,
        accepted_steps=accepted,
        rejected_steps=rejected,
        dual_resets=resets,
        history=tuple(history),
        diagnostics=diagnostics,
        certificate=certificate,
        infeasibility=infeasibility,
        equality_scales=te,
        inequality_scales=ti,
    )
    if filt is None:
        if second_order_correction:
            return InteriorPointResult.from_result(
                result,
                second_order=SecondOrderStatistics(soc_tried, soc_accepted),
            )
        return result
    return FilterNLPResult.from_result(
        result,
        FilterStatistics(
            f_steps=f_steps,
            h_steps=h_steps,
            filter_augmentations=filt.augmentations,
            filter_resets=filt.resets,
            filter_rejections=filter_rej,
            condition_rejections=condition_rej,
            max_filter_size=filt.max_size,
            restoration_entries=res_entries,
            restoration_exits=res_exits,
            restoration_failures=res_failures,
            restoration_steps=res_steps,
            restoration_rejected=res_rejected,
        ),
    )
