"""Greedy sensor selection for a few quantities of interest, no ``n x n`` object.

Experimental (added with ADR-0371).

For a linear(ized) Gaussian problem ``y = A x + eps`` with prior
``x ~ N(mu, P P')`` and independent noise variances ``s_j^2``, every candidate
sensor is a row ``a_j'`` of an operator ``A`` that is only available through
its actions. A design is a set ``S`` of rows. For ``q`` linear quantities of
interest ``G x`` the posterior covariance is the ``q x q`` matrix
``G C_S G'`` and the criterion minimised here is the weighted trace

    ``J(S) = sum_i w_i (G C_S G')_ii``,  ``w_i >= 0``  [EQ-DES-GSEL-001].

:func:`greedy_goal_sensor_design` adds, in every round, the candidate whose
inclusion gives the smallest ``J``. Two routes score the candidates; both call
:func:`uncertis.inverse.qoi_posterior_covariance` and neither forms an
``n x n`` posterior covariance [EQ-INV-LG-010]:

- ``method="rank_one"`` (default). With ``C = C_S``, ``u = G C a`` and
  ``d = a' C a`` of a candidate row ``a`` of noise variance ``s^2``, the
  Sherman-Morrison update gives ``G C_{S+j} G' = G C G' - u u'/(s^2 + d)``
  (derived here, [EQ-DES-GSEL-001]). One call per round with the quantities
  ``[G; rows of the remaining candidates]`` returns ``G C G'`` and every ``u`` and
  ``d`` in ``q + |R|`` solves, against ``q |R|`` for recomputation. The first
  round (``S`` empty) needs no solve: ``u`` and ``d`` are inner products of
  ``P'G'e_i`` and ``P'A'e_j``. The call forms a ``(q + c) x (q + c)`` matrix for
  a chunk of ``c`` candidates (``chunk_size``), at a cost of ``(q + c)^2 r``
  multiplications.
- ``method="recompute"``. One call per candidate on the rows ``S + {j}``
  (``q`` solves each). It is the reference route of the tests.

Each solve is on ``I + K_S'K_S`` with ``K_S = W_S A_S P``. Because ``K_S'K_S``
has rank at most ``|S|``, that matrix has at most ``|S| + 1`` distinct
eigenvalues and conjugate gradients stop in at most ``|S| + 1`` iterations in
exact arithmetic, whatever the size of ``n``. In floating point the solves of
a nearly singular problem can need more.

Error bounds (derived here, [EQ-DES-GSEL-001]). The QoI covariance returns
``w_i = (I + K'K)^-1 b_i`` up to a true residual ``r_i`` with
``||r_i|| = rho_i ||b_i||``, ``rho_i <= 10 tol``, and ``||(I + K'K)^-1|| <= 1``.
An entry of the matrix then errs by at most ``||b_i|| ||b_j|| (rho_i + rho_j)/2``
[EQ-INV-LG-010]. In exact arithmetic of the inner products this gives, for
every candidate, a bound of the error of its computed ``J``: the *a posteriori*
bound uses the measured ``rho_i`` and decides every comparison (``resolved``,
the stop rule); the *a priori* bound uses ``rho = 10 tol`` and is reported as
``value_error_bound``. Rounding is not included; on the first round of the
rank-one route (no solve) a rounding allowance ``64 eps J(empty)`` stands in.
Both bounds are far above the actual error on small problems, because the
solves finish after at most ``|S| + 1`` iterations whatever the tolerance.

Exact floating-point ties go to the lowest candidate index. A round is
*resolved* when every other candidate exceeds the winner by more than the sum
of the two bounds, so that the winner is the exact minimiser among the
evaluated candidates; otherwise the winner is the computed minimiser, which is
not certified by the bounds. A round whose best gain does not exceed its bound
adds no sensor (stop reason ``"no_resolved_gain"``). Unlike
:func:`uncertis.measurement.design.greedy_linear_design`, which takes any positive gain,
this routine may stop with fewer sensors than the budget.

Assumptions:
    Linear observations, Gaussian prior and noise, independent noise across
    candidates, known covariances.

Common pitfalls:
    - Greedy selection is not optimal in general; the guide and the tests show
      a case where it differs from an exhaustive search.
    - A step costs the same number of applications of ``A`` however few rows
      are selected, because a restriction of ``A`` to rows still applies all
      of ``A``.
    - ``resolved = False`` means that the bounds do not certify the choice, not
      that the computed values are inaccurate.

References:
    [EQ-DES-GSEL-001], [EQ-INV-LG-010], [EQ-DES-LIN-004], [EQ-DES-LIN-006],
    [REF-ALEXANDERIAN-2021].

"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import unit_vector as _unit
from uncertis.core.validation import require_non_negative_integer
from uncertis.inverse.gaussian.linear import _resolve_prior_factor
from uncertis.inverse.gaussian.qoi_covariance import (
    _RESIDUAL_SLACK,
    qoi_posterior_covariance,
)
from uncertis.numerics.linalg import (
    ComposedOperator,
    CountingOperator,
    DiagonalCovariance,
    LinearOperator,
    Matrix,
    OperatorCounts,
    SelectionOperator,
    Vector,
    VStackOperator,
    require_operator,
)

_ROUNDING = 64.0 * sys.float_info.epsilon
"""Relative allowance for rounding where no solve is made."""

_METHODS = ("rank_one", "recompute")


@dataclass(frozen=True, slots=True)
class GoalSensorDesignResult:
    """Sensors chosen greedily for a weighted trace of the QoI covariance.

    A round is one sweep over the remaining candidates. The sweep that ends the
    run early (``"no_resolved_gain"``) is a last round without a selected index,
    so the per-round fields can be one entry longer than ``indices``.

    Attributes:
        indices: Selected candidate indices in selection order.
        values: ``J`` of the selected design after each step (the criterion
            path), as computed in the round that selected it.
        gains: Gain of each selected step: the computed decrease of ``J``
            (``sum_i w_i u_i^2/(s^2 + d)`` on the rank-one route, the
            difference of the two computed values on the recompute route).
        initial_value: ``J`` of the empty design, the weighted trace of the
            prior covariance of the quantities (no solve).
        weights: The weights ``w_i`` used.
        covariance: ``G C_S G'`` (``q x q``) of the final design (the prior
            covariance when nothing was selected); on the rank-one route it is
            the rank-one update of the last round.
        prior_covariance: ``G C0 G'``.
        candidate_values: Per round, the ``J`` of every candidate added to the
            current design (``nan`` for candidates not evaluated).
        candidate_error_bounds: Per round, the a posteriori error bound of each
            of those values (``nan`` where not evaluated).
        margins: Per round, runner-up ``J`` minus winner ``J`` (``nan`` when
            only one candidate was evaluated).
        value_error_bound: Largest a priori error bound over every evaluated
            candidate (derived here; ``inf`` if a candidate variance is below
            the bound of its own ``d``).
        resolved: Per round, whether the bounds certify the winner. The
            a posteriori bounds decide.
        stop_reason: ``"budget_reached"`` or ``"no_resolved_gain"``.
        method: ``"rank_one"`` or ``"recompute"``.
        chunk_size: Candidates per joint call (rank-one route), else ``None``.
        tolerance: Relative tolerance of every conjugate-gradient solve.
        candidate_count: Number of eligible candidates.
        evaluations: Candidates scored over the run (rounds times remaining).
        step_evaluations: Candidates scored in each round.
        solves: Conjugate-gradient solves over the whole run.
        step_solves: Solves of each round.
        cg_iterations: Conjugate-gradient iterations over the whole run.
        precision_applications: Applications of ``I + K'K`` over the whole run,
            true-residual checks included.
        step_precision_applications: The same, per round.
        max_relative_residual: Largest true relative residual of any solve.
        forward_counts: Applications of ``A`` (all of its rows; the
            restriction to a selection happens after the application).
        factor_counts: Applications of the prior factor ``P``.
        qoi_counts: Applications of ``G``.
        dimension: ``n``.

    References:
        [EQ-DES-GSEL-001], [REF-ALEXANDERIAN-2021].

    """

    indices: tuple[int, ...]
    values: Vector
    gains: Vector
    initial_value: float
    weights: Vector
    covariance: Matrix
    prior_covariance: Matrix
    candidate_values: tuple[Vector, ...]
    candidate_error_bounds: tuple[Vector, ...]
    margins: Vector
    value_error_bound: float
    resolved: tuple[bool, ...]
    stop_reason: str
    method: str
    chunk_size: int | None
    tolerance: float
    candidate_count: int
    evaluations: int
    step_evaluations: tuple[int, ...]
    solves: int
    step_solves: tuple[int, ...]
    cg_iterations: int
    precision_applications: int
    step_precision_applications: tuple[int, ...]
    max_relative_residual: float
    forward_counts: OperatorCounts
    factor_counts: OperatorCounts
    qoi_counts: OperatorCounts
    dimension: int


@dataclass(slots=True)
class _Scores:
    """Scores of the candidates of one round (internal).

    References:
        [EQ-DES-GSEL-001]. No equation is evaluated.

    """

    values: dict[int, float]
    bounds: dict[int, float]
    a_priori: dict[int, float]
    gains: dict[int, float]
    gain_bounds: dict[int, float]
    covariances: dict[int, Matrix]
    solves: int = 0
    applications: int = 0
    iterations: int = 0
    residual: float = 0.0
    prior: Matrix | None = None


@_equation("EQ-DES-GSEL-001")
def _check_weights(weights: Sequence[float] | None, count: int) -> Vector:
    """Return the validated weights of the ``count`` quantities.

    Raises:
        ValueError: If the length is wrong, an entry is negative or not finite,
            or every weight is zero.

    References:
        [EQ-DES-GSEL-001]. No equation is evaluated.

    """
    if weights is None:
        return (1.0,) * count
    values = tuple(float(w) for w in weights)
    if len(values) != count:
        raise ValueError(f"weights has {len(values)} entries, expected {count}")
    if any(not math.isfinite(w) or w < 0.0 for w in values):
        raise ValueError("weights must be finite and non-negative")
    if not any(w > 0.0 for w in values):
        raise ValueError("at least one weight must be positive")
    return values


@_equation("EQ-DES-GSEL-001")
def _check_candidates(candidates: Sequence[int] | None, count: int) -> tuple[int, ...]:
    """Return the eligible candidate indices.

    Raises:
        TypeError: If an index is not an integer.
        ValueError: If the set is empty, has a repeated index or an index out
            of range.

    References:
        [EQ-DES-GSEL-001]. No equation is evaluated.

    """
    if candidates is None:
        return tuple(range(count))
    eligible = tuple(candidates)
    if not eligible:
        raise ValueError("the candidate set is empty")
    for position, index in enumerate(eligible):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"candidates[{position}] must be an integer")
        if not 0 <= index < count:
            raise ValueError(f"candidates[{position}] is out of range")
    if len(set(eligible)) != len(eligible):
        raise ValueError("candidates must not repeat an index")
    return eligible


@_equation("EQ-DES-GSEL-001")
def _weighted_trace(matrix: Matrix, weights: Vector) -> float:
    """Return ``sum_i w_i M_ii``.

    References:
        [EQ-DES-GSEL-001]. Evaluates the criterion ``J``.

    """
    return math.fsum(w * matrix[i][i] for i, w in enumerate(weights))


@_equation("EQ-DES-GSEL-001")
@_equation("EQ-INV-LG-010")
def _rank_one_bound(
    weights: Vector,
    beta2: Sequence[float],
    gamma2: float,
    variance: float,
    rho: Sequence[float],
    rho_candidate: float,
) -> tuple[float, float]:
    """Return the error bounds of ``J(S + j)`` and of its gain (derived here).

    With ``M = G C G'``, ``u`` and ``d`` as in the module description, the
    entries returned by the QoI covariance err by at most
    ``|dM_ii| <= beta_i^2 rho_i``, ``|du_i| <= beta_i gamma eta_i`` with
    ``eta_i = (rho_i + rho_c)/2`` and ``|dd| <= gamma^2 rho_c``
    (``beta_i^2 = (G C0 G')_ii``, ``gamma^2 = a'C0 a``), and the exact ``u_i``
    satisfies ``|u_i| <= beta_i gamma``. With ``D = s^2 + d >= s^2`` and
    ``D_lo = s^2 - gamma^2 rho_c`` (a lower bound of the computed ``D``) this
    gives ``|d(u^2/D)| <= beta^2 gamma^2 [eta (2 + eta)/D_lo + gamma^2 rho_c /
    (s^2 D_lo)]``. The bound of the value adds ``sum_i w_i beta_i^2 rho_i`` for
    ``J(S)``.

    Returns:
        ``(value bound, gain bound)``; both ``inf`` when ``D_lo <= 0``.

    References:
        [EQ-DES-GSEL-001], [EQ-INV-LG-010].

    """
    base = math.fsum(w * b * r for w, b, r in zip(weights, beta2, rho, strict=True))
    d_lo = variance - gamma2 * rho_candidate
    if not d_lo > 0.0:
        return math.inf, math.inf
    gain = 0.0
    for w, b, r in zip(weights, beta2, rho, strict=True):
        eta = 0.5 * (r + rho_candidate)
        gain += (
            w
            * b
            * gamma2
            * (eta * (2.0 + eta) / d_lo + gamma2 * rho_candidate / (variance * d_lo))
        )
    return base + gain, gain


@_equation("EQ-DES-GSEL-001")
def _update(matrix: Matrix, u: Vector, denominator: float) -> Matrix:
    """Return ``M - u u' / D``.

    References:
        [EQ-DES-GSEL-001]. Evaluates the rank-one identity.

    """
    return tuple(
        tuple(matrix[i][k] - u[i] * u[k] / denominator for k in range(len(matrix)))
        for i in range(len(matrix))
    )


@_equation("EQ-DES-GSEL-001")
@_equation("EQ-INV-LG-010")
def _prior_scores(
    forward: LinearOperator,
    goal: LinearOperator,
    factor: LinearOperator,
    variances: Vector,
    weights: Vector,
    remaining: Sequence[int],
) -> _Scores:
    """Score every candidate on the empty design, with no solve.

    ``u_ij = (P'g_i) . (P'a_j)`` and ``d_j = |P'a_j|^2``.

    Raises:
        ValueError: If the weighted trace of ``G C0 G'`` is zero.

    References:
        [EQ-DES-GSEL-001], [EQ-INV-LG-010].

    """
    q, total = goal.shape[0], forward.shape[0]
    b = [factor.rmatvec(goal.rmatvec(_unit(q, i))) for i in range(q)]
    prior = tuple(tuple(_dot(b[i], b[k]) for k in range(q)) for i in range(q))
    initial = _weighted_trace(prior, weights)
    if initial <= 0.0:
        raise ValueError(
            "the goal has zero prior variance (the weighted trace of "
            "G C0 G' is zero): there is nothing to select"
        )
    scores = _Scores({}, {}, {}, {}, {}, {}, prior=prior)
    slack = _ROUNDING * initial
    for j in remaining:
        p = factor.rmatvec(forward.rmatvec(_unit(total, j)))
        u = tuple(_dot(bi, p) for bi in b)
        denominator = variances[j] + _dot(p, p)
        gain = math.fsum(w * ui * ui for w, ui in zip(weights, u, strict=True))
        gain /= denominator
        scores.values[j] = initial - gain
        scores.bounds[j] = slack
        scores.a_priori[j] = slack
        scores.gains[j] = gain
        scores.gain_bounds[j] = slack
        scores.covariances[j] = _update(prior, u, denominator)
    return scores


@_equation("EQ-DES-GSEL-001")
@_equation("EQ-INV-LG-010")
def _joint_scores(
    forward: LinearOperator,
    goal: LinearOperator,
    factor: LinearOperator,
    variances: Vector,
    weights: Vector,
    chosen: Sequence[int],
    remaining: Sequence[int],
    chunk_size: int | None,
    tolerance: float,
    max_iterations: int | None,
) -> _Scores:
    """Score the candidates on a non-empty design by the rank-one identity.

    One call of the QoI covariance per chunk, with the quantities ``G`` and
    the rows of the chunk, returns ``G C G'``, ``u`` and ``d``.

    Raises:
        ValueError: If a computed ``s^2 + d`` is not positive, or the QoI
            covariance refuses a solve.

    References:
        [EQ-DES-GSEL-001], [EQ-INV-LG-010].

    """
    q, total = goal.shape[0], forward.shape[0]
    size = len(remaining) if chunk_size is None else chunk_size
    scores = _Scores({}, {}, {}, {}, {}, {}, prior=None)
    restricted = ComposedOperator([SelectionOperator(total, chosen), forward])
    noise = DiagonalCovariance([variances[i] for i in chosen])
    for start in range(0, len(remaining), size):
        chunk = remaining[start : start + size]
        stacked = VStackOperator(
            [goal, ComposedOperator([SelectionOperator(total, chunk), forward])]
        )
        result = qoi_posterior_covariance(
            restricted,
            noise=noise,
            prior_factor=factor,
            qoi=stacked,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        scores.solves += result.solves
        scores.applications += result.precision_applications
        scores.iterations += sum(result.iterations)
        scores.residual = max(scores.residual, max(result.relative_residuals))
        latent, prior = result.latent_covariance, result.prior_covariance
        top = tuple(tuple(latent[i][k] for k in range(q)) for i in range(q))
        beta2 = [prior[i][i] for i in range(q)]
        rho = result.relative_residuals[:q]
        apriori_rho = [_RESIDUAL_SLACK * tolerance] * q
        for k, j in enumerate(chunk):
            u = tuple(latent[i][q + k] for i in range(q))
            denominator = variances[j] + latent[q + k][q + k]
            if not denominator > 0.0:
                raise ValueError(f"candidate {j}: the computed s^2 + d is not positive")
            gain = math.fsum(w * ui * ui for w, ui in zip(weights, u, strict=True))
            gain /= denominator
            gamma2 = prior[q + k][q + k]
            value_bound, gain_bound = _rank_one_bound(
                weights,
                beta2,
                gamma2,
                variances[j],
                rho,
                result.relative_residuals[q + k],
            )
            scores.values[j] = _weighted_trace(top, weights) - gain
            scores.bounds[j] = value_bound
            scores.a_priori[j] = _rank_one_bound(
                weights,
                beta2,
                gamma2,
                variances[j],
                apriori_rho,
                _RESIDUAL_SLACK * tolerance,
            )[0]
            scores.gains[j] = gain
            scores.gain_bounds[j] = gain_bound
            scores.covariances[j] = _update(top, u, denominator)
    return scores


@_equation("EQ-DES-GSEL-001")
@_equation("EQ-INV-LG-010")
def _recompute_scores(
    forward: LinearOperator,
    goal: LinearOperator,
    factor: LinearOperator,
    variances: Vector,
    weights: Vector,
    chosen: Sequence[int],
    remaining: Sequence[int],
    current: float,
    current_bound: float,
    tolerance: float,
    max_iterations: int | None,
) -> _Scores:
    """Score every candidate by one QoI covariance of the rows ``S + {j}``.

    Raises:
        ValueError: If the QoI covariance refuses a solve, or the weighted
            trace of ``G C0 G'`` is zero.

    References:
        [EQ-DES-GSEL-001], [EQ-INV-LG-010].

    """
    scores = _Scores({}, {}, {}, {}, {}, {})
    for j in remaining:
        trial = (*chosen, j)
        result = qoi_posterior_covariance(
            ComposedOperator([SelectionOperator(forward.shape[0], trial), forward]),
            noise=DiagonalCovariance([variances[i] for i in trial]),
            prior_factor=factor,
            qoi=goal,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        beta2 = [result.prior_covariance[i][i] for i in range(len(weights))]
        if scores.prior is None:
            scores.prior = result.prior_covariance
            if _weighted_trace(scores.prior, weights) <= 0.0:
                raise ValueError(
                    "the goal has zero prior variance (the weighted trace of "
                    "G C0 G' is zero): there is nothing to select"
                )
        if math.isnan(current):
            current = _weighted_trace(scores.prior, weights)
        value = _weighted_trace(result.latent_covariance, weights)
        bound = math.fsum(
            w * b * r
            for w, b, r in zip(weights, beta2, result.relative_residuals, strict=True)
        )
        scores.values[j] = value
        scores.bounds[j] = bound
        scores.a_priori[j] = (
            _RESIDUAL_SLACK
            * tolerance
            * math.fsum(w * b for w, b in zip(weights, beta2, strict=True))
        )
        scores.gains[j] = current - value
        scores.gain_bounds[j] = current_bound + bound
        scores.covariances[j] = result.latent_covariance
        scores.solves += result.solves
        scores.applications += result.precision_applications
        scores.iterations += sum(result.iterations)
        scores.residual = max(scores.residual, max(result.relative_residuals))
    return scores


@_equation("EQ-DES-GSEL-001")
@_equation("EQ-DES-LIN-004")
@_equation("EQ-INV-LG-010")
@_source(
    "REF-ALEXANDERIAN-2021",
    where="arXiv:2005.12998, Section 4.8, Algorithm 2",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source("REF-HESTENES-STIEFEL-1952", where=None, relation="background")
@_scientific_method(
    "uncertis.greedy_goal_sensor_design",
    operation="measurement.design.sensor_selection",
)
def greedy_goal_sensor_design(
    operator: object,
    noise_variances: Sequence[float],
    *,
    prior_factor: object,
    qoi: object,
    budget: int,
    weights: Sequence[float] | None = None,
    candidates: Sequence[int] | None = None,
    method: str = "rank_one",
    chunk_size: int | None = 64,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
) -> GoalSensorDesignResult:
    """Select up to ``budget`` sensors greedily for the weighted QoI variance.

    Each round scores every eligible candidate not yet chosen by
    ``J(S + {j})`` and keeps the smallest (exact ties to the lowest index). On
    the default rank-one route the scores of a round come from one call of
    :func:`uncertis.inverse.qoi_posterior_covariance` per chunk of candidates
    with the quantities ``[G; candidate rows]``: ``q + c`` solves for ``c``
    candidates (none in the first round) instead of ``q c`` when every
    candidate is recomputed (``method="recompute"``). The criterion path, the
    margins, the a posteriori error bound of every value, the solve and
    application counts are returned. Selection stops early, before adding a
    sensor, when the best gain does not exceed its error bound (stop reason
    ``"no_resolved_gain"``), so fewer sensors than the budget may be returned.

    The matrix of one call is ``(q + c) x (q + c)`` and costs ``(q + c)^2 r``
    multiplications; ``chunk_size`` bounds ``c`` (``None``: one call per round).
    The cost of a solve is at most ``|S| + 1`` iterations in exact arithmetic.

    Args:
        operator: ``A`` (``N x n``), an operator or a dense matrix; row ``j`` is
            candidate sensor ``j``.
        noise_variances: Positive noise variance of each of the ``N``
            candidates (independent noise).
        prior_factor: ``P`` (``n x r``), an operator or a covariance factor;
            resolved once, not per candidate.
        qoi: ``G`` (``q x n``), an operator or a dense matrix.
        budget: Number of sensors, ``1 <= budget <= number of eligible
            candidates``.
        weights: Non-negative weights ``w_i`` of the ``q`` quantities, at
            least one positive (default: all one, the plain trace).
        candidates: Eligible candidate indices (default: all ``N``), in any
            order.
        method: ``"rank_one"`` or ``"recompute"``.
        chunk_size: Candidates per joint call on the rank-one route, a
            positive integer or ``None``.
        tolerance: Relative residual tolerance of every CG solve.
        max_iterations: CG iteration cap per solve (default ``2 r``).

    Returns:
        :class:`GoalSensorDesignResult`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If dimensions disagree, the candidate set is empty, the
            budget is zero or exceeds the number of eligible candidates, the
            weights are invalid, the method or chunk size is invalid, the goal
            has zero prior variance (``J`` of the empty design is zero), or a
            conjugate-gradient solve is refused by
            :func:`uncertis.inverse.qoi_posterior_covariance`.

    Equation:
        [EQ-DES-GSEL-001], [EQ-INV-LG-010], [EQ-DES-LIN-004].

    References:
        [REF-ALEXANDERIAN-2021, arXiv:2005.12998, Section 4.8, Algorithm 2],
        [REF-HESTENES-STIEFEL-1952].

    """
    forward0 = require_operator(operator, name="operator")
    total, n = forward0.shape
    if total < 1 or n < 1:
        raise ValueError("operator must have positive dimensions")
    variances = tuple(float(v) for v in noise_variances)
    if len(variances) != total:
        raise ValueError(
            f"noise_variances has {len(variances)} entries, expected {total}"
        )
    if any(not math.isfinite(v) or v <= 0.0 for v in variances):
        raise ValueError("noise_variances must be positive and finite")
    if isinstance(qoi, (tuple, list)) and len(qoi) == 0:
        raise ValueError("qoi must have at least one row")
    goal0 = require_operator(qoi, name="qoi")
    if goal0.shape[0] < 1:
        raise ValueError("qoi must have at least one row")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    if chunk_size is not None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError("chunk_size must be an integer or None")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
    w = _check_weights(weights, goal0.shape[0])
    eligible = _check_candidates(candidates, total)
    steps = require_non_negative_integer(budget, name="budget")
    if steps == 0:
        raise ValueError("budget must be positive")
    if steps > len(eligible):
        raise ValueError(
            f"budget {steps} exceeds the {len(eligible)} eligible candidates"
        )
    # Every operator is resolved and wrapped once, outside the loops.
    forward = CountingOperator(forward0)
    goal = CountingOperator(goal0)
    factor = CountingOperator(_resolve_prior_factor(None, prior_factor, n))
    chosen: list[int] = []
    values: list[float] = []
    gains: list[float] = []
    table: list[Vector] = []
    bound_table: list[Vector] = []
    margins: list[float] = []
    resolved: list[bool] = []
    step_evaluations: list[int] = []
    step_solves: list[int] = []
    step_applications: list[int] = []
    iterations = 0
    worst = 0.0
    a_priori = 0.0
    current = math.nan
    current_bound = 0.0
    prior: Matrix = ()
    covariance: Matrix = ()
    initial = math.nan
    stop = "budget_reached"
    for _ in range(steps):
        remaining = [j for j in eligible if j not in chosen]
        if method == "recompute":
            scores = _recompute_scores(
                forward, goal, factor, variances, w, chosen, remaining,
                current, current_bound, tolerance, max_iterations,
            )  # fmt: skip
        elif not chosen:
            scores = _prior_scores(forward, goal, factor, variances, w, remaining)
        else:
            scores = _joint_scores(
                forward, goal, factor, variances, w, chosen, remaining,
                chunk_size, tolerance, max_iterations,
            )  # fmt: skip
        if math.isnan(initial):
            assert scores.prior is not None
            prior = scores.prior
            covariance = prior
            initial = _weighted_trace(prior, w)
            current = initial
        step_evaluations.append(len(remaining))
        step_solves.append(scores.solves)
        step_applications.append(scores.applications)
        iterations += scores.iterations
        worst = max(worst, scores.residual)
        a_priori = max(a_priori, *scores.a_priori.values())
        order = sorted(scores.values, key=lambda j: (scores.values[j], j))
        best = order[0]
        runner = (
            scores.values[order[1]] - scores.values[best]
            if len(order) > 1
            else math.nan
        )
        table.append(tuple(scores.values.get(j, math.nan) for j in range(total)))
        bound_table.append(tuple(scores.bounds.get(j, math.nan) for j in range(total)))
        margins.append(runner)
        resolved.append(
            len(order) > 1
            and all(
                scores.values[k] - scores.values[best]
                > scores.bounds[best] + scores.bounds[k]
                for k in order[1:]
            )
        )
        if scores.gains[best] <= scores.gain_bounds[best]:
            stop = "no_resolved_gain"
            break
        chosen.append(best)
        values.append(scores.values[best])
        gains.append(scores.gains[best])
        current = scores.values[best]
        current_bound = scores.bounds[best]
        covariance = scores.covariances[best]
    return GoalSensorDesignResult(
        indices=tuple(chosen),
        values=tuple(values),
        gains=tuple(gains),
        initial_value=initial,
        weights=w,
        covariance=covariance,
        prior_covariance=prior,
        candidate_values=tuple(table),
        candidate_error_bounds=tuple(bound_table),
        margins=tuple(margins),
        value_error_bound=a_priori,
        resolved=tuple(resolved),
        stop_reason=stop,
        method=method,
        chunk_size=chunk_size if method == "rank_one" else None,
        tolerance=float(tolerance),
        candidate_count=len(eligible),
        evaluations=sum(step_evaluations),
        step_evaluations=tuple(step_evaluations),
        solves=sum(step_solves),
        step_solves=tuple(step_solves),
        cg_iterations=iterations,
        precision_applications=sum(step_applications),
        step_precision_applications=tuple(step_applications),
        max_relative_residual=worst,
        forward_counts=forward.counts,
        factor_counts=factor.counts,
        qoi_counts=goal.counts,
        dimension=n,
    )


__all__ = ["GoalSensorDesignResult", "greedy_goal_sensor_design"]
