"""Greedy sensor selection for a few quantities of interest, no ``n x n`` object.

Experimental (added with ADR-0371).

For a linear(ized) Gaussian problem ``y = A x + eps`` with prior
``x ~ N(mu, P P')`` and independent noise variances ``s_j^2``, every candidate
sensor is a row ``a_j'`` of an operator ``A`` that is only available through
its actions. A design is a set ``S`` of rows. For ``q`` linear quantities of
interest ``G x`` the posterior covariance is the ``q x q`` matrix
``G C_S G'`` and the criterion minimised here is the weighted trace

    ``J(S) = sum_i w_i (G C_S G')_ii``,  ``w_i >= 0``  [EQ-DES-GSEL-001].

:func:`greedy_goal_sensor_design` adds, at every step, the candidate whose
inclusion gives the smallest ``J``. Each candidate evaluation is one call of
:func:`probstat.inverse.qoi_posterior_covariance` on the operator
``rows S+{j} of A``, so that the work is ``q`` conjugate-gradient solves per
candidate on the well conditioned precision ``I + K'K``, and no ``n x n``
posterior covariance is formed [EQ-INV-LG-010]. The dense route of
:func:`probstat.design.greedy_linear_design` with ``criterion="goal"`` and
:func:`probstat.design.exhaustive_linear_design` are the references on problems
small enough to form ``C_S``.

Accuracy and ties (derived here, [EQ-DES-GSEL-001]): every diagonal entry of
the QoI covariance has an error of at most ``10 tol (G C0 G')_ii``
[EQ-INV-LG-010], so every computed ``J`` differs from the exact one by at most
``e = 10 tol sum_i w_i (G C0 G')_ii``. A step is reported as *resolved* when
the runner-up exceeds the winner by more than ``2 e``; then the winner is the
exact minimiser among the evaluated candidates. Exact floating-point ties go
to the lowest candidate index. A step whose best gain is not above ``2 e`` is
not taken (stop reason ``"no_resolved_gain"``).

Assumptions:
    Linear observations, Gaussian prior and noise, independent noise across
    candidates, known covariances.

Common pitfalls:
    - Greedy selection is not optimal in general; the guide and the tests show
      a case where it differs from an exhaustive search.
    - The cost is ``q`` solves for every remaining candidate at every step. A
      step costs the same number of applications of ``A`` however few rows are
      selected, because a restriction of ``A`` to rows still applies all of ``A``.
    - A near-tie is decided by the conjugate-gradient error; read ``resolved``.

References:
    [EQ-DES-GSEL-001], [EQ-INV-LG-010], [EQ-DES-LIN-004], [EQ-DES-LIN-006],
    [REF-ALEXANDERIAN-2021].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from probstat.foundations.validation import require_non_negative_integer
from probstat.inverse.qoi_covariance import (
    _RESIDUAL_SLACK,
    QoICovariance,
    qoi_posterior_covariance,
)
from probstat.linalg import (
    ComposedOperator,
    DiagonalCovariance,
    Matrix,
    OperatorCounts,
    SelectionOperator,
    Vector,
    require_operator,
)


@dataclass(frozen=True, slots=True)
class GoalSensorDesignResult:
    """Sensors chosen greedily for a weighted trace of the QoI covariance.

    Attributes:
        indices: Selected candidate indices in selection order.
        values: ``J`` after each step (the criterion path).
        gains: Decrease of ``J`` of each step.
        initial_value: ``J`` of the empty design, the weighted trace of the
            prior covariance of the quantities (exact, no solve).
        weights: The weights ``w_i`` used.
        covariance: ``G C_S G'`` (``q x q``) of the final design; the prior
            covariance of the quantities when no sensor was selected.
        prior_covariance: ``G C0 G'``.
        candidate_values: Per round, the ``J`` of every candidate added to the
            current design (``nan`` for candidates not evaluated in that round).
            A round is one sweep over the remaining candidates; the sweep that
            ends the run early (``"no_resolved_gain"``) is a last round
            without a selected index.
        margins: Per round, runner-up ``J`` minus winner ``J`` (``nan`` when
            only one candidate was evaluated).
        value_error_bound: ``e = 10 tol sum_i w_i (G C0 G')_ii``, an upper
            bound of the error of every computed ``J`` (derived here).
        resolved: Per round, whether the margin exceeds ``2 e``.
        stop_reason: ``"budget_reached"`` or ``"no_resolved_gain"``.
        tolerance: Relative tolerance of every conjugate-gradient solve.
        candidate_count: Number of eligible candidates.
        evaluations: Candidate evaluations (calls of the QoI covariance).
        step_evaluations: Evaluations of each round.
        solves: Conjugate-gradient solves over the whole run.
        step_solves: Solves of each round.
        cg_iterations: Conjugate-gradient iterations over the whole run.
        precision_applications: Applications of ``I + K'K`` over the whole run,
            true-residual checks included.
        step_precision_applications: The same, per round.
        max_relative_residual: Largest true relative residual of any solve.
        forward_counts: Applications of ``A`` (all of its rows; the restriction
            to a selection happens after the application).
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
    margins: Vector
    value_error_bound: float
    resolved: tuple[bool, ...]
    stop_reason: str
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


def _weighted_trace(matrix: Matrix, weights: Vector) -> float:
    """Return ``sum_i w_i M_ii``.

    References:
        [EQ-DES-GSEL-001]. Evaluates the criterion ``J``.

    """
    return math.fsum(w * matrix[i][i] for i, w in enumerate(weights))


def _add_counts(items: Sequence[OperatorCounts]) -> OperatorCounts:
    """Return the sum of operator application counts.

    References:
        [EQ-DES-GSEL-001]. No equation is evaluated.

    """
    return OperatorCounts(
        forward=sum(c.forward for c in items),
        transpose=sum(c.transpose for c in items),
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
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
) -> GoalSensorDesignResult:
    """Select ``budget`` sensors greedily for the weighted QoI variance.

    Step ``t`` evaluates ``J(S + {j})`` for every eligible ``j`` not in ``S`` by
    one call of :func:`probstat.inverse.qoi_posterior_covariance` on the rows
    ``S + {j}`` of ``operator`` (``q`` solves, no ``n x n`` array) and keeps
    the smallest value (exact ties to the lowest index). The criterion path,
    the margins to the runner-up, the solve and application counts and the
    bound ``e`` of the error of every value are returned. Selection stops
    early, before adding a sensor, when the best gain is not above ``2 e``
    (stop reason ``"no_resolved_gain"``).

    A rank-one (Sherman-Morrison) update of the QoI covariance per added
    sensor is derived in ADR-0371, ``M_new = M - u u' / (s^2 + d)`` with
    ``u = G C a`` and ``d = a' C a``. It is not used, because obtaining ``u``
    and ``d`` of a candidate by the QoI route takes ``q + 1`` solves (the
    candidate row is appended to the quantities), against ``q`` for the
    recomputation.

    Args:
        operator: ``A`` (``N x n``), an operator or a dense matrix; row ``j`` is
            candidate sensor ``j``.
        noise_variances: Positive noise variance of each of the ``N``
            candidates (independent noise).
        prior_factor: ``P`` (``n x r``), an operator or a covariance factor.
        qoi: ``G`` (``q x n``), an operator or a dense matrix.
        budget: Number of sensors, ``1 <= budget <= number of candidates``.
        weights: Non-negative weights ``w_i`` of the ``q`` quantities, at
            least one positive (default: all one, the plain trace).
        candidates: Eligible candidate indices (default: all ``N``).
        tolerance: Relative residual tolerance of every CG solve.
        max_iterations: CG iteration cap per solve (default ``2 r``).

    Returns:
        :class:`GoalSensorDesignResult`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If dimensions disagree, the candidate set is empty, the
            budget is zero or exceeds the number of candidates, the weights are
            invalid, the goal has zero prior variance (``J`` of the empty
            design is zero), or a conjugate-gradient solve is refused by
            :func:`probstat.inverse.qoi_posterior_covariance`.

    Equation:
        [EQ-DES-GSEL-001], [EQ-INV-LG-010], [EQ-DES-LIN-004].

    References:
        [REF-ALEXANDERIAN-2021], [REF-HESTENES-STIEFEL-1952].

    """
    forward = require_operator(operator, name="operator")
    total, n = forward.shape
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
    goal = require_operator(qoi, name="qoi")
    if goal.shape[0] < 1:
        raise ValueError("qoi must have at least one row")
    w = _check_weights(weights, goal.shape[0])
    eligible = _check_candidates(candidates, total)
    steps = require_non_negative_integer(budget, name="budget")
    if steps == 0:
        raise ValueError("budget must be positive")
    if steps > len(eligible):
        raise ValueError(
            f"budget {steps} exceeds the {len(eligible)} eligible candidates"
        )
    chosen: list[int] = []
    values: list[float] = []
    gains: list[float] = []
    table: list[Vector] = []
    margins: list[float] = []
    resolved: list[bool] = []
    step_evaluations: list[int] = []
    step_solves: list[int] = []
    step_applications: list[int] = []
    forward_counts: list[OperatorCounts] = []
    factor_counts: list[OperatorCounts] = []
    qoi_counts: list[OperatorCounts] = []
    iterations = 0
    worst = 0.0
    initial = math.nan
    bound = math.nan
    current = math.nan
    prior: Matrix = ()
    final: Matrix = ()
    stop = "budget_reached"
    for _ in range(steps):
        scored: dict[int, QoICovariance] = {}
        solves = 0
        applications = 0
        for j in eligible:
            if j in chosen:
                continue
            trial = (*chosen, j)
            result = qoi_posterior_covariance(
                ComposedOperator([SelectionOperator(total, trial), forward]),
                noise=DiagonalCovariance([variances[i] for i in trial]),
                prior_factor=prior_factor,
                qoi=goal,
                tolerance=tolerance,
                max_iterations=max_iterations,
            )
            scored[j] = result
            solves += result.solves
            applications += result.precision_applications
            iterations += sum(result.iterations)
            worst = max(worst, max(result.relative_residuals))
            forward_counts.append(result.forward_counts)
            factor_counts.append(result.factor_counts)
            qoi_counts.append(result.qoi_counts)
            if math.isnan(initial):
                prior = result.prior_covariance
                initial = _weighted_trace(prior, w)
                if initial <= 0.0:
                    raise ValueError(
                        "the goal has zero prior variance (the weighted trace of "
                        "G C0 G' is zero): there is nothing to select"
                    )
                bound = _RESIDUAL_SLACK * result.tolerance * initial
                current = initial
        step_evaluations.append(len(scored))
        step_solves.append(solves)
        step_applications.append(applications)
        value_of = {j: _weighted_trace(scored[j].latent_covariance, w) for j in scored}
        order = sorted(scored, key=lambda j: (value_of[j], j))
        best = order[0]
        gain = current - value_of[best]
        runner = value_of[order[1]] - value_of[best] if len(order) > 1 else math.nan
        table.append(tuple(value_of.get(j, math.nan) for j in range(total)))
        margins.append(runner)
        resolved.append(not math.isnan(runner) and runner > 2.0 * bound)
        if gain <= 2.0 * bound:
            stop = "no_resolved_gain"
            break
        chosen.append(best)
        values.append(value_of[best])
        gains.append(gain)
        current = value_of[best]
        final = scored[best].latent_covariance
    return GoalSensorDesignResult(
        indices=tuple(chosen),
        values=tuple(values),
        gains=tuple(gains),
        initial_value=initial,
        weights=w,
        covariance=final if chosen else prior,
        prior_covariance=prior,
        candidate_values=tuple(table),
        margins=tuple(margins),
        value_error_bound=bound,
        resolved=tuple(resolved),
        stop_reason=stop,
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
        forward_counts=_add_counts(forward_counts),
        factor_counts=_add_counts(factor_counts),
        qoi_counts=_add_counts(qoi_counts),
        dimension=n,
    )


__all__ = ["GoalSensorDesignResult", "greedy_goal_sensor_design"]
