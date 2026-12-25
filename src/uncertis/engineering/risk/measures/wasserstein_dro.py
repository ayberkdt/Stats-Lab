"""Worst-case expectation over a type-p Wasserstein ball on a finite support.

The narrow, exact case of Wasserstein distributionally robust optimization. An
empirical distribution ``P = sum_i p_i delta_{x_i}`` on ``n`` atoms, a finite
candidate set ``z_1, ..., z_m`` with given losses ``L_j``, a ground distance
``d_ij = d(x_i, z_j)``, an order ``p >= 1`` and a radius ``rho >= 0`` define

    ``V(rho) = max { sum_j q_j L_j : q on the candidate set, W_p(P, q) <= rho }``.

Because the distributions ``q`` live on the candidate set only, ``W_p(P, q) <=
rho`` holds exactly when some coupling ``pi`` of ``P`` and ``q`` has
``sum_ij pi_ij d_ij^p <= rho^p``; optimizing over ``q`` and ``pi`` together is
therefore the linear program (EQ-RISK-DRO-003)

    ``max sum_ij pi_ij L_j`` subject to ``sum_j pi_ij = p_i``, ``pi >= 0`` and
    ``sum_ij pi_ij c_ij <= B`` with ``c_ij = d_ij^p`` and ``B = rho^p``.

It is solved here in exact rational arithmetic by a dense simplex method with
Bland's rule, started from the feasible basis that sends every atom to its
cheapest candidate (so no first phase is needed), and certified by a dual
bound: for every ``lambda >= 0`` weak duality gives
``V <= lambda B + sum_i p_i max_j (L_j - lambda c_ij)``, and the multiplier of
the final basis closes the gap exactly.

What the module does not do: it does not calibrate ``rho`` or give it any
confidence meaning, and it does not use a dual formula for continuous or
unbounded supports. The one closed form it has,
:func:`worst_case_expectation_wasserstein_lipschitz`, is derived here for a type-1
ball and a Lipschitz loss with a declared growth rate on an unbounded support
(EQ-RISK-DRO-005); the published theorem was not read. In the finite-support
program the candidate set is part of the model: mass cannot be moved to a point
that is not listed.

Conventions:

* ``distances`` holds ``d_ij`` itself and ``order`` raises it to the power
  ``p``. For an integer ``p`` the powers ``d_ij^p`` and ``rho^p`` are formed
  exactly from the float values given; for a non-integer ``p`` they are the
  float ``**`` results (the stated ground cost is then the rounded number).
* Every float input is taken as the exact rational it denotes, and the weights
  are normalized exactly. Results are rounded floats of the exact optimum; the
  exact values are returned next to them.
* A radius below the smallest feasible one (every atom moved to its nearest
  candidate) has no feasible plan: the result says
  ``infeasible_certified`` and reports ``min_radius``.
* The optimal plan is a vertex of the transportation polytope cut by one
  budget row: at most ``n + 1`` entries are non-zero, so at most one atom
  splits its mass between two candidates and every other atom sends all of
  its mass to one candidate. Worst distributions are not unique in general;
  the value is.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least
from uncertis.core.solver_status import (
    BREAKDOWN,
    CONVERGED,
    INFEASIBLE_CERTIFIED,
    MAX_ITERATIONS,
)
from uncertis.engineering.risk.measures._shared import exact_fraction as _exact

__all__ = [
    "LIPSCHITZ_NORMS",
    "MAX_WASSERSTEIN_ORDER",
    "WASSERSTEIN_METRICS",
    "LipschitzWorstCase",
    "WassersteinWorstCase",
    "ground_distance_matrix",
    "wasserstein_dual_bound",
    "worst_case_expectation_wasserstein",
    "worst_case_expectation_wasserstein_lipschitz",
    "worst_case_expectation_wasserstein_points",
]

WASSERSTEIN_METRICS = ("euclidean", "l1", "linf", "discrete")
MAX_WASSERSTEIN_ORDER = 64.0
_DEFAULT_MAX_VARIABLES = 2500
_DEFAULT_MAX_PIVOTS = 20000
_ZERO = Fraction(0)
_ONE = Fraction(1)


@dataclass(frozen=True, slots=True)
class WassersteinWorstCase:
    """Outcome of a worst-case expectation over a Wasserstein ball.

    Args:
        status: ``"converged"`` (optimal, closed by an exact dual bound),
            ``"infeasible_certified"`` (the radius is below ``min_radius``) or
            ``"max_iterations"`` / ``"breakdown"`` (not proved optimal; then
            ``value`` is attained by ``plan`` and ``dual_value`` bounds the
            optimum from above).
        value: ``sum_j q_j L_j`` for the returned plan (a float rounding of
            ``value_exact``); ``None`` when infeasible.
        value_exact: The exact rational value of the returned plan.
        weights: Worst-case probabilities ``q_j`` on the candidates.
        weights_exact: The same as exact fractions.
        plan: Coupling ``pi_ij`` (rows are atoms, columns candidates).
        plan_exact: The coupling as exact fractions.
        attained_cost: ``sum_ij pi_ij c_ij`` of the plan (in units of
            ``distance ** order``).
        plan_radius: ``attained_cost ** (1 / order)``, the Wasserstein cost of
            the plan; the true ``W_p(P, q)`` is at most this and at most
            ``radius``.
        budget: ``radius ** order``.
        radius: The radius asked for (an input, never calibrated).
        order: The order ``p`` of the ground cost ``d ** p``.
        multiplier: The dual multiplier ``lambda`` of the budget row (the
            supergradient of the concave ``V`` in the budget ``B``; at an
            optimal basis it is the slope of ``V``, in the ``"max_iterations"``
            state only the multiplier of the current basis).
        multiplier_exact: ``lambda`` as an exact fraction.
        dual_value: ``lambda B + sum_i p_i max_j (L_j - lambda c_ij)``, an
            upper bound on the optimum for every ``lambda >= 0``.
        dual_gap: ``dual_value - value``; exactly zero when ``status`` is
            ``"converged"``.
        marginal_residual: Largest ``|sum_j pi_ij - p_i|`` of the plan (exact,
            then rounded; zero for a plan from this module).
        budget_slack: ``budget - attained_cost`` (non-negative, exact).
        min_plan_entry: Smallest entry of the plan (non-negative).
        min_radius: The smallest float radius with a feasible plan: the
            float root of ``sum_i p_i min_j c_ij`` rounded up until its exact
            power reaches that sum, so feeding it back is feasible.
        max_loss_radius: The smallest float radius from which the worst case
            is the largest loss ``max_j L_j`` (rounded up the same way), so
            feeding it back gives ``saturated``.
        saturated: ``True`` when ``radius`` reaches ``max_loss_radius``
            (decided exactly), so a larger radius changes nothing.
        pivots: Simplex pivots made.
        variables: Number of plan entries ``n * m``.
        method: ``"exact_simplex"``.
        message: A short remark for a failed or infeasible outcome.

    References:
        [EQ-RISK-DRO-003].

    """

    status: str
    value: float | None
    value_exact: Fraction | None
    weights: tuple[float, ...]
    weights_exact: tuple[Fraction, ...]
    plan: tuple[tuple[float, ...], ...]
    plan_exact: tuple[tuple[Fraction, ...], ...]
    attained_cost: float | None
    plan_radius: float | None
    budget: float
    radius: float
    order: float
    multiplier: float | None
    multiplier_exact: Fraction | None
    dual_value: float | None
    dual_gap: float | None
    marginal_residual: float | None
    budget_slack: float | None
    min_plan_entry: float | None
    min_radius: float
    max_loss_radius: float
    saturated: bool
    pivots: int
    variables: int
    method: str
    message: str

    @property
    @_equation("EQ-RISK-DRO-003")
    def converged(self) -> bool:
        """Return ``True`` when the optimum is proved by the exact dual bound.

        Returns:
            Whether ``status`` is ``"converged"``.

        References:
            [EQ-RISK-DRO-003]. No equation is evaluated.

        """
        return self.status == CONVERGED


@_equation("EQ-RISK-DRO-003")
def _power(base: Fraction, order: float) -> Fraction:
    """Raise a non-negative fraction to the order ``p``.

    Args:
        base: Non-negative exact fraction.
        order: Exponent in ``[1, MAX_WASSERSTEIN_ORDER]``.

    Returns:
        ``base ** order`` exactly for an integer order, else the rounded float
        power as a fraction.

    Raises:
        ValueError: If the power is too large for a float.

    References:
        [EQ-RISK-DRO-003]. Evaluates ``d ** p`` and ``rho ** p``.

    """
    try:
        if float(order).is_integer():
            result = base ** int(order)
            float(result)
        else:
            result = Fraction(float(base) ** order)
    except (OverflowError, ValueError) as error:
        raise ValueError("a distance or the radius overflows at this order") from error
    return result


@_equation("EQ-RISK-DRO-003")
def _order(order: float) -> float:
    """Validate the order ``p`` of the Wasserstein distance.

    Args:
        order: Candidate order.

    Returns:
        The order as a float in ``[1, MAX_WASSERSTEIN_ORDER]``.

    Raises:
        ValueError: If the order is outside the supported range.

    References:
        [EQ-RISK-DRO-003]. No equation is evaluated.

    """
    value = require_finite_real(order, name="order")
    if value < 1.0 or value > MAX_WASSERSTEIN_ORDER:
        raise ValueError(f"order must lie in [1, {MAX_WASSERSTEIN_ORDER:g}]")
    return value


@dataclass(frozen=True, slots=True)
class _Problem:
    """Validated exact data of one worst-case problem.

    Args:
        losses: Candidate losses ``L_j``.
        cost: Ground costs ``c_ij = d_ij ** order``.
        weights: Normalized atom probabilities ``p_i``.
        budget: ``rho ** order``.
        order: The order ``p``.
        radius: The radius ``rho`` as a float.

    References:
        [EQ-RISK-DRO-003]. No equation is evaluated.

    """

    losses: tuple[Fraction, ...]
    cost: tuple[tuple[Fraction, ...], ...]
    weights: tuple[Fraction, ...]
    budget: Fraction
    order: float
    radius: float


@_equation("EQ-RISK-DRO-003")
def _prepare(
    losses: Iterable[float],
    distances: Sequence[Sequence[float]],
    weights: Iterable[float] | None,
    radius: float,
    order: float,
) -> _Problem:
    """Validate the inputs and convert them to exact data.

    Args:
        losses: Finite candidate losses, length ``m >= 1``.
        distances: ``n x m`` array of finite non-negative distances.
        weights: Non-negative atom weights (normalized exactly) or ``None``
            for equal weights.
        radius: Finite non-negative radius.
        order: Order ``p`` in ``[1, MAX_WASSERSTEIN_ORDER]``.

    Returns:
        The exact :class:`_Problem`.

    Raises:
        ValueError: On any shape, sign or finiteness violation.

    References:
        [EQ-RISK-DRO-003]. Evaluates ``c_ij = d_ij ** p`` and ``B = rho ** p``.

    """
    exponent = _order(order)
    loss_values = tuple(_exact(v, name="losses") for v in losses)
    m = len(loss_values)
    if m == 0:
        raise ValueError("losses must not be empty")
    rows = [tuple(row) for row in distances]
    n = len(rows)
    if n == 0:
        raise ValueError("distances must have at least one row")
    if any(len(row) != m for row in rows):
        raise ValueError("every row of distances must have one entry per loss")
    if weights is None:
        weight_values = (Fraction(1, n),) * n
    else:
        raw = tuple(_exact(v, name="weights") for v in weights)
        if len(raw) != n:
            raise ValueError("weights must have one entry per row of distances")
        if any(w < 0 for w in raw):
            raise ValueError("weights must be non-negative")
        total = sum(raw, _ZERO)
        if total <= 0:
            raise ValueError("weights must have a positive sum")
        weight_values = tuple(w / total for w in raw)
    cost_rows: list[tuple[Fraction, ...]] = []
    for row in rows:
        entries = []
        for value in row:
            distance = _exact(value, name="distances")
            if distance < 0:
                raise ValueError("distances must be non-negative")
            entries.append(_power(distance, exponent))
        cost_rows.append(tuple(entries))
    size = require_finite_real(radius, name="radius")
    if size < 0.0:
        raise ValueError("radius must be non-negative")
    return _Problem(
        losses=loss_values,
        cost=tuple(cost_rows),
        weights=weight_values,
        budget=_power(Fraction(size), exponent),
        order=exponent,
        radius=size,
    )


@_equation("EQ-RISK-DRO-003")
def _dual_exact(problem: _Problem, multiplier: Fraction) -> Fraction:
    """Evaluate the weak-duality bound at one multiplier, exactly.

    Args:
        problem: The exact data.
        multiplier: A non-negative multiplier ``lambda``.

    Returns:
        ``lambda B + sum_i p_i max_j (L_j - lambda c_ij)``.

    References:
        [EQ-RISK-DRO-003]. Evaluates the dual bound.

    """
    total = multiplier * problem.budget
    for p_i, row in zip(problem.weights, problem.cost, strict=True):
        best = max(
            loss - multiplier * c for loss, c in zip(problem.losses, row, strict=True)
        )
        total += p_i * best
    return total


@dataclass(slots=True)
class _Basis:
    """Final state of the simplex run.

    Args:
        plan: Plan entries ``pi_ij`` of the final basic solution.
        multiplier: ``max(0, -d_slack)`` of the final reduced costs.
        optimal: ``True`` when no reduced cost was positive.
        pivots: Pivots made.
        unbounded: ``True`` if a column without a positive entry entered (not
            possible for this bounded program; recorded as a breakdown).

    References:
        [EQ-RISK-DRO-003]. No equation is evaluated.

    """

    plan: list[list[Fraction]]
    multiplier: Fraction
    optimal: bool
    pivots: int
    unbounded: bool


@_equation("EQ-RISK-DRO-003")
def _simplex(problem: _Problem, max_pivots: int) -> _Basis:
    """Maximize the loss over plans by a dense exact simplex with Bland's rule.

    The starting basis holds, for every atom ``i``, the cheapest candidate
    ``j0(i)`` and the budget slack, which is feasible when the budget is at
    least ``sum_i p_i c_{i j0(i)}`` (the caller checks it). Columns are the
    plan entries in row-major order followed by the slack; the entering column
    is the lowest index with a positive reduced cost and the leaving row, among
    ratio ties, the one with the lowest basic index (Bland's rule: a safeguard
    against cycling by Bland's theorem, classical, not read; no test here can
    show its effect).

    Args:
        problem: The exact data with a feasible budget.
        max_pivots: Pivot cap.

    Returns:
        The final :class:`_Basis`.

    References:
        [EQ-RISK-DRO-003]. Simplex method: classical, not read.

    """
    n, m = len(problem.weights), len(problem.losses)
    slack = n * m
    width = slack + 1
    cheapest = [row.index(min(row)) for row in problem.cost]
    base_cost = sum(
        (problem.weights[i] * problem.cost[i][cheapest[i]] for i in range(n)), _ZERO
    )
    rows: list[list[Fraction]] = []
    for i in range(n):
        row = [_ZERO] * (width + 1)
        for j in range(m):
            row[i * m + j] = _ONE
        row[-1] = problem.weights[i]
        rows.append(row)
    budget_row = [_ZERO] * (width + 1)
    for i in range(n):
        for j in range(m):
            budget_row[i * m + j] = problem.cost[i][j] - problem.cost[i][cheapest[i]]
    budget_row[slack] = _ONE
    budget_row[-1] = problem.budget - base_cost
    rows.append(budget_row)
    reduced = [_ZERO] * (width + 1)
    for i in range(n):
        for j in range(m):
            reduced[i * m + j] = problem.losses[j] - problem.losses[cheapest[i]]
    reduced[-1] = -sum(
        (problem.weights[i] * problem.losses[cheapest[i]] for i in range(n)), _ZERO
    )
    basis = [i * m + cheapest[i] for i in range(n)] + [slack]
    pivots = 0
    optimal = False
    unbounded = False
    while True:
        entering = next((k for k in range(width) if reduced[k] > 0), None)
        if entering is None:
            optimal = True
            break
        if pivots >= max_pivots:
            break
        leaving = -1
        best_ratio = _ZERO
        for r in range(n + 1):
            entry = rows[r][entering]
            if entry > 0:
                ratio = rows[r][-1] / entry
                if (
                    leaving < 0
                    or ratio < best_ratio
                    or (ratio == best_ratio and basis[r] < basis[leaving])
                ):
                    leaving, best_ratio = r, ratio
        if leaving < 0:
            unbounded = True
            break
        pivot_row = rows[leaving]
        scale = pivot_row[entering]
        pivot_row = [v / scale for v in pivot_row]
        rows[leaving] = pivot_row
        support = [k for k, v in enumerate(pivot_row) if v != 0]
        for r in range(n + 1):
            if r == leaving:
                continue
            factor = rows[r][entering]
            if factor != 0:
                target = rows[r]
                for k in support:
                    target[k] -= factor * pivot_row[k]
        factor = reduced[entering]
        for k in support:
            reduced[k] -= factor * pivot_row[k]
        basis[leaving] = entering
        pivots += 1
    plan = [[_ZERO] * m for _ in range(n)]
    for r, column in enumerate(basis):
        if column < slack:
            i, j = divmod(column, m)
            plan[i][j] = rows[r][-1]
    return _Basis(
        plan=plan,
        multiplier=max(_ZERO, -reduced[slack]),
        optimal=optimal,
        pivots=pivots,
        unbounded=unbounded,
    )


@_equation("EQ-RISK-DRO-003")
def _roots(problem: _Problem) -> tuple[Fraction, Fraction]:
    """Return the minimal feasible and the saturation budgets.

    Args:
        problem: The exact data.

    Returns:
        ``(sum_i p_i min_j c_ij, sum_i p_i min_{j in argmax L} c_ij)``: the
        smallest budget with a feasible plan and the smallest budget at which
        the worst case equals the largest loss.

    References:
        [EQ-RISK-DRO-003]. Evaluates the two budget thresholds.

    """
    top = max(problem.losses)
    tops = [j for j, v in enumerate(problem.losses) if v == top]
    low = _ZERO
    high = _ZERO
    for p_i, row in zip(problem.weights, problem.cost, strict=True):
        low += p_i * min(row)
        high += p_i * min(row[j] for j in tops)
    return low, high


@_equation("EQ-RISK-DRO-003")
def _root(budget: Fraction, order: float) -> float:
    """Return the smallest float ``r`` whose power reaches the budget.

    Starting from the rounded root ``budget ** (1 / order)``, ``r`` is moved
    by single floats until ``_power(Fraction(r), order) >= budget`` holds and
    the next smaller float fails it, so a radius fed back to the solver is
    feasible (or saturated) and no smaller float is.

    Args:
        budget: Non-negative exact budget.
        order: The order ``p``.

    Returns:
        The float root, rounded up (``math.inf`` if it does not fit a float).

    References:
        [EQ-RISK-DRO-003]. Evaluates ``B ** (1 / p)``.

    """
    if budget <= 0:
        return 0.0
    try:
        root = float(float(budget) ** (1.0 / order))
    except OverflowError:
        return math.inf
    if not math.isfinite(root):
        return math.inf
    try:
        while _power(Fraction(root), order) < budget:
            root = math.nextafter(root, math.inf)
        while root > 0.0:
            below = math.nextafter(root, 0.0)
            if _power(Fraction(below), order) < budget:
                break
            root = below
    except (ValueError, OverflowError):
        return math.inf
    return root


@_equation("EQ-RISK-DRO-003")
@_scientific_method(
    "uncertis.worst_case_expectation_wasserstein",
    operation="engineering.risk.worst_case_expectation",
)
def worst_case_expectation_wasserstein(
    losses: Iterable[float],
    distances: Sequence[Sequence[float]],
    weights: Iterable[float] | None,
    radius: float,
    *,
    order: float = 1.0,
    max_variables: int = _DEFAULT_MAX_VARIABLES,
    max_pivots: int = _DEFAULT_MAX_PIVOTS,
) -> WassersteinWorstCase:
    """Return the worst-case expectation over a type-p Wasserstein ball.

    Solves ``max sum_ij pi_ij L_j`` over couplings of the empirical weights
    ``p_i`` (atoms ``x_i``) with distributions on the candidates ``z_j``, whose
    transport cost ``sum_ij pi_ij d_ij ** order`` is at most
    ``radius ** order``, by an exact simplex method, and closes it with the
    exact dual bound at the final multiplier.

    Args:
        losses: Finite losses ``L_j`` of the ``m`` candidate points.
        distances: ``n x m`` array of the ground distances ``d(x_i, z_j)``.
        weights: Empirical probabilities of the ``n`` atoms (normalized
            exactly) or ``None`` for equal weights.
        radius: Non-negative finite radius ``rho``. It is a modelling input;
            nothing here calibrates it or gives it a confidence meaning.
        order: Order ``p`` of the Wasserstein distance, in ``[1, 64]``.
        max_variables: Largest allowed ``n * m`` (the exact tableau is dense).
        max_pivots: Pivot cap; hitting it returns ``"max_iterations"``.

    Returns:
        A :class:`WassersteinWorstCase`. With ``radius`` below ``min_radius``
        the status is ``"infeasible_certified"`` and no plan is returned.

    Raises:
        ValueError: If an input is invalid or ``n * m`` exceeds
            ``max_variables``.

    Equation:
        [EQ-RISK-DRO-003].

    References:
        [EQ-RISK-DRO-003]. The linear program and its dual bound are derived
        here; the simplex method is classical, not read.

    """
    integer_at_least(max_variables, "max_variables", 0)
    integer_at_least(max_pivots, "max_pivots", 0)
    problem = _prepare(losses, distances, weights, radius, order)
    n, m = len(problem.weights), len(problem.losses)
    if n * m > max_variables:
        raise ValueError(
            f"n * m = {n * m} exceeds max_variables = {max_variables}; the exact "
            "tableau is dense and meant for small supports"
        )
    low, high = _roots(problem)
    min_radius = _root(low, problem.order)
    max_loss_radius = _root(high, problem.order)
    saturated = problem.budget >= high
    if problem.budget < low:
        return WassersteinWorstCase(
            status=INFEASIBLE_CERTIFIED,
            value=None,
            value_exact=None,
            weights=(),
            weights_exact=(),
            plan=(),
            plan_exact=(),
            attained_cost=None,
            plan_radius=None,
            budget=float(problem.budget),
            radius=problem.radius,
            order=problem.order,
            multiplier=None,
            multiplier_exact=None,
            dual_value=None,
            dual_gap=None,
            marginal_residual=None,
            budget_slack=None,
            min_plan_entry=None,
            min_radius=min_radius,
            max_loss_radius=max_loss_radius,
            saturated=False,
            pivots=0,
            variables=n * m,
            method="exact_simplex",
            message=(
                "every coupling costs at least sum_i p_i min_j c_ij = "
                f"{float(low):.6g} > radius ** order; the smallest feasible "
                f"radius is {min_radius:.6g}"
            ),
        )
    state = _simplex(problem, max_pivots)
    plan = state.plan
    value = sum(
        (
            plan[i][j] * problem.losses[j]
            for i in range(n)
            for j in range(m)
            if plan[i][j] != 0
        ),
        _ZERO,
    )
    weights_exact = tuple(sum((plan[i][j] for i in range(n)), _ZERO) for j in range(m))
    cost = sum(
        (
            plan[i][j] * problem.cost[i][j]
            for i in range(n)
            for j in range(m)
            if plan[i][j] != 0
        ),
        _ZERO,
    )
    dual = _dual_exact(problem, state.multiplier)
    gap = dual - value
    marginal = max(abs(sum(plan[i], _ZERO) - problem.weights[i]) for i in range(n))
    smallest = min(min(row) for row in plan)
    feasible = marginal == 0 and smallest >= 0 and cost <= problem.budget
    if state.optimal and gap == 0 and feasible:
        status, message = CONVERGED, ""
    elif state.unbounded or (state.optimal and not (gap == 0 and feasible)):
        status = BREAKDOWN
        message = "the final basis failed its exact optimality or feasibility check"
    else:
        status = MAX_ITERATIONS
        message = f"pivot cap {max_pivots} reached; value is attained, not proved"
    return WassersteinWorstCase(
        status=status,
        value=float(value),
        value_exact=value,
        weights=tuple(float(w) for w in weights_exact),
        weights_exact=weights_exact,
        plan=tuple(tuple(float(v) for v in row) for row in plan),
        plan_exact=tuple(tuple(row) for row in plan),
        attained_cost=float(cost),
        plan_radius=_root(cost, problem.order),
        budget=float(problem.budget),
        radius=problem.radius,
        order=problem.order,
        multiplier=float(state.multiplier),
        multiplier_exact=state.multiplier,
        dual_value=float(dual),
        dual_gap=float(gap),
        marginal_residual=float(marginal),
        budget_slack=float(problem.budget - cost),
        min_plan_entry=float(smallest),
        min_radius=min_radius,
        max_loss_radius=max_loss_radius,
        saturated=saturated,
        pivots=state.pivots,
        variables=n * m,
        method="exact_simplex",
        message=message,
    )


@_equation("EQ-RISK-DRO-003")
@_scientific_method(
    "uncertis.wasserstein_dual_bound",
    operation="engineering.risk.worst_case_expectation",
)
def wasserstein_dual_bound(
    losses: Iterable[float],
    distances: Sequence[Sequence[float]],
    weights: Iterable[float] | None,
    radius: float,
    multiplier: float,
    *,
    order: float = 1.0,
) -> float:
    """Return the weak-duality upper bound at one multiplier.

    For every ``lambda >= 0`` and every plan feasible for the ball,
    ``sum_ij pi_ij L_j <= lambda B + sum_i p_i max_j (L_j - lambda c_ij)``
    (add and subtract ``lambda sum_ij pi_ij c_ij`` and use the budget row and
    the row sums); hence the worst case is at most this number, whatever
    ``lambda`` is. The value is evaluated in exact arithmetic and rounded once.

    Args:
        losses: Finite candidate losses.
        distances: ``n x m`` ground distances.
        weights: Atom probabilities or ``None`` for equal weights.
        radius: Non-negative radius.
        multiplier: Non-negative finite ``lambda``.
        order: Order ``p`` in ``[1, 64]``.

    Returns:
        The bound ``lambda B + sum_i p_i max_j (L_j - lambda c_ij)``.

    Raises:
        ValueError: If an input is invalid or ``multiplier`` is negative.

    Equation:
        [EQ-RISK-DRO-003].

    References:
        [EQ-RISK-DRO-003]. Derived here.

    """
    problem = _prepare(losses, distances, weights, radius, order)
    lam = _exact(multiplier, name="multiplier")
    if lam < 0:
        raise ValueError("multiplier must be non-negative")
    return float(_dual_exact(problem, lam))


@_equation("EQ-RISK-DRO-003")
def _as_point(value: object, *, name: str) -> tuple[float, ...]:
    """Convert a scalar or a sequence to a tuple of finite floats.

    Args:
        value: A real number or an iterable of real numbers.
        name: Name for error messages.

    Returns:
        The coordinates.

    Raises:
        ValueError: If the point is empty or has a non-finite coordinate.
        TypeError: If a coordinate is not a real number.

    References:
        [EQ-RISK-DRO-003]. No equation is evaluated.

    """
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        coordinates = tuple(require_finite_real(v, name=name) for v in value)
    else:
        coordinates = (require_finite_real(value, name=name),)
    if not coordinates:
        raise ValueError(f"{name} must not contain an empty point")
    return coordinates


@_equation("EQ-RISK-DRO-003")
@_scientific_method(
    "uncertis.ground_distance_matrix",
    operation="engineering.risk.transport_cost_matrix",
)
def ground_distance_matrix(
    atoms: Iterable[object],
    support: Iterable[object],
    *,
    metric: str | Callable[[tuple[float, ...], tuple[float, ...]], float] = "euclidean",
) -> tuple[tuple[float, ...], ...]:
    """Return the ``n x m`` matrix of ground distances between two point sets.

    Args:
        atoms: ``n`` scalars or equal-length coordinate sequences (the
            atoms of the empirical distribution).
        support: ``m`` points of the same dimension (the candidates).
        metric: ``"euclidean"``, ``"l1"``, ``"linf"``, ``"discrete"`` (0 for
            equal points, 1 otherwise; with it the type-1 ball is the
            total-variation ball only when the candidates are the distinct
            atoms themselves, see EQ-RISK-DRO-003) or a callable
            ``(a, b) -> distance`` on coordinate tuples.

    Returns:
        ``d(x_i, z_j)`` as rows of floats.

    Raises:
        ValueError: If the point sets are empty, the dimensions differ, the
            metric is unknown or a distance is negative or not finite.

    Equation:
        [EQ-RISK-DRO-003].

    References:
        [EQ-RISK-DRO-003]. Distances are evaluated in floating point.

    """
    left = [_as_point(a, name="atoms") for a in atoms]
    right = [_as_point(b, name="support") for b in support]
    if not left or not right:
        raise ValueError("atoms and support must not be empty")
    dimension = len(left[0])
    if any(len(pt) != dimension for pt in left + right):
        raise ValueError("all points must have the same dimension")
    if callable(metric):
        measure = metric
    elif metric == "euclidean":

        def measure(a: tuple[float, ...], b: tuple[float, ...]) -> float:
            """Return the Euclidean distance.

            References:
                [EQ-RISK-DRO-003]. Evaluates ``||a - b||_2``.

            """
            return math.hypot(*(u - v for u, v in zip(a, b, strict=True)))

    elif metric == "l1":

        def measure(a: tuple[float, ...], b: tuple[float, ...]) -> float:
            """Return the L1 distance.

            References:
                [EQ-RISK-DRO-003]. Evaluates ``||a - b||_1``.

            """
            return math.fsum(abs(u - v) for u, v in zip(a, b, strict=True))

    elif metric == "linf":

        def measure(a: tuple[float, ...], b: tuple[float, ...]) -> float:
            """Return the maximum-coordinate distance.

            References:
                [EQ-RISK-DRO-003]. Evaluates ``max |a - b|``.

            """
            return max(abs(u - v) for u, v in zip(a, b, strict=True))

    elif metric == "discrete":

        def measure(a: tuple[float, ...], b: tuple[float, ...]) -> float:
            """Return the 0-1 distance.

            References:
                [EQ-RISK-DRO-003]. Evaluates ``1[a != b]``.

            """
            return 0.0 if a == b else 1.0

    else:
        raise ValueError(f"metric must be one of {WASSERSTEIN_METRICS} or a callable")
    rows = []
    for a in left:
        row = []
        for b in right:
            d = require_finite_real(measure(a, b), name="distance")
            if d < 0.0:
                raise ValueError("a distance is negative")
            row.append(d)
        rows.append(tuple(row))
    return tuple(rows)


@_equation("EQ-RISK-DRO-003")
@_scientific_method(
    "uncertis.worst_case_expectation_wasserstein_points",
    operation="engineering.risk.worst_case_expectation",
)
def worst_case_expectation_wasserstein_points(
    atoms: Iterable[object],
    weights: Iterable[float] | None,
    support: Iterable[object],
    loss: Callable[[tuple[float, ...]], float] | Iterable[float],
    radius: float,
    *,
    order: float = 1.0,
    metric: str | Callable[[tuple[float, ...], tuple[float, ...]], float] = "euclidean",
    max_variables: int = _DEFAULT_MAX_VARIABLES,
    max_pivots: int = _DEFAULT_MAX_PIVOTS,
) -> WassersteinWorstCase:
    """Return the worst-case expectation for atoms, candidates and a loss.

    A thin wrapper of :func:`worst_case_expectation_wasserstein` that builds the
    ground distances with :func:`ground_distance_matrix` and evaluates the loss
    on the candidate points.

    Args:
        atoms: Points ``x_i`` of the empirical distribution (scalars or
            coordinate sequences).
        weights: Their probabilities or ``None`` for equal weights.
        support: Candidate points ``z_j`` that may carry worst-case mass. Put
            the atoms into this list as well if mass may stay where it is.
        loss: A callable on a coordinate tuple, or the ``m`` loss values.
        radius: Non-negative radius (an input, never calibrated).
        order: Order ``p`` in ``[1, 64]``.
        metric: Ground metric, see :func:`ground_distance_matrix`.
        max_variables: Largest allowed ``n * m``.
        max_pivots: Pivot cap.

    Returns:
        A :class:`WassersteinWorstCase`.

    Raises:
        ValueError: As for the two functions it calls.

    Equation:
        [EQ-RISK-DRO-003].

    References:
        [EQ-RISK-DRO-003].

    """
    candidates = [_as_point(b, name="support") for b in support]
    distances = ground_distance_matrix(atoms, candidates, metric=metric)
    if callable(loss):
        values = [require_finite_real(loss(pt), name="loss") for pt in candidates]
    else:
        values = [require_finite_real(v, name="loss") for v in loss]
        if len(values) != len(candidates):
            raise ValueError("loss must have one value per support point")
    return worst_case_expectation_wasserstein(
        values,
        distances,
        weights,
        radius,
        order=order,
        max_variables=max_variables,
        max_pivots=max_pivots,
    )


LIPSCHITZ_NORMS = ("euclidean", "l1", "linf")


@dataclass(frozen=True, slots=True)
class LipschitzWorstCase:
    """Worst-case expectation over a type-1 Wasserstein ball, Lipschitz form.

    The value is a supremum over the ball and is in general not attained by any
    distribution (mass has to be moved arbitrarily far).

    Attributes:
        status: ``"converged"`` (the closed form holds under the checked
            hypotheses; an unmet hypothesis raises instead).
        value: ``mean + radius * lipschitz_constant`` (a float rounding of
            ``value_exact``).
        value_exact: The exact rational value.
        mean: The empirical expectation ``sum_i p_i L_i`` (float).
        mean_exact: The empirical expectation as an exact fraction.
        premium: ``radius * lipschitz_constant``, the price of ambiguity.
        premium_exact: The premium as an exact fraction.
        radius: The type-1 radius ``rho`` (an input, never calibrated).
        lipschitz_constant: The declared constant ``K``.
        norm: The norm in which ``K`` and ``radius`` are measured.
        hypotheses: The hypotheses that were checked or declared, in words.
        points_checked: ``True`` when atom coordinates were given and every
            pair satisfied ``|L_i - L_k| <= K ||x_i - x_k||`` exactly.
        method: ``"lipschitz_closed_form"``.

    References:
        [EQ-RISK-DRO-005].

    """

    status: str
    value: float
    value_exact: Fraction
    mean: float
    mean_exact: Fraction
    premium: float
    premium_exact: Fraction
    radius: float
    lipschitz_constant: float
    norm: str
    hypotheses: tuple[str, ...]
    points_checked: bool
    method: str

    @property
    @_equation("EQ-RISK-DRO-005")
    def converged(self) -> bool:
        """Return ``True`` when the closed form was evaluated.

        Returns:
            Whether ``status`` is ``"converged"``.

        References:
            [EQ-RISK-DRO-005]. No equation is evaluated.

        """
        return self.status == CONVERGED


@_equation("EQ-RISK-DRO-005")
def _check_lipschitz_on_atoms(
    losses: list[Fraction],
    atoms: Iterable[object],
    constant: Fraction,
    norm: str,
) -> None:
    """Refuse atoms and losses that contradict the declared Lipschitz constant.

    Args:
        losses: Exact losses at the atoms.
        atoms: The atom coordinates, one point per loss.
        constant: The declared constant ``K``.
        norm: ``"euclidean"``, ``"l1"`` or ``"linf"``.

    Raises:
        ValueError: If the counts or dimensions differ, or some pair has
            ``|L_i - L_k| > K ||x_i - x_k||``, decided exactly (squares for the
            Euclidean norm, so no root is taken).

    References:
        [EQ-RISK-DRO-005]. Necessary condition of the Lipschitz hypothesis on
        the atoms, derived here.

    """
    points = [
        tuple(_exact(c, name="atoms") for c in _as_point(a, name="atoms"))
        for a in atoms
    ]
    if len(points) != len(losses):
        raise ValueError("atoms must have one point per loss")
    if len({len(pt) for pt in points}) > 1:
        raise ValueError("all atoms must have the same dimension")
    for i in range(len(points)):
        for k in range(i):
            diff = [a - b for a, b in zip(points[i], points[k], strict=True)]
            gap = abs(losses[i] - losses[k])
            if norm == "euclidean":
                violated = gap * gap > constant * constant * sum(d * d for d in diff)
            elif norm == "l1":
                violated = gap > constant * sum(abs(d) for d in diff)
            else:
                violated = gap > constant * max(abs(d) for d in diff)
            if violated:
                raise ValueError(
                    f"atoms {k} and {i} contradict the declared Lipschitz "
                    f"constant: |L_i - L_k| exceeds K times their {norm} distance"
                )


@_equation("EQ-RISK-DRO-005")
@_scientific_method(
    "uncertis.worst_case_expectation_wasserstein_lipschitz",
    operation="engineering.risk.worst_case_expectation",
)
def worst_case_expectation_wasserstein_lipschitz(
    losses: Iterable[float],
    weights: Iterable[float] | None,
    radius: float,
    *,
    lipschitz_constant: float,
    norm: str,
    support_unbounded: bool,
    growth_rate: float,
    atoms: Iterable[object] | None = None,
) -> LipschitzWorstCase:
    """Return ``mean + radius * K`` for a Lipschitz loss on an unbounded support.

    Closed form of the worst-case expectation over the type-1 Wasserstein ball
    ``{Q : W_1(P, Q) <= rho}`` around an empirical law ``P`` on ``R^d``, for a
    loss that is Lipschitz with constant ``K`` in the norm that defines the
    ground distance:

    ``sup_Q E_Q[L] = sum_i p_i L(x_i) + rho * K``  (EQ-RISK-DRO-005).

    It holds when the loss grows at rate ``K`` at infinity: along some ray from
    an atom the slope ``(L(x + t u) - L(x)) / t`` tends to ``K`` (``u`` a
    direction with ``|u| = 1`` in the declared norm), and the whole ray lies in
    the support. The function evaluates the formula only when every
    hypothesis is declared and consistent, and raises otherwise:

    * ``order`` is one (the function has no order argument);
    * ``support_unbounded`` is ``True`` (a bounded support caps the gain; use
      :func:`worst_case_expectation_wasserstein` on a finite candidate set);
    * ``norm`` is a norm (``euclidean``, ``l1``, ``linf``), the same one that
      measures ``K`` and ``radius``;
    * ``growth_rate`` equals ``lipschitz_constant`` exactly. It cannot exceed
      the constant; if it is smaller, only the upper bound
      ``mean + rho * K`` holds and the formula would overstate the worst case,
      so the call is refused.

    What the code cannot check: that ``L`` really is ``K``-Lipschitz on all of
    ``R^d`` and really has the declared growth rate. It checks the necessary
    condition on the atoms when ``atoms`` is given.

    Args:
        losses: Finite losses ``L(x_i)`` at the ``n`` atoms.
        weights: Atom probabilities (normalized exactly) or ``None`` for equal
            weights.
        radius: Non-negative type-1 radius ``rho`` (a modelling input; never
            calibrated and without a confidence meaning).
        lipschitz_constant: Declared constant ``K >= 0`` of ``L`` in ``norm``.
        norm: ``"euclidean"``, ``"l1"`` or ``"linf"``.
        support_unbounded: Must be ``True``: the support is all of ``R^d`` (or
            contains the rays along which ``L`` grows at rate ``K``).
        growth_rate: Declared limit of the slope of ``L`` along a ray from an
            atom; must equal ``lipschitz_constant``.
        atoms: Optional atom coordinates (scalars or coordinate sequences) for
            the exact pairwise check ``|L_i - L_k| <= K ||x_i - x_k||``.

    Returns:
        A :class:`LipschitzWorstCase`.

    Raises:
        ValueError: If a hypothesis is not declared or not met, or an input is
            invalid.
        TypeError: If ``support_unbounded`` is not a ``bool`` or a number is
            not real.

    Equation:
        [EQ-RISK-DRO-005].

    References:
        [EQ-RISK-DRO-005]. The formula is derived here, with a proof of both
        inequalities in ADR-0457. The published theorem for Lipschitz losses
        (Mohajerin Esfahani and Kuhn, 2018) was not read for this work, so no
        claim is made that its hypotheses coincide with the ones checked here.

    """
    if not isinstance(support_unbounded, bool):
        raise TypeError("support_unbounded must be a bool")
    if not support_unbounded:
        raise ValueError(
            "the Lipschitz closed form needs an unbounded support; a bounded "
            "support caps the gain of moving mass"
        )
    if norm not in LIPSCHITZ_NORMS:
        raise ValueError(f"norm must be one of {LIPSCHITZ_NORMS}")
    constant = _exact(lipschitz_constant, name="lipschitz_constant")
    if constant < 0:
        raise ValueError("lipschitz_constant must be non-negative")
    rate = _exact(growth_rate, name="growth_rate")
    if rate > constant:
        raise ValueError(
            "growth_rate exceeds lipschitz_constant, which a K-Lipschitz loss cannot do"
        )
    if rate < constant:
        raise ValueError(
            "growth_rate is below lipschitz_constant: the loss does not grow "
            "at the Lipschitz rate at infinity, so the closed form would "
            "overstate the worst case (only the upper bound holds)"
        )
    rho = _exact(radius, name="radius")
    if rho < 0:
        raise ValueError("radius must be non-negative")
    exact_losses = [_exact(v, name="losses") for v in losses]
    if not exact_losses:
        raise ValueError("losses must not be empty")
    if weights is None:
        probabilities = [_ONE / len(exact_losses)] * len(exact_losses)
    else:
        raw = [_exact(w, name="weights") for w in weights]
        if len(raw) != len(exact_losses):
            raise ValueError("weights must have one entry per loss")
        if any(w < 0 for w in raw) or sum(raw, _ZERO) == 0:
            raise ValueError("weights must be non-negative with a positive sum")
        total = sum(raw, _ZERO)
        probabilities = [w / total for w in raw]
    if atoms is not None:
        _check_lipschitz_on_atoms(exact_losses, atoms, constant, norm)
    mean = sum((p * v for p, v in zip(probabilities, exact_losses, strict=True)), _ZERO)
    premium = rho * constant
    value = mean + premium
    return LipschitzWorstCase(
        status=CONVERGED,
        value=float(value),
        value_exact=value,
        mean=float(mean),
        mean_exact=mean,
        premium=float(premium),
        premium_exact=premium,
        radius=float(rho),
        lipschitz_constant=float(constant),
        norm=norm,
        hypotheses=(
            "type-1 Wasserstein ball",
            "support unbounded (declared)",
            f"loss Lipschitz with constant K in the {norm} norm (declared)",
            "growth rate at infinity equals K (declared)",
        ),
        points_checked=atoms is not None,
        method="lipschitz_closed_form",
    )
