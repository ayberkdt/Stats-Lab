"""Predictive control with lifted models and a guarantee for limits.

At every step a plan of inputs is computed that brings the state to a target at the
least cost. The prediction comes from a
:class:`~uncertis.dynamics.operators.LiftedPredictor`, and the limits of the states are
moved inwards by the radius of its tube. If the tube of the final plan keeps the limits,
the true state keeps them as well for the length of the plan ([EQ-OPER-LIFT-003]).

A plan with a proof stays valid when time goes on. If the next plan has none, the rest
of the last one is used. So the limits are kept as long as a proved plan is not used up,
and every answer says how many steps are left.

Main entry points:
    ``LiftedController``: computes plans and remembers the last one with a proof.
    ``LiftedPlan``: inputs, their tube, and whether the limits are proved.
    ``LiftedAction``: the input for the present step with its guarantee.

Assumptions:
    The state is measured, or known up to ``start_error``. Inputs are constant during a
    step. The system is the one of the predictor, up to forces of the given size.

Common pitfalls:
    - The guarantee ends with the plan. It does not say that a plan exists forever.
    - The optimization finds a local solution. ``safe`` does not depend on it.

References:
    [EQ-OPER-LIFT-003], [REF-KORDA-MEZIC-2018B], [REF-MAYNE-SERON-RAKOVIC-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.operators.predictor import LiftedPredictor, PredictedTube, Sweep
from uncertis.numerics.optimize import Cone, solve_conic

__all__ = ["LiftedAction", "LiftedController", "LiftedPlan"]

Vector = tuple[float, ...]
Pair = tuple[float, float]

#: Cost of leaving the limits by one unit, relative to the largest weight.
_PRICE = 1e4


@dataclass(frozen=True)
class LiftedPlan:
    """Inputs for some steps with the states that they lead to.

    Attributes:
        inputs: One vector per step.
        tube: The predicted states with their radii.
        safe: Whether the true states are proved to keep all limits during the plan.
        cost: Value of the objective for the prediction.
        rounds: Number of programs that were solved.

    References:
        [EQ-OPER-LIFT-003].

    """

    inputs: tuple[Vector, ...]
    tube: PredictedTube
    safe: bool
    cost: float
    rounds: int


@dataclass(frozen=True)
class LiftedAction:
    """The input for the present step.

    Attributes:
        inputs: The input.
        guaranteed: Number of steps from now on for which the limits are proved to be
            kept if the plan is followed; zero without a proof.
        plan: The plan that the input comes from.

    References:
        [EQ-OPER-LIFT-003].

    """

    inputs: Vector
    guaranteed: int
    plan: LiftedPlan


class LiftedController:
    """A predictive controller on a lifted model.

    Args:
        predictor: The model with its residuals.
        step: Length of a step.
        horizon: Number of steps of a plan.
        state_weights: Weight of the squared distance to the target, one per state.
        input_weights: Weight of the squared input, one per input.
        limits: Smallest and largest value of every state; ``math.inf`` where there is
            none.
        effort: Smallest and largest value of every input.
        target: The state to be reached; the origin by default.
        final_weight: Factor of the state weights at the end of the plan.
        start_error: Largest error of every measured state.
        force: Largest size of an unknown force on every state.
        rounds: Largest number of programs for one plan.
        accuracy: The search ends when no input changes by more than this part of its
            range.

    Raises:
        ValueError: If a shape or a number does not fit.

    References:
        [EQ-OPER-LIFT-003], [REF-MAYNE-SERON-RAKOVIC-2005].

    """

    @_equation("EQ-OPER-LIFT-003")
    @_source("REF-MAYNE-SERON-RAKOVIC-2005", where=None, relation="background")
    def __init__(
        self,
        predictor: LiftedPredictor,
        *,
        step: float,
        horizon: int,
        state_weights: Sequence[float],
        input_weights: Sequence[float],
        limits: Sequence[Pair],
        effort: Sequence[Pair],
        target: Sequence[float] | None = None,
        final_weight: float = 1.0,
        start_error: Sequence[float] | None = None,
        force: Sequence[float] | None = None,
        rounds: int = 8,
        accuracy: float = 1e-3,
    ) -> None:
        """Check and store the problem.

        References:
            [EQ-OPER-LIFT-003]. No equation is evaluated.

        """
        n, m = len(predictor.region), len(predictor.products)
        self.predictor = predictor
        self.step = positive_real(step, "step")
        self.horizon = integer_at_least(horizon, "horizon")
        self.state_weights = [float(v) for v in state_weights]
        self.input_weights = [float(v) for v in input_weights]
        self.limits = [(float(a), float(b)) for a, b in limits]
        self.effort = [(float(a), float(b)) for a, b in effort]
        self.target = [0.0] * n if target is None else [float(v) for v in target]
        self.final_weight = positive_real(final_weight, "final_weight")
        self.start_error, self.force = start_error, force
        self.rounds = integer_at_least(rounds, "rounds")
        self.accuracy = positive_real(accuracy, "accuracy")
        if not (len(self.state_weights) == len(self.limits) == len(self.target) == n):
            raise ValueError(f"weights, limits and target need {n} entries")
        if not (len(self.input_weights) == len(self.effort) == m):
            raise ValueError(f"input_weights and effort need {m} entries")
        finite_entries((self.state_weights, self.input_weights), "weights")
        finite_entries(self.target, "target")
        if min(self.state_weights) < 0.0 or min(self.input_weights) <= 0.0:
            raise ValueError("weights must be positive; those of states may be zero")
        if any(not a < b for a, b in (*self.limits, *self.effort)):
            raise ValueError("a smallest value must lie below the largest one")
        if not all(math.isfinite(v) for pair in self.effort for v in pair):
            raise ValueError("effort must be finite")
        self._kept: tuple[LiftedPlan, int] | None = None

    @_equation("EQ-OPER-LIFT-003")
    @_source("REF-KORDA-MEZIC-2018B", where=None, relation="background")
    def plan(
        self, state: Sequence[float], guess: Sequence[Sequence[float]] | None = None
    ) -> LiftedPlan:
        """Return a plan from a state.

        The prediction is linearized in the inputs around the last plan, which gives a
        quadratic program, until the plan does not change any more. Of all plans with a
        proof the cheapest one is returned, or else the last one.

        Args:
            state: The present state.
            guess: Inputs to start from; zero, or the nearest value that is allowed.

        Raises:
            ValueError: If the state lies outside of the region or a shape does not fit.

        References:
            [EQ-OPER-LIFT-003], [REF-KORDA-MEZIC-2018B].

        """
        start = [[0.0] * len(self.effort)] * self.horizon if guess is None else guess
        if len(start) != self.horizon:
            raise ValueError(f"the guess needs {self.horizon} steps")
        plan = [
            [min(max(float(v), a), b) for v, (a, b) in zip(u, self.effort, strict=True)]
            for u in start
        ]
        best: LiftedPlan | None = None
        found = None
        margin = [0.0] * len(self.limits)
        for turn in range(self.rounds + 1):
            sweep = self.predictor.sweep(
                state,
                plan,
                self.step,
                start_error=self.start_error,
                force=self.force,
                effects=turn < self.rounds,
            )
            found = LiftedPlan(
                tuple(tuple(u) for u in plan),
                sweep.tube,
                sweep.tube.keeps(self.limits),
                self._cost(sweep.tube, plan),
                turn,
            )
            if found.safe and (best is None or found.cost < best.cost):
                best = found
            if turn == self.rounds:
                break
            if not found.safe:
                margin = self._widened(margin, sweep.tube)
            change = self._program(sweep, plan, margin)
            if change is None:
                break
            largest = max(abs(v) for row in change for v in row)
            plan = [
                [
                    min(max(u + d, a), b)
                    for u, d, (a, b) in zip(row, more, self.effort, strict=True)
                ]
                for row, more in zip(plan, change, strict=True)
            ]
            if best and largest <= self.accuracy * max(b - a for a, b in self.effort):
                break
        assert found is not None
        return best or found

    @_equation("EQ-OPER-LIFT-003")
    def act(self, state: Sequence[float]) -> LiftedAction:
        """Return the input for the present step and remember its plan.

        Call it once per step. If no plan with a proof is found, the last one with a
        proof is continued.

        Raises:
            ValueError: If the state lies outside of the region of the predictor and no
                proved plan is left.

        References:
            [EQ-OPER-LIFT-003]. No equation is evaluated.

        """
        finite_entries(state, "state")  # an error of the plan below is not passed on
        guess = None
        if self._kept is not None:
            plan, used = self._kept
            rest = list(plan.inputs[used:])
            guess = [*rest, *([plan.inputs[-1]] * used)][: self.horizon]
        left = 0 if self._kept is None else self.horizon - self._kept[1]
        try:
            found = self.plan(state, guess)
        except ValueError:
            if left <= 0:
                raise
            found = None
        if found is not None and found.safe:
            self._kept = (found, 1)
            return LiftedAction(found.inputs[0], self.horizon, found)
        if self._kept is not None and left > 0:
            plan, used = self._kept
            self._kept = (plan, used + 1)
            return LiftedAction(plan.inputs[used], left, plan)
        assert found is not None
        self._kept = None
        return LiftedAction(found.inputs[0], 0, found)

    @_equation("EQ-OPER-LIFT-003")
    def _cost(self, tube: PredictedTube, plan: Sequence[Sequence[float]]) -> float:
        """Return the objective of a plan.

        References:
            [EQ-OPER-LIFT-003]. The weighted sum of squares.

        """
        total: list[float] = []
        for k, state in enumerate(tube.states[1:], 1):
            factor = self.final_weight if k == self.horizon else 1.0
            total.extend(
                factor * q * (x - t) ** 2
                for q, x, t in zip(self.state_weights, state, self.target, strict=True)
            )
        for u in plan:
            total.extend(r * v * v for r, v in zip(self.input_weights, u, strict=True))
        return math.fsum(total)

    @_equation("EQ-OPER-LIFT-003")
    def _widened(self, margin: Sequence[float], tube: PredictedTube) -> list[float]:
        """Return margins that are larger by what the last plan missed.

        References:
            [EQ-OPER-LIFT-003]. The radii of a new plan differ from those of the last.

        """
        found = []
        for i, (room, (a, b)) in enumerate(zip(margin, self.limits, strict=True)):
            missed = max(
                max(a - low[i], high[i] - b)
                for low, high in zip(tube.lower[1:], tube.upper[1:], strict=True)
            )
            found.append(room + 1.1 * max(missed, 0.0))
        return found

    @_equation("EQ-OPER-LIFT-003")
    def _program(
        self, sweep: Sweep, plan: Sequence[Sequence[float]], margin: Sequence[float]
    ) -> list[list[float]] | None:
        """Return the change of the plan that a quadratic program proposes.

        Limits that no allowed input can reach are left out.

        References:
            [EQ-OPER-LIFT-003]. The squares are bounded by one variable with a cone, and
            one variable measures how far limits are left.

        """
        m, steps = len(self.effort), self.horizon
        count = m * steps
        size = count + 2
        price = _PRICE * max(*self.state_weights, *self.input_weights)
        rows: list[list[float]] = []
        right: list[float] = []
        squares: list[tuple[list[float], float]] = []
        ranges = [
            max(b - v, v - a)
            for u in plan
            for v, (a, b) in zip(u, self.effort, strict=True)
        ]
        for k, (state, effects) in enumerate(
            zip(sweep.tube.states[1:], sweep.effects, strict=True), 1
        ):
            factor = self.final_weight if k == steps else 1.0
            for i, x in enumerate(state):
                line = [v for step in effects for v in step[i]]
                line += [0.0] * (size - len(line))
                weight = math.sqrt(factor * self.state_weights[i])
                if weight:
                    squares.append(
                        ([weight * v for v in line], weight * (x - self.target[i]))
                    )
                # What the tube and the time between the steps need.
                near = max(row[i] for row in sweep.gaps[k - 1 : k + 1])
                room = 1.02 * (sweep.tube.radii[k][i] + near) + margin[i]
                reach = math.fsum(
                    abs(v) * r for v, r in zip(line, ranges, strict=False)
                )
                low, high = self.limits[i]
                if x + reach > high - room:
                    rows.append([*line[:count], -1.0, 0.0])
                    right.append(high - room - x)
                if x - reach < low + room:
                    rows.append([*(-v for v in line[:count]), -1.0, 0.0])
                    right.append(x - low - room)
        for k, u in enumerate(plan):
            for j, v in enumerate(u):
                unit = [0.0] * size
                unit[k * m + j] = 1.0
                low, high = self.effort[j]
                rows.append(unit)
                right.append(high - v)
                rows.append([-a for a in unit])
                right.append(v - low)
                weight = math.sqrt(self.input_weights[j])
                squares.append(([weight * a for a in unit], weight * v))
        rows.append([0.0] * count + [-1.0, 0.0])
        right.append(0.0)
        # |r|^2 <= t as |(2 r, t - 1)| <= t + 1, in units of the present cost.
        scale = math.sqrt(math.fsum(b * b for _, b in squares)) or 1.0
        cones = [Cone("nonnegative", len(rows)), Cone("second_order", len(squares) + 2)]
        rows.append([0.0] * count + [0.0, -1.0])
        right.append(1.0)
        for line, value in squares:
            rows.append([-2.0 * v / scale for v in line])
            right.append(2.0 * value / scale)
        rows.append([0.0] * count + [0.0, -1.0])
        right.append(-1.0)
        cost = [0.0] * count + [price / scale**2, 1.0]
        outcome = solve_conic(cost, rows, right, cones, tolerance=1e-8)
        if outcome.x is None or not all(map(math.isfinite, outcome.x)):
            return None
        return [list(outcome.x[k * m : (k + 1) * m]) for k in range(steps)]
