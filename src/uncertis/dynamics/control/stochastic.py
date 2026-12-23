"""Control of a whole distribution: chance constraints and covariance steering.

A linear system is driven by noise. Its state then has a mean and a covariance,
and both can be controlled: the mean by a planned control, the covariance by a
feedback on the noise that has already been seen. This module plans both at once.
Limits are kept with a given probability, and the spread of the final state can be
bounded ([EQ-CTL-STO-001]). The feedback is the linear-quadratic regulator plus a
correction that depends on the noise. In these variables the problem is a
second-order cone program, so its solution is the global optimum among the
policies considered ([EQ-CTL-STO-002]). Without constraints it is the regulator.

The probability of keeping a limit is computed for normal noise or, on request,
for every distribution with the same mean and covariance.

Main entry points:
    ``LinearStochasticSystem``: the model.
    ``ChanceConstraint``: a half space for the state or the control.
    ``steer_distribution``: the plan with its feedback and its risks.

Assumptions:
    Independent noise with zero mean; the state is observed exactly.

Common pitfalls:
    - ``risk`` belongs to all constraints together. By default it is distributed
      so that the cost becomes small ([EQ-CTL-STO-003]).
    - The bound of Boole behind the joint risk is conservative when limits are
      violated together.

References:
    [EQ-CTL-STO-001], [EQ-CTL-STO-002], [EQ-CTL-STO-003],
    [REF-OKAMOTO-GOLDSHTEIN-TSIOTRAS-2018],
    [REF-BLACKMORE-ONO-WILLIAMS-2011], [REF-CALAFIORE-ELGHAOUI-2006].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import mul
from statistics import NormalDist
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.control.riccati import divided, even, plus, times, transposed
from uncertis.dynamics.control.scaling import nearest_power
from uncertis.numerics.linalg.dense import cholesky_semidefinite
from uncertis.numerics.linalg.nonsymmetric import typical_sizes
from uncertis.numerics.optimize import Cone, solve_conic

__all__ = [
    "ChanceConstraint",
    "DistributionPlan",
    "LinearStochasticSystem",
    "steer_distribution",
]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Rows = Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class LinearStochasticSystem:
    """``x_(k+1) = A_k x_k + B_k u_k + r_k + D_k w_k`` with unit white noise ``w``.

    Attributes:
        transitions: ``A_k`` for every stage.
        controls: ``B_k`` for every stage.
        noises: ``D_k`` for every stage; ``D_k D_k'`` is the noise covariance.
        mean: Mean of the first state.
        covariance: Covariance of the first state.
        offsets: ``r_k``; zero by default.

    References:
        [EQ-CTL-STO-001].

    """

    transitions: Sequence[Rows]
    controls: Sequence[Rows]
    noises: Sequence[Rows]
    mean: Sequence[float]
    covariance: Rows
    offsets: Sequence[Sequence[float]] | None = None

    @_equation("EQ-CTL-STO-001")
    def __post_init__(self) -> None:
        """Check the shapes.

        Raises:
            ValueError: If they do not fit.

        References:
            [EQ-CTL-STO-001]. No equation is evaluated.

        """
        n, stages = len(self.mean), len(self.transitions)
        if not n or not stages:
            raise ValueError("the system needs a state and at least one stage")
        if len(self.controls) != stages or len(self.noises) != stages:
            raise ValueError(
                "transitions, controls and noises need one entry per stage"
            )
        m = len(self.controls[0][0])
        for a, b, d in zip(self.transitions, self.controls, self.noises, strict=True):
            if (
                len(a) != n
                or any(len(row) != n for row in a)
                or len(b) != n
                or any(len(row) != m for row in b)
                or len(d) != n
            ):
                raise ValueError("a matrix has the wrong shape")
        if len(self.covariance) != n or any(len(row) != n for row in self.covariance):
            raise ValueError("covariance has the wrong shape")
        if self.offsets is not None and (
            len(self.offsets) != stages or any(len(r) != n for r in self.offsets)
        ):
            raise ValueError("offsets needs one vector per stage")


@dataclass(frozen=True, slots=True)
class ChanceConstraint:
    """``normal'x_k <= limit`` or ``normal'u_k <= limit`` with high probability.

    Attributes:
        stage: ``k``; states run from 0 to ``N``, controls to ``N - 1``.
        normal: The normal vector of the half space.
        limit: The limit.
        on: ``"state"`` or ``"control"``.

    References:
        [EQ-CTL-STO-001].

    """

    stage: int
    normal: Sequence[float]
    limit: float
    on: Literal["state", "control"] = "state"


@dataclass(frozen=True, slots=True)
class DistributionPlan:
    """A planned control with a feedback and the resulting distributions.

    The control is ``u_k = v_k + F_k (x_k - m_k) + sum_j G_(k,j) y_(k-j)``. Here
    ``y`` is the deviation that the regulator ``F`` alone would give:
    ``y_0 = x_0 - m_0``, ``y_(k+1) = (A_k + B_k F_k) y_k + D_k w_k``, and the noise
    ``D_k w_k = x_(k+1) - A_k x_k - B_k u_k - r_k`` is known one stage later.

    Attributes:
        means: Mean state at every stage.
        controls: ``v_k``.
        feedback: ``F_k``.
        corrections: ``G_(k,j)`` for every stage and every lag ``j``.
        covariances: Covariance of the state at every stage.
        control_covariances: Covariance of the control at every stage.
        cost: The expected cost.
        risks: Probability with which each constraint is violated, by the chosen
            law.
        allowed: The part of the joint risk that each constraint was given.

    References:
        [EQ-CTL-STO-001], [EQ-CTL-STO-002].

    """

    means: tuple[Vector, ...]
    controls: tuple[Vector, ...]
    feedback: tuple[Matrix, ...]
    corrections: tuple[tuple[Matrix, ...], ...]
    covariances: tuple[Matrix, ...] = field(repr=False)
    control_covariances: tuple[Matrix, ...] = field(repr=False)
    cost: float
    risks: Vector
    allowed: Vector

    @property
    @_equation("EQ-CTL-STO-003")
    def joint_risk(self) -> float:
        """Return an upper bound of the probability of any violation.

        References:
            [EQ-CTL-STO-003]. The inequality of Boole.

        """
        return math.fsum(self.risks)

    @_equation("EQ-CTL-STO-001")
    def simulate(
        self,
        system: LinearStochasticSystem,
        first: Sequence[float],
        noise: Sequence[Sequence[float]],
    ) -> tuple[tuple[Vector, ...], tuple[Vector, ...]]:
        """Return states and controls for one realization of the noise.

        Args:
            system: The system of the plan.
            first: The first state.
            noise: ``w_k`` for every stage.

        References:
            [EQ-CTL-STO-001]. The policy uses only what it has observed.

        """
        x = [float(v) for v in first]
        seen = [[a - b for a, b in zip(x, self.means[0], strict=True)]]
        states, used = [tuple(x)], []
        for k, w in enumerate(noise):
            away = [a - b for a, b in zip(x, self.means[k], strict=True)]
            parts = [_applied(self.feedback[k], away)]
            parts += [
                _applied(gain, seen[k - lag])
                for lag, gain in enumerate(self.corrections[k])
            ]
            u = [math.fsum(v) for v in zip(self.controls[k], *parts, strict=True)]
            kick = _applied(system.noises[k], w)
            shift = [0.0] * len(x) if system.offsets is None else system.offsets[k]
            a, b = system.transitions[k], system.controls[k]
            x = [
                math.fsum(v)
                for v in zip(_applied(a, x), _applied(b, u), shift, kick, strict=True)
            ]
            pushed = _applied(b, _applied(self.feedback[k], seen[k]))
            seen.append(
                [
                    math.fsum(v)
                    for v in zip(_applied(a, seen[k]), pushed, kick, strict=True)
                ]
            )
            states.append(tuple(x))
            used.append(tuple(u))
        return tuple(states), tuple(used)


@_equation("EQ-CTL-STO-001")
def _applied(a: Rows, x: Sequence[float]) -> list[float]:
    """Return the product of a matrix and a vector.

    References:
        [EQ-CTL-STO-001]. No equation of its own is evaluated.

    """
    return [math.fsum(map(mul, row, x)) for row in a]


@_equation("EQ-CTL-OCP-002")
def _scaled(a: Rows, rows: Vector, columns: Vector) -> list[list[float]]:
    """Return ``a_ij c_j / r_i``.

    References:
        [EQ-CTL-OCP-002]. A matrix in other units.

    """
    return [
        [float(v) * c / r for v, c in zip(row, columns, strict=True)]
        for row, r in zip(a, rows, strict=True)
    ]


@dataclass(frozen=True, slots=True)
class _Units:
    """Sizes of states, controls and cost, as powers of two.

    References:
        [EQ-CTL-OCP-002].

    """

    states: Vector
    controls: Vector
    cost: float

    @classmethod
    @_equation("EQ-CTL-OCP-002")
    def of(
        cls,
        system: LinearStochasticSystem,
        weights: tuple[Rows, Rows, Rows | None],
        target: Sequence[float] | None,
    ) -> _Units:
        """Return the largest means and deviations that the regulator alone gives.

        References:
            [EQ-CTL-OCP-002]. Mean and covariance are propagated.

        """
        n, m = len(system.mean), len(system.controls[0][0])
        mean = [float(v) for v in system.mean]
        cover: Rows = system.covariance
        top = [abs(float(v)) for v in target] if target is not None else [0.0] * n
        used = [0.0] * m
        gains = _regulator(system, *weights)
        for k in range(len(gains) + 1):
            top = [
                max(old, abs(v) + math.sqrt(max(cover[i][i], 0.0)))
                for i, (old, v) in enumerate(zip(top, mean, strict=True))
            ]
            if k == len(gains):
                break
            gain, a, b = gains[k], system.transitions[k], system.controls[k]
            spread = times(times(gain, cover), transposed(gain))
            used = [
                max(old, abs(v) + math.sqrt(max(spread[j][j], 0.0)))
                for j, (old, v) in enumerate(
                    zip(used, _applied(gain, mean), strict=True)
                )
            ]
            closed = plus(a, times(b, gain))
            shift = [0.0] * n if system.offsets is None else system.offsets[k]
            mean = [v + r for v, r in zip(_applied(closed, mean), shift, strict=True)]
            noise = system.noises[k]
            cover = plus(
                times(times(closed, cover), transposed(closed)),
                times(noise, transposed(noise)),
            )
        states = tuple(map(nearest_power, typical_sizes(top, system.transitions[0])))
        for j in range(m):
            if used[j] == 0.0:
                used[j] = min(
                    (
                        states[i] / abs(b[i][j])
                        for b in system.controls
                        for i in range(n)
                        if b[i][j] != 0.0
                    ),
                    default=1.0,
                )
        controls = tuple(map(nearest_power, used))
        cost = max(
            abs(w) * a * b
            for weight, sizes in zip(
                weights, (states, controls, states), strict=True
            )
            if weight is not None
            for row, a in zip(weight, sizes, strict=True)
            for w, b in zip(row, sizes, strict=True)
        )
        return cls(states, controls, nearest_power(cost))

    @_equation("EQ-CTL-OCP-002")
    def system(self, given: LinearStochasticSystem) -> LinearStochasticSystem:
        """Return the system for the divided variables.

        References:
            [EQ-CTL-OCP-002]. Every matrix is written in the new units.

        """
        x, u = self.states, self.controls
        inverse = tuple(1.0 / v for v in x)
        return LinearStochasticSystem(
            transitions=[_scaled(a, x, x) for a in given.transitions],
            controls=[_scaled(b, x, u) for b in given.controls],
            noises=[_scaled(d, x, (1.0,) * len(d[0])) for d in given.noises],
            mean=[float(v) / s for v, s in zip(given.mean, x, strict=True)],
            covariance=_scaled(given.covariance, x, inverse),
            offsets=None
            if given.offsets is None
            else [
                [float(v) / s for v, s in zip(r, x, strict=True)] for r in given.offsets
            ],
        )

    @_equation("EQ-CTL-OCP-002")
    def weight(self, given: Rows | None, sizes: Vector) -> list[list[float]] | None:
        """Return the weight of a cost for the divided variables.

        References:
            [EQ-CTL-OCP-002]. A quadratic form in the new units.

        """
        if given is None:
            return None
        return _scaled(given, tuple(self.cost / s for s in sizes), sizes)

    @_equation("EQ-CTL-OCP-002")
    def limit(
        self, normal: Sequence[float], limit: float, on: str
    ) -> tuple[Vector, float]:
        """Return a half space or a direction with a normal vector near one.

        References:
            [EQ-CTL-OCP-002]. Both sides are divided by the same number.

        """
        sizes = self.states if on == "state" else self.controls
        away = [float(a) * s for a, s in zip(normal, sizes, strict=True)]
        size = nearest_power(max(map(abs, away)))
        return tuple(a / size for a in away), float(limit) / size

    @_equation("EQ-CTL-OCP-002")
    def restored(self, plan: DistributionPlan) -> DistributionPlan:
        """Return a plan in the units of the user.

        References:
            [EQ-CTL-OCP-002]. The change of units is exact.

        """
        x, u = self.states, self.controls
        back_x, back_u = tuple(1.0 / v for v in x), tuple(1.0 / v for v in u)

        @_equation("EQ-CTL-OCP-002")
        def matrix(a: Rows, rows: Vector, columns: Vector) -> Matrix:
            """Return a matrix with new units as tuples.

            References:
                [EQ-CTL-OCP-002]. A change of units.

            """
            return tuple(map(tuple, _scaled(a, rows, columns)))

        return DistributionPlan(
            means=tuple(
                tuple(v * s for v, s in zip(row, x, strict=True)) for row in plan.means
            ),
            controls=tuple(
                tuple(v * s for v, s in zip(row, u, strict=True))
                for row in plan.controls
            ),
            feedback=tuple(matrix(a, back_u, back_x) for a in plan.feedback),
            corrections=tuple(
                tuple(matrix(a, back_u, back_x) for a in line)
                for line in plan.corrections
            ),
            covariances=tuple(matrix(a, back_x, x) for a in plan.covariances),
            control_covariances=tuple(
                matrix(a, back_u, u) for a in plan.control_covariances
            ),
            cost=plan.cost * self.cost,
            risks=plan.risks,
            allowed=plan.allowed,
        )


@_equation("EQ-CTL-STO-002")
def _regulator(
    system: LinearStochasticSystem,
    state_cost: Rows,
    control_cost: Rows,
    terminal_cost: Rows | None,
) -> list[Matrix]:
    """Return the gains ``F_k`` of the linear-quadratic regulator.

    References:
        [EQ-CTL-STO-002]. The Riccati recursion runs backwards.

    """
    n = len(system.mean)
    value: Rows = (
        [[0.0] * n for _ in range(n)] if terminal_cost is None else terminal_cost
    )
    gains: list[Matrix] = []
    for a, b in zip(
        reversed(system.transitions), reversed(system.controls), strict=True
    ):
        turned = times(transposed(b), value)
        gain = divided(plus(control_cost, times(turned, b)), times(turned, a))
        feedback = tuple(tuple(-v for v in row) for row in gain)
        closed = plus(a, times(b, feedback))
        value = plus(state_cost, even(times(times(transposed(a), value), closed)))
        gains.append(feedback)
    gains.reverse()
    return gains


class _Layout:
    """The state and control as linear functions of the unknowns.

    The unknowns are the bound ``t`` of the root of the cost, ``v_k`` and the
    entries of the corrections ``G_(k,j)``. The deviation of a state is a linear
    function of the unit noise, whose coefficients are linear in the ``G_(k,j)``.

    References:
        [EQ-CTL-STO-002].

    """

    @_equation("EQ-CTL-STO-002")
    def __init__(
        self, system: LinearStochasticSystem, feedback: Sequence[Matrix], memory: int
    ) -> None:
        """Propagate means and deviations.

        References:
            [EQ-CTL-STO-002]. Every quantity is a constant plus a combination of
            the unknowns.

        """
        n, stages = len(system.mean), len(system.transitions)
        m = len(system.controls[0][0])
        self.n, self.m, self.stages = n, m, stages
        self.feedback = feedback
        self.starts = []
        self.size = 1
        for k in range(stages):
            self.starts.append(self.size)
            self.size += m + m * n * min(k + 1, memory)
        self.memory = memory
        root = cholesky_semidefinite(
            tuple(tuple(map(float, r)) for r in system.covariance)
        )
        widths = [n, *(len(d[0]) for d in system.noises)]
        self.width = sum(widths)
        # Deviation y_k of the regulated process in terms of the unit noise.
        free = [[0.0] * self.width for _ in range(n)]
        for i in range(n):
            free[i][:n] = root[i]
        self.free = [free]
        self.closed = [
            plus(a, times(b, gain))
            for a, b, gain in zip(
                system.transitions, system.controls, feedback, strict=True
            )
        ]
        at = n
        for move, d, width in zip(self.closed, system.noises, widths[1:], strict=True):
            fresh = [list(row) for row in times(move, self.free[-1])]
            for i in range(n):
                for j in range(width):
                    fresh[i][at + j] += float(d[i][j])
            at += width
            self.free.append(fresh)
        # Means follow the open system, deviations the regulated one.
        self.mean_level = [[float(v) for v in system.mean]]
        self.mean_effect: list[dict[int, Matrix]] = [{}]
        self.effect: list[dict[int, Matrix]] = [{}]
        for k, (a, b) in enumerate(
            zip(system.transitions, system.controls, strict=True)
        ):
            shift = [0.0] * n if system.offsets is None else system.offsets[k]
            self.mean_level.append(
                [
                    v + float(r)
                    for v, r in zip(
                        _applied(a, self.mean_level[-1]), shift, strict=True
                    )
                ]
            )
            own = tuple(tuple(map(float, row)) for row in b)
            pairs: tuple[tuple[list[dict[int, Matrix]], Rows], ...] = (
                (self.mean_effect, a),
                (self.effect, self.closed[k]),
            )
            for table, matrix in pairs:
                carried = {j: times(matrix, effect) for j, effect in table[-1].items()}
                carried[k] = own
                table.append(carried)

    @_equation("EQ-CTL-STO-002")
    def plan_place(self, stage: int, i: int) -> int:
        """Return the place of ``v_k[i]`` among the unknowns.

        References:
            [EQ-CTL-STO-002]. No equation is evaluated.

        """
        return self.starts[stage] + i

    @_equation("EQ-CTL-STO-002")
    def gain_place(self, stage: int, lag: int, i: int, j: int) -> int:
        """Return the place of ``G_(k,lag)[i][j]`` among the unknowns.

        References:
            [EQ-CTL-STO-002]. No equation is evaluated.

        """
        return self.starts[stage] + self.m + (lag * self.m + i) * self.n + j

    @_equation("EQ-CTL-STO-002")
    def lags(self, stage: int) -> range:
        """Return the lags of the correction at a stage.

        References:
            [EQ-CTL-STO-002]. No equation is evaluated.

        """
        return range(min(stage + 1, self.memory))

    @_equation("EQ-CTL-STO-002")
    def mean(
        self, stage: int, normal: Sequence[float], on: str
    ) -> tuple[float, dict[int, float]]:
        """Return the mean of ``a'x_k`` or ``a'u_k`` as constant and coefficients.

        References:
            [EQ-CTL-STO-002]. The mean is linear in the ``v_j``.

        """
        if on == "control":
            return 0.0, {
                self.plan_place(stage, i): float(c) for i, c in enumerate(normal) if c
            }
        row: dict[int, float] = {}
        for j, effect in self.mean_effect[stage].items():
            for i in range(self.m):
                value = math.fsum(c * effect[r][i] for r, c in enumerate(normal))
                if value:
                    row[self.plan_place(j, i)] = value
        return math.fsum(map(mul, normal, self.mean_level[stage])), row

    @_equation("EQ-CTL-STO-002")
    def spread(
        self, stage: int, normal: Sequence[float], on: str
    ) -> tuple[list[float], dict[int, list[float]]]:
        """Return the deviation of ``a'x_k`` or ``a'u_k`` over the unit noise.

        Returns:
            The constant row and, for every entry of a correction, its row.

        References:
            [EQ-CTL-STO-002]. The deviation is linear in the corrections.

        """
        if on == "control":
            seen = [
                math.fsum(
                    c * row[j]
                    for c, row in zip(normal, self.feedback[stage], strict=True)
                )
                for j in range(self.n)
            ]
            base, rows = self.spread(stage, seen, "state")
            self._insert(rows, stage, normal)
            return base, rows
        base = [
            math.fsum(
                c * row[k] for c, row in zip(normal, self.free[stage], strict=True)
            )
            for k in range(self.width)
        ]
        rows = {}
        for s, effect in self.effect[stage].items():
            self._insert(
                rows,
                s,
                [
                    math.fsum(c * effect[r][i] for r, c in enumerate(normal))
                    for i in range(self.m)
                ],
            )
        return base, rows

    @_equation("EQ-CTL-STO-002")
    def _insert(
        self, rows: dict[int, list[float]], stage: int, weights: Sequence[float]
    ) -> None:
        """Insert the rows of ``weights' sum_j G_(k,j) y_(k-j)``.

        References:
            [EQ-CTL-STO-002]. One row for every entry of the corrections.

        """
        for i, value in enumerate(weights):
            if value:
                for lag in self.lags(stage):
                    for j in range(self.n):
                        rows[self.gain_place(stage, lag, i, j)] = [
                            value * v for v in self.free[stage - lag][j]
                        ]


@_equation("EQ-CTL-STO-001")
@_equation("EQ-CTL-STO-002")
@_equation("EQ-CTL-STO-003")
@_source("REF-OKAMOTO-GOLDSHTEIN-TSIOTRAS-2018", where=None, relation="background")
@_source("REF-BLACKMORE-ONO-WILLIAMS-2011", where=None, relation="background")
@_source("REF-CALAFIORE-ELGHAOUI-2006", where=None, relation="background")
def steer_distribution(
    system: LinearStochasticSystem,
    state_cost: Rows,
    control_cost: Rows,
    *,
    terminal_cost: Rows | None = None,
    constraints: Sequence[ChanceConstraint] = (),
    risk: float = 0.05,
    law: Literal["normal", "any"] = "normal",
    terminal_mean: Sequence[float] | None = None,
    terminal_spread: Sequence[tuple[Sequence[float], float]] = (),
    memory: int = 1,
    allocations: int = 5,
    tolerance: float = 1e-8,
) -> DistributionPlan:
    """Plan the mean and the covariance of a linear system.

    The expected cost ``E sum_k x_k'Q x_k + u_k'R u_k + x_N'Q_N x_N`` is minimized.

    Args:
        system: The system.
        state_cost: ``Q``, nonnegative.
        control_cost: ``R``, positive.
        terminal_cost: ``Q_N``; zero by default.
        constraints: Half spaces that hold together with the probability
            ``1 - risk``.
        risk: The joint risk.
        law: ``"normal"`` for normal noise, ``"any"`` for every noise with these
            covariances.
        terminal_mean: Required mean of the last state.
        terminal_spread: Pairs of a direction ``a`` and the largest standard
            deviation of ``a'x_N``.
        memory: Number of values of ``y`` that the correction uses. The number of
            stages gives the optimum over all policies that are affine in the
            noise; one is usually close to it.
        allocations: Rounds in which the joint risk is distributed anew; zero
            keeps equal parts.
        tolerance: Tolerance of the cone program.

    Returns:
        The plan.

    Raises:
        ValueError: If no policy of this form satisfies the constraints or an
            argument is out of range.

    Equation:
        [EQ-CTL-STO-001], [EQ-CTL-STO-002], [EQ-CTL-STO-003].

    References:
        [EQ-CTL-STO-001], [EQ-CTL-STO-002], [EQ-CTL-STO-003],
        [REF-OKAMOTO-GOLDSHTEIN-TSIOTRAS-2018],
        [REF-BLACKMORE-ONO-WILLIAMS-2011], [REF-CALAFIORE-ELGHAOUI-2006].

    """
    if not 0.0 < risk < 0.5:
        raise ValueError("risk must lie between zero and one half")
    if law not in ("normal", "any"):
        raise ValueError("law must be 'normal' or 'any'")
    integer_at_least(allocations, "allocations", minimum=0)
    integer_at_least(memory, "memory")
    stages, m = len(system.transitions), len(system.controls[0][0])
    for item in constraints:
        last = stages if item.on == "state" else stages - 1
        wanted = len(system.mean) if item.on == "state" else m
        if not 0 <= item.stage <= last or len(item.normal) != wanted:
            raise ValueError("a constraint does not fit the system")
    # From here on nothing has a unit, so that no tolerance depends on one.
    units = _Units.of(system, (state_cost, control_cost, terminal_cost), terminal_mean)
    system = units.system(system)
    weights = (
        units.weight(state_cost, units.states) or [],
        units.weight(control_cost, units.controls) or [],
        units.weight(terminal_cost, units.states),
    )
    limits = [
        ChanceConstraint(c.stage, *units.limit(c.normal, c.limit, c.on), c.on)
        for c in constraints
    ]
    ends = [units.limit(a, limit, "state") for a, limit in terminal_spread]
    target = (
        None
        if terminal_mean is None
        else [float(v) / s for v, s in zip(terminal_mean, units.states, strict=True)]
    )
    layout = _Layout(system, _regulator(system, *weights), memory)
    parts = [risk / len(constraints)] * len(constraints) if constraints else []
    fixed = _fixed_rows(layout, *weights)
    plan: DistributionPlan | None = None
    for round_number in range(allocations + 1):
        fresh = _solved_plan(
            system,
            layout,
            fixed,
            weights,
            limits,
            parts,
            law,
            target,
            ends,
            tolerance,
        )
        if fresh is None:
            if plan is None:
                raise ValueError("no policy of this form satisfies the constraints")
            break
        done = plan is not None and plan.cost - fresh.cost <= 1e-7 * abs(fresh.cost)
        if plan is None or fresh.cost <= plan.cost:
            plan = fresh
        if done or not constraints or round_number == allocations:
            break
        # Constraints that do not use their part give most of it to the others.
        active = [r > 0.98 * p for r, p in zip(fresh.risks, parts, strict=True)]
        if not any(active) or all(active):
            break
        kept = [
            p if a else 0.3 * p + 0.7 * min(r, p)
            for a, r, p in zip(active, fresh.risks, parts, strict=True)
        ]
        more = (risk - math.fsum(kept)) / sum(active)
        parts = [p + more if a else p for a, p in zip(active, kept, strict=True)]
    assert plan is not None
    return units.restored(plan)


_Sparse = tuple[list[float], list[dict[int, float]]]


@_equation("EQ-CTL-STO-002")
def _fixed_rows(
    layout: _Layout, state_cost: Rows, control_cost: Rows, terminal_cost: Rows | None
) -> _Sparse:
    """Return the vector whose norm is the root of the expected cost.

    References:
        [EQ-CTL-STO-002]. Means and deviations are multiplied by roots of the
        weights.

    """
    constants: list[float] = []
    rows: list[dict[int, float]] = []
    weights = []
    for k in range(layout.stages + 1):
        weight = state_cost if k < layout.stages else terminal_cost
        if weight is not None:
            weights.append((k, "state", weight))
        if k < layout.stages:
            weights.append((k, "control", control_cost))
    for k, on, weight in weights:
        root = cholesky_semidefinite(tuple(tuple(map(float, row)) for row in weight))
        for normal in transposed(root):
            if not any(normal):
                continue
            level, coefficients = layout.mean(k, normal, on)
            constants.append(level)
            rows.append(coefficients)
            base, spreads = layout.spread(k, normal, on)
            for i in range(layout.width):
                line = {place: row[i] for place, row in spreads.items() if row[i]}
                if base[i] or line:
                    constants.append(base[i])
                    rows.append(line)
    return constants, rows


@_equation("EQ-CTL-STO-001")
@_source("REF-CALAFIORE-ELGHAOUI-2006", where=None, relation="background")
def _margin(part: float, law: str) -> float:
    """Return the number of standard deviations that a risk requires.

    References:
        [EQ-CTL-STO-001], [REF-CALAFIORE-ELGHAOUI-2006].

    """
    if law == "any":
        return math.sqrt((1.0 - part) / part)
    return -NormalDist().inv_cdf(part)


@_equation("EQ-CTL-STO-001")
@_source("REF-CALAFIORE-ELGHAOUI-2006", where=None, relation="background")
def _violation(margin: float, law: str) -> float:
    """Return the risk that belongs to a number of standard deviations.

    References:
        [EQ-CTL-STO-001], [REF-CALAFIORE-ELGHAOUI-2006].

    """
    if law == "any":
        return 1.0 / (1.0 + margin * margin) if margin > 0.0 else 1.0
    return 0.5 * math.erfc(margin / math.sqrt(2.0))


@_equation("EQ-CTL-STO-001")
@_equation("EQ-CTL-STO-002")
def _solved_plan(
    system: LinearStochasticSystem,
    layout: _Layout,
    fixed: _Sparse,
    weights: tuple[Rows, Rows, Rows | None],
    constraints: Sequence[ChanceConstraint],
    parts: Sequence[float],
    law: str,
    terminal_mean: Sequence[float] | None,
    terminal_spread: Sequence[tuple[Sequence[float], float]],
    tolerance: float,
) -> DistributionPlan | None:
    """Solve the cone program for given risks of the constraints.

    Returns:
        ``None`` if the program has no solution.

    Equation:
        [EQ-CTL-STO-001], [EQ-CTL-STO-002].

    References:
        [EQ-CTL-STO-001], [EQ-CTL-STO-002]. Every chance constraint is one
        second-order cone.

    """
    size = layout.size
    matrix: list[list[float]] = []
    right: list[float] = []
    cones: list[Cone] = []

    @_equation("EQ-CTL-STO-002")
    def append(level: float, coefficients: dict[int, float]) -> None:
        """Append one row ``level + coefficients'x`` of a cone.

        References:
            [EQ-CTL-STO-002]. No equation of its own is evaluated.

        """
        line = [0.0] * size
        for place, value in coefficients.items():
            line[place] = -value
        matrix.append(line)
        right.append(level)

    append(0.0, {0: 1.0})
    for level, coefficients in zip(*fixed, strict=True):
        append(level, coefficients)
    cones.append(Cone("second_order", 1 + len(fixed[0])))
    demands: list[tuple[int, Sequence[float], str, float, float, bool]] = [
        (c.stage, c.normal, c.on, float(c.limit), _margin(p, law), True)
        for c, p in zip(constraints, parts, strict=True)
    ]
    demands += [
        (layout.stages, a, "state", float(limit), 1.0, False)
        for a, limit in terminal_spread
    ]
    places: list[tuple[int, int]] = []
    for stage, normal, on, limit, margin, with_mean in demands:
        level, coefficients = 0.0, {}
        if with_mean:
            level, coefficients = layout.mean(stage, normal, on)
        base, spreads = layout.spread(stage, normal, on)
        append(limit - level, {k: -v for k, v in coefficients.items()})
        count = 1
        for i in range(layout.width):
            line = {place: margin * row[i] for place, row in spreads.items() if row[i]}
            if base[i] or line:
                append(margin * base[i], line)
                count += 1
        places.append((len(right) - count, count))
        cones.append(Cone("second_order", count))
    equality: list[list[float]] = []
    levels: list[float] = []
    if terminal_mean is not None:
        for i, value in enumerate(terminal_mean):
            normal = [float(i == j) for j in range(layout.n)]
            level, coefficients = layout.mean(layout.stages, normal, "state")
            whole = [0.0] * size
            for place, v in coefficients.items():
                whole[place] = v
            equality.append(whole)
            levels.append(float(value) - level)
    for _ in range(4):
        outcome = solve_conic(
            [1.0, *([0.0] * (size - 1))],
            matrix,
            right,
            cones,
            equality=equality,
            level=levels,
            tolerance=tolerance,
        )
        if (
            outcome.status in ("primal_infeasible", "dual_infeasible")
            or max(outcome.residual, outcome.gap) > 1e-4
        ):
            return None
        plan = _described(system, layout, outcome.x, weights, constraints, parts, law)
        if _is_kept(plan, terminal_mean, terminal_spread):
            return plan
        # Where the best spread at a limit is zero, the errors of the solver decide
        # about the risk. The limit moves by a little more than these errors.
        for first, count in places:
            room, *spread = (
                right[k] - math.fsum(map(mul, matrix[k], outcome.x))
                for k in range(first, first + count)
            )
            missing = math.hypot(*spread) - room
            if missing > -tolerance:
                right[first] -= 2.0 * max(missing, 0.0) + 10.0 * tolerance
    return None


@_equation("EQ-CTL-STO-001")
def _is_kept(
    plan: DistributionPlan,
    terminal_mean: Sequence[float] | None,
    terminal_spread: Sequence[tuple[Sequence[float], float]],
) -> bool:
    """Return whether a plan satisfies what was demanded.

    The distributions follow from the policy alone, so this does not rely on the
    solver of the cone program.

    References:
        [EQ-CTL-STO-001]. Risks, mean and deviations are compared.

    """
    slack = 1e-5
    risks = zip(plan.risks, plan.allowed, strict=True)
    if any(risk > part * (1.0 + slack) for risk, part in risks):
        return False
    if terminal_mean is not None and any(
        abs(a - b) > slack for a, b in zip(plan.means[-1], terminal_mean, strict=True)
    ):
        return False
    cover = plan.covariances[-1]
    return all(
        math.fsum(map(mul, _applied(cover, a), a)) <= (limit * (1.0 + slack)) ** 2
        for a, limit in terminal_spread
    )


@_equation("EQ-CTL-STO-001")
def _described(
    system: LinearStochasticSystem,
    layout: _Layout,
    x: Sequence[float],
    weights: tuple[Rows, Rows, Rows | None],
    constraints: Sequence[ChanceConstraint],
    parts: Sequence[float],
    law: str,
) -> DistributionPlan:
    """Return distributions, cost and risks for given unknowns.

    References:
        [EQ-CTL-STO-001]. All quantities follow from the policy alone.

    """
    n, m, stages = layout.n, layout.m, layout.stages
    plans = [tuple(x[layout.plan_place(k, i)] for i in range(m)) for k in range(stages)]
    corrections = [
        tuple(
            tuple(
                tuple(x[layout.gain_place(k, lag, i, j)] for j in range(n))
                for i in range(m)
            )
            for lag in layout.lags(k)
        )
        for k in range(stages)
    ]
    means = [tuple(map(float, system.mean))]
    roots: list[Rows] = [layout.free[0]]
    control_roots: list[Rows] = []
    for k, (a, b) in enumerate(zip(system.transitions, system.controls, strict=True)):
        shift = [0.0] * n if system.offsets is None else system.offsets[k]
        means.append(
            tuple(
                math.fsum((*map(mul, row, means[-1]), *map(mul, other, plans[k]), r))
                for row, other, r in zip(a, b, shift, strict=True)
            )
        )
        used: Rows = [[0.0] * layout.width for _ in range(m)]
        for lag, gain in enumerate(corrections[k]):
            used = plus(used, times(gain, layout.free[k - lag]))
        control_roots.append(plus(used, times(layout.feedback[k], roots[-1])))
        # Both processes get the same noise.
        noise = plus(layout.free[k + 1], times(layout.closed[k], layout.free[k]), -1.0)
        roots.append(
            plus(plus(times(layout.closed[k], roots[-1]), times(b, used)), noise)
        )
    covariances = [times(root, transposed(root)) for root in roots]
    control_covariances = [times(root, transposed(root)) for root in control_roots]
    terms = []
    for k in range(stages + 1):
        weight = weights[0] if k < stages else weights[2]
        if weight is not None:
            terms.append(_expected(weight, means[k], covariances[k]))
        if k < stages:
            terms.append(_expected(weights[1], plans[k], control_covariances[k]))
    risks = []
    for item in constraints:
        state = item.on == "state"
        center = means[item.stage] if state else plans[item.stage]
        cover = covariances[item.stage] if state else control_covariances[item.stage]
        room = item.limit - math.fsum(map(mul, item.normal, center))
        spread = math.sqrt(
            max(
                0.0,
                math.fsum(
                    a * math.fsum(map(mul, row, item.normal))
                    for a, row in zip(item.normal, cover, strict=True)
                ),
            )
        )
        if spread == 0.0:
            risks.append(0.0 if room >= 0.0 else 1.0)
        else:
            risks.append(_violation(room / spread, law))
    return DistributionPlan(
        means=tuple(means),
        controls=tuple(plans),
        feedback=tuple(layout.feedback),
        corrections=tuple(corrections),
        covariances=tuple(covariances),
        control_covariances=tuple(control_covariances),
        cost=math.fsum(terms),
        risks=tuple(risks),
        allowed=tuple(parts),
    )


@_equation("EQ-CTL-STO-001")
def _expected(weight: Rows, mean: Sequence[float], covariance: Rows) -> float:
    """Return ``E z'W z`` from the mean and covariance of ``z``.

    References:
        [EQ-CTL-STO-001]. ``m'W m + trace(W C)``.

    """
    return math.fsum(
        w * (mean[i] * mean[j] + covariance[i][j])
        for i, row in enumerate(weight)
        for j, w in enumerate(row)
        if w
    )
