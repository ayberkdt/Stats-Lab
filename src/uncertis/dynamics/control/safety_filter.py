"""Change a commanded input as little as needed to keep a limit.

A limit ``h(x) >= 0`` is kept for all times if ``h' >= -k h`` holds: far from the limit
the system may approach it, and at the limit it may not. The condition is linear in the
input, so the closest allowed input solves a small quadratic program.

References:
    [REF-AMES-ETAL-2017].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.control.structure import ControlAffineSystem
from uncertis.numerics.autodiff.forward import admath, value_and_gradient
from uncertis.numerics.optimize.convex.inequality_qp import solve_convex_qp

Limit = Callable[[Sequence[Any]], Any]


@dataclass(frozen=True)
class SafeInput:
    """The input that a safety filter lets through.

    Args:
        value: The input.
        changed: Whether it differs from the wanted one.
        values: The numbers ``h`` of all limits; negative ones are broken already.
        covered: Whether the guarantee holds from this state on. It does not if a limit
            is broken, or with a delay if the state approaches one too fast.

    References:
        [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is evaluated.

    """

    value: tuple[float, ...]
    changed: bool
    values: tuple[float, ...]
    covered: bool


class SafetyFilter:
    """A filter between a controller and a system that keeps limits.

    Args:
        system: The system ``x' = f(x) + sum_i u_i g_i(x)``, written with operators and
            ``admath``.
        limits: Functions ``h_j`` of the state that must not become negative.
        rate: The number ``k``. A large one acts late and hard.
        delay: How often a limit has to be differentiated until the input appears. For a
            limit of a position with a force as the input it is two. The filter then
            keeps ``h' + k h >= 0`` as well.
        uncertainty: Largest length of an unknown vector that is added to ``x'``, or the
            largest size of each of its entries.
        effort: Smallest and largest value of every input.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is evaluated.

    """

    @_equation("EQ-CTRL-SAFE-001")
    @_source("REF-AMES-ETAL-2017", where=None, relation="background")
    def __init__(
        self,
        system: ControlAffineSystem,
        limits: Sequence[Limit],
        *,
        rate: float,
        delay: int = 1,
        uncertainty: float | Sequence[float] = 0.0,
        effort: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        """Differentiate the limits along the motion as often as asked for.

        References:
            [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is evaluated.

        """
        self.system, self.rate = system, positive_real(rate, "rate")
        if not limits or not system.inputs:
            raise ValueError("a filter needs an input and a limit")
        self.uncertainty: float | tuple[float, ...]
        if isinstance(uncertainty, Sequence):
            sizes = self.uncertainty = tuple(map(float, uncertainty))
            if len(sizes) != system.dimension:
                raise ValueError("uncertainty must be one number, or one per state")
        else:
            self.uncertainty = float(uncertainty)
            sizes = (self.uncertainty,)
        if not all(math.isfinite(v) and v >= 0.0 for v in sizes):
            raise ValueError("uncertainty must not be negative")
        self.effort = None if effort is None else [tuple(map(float, e)) for e in effort]
        if self.effort is not None and len(self.effort) != len(system.inputs):
            raise ValueError("effort needs one pair per input")
        self.limits = [[h] for h in limits]
        for _ in range(integer_at_least(delay, "delay") - 1):
            for chain in self.limits:
                chain.append(self._raised(chain[-1]))

    @_equation("EQ-CTRL-SAFE-001")
    @_source("REF-AMES-ETAL-2017", where=None, relation="background")
    def _raised(self, limit: Limit) -> Limit:
        """Return a lower bound of ``h' + k h`` along the motion without an input.

        References:
            [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is evaluated.

        """

        @_equation("EQ-CTRL-SAFE-001")
        @_source("REF-AMES-ETAL-2017", where=None, relation="background")
        def raised(state: Sequence[Any]) -> Any:
            """Return the slowest change of the limit and a share of its value.

            References:
                [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is
                evaluated.

            """
            value, slope = value_and_gradient(limit, state)
            pairs = zip(slope, self._drift(state), strict=True)
            change = sum((a * v for a, v in pairs), self.rate * value)
            return change - self._loss(slope)

        return raised

    @_equation("EQ-CTRL-SAFE-001")
    @_source("REF-AMES-ETAL-2017", where=None, relation="background")
    def _loss(self, slope: Sequence[Any]) -> Any:
        """Return how fast the unknown vector can lower a function with a given slope.

        References:
            [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is evaluated.

        """
        if isinstance(self.uncertainty, tuple):
            pairs = zip(self.uncertainty, slope, strict=True)
            return sum((e * abs(v) for e, v in pairs if e), 0.0)
        if self.uncertainty == 0.0:
            return 0.0
        square = sum((v * v for v in slope), 0.0)
        return self.uncertainty * admath.sqrt(square) if square > 0.0 else 0.0

    @_equation("EQ-CTRL-SAFE-001")
    @_source("REF-AMES-ETAL-2017", where=None, relation="background")
    def _drift(self, state: Sequence[Any]) -> Sequence[Any]:
        """Return the motion without an input.

        References:
            [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is evaluated.

        """
        drift = self.system.drift
        return [0.0 * x for x in state] if drift is None else drift(state)

    @_equation("EQ-CTRL-SAFE-001")
    @_source("REF-AMES-ETAL-2017", where=None, relation="background")
    def __call__(self, state: Sequence[float], wanted: Sequence[float]) -> SafeInput:
        """Return the input closest to the wanted one that keeps all limits.

        Args:
            state: The state ``x``.
            wanted: The input of the controller.

        Raises:
            ArithmeticError: If no allowed input keeps all limits.
            ValueError: If an input acts on a limit earlier than ``delay`` says, or a
                number is not finite.

        References:
            [EQ-CTRL-SAFE-001], [REF-AMES-ETAL-2017]. No other equation is evaluated.

        """
        x = [float(v) for v in state]
        goal = [float(v) for v in wanted]
        finite_entries((x, goal), "the state and the wanted input")
        fields = [[float(v) for v in g(x)] for g in self.system.inputs]
        if len(goal) != len(fields):
            raise ValueError("wanted needs one number per input")
        drift = [float(v) for v in self._drift(x)]
        rows, levels, values, covered = [], [], [], True
        for chain in self.limits:
            for place, limit in enumerate(chain, 1):
                value, slope = value_and_gradient(limit, x)
                covered = covered and value >= 0.0
                if place == 1:
                    values.append(value)
                row = [
                    -math.fsum(a * b for a, b in zip(slope, g, strict=True))
                    for g in fields
                ]
                if place == len(chain):
                    room = math.fsum(a * b for a, b in zip(slope, drift, strict=True))
                    rows.append(row)
                    levels.append(room + self.rate * value - self._loss(slope))
                elif any(
                    abs(v) > 1e-12 * math.hypot(*slope) * math.hypot(*g)
                    for v, g in zip(row, fields, strict=True)
                ):
                    raise ValueError("an input acts on a limit earlier than delay says")
        for i, (low, high) in enumerate(self.effort or ()):
            unit = [float(i == j) for j in range(len(goal))]
            rows += [unit, [-v for v in unit]]
            levels += [high, -low]
        if all(
            math.fsum(a * u for a, u in zip(row, goal, strict=True)) <= b
            for row, b in zip(rows, levels, strict=True)
        ):
            return SafeInput(tuple(goal), False, tuple(values), covered)
        unit_matrix = [
            [float(i == j) for j in range(len(goal))] for i in range(len(goal))
        ]
        found = solve_convex_qp(
            unit_matrix,
            [-v for v in goal],
            inequality_jacobian=rows,
            inequality_rhs=levels,
        )
        if not found.converged or found.x is None:
            raise ArithmeticError("no allowed input keeps all limits")
        return SafeInput(tuple(found.x), True, tuple(values), covered)
