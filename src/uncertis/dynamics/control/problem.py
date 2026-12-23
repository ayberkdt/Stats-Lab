"""Statement of a continuous optimal control problem.

The same statement serves the direct method (collocation) and the indirect method
(the conditions of Pontryagin), so that one checks the other.

Main entry points:
    ``OptimalControlProblem``: dynamics, cost, constraints and duration.

Assumptions:
    Every function is written with operators and
    :class:`~uncertis.numerics.admath`; it is recorded once.

Common pitfalls:
    - A parameter to be optimized is a state with the rate zero and a free first
      value; that case is not covered, because the first state is given.

References:
    [EQ-CTL-OCP-001], [REF-BRYSON-HO-1975], [REF-BETTS-2010].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.graph import Program, trace_program

__all__ = ["OptimalControlProblem"]

Rate = Callable[[Any, Sequence[Any], Sequence[Any]], Sequence[Any]]
Cost = Callable[[Any, Sequence[Any], Sequence[Any]], Any]


@dataclass(frozen=True, slots=True)
class OptimalControlProblem:
    """Minimize ``phi(T, x(T)) + int_0^T L(t, x, u) dt`` for ``x' = f(t, x, u)``.

    Attributes:
        dynamics: ``f(t, x, u)``.
        initial: The first state ``x(0)``.
        controls: Number of controls.
        duration: ``T``, or an interval for a free final time.
        running_cost: ``L(t, x, u)``; zero by default.
        terminal_cost: ``phi(T, x)``; zero by default.
        terminal_constraint: Functions of ``(T, x)`` that vanish at the end.
        path_constraint: Functions ``g(t, x, u)`` that may not be positive.
        control_bounds: An interval for each control.
        state_bounds: An interval for each state.

    References:
        [EQ-CTL-OCP-001], [REF-BRYSON-HO-1975].

    """

    dynamics: Rate
    initial: Sequence[float]
    controls: int
    duration: float | tuple[float, float]
    running_cost: Cost | None = None
    terminal_cost: Callable[[Any, Sequence[Any]], Any] | None = None
    terminal_constraint: Callable[[Any, Sequence[Any]], Sequence[Any]] | None = None
    path_constraint: Rate | None = None
    control_bounds: Sequence[tuple[float, float]] | None = None
    state_bounds: Sequence[tuple[float, float]] | None = None

    @_equation("EQ-CTL-OCP-001")
    def __post_init__(self) -> None:
        """Check the numbers.

        Raises:
            ValueError: If a duration, a bound or a count is out of range.

        References:
            [EQ-CTL-OCP-001]. No equation is evaluated.

        """
        integer_at_least(self.controls, "controls")
        if not self.initial or not all(map(math.isfinite, self.initial)):
            raise ValueError("initial must hold finite numbers")
        low, high = self.span
        if not 0.0 < low <= high < math.inf:
            raise ValueError("duration must be positive, or an interval of positives")
        for name, bounds, count in (
            ("control_bounds", self.control_bounds, self.controls),
            ("state_bounds", self.state_bounds, len(self.initial)),
        ):
            if bounds is not None and (
                len(bounds) != count or any(not a < b for a, b in bounds)
            ):
                raise ValueError(f"{name} needs {count} intervals")

    @property
    @_equation("EQ-CTL-OCP-001")
    def span(self) -> tuple[float, float]:
        """Return the interval of the duration.

        References:
            [EQ-CTL-OCP-001]. No equation is evaluated.

        """
        if isinstance(self.duration, tuple):
            return float(self.duration[0]), float(self.duration[1])
        return float(self.duration), float(self.duration)

    @_equation("EQ-CTL-OCP-001")
    def running(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> Any:
        """Return the running cost, zero if there is none.

        References:
            [EQ-CTL-OCP-001]. ``L(t, x, u)`` is evaluated.

        """
        return 0.0 if self.running_cost is None else self.running_cost(t, x, u)

    @_equation("EQ-CTL-OCP-001")
    def rates(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> list[Any]:
        """Return the state rates after a check of their number.

        Raises:
            ValueError: If the number is wrong.

        References:
            [EQ-CTL-OCP-001]. ``f(t, x, u)`` is evaluated.

        """
        found = list(self.dynamics(t, x, u))
        if len(found) != len(self.initial):
            raise ValueError("dynamics must return one rate per state")
        return found

    @_equation("EQ-CTL-OCP-001")
    @_source("REF-BRYSON-HO-1975", where=None, relation="background")
    def hamiltonian(self) -> Program:
        """Return ``H = L + p'f`` as a program of ``(t, x, p, u)``.

        Equation:
            [EQ-CTL-OCP-001].

        References:
            [EQ-CTL-OCP-001], [REF-BRYSON-HO-1975].

        """
        n = len(self.initial)

        @_equation("EQ-CTL-OCP-001")
        def total(z: Sequence[Any]) -> Any:
            """Return the Hamiltonian function.

            References:
                [EQ-CTL-OCP-001]. ``L + sum p_i f_i`` is recorded.

            """
            t, x, p, u = z[0], z[1 : n + 1], z[n + 1 : 2 * n + 1], z[2 * n + 1 :]
            value = self.running(t, x, u)
            for a, b in zip(p, self.rates(t, x, u), strict=True):
                value = value + a * b
            return value

        return trace_program(total, 1 + 2 * n + self.controls)
