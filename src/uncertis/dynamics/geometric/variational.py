"""Integrators from a discrete variational principle.

A mechanical system makes its action stationary. If the action is first replaced
by a sum over the time steps and then made stationary, the resulting recursion is
symplectic by construction, conserves the discrete momentum of every symmetry
exactly, and needs nothing but the Lagrangian ([EQ-GEO-VAR-001]). Constraints and
forces enter in the same way ([EQ-GEO-VAR-002]). The Lagrangian is recorded once;
its first and second derivatives, which the Newton iteration of a step needs, are
exact.

Main entry points:
    ``VariationalIntegrator``: set up from ``L(q, v)``; ``integrate`` returns
        positions and momenta.

Assumptions:
    The mass matrix ``d2L/dv2`` is regular on the motions that the constraints
    allow, and the step is constant.

Common pitfalls:
    - The momenta belong to the discrete Lagrangian. They equal ``dL/dv`` of the
      continuous system up to the order of the method, two.
    - With constraints the initial position has to satisfy them; the initial
      momentum is corrected by the first step.

References:
    [EQ-GEO-VAR-001], [EQ-GEO-VAR-002], [REF-MARSDEN-WEST-2001],
    [REF-HAIRER-LUBICH-WANNER-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.continuation import _eliminate
from uncertis.numerics.autodiff.graph import trace_program

__all__ = ["VariationalIntegrator", "VariationalTrajectory"]

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class VariationalTrajectory:
    """Positions and discrete momenta at the grid times.

    Attributes:
        times: The grid.
        positions: The positions ``q_k``.
        momenta: The discrete momenta ``p_k``.
        multipliers: The constraint forces of each step, if there are
            constraints.

    References:
        [EQ-GEO-VAR-001], [REF-MARSDEN-WEST-2001].

    """

    times: tuple[float, ...]
    positions: tuple[Vector, ...]
    momenta: tuple[Vector, ...]
    multipliers: tuple[Vector, ...] = ()


class VariationalIntegrator:
    """The discrete Euler-Lagrange equations of a mechanical system.

    Args:
        lagrangian: ``L(q, v)``, written with operators and
            :class:`~uncertis.numerics.admath`.
        dimension: Number of coordinates.
        step: The constant step.
        rule: ``"midpoint"`` takes the action of a step as ``h L`` at the middle
            position, ``"trapezoid"`` as the mean of both ends. For ``L = v'Mv/2 -
            V(q)`` the second is the method of Verlet.
        constraints: Functions ``g(q)`` that are kept at zero.
        force: Generalized force ``F(q, v)`` that has no potential, for example
            friction.

    References:
        [EQ-GEO-VAR-001], [EQ-GEO-VAR-002], [REF-MARSDEN-WEST-2001].

    """

    __slots__ = (
        "_constraint",
        "_constraint_slope",
        "_force",
        "_force_slope",
        "_mixed",
        "_slope",
        "dimension",
        "step",
    )

    @_equation("EQ-GEO-VAR-001")
    @_equation("EQ-GEO-VAR-002")
    @_source("REF-MARSDEN-WEST-2001", where=None, relation="background")
    def __init__(
        self,
        lagrangian: Callable[[Sequence[Any], Sequence[Any]], Any],
        dimension: int,
        step: float,
        *,
        rule: str = "midpoint",
        constraints: Callable[[Sequence[Any]], Sequence[Any]] | None = None,
        force: Callable[[Sequence[Any], Sequence[Any]], Sequence[Any]] | None = None,
    ) -> None:
        """Record the discrete Lagrangian and its derivatives.

        Raises:
            ValueError: If the rule is unknown.

        Equation:
            [EQ-GEO-VAR-001], [EQ-GEO-VAR-002].

        References:
            [EQ-GEO-VAR-001], [EQ-GEO-VAR-002], [REF-MARSDEN-WEST-2001].

        """
        n = self.dimension = integer_at_least(dimension, "dimension")
        h = self.step = positive_real(step, "step")
        if rule not in ("midpoint", "trapezoid"):
            raise ValueError("rule must be 'midpoint' or 'trapezoid'")

        @_equation("EQ-GEO-VAR-001")
        def action(z: tuple[Any, ...]) -> Any:
            """Return the discrete Lagrangian of a step from ``q0`` to ``q1``.

            References:
                [EQ-GEO-VAR-001]. The quadrature of the action is evaluated.

            """
            q0, q1 = z[:n], z[n:]
            v = [(b - a) / h for a, b in zip(q0, q1, strict=True)]
            if rule == "midpoint":
                middle = [0.5 * (a + b) for a, b in zip(q0, q1, strict=True)]
                return h * lagrangian(middle, v)
            return 0.5 * h * (lagrangian(q0, v) + lagrangian(q1, v))

        program = trace_program(action, 2 * n)
        self._slope = program.gradient()
        self._mixed = self._slope.jacobian(range(n, 2 * n))
        self._force = self._force_slope = None
        self._constraint = self._constraint_slope = None
        if force is not None:
            push = trace_program(
                lambda z: tuple(
                    0.5 * h * f
                    for f in force(
                        [0.5 * (a + b) for a, b in zip(z[:n], z[n:], strict=True)],
                        [(b - a) / h for a, b in zip(z[:n], z[n:], strict=True)],
                    )
                ),
                2 * n,
            )
            self._force, self._force_slope = push, push.jacobian(range(n, 2 * n))
        if constraints is not None:
            held = trace_program(lambda q: tuple(constraints(q)), n)
            self._constraint, self._constraint_slope = held, held.jacobian()

    @_equation("EQ-GEO-VAR-001")
    @_equation("EQ-GEO-VAR-002")
    @_source("REF-MARSDEN-WEST-2001", where=None, relation="background")
    def advance(
        self,
        position: Sequence[float],
        momentum: Sequence[float],
        guess: Sequence[float],
        multipliers: Sequence[float] = (),
    ) -> tuple[list[float], list[float], list[float]]:
        """Return position, momentum and multipliers after one step.

        The new position solves ``p + D1 Ld(q, q1) + F = G(q)' l`` and ``g(q1) =
        0``.

        Args:
            position: ``q``.
            momentum: ``p``.
            guess: First approximation of the new position.
            multipliers: First approximation of the constraint forces.

        Raises:
            ArithmeticError: If Newton's method does not converge.

        Equation:
            [EQ-GEO-VAR-001], [EQ-GEO-VAR-002].

        References:
            [EQ-GEO-VAR-001], [EQ-GEO-VAR-002], [REF-MARSDEN-WEST-2001].

        """
        n = self.dimension
        q, p, after = list(position), list(momentum), list(guess)
        normal: list[list[float]] = []
        if self._constraint_slope is not None:
            flat = [float(v) for v in self._constraint_slope.evaluate(q)]
            normal = [flat[k : k + n] for k in range(0, len(flat), n)]
        m = len(normal)
        held = list(multipliers) if len(multipliers) == m else [0.0] * m
        previous = math.inf
        for _ in range(60):
            both = [*q, *after]
            slopes = [float(v) for v in self._slope.evaluate(both)]
            residual = [a + b for a, b in zip(p, slopes[:n], strict=True)]
            flat = [float(v) for v in self._mixed.evaluate(both)][: n * n]
            rows = [flat[n * i : n * (i + 1)] for i in range(n)]
            if self._force is not None and self._force_slope is not None:
                push = [float(v) for v in self._force.evaluate(both)]
                residual = [a + b for a, b in zip(residual, push, strict=True)]
                more = [float(v) for v in self._force_slope.evaluate(both)]
                rows = [
                    [a + b for a, b in zip(row, more[n * i : n * (i + 1)], strict=True)]
                    for i, row in enumerate(rows)
                ]
            for size, line in zip(held, normal, strict=True):
                residual = [r - size * g for r, g in zip(residual, line, strict=True)]
            rows = [
                [*row, *(-line[i] for line in normal)] for i, row in enumerate(rows)
            ]
            if self._constraint is not None and self._constraint_slope is not None:
                residual += [float(v) for v in self._constraint.evaluate(after)]
                flat = [float(v) for v in self._constraint_slope.evaluate(after)]
                rows += [
                    [*flat[k : k + n], *([0.0] * m)] for k in range(0, len(flat), n)
                ]
            move = _eliminate(rows, residual)
            after = [a - d for a, d in zip(after, move, strict=False)]
            held = [a - d for a, d in zip(held, move[n:], strict=True)]
            # Each coordinate is measured by itself, since the units can differ.
            sizes = [max(abs(a), abs(b)) for a, b in zip(after, q, strict=True)]
            largest = max(map(abs, move[:n]))
            change = max(
                (abs(d) / a if a > 0.0 else math.inf) if d else 0.0
                for d, a in zip(move, sizes, strict=False)
            )
            if change <= 1e-15 or (
                largest <= 1e-12 * max(sizes) and change >= 0.5 * previous
            ):
                break
            if not largest < math.inf:
                raise ArithmeticError("the step does not converge; reduce it")
            previous = change
        else:
            raise ArithmeticError("the step does not converge; reduce it")
        both = [*q, *after]
        slopes = [float(v) for v in self._slope.evaluate(both)][n:]
        if self._force is not None:
            push = [float(v) for v in self._force.evaluate(both)]
            slopes = [a + b for a, b in zip(slopes, push, strict=True)]
        return after, slopes, held

    @_equation("EQ-GEO-VAR-001")
    @_source("REF-MARSDEN-WEST-2001", where=None, relation="background")
    def integrate(
        self,
        position: Sequence[float],
        momentum: Sequence[float],
        count: int,
        *,
        every: int = 1,
    ) -> VariationalTrajectory:
        """Return the discrete motion.

        Args:
            position: Initial position.
            momentum: Initial momentum ``dL/dv``.
            count: Number of steps.
            every: Record every so many steps.

        Raises:
            ArithmeticError: If a step does not converge.
            ValueError: If the shapes do not agree.

        Equation:
            [EQ-GEO-VAR-001].

        References:
            [EQ-GEO-VAR-001], [REF-MARSDEN-WEST-2001].

        """
        n = self.dimension
        if len(position) != n or len(momentum) != n:
            raise ValueError("position and momentum need one value per coordinate")
        gap = integer_at_least(every, "every")
        q, p = [float(v) for v in position], [float(v) for v in momentum]
        before = list(q)
        held: list[float] = []
        times, positions, momenta, forces = [0.0], [tuple(q)], [tuple(p)], []
        for k in range(1, integer_at_least(count, "count") + 1):
            # The position goes on along a straight line in the first guess.
            guess = [2.0 * a - b for a, b in zip(q, before, strict=True)]
            fresh, p, held = self.advance(q, p, guess, held)
            before, q = q, fresh
            if k % gap == 0:
                times.append(k * self.step)
                positions.append(tuple(q))
                momenta.append(tuple(p))
                if self._constraint is not None:
                    forces.append(tuple(held))
        return VariationalTrajectory(
            tuple(times), tuple(positions), tuple(momenta), tuple(forces)
        )

    @_equation("EQ-GEO-VAR-001")
    def action(self, positions: Sequence[Sequence[float]]) -> tuple[Vector, ...]:
        """Return the discrete Euler-Lagrange residuals of a path.

        They vanish for a path of :meth:`integrate` without constraints and
        forces, which makes this a check that does not depend on the solver.

        Args:
            positions: At least three successive positions.

        References:
            [EQ-GEO-VAR-001]. ``D2 Ld(q_(k-1), q_k) + D1 Ld(q_k, q_(k+1))``.

        """
        n = self.dimension
        found = []
        for a, b, c in zip(positions, positions[1:], positions[2:], strict=False):
            left = [float(v) for v in self._slope.evaluate([*a, *b])][n:]
            right = [float(v) for v in self._slope.evaluate([*b, *c])][:n]
            found.append(tuple(map(sum, zip(left, right, strict=True))))
        return tuple(found)

