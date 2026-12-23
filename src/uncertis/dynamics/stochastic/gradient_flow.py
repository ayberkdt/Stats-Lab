"""Nonlinear diffusion as steepest descent of a free energy.

A cloud of particles that repel or attract each other, a gas in a porous medium,
and a diffusion in a potential have one thing in common. Their density moves so
that a free energy falls as fast as possible, where the distance between two
densities is the effort to transport one into the other. This statement is also an
algorithm: every step minimizes the energy plus the squared transport distance
divided by twice the step ([EQ-SDE-JKO-001]). With one state the positions of the
quantiles are the unknowns, and Newton's method solves the problem of a step.

Main entry points:
    ``descend_free_energy``: potential, linear or nonlinear diffusion, interaction.

Assumptions:
    One state. An energy that is convex, or a step short enough to make the
    problem of one step convex.

Common pitfalls:
    - The unknowns are quantiles. Where the density is low there are few of them;
      take ``DiffusionGrid`` to see far into the tails.
    - The step is implicit and of first order. It never increases the energy, but
      a large step gives an inaccurate path to the right equilibrium.

References:
    [EQ-SDE-JKO-001], [REF-JORDAN-KINDERLEHRER-OTTO-1998],
    [REF-SANTAMBROGIO-2015].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.linalg import DominantFactor

__all__ = ["QuantileFlow", "descend_free_energy"]

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class QuantileFlow:
    """The path of a density as the positions of its quantiles.

    Attributes:
        times: The times.
        positions: For every time the quantiles of the levels
            ``(i + 1/2) / n``.
        energies: The free energy at every time. It never grows.

    References:
        [EQ-SDE-JKO-001], [REF-SANTAMBROGIO-2015].

    """

    times: Vector
    positions: tuple[Vector, ...] = field(repr=False)
    energies: Vector = field(repr=False)

    @_equation("EQ-SDE-JKO-001")
    def density(self, index: int = -1) -> tuple[Vector, Vector]:
        """Return points between the quantiles and the density there.

        Args:
            index: Which of the times.

        References:
            [EQ-SDE-JKO-001]. The same mass lies between any two neighbours.

        """
        x = self.positions[index]
        return (
            tuple(0.5 * (a + b) for a, b in zip(x, x[1:], strict=False)),
            tuple(1.0 / (len(x) * (b - a)) for a, b in zip(x, x[1:], strict=False)),
        )


@_equation("EQ-SDE-JKO-001")
def _triple(function: Callable[[Any], Any] | None) -> Callable[[float], list[float]]:
    """Return value, slope and curvature of a recorded function of one number.

    References:
        [EQ-SDE-JKO-001]. The derivatives follow from the recording.

    """
    if function is None:
        return lambda x: [0.0, 0.0, 0.0]
    program: Program = trace_program(lambda z: function(z[0]), 1)
    slope = program.gradient()
    bend = slope.gradient()
    # One recording for all three shares the common parts.
    joint = trace_program(
        lambda z: tuple(p.evaluate(z)[0] for p in (program, slope, bend)), 1
    )
    return lambda x: [float(v) for v in joint.evaluate([x])]


@_equation("EQ-SDE-JKO-001")
@_source("REF-JORDAN-KINDERLEHRER-OTTO-1998", where=None, relation="background")
@_source("REF-SANTAMBROGIO-2015", where=None, relation="background")
def descend_free_energy(
    initial: Sequence[float],
    duration: float,
    *,
    steps: int,
    potential: Callable[[Any], Any] | None = None,
    diffusion: float = 0.0,
    exponent: float = 1.0,
    interaction: Callable[[Any], Any] | None = None,
) -> QuantileFlow:
    """Follow a density that descends its free energy.

    The density obeys ``rho_t = D (rho^m)_xx + (rho (V + W * rho)_x)_x``.

    Args:
        initial: The quantiles of the levels ``(i + 1/2)/n`` at the start, in
            increasing order. Sorted samples serve as well.
        duration: Length of the time span.
        steps: Number of steps.
        potential: ``V(x)``.
        diffusion: ``D``.
        exponent: ``m``, one for ordinary diffusion and larger for a gas in a
            porous medium.
        interaction: ``W(z)``, an even function of the distance of two particles.

    Returns:
        Quantiles and energy at all times.

    Raises:
        ValueError: If the start is not increasing or an argument is out of range.
        ArithmeticError: If a step does not converge; a shorter step helps.

    Equation:
        [EQ-SDE-JKO-001].

    References:
        [EQ-SDE-JKO-001], [REF-JORDAN-KINDERLEHRER-OTTO-1998],
        [REF-SANTAMBROGIO-2015].

    """
    x = [float(v) for v in initial]
    n = len(x)
    if n < 3 or any(not a < b for a, b in zip(x, x[1:], strict=False)):
        raise ValueError("at least three quantiles in increasing order are needed")
    if not (math.isfinite(diffusion) and diffusion >= 0.0 and exponent >= 1.0):
        raise ValueError("diffusion must not be negative and exponent not below one")
    count = integer_at_least(steps, "steps")
    h = positive_real(duration, "duration") / count
    energy = _FreeEnergy(potential, diffusion, exponent, interaction)
    path, levels = [tuple(x)], [energy.value(x)[0] / n]
    for _ in range(count):
        x = _minimized(energy, x, h)
        path.append(tuple(x))
        levels.append(energy.value(x)[0] / n)
    return QuantileFlow(
        times=tuple(k * h for k in range(count + 1)),
        positions=tuple(path),
        energies=tuple(levels),
    )


class _FreeEnergy:
    """The free energy of ``n`` quantiles, times ``n``.

    References:
        [EQ-SDE-JKO-001], [REF-SANTAMBROGIO-2015].

    """

    __slots__ = ("_diffusion", "_exponent", "_pair", "_place", "_pairs")

    @_equation("EQ-SDE-JKO-001")
    def __init__(
        self,
        potential: Callable[[Any], Any] | None,
        diffusion: float,
        exponent: float,
        interaction: Callable[[Any], Any] | None,
    ) -> None:
        """Record the functions.

        References:
            [EQ-SDE-JKO-001]. Potential, internal and interaction energy.

        """
        self._place = _triple(potential)
        self._pair = _triple(interaction)
        self._pairs = interaction is not None
        self._diffusion = diffusion
        self._exponent = exponent

    @_equation("EQ-SDE-JKO-001")
    def _gap(self, g: float, n: int) -> tuple[float, float, float]:
        """Return the internal energy between two quantiles and its derivatives.

        References:
            [EQ-SDE-JKO-001]. ``D log(rho)`` or ``D rho^(m-1)/(m-1)`` with
            ``rho = 1/(n g)``.

        """
        d, m = self._diffusion, self._exponent
        if d == 0.0:
            return 0.0, 0.0, 0.0
        if m == 1.0:
            return -d * math.log(n * g), -d / g, d / (g * g)
        power = d * (n * g) ** (1.0 - m)
        return power / (m - 1.0), -power / g, m * power / (g * g)

    @_equation("EQ-SDE-JKO-001")
    def value(self, x: Sequence[float]) -> tuple[float, float]:
        """Return the energy and the sum of the magnitudes of its terms.

        Both are infinite if two quantiles have met.

        References:
            [EQ-SDE-JKO-001]. The three parts are added.

        """
        n = len(x)
        if any(not a < b for a, b in zip(x, x[1:], strict=False)):
            return math.inf, math.inf
        parts = [self._place(v)[0] for v in x]
        parts += [self._gap(b - a, n)[0] for a, b in zip(x, x[1:], strict=False)]
        if self._pairs:
            parts += [
                self._pair(x[i] - x[j])[0] / n for i in range(n) for j in range(i)
            ]
        return math.fsum(parts), math.fsum(map(abs, parts))

    @_equation("EQ-SDE-JKO-001")
    def slopes(self, x: Sequence[float]) -> tuple[list[float], list[dict[int, float]]]:
        """Return the gradient and a positive matrix of second derivatives.

        References:
            [EQ-SDE-JKO-001]. Negative curvatures are left out, so that the matrix
            is always dominant and every step goes downhill.

        """
        n = len(x)
        gradient = []
        rows: list[dict[int, float]] = []
        for i, v in enumerate(x):
            _, slope, bend = self._place(v)
            gradient.append(slope)
            rows.append({i: max(bend, 0.0)})

        @_equation("EQ-SDE-JKO-001")
        def couple(i: int, j: int, slope: float, bend: float) -> None:
            """Add the energy of a distance ``x_i - x_j``.

            References:
                [EQ-SDE-JKO-001]. A force with a counterforce.

            """
            weight = max(bend, 0.0)
            gradient[i] += slope
            gradient[j] -= slope
            for a, b in ((i, j), (j, i)):
                rows[a][a] += weight
                rows[a][b] = rows[a].get(b, 0.0) - weight

        for i in range(1, n):
            _, slope, bend = self._gap(x[i] - x[i - 1], n)
            couple(i, i - 1, slope, bend)
            if self._pairs:
                for j in range(i):
                    _, slope, bend = self._pair(x[i] - x[j])
                    couple(i, j, slope / n, bend / n)
        return gradient, rows


@_equation("EQ-SDE-JKO-001")
@_source("REF-JORDAN-KINDERLEHRER-OTTO-1998", where=None, relation="background")
def _minimized(energy: _FreeEnergy, start: Sequence[float], h: float) -> list[float]:
    """Return the quantiles after one step.

    Raises:
        ArithmeticError: If the iteration does not converge.

    References:
        [EQ-SDE-JKO-001], [REF-JORDAN-KINDERLEHRER-OTTO-1998]. The method of Newton
        with a line search on the energy of the step.

    """

    @_equation("EQ-SDE-JKO-001")
    def cost(x: Sequence[float]) -> tuple[float, float]:
        """Return the energy plus the transport cost, and the size of the terms.

        References:
            [EQ-SDE-JKO-001]. The function that one step minimizes.

        """
        moved = math.fsum((a - b) ** 2 for a, b in zip(x, start, strict=True))
        total, terms = energy.value(x)
        return total + moved / (2.0 * h), terms + moved / (2.0 * h)

    x, (now, size) = list(start), cost(start)
    scale = max(abs(v) for v in start) + start[-1] - start[0]
    for _ in range(200):
        slope, rows = energy.slopes(x)
        residual = [g + (a - b) / h for g, a, b in zip(slope, x, start, strict=True)]
        for i, row in enumerate(rows):
            row[i] += 1.0 / h
        move = DominantFactor(rows).solve([-r for r in residual])
        if max(abs(v) for v in move) <= 1e-12 * scale:
            return x
        gain = math.fsum(r * v for r, v in zip(residual, move, strict=True))
        length = 1.0
        # The line search keeps the order of the quantiles as well.
        while True:
            trial = [a + length * v for a, v in zip(x, move, strict=True)]
            fresh, terms = cost(trial)
            if fresh <= now + 1e-4 * length * gain + 1e-14 * (size + terms):
                break
            length *= 0.5
            if length < 1e-12:
                raise ArithmeticError("a step did not converge; use more steps")
        x, now, size = trial, fresh, terms
    raise ArithmeticError("a step did not converge; use more steps")
