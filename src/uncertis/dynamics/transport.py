"""Finite-time Lyapunov exponents, transport barriers and Poincare maps.

How much a flow stretches the neighbourhood of a point in a given time is the
largest singular value of its derivative. The logarithm per unit of time is the
finite-time Lyapunov exponent ([EQ-DYN-FTLE-001]). Its ridges mark the material
lines that separate regions with different fate, for forward time the repelling
and for backward time the attracting ones ([EQ-DYN-FTLE-002]). The derivative
is integrated with the flow, not formed from neighbouring grid points, so the
field is right for any grid spacing.

A :class:`PoincareMap` replaces a flow by the sequence of its crossings of a
surface.

Main entry points:
    ``ftle_field``: the exponent on a grid of initial states.
    ``FtleField.ridges``: points on its ridges, finer than the grid.
    ``PoincareMap``: crossings and their derivatives.

Assumptions:
    The flow is smooth over the time span at every grid point.

Common pitfalls:
    - A ridge of the exponent need not be a transport barrier; shear alone also
      gives ridges [REF-HALLER-2015]. Check the flux through it, or how sharp the
      ridge gets with time.
    - The exponent depends on the coordinates. Use a norm in which a distance in
      one direction means the same as in another.

References:
    [EQ-DYN-FTLE-001], [EQ-DYN-FTLE-002], [REF-SHADDEN-LEKIEN-MARSDEN-2005],
    [REF-HALLER-2015].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.ode.ensemble import integrate_ensemble
from uncertis.numerics.ode.taylor_series import SectionCrossing, TaylorFlow

__all__ = ["FtleField", "PoincareMap", "ftle_field"]

Grid = tuple[tuple[float, ...], ...]


@_equation("EQ-DYN-FTLE-001")
def _stretch(columns: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Return the largest singular value of a two-column matrix and its angle.

    Args:
        columns: The rows of the matrix, two entries each.

    Returns:
        The value and the angle of the initial direction that is stretched most.

    References:
        [EQ-DYN-FTLE-001]. The larger eigenvalue of ``C = M'M`` is evaluated.

    """
    a = math.fsum(u * u for u, _ in columns)
    b = math.fsum(u * v for u, v in columns)
    c = math.fsum(v * v for _, v in columns)
    half = 0.5 * math.hypot(a - c, 2.0 * b)
    return math.sqrt(0.5 * (a + c) + half), 0.5 * math.atan2(2.0 * b, a - c)


@dataclass(frozen=True, slots=True)
class FtleField:
    """The finite-time Lyapunov exponent on a grid.

    Attributes:
        x: Grid values of the first coordinate.
        y: Grid values of the second coordinate.
        values: ``values[j][i]`` belongs to ``(x[i], y[j])``; ``nan`` where the
            integration ended early.
        angles: Direction of the largest stretching at the initial time.
        duration: Length of the time span, negative for backward time.

    References:
        [EQ-DYN-FTLE-001], [REF-SHADDEN-LEKIEN-MARSDEN-2005].

    """

    x: tuple[float, ...]
    y: tuple[float, ...]
    values: Grid
    angles: Grid
    duration: float

    @_equation("EQ-DYN-FTLE-002")
    @_source("REF-SHADDEN-LEKIEN-MARSDEN-2005", where=None, relation="background")
    def ridges(self, level: float) -> tuple[tuple[float, float, float], ...]:
        """Return points on the ridges of the field above a level.

        At every inner grid point the field is replaced by its second-order
        Taylor polynomial. A ridge passes where the slope along the direction
        of the strongest negative curvature vanishes; the point is kept when it
        lies within half a cell of the grid point.

        Args:
            level: Smallest value of the exponent.

        Returns:
            Triples of the coordinates and the value.

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-DYN-FTLE-002].

        References:
            [EQ-DYN-FTLE-002], [REF-SHADDEN-LEKIEN-MARSDEN-2005].

        """
        known_number(level, "level")
        found = []
        v = self.values
        for j in range(1, len(self.y) - 1):
            for i in range(1, len(self.x) - 1):
                near = [v[j + q][i + p] for q in (-1, 0, 1) for p in (-1, 0, 1)]
                if not all(map(math.isfinite, near)) or v[j][i] < level:
                    continue
                hx = 0.5 * (self.x[i + 1] - self.x[i - 1])
                hy = 0.5 * (self.y[j + 1] - self.y[j - 1])
                gx = (v[j][i + 1] - v[j][i - 1]) / (2.0 * hx)
                gy = (v[j + 1][i] - v[j - 1][i]) / (2.0 * hy)
                xx = (v[j][i + 1] - 2.0 * v[j][i] + v[j][i - 1]) / hx**2
                yy = (v[j + 1][i] - 2.0 * v[j][i] + v[j - 1][i]) / hy**2
                corners = v[j + 1][i + 1] - v[j + 1][i - 1]
                corners -= v[j - 1][i + 1] - v[j - 1][i - 1]
                xy = corners / (4.0 * hx * hy)
                spread = 0.5 * math.hypot(xx - yy, 2.0 * xy)
                curvature = 0.5 * (xx + yy) - spread
                if curvature >= 0.0:
                    continue
                angle = 0.5 * math.atan2(2.0 * xy, xx - yy) + 0.5 * math.pi
                ex, ey = math.cos(angle), math.sin(angle)
                slope = gx * ex + gy * ey
                t = -slope / curvature
                if abs(t * ex) <= 0.5 * hx and abs(t * ey) <= 0.5 * hy:
                    top = v[j][i] + slope * t + 0.5 * curvature * t * t
                    found.append((self.x[i] + t * ex, self.y[j] + t * ey, top))
        return tuple(found)


@_equation("EQ-DYN-FTLE-001")
@_source("REF-SHADDEN-LEKIEN-MARSDEN-2005", where=None, relation="background")
def ftle_field(
    flow: TaylorFlow,
    x: Sequence[float],
    y: Sequence[float],
    duration: float,
    *,
    start: float = 0.0,
    parameters: Sequence[float] = (),
    embed: Callable[[Any, Any], Sequence[Any]] | None = None,
    batch: bool = False,
) -> FtleField:
    """Return the finite-time Lyapunov exponent on a grid of initial states.

    Args:
        flow: The recorded system.
        x: Grid values of the first coordinate, increasing.
        y: Grid values of the second coordinate, increasing.
        duration: Length of the time span; negative for backward time.
        start: Initial time.
        parameters: Values of the parameters.
        embed: Maps two coordinates to a full state, for a two-dimensional slice
            of a larger system; the identity by default.
        batch: Integrate all grid points together with NumPy.

    Returns:
        The field.

    Raises:
        ImportError: If ``batch`` is set and NumPy is not installed.
        ValueError: If the shapes do not agree or the time span is zero.

    Equation:
        [EQ-DYN-FTLE-001].

    References:
        [EQ-DYN-FTLE-001], [REF-SHADDEN-LEKIEN-MARSDEN-2005].

    """
    if duration == 0.0:
        raise ValueError("duration must not be zero")
    n = flow.dimension
    chart = trace_program(lambda p: tuple(embed(*p)) if embed else p, 2)
    if len(chart.outputs) != n:
        raise ValueError("embed must return one value per state")
    slope = chart.jacobian()
    states, seeds = [], []
    for v in y:
        for u in x:
            states.append([float(a) for a in chart.evaluate((u, v))])
            flat = [float(a) for a in slope.evaluate((u, v))]
            seeds.append([flat[2 * i : 2 * i + 2] for i in range(n)])
    matrices: list[Any] = []
    if batch:
        ensemble = integrate_ensemble(
            flow,
            states,
            duration,
            start=start,
            parameters=parameters or None,
            tangents=seeds,
        )
        matrices = ensemble.derivative.tolist()
    else:
        for state, seed in zip(states, seeds, strict=True):
            try:
                run = flow.integrate(
                    state,
                    duration,
                    start=start,
                    parameters=parameters,
                    tangents=seed,
                    dense=False,
                )
                matrices.append(run.derivative)
            except ArithmeticError:
                matrices.append([[math.nan, math.nan]])
    values, angles = [], []
    for matrix in matrices:
        size, angle = _stretch([(row[0], row[1]) for row in matrix])
        values.append(math.log(size) / abs(duration) if size > 0.0 else math.nan)
        angles.append(angle)
    width = len(x)
    lines = range(0, len(values), width)
    return FtleField(
        x=tuple(x),
        y=tuple(y),
        values=tuple(tuple(values[k : k + width]) for k in lines),
        angles=tuple(tuple(angles[k : k + width]) for k in lines),
        duration=duration,
    )


@dataclass(frozen=True, slots=True)
class PoincareMap:
    """The map from one crossing of a section to the next.

    Attributes:
        flow: The recorded system.
        section: Function that is zero on the section.
        horizon: Longest time between two crossings.
        direction: Crossings that count, as in
            :meth:`~uncertis.numerics.TaylorFlow.crossing`.
        parameters: Values of the parameters.

    References:
        [EQ-ODE-TAYLOR-002].

    """

    flow: TaylorFlow
    section: Callable[[Sequence[Any]], Any]
    horizon: float
    direction: int = 0
    parameters: tuple[float, ...] = ()

    @_equation("EQ-ODE-TAYLOR-002")
    def __call__(
        self, state: Sequence[float], *, derivative: bool = False
    ) -> SectionCrossing:
        """Return the next crossing.

        References:
            [EQ-ODE-TAYLOR-002]. The crossing is located.

        """
        return self.flow.crossing(
            state,
            self.section,
            horizon=self.horizon,
            direction=self.direction,
            parameters=self.parameters,
            derivative=derivative,
        )

    @_equation("EQ-ODE-TAYLOR-002")
    def iterate(
        self, state: Sequence[float], count: int
    ) -> tuple[SectionCrossing, ...]:
        """Return the next crossings one after another.

        The times count from the start of the first one.

        References:
            [EQ-ODE-TAYLOR-002]. The map is applied repeatedly.

        """
        found = []
        time = 0.0
        current = tuple(state)
        for _ in range(integer_at_least(count, "count")):
            hit = self(current)
            time += hit.time
            found.append(SectionCrossing(time, hit.state, hit.rate))
            current = hit.state
        return tuple(found)
