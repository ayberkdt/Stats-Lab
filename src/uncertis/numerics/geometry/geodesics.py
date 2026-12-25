"""Geodesics, the exponential map and its inverse, and parallel transport.

A geodesic is the straightest curve of a metric. Its equation is recorded once and
integrated with Taylor series of high order, so that the errors are close to rounding.
The derivative with respect to the initial velocity comes from the same program and
gives Newton's method for the geodesic between two points ([EQ-GEO-GEODESIC-002]).
The square of the velocity is constant along a geodesic. It is not used in the
integration, so its change shows the error of the result.

Main entry points:
    ``GeodesicFlow``: the recorded equation with ``geodesic``, ``exponential``,
        ``logarithm``, ``distance``, ``transport`` and ``transport_along``.
    ``Geodesic``: a curve with positions, velocities and length.
    ``GeodesicSegment``: the geodesic between two points with its residual.

Assumptions:
    The metric is given by functions that can be recorded: written with operators and
    :class:`~uncertis.numerics.admath` and without branches, directly or by a map.

Common pitfalls:
    - ``logarithm`` finds a geodesic, not always the shortest one. Behind a conjugate
      point a longer one is found as well. Compare with other start values if this is
      possible.
    - Angles are coordinates like others. To go across the line where an angle jumps,
      give the end with the angle beyond the jump.
    - A chart may end within a geodesic, for example at the axis of spherical
      coordinates. The integration then stops with an error or needs many steps.

References:
    [EQ-GEO-GEODESIC-001], [EQ-GEO-GEODESIC-002], [EQ-GEO-GEODESIC-003],
    [EQ-ODE-TAYLOR-001], [REF-LEE-2018].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.geometry import _entries as entries
from uncertis.numerics.geometry.charts import Point
from uncertis.numerics.geometry.metrics import Metric
from uncertis.numerics.geometry.tensors import (
    UP,
    Tensor,
    from_flat,
    multiplied,
    same_point,
    tensor,
)
from uncertis.numerics.ode.taylor_series import TaylorFlow, TaylorSolution

__all__ = ["Geodesic", "GeodesicFlow", "GeodesicSegment"]


@dataclass(frozen=True, slots=True)
class Geodesic:
    """A geodesic with its velocity.

    Attributes:
        start: The velocity at the start, a vector at the first point.
        end: The velocity at the end, a vector at the last point.
        duration: Length of the interval of the parameter.
        square: Scalar product of the velocity with itself. It is constant.
        drift: Its relative change from the start to the end, which has no part in the
            integration and shows the size of the errors.

    References:
        [EQ-GEO-GEODESIC-001], [REF-LEE-2018].

    """

    start: Tensor
    end: Tensor
    duration: float
    square: float
    drift: float
    _solution: TaylorSolution = field(repr=False)

    @_equation("EQ-GEO-GEODESIC-001")
    def at(self, time: float) -> Point:
        """Return the point at a value of the parameter.

        Raises:
            ValueError: If the value is outside of the interval.

        References:
            [EQ-GEO-GEODESIC-001]. The polynomial of the step is evaluated.

        """
        n = self.start.chart.dimension
        return tuple(self._solution(time)[:n])

    @_equation("EQ-GEO-GEODESIC-001")
    def velocity(self, time: float) -> Tensor:
        """Return the velocity at a value of the parameter.

        Raises:
            ValueError: If the value is outside of the interval.

        References:
            [EQ-GEO-GEODESIC-001].

        """
        n = self.start.chart.dimension
        state = self._solution(time)
        return Tensor(self.start.chart, tuple(state[:n]), UP, tuple(state[n:]))

    @property
    @_equation("EQ-GEO-GEODESIC-001")
    def length(self) -> float:
        """Return the length of the curve.

        Raises:
            ValueError: If the square of the velocity is negative. For a metric of
                space and time the root of its negative is the proper time.

        Equation:
            [EQ-GEO-GEODESIC-001].

        References:
            [EQ-GEO-GEODESIC-001].

        """
        if self.square < 0.0:
            raise ValueError("the square of the velocity is negative")
        return math.sqrt(self.square) * abs(self.duration)


@dataclass(frozen=True, slots=True)
class GeodesicSegment:
    """A geodesic between two points, over the parameter from zero to one.

    Attributes:
        velocity: The velocity at the start, which is the logarithm of the end.
        geodesic: The curve.
        residual: Distance of the curve to the wanted end, relative to the size of the
            step from the start.
        converged: Whether the residual is within the tolerance.
        iterations: Number of integrations.

    References:
        [EQ-GEO-GEODESIC-002].

    """

    velocity: Tensor
    geodesic: Geodesic
    residual: float
    converged: bool
    iterations: int

    @property
    @_equation("EQ-GEO-GEODESIC-001")
    def length(self) -> float:
        """Return the length of the curve.

        References:
            [EQ-GEO-GEODESIC-001].

        """
        return self.geodesic.length


@_equation("EQ-GEO-METRIC-001")
def _linear(matrix: list[list[Any]], right: list[Any], definite: bool) -> list[Any]:
    """Return the solution of a small symmetric system of recorded numbers.

    A definite matrix is eliminated without exchanges. For others the choice of a pivot
    could change along the curve, so the rule of Cramer is used.

    References:
        [EQ-GEO-METRIC-001].

    """
    n = len(right)
    if not definite:
        whole = _minors(matrix)
        return [
            _minors(
                [
                    [b if j == c else v for j, v in enumerate(row)]
                    for row, b in zip(matrix, right, strict=True)
                ]
            )
            / whole
            for c in range(n)
        ]
    rows = [[*row, b] for row, b in zip(matrix, right, strict=True)]
    for k in range(n):
        for r in range(k + 1, n):
            factor = rows[r][k] / rows[k][k]
            rows[r] = [
                v - factor * p if j > k else 0.0
                for j, (v, p) in enumerate(zip(rows[r], rows[k], strict=True))
            ]
    found: list[Any] = [None] * n
    for k in reversed(range(n)):
        rest = rows[k][n]
        for j in range(k + 1, n):
            rest = rest - rows[k][j] * found[j]
        found[k] = rest / rows[k][k]
    return found


@_equation("EQ-GEO-FORM-002")
def _minors(matrix: list[list[Any]]) -> Any:
    """Return the determinant of a small matrix of recorded numbers.

    References:
        [EQ-GEO-FORM-002].

    """
    n = len(matrix)
    known: dict[tuple[int, ...], Any] = {(c,): matrix[0][c] for c in range(n)}
    for r in range(1, n):
        known = {
            columns: admath.fsum(
                known[columns[:k] + columns[k + 1 :]]
                * (matrix[r][c] if (r - k) % 2 == 0 else -matrix[r][c])
                for k, c in enumerate(columns)
            )
            for columns in itertools.combinations(range(n), r + 1)
        }
    return known[tuple(range(n))]


class _Recorded:
    """The metric and its derivatives for recorded numbers.

    References:
        [EQ-GEO-METRIC-002].

    """

    __slots__ = ("n", "pairs", "slopes", "values")

    @_equation("EQ-GEO-METRIC-002")
    def __init__(self, metric: Metric) -> None:
        """Record the components.

        Raises:
            ValueError: If the metric is not given by functions.

        References:
            [EQ-GEO-METRIC-002]. No equation is evaluated.

        """
        source = metric.source
        if source is None:
            raise ValueError(
                "geodesics need a metric that is given by a function or by a map"
            )
        n = self.n = metric.chart.dimension
        self.pairs = [(i, j) for i in range(n) for j in range(i, n)]

        def components(x: Sequence[Any]) -> list[Any]:
            """Return the upper triangle of the matrix.

            References:
                [EQ-GEO-METRIC-002]. No equation is evaluated.

            """
            rows = source(x)
            return [rows[i][j] for i, j in self.pairs]

        self.values = trace_program(components, n)
        self.slopes = self.values.jacobian(range(n))

    @_equation("EQ-GEO-METRIC-002")
    def at(self, x: Sequence[Any]) -> tuple[list[list[Any]], list[list[list[Any]]]]:
        """Return the matrix and its derivatives ``[k][i][j]``.

        References:
            [EQ-GEO-METRIC-002].

        """
        n = self.n
        flat, more = self.values.evaluate(list(x)), self.slopes.evaluate(list(x))
        place = {pair: p for p, pair in enumerate(self.pairs)}
        every = range(n)

        def at(i: int, j: int) -> int:
            """Return the place of an entry of the symmetric matrix.

            References:
                [EQ-GEO-METRIC-002]. No equation is evaluated.

            """
            return place[min(i, j), max(i, j)]

        matrix = [[flat[at(i, j)] for j in every] for i in every]
        slopes = [
            [[more[at(i, j) * n + k] for j in every] for i in every] for k in every
        ]
        return matrix, slopes

    @_equation("EQ-GEO-GEODESIC-003")
    def carried(
        self, x: Sequence[Any], v: Sequence[Any], w: Sequence[Any], definite: bool
    ) -> list[Any]:
        """Return ``-G^k_ij v^i w^j``, the change of a vector that is carried along.

        References:
            [EQ-GEO-GEODESIC-003].

        """
        n = self.n
        matrix, slopes = self.at(x)
        half = [
            [admath.fsum(slopes[k][i][j] * v[k] for k in range(n)) for j in range(n)]
            for i in range(n)
        ]
        right = []
        for m in range(n):
            # d_v g_mj w^j + d_w g_mi v^i - d_m g_ij v^i w^j, times minus one half.
            terms = [half[m][j] * w[j] for j in range(n)]
            terms += [slopes[k][m][i] * w[k] * v[i] for k in range(n) for i in range(n)]
            terms += [
                -(slopes[m][i][j] * v[i] * w[j]) for i in range(n) for j in range(n)
            ]
            right.append(-0.5 * admath.fsum(terms))
        return _linear(matrix, right, definite)


class GeodesicFlow:
    """The geodesics of a metric.

    Args:
        metric: A metric that is given by a function or by a map.
        tolerance: Error of a step of the integration, relative to the state.

    Raises:
        ValueError: If the metric is made from other fields.

    References:
        [EQ-GEO-GEODESIC-001], [EQ-GEO-GEODESIC-002], [EQ-GEO-GEODESIC-003],
        [REF-LEE-2018].

    """

    __slots__ = ("_flows", "_recorded", "metric", "tolerance")

    @_equation("EQ-GEO-GEODESIC-001")
    def __init__(self, metric: Metric, *, tolerance: float = 1e-16) -> None:
        """Record the metric.

        References:
            [EQ-GEO-GEODESIC-001]. No equation is evaluated.

        """
        self.metric, self.tolerance = metric, tolerance
        self._recorded = _Recorded(metric)
        self._flows: dict[tuple[str, bool], TaylorFlow] = {}

    @_equation("EQ-GEO-METRIC-001")
    def _definite(self, point: Sequence[Any]) -> bool:
        """Return whether all squares have the same sign at a point.

        References:
            [EQ-GEO-METRIC-001]. No equation is evaluated.

        """
        return 0 in self.metric.signature(point)

    @_equation("EQ-GEO-GEODESIC-001")
    @_equation("EQ-GEO-GEODESIC-003")
    def _flow(self, kind: str, definite: bool) -> TaylorFlow:
        """Return the recorded equation of a geodesic or of a carried vector.

        References:
            [EQ-GEO-GEODESIC-001], [EQ-GEO-GEODESIC-003].

        """
        key = kind, definite
        if key not in self._flows:
            n, recorded = self._recorded.n, self._recorded

            def rhs(_: Any, z: Sequence[Any]) -> list[Any]:
                """Return velocities, accelerations and the change of the vector.

                References:
                    [EQ-GEO-GEODESIC-001], [EQ-GEO-GEODESIC-003].

                """
                x, v = z[:n], z[n : 2 * n]
                found = [*v, *recorded.carried(x, v, v, definite)]
                if kind == "transport":
                    found += recorded.carried(x, v, z[2 * n :], definite)
                return found

            size = 3 * n if kind == "transport" else 2 * n
            self._flows[key] = TaylorFlow(rhs, size, tolerance=self.tolerance)
        return self._flows[key]

    @_equation("EQ-GEO-GEODESIC-001")
    def _vector(self, velocity: Tensor) -> tuple[list[float], list[float]]:
        """Return the point and the components of a velocity.

        Raises:
            ValueError: If it is no vector on the chart of the metric.

        References:
            [EQ-GEO-GEODESIC-001]. No equation is evaluated.

        """
        if velocity.chart != self.metric.chart or velocity.indices != UP:
            raise ValueError("a velocity is a vector 'u' on the chart of the metric")
        return (
            [float(v) for v in velocity.point],
            [float(v) for v in velocity.components],
        )

    @_equation("EQ-GEO-GEODESIC-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def geodesic(self, velocity: Tensor, duration: float = 1.0) -> Geodesic:
        """Return the geodesic with a given start and velocity.

        Args:
            velocity: A vector at the start.
            duration: Length of the interval of the parameter; it may be negative.

        Raises:
            ArithmeticError: If the curve reaches a singularity.
            ValueError: If the velocity is no vector on the chart of the metric.

        Equation:
            [EQ-GEO-GEODESIC-001].

        References:
            [EQ-GEO-GEODESIC-001], [REF-LEE-2018].

        """
        x, v = self._vector(velocity)
        flow = self._flow("geodesic", self._definite(x))
        return self._made(flow.integrate([*x, *v], duration), duration)

    @_equation("EQ-GEO-GEODESIC-001")
    def _made(self, solution: TaylorSolution, duration: float) -> Geodesic:
        """Return the curve of a solution.

        References:
            [EQ-GEO-GEODESIC-001].

        """
        n, chart = self._recorded.n, self.metric.chart
        first = [c[0] for c in solution.coefficients[0]]
        ends = [
            tensor(chart, state[:n], UP, list(state[n : 2 * n]))
            for state in (first, solution.final)
        ]
        square, last = (float(self.metric.inner(v, v)) for v in ends)
        # The largest term of the sum: for a light ray the square itself is zero.
        size = sum(
            abs(float(g) * float(a) * float(b))
            for row, a in zip(
                self.metric.tensor.at(first[:n]).nested(),
                ends[0].components,
                strict=True,
            )
            for g, b in zip(row, ends[0].components, strict=True)
        )
        drift = abs(last - square) / size if size else 0.0
        return Geodesic(ends[0], ends[1], duration, square, drift, solution)

    @_equation("EQ-GEO-GEODESIC-002")
    @_source("REF-LEE-2018", where=None, relation="background")
    def exponential(self, velocity: Tensor) -> Point:
        """Return the point that is reached after the time one.

        Equation:
            [EQ-GEO-GEODESIC-002].

        References:
            [EQ-GEO-GEODESIC-002], [REF-LEE-2018].

        """
        return self.geodesic(velocity).end.point

    @_equation("EQ-GEO-GEODESIC-002")
    @_source("REF-LEE-2018", where=None, relation="background")
    def logarithm(
        self,
        start: Sequence[Any],
        end: Sequence[Any],
        *,
        guess: Tensor | None = None,
        tolerance: float = 1e-11,
        max_iterations: int = 60,
    ) -> GeodesicSegment:
        """Return the geodesic between two points.

        Newton's method starts with the difference of the coordinates. If it fails, the
        end is moved from the start to its place in several steps.

        Args:
            start: The first point.
            end: The last point.
            guess: Another start value for the velocity.
            tolerance: Allowed distance to the end relative to the length of the step.
            max_iterations: Largest number of integrations.

        Returns:
            The curve. Look at ``converged``: without convergence the last one is
            returned.

        Raises:
            ValueError: If both points are the same.

        Equation:
            [EQ-GEO-GEODESIC-002].

        References:
            [EQ-GEO-GEODESIC-002], [REF-LEE-2018].

        """
        known_number(tolerance, "tolerance")
        integer_at_least(max_iterations, "max_iterations")
        chart = self.metric.chart
        x = [float(v) for v in chart.point(start)]
        goal = [float(v) for v in chart.point(end)]
        whole = [b - a for a, b in zip(x, goal, strict=True)]
        if not any(whole):
            raise ValueError("the points must differ")
        flow = self._flow("geodesic", self._definite(x))
        v = whole if guess is None else self._vector(guess)[1]
        used, done, step = 0, 0.0, 1.0
        best: tuple[float, TaylorSolution] | None = None
        while used < max_iterations:
            # The end is at this share of the way from the start to its place.
            share = min(1.0, done + step)
            ratio = share / done if done else 1.0 if guess is not None else share
            residual, velocity, solution, count = self._newton(
                flow,
                x,
                [ratio * a for a in v],
                [a + share * d for a, d in zip(x, whole, strict=True)],
                tolerance,
                max_iterations - used,
            )
            used += count
            if (
                share == 1.0
                and solution is not None
                and (best is None or residual < best[0])
            ):
                best = residual, solution
            if share == 1.0 and residual <= tolerance:
                break
            if share < 1.0 and residual <= 1e-6:
                v, done, step = velocity, share, 1.5 * step
            else:
                step = 0.5 * min(step, 1.0 - done)
                if step < 1e-3:
                    break
        if best is None:
            # No integration came to its end; this one raises the reason.
            best = math.inf, flow.integrate([*x, *v], 1.0)
        curve = self._made(best[1], 1.0)
        return GeodesicSegment(curve.start, curve, best[0], best[0] <= tolerance, used)

    @_equation("EQ-GEO-GEODESIC-002")
    def _newton(
        self,
        flow: TaylorFlow,
        x: list[float],
        v: list[float],
        goal: list[float],
        tolerance: float,
        limit: int,
    ) -> tuple[float, list[float], TaylorSolution | None, int]:
        """Return the best residual, its velocity and curve, and the integrations.

        References:
            [EQ-GEO-GEODESIC-002]. Steps are halved until the residual falls.

        """
        n = len(x)
        seeds = [[0.0] * n for _ in range(n)]
        seeds += [[float(i == j) for j in range(n)] for i in range(n)]
        best: tuple[float, list[float], TaylorSolution | None] = math.inf, v, None
        scale = 1.0
        step = [0.0] * n
        used = 0
        while used < limit:
            trial = [a + scale * s for a, s in zip(best[1], step, strict=True)]
            used += 1
            residual = math.inf
            solution = None
            try:
                solution = flow.integrate([*x, *trial], 1.0, tangents=seeds)
                gap = [b - a for a, b in zip(solution.final[:n], goal, strict=True)]
                residual = self._gap(gap, x, goal)
            except (ArithmeticError, ValueError):
                pass
            if solution is None or not residual < best[0]:
                scale *= 0.5
                # Without a first curve there is no step that could be shorter.
                if best[2] is None or scale < 1e-3:
                    break
                continue
            slow = residual > 0.5 * best[0]
            best = residual, trial, solution
            if residual <= 1e-3 * tolerance or (residual <= tolerance and slow):
                break
            try:
                columns = entries.solved(
                    [list(row) for row in (solution.derivative or ())[:n]],
                    [[g] for g in gap],
                )
            except ArithmeticError:
                break
            step, scale = [row[0] for row in columns], 1.0
        return *best, used

    @_equation("EQ-GEO-GEODESIC-002")
    def _gap(self, gap: list[float], x: list[float], goal: list[float]) -> float:
        """Return the size of an error relative to the step from start to end.

        References:
            [EQ-GEO-GEODESIC-002].

        """
        rows = [[float(v) for v in row] for row in self.metric.tensor.at(goal).nested()]
        whole = [b - a for a, b in zip(x, goal, strict=True)]

        def size(d: list[float]) -> float:
            """Return the root of the sum of the absolute terms.

            References:
                [EQ-GEO-GEODESIC-002].

            """
            return math.sqrt(
                math.fsum(
                    abs(g * a * b)
                    for row, a in zip(rows, d, strict=True)
                    for g, b in zip(row, d, strict=True)
                )
            )

        return size(gap) / size(whole)

    @_equation("EQ-GEO-GEODESIC-002")
    def distance(self, start: Sequence[Any], end: Sequence[Any]) -> float:
        """Return the length of the geodesic that ``logarithm`` finds.

        Raises:
            ArithmeticError: If no geodesic was found.

        Equation:
            [EQ-GEO-GEODESIC-002].

        References:
            [EQ-GEO-GEODESIC-002]. It is the distance if no shorter geodesic exists.

        """
        found = self.logarithm(start, end)
        if not found.converged:
            raise ArithmeticError("no geodesic between the points was found")
        return found.length

    @_equation("EQ-GEO-GEODESIC-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def transport(
        self, value: Tensor, velocity: Tensor, duration: float = 1.0
    ) -> Tensor:
        """Return a tensor that is carried along a geodesic without turning.

        Args:
            value: A tensor at the start of the geodesic.
            velocity: The velocity at the start.
            duration: Length of the interval of the parameter.

        Raises:
            ValueError: If the tensor and the velocity belong to different points.

        Equation:
            [EQ-GEO-GEODESIC-003].

        References:
            [EQ-GEO-GEODESIC-003], [REF-LEE-2018].

        """
        value._same_place(velocity)
        x, v = self._vector(velocity)
        n = len(x)
        flow = self._flow("transport", self._definite(x))
        seeds = [[0.0] * n for _ in range(2 * n)]
        seeds += [[float(i == j) for j in range(n)] for i in range(n)]
        found = flow.integrate([*x, *v, *([0.0] * n)], duration, tangents=seeds)
        rows = [list(row) for row in (found.derivative or ())[2 * n :]]
        return self._carried(value, found.final[:n], rows)

    @_equation("EQ-GEO-GEODESIC-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def transport_along(
        self,
        value: Tensor,
        curve: Callable[[Any], Sequence[Any]],
        duration: float,
        *,
        start: float = 0.0,
    ) -> Tensor:
        """Return a tensor that is carried along any curve without turning.

        Along a closed curve it does not come back as it was. The difference is the
        curvature that the curve encloses.

        Args:
            value: A tensor at the start of the curve.
            curve: Coordinates as functions of a parameter, written with operators and
                ``admath``.
            duration: Length of the interval of the parameter.
            start: The value of the parameter at the start.

        Raises:
            ValueError: If the tensor does not belong to the start of the curve.

        Equation:
            [EQ-GEO-GEODESIC-003].

        References:
            [EQ-GEO-GEODESIC-003], [REF-LEE-2018].

        """
        n, recorded = self._recorded.n, self._recorded
        path = trace_program(lambda t: list(curve(t[0])), 1)
        if len(path.outputs) != n:
            raise ValueError("the curve needs one value per coordinate")
        slopes = path.jacobian([0])
        first = [float(v) for v in path.evaluate([start])]
        if value.chart != self.metric.chart or not same_point(
            tuple(first), value.point
        ):
            raise ValueError("the tensor must belong to the start of the curve")
        definite = self._definite(first)
        flow = TaylorFlow(
            lambda t, w: recorded.carried(
                path.evaluate([t]), slopes.evaluate([t]), w, definite
            ),
            n,
            tolerance=self.tolerance,
        )
        found = flow.integrate(
            [0.0] * n,
            duration,
            start=start,
            tangents=[[float(i == j) for j in range(n)] for i in range(n)],
        )
        last = [float(v) for v in path.evaluate([start + duration])]
        rows = [list(row) for row in found.derivative or ()]
        return self._carried(value, last, rows)

    @_equation("EQ-GEO-GEODESIC-003")
    def _carried(
        self, value: Tensor, end: Sequence[float], rows: list[list[float]]
    ) -> Tensor:
        """Return a tensor whose indices are multiplied by the matrix of the transport.

        References:
            [EQ-GEO-GEODESIC-003].

        """
        lower = list(zip(*entries.inverted(rows), strict=True))
        components = multiplied(
            [float(v) for v in value.components],
            len(rows),
            [rows if kind == UP else lower for kind in value.indices],
        )
        place = self.metric.chart.point(end)
        return from_flat(self.metric.chart, place, value.indices, components)
