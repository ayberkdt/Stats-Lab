"""Boundary value problems with spectral accuracy.

The static shape of a beam, the profile of a boundary layer, an orbit between two
positions and the frequencies of a vibrating rod are boundary value problems: a
differential equation whose conditions are given at both ends, sometimes with
unknown numbers in it. The solution is represented by polynomials in the basis of
Chebyshev that satisfy the equation at collocation points
([EQ-APX-BVP-001]). For smooth solutions a few dozen points give ten digits.

Main entry points:
    ``solve_boundary_value_problem``: systems of first order, nonlinear, with
        unknown parameters.

Assumptions:
    A smooth solution on a finite interval. Derivatives of the equation follow from
    its recording.

Common pitfalls:
    - A nonlinear problem can have several solutions. The first guess decides which
      one is found.
    - A layer that is much thinner than a hundredth of the interval needs a
      transformation of the coordinate.
    - One condition per state and one more per unknown parameter are needed.

References:
    [EQ-APX-BVP-001], [REF-TREFETHEN-2000], [REF-TREFETHEN-2019].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.approximation.chebyshev import (
    ApproximationError,
    ChebyshevSeries,
    chebyshev_points,
    coefficients_from_values,
)
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.linalg import lu_solve

__all__ = ["BoundaryValueSolution", "solve_boundary_value_problem"]

Vector = tuple[float, ...]
Equation = Callable[..., Sequence[Any]]


@dataclass(frozen=True, slots=True)
class BoundaryValueSolution:
    """The solution of a boundary value problem.

    Attributes:
        states: One series per state.
        parameters: The unknown parameters.
        residual: Largest error of the differential equation at points between the
            collocation points, relative to the size of the derivative. It is
            measured after the solution, not assumed.
        degree: Degree of the polynomials.
        iterations: Newton iterations of the last degree.

    References:
        [EQ-APX-BVP-001], [REF-TREFETHEN-2000].

    """

    states: tuple[ChebyshevSeries, ...]
    parameters: Vector
    residual: float
    degree: int
    iterations: int

    @_equation("EQ-APX-BVP-001")
    def __call__(self, x: float) -> Vector:
        """Return all states at a point.

        References:
            [EQ-APX-BVP-001]. The series are evaluated.

        """
        return tuple(float(s(x)) for s in self.states)


@_equation("EQ-APX-BVP-001")
@_source("REF-TREFETHEN-2000", where=None, relation="background")
def _operators(degree: int) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Return collocation points with interpolation and differentiation matrices.

    The unknowns are values at the ``degree + 1`` extrema; the equation is imposed
    at the ``degree`` zeros of the next lower polynomial.

    References:
        [EQ-APX-BVP-001]. Barycentric weights ``(-1)^k``, halved at the ends.

    """
    n = degree
    nodes = chebyshev_points(n)
    places = [math.sin(math.pi * (2 * i + 1 - n) / (2 * n)) for i in range(n)]
    weights = [(-1.0) ** k * (0.5 if k in (0, n) else 1.0) for k in range(n + 1)]
    take, slope = [], []
    for z in places:
        near = [w / (z - x) for w, x in zip(weights, nodes, strict=True)]
        total = math.fsum(near)
        row = [v / total for v in near]
        # d/dz of the barycentric quotient, with the sum of a row equal to zero.
        tilt = [v / (z - x) for v, x in zip(near, nodes, strict=True)]
        mean = math.fsum(tilt) / total
        take.append(row)
        slope.append([r * mean - v / total for r, v in zip(row, tilt, strict=True)])
    return places, take, slope


@_equation("EQ-APX-BVP-001")
@_source("REF-TREFETHEN-2000", where=None, relation="background")
@_source("REF-TREFETHEN-2019", where=None, relation="background")
def solve_boundary_value_problem(
    equation: Equation,
    conditions: Equation,
    low: float,
    high: float,
    guess: Callable[[float], Sequence[float]] | Sequence[float],
    *,
    parameters: Sequence[float] = (),
    tolerance: float = 1e-10,
    max_degree: int = 256,
) -> BoundaryValueSolution:
    """Solve ``y' = f(x, y, p)`` with conditions ``g(y(low), y(high), p) = 0``.

    Args:
        equation: ``f(x, y, p)``, one value per state. ``p`` is passed only if
            there are parameters.
        conditions: ``g(ya, yb, p)``, one value per state and per parameter.
        low: Left end.
        high: Right end.
        guess: First guess, constant values or a function of ``x``.
        parameters: First guess of the unknown parameters.
        tolerance: Size of the last coefficients relative to the largest one.
        max_degree: Largest degree.

    Returns:
        The solution with a measured residual.

    Raises:
        ApproximationError: If the solution is not resolved with the largest degree.
        ArithmeticError: If the method of Newton does not converge.
        ValueError: If the number of conditions does not fit.

    Equation:
        [EQ-APX-BVP-001].

    References:
        [EQ-APX-BVP-001], [REF-TREFETHEN-2000], [REF-TREFETHEN-2019].

    """
    a, b = float(low), float(high)
    if not a < b:
        raise ValueError("the interval is empty")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must lie in (0, 1)")
    integer_at_least(max_degree, "max_degree", minimum=16)
    p = [float(v) for v in parameters]
    first = guess if callable(guess) else (lambda x: guess)
    n = len(first(a))
    field, ends = _recorded(equation, conditions, n, len(p))
    degree = 16
    points = [0.5 * (a + b + (b - a) * z) for z in chebyshev_points(degree)]
    values = [[float(v) for v in first(x)] for x in points]
    while True:
        try:
            values, p, count = _newton(field, ends, a, b, degree, values, p)
        except ArithmeticError:
            # A coarse grid may have no solution where a finer one has.
            if 2 * degree > min(max_degree, 64):
                raise
            values = _refined(values)
            degree *= 2
            continue
        series = tuple(
            ChebyshevSeries(a, b, coefficients_from_values([row[i] for row in values]))
            for i in range(n)
        )
        if all(_settled(s, degree, tolerance) for s in series):
            return BoundaryValueSolution(
                states=series,
                parameters=tuple(p),
                residual=_residual(field, series, p),
                degree=degree,
                iterations=count,
            )
        if 2 * degree > max_degree:
            raise ApproximationError(
                f"the solution is not resolved with the degree {degree}; it has a "
                "layer or is not smooth"
            )
        values = _refined(values)
        degree *= 2


@_equation("EQ-APX-BVP-001")
def _settled(series: ChebyshevSeries, degree: int, tolerance: float) -> bool:
    """Return whether the last coefficients of a series are negligible.

    References:
        [EQ-APX-BVP-001]. The tail is compared with the largest coefficient.

    """
    c = series.coefficients
    tail = max((abs(v) for v in c[degree - 3 :]), default=0.0)
    return tail <= tolerance * max(max(map(abs, c)), 1e-300)


@_equation("EQ-APX-BVP-001")
def _refined(values: list[list[float]]) -> list[list[float]]:
    """Return the values of the same polynomials at twice as many points.

    References:
        [EQ-APX-BVP-001]. The polynomials are evaluated exactly.

    """
    columns = [
        ChebyshevSeries(-1.0, 1.0, coefficients_from_values(column))
        for column in zip(*values, strict=True)
    ]
    points = chebyshev_points(2 * (len(values) - 1))
    return [[float(c(z)) for c in columns] for z in points]


@_equation("EQ-APX-BVP-001")
def _recorded(
    equation: Equation, conditions: Equation, n: int, m: int
) -> tuple[tuple[Program, Program], tuple[Program, Program]]:
    """Return both functions with their derivatives by states and parameters.

    Raises:
        ValueError: If a function returns the wrong number of values.

    References:
        [EQ-APX-BVP-001]. The functions of the user are recorded once.

    """

    @_equation("EQ-APX-BVP-001")
    def field(z: Sequence[Any]) -> tuple[Any, ...]:
        """Return the derivative of the states.

        References:
            [EQ-APX-BVP-001]. The function of the user is called.

        """
        extra = (z[1 + n :],) if m else ()
        found = tuple(equation(z[0], z[1 : 1 + n], *extra))
        if len(found) != n:
            raise ValueError(f"the equation must return {n} values")
        return found

    @_equation("EQ-APX-BVP-001")
    def ends(z: Sequence[Any]) -> tuple[Any, ...]:
        """Return the conditions at both ends.

        References:
            [EQ-APX-BVP-001]. The function of the user is called.

        """
        extra = (z[2 * n :],) if m else ()
        found = tuple(conditions(z[:n], z[n : 2 * n], *extra))
        if len(found) != n + m:
            raise ValueError(
                f"{n + m} conditions are needed, one per state and per parameter"
            )
        return found

    inner = trace_program(field, 1 + n + m)
    outer = trace_program(ends, 2 * n + m)
    return (
        (inner, inner.jacobian(range(1, 1 + n + m))),
        (outer, outer.jacobian(range(2 * n + m))),
    )


@_equation("EQ-APX-BVP-001")
def _newton(
    field: tuple[Program, Program],
    ends: tuple[Program, Program],
    a: float,
    b: float,
    degree: int,
    values: list[list[float]],
    p: list[float],
) -> tuple[list[list[float]], list[float], int]:
    """Solve the collocation equations of one degree.

    Raises:
        ArithmeticError: If the iteration does not converge.

    References:
        [EQ-APX-BVP-001]. The method of Newton; a step is shortened until the
        correction that follows from the same matrix becomes smaller.

    """
    n, m, points = len(values[0]), len(p), degree + 1
    places, take, slope = _operators(degree)
    half = 0.5 * (b - a)
    size = n * points + m

    @_equation("EQ-APX-BVP-001")
    def equations(y: list[list[float]], q: list[float]) -> list[float]:
        """Return the residual of all equations.

        References:
            [EQ-APX-BVP-001]. The conditions come last.

        """
        out = []
        for z, row, tilt in zip(places, take, slope, strict=True):
            here = [
                math.fsum(w * v[i] for w, v in zip(row, y, strict=True))
                for i in range(n)
            ]
            f = field[0].evaluate([a + half * (z + 1.0), *here, *q])
            out += [
                math.fsum(w * v[i] for w, v in zip(tilt, y, strict=True))
                - half * float(f[i])
                for i in range(n)
            ]
        return out + [float(v) for v in ends[0].evaluate([*y[0], *y[-1], *q])]

    @_equation("EQ-APX-BVP-001")
    def matrix(y: list[list[float]], q: list[float]) -> list[list[float]]:
        """Return the derivative of the residual.

        References:
            [EQ-APX-BVP-001]. The unknowns are ordered by point, then by state.

        """
        rows = []
        for z, row, tilt in zip(places, take, slope, strict=True):
            here = [
                math.fsum(w * v[i] for w, v in zip(row, y, strict=True))
                for i in range(n)
            ]
            d = field[1].evaluate([a + half * (z + 1.0), *here, *q])
            for i in range(n):
                line = [0.0] * size
                part = [half * float(v) for v in d[(n + m) * i : (n + m) * (i + 1)]]
                for k in range(points):
                    for j in range(n):
                        line[n * k + j] = -row[k] * part[j]
                    line[n * k + i] += tilt[k]
                for j in range(m):
                    line[n * points + j] = -part[n + j]
                rows.append(line)
        d = ends[1].evaluate([*y[0], *y[-1], *q])
        width = 2 * n + m
        for i in range(n + m):
            line = [0.0] * size
            for j in range(n):
                line[j] += float(d[width * i + j])
                line[n * degree + j] += float(d[width * i + n + j])
            for j in range(m):
                line[n * points + j] = float(d[width * i + 2 * n + j])
            rows.append(line)
        return rows

    @_equation("EQ-APX-BVP-001")
    def moved(
        step: Sequence[float], length: float
    ) -> tuple[list[list[float]], list[float]]:
        """Return the unknowns after a part of a step.

        References:
            [EQ-APX-BVP-001]. A linear combination.

        """
        return (
            [
                [v + length * step[n * k + i] for i, v in enumerate(row)]
                for k, row in enumerate(values)
            ],
            [v + length * step[n * points + j] for j, v in enumerate(p)],
        )

    now = equations(values, p)
    for count in range(1, 41):
        lines = tuple(map(tuple, matrix(values, p)))
        try:
            step = lu_solve(lines, tuple(-v for v in now))
        except ValueError as error:
            raise ArithmeticError(
                f"the linearized problem is singular: {error}"
            ) from None
        scale = 1.0 + max(max(map(abs, row)) for row in values)
        change = max(map(abs, step))
        length, level = 1.0, math.hypot(*now)
        while True:
            y, q = moved(step, length)
            try:
                fresh = equations(y, q)
                good = math.hypot(*fresh) <= (1.0 - 0.2 * length) * level
            except (ArithmeticError, ValueError):
                good = False
            if good or change <= 1e-9 * scale:
                break
            length *= 0.5
            if length < 1e-4:
                raise ArithmeticError("the method of Newton does not converge")
        values, p, now = y, q, fresh
        if change <= 1e-9 * scale:
            return values, p, count
    raise ArithmeticError("the method of Newton does not converge")


@_equation("EQ-APX-BVP-001")
def _residual(
    field: tuple[Program, Program], series: Sequence[ChebyshevSeries], p: list[float]
) -> float:
    """Return the relative error of the equation between the collocation points.

    References:
        [EQ-APX-BVP-001]. ``|y' - f| / (1 + |y'|)`` at points that are not used by
        the method.

    """
    low, high = series[0].low, series[0].high
    slopes = [s.derivative() for s in series]
    worst = 0.0
    for k in range(101):
        x = low + (high - low) * (k + 0.5) / 101.0
        f = field[0].evaluate([x, *(float(s(x)) for s in series), *p])
        for d, v in zip(slopes, f, strict=True):
            y = float(d(x))
            worst = max(worst, abs(y - float(v)) / (1.0 + abs(y)))
    return worst
