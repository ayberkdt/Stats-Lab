"""Curves of solutions of ``F(u) = 0`` with one unknown more than equations.

A branch of equilibria or of periodic orbits in dependence on a parameter is
such a curve. It is followed by its arc length, not by the parameter, so a fold,
where the branch turns back, is an ordinary point ([EQ-DYN-CONT-001]). Test
functions that change their sign mark the special points; each is located on
the curve ([EQ-DYN-CONT-002]). At a branch point two curves cross, and the
direction of the second one is returned. Where two curves only come close to each
other, a step that lands on the other one is noticed and repeated with a shorter
length.

Main entry points:
    ``trace_curve``: the curve through a point, with located events.
    ``Curve``, ``CurvePoint``, ``CurveEvent``: the results.

Assumptions:
    ``F`` is continuously differentiable, and its Jacobian matrix has full rank
    along the curve except at isolated branch points.

Common pitfalls:
    - The arc length mixes the units of all unknowns. Give ``scale`` when they
      differ by orders of magnitude.
    - Two sign changes of a test function within one step are found if the function
      is small at the points beside them. Reduce ``max_step`` where the branch has
      more structure than that.

References:
    [EQ-DYN-CONT-001], [EQ-DYN-CONT-002], [REF-ALLGOWER-GEORG-2003],
    [REF-DOEDEL-KELLER-KERNEVEZ-1991].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.linalg import singular_value_decomposition

__all__ = ["ContinuationError", "Curve", "CurveEvent", "CurvePoint", "trace_curve"]

Rows = Sequence[Sequence[float]]
Problem = Callable[[Sequence[float]], tuple[Sequence[float], Rows]]
Solver = Callable[[Sequence[float], Sequence[float], float], "CurvePoint"]


class ContinuationError(ArithmeticError):
    """The curve could not be followed or its first point not be found.

    References:
        [REF-ALLGOWER-GEORG-2003].

    """


@dataclass(frozen=True, slots=True)
class CurvePoint:
    """A point of a solution curve.

    Attributes:
        point: The unknowns ``u``.
        tangent: Unit tangent in the scaled unknowns.
        arc_length: Length of the curve up to here in the scaled unknowns.
        iterations: Newton iterations of the correction.
        jacobian: Derivatives of the equations at the point.

    References:
        [EQ-DYN-CONT-001], [REF-ALLGOWER-GEORG-2003].

    """

    point: tuple[float, ...]
    tangent: tuple[float, ...]
    arc_length: float
    iterations: int
    jacobian: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class CurveEvent:
    """A located zero of a test function on a curve.

    Attributes:
        kind: Name of the test function; ``"branch"`` for a branch point.
        location: The point of the curve.
        value: Value of the test function there.
        other_direction: At a branch point the second null direction of the
            Jacobian matrix, normal to the tangent, in the unscaled unknowns.

    References:
        [EQ-DYN-CONT-002], [REF-ALLGOWER-GEORG-2003].

    """

    kind: str
    location: CurvePoint
    value: float
    other_direction: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class Curve:
    """A traced piece of a solution curve.

    Attributes:
        points: The points in order.
        events: The located special points in order.
        message: Why the tracing ended.

    References:
        [EQ-DYN-CONT-001], [REF-ALLGOWER-GEORG-2003].

    """

    points: tuple[CurvePoint, ...]
    events: tuple[CurveEvent, ...]
    message: str


@_equation("EQ-DYN-CONT-001")
def _eliminate(rows: Rows, rhs: Sequence[float]) -> list[float]:
    """Solve a square system with scaled rows.

    Raises:
        ContinuationError: If the matrix is singular.

    References:
        [EQ-DYN-CONT-001]. Gaussian elimination with row pivoting.

    """
    n = len(rows)
    a = []
    for row, b in zip(rows, rhs, strict=True):
        top = max(map(abs, row))
        if not 0.0 < top < math.inf:
            raise ContinuationError("a row of the Jacobian matrix is zero or infinite")
        a.append([*(v / top for v in row), b / top])
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(a[i][k]))
        a[k], a[p] = a[p], a[k]
        pivot = a[k][k]
        if pivot == 0.0:
            raise ContinuationError("the Jacobian matrix is singular")
        for i in range(k + 1, n):
            factor = a[i][k] / pivot
            if factor:
                a[i] = [u - factor * v for u, v in zip(a[i], a[k], strict=True)]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (a[i][n] - math.fsum(map(mul, a[i][i + 1 : n], x[i + 1 :]))) / a[i][i]
    return x


@_equation("EQ-DYN-CONT-002")
def _determinant(rows: Rows) -> float:
    """Return the determinant of a matrix divided by its largest entry.

    The common factor keeps the value finite and, unlike a scaling of the rows,
    leaves it continuous where a row goes through zero.

    References:
        [EQ-DYN-CONT-002]. The product of the pivots is formed.

    """
    top = max(abs(v) for row in rows for v in row)
    if not 0.0 < top < math.inf:
        return 0.0
    a = [[v / top for v in row] for row in rows]
    n = len(a)
    determinant = 1.0
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(a[i][k]))
        if a[p][k] == 0.0:
            return 0.0
        if p != k:
            a[k], a[p] = a[p], a[k]
            determinant = -determinant
        pivot = a[k][k]
        determinant *= pivot
        for i in range(k + 1, n):
            factor = a[i][k] / pivot
            if factor:
                a[i] = [u - factor * v for u, v in zip(a[i], a[k], strict=True)]
    return determinant


class _Tracer:
    """The equations in scaled unknowns with predictor and corrector.

    References:
        [EQ-DYN-CONT-001].

    """

    @_source("REF-ALLGOWER-GEORG-2003", where=None, relation="background")
    def __init__(
        self,
        problem: Problem,
        scale: Sequence[float],
        tolerance: float,
        max_iterations: int,
    ) -> None:
        """Store the problem.

        References:
            [REF-ALLGOWER-GEORG-2003]. No mathematical equation is evaluated.

        """
        self.problem = problem
        self.scale = [positive_real(s, "scale") for s in scale]
        self.tolerance = tolerance
        self.max_iterations = max_iterations

    @_equation("EQ-DYN-CONT-001")
    def evaluate(self, v: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return the residual and its derivatives in the scaled unknowns.

        References:
            [EQ-DYN-CONT-001]. The problem is evaluated.

        """
        u = [a * s for a, s in zip(v, self.scale, strict=True)]
        residual, jacobian = self.problem(u)
        rows = [list(map(mul, row, self.scale)) for row in jacobian]
        if len(residual) != len(v) - 1 or any(len(r) != len(v) for r in rows):
            raise ValueError("the problem needs one equation less than unknowns")
        if not all(map(math.isfinite, residual)):
            raise ContinuationError("the residual is not finite")
        return list(residual), rows

    @_equation("EQ-DYN-CONT-001")
    @_source("REF-ALLGOWER-GEORG-2003", where=None, relation="background")
    def correct(
        self, guess: Sequence[float], normal: Sequence[float]
    ) -> tuple[list[float], list[list[float]], int]:
        """Return the solution in the plane through the guess with a given normal.

        Raises:
            ContinuationError: If Newton's method does not converge.

        Equation:
            [EQ-DYN-CONT-001].

        References:
            [EQ-DYN-CONT-001], [REF-ALLGOWER-GEORG-2003].

        """
        v = list(guess)
        previous = math.inf
        for count in range(1, self.max_iterations + 1):
            residual, rows = self.evaluate(v)
            gap = math.fsum(
                n * (a - b) for n, a, b in zip(normal, v, guess, strict=True)
            )
            move = _eliminate([*rows, list(normal)], [*residual, gap])
            v = [a - d for a, d in zip(v, move, strict=True)]
            size = max(map(abs, move))
            level = self.tolerance * max(1.0, max(map(abs, v)))
            if size <= level:
                return v, self.evaluate(v)[1], count
            if size > 2.0 * previous and count > 2:
                break
            previous = size
        raise ContinuationError("the correction did not converge")

    @_equation("EQ-DYN-CONT-001")
    def tangent(self, rows: Rows, toward: Sequence[float]) -> list[float]:
        """Return the unit null vector with a positive product with ``toward``.

        References:
            [EQ-DYN-CONT-001]. The bordered system is solved.

        """
        t = _eliminate([*rows, list(toward)], [0.0] * len(rows) + [1.0])
        size = math.sqrt(math.fsum(map(mul, t, t)))
        return [a / size for a in t]


@_equation("EQ-DYN-CONT-002")
def _branch_test(point: CurvePoint, scale: Sequence[float]) -> float:
    """Return the determinant of the Jacobian matrix bordered by the tangent.

    References:
        [EQ-DYN-CONT-002]. It changes its sign at a simple branch point.

    """
    rows = [list(map(mul, row, scale)) for row in point.jacobian]
    return _determinant([*rows, list(point.tangent)])


@_equation("EQ-DYN-CONT-001")
@_equation("EQ-DYN-CONT-002")
@_source("REF-ALLGOWER-GEORG-2003", where=None, relation="background")
@_source("REF-DOEDEL-KELLER-KERNEVEZ-1991", where=None, relation="background")
def trace_curve(
    problem: Problem,
    start: Sequence[float],
    *,
    direction: Sequence[float] | None = None,
    step: float = 0.05,
    max_step: float = 0.5,
    min_step: float = 1e-8,
    max_points: int = 200,
    tests: Mapping[str, Callable[[CurvePoint], float]] | None = None,
    stop: Callable[[CurvePoint], bool] | None = None,
    accepted: Callable[[CurvePoint], None] | None = None,
    scale: Sequence[float] | None = None,
    branch_points: bool = True,
    tolerance: float = 1e-11,
    max_iterations: int = 12,
) -> Curve:
    """Follow the curve ``F(u) = 0`` from a point near it.

    Args:
        problem: Returns ``F(u)`` and the matrix of its derivatives, one row
            per equation. There is one equation less than unknowns.
        start: Approximate first point.
        direction: The curve is followed to the side with a positive product
            with this vector of the unknowns; by default toward larger values of
            the last unknown.
        step: First step of the arc length.
        max_step: Largest step.
        min_step: The tracing ends when a smaller step would be needed.
        max_points: Largest number of points.
        tests: Named functions of a point; a change of sign is located.
        stop: The tracing ends at the first point where it is true.
        accepted: Called with every new point, for example to move a phase
            condition.
        scale: Typical size of each unknown for the measure of the arc length.
        branch_points: Also test for branch points.
        tolerance: Size of the last Newton step.
        max_iterations: Largest number of Newton iterations.

    Returns:
        The points and events.

    Raises:
        ContinuationError: If no point of the curve is found near ``start``.
        ValueError: If the shapes do not agree.

    Equation:
        [EQ-DYN-CONT-001], [EQ-DYN-CONT-002].

    References:
        [EQ-DYN-CONT-001], [EQ-DYN-CONT-002], [REF-ALLGOWER-GEORG-2003],
        [REF-DOEDEL-KELLER-KERNEVEZ-1991].

    """
    size = len(start)
    widths = [1.0] * size if scale is None else list(scale)
    tracer = _Tracer(
        problem,
        widths,
        positive_real(tolerance, "tolerance"),
        integer_at_least(max_iterations, "max_iterations", 2),
    )
    if len(widths) != size:
        raise ValueError("scale needs one value per unknown")
    toward = [0.0] * (size - 1) + [1.0]
    if direction is not None:
        toward = [a / s for a, s in zip(direction, widths, strict=True)]
        length = math.sqrt(math.fsum(map(mul, toward, toward)))
        if not 0.0 < length < math.inf:
            raise ValueError("direction must be finite and not zero")
        toward = [a / length for a in toward]
    checks = dict(tests or {})
    if branch_points:
        checks["branch"] = lambda p: _branch_test(p, widths)
    finest = 1e3 * positive_real(min_step, "min_step")

    @_equation("EQ-DYN-CONT-001")
    def solve(
        guess: Sequence[float], normal: Sequence[float], arc: float
    ) -> CurvePoint:
        """Return the point of the curve in a plane with its tangent.

        References:
            [EQ-DYN-CONT-001]. One correction is made.

        """
        v, rows, count = tracer.correct(guess, normal)
        t = tracer.tangent(rows, normal)
        return CurvePoint(
            point=tuple(a * s for a, s in zip(v, widths, strict=True)),
            tangent=tuple(t),
            arc_length=arc,
            iterations=count,
            jacobian=tuple(
                tuple(a / s for a, s in zip(row, widths, strict=True)) for row in rows
            ),
        )

    first = [a / s for a, s in zip(start, widths, strict=True)]
    h = positive_real(step, "step")
    normal = _first_normal(tracer, first, toward)
    if normal is None:
        # At a branch point the curve is entered a little way along the wanted
        # direction, where its Jacobian matrix has full rank.
        away = h
        for _ in range(8):
            try:
                guess = [a + away * b for a, b in zip(first, toward, strict=True)]
                current = solve(guess, toward, away)
                break
            except (ArithmeticError, ValueError):
                away *= 0.5
        else:
            raise ContinuationError("the second branch could not be entered")
    else:
        current = solve(first, normal, 0.0)
    if accepted is not None:
        accepted(current)
    points = [current]
    events: list[CurveEvent] = []
    values = {name: check(current) for name, check in checks.items()}
    side = _branch_test(current, widths)
    earlier: tuple[float, dict[str, float]] | None = None
    limit = positive_real(max_step, "max_step")
    message = "the largest number of points was reached"
    while len(points) < integer_at_least(max_points, "max_points"):
        base = [a / s for a, s in zip(current.point, widths, strict=True)]
        t = current.tangent
        try:
            guess = [a + h * b for a, b in zip(base, t, strict=True)]
            fresh = solve(guess, t, current.arc_length + h)
            if h > finest:
                if math.fsum(map(mul, t, fresh.tangent)) < 0.8:
                    raise ContinuationError("the curve turns too fast for the step")
                if _is_other_curve(solve, base, current, side, h, fresh, widths):
                    raise ContinuationError("the step ends on another curve")
        except (ArithmeticError, ValueError):
            h *= 0.5
            if h < min_step:
                message = "the step became too small"
                break
            continue
        new = {name: check(fresh) for name, check in checks.items()}
        for name, check in checks.items():
            before, after = values[name], new[name]
            if after == 0.0:
                # A zero at a point belongs to the step before it.
                after = new[name] = -math.copysign(5e-324, before)
            ahead = (h, after)
            if before * after < 0.0 or (before and abs(after) == 5e-324):
                events.append(
                    _locate(name, check, solve, base, current, (0.0, before), ahead)
                )
            elif earlier is not None:
                behind = (-earlier[0], earlier[1][name])
                events += _hidden_pair(
                    name, check, solve, base, current, before, behind, ahead
                )
        earlier, side = (h, values), _branch_test(fresh, widths)
        points.append(fresh)
        if accepted is not None:
            accepted(fresh)
        current, values = fresh, new
        if stop is not None and stop(fresh):
            message = "the stopping condition was met"
            break
        if fresh.iterations <= 3:
            h = min(1.4 * h, limit)
        elif fresh.iterations >= 6:
            h *= 0.6
    return Curve(
        tuple(points),
        tuple(
            replace(e, other_direction=_second_direction(e.location, widths))
            if e.kind == "branch"
            else e
            for e in sorted(events, key=lambda e: e.location.arc_length)
        ),
        message,
    )


@_equation("EQ-DYN-CONT-001")
def _first_normal(
    tracer: _Tracer, point: Sequence[float], toward: Sequence[float]
) -> list[float] | None:
    """Return the tangent near the first point as normal of the correction.

    ``None`` stands for a branch point: the null vector is not unique there, and
    the solution of the bordered system is normal to the wanted direction.

    References:
        [EQ-DYN-CONT-001]. The null vector of the Jacobian matrix is used.

    """
    rows = tracer.evaluate(point)[1]
    try:
        t = tracer.tangent(rows, toward)
    except ContinuationError:
        return None
    return t if math.fsum(map(mul, t, toward)) > 1e-3 else None


@_equation("EQ-DYN-CONT-002")
def _is_other_curve(
    solve: Solver,
    base: Sequence[float],
    current: CurvePoint,
    before: float,
    h: float,
    fresh: CurvePoint,
    scale: Sequence[float],
) -> bool:
    """Return whether a step has left the curve.

    References:
        [EQ-DYN-CONT-002]. The bordered determinant goes through zero at a branch
        point. Between two curves that come close it changes its sign by a jump.

    """
    after = _branch_test(fresh, scale)
    if before * after >= 0.0:
        return False
    place = _locate(
        "branch",
        lambda p: _branch_test(p, scale),
        solve,
        base,
        current,
        (0.0, before),
        (h, after),
    )
    return abs(place.value) > 1e-6 * max(abs(before), abs(after))


@_equation("EQ-DYN-CONT-002")
def _hidden_pair(
    name: str,
    check: Callable[[CurvePoint], float],
    solve: Solver,
    base: Sequence[float],
    middle: CurvePoint,
    value: float,
    behind: tuple[float, float],
    ahead: tuple[float, float],
) -> list[CurveEvent]:
    """Return two zeros of a test function that has one sign at three points.

    Args:
        name: Name of the test function.
        check: The test function.
        solve: Returns a point of the curve in a plane.
        base: The second point in scaled unknowns.
        middle: The second point.
        value: The test function there.
        behind: Arc length from the second point and value at the first one.
        ahead: The same for the third point.

    References:
        [EQ-DYN-CONT-002]. If the function is smallest at the second point, its
        minimum is searched by parabolas until it is negative or settles.

    """
    sign = math.copysign(1.0, value)
    left, right = (behind[0], sign * behind[1]), (ahead[0], sign * ahead[1])
    best = (0.0, sign * value)
    if not 0.0 < best[1] <= min(left[1], right[1]):
        return []
    for _ in range(12):
        a, b = best[0] - left[0], right[0] - best[0]
        rise, fall = (left[1] - best[1]) / a, (right[1] - best[1]) / b
        bend = (rise + fall) / (a + b)
        move = 0.5 * (rise * b - fall * a) / (a + b) / bend if bend > 0.0 else 0.0
        if abs(move) < 1e-3 * (a + b):
            move = math.copysign(1e-3 * (a + b), b - a)
        t = best[0] + min(max(move, -0.9 * a), 0.9 * b)
        try:
            guess = [v + t * w for v, w in zip(base, middle.tangent, strict=True)]
            trial = solve(guess, middle.tangent, middle.arc_length + t)
        except (ArithmeticError, ValueError):
            return []
        level = sign * check(trial)
        if level < 0.0:
            inside = (t, level)
            return [
                _locate(name, check, solve, base, middle, (x, sign * v), (y, sign * w))
                for (x, v), (y, w) in ((left, inside), (inside, right))
            ]
        fresh = (t, level)
        settled = level > 0.99 * best[1]
        if level < best[1]:
            left, right = (left, best) if t < best[0] else (best, right)
            best = fresh
        elif t < best[0]:
            left = fresh
        else:
            right = fresh
        if settled:
            break
    return []


@_equation("EQ-DYN-CONT-002")
def _locate(
    name: str,
    check: Callable[[CurvePoint], float],
    solve: Solver,
    base: Sequence[float],
    current: CurvePoint,
    start: tuple[float, float],
    end: tuple[float, float],
) -> CurveEvent:
    """Return the zero of a test function between two points of the curve.

    Args:
        name: Name of the test function.
        check: The test function.
        solve: Returns a point of the curve in a plane.
        base: A known point in scaled unknowns.
        current: This point.
        start: Arc length from the known point and value at one end.
        end: The same at the other end, with the other sign.

    References:
        [EQ-DYN-CONT-002]. Secant steps are kept inside the bracket.

    """
    (low, at_low), (high, at_high) = start, end
    h, before, after = high - low, at_low, at_high
    best, value = current, math.inf
    side = 0
    for _ in range(60):
        s = (low * at_high - high * at_low) / (at_high - at_low)
        if not low < s < high:
            s = 0.5 * (low + high)
        # Exactly at a branch point the correction is singular; a point beside
        # it is taken then.
        for shift in (0.0, *(h * 10.0**k for k in range(-12, -4))):
            t = s + shift
            guess = [a + t * b for a, b in zip(base, current.tangent, strict=True)]
            try:
                trial = solve(guess, current.tangent, current.arc_length + t)
                break
            except (ArithmeticError, ValueError):
                continue
        else:
            break
        s = t
        level = check(trial)
        if abs(level) <= abs(value):
            best, value = trial, level
        if level == 0.0 or high - low < 1e-13 * max(1.0, h):
            break
        if (level > 0.0) == (at_high > 0.0):
            high, at_high = s, level
            at_low = 0.5 * at_low if side == 1 else at_low
            side = 1
        else:
            low, at_low = s, level
            at_high = 0.5 * at_high if side == -1 else at_high
            side = -1
        if abs(level) < 1e-14 * max(abs(before), abs(after)):
            break
    return CurveEvent(name, best, value)


@_equation("EQ-DYN-CONT-002")
def _second_direction(
    point: CurvePoint, scale: Sequence[float]
) -> tuple[float, ...] | None:
    """Return the second null direction of the Jacobian matrix.

    References:
        [EQ-DYN-CONT-002]. The smallest singular vector of the matrix bordered
        by the tangent is taken.

    """
    rows = [list(map(mul, row, scale)) for row in point.jacobian]
    matrix = tuple(map(tuple, [*rows, list(point.tangent)]))
    split = singular_value_decomposition(matrix)
    column = [row[-1] for row in split.v]
    return tuple(a * s for a, s in zip(column, scale, strict=True))
