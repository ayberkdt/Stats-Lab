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
from uncertis.core._checks import finite_real, integer_at_least, positive_real
from uncertis.numerics.linalg import singular_value_decomposition

__all__ = ["ContinuationError", "Curve", "CurveEvent", "CurvePoint", "trace_curve"]

Rows = Sequence[Sequence[float]]
Problem = Callable[[Sequence[float]], tuple[Sequence[float], Rows]]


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

    @_equation("EQ-DYN-CONT-001")
    def solve(
        self, guess: Sequence[float], normal: Sequence[float], arc: float
    ) -> CurvePoint:
        """Return the point of the curve in a plane with its tangent.

        References:
            [EQ-DYN-CONT-001]. One correction is made.

        """
        v, rows, count = self.correct(guess, normal)
        return self.point(v, rows, self.tangent(rows, normal), arc, count)

    @_equation("EQ-DYN-CONT-001")
    def point(
        self,
        v: Sequence[float],
        rows: Rows,
        tangent: Sequence[float],
        arc: float,
        count: int,
    ) -> CurvePoint:
        """Return a point in the units of the user.

        References:
            [EQ-DYN-CONT-001]. No equation is evaluated.

        """
        return CurvePoint(
            point=tuple(map(mul, v, self.scale)),
            tangent=tuple(tangent),
            arc_length=arc,
            iterations=count,
            jacobian=tuple(
                tuple(a / s for a, s in zip(row, self.scale, strict=True))
                for row in rows
            ),
        )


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

    def tested(point: CurvePoint) -> dict[str, float]:
        """Return the values of all test functions at a point.

        References:
            [EQ-DYN-CONT-001]. The functions of the caller are evaluated.

        """
        return {k: finite_real(check(point), k) for k, check in checks.items()}

    finest = 1e3 * positive_real(min_step, "min_step")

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
                current = tracer.solve(guess, toward, away)
                break
            except (ArithmeticError, ValueError):
                away *= 0.5
        else:
            raise ContinuationError("the second branch could not be entered")
    else:
        current = tracer.solve(first, normal, 0.0)
    if accepted is not None:
        accepted(current)
    points = [current]
    events: list[CurveEvent] = []
    values = tested(current)
    side = _branch_test(current, widths)
    earlier: tuple[CurvePoint, dict[str, float], float] | None = None
    limit = positive_real(max_step, "max_step")
    message = "the largest number of points was reached"
    while len(points) < integer_at_least(max_points, "max_points"):
        t = current.tangent
        near = _Search(tracer, current)
        crossing: CurveEvent | None = None
        try:
            base = [a / s for a, s in zip(current.point, widths, strict=True)]
            guess = [a + h * b for a, b in zip(base, t, strict=True)]
            fresh = tracer.solve(guess, t, current.arc_length + h)
            turned = _branch_test(fresh, widths)
            if h > finest and turned == 0.0:
                raise ContinuationError("the step ends at a branch point")
            if h > finest and math.fsum(map(mul, t, fresh.tangent)) < 0.8:
                raise ContinuationError("the curve turns too fast for the step")
            if side * turned < 0.0 and (branch_points or h > finest):
                crossing = _branch_point(
                    near, near.end(current, side), near.end(fresh, turned), h > finest
                )
        except (ArithmeticError, ValueError):
            h *= 0.5
            if h < min_step:
                message = "the step became too small"
                break
            continue
        if branch_points and crossing is not None:
            events.append(crossing)
        elif branch_points and earlier is not None:
            events += _two_branch_points(
                near,
                near.end(earlier[0], earlier[2]),
                near.end(current, side),
                near.end(fresh, turned),
            )
        new = tested(fresh)
        for name, check in checks.items():
            before, after = values[name], new[name]
            if after == 0.0:
                # A zero at a point belongs to the step before it.
                after = new[name] = -math.copysign(5e-324, before)
            a, b = near.end(current, before), near.end(fresh, after)
            if before and (before > 0.0) != (after > 0.0):
                events.append(_locate(name, check, near, a, b))
            elif earlier is not None:
                behind = near.end(earlier[0], earlier[1][name])
                middle = _other_sign(check, near, behind, a, b)
                if middle is not None:
                    events.append(_locate(name, check, near, behind, middle))
                    events.append(_locate(name, check, near, middle, b))
        earlier, side = (current, values, side), turned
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


@dataclass(frozen=True, slots=True)
class _End:
    """An end of an interval in which a test function is searched for a zero.

    Attributes:
        place: Coordinate along the tangent of a known point.
        value: The test function.
        point: The point of the curve.
        at: This point in scaled unknowns.
        slope: Its derivative by the coordinate.

    References:
        [EQ-DYN-CONT-002].

    """

    place: float
    value: float
    point: CurvePoint
    at: tuple[float, ...]
    slope: tuple[float, ...]


class _Search:
    """The curve near one of its points as a function of one coordinate.

    References:
        [EQ-DYN-CONT-002].

    """

    __slots__ = ("base", "known", "tracer")

    @_equation("EQ-DYN-CONT-002")
    def __init__(self, tracer: _Tracer, known: CurvePoint) -> None:
        """Store the known point.

        References:
            [EQ-DYN-CONT-002]. The coordinate is measured along the tangent there.

        """
        self.tracer = tracer
        self.known = known
        self.base = [a / s for a, s in zip(known.point, tracer.scale, strict=True)]

    @_equation("EQ-DYN-CONT-002")
    def end(self, point: CurvePoint, value: float) -> _End:
        """Return a point of the curve with its coordinate.

        References:
            [EQ-DYN-CONT-002]. The point is projected on the tangent.

        """
        at = tuple(a / s for a, s in zip(point.point, self.tracer.scale, strict=True))
        normal = self.known.tangent
        rate = math.fsum(map(mul, normal, point.tangent))
        return _End(
            place=math.fsum(
                n * (a - b) for n, a, b in zip(normal, at, self.base, strict=True)
            ),
            value=value,
            point=point,
            at=at,
            slope=tuple(v / rate for v in point.tangent),
        )

    @_equation("EQ-DYN-CONT-002")
    def between(
        self, a: _End, b: _End, place: float
    ) -> tuple[list[float], list[float]]:
        """Return the cubic function between two points and its derivative.

        References:
            [EQ-DYN-CONT-002]. It has the values and derivatives of both ends.

        """
        h = b.place - a.place
        s = (place - a.place) / h
        value, rate = [], []
        for x, y, u, v in zip(a.at, b.at, a.slope, b.slope, strict=True):
            c = 3.0 * (y - x) - h * (2.0 * u + v)
            d = h * (u + v) - 2.0 * (y - x)
            value.append(x + s * (h * u + s * (c + s * d)))
            rate.append(u + s * (2.0 * c + 3.0 * s * d) / h)
        return value, rate

    @_equation("EQ-DYN-CONT-002")
    def visit(
        self, check: Callable[[CurvePoint], float], a: _End, b: _End, place: float
    ) -> _End:
        """Return the point of the curve at a place between two others.

        Raises:
            ContinuationError: If the correction does not converge.

        References:
            [EQ-DYN-CONT-002]. The cubic function predicts the point.

        """
        guess, _ = self.between(a, b, place)
        arc = self.known.arc_length + place
        point = self.tracer.solve(guess, self.known.tangent, arc)
        return replace(self.end(point, check(point)), place=place)


@_equation("EQ-DYN-CONT-002")
def _branch_point(near: _Search, first: _End, last: _End, strict: bool) -> CurveEvent:
    """Return the branch point between two points of a curve.

    Args:
        near: The curve near the first point.
        first: The first point with the bordered determinant there.
        last: The last one with a determinant of the other sign.
        strict: Whether a step to another curve is an error.

    Raises:
        ContinuationError: If the points belong to different curves.

    References:
        [EQ-DYN-CONT-002]. The correction is singular at the place itself. It is
        therefore enclosed up to a small distance and interpolated.

    """

    @_equation("EQ-DYN-CONT-002")
    def check(point: CurvePoint) -> float:
        """Return the bordered determinant.

        References:
            [EQ-DYN-CONT-002]. The determinant is evaluated.

        """
        return _branch_test(point, near.tracer.scale)

    h = last.place - first.place
    size = max(abs(first.value), abs(last.value))
    gap = 1e-4 * h
    low, high = first, last
    left, right = first.value, last.value
    side = 0
    for _ in range(60):
        if high.place - low.place <= 2.5 * gap:
            break
        s = (low.place * right - high.place * left) / (right - left)
        s = min(max(s, low.place + gap), high.place - gap)
        for shift in (0.0, 0.5 * gap, -0.5 * gap):
            try:
                trial = near.visit(check, low, high, s + shift)
                break
            except (ArithmeticError, ValueError):
                continue
        else:
            break
        if (trial.value > 0.0) == (last.value > 0.0):
            high, right = trial, trial.value
            left = 0.5 * left if side == 1 else left
            side = 1
        else:
            low, left = trial, trial.value
            right = 0.5 * right if side == -1 else right
            side = -1
    share = low.value / (low.value - high.value)
    place = low.place + share * (high.place - low.place)
    if strict:
        beside = [max(abs(low.value), abs(high.value)) * 1e-3]
        for shift in (-1e-7 * h, 1e-7 * h):
            try:
                beside.append(abs(near.visit(check, low, high, place + shift).value))
            except (ArithmeticError, ValueError):
                continue
        if max(beside) > 1e-5 * size:
            raise ContinuationError("the step ends on another curve")
    v, slope = near.between(low, high, place)
    length = math.sqrt(math.fsum(map(mul, slope, slope)))
    point = near.tracer.point(
        v,
        near.tracer.evaluate(v)[1],
        [a / length for a in slope],
        near.known.arc_length + place,
        0,
    )
    return CurveEvent("branch", point, check(point))


@_equation("EQ-DYN-CONT-002")
def _other_sign(
    check: Callable[[CurvePoint], float],
    near: _Search,
    left: _End,
    best: _End,
    right: _End,
) -> _End | None:
    """Return a point between two zeros of a function with one sign at three points.

    Args:
        check: The test function.
        near: The curve near the second point.
        left: The first point.
        best: The second point.
        right: The third point.

    References:
        [EQ-DYN-CONT-002]. If the function is smallest at the second point, its
        minimum is searched by parabolas until it is negative or settles.

    """
    sign = math.copysign(1.0, best.value)
    if not 0.0 < sign * best.value <= min(sign * left.value, sign * right.value):
        return None
    for _ in range(12):
        a, b = best.place - left.place, right.place - best.place
        rise = sign * (left.value - best.value) / a
        fall = sign * (right.value - best.value) / b
        bend = (rise + fall) / (a + b)
        move = 0.5 * (rise * b - fall * a) / (a + b) / bend if bend > 0.0 else 0.0
        if abs(move) < 1e-3 * (a + b):
            move = math.copysign(1e-3 * (a + b), b - a)
        place = best.place + min(max(move, -0.9 * a), 0.9 * b)
        ends = (left, best) if place < best.place else (best, right)
        try:
            trial = near.visit(check, *ends, place)
        except (ArithmeticError, ValueError):
            return None
        if sign * trial.value < 0.0:
            return trial
        settled = sign * trial.value > 0.99 * sign * best.value
        if sign * trial.value < sign * best.value:
            left, right = (left, best) if place < best.place else (best, right)
            best = trial
        elif place < best.place:
            left = trial
        else:
            right = trial
        if settled:
            break
    return None


@_equation("EQ-DYN-CONT-002")
def _two_branch_points(
    near: _Search, left: _End, middle: _End, right: _End
) -> list[CurveEvent]:
    """Return two branch points that lie within one or two steps.

    References:
        [EQ-DYN-CONT-002]. The bordered determinant is the test function.

    """

    @_equation("EQ-DYN-CONT-002")
    def check(point: CurvePoint) -> float:
        """Return the bordered determinant.

        References:
            [EQ-DYN-CONT-002]. The determinant is evaluated.

        """
        return _branch_test(point, near.tracer.scale)

    found = _other_sign(check, near, left, middle, right)
    if found is None:
        return []
    try:
        return [
            _branch_point(near, left, found, True),
            _branch_point(near, found, right, True),
        ]
    except (ArithmeticError, ValueError):
        # The point belongs to another curve.
        return []


@_equation("EQ-DYN-CONT-002")
def _locate(
    name: str,
    check: Callable[[CurvePoint], float],
    near: _Search,
    low: _End,
    high: _End,
) -> CurveEvent:
    """Return the zero of a test function between two points of the curve.

    Args:
        name: Name of the test function.
        check: The test function.
        near: The curve near a known point.
        low: One point.
        high: The other one, where the function has the other sign.

    References:
        [EQ-DYN-CONT-002]. Secant steps are kept inside the bracket.

    """
    h, size = high.place - low.place, max(abs(low.value), abs(high.value))
    left, right = low.value, high.value
    best = low if abs(left) < abs(right) else high
    side = stalled = 0
    for _ in range(60):
        if abs(best.value) < 1e-14 * size or high.place - low.place < 1e-13 * h:
            break
        # Beside a branch point the corrections lose digits, and the value does too.
        if stalled > 2 and high.place - low.place < 1e-6 * h:
            break
        s = (low.place * right - high.place * left) / (right - left)
        if not low.place < s < high.place:
            s = 0.5 * (low.place + high.place)
        for shift in (0.0, *(h * 10.0**k for k in range(-12, -4))):
            try:
                trial = near.visit(check, low, high, s + shift)
                break
            except (ArithmeticError, ValueError):
                continue
        else:
            break
        stalled += 1
        if abs(trial.value) <= abs(best.value):
            best, stalled = trial, 0
        if (trial.value > 0.0) == (high.value > 0.0):
            high, right = trial, trial.value
            left = 0.5 * left if side == 1 else left
            side = 1
        else:
            low, left = trial, trial.value
            right = 0.5 * right if side == -1 else right
            side = -1
    return CurveEvent(name, best.point, best.value)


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
