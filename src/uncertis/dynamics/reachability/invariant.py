"""Sets that a disturbed linear system does not leave.

References:
    [REF-RAKOVIC-ETAL-2005], [REF-KOLMANOVSKY-GILBERT-1998], [REF-BLANCHINI-1999].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.linalg import cholesky, eigen_nonsymmetric, symmetric_eigen
from uncertis.numerics.matrix_equations import solve_stein
from uncertis.numerics.sets import (
    ConstrainedZonotope,
    ConvexSet,
    Ellipsoid,
    HalfSpaces,
    Relation,
    SumOfImages,
)
from uncertis.numerics.verified import (
    Interval,
    smallest_eigenvalue_bound,
    verified_inverse,
)

Matrix = tuple[tuple[float, ...], ...]
Rows = Sequence[Sequence[float]]

_UNIT = 2.0**-53


@dataclass(frozen=True)
class InvariantSet:
    """A set that a disturbed linear system never leaves.

    Args:
        region: The set. It contains the smallest invariant set.
        steps: Number of steps of the past that enter without an approximation.
        rate: Every step shrinks the distance to the origin at least by this factor, in
            the norm that the proof uses.

    References:
        [EQ-REACH-INV-001]. No other equation is evaluated.

    """

    region: SumOfImages
    steps: int
    rate: float

    @_equation("EQ-REACH-INV-001")
    def excess(self, direction: Sequence[float]) -> float:
        """Return a bound of how much further the set reaches than the smallest one.

        The older disturbances reach some point of the ball, which may lie on the other
        side.

        References:
            [EQ-REACH-INV-001]. No other equation is evaluated.

        """
        return 2.0 * self.region.parts[-1][1].support(direction)


@_equation("EQ-REACH-INV-001")
@_source("REF-RAKOVIC-ETAL-2005", where=None, relation="background")
def smallest_invariant_set(
    matrix: Rows,
    disturbance: ConvexSet,
    *,
    tolerance: float = 1e-3,
    max_steps: int = 500,
) -> InvariantSet:
    """Return a set close to the smallest one that ``x+ = A x + w`` never leaves.

    The states that disturbances of ``s`` steps can cause are a sum of images of one
    set. Older disturbances cause little; they are covered by a ball in the norm of a
    Lyapunov function. If this ball has the right radius, the sum is invariant.

    Args:
        matrix: The matrix ``A``; its eigenvalues lie inside of the unit circle.
        disturbance: The set of all ``w``. It may be flat, and need not contain zero.
        tolerance: Radius of the ball, relative to the largest effect of one step.
        max_steps: Largest number of steps.

    Raises:
        ValueError: If the system is not stable or a shape does not fit.
        ArithmeticError: If the tolerance is not reached or the proof fails.

    References:
        [EQ-REACH-INV-001], [REF-RAKOVIC-ETAL-2005]. No other equation is evaluated.

    """
    a = tuple(tuple(map(float, row)) for row in matrix)
    n = len(a)
    if any(len(row) != n for row in a) or disturbance.dimension != n:
        raise ValueError("the matrix must be square and fit the disturbance")
    positive_real(tolerance, "tolerance")
    norm = _Norm(a)
    unit = [[float(i == j) for j in range(n)] for i in range(n)]
    sides = [v.magnitude for v in disturbance.interval_hull()]
    images, lost, top = [unit], 0.0, 0.0
    for _ in range(integer_at_least(max_steps, "max_steps")):
        size = norm.of_image(images[-1], disturbance)
        top = max(top, size)
        radius = (size + lost) / (1.0 - norm.rate)
        # The disturbances of the last matrix are the first ones that the ball covers.
        if len(images) > 1 and radius <= tolerance * top:
            break
        fresh, miss = _next(a, images[-1], sides)
        lost += norm.of_box(miss) * (1.0 + 1e-15)
        images.append(fresh)
    else:
        raise ArithmeticError("the tolerance needs more steps")
    for room in (1e-9, 1e-6, 1e-3, 0.1):
        # The computed ball is a little larger than the one of the proof, which must
        # have room for it.
        larger = radius * (1.0 + room)
        ball = norm.ball(larger)
        if (size + lost + norm.rate * norm.radius_of(ball)) * (1.0 + 1e-15) <= larger:
            break
    else:
        raise ArithmeticError("rounding errors hide the proof")
    parts: list[tuple[Matrix | None, ConvexSet]] = [
        (None if k == 0 else tuple(map(tuple, m)), disturbance)
        for k, m in enumerate(images[:-1])
    ]
    region = SumOfImages((*parts, (None, ball)))
    return InvariantSet(region, len(images) - 1, norm.rate)


class _Norm:
    """The norm ``|L'x|`` in which one step of a stable system shrinks every vector.

    References:
        [EQ-REACH-INV-001]. No other equation is evaluated.

    """

    @_equation("EQ-REACH-INV-001")
    def __init__(self, a: Matrix) -> None:
        """Find the norm from an equation of Stein and prove the rate.

        References:
            [EQ-REACH-INV-001]. No other equation is evaluated.

        """
        n = len(a)
        radius = max(abs(v) for v in eigen_nonsymmetric(a)[0])
        if not radius < 1.0:
            raise ValueError("the system is not stable")
        goal = 0.5 * (1.0 + radius)
        scaled = tuple(tuple(v / goal for v in row) for row in a)
        turned = tuple(zip(*scaled, strict=True))
        unit = tuple(tuple(float(i == j) for j in range(n)) for i in range(n))
        found = solve_stein(turned, scaled, unit).solution
        weight = tuple(
            tuple(0.5 * (found[i][j] + found[j][i]) for j in range(n)) for i in range(n)
        )
        self.factor = cholesky(weight)
        self.size = n
        rows = [[Interval(v) for v in row] for row in self.factor]
        # ``P = L L'`` and ``r^2 P - A'P A`` in intervals.
        self.weight = [
            [_dot(rows[i][: min(i, j) + 1], rows[j][: min(i, j) + 1]) for j in range(n)]
            for i in range(n)
        ]
        half = [
            [_dot(self.weight[i], [Interval(row[j]) for row in a]) for j in range(n)]
            for i in range(n)
        ]
        image = [
            [
                _dot([Interval(row[i]) for row in a], [h[j] for h in half])
                for j in range(n)
            ]
            for i in range(n)
        ]
        largest = max(symmetric_eigen(weight)[0])
        for share in (0.5, 0.1, 0.01, 0.0):
            rate = goal * math.sqrt(1.0 - share / largest)
            rest = [
                [Interval(rate) * rate * p - q for p, q in zip(u, v, strict=True)]
                for u, v in zip(self.weight, image, strict=True)
            ]
            if smallest_eigenvalue_bound(rest) >= 0.0:
                self.rate = rate
                return
        raise ArithmeticError("the rate of decay could not be proved")

    @_equation("EQ-REACH-INV-001")
    def of_image(self, image: Rows, inside: ConvexSet) -> float:
        """Return a bound of the norm of ``M x`` for all ``x`` in a set.

        References:
            [EQ-REACH-INV-001]. No other equation is evaluated.

        """
        total = 0.0
        for k in range(self.size):
            # The component ``k`` of ``L'M x``.
            row = [
                math.fsum(self.factor[i][k] * image[i][j] for i in range(k, self.size))
                for j in range(self.size)
            ]
            slack = [
                4.0
                * _UNIT
                * math.fsum(
                    abs(self.factor[i][k] * image[i][j]) for i in range(k, self.size)
                )
                for j in range(self.size)
            ]
            reach = max(inside.support(row), inside.support([-v for v in row]))
            sides = inside.interval_hull()
            reach += math.fsum(
                s * v.magnitude for s, v in zip(slack, sides, strict=True)
            )
            total += reach * reach
        return math.sqrt(total) * (1.0 + 16.0 * _UNIT)

    @_equation("EQ-REACH-INV-001")
    def of_box(self, sides: Sequence[float]) -> float:
        """Return a bound of the norm of all vectors with entries up to given sizes.

        References:
            [EQ-REACH-INV-001]. No other equation is evaluated.

        """
        total = 0.0
        for k in range(self.size):
            part = math.fsum(
                abs(self.factor[i][k]) * sides[i] for i in range(k, self.size)
            )
            total += part * part
        return math.sqrt(total) * (1.0 + 16.0 * _UNIT)

    @_equation("EQ-REACH-INV-001")
    def ball(self, radius: float) -> Ellipsoid:
        """Return an ellipsoid around all vectors with a norm up to a number.

        References:
            [EQ-REACH-INV-001]. No other equation is evaluated.

        """
        inverse = verified_inverse(self.weight)
        size = Interval(radius) * radius
        middle = [[(size * v).midpoint for v in row] for row in inverse]
        spread = math.fsum(
            (size * v - m).magnitude
            for row, line in zip(inverse, middle, strict=True)
            for v, m in zip(row, line, strict=True)
        )
        n = self.size
        shape = tuple(
            tuple(
                0.5 * (middle[i][j] + middle[j][i])
                + (2.0 * spread * (1.0 + 1e-9) if i == j else 0.0)
                for j in range(n)
            )
            for i in range(n)
        )
        return Ellipsoid((0.0,) * n, shape, Relation.OUTER)

    @_equation("EQ-REACH-INV-001")
    def radius_of(self, ball: Ellipsoid) -> float:
        """Return a bound of the norm of all vectors in an ellipsoid.

        References:
            [EQ-REACH-INV-001]. No other equation is evaluated.

        """
        n = self.size
        columns = [[Interval(row[k]) for row in self.factor] for k in range(n)]
        half = [
            [_dot([Interval(v) for v in row], c) for c in columns] for row in ball.shape
        ]
        square = [
            [-_dot(columns[i], [h[j] for h in half]) for j in range(n)]
            for i in range(n)
        ]
        return math.sqrt(-smallest_eigenvalue_bound(square)) * (1.0 + 4.0 * _UNIT)


@_equation("EQ-REACH-INV-001")
def _next(
    a: Matrix, image: Rows, sides: Sequence[float]
) -> tuple[list[list[float]], list[float]]:
    """Return ``A M`` and what rounding does to ``A M w`` for ``w`` in a box.

    References:
        [EQ-REACH-INV-001]. No other equation is evaluated.

    """
    n = len(a)
    found, miss = [], []
    for row in a:
        fresh, total = [], []
        for j in range(n):
            products = [v * line[j] for v, line in zip(row, image, strict=True)]
            fresh.append(math.fsum(products))
            total.append(4.0 * _UNIT * math.fsum(map(abs, products)) * sides[j])
        found.append(fresh)
        miss.append(math.fsum(total))
    return found, miss


@_equation("EQ-REACH-INV-001")
def _dot(first: Sequence[Interval], second: Sequence[Interval]) -> Interval:
    """Return a scalar product of intervals.

    References:
        [EQ-REACH-INV-001]. No other equation is evaluated.

    """
    total = Interval(0.0)
    for a, b in zip(first, second, strict=True):
        total = total + a * b
    return total


@dataclass(frozen=True)
class InvariantRegion:
    """Limits inside of given limits that a linear system never breaks.

    Args:
        region: The region, described by inequalities.
        steps: Number of steps that had to be looked ahead.
        inside: The region as a set for computations.

    References:
        [EQ-REACH-INV-002]. No other equation is evaluated.

    """

    region: HalfSpaces
    steps: int
    inside: ConstrainedZonotope


@_equation("EQ-REACH-INV-002")
@_source("REF-KOLMANOVSKY-GILBERT-1998", where=None, relation="background")
def largest_invariant_region(
    matrix: Rows,
    box: Sequence[tuple[float, float]],
    *,
    limits: HalfSpaces | None = None,
    disturbance: ConvexSet | None = None,
    max_steps: int = 200,
) -> InvariantRegion:
    """Return nearly all states from which ``x+ = A x + w`` never breaks its limits.

    An inequality ``h'x <= k`` holds after a step for all disturbances if
    ``(A'h)'x <= k - max h'w``. This is one more inequality for the present state, and
    so on. An inequality that follows from the others ends its chain.

    Args:
        matrix: The matrix ``A``.
        box: Limits of every state.
        limits: More limits.
        disturbance: The set of all ``w``.
        max_steps: Largest number of steps to look ahead.

    Returns:
        The region. It lies inside of the largest one; the difference is a share of
        ``1e-12`` of the limits, which makes the proof safe against rounding.

    Raises:
        ValueError: If there is no such state, or a shape does not fit.
        ArithmeticError: If the chains do not end. This happens for systems that are not
            stable.

    References:
        [EQ-REACH-INV-002], [REF-KOLMANOVSKY-GILBERT-1998]. No other equation is
        evaluated.

    """
    a = tuple(tuple(map(float, row)) for row in matrix)
    n = len(a)
    sizes = [max(abs(low), abs(high)) for low, high in box]
    if any(len(row) != n for row in a) or len(box) != n:
        raise ValueError("the matrix must be square and fit the box")
    given = HalfSpaces.from_box(box)
    rows = [*given.normals, *(limits.normals if limits else ())]
    levels = [*given.levels, *(limits.levels if limits else ())]
    inside = ConstrainedZonotope.from_box(box)
    if limits is not None:
        inside = limits.within(box)
    front = list(zip(rows, levels, strict=True))
    for step in range(1, integer_at_least(max_steps, "max_steps") + 1):
        fresh = []
        for h, k in front:
            products = [
                [v * row[j] for v, row in zip(h, a, strict=True)] for j in range(n)
            ]
            ahead = tuple(math.fsum(p) for p in products)
            loss = 0.0 if disturbance is None else disturbance.support(h)
            blur = (
                4.0
                * _UNIT
                * math.fsum(
                    math.fsum(map(abs, p)) * s
                    for p, s in zip(products, sizes, strict=True)
                )
            )
            level = k - loss - blur - 1e-12 * (abs(k) + abs(loss))
            fresh.append((ahead, level))
        front = []
        for h, k in fresh:
            if inside.support(h) > k:
                inside = inside.cut(h, k)
                front.append((h, k))
                rows.append(h)
                levels.append(k)
        if inside.is_empty():
            raise ValueError("there is no state from which the limits always hold")
        if not front:
            region = HalfSpaces(tuple(rows), tuple(levels))
            return InvariantRegion(region, step - 1, inside)
    raise ArithmeticError("the look ahead does not end; the system may not be stable")
