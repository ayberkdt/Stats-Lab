"""Mean values and medians on Lie groups, with a statement about uniqueness.

The mean ``m`` of group elements solves ``sum_i w_i log(m^(-1) x_i) = 0``. For rotations
this is the place with the smallest sum of squared angles. For poses, where no distance
is the same from both sides, the equation is still symmetric: the mean moves with the
data, whether the base frame or the body frame is changed ([EQ-LIE-MEAN-001]).

There may be more than one solution, and an iteration finds the one that is near its
start. Two tests answer whether the result is the only one. The first one is a theorem:
if all rotations lie in a ball with a radius below 90 degrees, the mean is unique
([EQ-LIE-MEAN-002]). The second one is a search through all rotations with bounds, which
also works for data that are spread further ([EQ-LIE-MEAN-003]).

Main entry points:
    ``intrinsic_mean``: mean, covariance and the statement about uniqueness.
    ``intrinsic_median``: the place with the smallest sum of distances; single wrong
        elements hardly move it.

Assumptions:
    The group is built from rotations, translations and motions.

Common pitfalls:
    - The average of quaternions, scaled to length one, is another mean. Both agree for
      data that are close together.
    - ``unique`` is ``None`` when neither test gives an answer. The mean may still be
      the only one.

References:
    [EQ-LIE-MEAN-001], [EQ-LIE-MEAN-002], [EQ-LIE-MEAN-003], [EQ-LIE-MEAN-004],
    [REF-KARCHER-1977], [REF-AFSARI-2011], [REF-PENNEC-ARSIGNY-2013].

"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.lie.groups import (
    SO3,
    CutLocusError,
    DirectProduct,
    GroupElement,
    LieGroup,
    PlanarMotions,
    SpatialMotions,
)
from uncertis.numerics.linalg import lu_solve

__all__ = ["GroupMean", "intrinsic_mean", "intrinsic_median"]

_HALF = 0.5 * math.pi
# Cells below this size are used as start values (radian).
_SMALL_CELL = 0.02


@dataclass(frozen=True)
class GroupMean:
    """A mean or median of group elements.

    Args:
        element: The mean.
        covariance: Second moments of ``log(m^(-1) x_i)``, in the frame of the mean.
        residual: Length of the mean of these vectors; zero at an exact mean.
        iterations: Number of steps.
        converged: Whether the last step was below the tolerance.
        radius: Largest angle between a rotation of the data and the center of a ball
            that contains all of them.
        unique: ``True`` if no other element is better, ``False`` if a better or an
            equally good one was found, ``None`` without an answer.

    References:
        [EQ-LIE-MEAN-001], [EQ-LIE-MEAN-002], [REF-AFSARI-2011].

    """

    element: GroupElement
    covariance: tuple[tuple[float, ...], ...]
    residual: float
    iterations: int
    converged: bool
    radius: float
    unique: bool | None


@_equation("EQ-LIE-MEAN-001")
@_equation("EQ-LIE-MEAN-002")
@_equation("EQ-LIE-MEAN-003")
@_source("REF-KARCHER-1977", where=None, relation="background")
@_source("REF-AFSARI-2011", where=None, relation="background")
@_source("REF-PENNEC-ARSIGNY-2013", where=None, relation="background")
def intrinsic_mean(
    elements: Sequence[GroupElement],
    weights: Sequence[float] | None = None,
    *,
    start: GroupElement | None = None,
    tolerance: float = 1e-13,
    max_iterations: int = 100,
    search: bool = False,
    max_cells: int = 200_000,
) -> GroupMean:
    """Return the mean of group elements.

    Newton's method is used. The covariance has no correction for the number of
    elements.

    Args:
        elements: Elements of one group.
        weights: Weights that are not negative; equal ones by default.
        start: Another start value than the first element.
        tolerance: Largest length of the last step.
        max_iterations: Largest number of steps.
        search: For rotations of the space: look through all rotations and return the
            best mean of all.
        max_cells: Largest number of cells of this search.

    Returns:
        The mean with ``unique``. Look at ``converged`` as well.

    Raises:
        ValueError: If the elements or weights do not fit.
        CutLocusError: If the data contain a half turn relative to every start that was
            tried.

    References:
        [EQ-LIE-MEAN-001], [EQ-LIE-MEAN-002], [EQ-LIE-MEAN-003], [REF-KARCHER-1977],
        [REF-AFSARI-2011], [REF-PENNEC-ARSIGNY-2013].

    """
    integer_at_least(max_cells, "max_cells")
    group, shares = _checked(elements, weights)
    positive_real(tolerance, "tolerance")
    mean, steps, converged = _descended(
        elements, shares, start or elements[0], tolerance, max_iterations
    )
    verdict: bool | None = None
    if search and converged:
        if group != SO3:
            raise ValueError("the search is made for rotations of the space")
        mean, verdict = _searched(elements, shares, mean, tolerance, max_cells)
    vectors = [x.minus(mean) for x in elements]
    center = [_sum(shares, [v[i] for v in vectors]) for i in range(group.dimension)]
    covariance = tuple(
        tuple(
            _sum(shares, [v[i] * v[j] for v in vectors]) for j in range(group.dimension)
        )
        for i in range(group.dimension)
    )
    radius = 0.0
    unique: bool | None = True
    for turns in _rotations(elements):
        used = [t for t, w in zip(turns, shares, strict=True) if w > 0.0]
        found = _ball(used)
        radius = max(radius, found)
        if found >= _HALF * (1.0 - 1e-12):
            unique = None
    answer: bool | None = unique if verdict is None else verdict
    if not converged:
        answer = None
    return GroupMean(mean, covariance, _norm(center), steps, converged, radius, answer)


@_equation("EQ-LIE-MEAN-004")
@_source("REF-FLETCHER-ETAL-2009", where=None, relation="background")
def intrinsic_median(
    elements: Sequence[GroupElement],
    weights: Sequence[float] | None = None,
    *,
    start: GroupElement | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 2000,
) -> GroupMean:
    """Return the element with the smallest weighted sum of the lengths of the steps.

    Weiszfeld's method is used: a sequence of means whose weights are divided by the
    distances. The length of a step uses the units of the vectors as they are; scale
    positions if they dominate.

    Returns:
        The median. ``unique`` is always ``None``. The covariance belongs to the median
        as the center.

    Raises:
        ValueError: If the elements or weights do not fit.

    References:
        [EQ-LIE-MEAN-004], [REF-FLETCHER-ETAL-2009].

    """
    group, shares = _checked(elements, weights)
    positive_real(tolerance, "tolerance")
    if start is None:
        start = _descended(elements, shares, elements[0], 1e-6, 50)[0]
    median = start
    converged = False
    steps = 0
    vectors = [x.minus(median) for x in elements]
    for count in range(1, max_iterations + 1):
        steps = count
        lengths = [_norm(v) for v in vectors]
        spread = _sum(shares, lengths)
        if not spread:
            converged = True
            break
        # At a data point the sum has a corner; it is the median if the pull of the
        # others is weaker than its own weight.
        floor = 1e-12 * spread
        near = [i for i, d in enumerate(lengths) if d <= floor]
        pulls = [
            0.0 if d <= floor else w / d for w, d in zip(shares, lengths, strict=True)
        ]
        force = [_sum(pulls, [v[i] for v in vectors]) for i in range(group.dimension)]
        strength, own = _norm(force), math.fsum(shares[i] for i in near)
        if strength <= own * (1.0 + 1e-12):
            converged = True
            break
        share = (1.0 - own / strength) / math.fsum(pulls)
        step = [share * f for f in force]
        median = median.plus(step)
        vectors = [x.minus(median) for x in elements]
        if _norm(step) <= tolerance * spread:
            converged = True
            break
    covariance = tuple(
        tuple(
            _sum(shares, [v[i] * v[j] for v in vectors]) for j in range(group.dimension)
        )
        for i in range(group.dimension)
    )
    lengths = [_norm(v) for v in vectors]
    pulls = [w / d if d > 0.0 else 0.0 for w, d in zip(shares, lengths, strict=True)]
    force = [_sum(pulls, [v[i] for v in vectors]) for i in range(group.dimension)]
    radius = max((_ball(turns) for turns in _rotations(elements)), default=0.0)
    return GroupMean(median, covariance, _norm(force), steps, converged, radius, None)


@_equation("EQ-LIE-MEAN-001")
def _checked(
    elements: Sequence[GroupElement], weights: Sequence[float] | None
) -> tuple[LieGroup, list[float]]:
    """Return the group and weights with the sum one.

    References:
        [EQ-LIE-MEAN-001]. No equation is evaluated.

    """
    if not elements:
        raise ValueError("at least one element is needed")
    group = elements[0].group
    if any(x.group != group for x in elements):
        raise ValueError("the elements belong to different groups")
    if weights is None:
        return group, [1.0 / len(elements)] * len(elements)
    shares = [float(w) for w in weights]
    if len(shares) != len(elements):
        raise ValueError("one weight is needed for each element")
    total = math.fsum(shares)
    if any(not w >= 0.0 for w in shares) or not 0.0 < total < math.inf:
        raise ValueError("the weights must not be negative and not all zero")
    return group, [w / total for w in shares]


@_equation("EQ-LIE-MEAN-001")
@_source("REF-PENNEC-ARSIGNY-2013", where=None, relation="background")
def _descended(
    elements: Sequence[GroupElement],
    shares: Sequence[float],
    start: GroupElement,
    tolerance: float,
    max_iterations: int,
) -> tuple[GroupElement, int, bool]:
    """Return a solution of the equation of the mean near a start value.

    References:
        [EQ-LIE-MEAN-001], [REF-PENNEC-ARSIGNY-2013].

    """
    group = start.group
    n = group.dimension
    mean = start
    before = math.inf
    for step in range(1, max_iterations + 1):
        for nudge in range(4):
            try:
                vectors = [x.minus(mean) for x in elements]
                break
            except CutLocusError:
                if nudge == 3:
                    raise
                # Leave the half turn in a direction that belongs to no data point.
                mean = mean.plus([1e-3 * math.sin(1.0 + i + nudge) for i in range(n)])
        center = [_sum(shares, [v[i] for v in vectors]) for i in range(n)]
        matrix = [[0.0] * n for _ in range(n)]
        for w, v in zip(shares, vectors, strict=True):
            if w:
                for row, other in zip(
                    matrix, group.inverse_left_jacobian(v), strict=True
                ):
                    for j, value in enumerate(other):
                        row[j] += w * value
        size = _norm(center)
        move = list(lu_solve(tuple(tuple(row) for row in matrix), tuple(center)))
        # Far from the solution the plain step is safer than Newton's.
        if _norm(move) > 2.0 * size:
            move = center
        mean = mean.plus(move)
        length = _norm(move)
        scale = max(1.0, max(map(_norm, vectors)))
        if length <= tolerance * scale or (length >= before and length < 1e-9 * scale):
            return mean, step, True
        before = length
    return mean, max_iterations, False


@_equation("EQ-LIE-MEAN-002")
def _rotations(elements: Sequence[GroupElement]) -> list[list[GroupElement]]:
    """Return the rotations of the space and of the plane that the data contain.

    Rotations of the plane are written as rotations of the space about one axis.

    References:
        [EQ-LIE-MEAN-002]. No equation is evaluated.

    """
    group = elements[0].group
    if isinstance(group, DirectProduct):
        columns = zip(*(group.split(x) for x in elements), strict=True)
        return [turns for column in columns for turns in _rotations(column)]
    if isinstance(group, SpatialMotions):
        return [[GroupElement(SO3, x.data[:4]) for x in elements]]
    if isinstance(group, PlanarMotions):
        angles = [math.atan2(x.data[1], x.data[0]) for x in elements]
        return [[SO3.exp((0.0, 0.0, a)) for a in angles]]
    return []


@_equation("EQ-LIE-MEAN-002")
@_source("REF-ARNAUDON-NIELSEN-2013", where=None, relation="background")
def _ball(turns: Sequence[GroupElement]) -> float:
    """Return the radius of a ball that contains all rotations, close to the smallest.

    The center moves towards the farthest rotation with steps that become shorter.

    References:
        [EQ-LIE-MEAN-002], [REF-ARNAUDON-NIELSEN-2013].

    """
    center = turns[0]
    best = math.inf
    for step in range(1, 60):
        angles = [SO3.angle(center, t) for t in turns]
        farthest = max(range(len(turns)), key=angles.__getitem__)
        if angles[farthest] < best:
            best = angles[farthest]
        if best <= 0.0 or step == 59:
            break
        q = center.between(turns[farthest]).data
        sign = -1.0 if q[0] < 0.0 else 1.0
        length = math.sqrt(q[1] ** 2 + q[2] ** 2 + q[3] ** 2)
        factor = sign * angles[farthest] / (length * (step + 1))
        center = center.plus([factor * v for v in q[1:]])
    return best


@_equation("EQ-LIE-MEAN-003")
@_source("REF-HARTLEY-KAHL-2009", where=None, relation="background")
def _searched(
    elements: Sequence[GroupElement],
    shares: Sequence[float],
    mean: GroupElement,
    tolerance: float,
    max_cells: int,
) -> tuple[GroupElement, bool | None]:
    """Return the best mean of all rotations and say whether it is the only one.

    The rotation vectors of all rotations relative to the mean fill a ball. Cubes in it
    are cut into eight parts until a bound excludes them, or until they lie so close to
    the mean that the sum is convex there. Small cubes that remain show the way to other
    solutions.

    References:
        [EQ-LIE-MEAN-003], [REF-HARTLEY-KAHL-2009].

    """
    data: list[tuple[float, tuple[float, ...]]] = []

    @_equation("EQ-LIE-MEAN-003")
    def bounds(vector: Sequence[float], reach: float) -> tuple[float, float]:
        """Return the sum at the center of a cell and a bound of it in the cell.

        References:
            [EQ-LIE-MEAN-003]. No other equation is evaluated.

        """
        a = SO3.exp(vector).data
        back = (a[0], -a[1], -a[2], -a[3])
        value = plain = smooth = rough = 0.0
        pull = [0.0, 0.0, 0.0]
        for w, b in data:
            q = _between(back, b)
            length = math.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
            angle = 2.0 * math.atan2(length, abs(q[0]))
            square = w * angle * angle
            value += square
            low = w * (angle - reach) ** 2 if angle > reach else 0.0
            plain += low
            if angle + reach < math.pi:
                smooth += square
                if length:
                    factor = w * math.copysign(angle / length, q[0])
                    pull[0] += factor * q[1]
                    pull[1] += factor * q[2]
                    pull[2] += factor * q[3]
            else:
                rough += low
        return value, max(plain, smooth - 2.0 * reach * _norm(pull) + rough)

    used = 0
    while True:
        data[:] = [
            (w, mean.between(x).data)
            for w, x in zip(shares, elements, strict=True)
            if w
        ]
        reached = bounds((0.0, 0.0, 0.0), 0.0)[0]
        farthest = max(2.0 * math.acos(min(1.0, abs(b[0]))) for _, b in data)
        convex = math.pi - farthest
        margin = 1e-11 * max(1.0, reached)
        waiting = [(0.0, (0.0, 0.0, 0.0), math.pi)]
        better: GroupElement | None = None
        twin = False
        while waiting and better is None and not twin:
            if used >= max_cells:
                return mean, None
            used += 1
            _, middle, half = heapq.heappop(waiting)
            quarter = 0.5 * half
            reach = math.sqrt(3.0) * quarter
            for corner in range(8):
                center = (
                    middle[0] + (quarter if corner & 1 else -quarter),
                    middle[1] + (quarter if corner & 2 else -quarter),
                    middle[2] + (quarter if corner & 4 else -quarter),
                )
                distance = _norm(center)
                if distance - reach > math.pi or distance + reach < convex:
                    continue
                value, bound = bounds(center, reach)
                if bound > reached + margin:
                    continue
                if value < reached - margin:
                    better = mean.plus(center)
                    break
                if quarter < _SMALL_CELL:
                    other = _descended(
                        elements, shares, mean.plus(center), tolerance, 100
                    )[0]
                    value = bounds(other.minus(mean), 0.0)[0]
                    if value < reached - margin:
                        better = other
                        break
                    if SO3.angle(mean, other) > 1e-6 and value <= reached + margin:
                        twin = True
                        break
                heapq.heappush(waiting, (bound, center, quarter))
        if better is None:
            return mean, not twin
        mean = _descended(elements, shares, better, tolerance, 100)[0]


@_equation("EQ-LIE-GROUP-001")
def _between(back: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    """Return the product of two quaternions.

    References:
        [EQ-LIE-GROUP-001]. No other equation is evaluated.

    """
    w, x, y, z = back
    return (
        w * b[0] - x * b[1] - y * b[2] - z * b[3],
        w * b[1] + x * b[0] + y * b[3] - z * b[2],
        w * b[2] - x * b[3] + y * b[0] + z * b[1],
        w * b[3] + x * b[2] - y * b[1] + z * b[0],
    )


@_equation("EQ-LIE-MEAN-001")
def _sum(weights: Sequence[float], values: Sequence[float]) -> float:
    """Return a weighted sum.

    References:
        [EQ-LIE-MEAN-001]. No other equation is evaluated.

    """
    return math.fsum(w * v for w, v in zip(weights, values, strict=True))


@_equation("EQ-LIE-MEAN-001")
def _norm(vector: Sequence[float]) -> float:
    """Return the Euclidean length.

    References:
        [EQ-LIE-MEAN-001]. No other equation is evaluated.

    """
    return math.hypot(*vector)
