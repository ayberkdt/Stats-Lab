"""Sets that a process rarely leaves, and sets that a flow carries along.

A chain with some sets that are left rarely has as many eigenvalues near one. The
converse is used here: from the slowest functions of the chain a division of the states
into sets is found, and the same eigenvalues give a bound for *every* division, so it is
known how much better another division could be ([EQ-OPER-SET-001]).

For a time span of a flow that never returns, two divisions are looked for, one before
and one after, such that the mass of each set goes to its partner; singular values take
the place of eigenvalues ([EQ-OPER-SET-002]).

Main entry points:
    ``metastable_sets``: sets of a Markov chain that are left rarely.
    ``coherent_sets``: pairs of sets that a finite-time flow maps onto each other.
    ``box_transitions``: shares between boxes from samples of a map or a flow.

Assumptions:
    The matrices have rows that add to one. The bounds hold for every division of these
    states; the error of the boxes themselves is not part of them.

Common pitfalls:
    - The division is found by a heuristic. Compare ``total`` with ``bound``: if they
      are close, no division is much better.
    - Boxes add diffusion of about their size per step. Sets that are left less often
      than that cannot be seen.

References:
    [EQ-OPER-SET-001], [EQ-OPER-SET-002], [EQ-OPER-SET-003], [REF-DEUFLHARD-WEBER-2005],
    [REF-HUISINGA-SCHMIDT-2006], [REF-FROYLAND-ETAL-2010], [REF-DELLNITZ-JUNGE-1999].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import product

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.dynamics.operators._columns import inner, length, less
from uncertis.numerics.linalg import (
    lu_solve,
    singular_value_decomposition,
    symmetric_eigen,
)

__all__ = [
    "BoxTransitions",
    "CoherentSets",
    "MetastableSets",
    "box_transitions",
    "coherent_sets",
    "metastable_sets",
]

Vector = tuple[float, ...]
Matrix = Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class MetastableSets:
    """A division of the states of a chain into sets that are left rarely.

    Attributes:
        labels: The set of each state.
        memberships: Smooth memberships of each state, one per set; they add to one.
        stay: For each set the probability to be in it after one step, for a start in it
            with the stationary law.
        total: Sum of ``stay``.
        bound: No division into this number of sets has a larger sum.
        masses: Stationary probability of each set.

    References:
        [EQ-OPER-SET-001].

    """

    labels: tuple[int, ...]
    memberships: tuple[Vector, ...] = field(repr=False)
    stay: Vector
    total: float
    bound: float
    masses: Vector


@dataclass(frozen=True, slots=True)
class CoherentSets:
    """Two divisions, before and after, whose sets correspond.

    Attributes:
        before: The set of each state at the start.
        after: The set of each state at the end.
        kept: For each pair the mass that goes from one to the other, divided by the
            root of the product of their masses.
        total: Sum of ``kept``.
        bound: No pair of divisions into this number of sets has a larger sum.
        singular_values: The leading singular values; the first is one.

    References:
        [EQ-OPER-SET-002].

    """

    before: tuple[int, ...]
    after: tuple[int, ...]
    kept: Vector
    total: float
    bound: float
    singular_values: Vector


@dataclass(frozen=True, slots=True)
class BoxTransitions:
    """Shares of the points of each box that go to the others, from samples.

    Attributes:
        matrix: One row per box; rows add to one if no point left the region.
        samples: Number of points per box.
        lost: Share of all points that left the region.
        lower: Lower corner of the region.
        upper: Upper corner.
        shape: Number of boxes along each axis; the last axis changes fastest.

    References:
        [EQ-OPER-SET-003].

    """

    matrix: tuple[Vector, ...] = field(repr=False)
    samples: int
    lost: float
    lower: Vector
    upper: Vector
    shape: tuple[int, ...]

    @_equation("EQ-OPER-SET-003")
    def center(self, index: int) -> Vector:
        """Return the center of a box.

        References:
            [EQ-OPER-SET-003]. No other equation is evaluated.

        """
        found: list[float] = []
        for low, high, count in reversed(
            list(zip(self.lower, self.upper, self.shape, strict=True))
        ):
            index, place = divmod(index, count)
            found.append(low + (high - low) * (place + 0.5) / count)
        return tuple(reversed(found))

    @_equation("EQ-OPER-SET-003")
    def standard_error(self, start: int, end: int) -> float:
        """Return the standard error of a share for independent points in the box.

        References:
            [EQ-OPER-SET-003]. No other equation is evaluated.

        """
        share = self.matrix[start][end]
        return math.sqrt(share * (1.0 - share) / self.samples)


@_equation("EQ-OPER-SET-001")
def _checked(matrix: Matrix) -> list[Vector]:
    """Return a matrix with rows that add to one.

    Raises:
        ValueError: If an entry is negative or a row does not add to one.

    References:
        [EQ-OPER-SET-001]. No other equation is evaluated.

    """
    rows = [tuple(float(v) for v in row) for row in matrix]
    if not rows or not rows[0] or len({len(row) for row in rows}) != 1:
        raise ValueError("the matrix needs rows of equal length")
    for row in rows:
        # Written so that an entry that is not a number fails too.
        if not (min(row) >= 0.0 and abs(math.fsum(row) - 1.0) <= 1e-9):
            raise ValueError("rows must hold probabilities that add to one")
    return rows


@_equation("EQ-OPER-SET-001")
def _stationary(rows: list[Vector]) -> Vector:
    """Return the stationary law of a chain.

    Raises:
        ValueError: If it is not unique or has zeros.

    References:
        [EQ-OPER-SET-001]. No other equation is evaluated.

    """
    n = len(rows)
    # (P^T - 1) p = 0 with one equation replaced by the sum.
    system = [[rows[j][i] - (i == j) for j in range(n)] for i in range(n)]
    system[-1] = [1.0] * n
    try:
        found = lu_solve(tuple(map(tuple, system)), (0.0,) * (n - 1) + (1.0,))
    except (ValueError, ArithmeticError) as error:
        raise ValueError("the stationary law is not unique") from error
    if not min(found) > 0.0:
        raise ValueError("every state needs a positive stationary probability")
    return found


@_equation("EQ-OPER-SET-001")
@_source("REF-DEUFLHARD-WEBER-2005", where=None, relation="background")
def _memberships(functions: Sequence[Sequence[float]], count: int) -> list[Vector]:
    """Return memberships as combinations of functions, one at the corner of each set.

    The values of the functions at a state are a point in ``count`` dimensions; the
    points fill nearly a simplex whose corners are the sets.

    References:
        [EQ-OPER-SET-001], [REF-DEUFLHARD-WEBER-2005]. No other equation is evaluated.

    """
    n = len(functions[0])
    points = [[f[i] for f in functions] for i in range(n)]
    corners: list[int] = []
    left = [list(p) for p in points]
    for step in range(count):
        if step == 0:
            middle = [math.fsum(p[k] for p in points) / n for k in range(count)]
            corner = max(range(n), key=lambda i: length(less(points[i], 1.0, middle)))
            left = [less(p, 1.0, points[corner]) for p in points]
        else:
            corner = max(range(n), key=lambda i: length(left[i]))
            size = length(left[corner])
            if size == 0.0:
                raise ValueError(
                    "the slow functions do not separate this number of sets"
                )
            unit = [v / size for v in left[corner]]
            left = [less(p, inner(p, unit), unit) for p in left]
        corners.append(corner)
    # Memberships are one at their own corner and zero at the others.
    system = tuple(tuple(points[c][k] for k in range(count)) for c in corners)
    columns = [
        lu_solve(system, tuple(float(j == k) for j in range(count)))
        for k in range(count)
    ]
    return [tuple(inner(p, c) for c in columns) for p in points]


@_equation("EQ-OPER-SET-001")
@_source("REF-DEUFLHARD-WEBER-2005", where=None, relation="background")
@_source("REF-HUISINGA-SCHMIDT-2006", where=None, relation="background")
def metastable_sets(
    matrix: Matrix, count: int, *, stationary: Sequence[float] | None = None
) -> MetastableSets:
    """Return a division of the states of a chain into sets that are left rarely.

    Args:
        matrix: Transition probabilities, one row per state.
        count: Number of sets, at least two.
        stationary: Stationary law; computed if it is left out.

    Raises:
        ValueError: If the matrix is not a transition matrix, the number of sets does
            not fit, or the stationary law is not unique.

    Equation:
        [EQ-OPER-SET-001].

    References:
        [EQ-OPER-SET-001], [REF-DEUFLHARD-WEBER-2005], [REF-HUISINGA-SCHMIDT-2006]. No
        other equation is evaluated.

    """
    rows = _checked(matrix)
    n, m = len(rows), integer_at_least(count, "count", minimum=2)
    if len(rows[0]) != n:
        raise ValueError("the matrix must be square")
    if m > n:
        raise ValueError("there are fewer states than sets")
    law = (
        _stationary(rows) if stationary is None else tuple(float(v) for v in stationary)
    )
    if len(law) != n or not (min(law) > 0.0 and abs(math.fsum(law) - 1.0) <= 1e-9):
        raise ValueError("stationary must hold one positive probability per state")
    roots = [math.sqrt(v) for v in law]
    # The part of the chain that is symmetric keeps the same mass in every set.
    symmetric = tuple(
        tuple(
            0.5 * (roots[i] * rows[i][j] / roots[j] + roots[j] * rows[j][i] / roots[i])
            for j in range(n)
        )
        for i in range(n)
    )
    values, vectors = symmetric_eigen(symmetric)
    order = sorted(range(n), key=lambda k: -values[k])[:m]
    functions = [[vectors[i][k] / roots[i] for i in range(n)] for k in order]
    memberships = _memberships(functions, m)
    labels = [max(range(m), key=lambda k: row[k]) for row in memberships]
    kept, masses = _exchanged(
        labels, [[law[i] * p for p in rows[i]] for i in range(n)], law, m
    )
    return MetastableSets(
        tuple(labels),
        tuple(memberships),
        tuple(kept),
        math.fsum(kept),
        min(math.fsum(values[k] for k in order), float(m)),
        tuple(masses),
    )


@_equation("EQ-OPER-SET-001")
def _exchanged(
    labels: list[int],
    flows: Sequence[Sequence[float]],
    law: Sequence[float],
    count: int,
) -> tuple[list[float], list[float]]:
    """Move single states between sets as long as the sum of what stays grows.

    ``labels`` is changed. The result is what stays in each set, and the masses.

    References:
        [EQ-OPER-SET-001]. No other equation is evaluated.

    """
    n = len(labels)
    pairs = [[flows[i][j] + flows[j][i] for j in range(n)] for i in range(n)]
    links = [
        [
            math.fsum(v for j, v in enumerate(pairs[i]) if labels[j] == k and j != i)
            for k in range(count)
        ]
        for i in range(n)
    ]
    mass = [
        math.fsum(p for p, k in zip(law, labels, strict=True) if k == j)
        for j in range(count)
    ]
    inside = [
        math.fsum(0.5 * links[i][k] + flows[i][i] for i in range(n) if labels[i] == k)
        for k in range(count)
    ]
    for _ in range(50):
        moved = False
        for i in range(n):
            a = labels[i]
            if mass[a] - law[i] <= 1e-12 * mass[a]:
                continue
            old = inside[a] / mass[a]
            less_a = (inside[a] - links[i][a] - flows[i][i]) / (mass[a] - law[i])
            best, target = 1e-13, a
            for b in range(count):
                if b == a:
                    continue
                more = (inside[b] + links[i][b] + flows[i][i]) / (mass[b] + law[i])
                gain = (
                    less_a
                    + more
                    - old
                    - (inside[b] / mass[b] if mass[b] > 0.0 else 0.0)
                )
                if gain > best:
                    best, target = gain, b
            if target == a:
                continue
            inside[a] -= links[i][a] + flows[i][i]
            inside[target] += links[i][target] + flows[i][i]
            mass[a], mass[target] = mass[a] - law[i], mass[target] + law[i]
            labels[i], moved = target, True
            for j, v in enumerate(pairs[i]):
                if j != i:
                    links[j][a] -= v
                    links[j][target] += v
        if not moved:
            break
    return [x / y if y > 0.0 else 0.0 for x, y in zip(inside, mass, strict=True)], mass


@_equation("EQ-OPER-SET-002")
@_source("REF-FROYLAND-ETAL-2010", where=None, relation="background")
def coherent_sets(
    matrix: Matrix, count: int = 2, *, masses: Sequence[float] | None = None
) -> CoherentSets:
    """Return pairs of sets that a flow maps onto each other over a time span.

    Args:
        matrix: Shares of each box at the start that go to the boxes at the end; the two
            sets of boxes may differ.
        count: Number of sets, at least two.
        masses: Mass of each box at the start; equal masses if left out.

    Raises:
        ValueError: If the rows do not add to one or the number of sets does not fit.

    Equation:
        [EQ-OPER-SET-002].

    References:
        [EQ-OPER-SET-002], [REF-FROYLAND-ETAL-2010]. No other equation is evaluated.

    """
    rows = _checked(matrix)
    n, width, m = len(rows), len(rows[0]), integer_at_least(count, "count", minimum=2)
    p = [1.0 / n] * n if masses is None else [float(v) for v in masses]
    if len(p) != n or not (min(p) > 0.0 and abs(math.fsum(p) - 1.0) <= 1e-9):
        raise ValueError("masses must hold one positive share per box that add to one")
    flows = [[p[i] * v for v in rows[i]] for i in range(n)]
    q = [math.fsum(column) for column in zip(*flows, strict=True)]
    reached = [j for j in range(width) if q[j] > 0.0]
    if m > min(n, len(reached)):
        raise ValueError("there are fewer boxes than sets")
    scaled = tuple(
        tuple(flows[i][j] / math.sqrt(p[i] * q[j]) for j in reached) for i in range(n)
    )
    parts = singular_value_decomposition(scaled)
    first = [[parts.u[i][k] / math.sqrt(p[i]) for i in range(n)] for k in range(m)]
    second = [
        [parts.v[c][k] / math.sqrt(q[j]) for c, j in enumerate(reached)]
        for k in range(m)
    ]
    # Both sides together are points of one simplex.
    joined = _memberships([a + b for a, b in zip(first, second, strict=True)], m)
    labels = [max(range(m), key=lambda k: row[k]) for row in joined]
    before, after = labels[:n], labels[n:]
    kept = _paired(before, after, [[row[j] for j in reached] for row in flows], m)
    # A box that nothing reaches belongs to no pair; it gets the label of the first set.
    whole = dict(zip(reached, after, strict=True))
    values = parts.singular_values[:m]
    return CoherentSets(
        tuple(before),
        tuple(whole.get(j, 0) for j in range(width)),
        tuple(kept),
        math.fsum(kept),
        min(math.fsum(values), float(m)),
        tuple(values),
    )


@_equation("EQ-OPER-SET-002")
def _paired(
    before: list[int], after: list[int], flows: Sequence[Sequence[float]], count: int
) -> list[float]:
    """Move single boxes between sets as long as the sum of what is kept grows.

    References:
        [EQ-OPER-SET-002]. No other equation is evaluated.

    """
    sides = [
        (before, after, [list(row) for row in flows]),
        (after, before, [list(column) for column in zip(*flows, strict=True)]),
    ]

    @_equation("EQ-OPER-SET-002")
    def scores() -> tuple[list[float], list[list[float]]]:
        """Return the mass that goes with each pair, and the masses of the sets.

        References:
            [EQ-OPER-SET-002]. No other equation is evaluated.

        """
        cross = [0.0] * count
        for i, k in enumerate(before):
            cross[k] += math.fsum(
                v for v, j in zip(flows[i], after, strict=True) if j == k
            )
        mass = [
            [
                math.fsum(
                    math.fsum(row) for row, k in zip(f, labels, strict=True) if k == c
                )
                for c in range(count)
            ]
            for labels, _, f in sides
        ]
        return cross, mass

    cross, mass = scores()

    @_equation("EQ-OPER-SET-002")
    def value(k: int, inside: float, first: float, second: float) -> float:
        """Return the kept share for one pair.

        References:
            [EQ-OPER-SET-002]. No other equation is evaluated.

        """
        return (
            inside / math.sqrt(first * second) if first > 0.0 and second > 0.0 else 0.0
        )

    for _ in range(50):
        moved = False
        for side, (own, other, links) in enumerate(sides):
            for i, row in enumerate(links):
                a, weight = own[i], math.fsum(row)
                if weight == 0.0 or mass[side][a] - weight <= 1e-12 * mass[side][a]:
                    continue
                sums = [0.0] * count
                for v, k in zip(row, other, strict=True):
                    sums[k] += v
                there = mass[1 - side]
                old = value(a, cross[a], mass[side][a], there[a])
                left = value(a, cross[a] - sums[a], mass[side][a] - weight, there[a])
                best, target = 1e-13, a
                for b in range(count):
                    if b != a:
                        gain = (
                            left
                            - old
                            + value(
                                b, cross[b] + sums[b], mass[side][b] + weight, there[b]
                            )
                            - value(b, cross[b], mass[side][b], there[b])
                        )
                        if gain > best:
                            best, target = gain, b
                if target != a:
                    cross[a] -= sums[a]
                    cross[target] += sums[target]
                    mass[side][a] -= weight
                    mass[side][target] += weight
                    own[i], moved = target, True
        if not moved:
            break
    cross, mass = scores()
    return [value(k, cross[k], mass[0][k], mass[1][k]) for k in range(count)]


@_equation("EQ-OPER-SET-003")
@_source("REF-DELLNITZ-JUNGE-1999", where=None, relation="background")
def box_transitions(
    step: Callable[[Vector], Sequence[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    shape: Sequence[int],
    *,
    samples: int = 100,
    seed: int | RandomStream | None = 0,
) -> BoxTransitions:
    """Return the shares of the points of each box that a map sends to the others.

    Args:
        step: The map, or the flow over a time span.
        lower: Lower corner of the region.
        upper: Upper corner.
        shape: Number of boxes along each axis.
        samples: Random points per box.
        seed: Seed or stream of the random points.

    Returns:
        The shares. Points that leave the region are dropped, and the rest of the row is
        scaled to one; ``lost`` tells how many there were.

    Raises:
        ValueError: If the region is empty or all points of a box leave it.

    Equation:
        [EQ-OPER-SET-003].

    References:
        [EQ-OPER-SET-003], [REF-DELLNITZ-JUNGE-1999]. No other equation is evaluated.

    """
    low, high = tuple(float(v) for v in lower), tuple(float(v) for v in upper)
    counts = tuple(integer_at_least(c, "shape") for c in shape)
    if not len(low) == len(high) == len(counts) or not all(
        a < b for a, b in zip(low, high, strict=True)
    ):
        raise ValueError("lower, upper and shape must describe a region")
    many = integer_at_least(samples, "samples")
    draw = resolve_stream(seed).generator().random
    size = [(b - a) / c for a, b, c in zip(low, high, counts, strict=True)]
    total, lost, rows = math.prod(counts), 0, []
    for place in product(*(range(c) for c in counts)):
        row = [0] * total
        for _ in range(many):
            x = tuple(
                a + s * (k + draw()) for a, s, k in zip(low, size, place, strict=True)
            )
            after = [float(v) for v in step(x)]
            finite_entries(after, "what step returns")
            index = 0
            for v, a, s, c in zip(after, low, size, counts, strict=True):
                k = math.floor((v - a) / s)
                if not 0 <= k < c:
                    index = -1
                    break
                index = index * c + k
            if index < 0:
                lost += 1
            else:
                row[index] += 1
        inside = sum(row)
        if inside == 0:
            raise ValueError(f"all points of the box {place} leave the region")
        rows.append(tuple(v / inside for v in row))
    return BoxTransitions(tuple(rows), many, lost / (many * total), low, high, counts)
