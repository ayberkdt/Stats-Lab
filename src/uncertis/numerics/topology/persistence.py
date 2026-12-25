"""Parts, loops and cavities of all level sets at once.

Raise a level ``t`` and watch the set ``{f <= t}``. Parts appear and join, loops close
and are filled. The pairs of levels at which a feature appears and disappears form a
diagram. A small change of ``f`` moves the pairs by no more than the change
([EQ-TOP-PERS-001]), so long features are facts and short ones may be errors: with a
bound ``e`` of the error, every feature that lasts longer than ``2 e`` belongs to the
true function.

For points in space the level is a distance: two points are joined when their distance
is at most ``t``, and three points when all three distances are ([EQ-TOP-PERS-002]). A
long loop in the diagram of a trajectory shows a cycle.

Main entry points:
    ``grid_persistence``: the diagram of values on a grid with one to three axes.
    ``function_persistence``: the same for a function, with a proved error.
    ``point_persistence``: the diagram of points or of a matrix of distances.
    ``bottleneck_distance``: how far two diagrams are apart.

Assumptions:
    Coefficients are taken modulo two.

Common pitfalls:
    - Short features are what sampling and rounding produce. Look at the lengths, not at
      the number of pairs.
    - For points the work grows quickly with their number. Use a few hundred at most,
      and thin out larger sets first.

References:
    [EQ-TOP-PERS-001], [EQ-TOP-PERS-002], [REF-ZOMORODIAN-CARLSSON-2005],
    [REF-COHEN-STEINER-ETAL-2007].

"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.verified import Interval, compiled_enclosure

__all__ = [
    "PersistenceDiagram",
    "TopologicalFeature",
    "bottleneck_distance",
    "function_persistence",
    "grid_persistence",
    "point_persistence",
]

Cell = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TopologicalFeature:
    """A part, loop or cavity with the levels at which it appears and disappears.

    Attributes:
        dimension: ``0`` for parts, ``1`` for loops, ``2`` for cavities.
        birth: The level at which it appears.
        death: The level at which it disappears; infinite if it stays.
        place: Where it appears: the index of a grid point, or the numbers of the
            points that are joined.

    References:
        [EQ-TOP-PERS-001].

    """

    dimension: int
    birth: float
    death: float
    place: Cell

    @property
    @_equation("EQ-TOP-PERS-001")
    def length(self) -> float:
        """Return the difference of both levels.

        References:
            [EQ-TOP-PERS-001]. No other equation is evaluated.

        """
        return abs(self.death - self.birth)


@dataclass(frozen=True)
class PersistenceDiagram:
    """The features of all level sets.

    Attributes:
        features: The features, the longest ones of each dimension first.
        error: Bound of the largest difference between the values and the function that
            they stand for; zero if there is no other function.
        descending: Whether the sets are ``{f >= t}`` for falling ``t``.

    References:
        [EQ-TOP-PERS-001], [REF-COHEN-STEINER-ETAL-2007].

    """

    features: tuple[TopologicalFeature, ...] = field(repr=False)
    error: float = 0.0
    descending: bool = False

    @_equation("EQ-TOP-PERS-001")
    @_source("REF-COHEN-STEINER-ETAL-2007", where=None, relation="background")
    def lasting(
        self, dimension: int, length: float | None = None
    ) -> tuple[TopologicalFeature, ...]:
        """Return the features of a dimension that are longer than a length.

        Args:
            dimension: ``0`` for parts, ``1`` for loops, ``2`` for cavities.
            length: The length; by default twice the error, so that every feature that
                is returned belongs to the true function.

        Raises:
            TypeError: If an integer is expected and something else is given.

        References:
            [EQ-TOP-PERS-001], [REF-COHEN-STEINER-ETAL-2007].

        """
        integer_at_least(dimension, "dimension", 0)
        least = 2.0 * self.error if length is None else float(length)
        if math.isnan(least):
            raise ValueError("length must be a number")
        return tuple(
            f for f in self.features if f.dimension == dimension and f.length > least
        )

    @_equation("EQ-TOP-PERS-001")
    def numbers(self, level: float) -> tuple[int, ...]:
        """Return the numbers of parts, loops and cavities at a level.

        References:
            [EQ-TOP-PERS-001]. Features are counted from birth on and before death.

        """
        if math.isnan(level):
            raise ValueError("level must be a number")
        sign = -1.0 if self.descending else 1.0
        top = max((f.dimension for f in self.features), default=0)
        counts = [0] * (top + 1)
        for f in self.features:
            if sign * f.birth <= sign * level < sign * f.death:
                counts[f.dimension] += 1
        return tuple(counts)


@_equation("EQ-TOP-PERS-001")
def _sorted(
    features: Sequence[TopologicalFeature], error: float, descending: bool
) -> PersistenceDiagram:
    """Return a diagram with sorted features and the signs of the values restored.

    References:
        [EQ-TOP-PERS-001]. No equation is evaluated.

    """
    kept = [f for f in features if f.birth != f.death]
    kept.sort(key=lambda f: (f.dimension, -f.length, f.birth, f.place))
    if descending:
        kept = [
            TopologicalFeature(f.dimension, -f.birth, -f.death, f.place) for f in kept
        ]
    return PersistenceDiagram(tuple(kept), error, descending)


class _Grid:
    """Points, edges, squares and cubes of a grid with their levels.

    A cell has one doubled coordinate per axis: even for a point, odd between two.

    References:
        [EQ-TOP-PERS-001], [REF-ZOMORODIAN-CARLSSON-2005].

    """

    @_equation("EQ-TOP-PERS-001")
    def __init__(self, shape: Sequence[int], values: dict[Cell, float]) -> None:
        """Give every cell the largest value of its points.

        References:
            [EQ-TOP-PERS-001]. A cell appears when all its points are there.

        """
        self.shape = tuple(shape)
        spans = [range(2 * n - 1) for n in shape]
        self.level: dict[Cell, float] = {}
        self.cells: list[list[Cell]] = [[] for _ in range(len(shape) + 1)]
        for cell in itertools.product(*spans):
            odd = [j for j, c in enumerate(cell) if c % 2]
            if odd:
                j = odd[0]
                first = (*cell[:j], cell[j] - 1, *cell[j + 1 :])
                second = (*cell[:j], cell[j] + 1, *cell[j + 1 :])
                # Both sides are smaller cells; those later in the order are computed
                # from the points directly.
                self.level[cell] = max(
                    self._level(first, values), self._level(second, values)
                )
            else:
                self.level[cell] = values[tuple(c // 2 for c in cell)]
            self.cells[len(odd)].append(cell)

    @_equation("EQ-TOP-PERS-001")
    def _level(self, cell: Cell, values: dict[Cell, float]) -> float:
        """Return the level of a cell that may not be stored yet.

        References:
            [EQ-TOP-PERS-001]. The largest value of its points.

        """
        known = self.level.get(cell)
        if known is not None:
            return known
        sides = [(c // 2,) if c % 2 == 0 else (c // 2, c // 2 + 1) for c in cell]
        return max(values[point] for point in itertools.product(*sides))

    @_equation("EQ-TOP-PERS-001")
    def key(self, cell: Cell) -> tuple[float, Cell]:
        """Return the place of a cell in the order of its dimension.

        References:
            [EQ-TOP-PERS-001]. Levels first.

        """
        return self.level[cell], cell

    @staticmethod
    @_equation("EQ-TOP-PERS-001")
    def border(cell: Cell) -> list[Cell]:
        """Return the cells of one dimension less at the border of a cell.

        References:
            [EQ-TOP-PERS-001]. Two for every direction in which the cell extends.

        """
        found = []
        for j, c in enumerate(cell):
            if c % 2:
                found.append((*cell[:j], c - 1, *cell[j + 1 :]))
                found.append((*cell[:j], c + 1, *cell[j + 1 :]))
        return found


@_equation("EQ-TOP-PERS-001")
@_source("REF-ZOMORODIAN-CARLSSON-2005", where=None, relation="background")
def grid_persistence(
    values: Sequence[Any], *, descending: bool = False, error: float = 0.0
) -> PersistenceDiagram:
    """Return the diagram of values on a grid.

    Args:
        values: Numbers in nested sequences with one to three axes.
        descending: Whether to look at the sets of large values, for example the peaks
            of a density.
        error: Bound of the difference between the values and the function that they
            stand for, on the whole grid and between its points.

    Raises:
        ValueError: If the shape is irregular or a value is not finite.

    References:
        [EQ-TOP-PERS-001], [REF-ZOMORODIAN-CARLSSON-2005].

    """
    shape, table = _table(values)
    if not 0.0 <= error < math.inf:
        raise ValueError("error must be finite and not negative")
    if descending:
        table = {k: -v for k, v in table.items()}
    grid = _Grid(shape, table)
    d = len(shape)
    features: list[TopologicalFeature] = []
    done: set[Cell] = set()
    if d >= 2:
        _outer_pairs(grid, features, done)
    if d == 3:
        _middle_pairs(grid, features, done)
    _part_pairs(grid, features, done)
    return _sorted(features, float(error), descending)


@_equation("EQ-TOP-PERS-001")
def _table(values: Sequence[Any]) -> tuple[tuple[int, ...], dict[Cell, float]]:
    """Return the shape and the entries of nested sequences.

    Raises:
        ValueError: If the shape is irregular or a value is not finite.

    References:
        [EQ-TOP-PERS-001]. No equation is evaluated.

    """
    table: dict[Cell, float] = {}
    lengths: dict[int, int] = {}

    @_equation("EQ-TOP-PERS-001")
    def read(part: Any, place: Cell) -> None:
        """Store the entries of one part.

        References:
            [EQ-TOP-PERS-001]. No equation is evaluated.

        """
        if isinstance(part, (int, float)) or not hasattr(part, "__len__"):
            number = float(part)
            if not math.isfinite(number):
                raise ValueError("values must be finite")
            table[place] = number
            return
        if lengths.setdefault(len(place), len(part)) != len(part) or not len(part):
            raise ValueError("the grid must be regular and not empty")
        for k, item in enumerate(part):
            read(item, (*place, k))

    read(values, ())
    depth = {len(place) for place in table}
    if depth not in ({1}, {2}, {3}):
        raise ValueError("a grid needs one to three axes")
    return tuple(lengths[k] for k in range(depth.pop())), table


@_equation("EQ-TOP-PERS-001")
def _part_pairs(
    grid: _Grid, features: list[TopologicalFeature], done: set[Cell]
) -> None:
    """Join parts along the edges by rising level; the younger one ends.

    References:
        [EQ-TOP-PERS-001]. Dimension zero.

    """
    parent = {cell: cell for cell in grid.cells[0]}

    @_equation("EQ-TOP-PERS-001")
    def top(cell: Cell) -> Cell:
        """Return the oldest point of a part.

        References:
            [EQ-TOP-PERS-001]. No equation is evaluated.

        """
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    for edge in sorted((e for e in grid.cells[1] if e not in done), key=grid.key):
        a, b = (top(end) for end in grid.border(edge))
        if a == b:
            continue
        old, young = sorted((a, b), key=grid.key)
        parent[young] = old
        features.append(
            TopologicalFeature(
                0,
                grid.level[young],
                grid.level[edge],
                tuple(c // 2 for c in young),
            )
        )
    for cell in grid.cells[0]:
        if parent[cell] == cell:
            features.append(
                TopologicalFeature(
                    0, grid.level[cell], math.inf, tuple(c // 2 for c in cell)
                )
            )


@_equation("EQ-TOP-PERS-001")
def _outer_pairs(
    grid: _Grid, features: list[TopologicalFeature], done: set[Cell]
) -> None:
    """Find loops in the plane or cavities in space from the parts outside.

    What a loop encloses is a part of the rest. The rest grows when the level falls, so
    its parts are joined across the walls by falling level.

    References:
        [EQ-TOP-PERS-001]. The highest dimension, by duality.

    """
    d = len(grid.shape)
    outside: Cell = ()
    parent: dict[Cell, Cell] = {cell: cell for cell in grid.cells[d]}
    parent[outside] = outside

    @_equation("EQ-TOP-PERS-001")
    def top(cell: Cell) -> Cell:
        """Return the cell of a part of the rest that appears last.

        References:
            [EQ-TOP-PERS-001]. No equation is evaluated.

        """
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    @_equation("EQ-TOP-PERS-001")
    def age(cell: Cell) -> tuple[float, Cell]:
        """Return the order of the parts of the rest; the outside is the oldest.

        References:
            [EQ-TOP-PERS-001]. No equation is evaluated.

        """
        return (math.inf, cell) if cell == outside else grid.key(cell)

    for wall in sorted(grid.cells[d - 1], key=grid.key, reverse=True):
        j = next(k for k, c in enumerate(wall) if c % 2 == 0)
        sides = []
        for c in (wall[j] - 1, wall[j] + 1):
            inside = 0 <= c < 2 * grid.shape[j] - 1
            sides.append(top((*wall[:j], c, *wall[j + 1 :]) if inside else outside))
        a, b = sides
        if a == b:
            continue
        old, young = sorted((a, b), key=age, reverse=True)
        parent[young] = old
        done.add(wall)
        features.append(
            TopologicalFeature(
                d - 1,
                grid.level[wall],
                grid.level[young],
                tuple(c // 2 for c in wall),
            )
        )


@_equation("EQ-TOP-PERS-001")
@_source("REF-ZOMORODIAN-CARLSSON-2005", where=None, relation="background")
def _middle_pairs(
    grid: _Grid, features: list[TopologicalFeature], done: set[Cell]
) -> None:
    """Find the loops in space by elimination modulo two.

    References:
        [EQ-TOP-PERS-001], [REF-ZOMORODIAN-CARLSSON-2005]. Squares that close a cavity
        are left out.

    """
    order = {cell: k for k, cell in enumerate(sorted(grid.cells[1], key=grid.key))}
    edges = list(order)
    columns: dict[int, set[int]] = {}
    for square in sorted((s for s in grid.cells[2] if s not in done), key=grid.key):
        column = {order[edge] for edge in grid.border(square)}
        while column:
            last = max(column)
            other = columns.get(last)
            if other is None:
                columns[last] = column
                edge = edges[last]
                done.add(edge)
                features.append(
                    TopologicalFeature(
                        1,
                        grid.level[edge],
                        grid.level[square],
                        tuple(c // 2 for c in edge),
                    )
                )
                break
            column = column ^ other


@_equation("EQ-TOP-PERS-001")
@_source("REF-COHEN-STEINER-ETAL-2007", where=None, relation="background")
def function_persistence(
    function: Callable[[Sequence[Any]], Any],
    box: Sequence[tuple[float, float]],
    cells: int | Sequence[int],
    *,
    descending: bool = False,
    last: float | None = None,
) -> PersistenceDiagram:
    """Return the diagram of a function on a box with a proved error.

    Args:
        function: A function of one to three numbers, written with operators and
            ``admath``.
        box: Two finite numbers per variable.
        cells: Number of cells in every direction.
        descending: Whether to look at the sets of large values.
        last: The last level of interest. Values beyond it are treated as equal to it,
            which makes the error smaller; features that are still there end at it.

    Returns:
        The diagram of the values at the corners of the cells. Its ``error`` bounds the
        change of the function inside of a cell, so
        :meth:`PersistenceDiagram.lasting` returns features of the function itself.

    Raises:
        ValueError: If box or cells do not fit.

    References:
        [EQ-TOP-PERS-001], [REF-COHEN-STEINER-ETAL-2007].

    """
    region = [(float(a), float(b)) for a, b in box]
    d = len(region)
    if not 1 <= d <= 3 or any(not (math.isfinite(b - a) and a < b) for a, b in region):
        raise ValueError("the box needs one to three finite intervals")
    counts = [cells] * d if isinstance(cells, int) else list(cells)
    if len(counts) != d:
        raise ValueError("one number of cells per variable is needed")
    for count in counts:
        integer_at_least(count, "cells")
    if last is not None and math.isnan(last):
        raise ValueError("last must be a number")
    program = trace_program(function, d)
    values = compiled_enclosure(program)
    slopes = compiled_enclosure(program.gradient())
    lines = [
        [a + (b - a) * k / n for k in range(n)] + [b]
        for (a, b), n in zip(region, counts, strict=True)
    ]

    @_equation("EQ-TOP-PERS-001")
    def cut(value: Interval) -> Interval:
        """Return enclosed values with those beyond the last level replaced by it.

        References:
            [EQ-TOP-PERS-001]. This does not increase differences.

        """
        if last is None:
            return value
        pick = max if descending else min
        return Interval(pick(value.lo, last), pick(value.hi, last))

    table: dict[Cell, float] = {}
    rounding = 0.0
    for place in itertools.product(*(range(n + 1) for n in counts)):
        point = [Interval(line[k]) for line, k in zip(lines, place, strict=True)]
        value = cut(values(point)[0])
        table[place] = value.midpoint
        rounding = max(rounding, value.width)
    change = 0.0
    for place in itertools.product(*(range(n) for n in counts)):
        x = [
            Interval(line[k], line[k + 1]) for line, k in zip(lines, place, strict=True)
        ]
        size = cut(values(x)[0]).width
        if size > change:
            total = Interval(0.0)
            for g, v in zip(slopes(x), x, strict=True):
                total = total + abs(g) * Interval(v.width)
            size = min(size, total.hi)
        change = max(change, size)

    @_equation("EQ-TOP-PERS-001")
    def nested(place: Cell) -> Any:
        """Return the values at the corners in nested lists.

        References:
            [EQ-TOP-PERS-001]. No equation is evaluated.

        """
        if len(place) == d:
            return table[place]
        return [nested((*place, k)) for k in range(len(lines[len(place)]))]

    error = math.nextafter(change + rounding, math.inf)
    return grid_persistence(nested(()), descending=descending, error=error)


@_equation("EQ-TOP-PERS-002")
@_source("REF-ZOMORODIAN-CARLSSON-2005", where=None, relation="background")
def point_persistence(
    points: Sequence[Sequence[float]],
    *,
    distances: bool = False,
    dimension: int = 1,
    largest: float = math.inf,
) -> PersistenceDiagram:
    """Return the diagram of points that are joined when they are near.

    Args:
        points: The points, or their matrix of distances.
        distances: Whether ``points`` is a matrix of distances.
        dimension: Largest dimension of the features: ``0`` for parts, ``1`` for loops,
            ``2`` for cavities.
        largest: Largest distance at which points are joined. Features that end later
            are reported without an end.

    Raises:
        ValueError: If shapes do not fit or a distance is negative.

    References:
        [EQ-TOP-PERS-002], [REF-ZOMORODIAN-CARLSSON-2005].

    """
    if distances:
        table = [[float(v) for v in row] for row in points]
        if any(len(row) != len(table) for row in table) or any(
            table[i][j] != table[j][i] or table[i][j] < 0.0
            for i in range(len(table))
            for j in range(i)
        ):
            raise ValueError("a matrix of distances is symmetric and not negative")
        if any(table[i][i] != 0.0 for i in range(len(table))):
            raise ValueError("a point has the distance zero from itself")
    else:
        rows = [[float(v) for v in p] for p in points]
        if len({len(row) for row in rows}) > 1:
            raise ValueError("all points need the same number of coordinates")
        table = [[math.dist(p, q) for q in rows] for p in rows]
    if not table:
        raise ValueError("at least one point is needed")
    finite_entries(table, "the points and their distances")
    if not largest >= 0.0:
        raise ValueError("largest must not be negative")
    integer_at_least(dimension, "dimension", minimum=0)
    if dimension > 2:
        raise ValueError("features up to dimension two are computed")
    # Beyond this distance all points are joined to one of them and nothing is left.
    reach = min(largest, min(max(row) for row in table))
    whole = reach < largest or largest == math.inf
    n = len(table)
    simplices = sorted(
        (table[i][j], (j, i))
        for i in range(n)
        for j in range(i)
        if table[i][j] <= reach
    )
    features = []
    parent = list(range(n))

    @_equation("EQ-TOP-PERS-002")
    def top(k: int) -> int:
        """Return the representative of a part.

        References:
            [EQ-TOP-PERS-002]. No equation is evaluated.

        """
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    ended: set[Cell] = set()
    for level, (i, j) in simplices:
        a, b = top(i), top(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
            ended.add((i, j))
            features.append(TopologicalFeature(0, 0.0, level, (max(a, b),)))
    features.extend(
        TopologicalFeature(0, 0.0, math.inf, (k,)) for k in range(n) if top(k) == k
    )
    columns: list[tuple[float, Cell]] = [
        (level, edge) for level, edge in simplices if edge not in ended
    ]
    for k in range(1, dimension + 1):
        ended, found = _cofaces_reduced(table, columns, k, reach)
        features.extend(
            f for f in found if not (whole and f.death == math.inf and k > 0)
        )
        if k < dimension:
            columns = [
                (level, s)
                for level, s in _simplices(table, k + 1, reach)
                if s not in ended
            ]
    return _sorted(features, 0.0, descending=False)


@_equation("EQ-TOP-PERS-002")
def _simplices(
    table: Sequence[Sequence[float]], dimension: int, reach: float
) -> list[tuple[float, Cell]]:
    """Return all sets of points with small distances, by their largest distance.

    References:
        [EQ-TOP-PERS-002]. No equation is evaluated.

    """
    found = []
    for chosen in itertools.combinations(range(len(table)), dimension + 1):
        level = max(table[i][j] for i, j in itertools.combinations(chosen, 2))
        if level <= reach:
            found.append((level, chosen))
    return sorted(found)


@_equation("EQ-TOP-PERS-002")
@_source("REF-ZOMORODIAN-CARLSSON-2005", where=None, relation="background")
def _cofaces_reduced(
    table: Sequence[Sequence[float]],
    columns: Sequence[tuple[float, Cell]],
    dimension: int,
    reach: float,
) -> tuple[set[Cell], list[TopologicalFeature]]:
    """Pair sets of points with those of one more point, modulo two.

    The sets are treated from the last to the first, and each is reduced by the larger
    sets that contain it. Most of them end after the first step.

    References:
        [EQ-TOP-PERS-002], [REF-ZOMORODIAN-CARLSSON-2005].

    """
    n = len(table)

    @_equation("EQ-TOP-PERS-002")
    def larger(level: float, chosen: Cell) -> list[tuple[float, Cell]]:
        """Return the sets with one more point, as a heap with the earliest first.

        References:
            [EQ-TOP-PERS-002]. No equation is evaluated.

        """
        found = []
        for k in range(n):
            if k in chosen:
                continue
            most = max(level, *(table[k][i] for i in chosen))
            if most <= reach:
                found.append((most, tuple(sorted((*chosen, k)))))
        heapq.heapify(found)
        return found

    owner: dict[Cell, tuple[tuple[float, Cell], ...]] = {}
    features, ended = [], set()
    for level, chosen in sorted(columns, reverse=True):
        heap = larger(level, chosen)
        parts = [(level, chosen)]
        while True:
            pivot = _next(heap)
            if pivot is None:
                features.append(TopologicalFeature(dimension, level, math.inf, chosen))
                break
            other = owner.get(pivot[1])
            if other is None:
                owner[pivot[1]] = tuple(parts)
                ended.add(pivot[1])
                features.append(TopologicalFeature(dimension, level, pivot[0], chosen))
                break
            heapq.heappush(heap, pivot)
            for item in other:
                parts.append(item)
                for coface in larger(*item):
                    heapq.heappush(heap, coface)
    return ended, features


@_equation("EQ-TOP-PERS-002")
def _next(heap: list[tuple[float, Cell]]) -> tuple[float, Cell] | None:
    """Return the first entry of a heap that occurs an odd number of times.

    References:
        [EQ-TOP-PERS-002]. Sums modulo two.

    """
    while heap:
        first = heapq.heappop(heap)
        odd = True
        while heap and heap[0] == first:
            heapq.heappop(heap)
            odd = not odd
        if odd:
            return first
    return None


@_equation("EQ-TOP-PERS-003")
@_source("REF-COHEN-STEINER-ETAL-2007", where=None, relation="background")
def bottleneck_distance(
    first: PersistenceDiagram, second: PersistenceDiagram, dimension: int
) -> float:
    """Return the smallest largest change that turns one diagram into the other.

    Features are matched with each other or shortened to nothing. The distance is at
    most the largest difference of the two functions.

    Raises:
        TypeError: If an integer is expected and something else is given.

    References:
        [EQ-TOP-PERS-003], [REF-COHEN-STEINER-ETAL-2007].

    """
    integer_at_least(dimension, "dimension", 0)
    left = [(f.birth, f.death) for f in first.features if f.dimension == dimension]
    right = [(f.birth, f.death) for f in second.features if f.dimension == dimension]
    endless = [sorted(b for b, d in side if math.isinf(d)) for side in (left, right)]
    if len(endless[0]) != len(endless[1]):
        return math.inf
    least = max((abs(a - b) for a, b in zip(*endless, strict=True)), default=0.0)
    left = [p for p in left if not math.isinf(p[1])]
    right = [p for p in right if not math.isinf(p[1])]
    costs = [[max(abs(a - c), abs(b - d)) for c, d in right] for a, b in left]
    alone = [[0.5 * abs(b - a) for a, b in side] for side in (left, right)]
    choices = sorted({least, *(v for row in costs for v in row), *alone[0], *alone[1]})
    choices = [v for v in choices if v >= least]
    low, high = 0, len(choices) - 1
    while low < high:
        middle = (low + high) // 2
        if _matched(costs, alone, choices[middle]):
            high = middle
        else:
            low = middle + 1
    return choices[low]


@_equation("EQ-TOP-PERS-003")
def _matched(
    costs: Sequence[Sequence[float]], alone: Sequence[Sequence[float]], bound: float
) -> bool:
    """Say whether all features can be matched with changes up to a bound.

    References:
        [EQ-TOP-PERS-003]. Features that are too long to vanish need a partner, on both
        sides; two partial matchings of this kind can be combined.

    """
    rows = range(len(alone[0]))
    columns = range(len(alone[1]))

    @_equation("EQ-TOP-PERS-003")
    def covers(needs: list[int], partners: Callable[[int], list[int]]) -> bool:
        """Say whether all given features find different partners.

        References:
            [EQ-TOP-PERS-003]. Paths that improve a matching.

        """
        taken: dict[int, int] = {}

        @_equation("EQ-TOP-PERS-003")
        def placed(one: int, seen: set[int]) -> bool:
            """Find a partner for one feature and move others if necessary.

            References:
                [EQ-TOP-PERS-003]. No other equation is evaluated.

            """
            for other in partners(one):
                if other in seen:
                    continue
                seen.add(other)
                if other not in taken or placed(taken[other], seen):
                    taken[other] = one
                    return True
            return False

        return all(placed(one, set()) for one in needs)

    return covers(
        [i for i in rows if alone[0][i] > bound],
        lambda i: [j for j in columns if costs[i][j] <= bound],
    ) and covers(
        [j for j in columns if alone[1][j] > bound],
        lambda j: [i for i in rows if costs[i][j] <= bound],
    )
