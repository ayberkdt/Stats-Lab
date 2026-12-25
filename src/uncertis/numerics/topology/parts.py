"""How many separate parts a set of parameters has, with a proof.

A limit state ``f(x) <= 0`` can be reached in several separate regions. Searches find
some of them and cannot say whether one is missing. Here a box is divided into cells,
and for every cell the smallest and largest value of the function and of its slopes are
enclosed. If a slope keeps its sign on a cell, the part of the set in the cell can be
pushed to one side of the cell without tearing, and there the question has one dimension
less ([EQ-TOP-CELL-001]). So the set in every cell is empty or in one piece, and the
parts of the whole set follow from the cells that touch ([EQ-TOP-CELL-002]).

Main entry points:
    ``set_parts``: the parts of ``{f <= 0}`` in a box, with bounds of their sizes.
    ``set_shape``: parts, tunnels and cavities of the set.
    ``SetParts``, ``SetPart``, ``SetShape``: the results.

Assumptions:
    The function has continuous first derivatives and is written with operators and
    ``admath``.

Common pitfalls:
    - The number belongs to the box. Parts outside of it are not seen.
    - Where the function touches zero with a zero slope no finite number of cells
      decides. ``complete`` is then false, and the number is a proved lower bound.
    - The work grows quickly with the number of variables that matter: two bumps took
      75 cells in three variables, 900 in four and 7,300 in five.

References:
    [EQ-TOP-CELL-001], [EQ-TOP-CELL-002], [EQ-TOP-CELL-003],
    [REF-MOORE-KEARFOTT-CLOUD-2009], [REF-DELANOUE-JAULIN-COTTENCEAU-2006].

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
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.graph import _same, trace_program
from uncertis.numerics.verified import Interval, compiled_enclosure

__all__ = ["SetPart", "SetParts", "SetShape", "set_parts", "set_shape"]

Box = tuple[tuple[float, float], ...]
Point = tuple[float, ...]
Weight = Callable[[float, float], "Interval | float"]

#: Where a side is divided; not in the middle, so that symmetric sets are not met there.
_CUT = 0.4871
_INSIDE, _OUTSIDE, _MIXED, _OPEN = "inside", "outside", "mixed", "open"
#: Directions with less than this part of the largest change are not divided.
_SHARE = 0.4
#: Divisions of a side that are spent to find out whether the set meets it.
_TRIES = 40
#: Sides are not divided below this part of the longest side of the whole box.
_SMALLEST = 2.0**-30


@dataclass(frozen=True)
class SetPart:
    """One connected part of a set.

    Attributes:
        point: A point that is proved to belong to the part.
        hull: The smallest box of cells that contains it.
        least: Proved lower bound of its size.
        most: Proved upper bound of its size.
        at_border: Whether it reaches the border of the box; ``None`` if this was not
            decided.
        cells: Cells that contain it together, and whether each lies completely inside.

    References:
        [EQ-TOP-CELL-002].

    """

    point: Point
    hull: Box
    least: float
    most: float
    at_border: bool | None
    cells: tuple[tuple[Box, bool], ...] = field(repr=False)


@dataclass(frozen=True)
class SetParts:
    """The parts of a set in a box.

    Attributes:
        parts: The parts, the largest one first. If the result is not complete, parts
            that may be connected are listed as one.
        complete: Whether the number of parts is proved. Otherwise it is a proved lower
            bound.
        undecided: Number of cells and contacts that were not decided.
        unassigned: Upper bound of the size of undecided cells that belong to none of
            the parts.
        evaluated: Number of cells that were examined.

    References:
        [EQ-TOP-CELL-002].

    """

    parts: tuple[SetPart, ...]
    complete: bool
    undecided: int
    unassigned: float
    evaluated: int

    @_equation("EQ-TOP-CELL-002")
    def __len__(self) -> int:
        """Return the number of parts.

        References:
            [EQ-TOP-CELL-002]. No equation is evaluated.

        """
        return len(self.parts)


@dataclass(frozen=True)
class SetShape:
    """Parts, tunnels and cavities of a set in a box.

    Attributes:
        parts: The parts of the set, the largest one first.
        holes: The parts of the rest that the set encloses.
        euler: The number of parts minus tunnels plus cavities, and so on; ``None`` if
            it was not decided.
        numbers: The numbers of parts and holes in the plane, or of parts, tunnels and
            cavities in space. ``None`` if they were not decided or if there are more
            than three variables.
        evaluated: Number of cells that were examined.

    References:
        [EQ-TOP-CELL-003].

    """

    parts: SetParts
    holes: tuple[SetPart, ...]
    euler: int | None
    numbers: tuple[int, ...] | None
    evaluated: int

    @property
    @_equation("EQ-TOP-CELL-003")
    def complete(self) -> bool:
        """Say whether all numbers are proved.

        References:
            [EQ-TOP-CELL-003]. No equation is evaluated.

        """
        return self.numbers is not None


class _Cell:
    """A cell of the tree of divided boxes.

    References:
        [EQ-TOP-CELL-001]. No equation is evaluated.

    """

    __slots__ = ("box", "children", "place", "point", "state")

    @_equation("EQ-TOP-CELL-001")
    def __init__(self, box: Box) -> None:
        """Start with an undivided cell.

        References:
            [EQ-TOP-CELL-001]. No equation is evaluated.

        """
        self.box = box
        self.children: tuple[_Cell, _Cell] | None = None
        self.state = _OPEN
        self.point: Point | None = None
        self.place = -1


class _Paving:
    """Cells of a box with what is known of a function on them.

    References:
        [EQ-TOP-CELL-001], [EQ-TOP-CELL-002].

    """

    @_equation("EQ-TOP-CELL-001")
    def __init__(
        self,
        function: Callable[[Sequence[Any]], Any],
        box: Box,
        limit: int,
        *,
        strict: bool,
    ) -> None:
        """Record the function and its slopes.

        References:
            [EQ-TOP-CELL-001]. No equation is evaluated.

        """
        d = len(box)
        program = trace_program(function, d)
        gradient = program.gradient()

        @_equation("EQ-TOP-CELL-001")
        def joint(z: Sequence[Any]) -> list[Any]:
            """Return value, mean value form and slopes for a cell and its middle.

            References:
                [EQ-TOP-CELL-001]. ``f(c) + grad f(X) . (X - c)``.

            """
            x, c = z[:d], z[d:]
            slopes = gradient.evaluate(x, constant=_same)
            middle = program.evaluate(c, constant=_same)[0]
            return [
                program.evaluate(x, constant=_same)[0],
                middle + sum(g * (v - w) for g, v, w in zip(slopes, x, c, strict=True)),
                *slopes,
            ]

        self.value = compiled_enclosure(program)
        self.joint = compiled_enclosure(joint, 2 * d)
        self.root, self.limit = _Cell(box), limit
        self.sides = [b - a for a, b in box]
        self.count = 1
        self.strict = strict
        self.known: dict[Box, Point | bool | None] = {}

    @_equation("EQ-TOP-CELL-001")
    def holds(self, value: Interval) -> bool | None:
        """Say whether enclosed values belong to the set, or ``None`` if both occur.

        References:
            [EQ-TOP-CELL-001]. Zero belongs to the closed set only.

        """
        if value.hi < 0.0 or (value.hi == 0.0 and not self.strict):
            return True
        if value.lo > 0.0 or (value.lo == 0.0 and self.strict):
            return False
        return None

    @_equation("EQ-TOP-CELL-001")
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def enclosed(self, box: Box) -> tuple[Interval, list[Interval]]:
        """Return enclosures of the function and of its slopes on a cell.

        References:
            [EQ-TOP-CELL-001], [REF-MOORE-KEARFOTT-CLOUD-2009]. Interval arithmetic and
            the mean value form, whichever is narrower.

        """
        everything = Interval(-math.inf, math.inf)
        try:
            value = Interval(*self.value.bounds(box)[0])
        except (ArithmeticError, ValueError):
            return everything, [everything] * len(box)
        if self.holds(value) is not None:
            return value, []
        middle = [0.5 * (a + b) for a, b in box]
        try:
            _, other, *slopes = self.joint.bounds([*box, *((c, c) for c in middle)])
            found = [Interval(*g) for g in slopes]
            value = value.intersection(Interval(*other)) or value
        except (ArithmeticError, ValueError):
            return value, [everything] * len(box)
        return value, found

    @_equation("EQ-TOP-CELL-001")
    def decided(
        self, box: Box, bounds: tuple[Interval, list[Interval]] | None = None
    ) -> Point | bool | None:
        """Decide whether the set meets a cell, and that it is in one piece there.

        Returns:
            A point of the set in the cell, ``False`` if there is none, or ``None`` if
            the enclosures are too wide.

        References:
            [EQ-TOP-CELL-001]. A slope with one sign leads to the side with the smaller
            values.

        """
        if box in self.known:
            return self.known[box]
        value, slopes = bounds or self.enclosed(box)
        held = self.holds(value)
        found: Point | bool | None = None
        if held:
            found = tuple(0.5 * (a + b) for a, b in box)
        elif held is False:
            found = False
        else:
            steady = [
                (-g.mignitude * (b - a), j, a if g.lo >= 0.0 else b)
                for j, ((a, b), g) in enumerate(zip(box, slopes, strict=True))
                if a < b and (g.lo >= 0.0 or g.hi <= 0.0)
            ]
            for _, j, end in sorted(steady)[:2]:
                found = self.decided((*box[:j], (end, end), *box[j + 1 :]))
                if found is not None:
                    break
        self.known[box] = found
        return found

    @_equation("EQ-TOP-CELL-001")
    def halves(self, box: Box, slopes: Sequence[Interval]) -> tuple[Box, Box]:
        """Divide a box across its longest side that matters for the function.

        Directions in which the function changes much less than in others are left
        alone, however long they are.

        References:
            [EQ-TOP-CELL-001]. No equation is evaluated.

        """
        shares = [(b - a) / s for (a, b), s in zip(box, self.sides, strict=True)]
        change = [
            g.magnitude * (b - a) if g.magnitude < math.inf else 0.0
            for (a, b), g in zip(box, slopes or [Interval(0.0)] * len(box), strict=True)
        ]
        least, widest = _SHARE * max(change), max(shares)
        axis = max(
            (
                j
                for j, (share, size) in enumerate(zip(shares, change, strict=True))
                if size >= least and share > _SMALLEST * widest
            ),
            key=lambda j: (shares[j], change[j]),
        )
        a, b = box[axis]
        cut = a + _CUT * (b - a)
        return (
            (*box[:axis], (a, cut), *box[axis + 1 :]),
            (*box[:axis], (cut, b), *box[axis + 1 :]),
        )

    @_equation("EQ-TOP-CELL-001")
    def divisible(self, box: Box) -> bool:
        """Say whether a box may still be divided.

        References:
            [EQ-TOP-CELL-001]. Limits of the number of cells and of their size.

        """
        return self.count < self.limit and any(
            b - a > _SMALLEST * s for (a, b), s in zip(box, self.sides, strict=True)
        )

    @_equation("EQ-TOP-CELL-001")
    def divided(
        self, cell: _Cell, slopes: Sequence[Interval] | None = None
    ) -> tuple[_Cell, _Cell]:
        """Divide a cell of the tree.

        References:
            [EQ-TOP-CELL-001]. No equation is evaluated.

        """
        if slopes is None:
            _, slopes = self.enclosed(cell.box)
        first, second = self.halves(cell.box, slopes)
        cell.children = (_Cell(first), _Cell(second))
        self.count += 1
        return cell.children

    @_equation("EQ-TOP-CELL-001")
    def resolve(self, cells: Sequence[_Cell]) -> None:
        """Divide cells until each is decided or the limit is reached.

        References:
            [EQ-TOP-CELL-001]. Large cells first.

        """
        waiting = [(-self.share(c.box), k, c) for k, c in enumerate(cells)]
        number = len(waiting)
        heapq.heapify(waiting)
        while waiting:
            _, _, cell = heapq.heappop(waiting)
            bounds = self.enclosed(cell.box)
            found = self.decided(cell.box, bounds)
            if found is None:
                if self.divisible(cell.box):
                    for part in self.divided(cell, bounds[1]):
                        number += 1
                        heapq.heappush(waiting, (-self.share(part.box), number, part))
            elif isinstance(found, tuple):
                cell.point = found
                cell.state = _INSIDE if self.holds(bounds[0]) else _MIXED
            else:
                cell.state = _OUTSIDE

    @_equation("EQ-TOP-CELL-002")
    def meets(self, box: Box) -> bool | None:
        """Say whether the set has a point in a box, or ``None`` if that stays open.

        References:
            [EQ-TOP-CELL-002]. Some corners are tried before the box is divided.

        """
        waiting, tries = [box], _TRIES
        while waiting:
            part = waiting.pop()
            found = self.decided(part)
            if found is False:
                continue
            if found is not None:
                return True
            for corner in itertools.product(*({a, b} for a, b in part)):
                if self.holds(self.enclosed(tuple((c, c) for c in corner))[0]):
                    return True
            if tries == 0:
                return None
            tries -= 1
            waiting.extend(self.halves(part, self.enclosed(part)[1]))
        return False

    @_equation("EQ-TOP-CELL-003")
    def euler(self, box: Box, cell: _Cell | None = None) -> int | None:
        """Return the Euler characteristic of the set in a box.

        References:
            [EQ-TOP-CELL-003]. Both halves minus their common side.

        """
        if cell is not None and cell.children is not None:
            first, second = cell.children
            halves, cells = (first.box, second.box), cell.children
        else:
            found = self.decided(box)
            if found is not None:
                return 0 if found is False else 1
            if cell is not None or not self.divisible(box):
                return None
            self.count += 1
            halves, cells = self.halves(box, self.enclosed(box)[1]), None
        common = tuple(
            (max(a, c), min(b, d)) for (a, b), (c, d) in zip(*halves, strict=True)
        )
        total = 0
        for part, sign, known in (
            (halves[0], 1, cells and cells[0]),
            (halves[1], 1, cells and cells[1]),
            (common, -1, None),
        ):
            number = self.euler(part, known or None)
            if number is None:
                return None
            total += sign * number
        return total

    @_equation("EQ-TOP-CELL-001")
    def share(self, box: Box) -> float:
        """Return the size of a cell relative to the whole box.

        References:
            [EQ-TOP-CELL-001]. No equation is evaluated.

        """
        return math.prod((b - a) / s for (a, b), s in zip(box, self.sides, strict=True))

    @_equation("EQ-TOP-CELL-002")
    def touching(self, box: Box) -> list[_Cell]:
        """Return all cells of the tree that share a point with a box.

        References:
            [EQ-TOP-CELL-002]. No equation is evaluated.

        """
        found: list[_Cell] = []
        waiting = [self.root]
        while waiting:
            cell = waiting.pop()
            if all(
                a <= d and c <= b for (a, b), (c, d) in zip(box, cell.box, strict=True)
            ):
                if cell.children is None:
                    found.append(cell)
                else:
                    waiting.extend(cell.children)
        return found

    @_equation("EQ-TOP-CELL-002")
    def collected(self) -> list[_Cell]:
        """Return the cells that are not known to lie outside, numbered.

        References:
            [EQ-TOP-CELL-002]. No equation is evaluated.

        """
        found: list[_Cell] = []
        waiting = [self.root]
        while waiting:
            cell = waiting.pop()
            if cell.children is not None:
                waiting.extend(cell.children)
            elif cell.state != _OUTSIDE:
                cell.place = len(found)
                found.append(cell)
        return found


class _Groups:
    """Disjoint groups of numbered objects.

    References:
        [EQ-TOP-CELL-002]. No equation is evaluated.

    """

    @_equation("EQ-TOP-CELL-002")
    def __init__(self, size: int) -> None:
        """Start with one group per object.

        References:
            [EQ-TOP-CELL-002]. No equation is evaluated.

        """
        self.parent = list(range(size))

    @_equation("EQ-TOP-CELL-002")
    def top(self, place: int) -> int:
        """Return the representative of a group.

        References:
            [EQ-TOP-CELL-002]. No equation is evaluated.

        """
        while self.parent[place] != place:
            self.parent[place] = self.parent[self.parent[place]]
            place = self.parent[place]
        return place

    @_equation("EQ-TOP-CELL-002")
    def join(self, a: int, b: int) -> None:
        """Join two groups.

        References:
            [EQ-TOP-CELL-002]. No equation is evaluated.

        """
        a, b = self.top(a), self.top(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


@_equation("EQ-TOP-CELL-001")
@_equation("EQ-TOP-CELL-002")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def set_parts(
    function: Callable[[Sequence[Any]], Any],
    box: Sequence[tuple[float, float]],
    *,
    strict: bool = False,
    weights: Sequence[Weight] | None = None,
    gap: float = 0.05,
    max_cells: int = 20_000,
) -> SetParts:
    """Return the connected parts of ``{f <= 0}`` in a box.

    Args:
        function: The function ``f`` of a sequence of numbers.
        box: Two finite numbers per variable.
        strict: Whether the set is ``{f < 0}`` instead.
        weights: For every variable a function of the ends of an interval that returns
            its size, for example its probability; the length by default. The size of a
            cell is the product. If the function returns an
            :class:`~uncertis.numerics.verified.Interval`, the rounding of the weight is
            inside the bounds too.
        gap: Cells at the edge of the set are divided further until their sizes add up
            to at most this part of the size of the set. With ``math.inf`` the search
            ends when the number of parts is known.
        max_cells: Largest number of cells.

    Raises:
        ValueError: If the box is empty or a setting is out of range.

    References:
        [EQ-TOP-CELL-001], [EQ-TOP-CELL-002], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    region = tuple((float(a), float(b)) for a, b in box)
    if not region or any(not (math.isfinite(b - a) and a < b) for a, b in region):
        raise ValueError("the box needs one finite interval per variable")
    if weights is not None and len(weights) != len(region):
        raise ValueError("one weight per variable is needed")
    if not gap > 0.0:
        raise ValueError("gap must be positive")
    paving = _Paving(
        function, region, integer_at_least(max_cells, "max_cells"), strict=strict
    )
    return _found(paving, region, weights, gap)


@_equation("EQ-TOP-CELL-002")
def _found(
    paving: _Paving, region: Box, weights: Sequence[Weight] | None, gap: float
) -> SetParts:
    """Divide the box until the contacts of all cells are known.

    References:
        [EQ-TOP-CELL-002]. No other equation is evaluated.

    """
    paving.resolve([paving.root])
    while True:
        cells = paving.collected()
        groups, doubts = _contacts(paving, cells)
        open_ones = [
            (a, b) for a, b in doubts if groups.top(a.place) != groups.top(b.place)
        ]
        again = {
            id(cell): cell
            for pair in open_ones
            for cell in pair
            if cell.state == _MIXED
        }
        if not again or paving.count >= paving.limit:
            break
        parts = [part for cell in again.values() for part in paving.divided(cell)]
        paving.resolve(parts)
    undecided = len(open_ones) + sum(cell.state == _OPEN for cell in cells)
    for a, b in open_ones:
        groups.join(a.place, b.place)
    members: dict[int, list[_Cell]] = {}
    for cell in cells:
        members.setdefault(groups.top(cell.place), []).append(cell)
    groups_found = list(members.values())
    sure = [any(c.point is not None for c in cells) for cells in groups_found]
    sizes = _sizes(paving, groups_found, weights, gap)
    found = [
        _part(paving, cells, size, region)
        for cells, size, one in zip(groups_found, sizes, sure, strict=True)
        if one
    ]
    found.sort(key=lambda part: -part.most)
    alone = [size[1] for size, one in zip(sizes, sure, strict=True) if not one]
    return SetParts(
        tuple(found),
        not undecided,
        undecided,
        math.nextafter(math.fsum(alone), math.inf) if alone else 0.0,
        paving.count,
    )


@_equation("EQ-TOP-CELL-002")
def _contacts(
    paving: _Paving, cells: Sequence[_Cell]
) -> tuple[_Groups, list[tuple[_Cell, _Cell]]]:
    """Join cells in which the set is connected across their common side.

    Returns:
        The groups, and pairs for which this was not decided.

    References:
        [EQ-TOP-CELL-002]. Two pieces are connected if the set meets the common side.

    """
    groups = _Groups(len(cells))
    doubts: list[tuple[_Cell, _Cell]] = []
    later: list[tuple[_Cell, _Cell, Box]] = []
    for cell in cells:
        for other in paving.touching(cell.box):
            if other.place <= cell.place or other.state == _OUTSIDE:
                continue
            common = tuple(
                (max(a, c), min(b, d))
                for (a, b), (c, d) in zip(cell.box, other.box, strict=True)
            )
            # Cells around a common edge or corner are connected by sides.
            if sum(a == b for a, b in common) != 1:
                continue
            states = {cell.state, other.state}
            if _OPEN in states:
                doubts.append((cell, other))
            elif _INSIDE in states:
                groups.join(cell.place, other.place)
            else:
                later.append((cell, other, common))
    for cell, other, common in later:
        if groups.top(cell.place) == groups.top(other.place):
            continue
        met = paving.meets(common)
        if met is None:
            doubts.append((cell, other))
        elif met:
            groups.join(cell.place, other.place)
    return groups, doubts


@_equation("EQ-TOP-CELL-002")
def _sizes(
    paving: _Paving,
    parts: Sequence[Sequence[_Cell]],
    weights: Sequence[Weight] | None,
    gap: float,
) -> list[tuple[float, float, list[tuple[Box, bool]]]]:
    """Return bounds of the sizes of all parts, and the cells that prove them.

    References:
        [EQ-TOP-CELL-002]. Cells inside count for both bounds, others for the upper one.

    """
    measure = weights or [_length] * len(paving.sides)

    @_equation("EQ-TOP-CELL-002")
    def size(box: Box) -> tuple[float, float]:
        """Return bounds of the size of a cell.

        References:
            [EQ-TOP-CELL-002]. A product over the variables.

        """
        total = Interval(1.0)
        for w, (a, b) in zip(measure, box, strict=True):
            total = total * w(a, b)
        return total.lo, total.hi

    sure: list[list[tuple[float, float]]] = [[] for _ in parts]
    cover: list[list[tuple[Box, bool]]] = [[] for _ in parts]
    waiting: list[tuple[float, int, int, _Cell]] = []
    number = 0
    for k, cells in enumerate(parts):
        for cell in cells:
            if cell.state == _INSIDE:
                sure[k].append(size(cell.box))
                cover[k].append((cell.box, True))
            else:
                number += 1
                heapq.heappush(waiting, (-size(cell.box)[1], number, k, cell))
    total = math.fsum(v[1] for part in sure for v in part)
    rest = -math.fsum(item[0] for item in waiting)
    while waiting and rest > gap * (total + rest) and paving.count < paving.limit:
        amount, _, k, cell = heapq.heappop(waiting)
        rest += amount
        for part in paving.divided(cell):
            held = paving.holds(paving.enclosed(part.box)[0])
            if held is False:
                continue
            piece = size(part.box)
            if held:
                sure[k].append(piece)
                cover[k].append((part.box, True))
                total += piece[1]
            else:
                number += 1
                rest += piece[1]
                heapq.heappush(waiting, (-piece[1], number, k, part))
        # The cell stays a member of its part; its own box is still correct.
        cell.children = None
    most = [[v[1] for v in part] for part in sure]
    for amount, _, k, cell in waiting:
        most[k].append(-amount)
        cover[k].append((cell.box, False))
    return [
        (
            max(math.nextafter(math.fsum(v[0] for v in s), -math.inf), 0.0),
            math.nextafter(math.fsum(m), math.inf),
            boxes,
        )
        for s, m, boxes in zip(sure, most, cover, strict=True)
    ]


@_equation("EQ-TOP-CELL-002")
def _length(a: float, b: float) -> Interval:
    """Return the length of an interval.

    References:
        [EQ-TOP-CELL-002]. A difference with its rounding error.

    """
    return Interval(b) - a


@_equation("EQ-TOP-CELL-002")
def _part(
    paving: _Paving,
    cells: Sequence[_Cell],
    size: tuple[float, float, list[tuple[Box, bool]]],
    region: Box,
) -> SetPart:
    """Return the description of one part.

    References:
        [EQ-TOP-CELL-002]. No equation is evaluated.

    """
    sure = sorted(
        (cell for cell in cells if cell.point is not None),
        key=lambda cell: (cell.state != _INSIDE, -paving.share(cell.box)),
    )
    point = sure[0].point
    assert point is not None
    hull = tuple(
        (min(box[j][0] for box, _ in size[2]), max(box[j][1] for box, _ in size[2]))
        for j in range(len(region))
    )
    border: bool | None = False
    for cell in cells:
        for j, (a, b) in enumerate(region):
            for end in (a, b):
                if end not in cell.box[j]:
                    continue
                side = (*cell.box[:j], (end, end), *cell.box[j + 1 :])
                met = cell.state == _INSIDE or paving.meets(side)
                if met:
                    border = True
                elif met is None and border is False:
                    border = None
        if border:
            break
    return SetPart(
        point,
        hull,
        size[0],
        size[1],
        border,
        tuple(size[2]),
    )


@_equation("EQ-TOP-CELL-003")
@_source("REF-DELANOUE-JAULIN-COTTENCEAU-2006", where=None, relation="background")
def set_shape(
    function: Callable[[Sequence[Any]], Any],
    box: Sequence[tuple[float, float]],
    *,
    max_cells: int = 40_000,
) -> SetShape:
    """Return the numbers of parts, tunnels and cavities of ``{f <= 0}`` in a box.

    The parts of the set and of the rest are counted on two different divisions of the
    box, and the alternating sum of all numbers follows from a third count over cells
    and their sides. In the plane one of the three is not needed and is compared.

    Args:
        function: The function ``f`` of a sequence of numbers.
        box: Two finite numbers per variable.
        max_cells: Largest number of cells for each of the two divisions.

    Raises:
        ValueError: If the box is empty or a setting is out of range.
        ArithmeticError: If the counts contradict each other.

    References:
        [EQ-TOP-CELL-003], [REF-DELANOUE-JAULIN-COTTENCEAU-2006]. The nearest known
        method; it tests cells with stars instead of slopes.

    """
    region = tuple((float(a), float(b)) for a, b in box)
    integer_at_least(max_cells, "max_cells")
    if not region or any(not (math.isfinite(b - a) and a < b) for a, b in region):
        raise ValueError("the box needs one finite interval per variable")
    paving = _Paving(function, region, max_cells, strict=False)
    parts = _found(paving, region, None, math.inf)
    paving.limit += max_cells
    euler = paving.euler(region, paving.root)

    @_equation("EQ-TOP-CELL-003")
    def negative(x: Sequence[Any]) -> Any:
        """Return the function with the other sign.

        References:
            [EQ-TOP-CELL-003]. No equation is evaluated.

        """
        return -function(x)

    other = _Paving(negative, region, max_cells, strict=True)
    rest = _found(other, region, None, math.inf)
    holes = tuple(part for part in rest.parts if part.at_border is False)
    known = (
        parts.complete
        and rest.complete
        and euler is not None
        and all(part.at_border is not None for part in rest.parts)
    )
    numbers: tuple[int, ...] | None = None
    if known and euler is not None and len(region) <= 3:
        first, last = len(parts), len(holes)
        numbers = {
            1: (first,),
            2: (first, last),
            3: (first, first + last - euler, last),
        }[len(region)]
        if euler != sum((-1) ** k * n for k, n in enumerate(numbers)):
            raise ArithmeticError("two counts of the same set contradict each other")
    return SetShape(parts, holes, euler, numbers, paving.count + other.count)
