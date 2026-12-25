"""Where the states of a grid cell go, as boxes with all errors inside.

A box of states is divided into cells. The flow of a field over a short time is known
on a whole part of the box as a polynomial of the start with a proved rest
(:func:`~uncertis.numerics.verified.verified_flow_map`). The box around the end states
of one cell follows from the polynomial at its middle, the slopes there and a bound of
the second derivatives. This takes some microseconds per cell. Unknown additions to the
field widen the boxes by a linear system that bounds the difference of two solutions.

References:
    [EQ-REACH-CELL-001], [EQ-REACH-CELL-002], [REF-MAKINO-BERZ-1999].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from operator import le, mul
from typing import Any, Final, NamedTuple, Protocol

from uncertis._scimeta import equation as _equation
from uncertis.core._checks import finite_entries
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.verified import (
    Interval,
    TaylorModel,
    VerificationError,
    compiled_enclosure,
    verified_flow_map,
)

Pair = tuple[float, float]
Sides = tuple[Pair, ...]
Cell = tuple[int, ...]
#: Whether every state can fall and whether it can rise.
Trends = Sequence[tuple[bool, bool]]
Field = Callable[[Sequence[Any]], Sequence[Any]]
Condition = Callable[[Sequence[Any]], Any]


class Additions(Protocol):
    """Unknown numbers that are added to the rates of change.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """

    def sizes(self, box: Sides) -> list[float]:
        """Return the largest size of every addition for the states in a box.

        References:
            [EQ-REACH-CELL-002]. No other equation is evaluated.

        """
        ...

    def rates(self, box: Sides) -> list[Pair]:
        """Return bounds of the rates of change with the additions.

        References:
            [EQ-REACH-CELL-002]. No other equation is evaluated.

        """
        ...


#: Cells are taken larger by this share, which covers the rounding of their sides.
_GUARD: Final = 1e-9
_UNIT: Final = 2.0**-52
#: Largest rest of the polynomials in widths of a cell.
_REST: Final = 0.2
#: A part of the box is too large if the flow needs more substeps for one step.
_PATIENCE: Final = 3
_DEGREE: Final = 4
_ORDER: Final = 8
_TOLERANCE: Final = 1e-5
#: Shares of a step that are tried when the flow cannot be followed for all of it.
_SHARES: Final = tuple(2.0**-k for k in range(7))
_PROBLEMS: Final = (VerificationError, ValueError, ZeroDivisionError, OverflowError)


@dataclass(frozen=True)
class Grid:
    """A box of states, divided into ``2**level`` cells along every axis.

    Args:
        limits: Lower and upper limit of every state.
        level: Number of halvings.
        wraps: Numbers of the states that continue at the lower limit when they pass the
            upper one, such as angles.

    References:
        [EQ-REACH-CELL-001]. No equation is evaluated.

    """

    limits: Sides
    level: int
    wraps: frozenset[int] = frozenset()

    @cached_property
    @_equation("EQ-REACH-CELL-001")
    def widths(self) -> tuple[float, ...]:
        """Return the width of a cell along every axis.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        return tuple((b - a) / (1 << self.level) for a, b in self.limits)

    @cached_property
    @_equation("EQ-REACH-CELL-001")
    def guards(self) -> tuple[float, ...]:
        """Return the share of a cell that rounding of positions can reach.

        References:
            [EQ-REACH-CELL-001]. The rounding errors of ``a + w k`` are bounded.

        """
        return tuple(
            _GUARD + 8.0 * _UNIT * max(abs(a), abs(b)) / w
            for (a, b), w in zip(self.limits, self.widths, strict=True)
        )

    @property
    @_equation("EQ-REACH-CELL-001")
    def count(self) -> int:
        """Return the number of cells.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        return 1 << (self.level * len(self.limits))

    @_equation("EQ-REACH-CELL-001")
    def finer(self) -> Grid:
        """Return the grid with halved cells.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        return replace(self, level=self.level + 1)

    @_equation("EQ-REACH-CELL-001")
    def cell(self, number: int) -> Cell:
        """Return the position of a cell along every axis.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        mask = (1 << self.level) - 1
        last = len(self.limits) - 1
        return tuple(
            (number >> (self.level * (last - k))) & mask for k in range(last + 1)
        )

    @_equation("EQ-REACH-CELL-001")
    def place(self, state: Sequence[float]) -> tuple[float, ...] | None:
        """Return the state within the limits, or ``None`` if it is outside.

        Raises:
            ValueError: If an entry is not a finite number, such as the reading of a
                sensor that has failed. Nothing can be said about such a state.

        References:
            [EQ-REACH-CELL-001]. Angles are moved by whole turns.

        """
        if len(state) != len(self.limits):
            raise ValueError(f"the state needs {len(self.limits)} entries")
        finite_entries(state, "the state")
        found = []
        for k, ((a, b), x) in enumerate(zip(self.limits, state, strict=True)):
            inside = a + (x - a) % (b - a) if k in self.wraps else x
            if not a <= inside <= b:
                return None
            found.append(inside)
        return tuple(found)

    @_equation("EQ-REACH-CELL-001")
    def number(self, state: Sequence[float]) -> int:
        """Return the number of the cell of a state within the limits.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        total, last = 0, (1 << self.level) - 1
        for (a, _), w, x in zip(self.limits, self.widths, state, strict=True):
            total = (total << self.level) | min(int((x - a) / w), last)
        return total

    @_equation("EQ-REACH-CELL-001")
    def middle(self, cell: Cell) -> tuple[float, ...]:
        """Return the middle of a cell.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        return tuple(
            a + w * (k + 0.5)
            for (a, _), w, k in zip(self.limits, self.widths, cell, strict=True)
        )

    @_equation("EQ-REACH-CELL-001")
    def sides(self, cell: Cell) -> Sides:
        """Return the sides of a cell, moved outward by the guards within the limits.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        return tuple(
            (max(a, a + w * (k - g)), min(b, a + w * (k + 1 + g)))
            for (a, b), w, g, k in zip(
                self.limits, self.widths, self.guards, cell, strict=True
            )
        )

    @_equation("EQ-REACH-CELL-001")
    def touched(self, box: Sides, cell: Cell = (), trends: Trends = ()) -> list[int]:
        """Return the numbers of all cells that a box may touch.

        Parts of the box outside of the limits are left out.

        Args:
            box: The box.
            cell: The cell from which the states come.
            trends: Whether every state can fall and can rise on the way. Guards would
                add a neighbour for a state that stands still; the trends leave it out.

        References:
            [EQ-REACH-CELL-001]. The guards cover the rounding errors.

        """
        size = 1 << self.level
        found = [0]
        for k, ((a, _), w, g, (low, high)) in enumerate(
            zip(self.limits, self.widths, self.guards, box, strict=True)
        ):
            first = math.floor((low - a) / w - g)
            last = math.floor((high - a) / w + g)
            if cell:
                falls, rises = trends[k]
                first = first if falls else max(first, cell[k])
                last = last if rises else min(last, cell[k])
            if k in self.wraps:
                last = min(last, first + size - 1)
                places: Sequence[int] = [m % size for m in range(first, last + 1)]
            else:
                places = range(max(first, 0), min(last, size - 1) + 1)
            found = [(z << self.level) | m for z in found for m in places]
        return found


class Rules:
    """The states that are allowed: limits, and functions that must stay negative.

    References:
        [EQ-REACH-CELL-001]. No equation is evaluated.

    """

    @_equation("EQ-REACH-CELL-001")
    def __init__(self, grid: Grid, keep_out: Sequence[Condition]) -> None:
        """Record the functions.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        n = len(grid.limits)
        self._limits = [
            (-math.inf, math.inf) if k in grid.wraps else pair
            for k, pair in enumerate(grid.limits)
        ]
        self._functions = [
            compiled_enclosure(trace_program(g, n)).bounds for g in keep_out
        ]

    @_equation("EQ-REACH-CELL-001")
    def hold(self, box: Sides) -> bool:
        """Return whether every state of a box is proved to be allowed.

        References:
            [EQ-REACH-CELL-001]. The functions are enclosed on the box.

        """
        for (low, high), (a, b) in zip(box, self._limits, strict=True):
            if low < a or high > b:
                return False
        try:
            return all(bounds(box)[0][1] < 0.0 for bounds in self._functions)
        except _PROBLEMS:
            return False

    @_equation("EQ-REACH-CELL-001")
    def fail(self, box: Sides) -> bool:
        """Return whether no state of a box is allowed.

        References:
            [EQ-REACH-CELL-001]. The functions are enclosed on the box.

        """
        for (low, high), (a, b) in zip(box, self._limits, strict=True):
            if low > b or high < a:
                return True
        try:
            return any(bounds(box)[0][0] >= 0.0 for bounds in self._functions)
        except _PROBLEMS:
            return False


class _Piece:
    """The motion of all states of a part of the box, as polynomials of the start.

    References:
        [EQ-REACH-CELL-001]. The polynomials are stored with bounds of what they miss.

    """

    @_equation("EQ-REACH-CELL-001")
    def __init__(
        self,
        box: Sides,
        models: Sequence[Sequence[TaylorModel]],
        bends: Sequence[Sequence[float]],
        *,
        complete: bool,
        duration: float,
    ) -> None:
        """Take the models of all steps.

        Args:
            box: The part of the box of states.
            models: One model per state for the end of every step.
            bends: How far a path leaves the straight line between two times, for every
                step and state.
            complete: Whether no further steps are needed.
            duration: Length of all steps in units of a full step. The last one ends
                early if all states have left the allowed region.

        References:
            [EQ-REACH-CELL-001]. Slopes and second derivatives of the polynomials.

        """
        sides = [Interval(a, b) for a, b in box]
        self.middle = [v.midpoint for v in sides]
        self.radius = [v.radius for v in sides]
        self.bends = bends
        self.steps = len(bends)
        self.complete = complete
        self.duration = duration
        self.rests = [
            max(step[i].remainder.magnitude for step in models) for i in range(len(box))
        ]
        basis = models[0][0].polynomial.basis
        n = len(box)
        self._exponents = [tuple(e) for e in basis.exponents]
        position = {e: k for k, e in enumerate(self._exponents)}
        # Every monomial is an earlier one times one variable.
        self._chain = []
        for e in self._exponents[1:]:
            j = next(i for i, power in enumerate(e) if power)
            self._chain.append((position[_lowered(e, j)], j))
        count, degree = len(self._exponents), basis.order
        # Naive sums of ``count`` products, once for the value and ``n`` times for the
        # slopes with factors up to the degree.
        rounding = _UNIT * (count + degree + 4) * (1 + n * degree)
        self._steps: list[list[tuple[list[list[float]], float, list[list[float]]]]] = []
        for step in models:
            states = []
            for model in step:
                given = [float(c) for c in model.polynomial.dense_coefficients()]
                rows = [given] + [[0.0] * count for _ in range(n)]
                curve = [[0.0] * n for _ in range(n)]
                for c, e in zip(given, self._exponents, strict=True):
                    for j in range(n):
                        if c and e[j]:
                            rows[1 + j][position[_lowered(e, j)]] = c * e[j]
                        for i in range(n):
                            curve[i][j] += abs(c) * e[j] * (e[i] - (i == j))
                size = math.fsum(map(abs, given))
                rest = model.remainder.magnitude + rounding * size
                states.append((rows, rest, curve))
            self._steps.append(states)
        self._margins: dict[tuple[float, ...], list[list[float]]] = {}

    @_equation("EQ-REACH-CELL-001")
    def monomials(self, at: Sequence[float]) -> list[float]:
        """Return all monomials at a point of the scaled variables.

        References:
            [EQ-REACH-CELL-001]. No other equation is evaluated.

        """
        found = [1.0]
        for earlier, j in self._chain:
            found.append(found[earlier] * at[j])
        return found

    @_equation("EQ-REACH-CELL-001")
    def margins(self, reach: tuple[float, ...]) -> list[list[float]]:
        """Return what values and slopes at the middle of a cell can miss.

        References:
            [EQ-REACH-CELL-001]. The second derivatives are bounded on the whole part.

        """
        found = self._margins.get(reach)
        if found is None:
            found = [
                [
                    rest
                    + 0.5
                    * (1.0 + 1e-12)
                    * math.fsum(
                        c * a * b
                        for row, a in zip(curve, reach, strict=True)
                        for c, b in zip(row, reach, strict=True)
                    )
                    for _, rest, curve in states
                ]
                for states in self._steps
            ]
            self._margins[reach] = found
        return found

    @_equation("EQ-REACH-CELL-001")
    def ends(
        self, step: int, monomials: list[float], reach: tuple[float, ...]
    ) -> list[Pair]:
        """Return a box around the states at the end of a step.

        References:
            [EQ-REACH-CELL-001]. Value, slopes and margins are added.

        """
        found = []
        margins = self.margins(reach)[step]
        for (rows, _, _), margin in zip(self._steps[step], margins, strict=True):
            value = sum(map(mul, rows[0], monomials))
            size = margin
            for row, r in zip(rows[1:], reach, strict=True):
                size += abs(sum(map(mul, row, monomials))) * r
            found.append((value - size, value + size))
        return found


@_equation("EQ-REACH-CELL-001")
def _lowered(exponents: tuple[int, ...], j: int) -> tuple[int, ...]:
    """Return exponents with one power less of a variable.

    References:
        [EQ-REACH-CELL-001]. No equation is evaluated.

    """
    return (*exponents[:j], exponents[j] - 1, *exponents[j + 1 :])


class Spread(NamedTuple):
    """How far unknown additions can move the states that start in a cell.

    Args:
        ends: Largest distance at the end of every step, one number per state.
        whole: Largest distance during every step.
        trends: Whether every state can fall and can rise during a step.
        history: The same for all steps from the start.
        clear: Whether all states are proved to be allowed until the end of a step.
        duration: Length of all steps in units of a full step.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """

    ends: list[list[float]]
    whole: list[list[float]]
    trends: list[list[tuple[bool, bool]]]
    history: list[list[tuple[bool, bool]]]
    clear: list[bool]
    duration: float


class Motion:
    """What is known about all solutions that start in one cell.

    References:
        [EQ-REACH-CELL-001], [EQ-REACH-CELL-002].

    """

    __slots__ = (
        "_cell",
        "_monomials",
        "_piece",
        "_reach",
        "_seen",
        "cut_short",
        "spread",
        "start",
        "steps",
    )

    @_equation("EQ-REACH-CELL-001")
    def __init__(
        self,
        piece: _Piece,
        spread: Spread,
        start: Sides,
        at: Sequence[float],
        reach: tuple[float, ...],
        cell: Cell = (),
    ) -> None:
        """Take the polynomials and the position of the cell in them.

        References:
            [EQ-REACH-CELL-001]. The monomials at the middle are evaluated.

        """
        self.spread = spread
        self.steps = piece.steps
        self.cut_short = piece.duration < piece.steps
        self._piece = piece
        self.start = start
        self._cell = cell
        self._reach = reach
        self._monomials = piece.monomials(at)
        self._seen: dict[int, Sequence[Pair]] = {-1: start}

    @_equation("EQ-REACH-CELL-001")
    def _known(self, step: int) -> Sequence[Pair]:
        """Return a box around the ends of a step without unknown additions.

        References:
            [EQ-REACH-CELL-001]. No other equation is evaluated.

        """
        found = self._seen.get(step)
        if found is None:
            found = self._piece.ends(step, self._monomials, self._reach)
            self._seen[step] = found
        return found

    @_equation("EQ-REACH-CELL-002")
    def end(self, step: int) -> Sides:
        """Return a box around all states at the end of a step.

        References:
            [EQ-REACH-CELL-002]. A step that ends early needs the distance during it.

        """
        early = self.cut_short and step == self.steps - 1
        distance = self.spread.whole if early else self.spread.ends
        return _widened(self._known(step), distance[step])

    @_equation("EQ-REACH-CELL-001")
    def touched(self, step: int, grid: Grid) -> list[int]:
        """Return the numbers of all cells in which a state can be after a step.

        References:
            [EQ-REACH-CELL-001]. No other equation is evaluated.

        """
        return grid.touched(self.end(step), self._cell, self.spread.history[step])

    @_equation("EQ-REACH-CELL-001")
    @_equation("EQ-REACH-CELL-002")
    def during(self, step: int) -> Sides:
        """Return a box around all states from the start to the end of a step.

        References:
            [EQ-REACH-CELL-001], [EQ-REACH-CELL-002]. A path stays close to the straight
            line between its ends. A state that cannot fall is smallest at the start.

        """
        found = []
        before = self.end(step - 1) if step else self.start
        for k, ((a, b), (c, d), e, r) in enumerate(
            zip(
                self._known(step - 1),
                self._known(step),
                self._piece.bends[step],
                self.spread.whole[step],
                strict=True,
            )
        ):
            low, high = min(a, c) - e - r, max(b, d) + e + r
            falls, rises = self.spread.trends[step][k]
            found.append(
                (
                    low if falls else max(low, before[k][0]),
                    high if rises else min(high, before[k][1]),
                )
            )
        return tuple(found)


class HeldFlow:
    """The motion of a system whose field stays the same for a few steps.

    References:
        [EQ-REACH-CELL-001], [EQ-REACH-CELL-002].

    """

    @_equation("EQ-REACH-CELL-001")
    def __init__(
        self,
        field: Field,
        finest: Grid,
        rules: Rules,
        step: float,
        steps: int,
        additions: Additions | None,
    ) -> None:
        """Record the field.

        Args:
            field: ``f(x)``, written with operators and ``admath``.
            finest: The grid with the smallest cells that will be asked for.
            rules: The states that are allowed.
            step: Length of a step.
            steps: Number of steps.
            additions: Bounds of all unknown additions to the field on a box; ``None``
                if there are none.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        self._field = field
        self._finest = finest
        self._widths = finest.widths
        self._grids = {finest.level: finest}
        self._rules = rules
        self._step = step
        self.steps = steps
        self._additions = additions
        program = trace_program(field, len(finest.limits))
        self._rates = compiled_enclosure(program).bounds
        self._slopes = compiled_enclosure(program.jacobian()).bounds
        self._pieces: dict[tuple[int, Cell], _Piece | None] = {}
        self._spreads: dict[tuple[int, Cell], Spread | None] = {}

    @_equation("EQ-REACH-CELL-001")
    def _grid(self, level: int) -> Grid:
        """Return the grid of a level.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        if level not in self._grids:
            self._grids[level] = replace(self._finest, level=level)
        return self._grids[level]

    @_equation("EQ-REACH-CELL-001")
    def motion(self, cell: Cell, level: int) -> Motion | None:
        """Return the motion of a cell, or ``None`` if nothing can be proved.

        References:
            [EQ-REACH-CELL-001]. The middle of the cell in the scaled variables.

        """
        found = self._parts(cell, level)
        if found is None:
            return None
        piece, spread = found
        return self._from_cell(piece, spread, cell, level)

    @_equation("EQ-REACH-CELL-001")
    def _from_cell(
        self, piece: _Piece, spread: Spread, cell: Cell, level: int
    ) -> Motion:
        """Return the motion of a cell from the polynomials of a part around it.

        References:
            [EQ-REACH-CELL-001]. The cell in the scaled variables.

        """
        grid = self._grid(level)
        at = [
            (x - m) / r
            for x, m, r in zip(
                grid.middle(cell), piece.middle, piece.radius, strict=True
            )
        ]
        reach = tuple(
            w * (0.5 + g) / r
            for w, g, r in zip(grid.widths, grid.guards, piece.radius, strict=True)
        )
        return Motion(piece, spread, grid.sides(cell), at, reach, cell)

    @_equation("EQ-REACH-CELL-001")
    def motion_from(self, state: Sequence[float]) -> Motion | None:
        """Return the motion of one state within the limits.

        References:
            [EQ-REACH-CELL-001]. The state in the scaled variables.

        """
        grid = self._finest
        found = self._parts(grid.cell(grid.number(state)), grid.level)
        if found is None:
            return None
        piece, spread = found
        at = [
            (x - m) / r
            for x, m, r in zip(state, piece.middle, piece.radius, strict=True)
        ]
        reach = tuple(
            w * g / r
            for w, g, r in zip(grid.widths, grid.guards, piece.radius, strict=True)
        )
        return Motion(piece, spread, tuple((x, x) for x in state), at, reach)

    @_equation("EQ-REACH-CELL-001")
    def _parts(self, cell: Cell, level: int) -> tuple[_Piece, Spread] | None:
        """Return the polynomials and the effect of additions for a cell.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        piece = self._piece(cell, level)
        if piece is None:
            return None
        # The effect of additions is bounded on boxes of a few cells, if that is enough.
        coarse = min(level, max(self._finest.level - 2, 0))
        for depth in range(coarse, level + 1):
            key = depth, tuple(k >> (level - depth) for k in cell)
            if key not in self._spreads:
                self._spreads[key] = self._spread(*key)
            spread = self._spreads[key]
            if spread is not None and spread.duration >= piece.duration:
                return piece, spread
        return None

    @_equation("EQ-REACH-CELL-001")
    def _piece(self, cell: Cell, level: int) -> _Piece | None:
        """Return the largest part around a cell whose polynomials are good enough.

        Solutions that end early have polynomials only for the first steps. Smaller
        parts are then tried until two sizes in a row have added no step.

        References:
            [EQ-REACH-CELL-001]. The rests are compared with the size of the cell.

        """
        room = [_REST * w * (1 << (self._finest.level - level)) for w in self._widths]
        best, idle = None, 0
        for depth in range(level + 1):
            key = depth, tuple(k >> (level - depth) for k in cell)
            if key not in self._pieces:
                self._pieces[key] = self._built(*key)
            found = self._pieces[key]
            if found is None or not all(map(le, found.rests, room)):
                continue
            if found.complete:
                return found
            if best is None or found.steps > best.steps:
                best, idle = found, 0
                continue
            idle += 1
            if idle == 2:
                break
        return best

    @_equation("EQ-REACH-CELL-001")
    def _built(self, depth: int, cell: Cell) -> _Piece | None:
        """Return the polynomials for a part of the box, or ``None`` if it is too large.

        The steps end when all states have left the allowed region, or when the flow
        cannot be followed any further.

        References:
            [EQ-REACH-CELL-001]. The bends are bounds of ``h^2 |J f| / 8``.

        """
        grid = self._grid(depth)
        box = tuple(
            (a + w * (k - 2.0 * g), a + w * (k + 1 + 2.0 * g))
            for (a, _), w, g, k in zip(
                grid.limits, grid.widths, grid.guards, cell, strict=True
            )
        )
        start: Sequence[object] = box
        ends, bends = [], []
        complete, duration = False, 0.0
        while not complete:
            # A solution that ends early may have left the allowed region before.
            for share in _SHARES:
                found = self._stepped(start, share * self._step, grid.widths)
                if found is not None:
                    break
            if found is None or (share < 1.0 and not found[2]):
                break
            models, bend, gone = found
            start = models
            ends.append(models)
            bends.append(bend)
            duration += share
            complete = gone or len(ends) == self.steps
        if not ends:
            return None
        return _Piece(box, ends, bends, complete=complete, duration=duration)

    @_equation("EQ-REACH-CELL-001")
    def _stepped(
        self, start: Sequence[object], step: float, widths: Sequence[float]
    ) -> tuple[tuple[TaylorModel, ...], list[float], bool] | None:
        """Return the models after one step, the bends, and whether all states left.

        ``None`` if the flow cannot be followed or its rest is larger than a share of
        the part.

        References:
            [EQ-REACH-CELL-001]. The bends are bounds of ``h^2 |J f| / 8``.

        """
        n = len(widths)
        try:
            flow = verified_flow_map(
                lambda _t, x: self._field(x),
                start,
                step,
                degree=_DEGREE,
                order=_ORDER,
                tolerance=_TOLERANCE,
                max_steps=_PATIENCE,
            )
            tube = tuple(
                (min(v.lo for v in sides), max(v.hi for v in sides))
                for sides in zip(*(s.enclosure for s in flow.segments), strict=True)
            )
            rates, slopes = self._rates(tube), self._slopes(tube)
        except _PROBLEMS:
            return None
        size = 0.125 * step**2 * (1.0 + 1e-12)
        bend = [
            size
            * math.fsum(
                max(map(abs, slopes[i * n + j])) * max(map(abs, rates[j]))
                for j in range(n)
            )
            for i in range(n)
        ]
        if not all(map(math.isfinite, bend)) or not all(
            m.remainder.magnitude <= _REST * w
            for m, w in zip(flow.models, widths, strict=True)
        ):
            return None
        gone = self._rules.fail(tuple((b.lo, b.hi) for b in flow.state))
        return flow.models, bend, gone

    @_equation("EQ-REACH-CELL-002")
    def _spread(self, level: int, cell: Cell) -> Spread | None:
        """Return bounds of the effect of all additions for the starts in a cell.

        References:
            [EQ-REACH-CELL-002]. The bounds are followed step by step.

        """
        piece = self._piece(cell, level)
        if piece is None:
            return None
        n = len(cell)
        steps = piece.steps
        still, free = [[0.0] * n] * steps, [[(True, True)] * n] * steps
        bare = Spread(still, still, free, free, [], piece.duration)
        known = self._from_cell(piece, bare, cell, level)
        found = Spread([], [], [], [], [], piece.duration)
        distance = [0.0] * n
        for step in range(steps):
            tube = known.during(step)
            after = whole = distance
            if self._additions is not None:
                grown = self._moved(tube, distance)
                if grown is None:
                    return None
                after, whole = grown
            wide = _widened(tube, whole)
            try:
                rates = (
                    self._rates(wide)
                    if self._additions is None
                    else self._additions.rates(wide)
                )
            except _PROBLEMS:
                return None
            trends = [(low < 0.0, high > 0.0) for low, high in rates]
            past = found.history[-1] if step else trends
            found.ends.append(after)
            found.whole.append(whole)
            found.trends.append(trends)
            found.history.append(
                [(a or c, b or d) for (a, b), (c, d) in zip(past, trends, strict=True)]
            )
            distance = after
        # The sharper boxes with the trends decide whether a path is allowed.
        motion = self._from_cell(piece, found, cell, level)
        clear = True
        for step in range(steps):
            clear = clear and self._rules.hold(motion.during(step))
            found.clear.append(clear)
        return found

    @_equation("EQ-REACH-CELL-002")
    def _moved(
        self, tube: Sides, distance: list[float]
    ) -> tuple[list[float], list[float]] | None:
        """Return bounds of the distance at the end of a step and during it.

        References:
            [EQ-REACH-CELL-002]. A guess that contains its own result is right.

        """
        assert self._additions is not None
        n = len(tube)
        guess = [
            1.1 * d + 1e-12 * max(map(abs, sides))
            for d, sides in zip(distance, tube, strict=True)
        ]
        for _ in range(60):
            wide = _widened(tube, guess)
            try:
                push = self._additions.sizes(wide)
                slopes = self._slopes(wide)
            except _PROBLEMS:
                return None
            rates = [
                [
                    slopes[i * n + j][1] if i == j else max(map(abs, slopes[i * n + j]))
                    for j in range(n)
                ]
                for i in range(n)
            ]
            rising = [[max(v, 0.0) for v in row] for row in rates]
            whole = _grown(rising, push, distance, self._step)
            if whole is None:
                return None
            if all(w <= g for w, g in zip(whole, guess, strict=True)):
                after = _grown(rates, push, distance, self._step)
                return None if after is None else (after, whole)
            guess = [max(g, 1.1 * w) for w, g in zip(whole, guess, strict=True)]
        return None


@_equation("EQ-REACH-CELL-002")
def _widened(box: Sequence[Pair], by: Sequence[float]) -> Sides:
    """Return a box with all sides moved outward.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """
    return tuple((a - r, b + r) for (a, b), r in zip(box, by, strict=True))


@_equation("EQ-REACH-CELL-002")
def _grown(
    rates: Sequence[Sequence[float]],
    push: Sequence[float],
    start: Sequence[float],
    step: float,
) -> list[float] | None:
    """Return a bound of ``z(h)`` for ``z' = A z + w``, ``A`` without negative links.

    ``None`` if the step is too long for the series.

    References:
        [EQ-REACH-CELL-002]. With ``A = P - c`` and ``P >= 0`` all terms of the series
        are positive, and a small factor covers all rounding errors.

    """
    n = len(push)
    shift = max(0.0, *(-rates[i][i] for i in range(n)))
    matrix = [
        [v + shift if i == j else v for j, v in enumerate(row)]
        for i, row in enumerate(rates)
    ]
    size = step * max(math.fsum(row) for row in matrix)
    if not size <= 4.0:
        return None
    first, second = list(start), [step * w for w in push]
    kept, added = first, second
    for k in range(1, 40):
        first, second = (
            [step / (k + late) * sum(map(mul, row, term)) for row in matrix]
            for late, term in ((0, first), (1, second))
        )
        kept = [a + b for a, b in zip(kept, first, strict=True)]
        added = [a + b for a, b in zip(added, second, strict=True)]
    fall = math.exp(-shift * step)
    return [(1.0 + 1e-12) * (fall * a + b) for a, b in zip(kept, added, strict=True)]
