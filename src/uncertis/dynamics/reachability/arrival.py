"""How long it takes to reach a target, between two proved bounds.

For every cell of a grid the least time to a target box is enclosed. The upper bound
belongs to a controller that acts every ``period`` with one of the given inputs, keeps
the limits on the way and copes with all unknown forces. The lower bound holds for every
controller, also for one that switches between the inputs as fast as it likes.

Main entry points:
    ``arrival_times``: both bounds for all cells.
    ``ArrivalTimes.next_input``: the input that keeps the upper bound.

Assumptions:
    The equations do not change with time and are written with operators and ``admath``.
    They also hold a little outside of the limits.

Common pitfalls:
    - An infinite upper bound means that no way was found. Only an infinite lower bound
      says that there is none.
    - The gap between the bounds shrinks slowly, with the number of cells per state,
      because every decision adds about one cell of uncertainty.

References:
    [EQ-REACH-TIME-001], [REF-MITCHELL-BAYEN-TOMLIN-2005], [REF-SAINT-PIERRE-1994].

"""

from __future__ import annotations

import heapq
import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.reachability._cells import Condition, Motion, Sides
from uncertis.dynamics.reachability._decisions import Decisions, HeldInput, System

_ROOM = 1e-12


@dataclass(frozen=True)
class ArrivalTimes:
    """Bounds of the least time from every cell of a grid to a target.

    Args:
        limits: Lower and upper limit of every state.
        target: The box that has to be reached.
        cells: Number of cells per state.

    References:
        [EQ-REACH-TIME-001]. No other equation is evaluated.

    """

    limits: Sides
    target: Sides
    cells: int
    _decisions: Decisions = field(repr=False)
    _low: array[float] = field(repr=False)
    _high: array[float] = field(repr=False)
    _next: list[HeldInput | None] = field(repr=False)

    @_equation("EQ-REACH-TIME-001")
    def bounds(self, state: Sequence[float]) -> tuple[float, float]:
        """Return the bounds of the least time from a state.

        ``inf`` as lower bound: the target cannot be reached within the limits. ``inf``
        as upper bound: no way was found.

        References:
            [EQ-REACH-TIME-001]. No other equation is evaluated.

        """
        grid = self._decisions.grid
        place = grid.place(state)
        if place is None:
            return math.inf, math.inf
        if all(a <= x <= b for x, (a, b) in zip(place, self.target, strict=True)):
            return 0.0, 0.0
        cell = grid.number(place)
        return self._low[cell], self._high[cell]

    @_equation("EQ-REACH-TIME-001")
    def next_input(self, state: Sequence[float]) -> HeldInput | None:
        """Return the input that leads to the target within the upper bound.

        After its duration the state is asked again. ``None`` in the target and where
        the upper bound is infinite.

        References:
            [EQ-REACH-TIME-001]. No other equation is evaluated.

        """
        if not 0.0 < self.bounds(state)[1] < math.inf:
            return None
        place = self._decisions.grid.place(state)
        assert place is not None
        return self._next[self._decisions.grid.number(place)]


@_equation("EQ-REACH-TIME-001")
@_source("REF-MITCHELL-BAYEN-TOMLIN-2005", where=None, relation="background")
@_source("REF-SAINT-PIERRE-1994", where=None, relation="background")
def arrival_times(
    system: System,
    limits: Sequence[tuple[float, float]],
    target: Sequence[tuple[float, float]],
    inputs: Sequence[object],
    period: float,
    *,
    forces: Sequence[float] | None = None,
    keep_out: Sequence[Condition] = (),
    wraps: Sequence[int] = (),
    cells: int = 64,
    holds: Sequence[int] = (1, 2, 4),
) -> ArrivalTimes:
    """Enclose the least time to a target box for all states within limits.

    Args:
        system: ``f(x, u)``, the rates of change for a state and an input, written with
            operators and ``admath``.
        limits: Lower and upper limit of every state.
        target: Lower and upper side of the target for every state.
        inputs: The values between which the controller chooses.
        period: Time between two decisions.
        forces: Largest size of an unknown number that is added to every rate of change
            and may vary in any way; none by default. The bounds are then those of the
            time that can be guaranteed.
        keep_out: Functions of the state that have to stay negative.
        wraps: Numbers of the states that continue at the lower limit when they pass the
            upper one.
        cells: Number of cells per state, a power of two.
        holds: Numbers of periods for which an input may be held.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-REACH-TIME-001], [REF-MITCHELL-BAYEN-TOMLIN-2005], [REF-SAINT-PIERRE-1994].

    """
    decisions = Decisions(
        system,
        limits,
        inputs,
        period,
        forces=forces,
        keep_out=keep_out,
        wraps=wraps,
        cells=cells,
        holds=holds,
    )
    goal = tuple((float(a), float(b)) for a, b in target)
    if len(goal) != len(decisions.grid.limits) or not all(a <= b for a, b in goal):
        raise ValueError("target needs an interval per state")
    high, ways = _upper_bounds(decisions, goal)
    return ArrivalTimes(
        limits=decisions.grid.limits,
        target=goal,
        cells=cells,
        _decisions=decisions,
        _low=_lower_bounds(decisions, goal),
        _high=high,
        _next=ways,
    )


@_equation("EQ-REACH-TIME-001")
def _inside(box: Sides, target: Sides) -> bool:
    """Return whether a box lies in the target.

    References:
        [EQ-REACH-TIME-001]. No other equation is evaluated.

    """
    return all(a <= p and q <= b for (p, q), (a, b) in zip(box, target, strict=True))


@_equation("EQ-REACH-TIME-001")
def _apart(box: Sides, target: Sides) -> bool:
    """Return whether a box has no state in the target.

    References:
        [EQ-REACH-TIME-001]. No other equation is evaluated.

    """
    return any(q < a or b < p for (p, q), (a, b) in zip(box, target, strict=True))


@_equation("EQ-REACH-TIME-001")
def _upper_bounds(
    decisions: Decisions, target: Sides
) -> tuple[array[float], list[HeldInput | None]]:
    """Return the time in which one controller reaches the target from every cell.

    A move is ready when all cells it may lead to have a time. The cells get their times
    in increasing order, so the first ready move is the best.

    References:
        [EQ-REACH-TIME-001]. No other equation is evaluated.

    """
    grid = decisions.grid
    high = array("d", [math.inf]) * grid.count
    ways: list[HeldInput | None] = [None] * grid.count
    # Entries: time, cell, input, duration. A cell in the target needs no input.
    ready: list[tuple[float, int, int, float]] = []
    waiting: dict[int, list[tuple[list[int], int, int, float]]] = {}
    last = {h * decisions.per_period - 1 for h in decisions.holds}
    for number in range(grid.count):
        cell = grid.cell(number)
        if _inside(grid.sides(cell), target):
            ready.append((0.0, number, -1, 0.0))
            continue
        best = math.inf
        for j, flow in enumerate(decisions.flows):
            motion = flow.motion(cell, grid.level)
            if motion is None:
                continue
            for step in range(motion.steps):
                if not motion.spread.clear[step] and not decisions.rules.hold(
                    motion.during(step)
                ):
                    break
                time = decisions.elapsed(step)
                if time >= best:
                    break
                if _inside(motion.end(step), target):
                    best = time
                    ready.append((time, number, j, time))
                    break
                if step in last:
                    cells = motion.touched(step, grid)
                    left = [len(cells)]
                    for z in cells:
                        waiting.setdefault(z, []).append((left, number, j, time))
    heapq.heapify(ready)
    while ready:
        time, number, j, duration = heapq.heappop(ready)
        if high[number] < math.inf:
            continue
        high[number] = time * (1.0 + _ROOM)
        if j >= 0:
            ways[number] = HeldInput(decisions.inputs[j], duration)
        for left, other, k, wait in waiting.pop(number, ()):
            left[0] -= 1
            if not left[0] and high[other] == math.inf:
                heapq.heappush(ready, (high[number] + wait, other, k, wait))
    return high, ways


@dataclass
class _Option:
    """Where the state can be after some time, whatever the controller does.

    Args:
        cell: The cell from which it started.
        touch: A time before which the target cannot be reached.
        time: The time at the end.
        done: Whether the value is known.

    References:
        [EQ-REACH-TIME-001]. No other equation is evaluated.

    """

    cell: int
    touch: float
    time: float
    done: bool = False


@_equation("EQ-REACH-TIME-001")
def _lower_bounds(decisions: Decisions, target: Sides) -> array[float]:
    """Return a time before which no controller reaches the target from a cell.

    Every option gives a bound: the end of its time and the smallest bound of all cells
    in which the state can then be, or the first time at which the target can be
    touched. The largest bound counts. The values are found in increasing order.

    References:
        [EQ-REACH-TIME-001]. No other equation is evaluated.

    """
    grid = decisions.grid
    low = array("d", [math.inf]) * grid.count
    waiting: dict[int, list[_Option]] = {}
    left: dict[int, int] = {}
    value: dict[int, float] = {}
    # Entries: time, a number that breaks ties, and a cell or an option.
    events: list[tuple[float, int, int | _Option]] = []
    for number in range(grid.count):
        cell = grid.cell(number)
        if not _apart(grid.sides(cell), target):
            events.append((0.0, len(events), number))
            continue
        options = []
        for flow in decisions.worst:
            motion = flow.motion(cell, grid.level)
            if motion is None:
                continue
            found = _options(decisions, motion, target, number)
            if found is None:
                break
            options.extend(found)
        else:
            left[number], value[number] = len(options), 0.0
            if not options:
                events.append((0.0, len(events), number))
            for option, cells in options:
                for z in cells:
                    waiting.setdefault(z, []).append(option)
                if option.touch < math.inf:
                    events.append((option.touch, len(events), option))
    heapq.heapify(events)
    count = len(events)
    known = bytearray(grid.count)
    while events:
        time, _, item = heapq.heappop(events)
        if isinstance(item, _Option):
            settled = [(item, item.touch)]
        elif known[item]:
            continue
        else:
            known[item] = 1
            low[item] = time * (1.0 - _ROOM)
            settled = [
                (option, min(option.touch, option.time + low[item]))
                for option in waiting.pop(item, ())
            ]
        for option, bound in settled:
            if option.done:
                continue
            option.done = True
            left[option.cell] -= 1
            value[option.cell] = max(value[option.cell], bound)
            if not left[option.cell]:
                count += 1
                heapq.heappush(events, (value[option.cell], count, option.cell))
    return low


@_equation("EQ-REACH-TIME-001")
def _options(
    decisions: Decisions, motion: Motion, target: Sides, number: int
) -> list[tuple[_Option, list[int]]] | None:
    """Return where the states of a cell can be at the ends of the holds.

    ``None`` if they all leave the limits before they can touch the target.

    References:
        [EQ-REACH-TIME-001]. No other equation is evaluated.

    """
    if decisions.rules.fail(motion.start):
        return None
    last = {h * decisions.per_period - 1 for h in decisions.holds}
    if motion.cut_short:
        last.discard(motion.steps - 1)
    touch = math.inf
    found: list[tuple[_Option, list[int]]] = []
    for step in range(motion.steps):
        time = decisions.elapsed(step)
        if touch == math.inf and not _apart(motion.during(step), target):
            touch = decisions.elapsed(step - 1)
        if not motion.spread.clear[step] and decisions.rules.fail(motion.end(step)):
            if touch == math.inf:
                return None
            return [*found, (_Option(number, touch, time), [])]
        if step in last:
            option = _Option(number, touch, time)
            found.append((option, motion.touched(step, decisions.grid)))
    return found
