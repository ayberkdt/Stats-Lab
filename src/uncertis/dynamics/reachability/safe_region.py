"""The states from which a controller can keep the limits, between two proved bounds.

A pendulum with a weak motor cannot be held at every angle, and a car that is too close
to a wall hits it whatever the driver does. The set of states from which the limits can
be kept for ever is the *viability kernel* of the limits. Here a grid covers all states,
and every cell gets one of three answers:

- *safe*: a controller that acts every ``period`` with one of the given inputs keeps the
  limits for ever, whatever the unknown forces do;
- *lost*: no controller can, however fast it switches between the inputs or mixes them,
  if the forces act in the worst way;
- *undecided*: the cell is too close to the border.

Both answers are proofs. Smaller cells leave fewer cells undecided.

Main entry points:
    ``safe_region``: the answer for all cells.
    ``SafeRegion.allowed``: the inputs that keep a state safe, for a supervisor.

Assumptions:
    The equations do not change with time and are written with operators and ``admath``.
    They also hold a little outside of the limits.

Common pitfalls:
    - A mixture of inputs is a mixture of their rates of change. If the inputs enter
      linearly, this covers all values between the given ones. Otherwise only the given
      values and mixtures of their rates are excluded for a lost state.
    - A short ``period`` with large cells proves little: the state must move by several
      cells while an input is held.

References:
    [EQ-REACH-KEEP-001], [REF-AUBIN-2009], [REF-SAINT-PIERRE-1994].

"""

from __future__ import annotations

import math
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.reachability._cells import Condition, Grid, Sides
from uncertis.dynamics.reachability._decisions import Decisions, HeldInput, System
from uncertis.dynamics.reachability.nonlinear import Verdict

_LOST: Final = 0
_OPEN: Final = 1
_SAFE: Final = 2
_CODES: Final = {
    Verdict.UNSAFE: _LOST,
    Verdict.UNDECIDED: _OPEN,
    Verdict.SAFE: _SAFE,
}
_FIRST_LEVEL: Final = 3


@dataclass(frozen=True)
class SafeRegion:
    """What was proved about the states from which the limits can be kept.

    Args:
        limits: Lower and upper limit of every state.
        cells: Number of cells per state.
        safe: Number of cells from which the limits can be kept.
        lost: Number of cells from which they cannot.

    References:
        [EQ-REACH-KEEP-001]. No other equation is evaluated.

    """

    limits: Sides
    cells: int
    safe: int
    lost: int
    _decisions: Decisions = field(repr=False)
    _status: bytearray = field(repr=False)
    _moves: array[int] = field(repr=False)

    @property
    @_equation("EQ-REACH-KEEP-001")
    def undecided(self) -> int:
        """Return the number of cells without an answer.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        return len(self._status) - self.safe - self.lost

    @property
    @_equation("EQ-REACH-KEEP-001")
    def volume(self) -> tuple[float, float]:
        """Return bounds of the volume of all states from which the limits can be kept.

        References:
            [EQ-REACH-KEEP-001]. The cells are counted.

        """
        cell = math.prod(self._decisions.grid.widths)
        room = 1e-12
        return (
            self.safe * cell * (1.0 - room),
            (self.safe + self.undecided) * cell * (1.0 + room),
        )

    @_equation("EQ-REACH-KEEP-001")
    def verdict(self, state: Sequence[float]) -> Verdict:
        """Return what is known about a state.

        ``SAFE``: the limits can be kept for ever. ``UNSAFE``: they cannot, or the state
        is already outside. ``UNDECIDED``: neither is proved.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        grid = self._decisions.grid
        place = grid.place(state)
        if place is None:
            return Verdict.UNSAFE
        code = self._status[grid.number(place)]
        return next(v for v, c in _CODES.items() if c == code)

    @_equation("EQ-REACH-KEEP-001")
    def allowed(self, state: Sequence[float]) -> tuple[HeldInput, ...]:
        """Return the inputs that are proved to lead from a state to safe ones.

        For a safe state there is always one. A supervisor lets another controller work
        as long as its input is in the list, and takes one from the list otherwise. An
        input with a long duration is only proved if it is held for the whole time.

        References:
            [EQ-REACH-KEEP-001]. The motion of the single state is enclosed.

        """
        grid = self._decisions.grid
        place = grid.place(state)
        if place is None:
            return ()
        many = len(self._decisions.holds)
        found = []
        for j, flow in enumerate(self._decisions.flows):
            motion = flow.motion_from(place)
            if motion is None:
                continue
            for number, step in self._decisions.kept(motion):
                if all(self._status[z] == _SAFE for z in motion.touched(step, grid)):
                    found.append(j * many + number)
        cell = grid.number(place)
        # The move of the proof is valid for the whole cell.
        if self._status[cell] == _SAFE and self._moves[cell] not in found:
            found.append(self._moves[cell])
        return tuple(self._decisions.move(m) for m in found)

    @_equation("EQ-REACH-KEEP-001")
    def boxes(self, verdict: Verdict) -> Iterator[Sides]:
        """Yield all cells with an answer as boxes, for example for a drawing.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        grid = self._decisions.grid
        code = _CODES[verdict]
        for number, value in enumerate(self._status):
            if value == code:
                cell = grid.cell(number)
                yield tuple(
                    (a + w * k, a + w * (k + 1))
                    for (a, _), w, k in zip(grid.limits, grid.widths, cell, strict=True)
                )


@_equation("EQ-REACH-KEEP-001")
@_source("REF-AUBIN-2009", where=None, relation="background")
@_source("REF-SAINT-PIERRE-1994", where=None, relation="background")
def safe_region(
    system: System,
    limits: Sequence[tuple[float, float]],
    inputs: Sequence[Any],
    period: float,
    *,
    forces: Sequence[float] | None = None,
    keep_out: Sequence[Condition] = (),
    wraps: Sequence[int] = (),
    cells: int = 128,
    holds: Sequence[int] = (1, 2, 4),
) -> SafeRegion:
    """Find the states from which a controller can keep the limits for ever.

    Args:
        system: ``f(x, u)``, the rates of change for a state and an input, written with
            operators and ``admath``.
        limits: Lower and upper limit of every state.
        inputs: The values between which the controller chooses. ``[None]`` for a system
            without inputs: the result is then the largest invariant set.
        period: Time between two decisions.
        forces: Largest size of an unknown number that is added to every rate of change
            and may vary in any way; none by default.
        keep_out: Functions of the state that have to stay negative.
        wraps: Numbers of the states that continue at the lower limit when they pass the
            upper one, such as angles from ``-pi`` to ``pi``.
        cells: Number of cells per state, a power of two.
        holds: Numbers of periods for which an input may be held. Long ones make the
            answer sharper, because errors add up from decision to decision.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-REACH-KEEP-001], [REF-AUBIN-2009], [REF-SAINT-PIERRE-1994].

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
    level = min(_FIRST_LEVEL, decisions.grid.level)
    grid = replace(decisions.grid, level=level)
    status = bytearray([_OPEN]) * grid.count
    moves = array("H", bytes(2 * grid.count))
    while True:
        _mark_lost(decisions, grid, status)
        _mark_safe(decisions, grid, status, moves)
        if grid.level == decisions.grid.level:
            break
        status = bytearray(_doubled(bytes(status), 1, grid))
        moves = array("H", _doubled(moves.tobytes(), 2, grid))
        grid = grid.finer()
    return SafeRegion(
        limits=decisions.grid.limits,
        cells=cells,
        safe=status.count(_SAFE),
        lost=status.count(_LOST),
        _decisions=decisions,
        _status=status,
        _moves=moves,
    )


@_equation("EQ-REACH-KEEP-001")
def _doubled(data: bytes, size: int, grid: Grid) -> bytes:
    """Return the numbers of all cells for a grid with halved cells.

    Args:
        data: The numbers in the order of the cells.
        size: Bytes per number.
        grid: The grid of the numbers.

    References:
        [EQ-REACH-KEEP-001]. No equation is evaluated.

    """
    # From the last axis to the first: every block of the axes behind is repeated.
    block = size
    for _ in grid.limits:
        data = b"".join(data[i : i + block] * 2 for i in range(0, len(data), block))
        block *= 2 << grid.level
    return data


@_equation("EQ-REACH-KEEP-001")
def _mark_lost(decisions: Decisions, grid: Grid, status: bytearray) -> None:
    """Mark cells from which every path ends outside or in cells that are lost.

    A cell waits at one cell that is not lost for every box of its ends. Only when that
    cell is lost it has to look for another one.

    References:
        [EQ-REACH-KEEP-001]. No other equation is evaluated.

    """
    waiting: dict[int, list[tuple[int, int, int]]] = {}
    done = []

    @_equation("EQ-REACH-KEEP-001")
    def surrounded(number: int, k: int, steps: Sequence[int]) -> bool:
        """Return whether all ends of one step are lost; otherwise wait for one of them.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        motion = decisions.worst[k].motion(grid.cell(number), grid.level)
        assert motion is not None
        for step in steps:
            for z in motion.touched(step, grid):
                if status[z] != _LOST:
                    waiting.setdefault(z, []).append((number, k, step))
                    break
            else:
                return True
        return False

    for number in range(len(status)):
        if status[number] != _OPEN:
            continue
        cell = grid.cell(number)
        for k, flow in enumerate(decisions.worst):
            motion = flow.motion(cell, grid.level)
            if motion is None:
                continue
            steps = decisions.ends(motion)
            if steps is None or surrounded(number, k, steps):
                status[number] = _LOST
                done.append(number)
                break
    while done:
        for number, k, step in waiting.pop(done.pop(), ()):
            if status[number] != _LOST and surrounded(number, k, (step,)):
                status[number] = _LOST
                done.append(number)


@_equation("EQ-REACH-KEEP-001")
def _mark_safe(
    decisions: Decisions, grid: Grid, status: bytearray, moves: array[int]
) -> None:
    """Mark the largest set of cells from which one move leads back into the set.

    All cells without an answer are candidates at first. One without a move into the set
    is removed, and the cells whose move leads there look for another one.

    References:
        [EQ-REACH-KEEP-001]. No other equation is evaluated.

    """
    candidates = {k for k, v in enumerate(status) if v == _OPEN}
    chosen: dict[int, int] = {}
    users: dict[int, list[tuple[int, int]]] = {}
    removed = []

    @_equation("EQ-REACH-KEEP-001")
    def has_move(number: int, first: int) -> bool:
        """Return whether a move stays in the set, and record the first one.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        for move, touched in decisions.moves(grid.cell(number), grid.level, first):
            if all(status[z] == _SAFE or z in candidates for z in touched):
                chosen[number] = move
                for z in touched:
                    if status[z] != _SAFE:
                        users.setdefault(z, []).append((number, move))
                return True
        return False

    for number in sorted(candidates):
        if not has_move(number, 0):
            candidates.discard(number)
            removed.append(number)
    while removed:
        for number, move in users.pop(removed.pop(), ()):
            if number not in candidates or chosen[number] != move:
                continue
            if not has_move(number, move + 1):
                candidates.discard(number)
                removed.append(number)
    for number in candidates:
        status[number] = _SAFE
        moves[number] = chosen[number]
