"""A controller that chooses one of a few inputs and holds it for some time.

Two questions are asked about every cell of a grid. Which inputs keep the rules, and
where do they lead, whatever the unknown forces do? And where can the state be after
some time if the inputs are used in any way at all, while the forces push in one
direction? The first gives what is safe, the second what is lost.

References:
    [EQ-REACH-CELL-001], [EQ-REACH-CELL-002].

"""

from __future__ import annotations

import itertools
import math
import operator
import statistics
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.reachability._cells import (
    Additions,
    Cell,
    Condition,
    Field,
    Grid,
    HeldFlow,
    Motion,
    Pair,
    Rules,
    Sides,
)
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.verified import compiled_enclosure

System = Callable[[Sequence[Any], Any], Sequence[Any]]
Enclosure = Callable[[Sides], list[Pair]]

_MOST_CELLS: Final = 1 << 26
_MOST_STEPS: Final = 8


@dataclass(frozen=True)
class HeldInput:
    """An input and the time for which it is held.

    Args:
        value: The input, as it was given.
        duration: Length of time.

    References:
        [EQ-REACH-KEEP-001]. No equation is evaluated.

    """

    value: Any
    duration: float


class Decisions:
    """What the inputs of a system can do from every cell of a grid.

    References:
        [EQ-REACH-CELL-001], [EQ-REACH-CELL-002].

    """

    @_equation("EQ-REACH-CELL-002")
    def __init__(
        self,
        system: System,
        limits: Sequence[tuple[float, float]],
        inputs: Sequence[Any],
        period: float,
        *,
        forces: Sequence[float] | None,
        keep_out: Sequence[Condition],
        wraps: Sequence[int],
        cells: int,
        holds: Sequence[int],
    ) -> None:
        """Check the arguments and prepare the flow of every input.

        Raises:
            ValueError: If an argument is out of range.

        References:
            [EQ-REACH-CELL-002]. Forces and mixtures of inputs are the additions.

        """
        box = tuple((float(a), float(b)) for a, b in limits)
        n = len(box)
        if not box or not all(math.isfinite(b - a) and a < b for a, b in box):
            raise ValueError(
                "limits needs a finite interval of positive width per state"
            )
        level = integer_at_least(cells, "cells").bit_length() - 1
        if cells != 1 << level or level < 3:
            raise ValueError("cells must be a power of two and at least 8")
        if level * n > _MOST_CELLS.bit_length() - 1:
            raise ValueError("the grid would have too many cells")
        if not set(wraps) <= set(range(n)):
            raise ValueError("wraps needs numbers of states")
        self.grid = Grid(box, level, frozenset(wraps))
        if max(self.grid.guards) > 1e-3:
            raise ValueError("the limits are too narrow for their distance from zero")
        self.inputs = tuple(inputs)
        if not self.inputs:
            raise ValueError("inputs needs at least one value")
        finite_entries(self.inputs, "inputs")
        self.holds = tuple(sorted({integer_at_least(h, "holds") for h in holds}))
        if not self.holds:
            raise ValueError("holds needs at least one number")
        self.period = positive_real(period, "period")
        sizes = [0.0] * n if forces is None else [float(v) for v in forces]
        if len(sizes) != n or not all(0.0 <= v < math.inf for v in sizes):
            raise ValueError("forces needs one number that is not negative per state")
        _check_values(system, self.inputs, keep_out, box)
        self.rules = Rules(self.grid, keep_out)
        self.per_period = _steps_per_period(system, self.inputs, self.grid, self.period)
        fields = [_with_input(system, u) for u in self.inputs]

        self.flows = tuple(
            self._flow(f, _Forces(f, sizes) if any(sizes) else None) for f in fields
        )
        if len(fields) == 1 and not any(sizes):
            self.worst = self.flows
            return
        corners = itertools.product(*((-v, v) if v else (0.0,) for v in sizes))
        if len(fields) == 1:
            self.worst = tuple(self._flow(_pushed(fields[0], c), None) for c in corners)
            return
        rates = [compiled_enclosure(trace_program(f, n)).bounds for f in fields]
        middle, distances = _average(fields), []
        found = _slopes_in_input(system, self.inputs, n)
        if found is not None:
            middle, by_slopes = found
            distances.append(by_slopes)
        distances.append(_differences(fields, middle, n))
        self.worst = tuple(
            self._flow(_pushed(middle, c), _Mixture(rates, distances, c))
            for c in corners
        )

    @_equation("EQ-REACH-CELL-001")
    def _flow(self, field: Field, additions: Additions | None) -> HeldFlow:
        """Return the flow of one field.

        References:
            [EQ-REACH-CELL-001]. No equation is evaluated.

        """
        return HeldFlow(
            field,
            self.grid,
            self.rules,
            self.period / self.per_period,
            max(self.holds) * self.per_period,
            additions,
        )

    @_equation("EQ-REACH-TIME-001")
    def elapsed(self, step: int) -> float:
        """Return the time from the start to the end of a step.

        References:
            [EQ-REACH-TIME-001]. No other equation is evaluated.

        """
        return (step + 1) * self.period / self.per_period

    @_equation("EQ-REACH-KEEP-001")
    def kept(self, motion: Motion) -> Iterator[tuple[int, int]]:
        """Yield all holds during which the rules are proved to be kept.

        Yields:
            The position of the hold and the number of its last step.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        step = 0
        for number, hold in enumerate(self.holds):
            last = hold * self.per_period
            if last > motion.steps:
                return
            while step < last:
                if not motion.spread.clear[step] and not self.rules.hold(
                    motion.during(step)
                ):
                    return
                step += 1
            yield number, last - 1

    @_equation("EQ-REACH-KEEP-001")
    def moves(
        self, cell: Cell, level: int, first: int = 0
    ) -> Iterator[tuple[int, Sequence[int]]]:
        """Yield the moves that keep the rules from every state of a cell.

        Args:
            cell: The cell.
            level: Level of the grid.
            first: Number of the first move to try.

        Yields:
            The number of the move and the numbers of all cells it may lead to.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        grid = replace(self.grid, level=level)
        many = len(self.holds)
        for j in range(first // many, len(self.flows)):
            motion = self.flows[j].motion(cell, level)
            if motion is None:
                continue
            for number, step in self.kept(motion):
                if j * many + number >= first:
                    yield j * many + number, motion.touched(step, grid)

    @_equation("EQ-REACH-KEEP-001")
    def move(self, number: int) -> HeldInput:
        """Return the input and the duration of a move.

        References:
            [EQ-REACH-KEEP-001]. No equation is evaluated.

        """
        j, hold = divmod(number, len(self.holds))
        return HeldInput(self.inputs[j], self.holds[hold] * self.period)

    @_equation("EQ-REACH-KEEP-001")
    def ends(self, motion: Motion) -> list[int] | None:
        """Return the last steps of all holds, or ``None`` if no state survives them.

        References:
            [EQ-REACH-KEEP-001]. No other equation is evaluated.

        """
        if self.rules.fail(motion.start):
            return None
        found = []
        last = {h * self.per_period - 1 for h in self.holds}
        for step in range(motion.steps):
            if not motion.spread.clear[step] and self.rules.fail(motion.end(step)):
                return None
            if step in last:
                found.append(step)
        return found


class _Forces:
    """Unknown forces of given sizes.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """

    @_equation("EQ-REACH-CELL-002")
    def __init__(self, field: Field, sizes: Sequence[float]) -> None:
        """Record the field and the sizes.

        References:
            [EQ-REACH-CELL-002]. No equation is evaluated.

        """
        self._rates = compiled_enclosure(trace_program(field, len(sizes))).bounds
        self._sizes = list(sizes)

    @_equation("EQ-REACH-CELL-002")
    def sizes(self, box: Sides) -> list[float]:
        """Return the largest size of every force; it is the same for all states.

        References:
            [EQ-REACH-CELL-002]. No other equation is evaluated.

        """
        del box
        return self._sizes

    @_equation("EQ-REACH-CELL-002")
    def rates(self, box: Sides) -> list[Pair]:
        """Return bounds of the rates of change with the forces.

        References:
            [EQ-REACH-CELL-002]. No other equation is evaluated.

        """
        return [
            (math.nextafter(a - w, -math.inf), math.nextafter(b + w, math.inf))
            if w
            else (a, b)
            for (a, b), w in zip(self._rates(box), self._sizes, strict=True)
        ]


class _Mixture:
    """Any mixture of the inputs, seen from a field between them.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """

    @_equation("EQ-REACH-CELL-002")
    def __init__(
        self,
        rates: Sequence[Enclosure],
        distances: Sequence[Callable[[Sides], list[float]]],
        force: Sequence[float],
    ) -> None:
        """Take the fields, bounds of their distance from the middle one and a force.

        References:
            [EQ-REACH-CELL-002]. No equation is evaluated.

        """
        self._rates = rates
        self._force = force
        self._distances = distances

    @_equation("EQ-REACH-CELL-002")
    def sizes(self, box: Sides) -> list[float]:
        """Return the largest distance from the middle field for every rate of change.

        References:
            [EQ-REACH-CELL-002]. The smallest of all bounds is taken.

        """
        return [
            min(found) for found in zip(*(d(box) for d in self._distances), strict=True)
        ]

    @_equation("EQ-REACH-CELL-002")
    def rates(self, box: Sides) -> list[Pair]:
        """Return bounds of the rates of change for all mixtures.

        References:
            [EQ-REACH-CELL-002]. A mixture lies between the smallest and largest rate.

        """
        found = []
        for sides, w in zip(
            zip(*(rates(box) for rates in self._rates), strict=True),
            self._force,
            strict=True,
        ):
            low, high = min(a for a, _ in sides), max(b for _, b in sides)
            found.append(
                (math.nextafter(low + w, -math.inf), math.nextafter(high + w, math.inf))
                if w
                else (low, high)
            )
        return found


@_equation("EQ-REACH-CELL-002")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _slopes_in_input(
    system: System, inputs: Sequence[Any], n: int
) -> tuple[Field, Callable[[Sides], list[float]]] | None:
    """Return the field of the middle input and the distance of all others from it.

    ``None`` if the inputs are no numbers or the system asks for their values.

    References:
        [EQ-REACH-CELL-002], [REF-MOORE-KEARFOTT-CLOUD-2009]. The distance is a slope in
        the input times the way from the middle one, so parts without the input cancel.

    """
    try:
        single = not isinstance(inputs[0], Sequence)
        rows = [[float(u)] if single else [float(v) for v in u] for u in inputs]
        m = len(rows[0])
        middle = [0.5 * (min(c) + max(c)) for c in zip(*rows, strict=True)]
        slopes = compiled_enclosure(
            trace_program(
                lambda z: tuple(system(z[:n], z[n] if single else tuple(z[n:]))), n + m
            ).jacobian()
        ).bounds
    except (TypeError, ValueError, ArithmeticError):
        return None
    span = tuple((min(c), max(c)) for c in zip(*rows, strict=True))
    # The second term covers inputs that are no floats, such as fractions.
    ways = [
        [
            abs(v - w) * (1.0 + 1e-12) + 1e-15 * abs(v)
            for v, w in zip(row, middle, strict=True)
        ]
        for row in rows
    ]

    @_equation("EQ-REACH-CELL-002")
    def distance(box: Sides) -> list[float]:
        """Return the largest distance for every rate of change.

        References:
            [EQ-REACH-CELL-002]. No other equation is evaluated.

        """
        found = slopes((*box, *span))
        steep = [
            [max(map(abs, found[i * (n + m) + n + k])) for k in range(m)]
            for i in range(n)
        ]
        return [
            (1.0 + 1e-12) * max(sum(map(operator.mul, row, way)) for way in ways)
            for row in steep
        ]

    return _with_input(system, middle[0] if single else tuple(middle)), distance


@_equation("EQ-REACH-CELL-002")
def _average(fields: Sequence[Field]) -> Field:
    """Return the average of some fields.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """
    weight = 1.0 / len(fields)

    @_equation("EQ-REACH-CELL-002")
    def middle(x: Sequence[Any]) -> tuple[Any, ...]:
        """Return the average at a state.

        References:
            [EQ-REACH-CELL-002]. No other equation is evaluated.

        """
        first, *others = [f(x) for f in fields]
        total = list(first)
        for row in others:
            total = [a + b for a, b in zip(total, row, strict=True)]
        return tuple(weight * v for v in total)

    return middle


@_equation("EQ-REACH-CELL-002")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _differences(
    fields: Sequence[Field], middle: Field, n: int
) -> Callable[[Sides], list[float]]:
    """Return a function for the distance of some fields from the middle one.

    References:
        [EQ-REACH-CELL-002], [REF-MOORE-KEARFOTT-CLOUD-2009]. The differences are
        enclosed by their values in the middle of a box and their slopes.

    """
    parts = []
    for field in fields:
        program = trace_program(_difference(field, middle), n)
        parts.append(
            (
                compiled_enclosure(program).bounds,
                compiled_enclosure(program.jacobian()).bounds,
            )
        )

    @_equation("EQ-REACH-CELL-002")
    def distance(box: Sides) -> list[float]:
        """Return the largest distance for every rate of change.

        References:
            [EQ-REACH-CELL-002]. No other equation is evaluated.

        """
        center = [0.5 * (a + b) for a, b in box]
        point = tuple((c, c) for c in center)
        half = [
            (1.0 + 1e-12) * max(b - c, c - a)
            for (a, b), c in zip(box, center, strict=True)
        ]
        largest = [0.0] * n
        for values, slopes in parts:
            rows = slopes(box)
            for i, ((low, high), (a, b)) in enumerate(
                zip(values(point), values(box), strict=True)
            ):
                turn = sum(max(map(abs, rows[i * n + j])) * half[j] for j in range(n))
                size = min(
                    max(abs(a), abs(b)),
                    (max(abs(low), abs(high)) + turn) * (1.0 + 1e-12),
                )
                largest[i] = max(largest[i], size)
        return largest

    return distance


@_equation("EQ-REACH-CELL-002")
def _with_input(system: System, value: Any) -> Field:
    """Return the field of a system for one input.

    References:
        [EQ-REACH-CELL-002]. No equation is evaluated.

    """
    return lambda x: tuple(system(x, value))


@_equation("EQ-REACH-CELL-002")
def _pushed(field: Field, force: Sequence[float]) -> Field:
    """Return a field with a constant force.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """
    if not any(force):
        return field
    return lambda x: tuple(
        v + w if w else v for v, w in zip(field(x), force, strict=True)
    )


@_equation("EQ-REACH-CELL-002")
def _difference(first: Field, second: Field) -> Field:
    """Return the difference of two fields.

    References:
        [EQ-REACH-CELL-002]. No other equation is evaluated.

    """
    return lambda x: tuple(a - b for a, b in zip(first(x), second(x), strict=True))


@_equation("EQ-REACH-CELL-001")
def _check_values(
    system: System, inputs: Sequence[Any], keep_out: Sequence[Condition], box: Sides
) -> None:
    """Refuse a system or a condition that has no value anywhere in the limits.

    A cell stays undecided if the motion from it cannot be enclosed. After a mistake in
    the system this would happen to all cells, and the answer would be true and useless.

    Raises:
        ValueError: If the number of rates is wrong, or if no value at a few points
            within the limits is a number.

    References:
        [EQ-REACH-CELL-001]. No other equation is evaluated.

    """
    shares = (0.5, 0.28, 0.71)
    places = [
        tuple(a + r * (b - a) for r, (a, b) in zip(chosen, box, strict=True))
        for chosen in itertools.product(shares, repeat=len(box))
    ]
    for value in inputs:
        if not any(
            all(map(math.isfinite, found))
            for found in _values_at(_with_input(system, value), places, len(box))
        ):
            raise ValueError(
                f"the system has no finite rates of change for the input {value!r}"
            )
    for condition in keep_out:
        found = _values_at(_alone(condition), places, 1)
        if all(math.isnan(v) for (v,) in found):
            raise ValueError("a condition of keep_out has no value within the limits")


@_equation("EQ-REACH-CELL-001")
def _alone(condition: Condition) -> Field:
    """Return a condition as a field with one entry.

    References:
        [EQ-REACH-CELL-001]. No equation is evaluated.

    """
    return lambda x: (condition(x),)


@_equation("EQ-REACH-CELL-001")
def _values_at(
    field: Field, places: Sequence[Sequence[float]], count: int
) -> Iterator[list[float]]:
    """Yield the values of a field at the points where it can be evaluated.

    Raises:
        ValueError: If the number of values is wrong.

    References:
        [EQ-REACH-CELL-001]. No equation is evaluated.

    """
    for place in places:
        try:
            values = [float(v) for v in field(place)]
        except (ValueError, ArithmeticError):
            continue
        if len(values) != count:
            raise ValueError(f"the system must return {count} rates of change")
        yield values


@_equation("EQ-REACH-CELL-001")
def _steps_per_period(
    system: System, inputs: Sequence[Any], grid: Grid, period: float
) -> int:
    """Return a number of steps for which most paths are nearly straight.

    The number changes the width of the boxes and not their truth.

    References:
        [EQ-REACH-CELL-001]. The bend ``h^2 |x''| / 8`` is compared with a cell.

    """
    n = len(grid.limits)
    needed = [1.0]
    parts = [
        [(a + 0.25 * k * (b - a), a + 0.25 * (k + 1) * (b - a)) for k in range(4)]
        for a, b in grid.limits
    ]
    for value in inputs:
        program = trace_program(_with_input(system, value), n)
        rates = compiled_enclosure(program).bounds
        slopes = compiled_enclosure(program.jacobian()).bounds
        for box in itertools.product(*parts):
            try:
                speed = [max(map(abs, v)) for v in rates(box)]
                rows = [max(map(abs, v)) for v in slopes(box)]
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            turns = (
                math.fsum(rows[i * n + j] * speed[j] for j in range(n))
                for i in range(n)
            )
            needed.append(
                max(0.5 * t / w for t, w in zip(turns, grid.widths, strict=True))
            )
    typical = period**2 * statistics.median(needed)
    return max(1, min(_MOST_STEPS, math.ceil(math.sqrt(typical))))
