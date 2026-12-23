"""The global minimum of a function on a box, between proved bounds.

A local optimizer returns a point from which no small step leads down. The
branch-and-bound method here bounds the function from below on whole boxes,
discards those that cannot hold the minimum and splits the others
([EQ-VER-OPT-001]). It ends with two numbers: the minimum is not smaller than
``lower``, because every remaining box was bounded, and not larger than
``upper``, because the function was evaluated, with its rounding error, at a
feasible point.

Main entry points:
    ``certify_minimum`` and ``CertifiedMinimum``.

Assumptions:
    The objective and the constraints are differentiable on the box, written
    with operators and :class:`~uncertis.numerics.admath`, and are recorded
    once. Constraints have the form ``g(x) <= 0``. An equality constraint cannot
    be proved at a point with rounding and is not accepted.

Common pitfalls:
    - The work grows quickly with the number of variables; two to five are
      typical. A minimum along a whole curve needs many small boxes.
    - ``converged`` is false when the limit of boxes is reached. The bounds are
      proved also then, they are only further apart.

References:
    [EQ-VER-OPT-001], [REF-MOORE-KEARFOTT-CLOUD-2009],
    [REF-HANSEN-WALSTER-2003].

"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.verified.interval import Interval, _make, as_box
from uncertis.numerics.verified.matrix import (
    IntervalVector,
    VerificationError,
    interval_dot,
)
from uncertis.numerics.verified.roots import (
    IntervalSystem,
    _newton_box,
    enclose_constant,
)

__all__ = ["CertifiedMinimum", "certify_minimum"]


@dataclass(frozen=True, slots=True)
class CertifiedMinimum:
    """Proved bounds of a global minimum.

    Attributes:
        lower: The minimum is at least this number.
        upper: The minimum is at most this number, which bounds the value at
            ``point`` from above.
        point: The best feasible point found.
        candidates: Boxes that hold every global minimizer.
        boxes_examined: Number of boxes taken from the list.
        converged: Whether ``upper - lower`` met the tolerance.

    References:
        [EQ-VER-OPT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """

    lower: float
    upper: float
    point: tuple[float, ...]
    candidates: tuple[IntervalVector, ...]
    boxes_examined: int
    converged: bool


class _Objective:
    """The recorded objective, its derivatives and the constraints.

    References:
        [EQ-VER-OPT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """

    __slots__ = ("constraints", "gradient", "newton", "program", "whole")

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __init__(
        self,
        objective: Callable[[tuple[Any, ...]], Any],
        constraints: Sequence[Callable[[tuple[Any, ...]], Any]],
        whole: IntervalVector,
    ) -> None:
        """Record all functions in one graph.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        n = len(whole)
        joint = trace_program(
            lambda x: [objective(x), *(g(x) for g in constraints)], n
        )
        self.whole = whole
        self.program = Program(joint.graph, n, joint.outputs[:1], True)
        self.gradient = self.program.gradient()
        self.newton = IntervalSystem(self.gradient, n)
        self.constraints = IntervalSystem(
            Program(joint.graph, n, joint.outputs[1:], False), n
        )

    @_equation("EQ-VER-INT-001")
    def value(self, box: Sequence[Interval]) -> Interval:
        """Return an enclosure of the objective on a box.

        References:
            [EQ-VER-INT-001]. The program is run on intervals.

        """
        result = self.program.evaluate(box, constant=enclose_constant)[0]
        return enclose_constant(result)

    @_equation("EQ-VER-OPT-001")
    def upper_bound(self, point: Sequence[float]) -> float:
        """Return a proved upper bound of the minimum from one point.

        Returns:
            The upper end of the value, or infinity when the point is not
            proved feasible.

        References:
            [EQ-VER-OPT-001]. The objective and the constraints are evaluated.

        """
        if any(not w.lo <= p <= w.hi for w, p in zip(self.whole, point, strict=True)):
            return math.inf
        box = [_make(p, p) for p in point]
        try:
            if any(g.hi > 0.0 for g in self.constraints.value(box)):
                return math.inf
            return self.value(box).hi
        except (ValueError, ArithmeticError):
            return math.inf

    @_equation("EQ-VER-OPT-001")
    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def reduce(
        self, box: IntervalVector, best: float
    ) -> list[tuple[float, IntervalVector]]:
        """Return the parts of a box that can hold the minimum, with bounds.

        A box is dropped when a constraint is positive on all of it, when the
        objective is above the best value, or when the objective is monotone
        in a variable whose lower end is not that of the search box. The
        interval Newton method on the gradient shrinks a box in the interior.

        Args:
            box: The box.
            best: The best upper bound of the minimum so far.

        Equation:
            [EQ-VER-OPT-001].

        References:
            [EQ-VER-OPT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

        """
        free = True  # no constraint can be active in the box
        if self.constraints.rows:
            values = self.constraints.value(box)
            if any(g.lo > 0.0 for g in values):
                return []
            free = all(g.hi < 0.0 for g in values)
        slope = [
            enclose_constant(v)
            for v in self.gradient.evaluate(box, constant=enclose_constant)
        ]
        if free:
            entries = list(box)
            for i, (d, w) in enumerate(zip(slope, self.whole, strict=True)):
                if d.lo > 0.0:
                    if box[i].lo > w.lo:
                        return []
                    entries[i] = _make(w.lo, w.lo)
                elif d.hi < 0.0:
                    if box[i].hi < w.hi:
                        return []
                    entries[i] = _make(w.hi, w.hi)
            if tuple(entries) != box:
                box = tuple(entries)
                slope = [
                    enclose_constant(v)
                    for v in self.gradient.evaluate(box, constant=enclose_constant)
                ]
        inner = all(
            w.interior_contains(v) for w, v in zip(self.whole, box, strict=True)
        )
        parts = [box]
        small = all(
            v.width <= 0.1 * w.width for w, v in zip(self.whole, box, strict=True)
        )
        if free and inner and small:
            parts = _newton_box(self.newton, box)[0]
        result = []
        for part in parts:
            centre = [_make(v.midpoint, v.midpoint) for v in part]
            form = self.value(centre) + interval_dot(
                [v - c for v, c in zip(part, centre, strict=True)], slope
            )
            lower = max(form.lo, self.value(part).lo)
            if lower <= best:
                result.append((lower, part))
        return result


@_equation("EQ-VER-OPT-001")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
@_source("REF-HANSEN-WALSTER-2003", where=None, relation="background")
def certify_minimum(
    objective: Callable[[tuple[Any, ...]], Any],
    box: Sequence[object],
    *,
    constraints: Sequence[Callable[[tuple[Any, ...]], Any]] = (),
    tolerance: float = 1e-8,
    max_boxes: int = 100_000,
    starts: Sequence[Sequence[float]] = (),
) -> CertifiedMinimum:
    """Bound the global minimum of a function on a box from both sides.

    Args:
        objective: Scalar function of the variables.
        box: One interval or ``(lo, hi)`` pair per variable.
        constraints: Functions ``g`` with the condition ``g(x) <= 0``.
        tolerance: The method stops when the bounds differ by at most this
            number times ``max(1, |upper|)``.
        max_boxes: Largest number of boxes to examine.
        starts: Points to try first, for example the result of a local
            optimizer. A good one saves work and changes no guarantee.

    Returns:
        The bounds, the best point and the boxes that hold all minimizers.

    Raises:
        VerificationError: If no box is left, which proves that no feasible point
            exists, or if no feasible point was found.
        ValueError: If the box is unbounded.

    Equation:
        [EQ-VER-OPT-001].

    References:
        [EQ-VER-OPT-001], [REF-MOORE-KEARFOTT-CLOUD-2009],
        [REF-HANSEN-WALSTER-2003].

    """
    whole = as_box(box)
    if any(math.isinf(v.lo) or math.isinf(v.hi) for v in whole):
        raise ValueError("the search box must be bounded")
    small = positive_real(tolerance, "tolerance")
    limit = integer_at_least(max_boxes, "max_boxes")
    problem = _Objective(objective, constraints, whole)
    best, point = math.inf, tuple(v.midpoint for v in whole)
    order = itertools.count()
    heap: list[tuple[float, int, IntervalVector]] = [(-math.inf, next(order), whole)]
    done: list[tuple[float, IntervalVector]] = []

    @_equation("EQ-VER-OPT-001")
    def improve(trial: Sequence[float]) -> None:
        """Keep a point with a smaller proved value.

        References:
            [EQ-VER-OPT-001]. The upper bound at the point is evaluated.

        """
        nonlocal best, point
        value = problem.upper_bound(trial)
        if value < best:
            best, point = value, tuple(float(v) for v in trial)

    @_equation("EQ-VER-OPT-001")
    def closed(lower_bound: float) -> bool:
        """Tell whether the two bounds meet the tolerance.

        References:
            [EQ-VER-OPT-001]. The gap is evaluated.

        """
        return best < math.inf and best - lower_bound <= small * max(1.0, abs(best))

    for start in starts:
        improve(start)
    examined = 0
    lower = -math.inf
    sides = [v.width or 1.0 for v in whole]
    while heap:
        bound, _, current = heap[0]
        lower = min([bound, *(b for b, _ in done)])
        if closed(lower) or examined >= limit:
            break
        heapq.heappop(heap)
        if bound > best:
            continue
        examined += 1
        middle = [v.midpoint for v in current]
        improve(middle)
        if examined <= 50 or examined % 20 == 0:
            improve(problem.newton.refine(middle, 20))
        k = max(range(len(current)), key=lambda i: current[i].width / sides[i])
        if current[k].midpoint in (current[k].lo, current[k].hi):
            done.append((bound, current))
            continue
        for half in current[k].bisect():
            child = (*current[:k], half, *current[k + 1 :])
            try:
                parts = problem.reduce(child, best)
            except (ValueError, ArithmeticError):
                parts = [(bound, child)]
            for value, part in parts:
                heapq.heappush(heap, (max(value, bound), next(order), part))
    remaining = [(b, c) for b, _, c in heap if b <= best]
    remaining += [(b, c) for b, c in done if b <= best]
    if not remaining and math.isinf(best):
        raise VerificationError("the constraints exclude every point of the box")
    if math.isinf(best):
        raise VerificationError("no feasible point was found")
    lower = min((b for b, _ in remaining), default=best)
    return CertifiedMinimum(
        lower=min(lower, best),
        upper=best,
        point=point,
        candidates=tuple(c for _, c in sorted(remaining, key=lambda r: r[0])),
        boxes_examined=examined,
        converged=closed(lower),
    )
