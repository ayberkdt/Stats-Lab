"""Nonlinear systems: proofs that a region is never entered, and unknown forces.

References:
    [REF-ZGLICZYNSKI-2002], [REF-ALTHOFF-FREHSE-GIRARD-2021].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.reachability._norms import WeightedNorm
from uncertis.numerics.autodiff.forward import admath
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.verified import (
    Interval,
    VerificationError,
    verified_flow,
)

Rhs = Callable[[Any, Any], Sequence[Any]]
Condition = Callable[[Sequence[Any]], Any]
Box = tuple[Interval, ...]

_SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)


class Verdict(Enum):
    """The answer to the question whether a region is entered.

    ``SAFE``: proved for every initial state.
    ``UNSAFE``: one initial state is proved to enter.
    ``UNDECIDED``: neither.

    References:
        [EQ-REACH-SAFE-001]. No other equation is evaluated.

    """

    SAFE = "safe"
    UNSAFE = "unsafe"
    UNDECIDED = "undecided"


@dataclass(frozen=True)
class SafetyResult:
    """What was proved about a region that must not be entered.

    Args:
        verdict: The answer.
        witness: An initial state that enters the region, if there is one.
        entered: A time at which it is inside.
        parts: Number of parts of the initial set that were examined.
        undecided: Parts of the initial set without an answer.
        tube: Boxes that hold all states from the start to the end, one tuple of pairs
            of a time span and a box for every part that is safe.

    References:
        [EQ-REACH-SAFE-001]. No other equation is evaluated.

    """

    verdict: Verdict
    witness: tuple[float, ...] | None
    entered: float | None
    parts: int
    undecided: tuple[Box, ...]
    tube: tuple[tuple[tuple[float, float, Box], ...], ...] = field(repr=False)


@_equation("EQ-REACH-SAFE-001")
@_equation("EQ-VER-ODE-001")
def verify_safety(
    rhs: Rhs,
    initial: Sequence[tuple[float, float]],
    unsafe: Sequence[Condition],
    duration: float,
    *,
    max_parts: int = 200,
    order: int = 12,
) -> SafetyResult:
    """Prove that no solution enters a region, or find one that does.

    Boxes that contain all solutions are compared with the region. If they touch it, the
    initial set is divided. A solution from the middle of a part, with a proved error,
    shows that a region is really entered.

    Args:
        rhs: ``f(t, x)``, written with operators and ``admath``.
        initial: Limits of every initial state.
        unsafe: Functions of the state. The region consists of the states for which none
            of them is negative.
        duration: Length of the time span.
        max_parts: Largest number of parts of the initial set.
        order: Order of the Taylor polynomials in time.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-REACH-SAFE-001], [EQ-VER-ODE-001]. No other equation is evaluated.

    """
    span = positive_real(duration, "duration")
    limit = integer_at_least(max_parts, "max_parts")
    if not unsafe:
        raise ValueError("unsafe needs at least one condition")
    box = tuple(Interval(low, high) for low, high in initial)
    n = len(box)
    programs = [trace_program(g, n) for g in unsafe]

    @_equation("EQ-REACH-SAFE-001")
    def excluded(region: Sequence[Interval]) -> bool:
        """Return whether a box has no state in the region.

        References:
            [EQ-REACH-SAFE-001]. No other equation is evaluated.

        """
        return any(_value(p, region).hi < 0.0 for p in programs)

    widths = [v.width for v in box]
    open_parts, tubes, undecided = [box], [], []
    count = 0
    while open_parts:
        part = open_parts.pop(0)
        count += 1
        tube = _tube(rhs, part, span, order)
        if tube is not None and all(excluded(region) for _, _, region in tube):
            tubes.append(tube)
            continue
        middle = tuple(v.midpoint for v in part)
        hit = _entered(rhs, middle, span, order, programs)
        if hit is not None:
            return SafetyResult(Verdict.UNSAFE, middle, hit, count, (), tuple(tubes))
        if count + len(open_parts) + 2 > limit or not any(v.width for v in part):
            undecided.append(part)
            continue
        # The side that is widest compared with the whole set is halved.
        side = max(
            range(n), key=lambda k: part[k].width / widths[k] if widths[k] else 0.0
        )
        cut = part[side].midpoint
        for half in (Interval(part[side].lo, cut), Interval(cut, part[side].hi)):
            open_parts.append((*part[:side], half, *part[side + 1 :]))
    verdict = Verdict.UNDECIDED if undecided else Verdict.SAFE
    return SafetyResult(verdict, None, None, count, tuple(undecided), tuple(tubes))


@_equation("EQ-REACH-SAFE-001")
def _tube(
    rhs: Rhs, part: Box, span: float, order: int
) -> tuple[tuple[float, float, Box], ...] | None:
    """Return boxes around all solutions from a part, or ``None`` if they end early.

    References:
        [EQ-REACH-SAFE-001]. No other equation is evaluated.

    """
    # The tolerance is far below what the proof needs: it makes the steps short, and the
    # boxes of short steps are close to the solutions.
    try:
        flow = verified_flow(rhs, part, span, order=order, tolerance=1e-16)
    except VerificationError:
        return None
    return tuple((s.start, s.end, tuple(s.enclosure)) for s in flow.segments)


@_equation("EQ-REACH-SAFE-001")
def _entered(
    rhs: Rhs, state: Sequence[float], span: float, order: int, programs: Sequence[Any]
) -> float | None:
    """Return a time at which one solution is proved to be in the region.

    References:
        [EQ-REACH-SAFE-001]. No other equation is evaluated.

    """

    @_equation("EQ-REACH-SAFE-001")
    def at(time: float) -> tuple[bool, list[float]]:
        """Return whether the solution is proved to be inside, and all conditions.

        References:
            [EQ-REACH-SAFE-001]. No other equation is evaluated.

        """
        box: Sequence[Interval] = [Interval(v) for v in state]
        if time > 0.0:
            box = verified_flow(rhs, state, time, order=order, tolerance=1e-12).state
        found = [_value(p, box) for p in programs]
        return all(v.lo >= 0.0 for v in found), [v.midpoint for v in found]

    try:
        path = verified_flow(rhs, state, span, order=order, tolerance=1e-12)
    except VerificationError:
        return None
    # Times at which the solution may be inside, from short boxes along the path.
    for segment in path.segments:
        if any(_value(p, segment.enclosure).hi < 0.0 for p in programs):
            continue
        length, samples = segment.end - segment.start, []
        for share in _SHARES:
            time = segment.start + share * length
            inside, values = at(time)
            if inside:
                return time
            samples.append(values)
        time = segment.start + _most_promising(samples) * length
        if at(time)[0]:
            return time
    return None


@_equation("EQ-REACH-SAFE-001")
def _most_promising(samples: Sequence[Sequence[float]]) -> float:
    """Return the share of a step at which the smallest condition is largest.

    During a short step the conditions are close to the polynomials through their values
    at a few times.

    References:
        [EQ-REACH-SAFE-001]. No other equation is evaluated.

    """
    best, place = -math.inf, 0.0
    for k in range(101):
        share = 0.01 * k
        weights = [
            math.prod((share - b) / (a - b) for b in _SHARES if b != a) for a in _SHARES
        ]
        lowest = min(
            math.fsum(w * v for w, v in zip(weights, row, strict=True))
            for row in zip(*samples, strict=True)
        )
        if lowest > best:
            best, place = lowest, share
    return place


@_equation("EQ-REACH-SAFE-001")
def _value(program: Any, box: Sequence[Interval]) -> Interval:
    """Return an enclosure of a recorded function on a box.

    References:
        [EQ-REACH-SAFE-001]. No other equation is evaluated.

    """
    value = program.evaluate(box, constant=Interval)[0]
    return value if isinstance(value, Interval) else Interval(value)


@dataclass(frozen=True)
class DisturbedTube:
    """Boxes around all solutions of a system with unknown forces.

    Args:
        segments: Pairs of a time span and a box that holds the states during the span.
        final: A box around all final states.
        deviation: Largest distance that the forces cause at the end, in the norm of the
            calculation.

    References:
        [EQ-REACH-TUBE-001]. No other equation is evaluated.

    """

    segments: tuple[tuple[float, float, Box], ...] = field(repr=False)
    final: Box
    deviation: float


@_equation("EQ-REACH-TUBE-001")
def disturbed_tube(
    rhs: Rhs,
    initial: Sequence[object],
    duration: float,
    forces: Sequence[float],
    *,
    weight: Sequence[Sequence[float]] | None = None,
    order: int = 12,
) -> DisturbedTube:
    """Enclose the solutions of ``x' = f(t, x) + w(t)`` for all forces of given sizes.

    ``w`` may change at any time and in any way, as long as ``|w_i(t)| <= forces[i]``.
    First the solutions without forces are enclosed. The distance ``z`` of a disturbed
    solution obeys ``|z|' <= m |z| + |w|`` in a norm ``(z'P z)^(1/2)``, where ``m``
    bounds how fast two solutions separate.

    Args:
        rhs: ``f(t, x)``, written with operators and ``admath``.
        initial: One number, interval or pair per state.
        duration: Length of the time span.
        forces: Largest size of every force.
        weight: The matrix ``P``; the unit matrix by default. For a stable linear part
            the solution of its Lyapunov equation is a good choice.
        order: Order of the Taylor polynomials in time.

    Raises:
        VerificationError: If the enclosure cannot be continued to the final time.
        ValueError: If an argument is out of range.

    References:
        [EQ-REACH-TUBE-001]. No other equation is evaluated.

    """
    span = positive_real(duration, "duration")
    n = len(initial)
    sizes = [float(v) for v in forces]
    if len(sizes) != n or min(sizes) < 0.0 or not all(map(math.isfinite, sizes)):
        raise ValueError("forces needs one number that is not negative per state")
    norm = WeightedNorm(weight, n)
    program = trace_program(lambda z: tuple(rhs(z[0], z[1:])), n + 1)
    slopes = program.jacobian()
    flow = verified_flow(rhs, initial, span, order=order, tolerance=1e-16)
    push = norm.of_box(sizes)
    reach = 0.0
    segments = []
    for segment in flow.segments:
        step = Interval(segment.end) - segment.start
        # The slopes are needed where the disturbed solutions are, and these follow from
        # the slopes. A guess that contains its own result is right.
        guess = 1.1 * reach + 2.0 * push * step.hi + 1e-300
        for _ in range(30):
            sides = norm.sides(guess)
            wide = [
                Interval(segment.start, segment.end),
                *(
                    v + Interval(-s, s)
                    for v, s in zip(segment.enclosure, sides, strict=True)
                ),
            ]
            flat = slopes.evaluate(wide, constant=Interval)
            matrix = [[flat[i * (n + 1) + 1 + j] for j in range(n)] for i in range(n)]
            rate = norm.growth(matrix)
            after = _grown(rate, step, reach, push)
            inside = max(reach, after)
            if inside <= guess:
                break
            guess = 1.2 * inside
        else:
            raise VerificationError("the forces separate the solutions too fast")
        sides = norm.sides(inside)
        segments.append(
            (
                segment.start,
                segment.end,
                tuple(
                    v + Interval(-s, s)
                    for v, s in zip(segment.enclosure, sides, strict=True)
                ),
            )
        )
        reach = after
    sides = norm.sides(reach)
    final = tuple(v + Interval(-s, s) for v, s in zip(flow.state, sides, strict=True))
    return DisturbedTube(tuple(segments), final, reach)


@_equation("EQ-REACH-TUBE-001")
def _grown(rate: float, step: Interval, start: float, push: float) -> float:
    """Return a bound of the solution of ``r' = m r + w`` after a step.

    References:
        [EQ-REACH-TUBE-001]. No other equation is evaluated.

    """
    turn = Interval(rate) * step
    size = _exponential(turn)
    if abs(turn).lo > 1e-6:
        mean = (size - 1.0) / rate
    else:
        # ``(exp(z) - 1)/z`` lies between ``1 - |z|`` and ``1 + |z|`` for small ``z``.
        room = turn.magnitude
        mean = step * (1.0 + Interval(-room, room))
    return (size * start + mean * push).hi


@_equation("EQ-REACH-TUBE-001")
def _exponential(value: Interval) -> Interval:
    """Return the exponential function of an interval.

    References:
        [EQ-REACH-TUBE-001]. No other equation is evaluated.

    """
    found: Any = admath.exp(value)  # type: ignore[arg-type]
    return found if isinstance(found, Interval) else Interval(found)
