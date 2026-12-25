"""The largest output of a linear system under forces of bounded size.

An output at a given time is linear in everything that is unknown. The adjoint system
tells how much a force counts that acts some time before, and the worst force always
pushes with its full size in the direction of this number. So the largest value is an
integral, and no search over forces is needed.

References:
    [REF-BLANCHINI-1999], [REF-LE-GUERNIC-GIRARD-2010].

"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.reachability._norms import WeightedNorm
from uncertis.numerics.linalg import balance, eigen_nonsymmetric
from uncertis.numerics.matrix_equations import lyapunov_factor
from uncertis.numerics.sets import ConvexSet
from uncertis.numerics.verified import Interval

Rows = Sequence[Sequence[float]]
Vector = Sequence[float]

_UNIT = 2.0**-53
_REACH = 3.0


@dataclass(frozen=True)
class WorstCaseOutput:
    """The largest value of an output, with a proof.

    Args:
        times: The ends of the time steps. The last one is infinite for a time span
            without end.
        largest: Bounds of the largest value at these times.
        peak: A bound of the output during the whole time span.
        rounding: How much the errors of the calculation add to the bounds at most. The
            support function of the initial set can add a little more.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """

    times: tuple[float, ...]
    largest: tuple[float, ...]
    peak: float
    rounding: float
    _steps: tuple[_Step, ...] = field(repr=False)
    _sizes: tuple[float, ...] = field(repr=False)

    @_equation("EQ-REACH-WORST-001")
    def forces(self, before_end: float) -> tuple[float, ...]:
        """Return the forces that cause the largest final value.

        Args:
            before_end: The time that is left until the end.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        last = self._steps[-1]
        if not 0.0 <= before_end <= last.start + last.length * (1.0 + 1e-12):
            raise ValueError("the time lies outside of the time span")
        step = max(
            (s for s in self._steps if s.start <= before_end), key=lambda s: s.start
        )
        share = min((before_end - step.start) / step.length, 1.0)
        return tuple(
            math.copysign(size, _value(pull, share))
            for size, pull in zip(self._sizes, step.pulls, strict=True)
        )


@_equation("EQ-REACH-WORST-001")
@_source("REF-LE-GUERNIC-GIRARD-2010", where=None, relation="background")
def worst_case_output(
    matrix: Rows,
    effect: Rows,
    output: Vector,
    sizes: Vector,
    duration: float,
    *,
    initial: ConvexSet | None = None,
    constant: Vector | None = None,
    tolerance: float = 1e-4,
    max_steps: int = 20_000,
) -> WorstCaseOutput:
    """Return the largest value of ``c'x`` for ``x' = A x + B w + d``.

    ``w`` may change at any time and in any way, as long as ``|w_i(t)| <= sizes[i]``.
    The bound is reached: ``forces`` returns the worst ones. For the smallest value use
    ``-c``.

    Args:
        matrix: The matrix ``A``.
        effect: The matrix ``B``, one row per state.
        output: The vector ``c``.
        sizes: Largest size of every force.
        duration: Length of the time span; ``math.inf`` for a stable system. Without
            ``initial`` and ``constant``, and for sizes of one, the result is then the
            largest ratio between the peaks of the output and of the forces.
        initial: The set of initial states; the origin by default.
        constant: The vector ``d``; zero by default.
        tolerance: How much the bound of the peak may exceed the largest value that was
            found, relative to its size. It also ends a time span without end.
        max_steps: Largest number of time steps.

    Raises:
        ValueError: If a shape does not fit, or the time span has no end and the system
            is not proved to be stable.
        ArithmeticError: If more time steps are needed.

    References:
        [EQ-REACH-WORST-001], [REF-LE-GUERNIC-GIRARD-2010]. No other equation is
        evaluated.

    """
    a = tuple(tuple(map(float, row)) for row in matrix)
    n, limits = len(a), tuple(map(float, sizes))
    b = tuple(tuple(map(float, row)) for row in effect)
    c = [float(v) for v in output]
    d = [0.0] * n if constant is None else [float(v) for v in constant]
    if (
        any(len(row) != n for row in a)
        or len(b) != n
        or any(len(row) != len(limits) for row in b)
        or not len(c) == len(d) == n
        or (initial is not None and initial.dimension != n)
    ):
        raise ValueError("the shapes of the system do not fit")
    finite_entries((*a, *b, c, d), "the system")
    if not all(math.isfinite(v) and v >= 0.0 for v in limits):
        raise ValueError("sizes must be finite and not negative")
    positive_real(tolerance, "tolerance")
    forever = duration == math.inf
    span = duration if forever else positive_real(duration, "duration")
    system = _Adjoint(a, b, d, limits, initial, span)
    if forever and not system.rate < 0.0:
        raise ValueError("a time span without end needs a system that is proved stable")
    state = _State(system.scaled(c), 0.0, 0.0, 0.0, 0.0, 0.0)
    times, largest, steps, rest = [0.0], [system.bound(state)], [], (0.0, 0.0)
    for _ in range(integer_at_least(max_steps, "max_steps")):
        step, state = system.advance(state, span - state.time)
        steps.append(step)
        times.append(state.time)
        largest.append(system.bound(state))
        if state.time >= span:
            break
        if forever:
            rest = system.rest(state)
            if sum(rest) <= tolerance * (state.gathered + abs(state.drifted)):
                break
    else:
        raise ArithmeticError("the time span needs more steps")
    rounding = 2.0 * max(state.blur, max(system.miss(s) for s in steps))
    peak = max(largest)
    if initial is not None or constant is not None:
        peak = _peak(system, steps, tolerance)
    if forever:
        final = state.gathered + state.drifted + state.blur + rest[0]
        times.append(math.inf)
        largest.append(final * (1.0 + 4.0 * _UNIT) if final > 0.0 else final)
        peak, rounding = max(peak, final + rest[1]), rounding + sum(rest)
    return WorstCaseOutput(
        tuple(times), tuple(largest), peak, rounding, tuple(steps), limits
    )


@dataclass(frozen=True)
class _State:
    """The adjoint state at some time before the end, and what was summed up so far.

    Args:
        weights: The adjoint state ``p`` in the units of the balanced system.
        error: A bound of its error in the norm of the system.
        time: The time before the end.
        gathered: The integral of the effect of the worst forces.
        drifted: The effect of the constant part.
        blur: A bound of the error of both sums.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """

    weights: Vector
    error: float
    time: float
    gathered: float
    drifted: float
    blur: float


@dataclass(frozen=True)
class _Step:
    """The adjoint state during a time step as a polynomial in the share of the step.

    Args:
        start: The time before the end at which the step begins.
        length: Its length.
        terms: The coefficients of ``p``, one vector per power.
        pulls: The coefficients of ``b_i'p`` for every force.
        push: The coefficients of ``d'p``.
        before: The state at the beginning.
        far: Bounds of the errors of the entries of ``p`` during the step.
        near: A bound of the errors of both sums during the step.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """

    start: float
    length: float
    terms: tuple[Vector, ...]
    pulls: tuple[Vector, ...]
    push: Vector
    before: _State
    far: Vector
    near: float


class _Adjoint:
    """The system ``p' = A'p`` in balanced units, with a norm in which errors are known.

    An error of ``p`` is a solution of the same system, so it grows no faster than the
    logarithmic norm of ``A'`` allows. The norm comes from a Lyapunov equation, in which
    a stable system shrinks every error.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """

    @_equation("EQ-REACH-WORST-001")
    def __init__(
        self,
        a: Sequence[Vector],
        b: Sequence[Vector],
        d: Vector,
        sizes: Vector,
        initial: ConvexSet | None,
        span: float,
    ) -> None:
        """Balance the system and find the norm.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        n = len(a)
        balanced, self.units = balance(a)
        self.matrix = tuple(zip(*balanced, strict=True))
        self.columns = [
            [row[i] / u for row, u in zip(b, self.units, strict=True)]
            for i in range(len(sizes))
        ]
        self.constant = [v / u for v, u in zip(d, self.units, strict=True)]
        self.sizes, self.initial = sizes, initial
        self.size = max(math.fsum(map(abs, row)) for row in self.matrix)
        self.size *= 1.0 + 4.0 * _UNIT
        top = max(v.real for v in eigen_nonsymmetric(balanced)[0])
        shift = 0.5 * top if top < 0.0 else top + 1e-3 * self.size + 1.0 / span
        if shift == 0.0:
            shift = 1.0
        moved = [
            [v - shift * (i == j) for j, v in enumerate(row)]
            for i, row in enumerate(balanced)
        ]
        unit = [[float(i == j) for j in range(n)] for i in range(n)]
        factor = lyapunov_factor(moved, unit)
        self.norm = WeightedNorm(
            [
                [math.fsum(x * y for x, y in zip(p, q, strict=True)) for q in factor]
                for p in factor
            ],
            n,
        )
        self.rate = self.norm.growth([[Interval(v) for v in r] for r in self.matrix])
        self.reach = self.norm.sides(1.0)
        hull = [0.0] * n
        if initial is not None:
            hull = [v.magnitude for v in initial.interval_hull()]
        # The largest entries of the initial states, in balanced units.
        self.hull = [v / u for v, u in zip(hull, self.units, strict=True)]

    @_equation("EQ-REACH-WORST-001")
    def scaled(self, output: Vector) -> list[float]:
        """Return the adjoint state for an output at the end.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        return [v * u for v, u in zip(output, self.units, strict=True)]

    @_equation("EQ-REACH-WORST-001")
    def support(self, weights: Vector) -> float:
        """Return the support function of the initial set for an adjoint state.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        if self.initial is None:
            return 0.0
        return self.initial.support(
            [v / u for v, u in zip(weights, self.units, strict=True)]
        )

    @_equation("EQ-REACH-WORST-001")
    def bound(self, state: _State) -> float:
        """Return a bound of the largest value for a time span that ends here.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        sides = [state.error * v for v in self.reach]
        parts = [
            self.support(state.weights),
            state.gathered,
            state.drifted,
            state.blur,
            *(s * h for s, h in zip(sides, self.hull, strict=True)),
        ]
        return _above(parts)

    @_equation("EQ-REACH-WORST-001")
    def miss(self, step: _Step) -> float:
        """Return how much the errors during a step can change a bound.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        pairs = zip(step.far, self.hull, strict=True)
        return step.near + math.fsum(s * h for s, h in pairs)

    @_equation("EQ-REACH-WORST-001")
    def rest(self, state: _State) -> tuple[float, float]:
        """Return what all later times add at most: to both sums, and by the start.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        size = self.norm.of_box([abs(v) for v in state.weights]) + state.error
        entries = [size * v for v in self.reach]
        rate = 0.0
        for limit, column in zip(self.sizes, self.columns, strict=True):
            rate += limit * _pairs(entries, column)
        rate += _pairs(entries, self.constant)
        room = 1.0 + 1e-12
        return rate / -self.rate * room, _pairs(entries, self.hull) * room

    @_equation("EQ-REACH-WORST-001")
    def advance(self, state: _State, left: float) -> tuple[_Step, _State]:
        """Return the next time step and the state after it.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        # Steps whose length is a power of two give sums without rounding errors.
        whole = math.frexp(_REACH / self.size)[1] - 1 if self.size else 0
        length = min(math.ldexp(1.0, whole), left)
        terms, blur = self._series(state.weights, length)
        grown = state.error * math.exp(max(self.rate, 0.0) * length) * (1.0 + 1e-12)
        far = [(grown * v + blur) * (1.0 + 4.0 * _UNIT) for v in self.reach]
        far = [max(v, blur) for v in far]
        pulls, near = [], 0.0
        gathered, drifted = [state.gathered], [state.drifted]
        for limit, column in zip(self.sizes, self.columns, strict=True):
            pull, miss = _projected(terms, column)
            value, unsure = _swept(pull, 1.0)
            pulls.append(pull)
            gathered.append(limit * length * value)
            near += limit * length * (unsure + miss + _pairs(far, column))
        push, miss = _projected(terms, self.constant)
        drifted += [length * v / (j + 1.0) for j, v in enumerate(push)]
        near += length * (miss + _pairs(far, self.constant))
        total = math.fsum(gathered)
        near += 8.0 * _UNIT * (total + math.fsum(map(abs, drifted)))
        near = (state.blur + near) * (1.0 + 1e-12)
        step = _Step(
            state.time, length, tuple(terms), tuple(pulls), push, state, far, near
        )
        end = [math.fsum(v) for v in zip(*terms, strict=True)]
        local = blur + _UNIT * max(map(abs, end))
        error = state.error * math.exp(self.rate * length)
        error = (error + self.norm.of_box([local] * len(end))) * (1.0 + 1e-12)
        time = state.time + length
        return step, _State(end, error, time, total, math.fsum(drifted), near)

    @_equation("EQ-REACH-WORST-001")
    def _series(self, start: Vector, length: float) -> tuple[list[Vector], float]:
        """Return the Taylor coefficients of a step and a bound of all their errors.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        terms, reach = [start], length * self.size
        top = max(map(abs, start))
        blur = total = 0.0
        for j in range(1, 200):
            last = terms[-1]
            size = max(map(abs, last))
            terms.append(
                [
                    math.fsum(m * v for m, v in zip(row, last, strict=True))
                    * length
                    / j
                    for row in self.matrix
                ]
            )
            blur = reach / j * (blur + 4.0 * _UNIT * size) * (1.0 + 1e-12)
            total += blur
            size = max(map(abs, terms[-1]))
            if j > 2.0 * reach and size <= 1e-18 * top:
                break
        ratio = reach / (len(terms) + 1.0)
        rest = (size + blur) * ratio / (1.0 - ratio)
        return terms, (total + rest) * (1.0 + 1e-12) + 1e-300


@_equation("EQ-REACH-WORST-001")
def _projected(terms: Sequence[Vector], column: Vector) -> tuple[list[float], float]:
    """Return the polynomial ``b'p`` and a bound of its rounding errors.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    found, miss = [], 0.0
    for term in terms:
        products = [v * w for v, w in zip(term, column, strict=True)]
        found.append(math.fsum(products))
        miss += 4.0 * _UNIT * math.fsum(map(abs, products))
    return found, miss


@_equation("EQ-REACH-WORST-001")
def _pairs(sizes: Vector, column: Vector) -> float:
    """Return ``sum_i s_i |b_i|``.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    return math.fsum(s * abs(v) for s, v in zip(sizes, column, strict=True))


@_equation("EQ-REACH-WORST-001")
def _above(parts: Sequence[float]) -> float:
    """Return an upper bound of a sum.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    return math.fsum((*parts, 8.0 * _UNIT * math.fsum(map(abs, parts))))


@_equation("EQ-REACH-WORST-001")
def _value(coefficients: Vector, at: float) -> float:
    """Return the value of a polynomial.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    total = 0.0
    for v in reversed(coefficients):
        total = total * at + v
    return total


@_equation("EQ-REACH-WORST-001")
def _shifted(coefficients: Vector, middle: float, half: float) -> list[float]:
    """Return the coefficients of ``q(middle + half s)``.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    c = list(coefficients)
    size = 1.0
    for j in range(len(c)):
        for k in range(len(c) - 2, j - 1, -1):
            c[k] += middle * c[k + 1]
        c[j] *= size
        size *= half
    return c


@_equation("EQ-REACH-WORST-001")
def _swept(coefficients: Vector, end: float) -> tuple[float, float]:
    """Return the integral of ``|q|`` from zero to a point and a bound of its error.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    parts, unsure = [], 0.0
    stack = [(0.0, end)]
    while stack:
        low, high = stack.pop()
        half = 0.5 * (high - low)
        local = _shifted(coefficients, low + half, half)
        others = math.fsum(map(abs, local[1:]))
        if abs(local[0]) >= others:
            # The sign does not change, and odd powers cancel.
            even = [v / (j + 1.0) for j, v in enumerate(local) if j % 2 == 0]
            parts.append(2.0 * half * abs(math.fsum(even)))
        elif half < 1e-8:
            wide = half * (abs(local[0]) + others)
            parts.append(wide)
            unsure += wide
        else:
            stack += [(low, low + half), (low + half, high)]
    size = math.fsum(map(abs, coefficients))
    return math.fsum(parts), unsure + 8.0 * _UNIT * len(coefficients) * size * end


@_equation("EQ-REACH-WORST-001")
def _peak(system: _Adjoint, steps: Sequence[_Step], tolerance: float) -> float:
    """Return a bound of the largest value at all times.

    Parts of the time span are divided until no part can exceed the largest value that
    was found by more than the tolerance.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    queue: list[tuple[float, int, float, float]] = []
    best = system.bound(steps[0].before)

    @_equation("EQ-REACH-WORST-001")
    def add(k: int, low: float, high: float) -> None:
        """Bound a part of a step and note the value in its middle.

        References:
            [EQ-REACH-WORST-001]. No other equation is evaluated.

        """
        nonlocal best
        bound, value = _over(system, steps[k], low, high)
        best = max(best, value)
        heapq.heappush(queue, (-bound, k, low, high))

    for k in range(len(steps)):
        add(k, 0.0, 1.0)
    size = max(steps[-1].before.gathered, abs(best))
    for _ in range(20_000):
        bound, k, low, high = queue[0]
        if -bound - best <= tolerance * size or high - low < 1e-9:
            break
        heapq.heappop(queue)
        middle = 0.5 * (low + high)
        add(k, low, middle)
        add(k, middle, high)
    return max(-queue[0][0], best)


@_equation("EQ-REACH-WORST-001")
def _over(
    system: _Adjoint, step: _Step, low: float, high: float
) -> tuple[float, float]:
    """Return a bound for a part of a step and the value in its middle.

    References:
        [EQ-REACH-WORST-001]. No other equation is evaluated.

    """
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    local = [_shifted(row, middle, half) for row in zip(*step.terms, strict=True)]
    center, *others = zip(*local, strict=True)
    here = system.support(center)
    spread = 0.0
    if others and system.initial is not None:
        first = others[0]
        spread = max(system.support(first), system.support([-v for v in first]))
        spread += math.fsum(_pairs(system.hull, v) for v in others[1:])
    before = step.before
    whole, part = [before.gathered], [before.gathered]
    for limit, pull in zip(system.sizes, step.pulls, strict=True):
        scale = limit * step.length
        value, unsure = _swept(pull, high)
        whole.append(scale * (value + unsure))
        part.append(scale * _swept(pull, middle)[0])
    path = [0.0, *(step.length * v / (j + 1.0) for j, v in enumerate(step.push))]
    drift, *turns = _shifted(path, middle, half)
    ahead = before.drifted + drift
    bound = [here, spread, *whole, ahead, *map(abs, turns), system.miss(step)]
    return _above(bound), here + math.fsum(part) + ahead
