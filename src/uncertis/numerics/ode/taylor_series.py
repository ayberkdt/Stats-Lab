"""Taylor series integration of ordinary differential equations.

The right-hand side is recorded once as a program. From it the Taylor
coefficients of the solution in time follow order by order to any order
([EQ-AD-TAYLOR-001]); order twenty is usual in double precision. The step is
chosen from the last two coefficients so that the truncation error stays below
the rounding error ([EQ-ODE-TAYLOR-001]). That gives three things that a
Runge-Kutta method of low order does not have at the same time: errors near the
rounding level, a polynomial on every step for dense output, and exact
derivatives with respect to the initial state from the same recorded program.

A section function ``g(x)`` is expanded along the solution as well. Its zeros in
a step are isolated in the Bernstein form of the polynomial, so two crossings
within one step are not overlooked ([EQ-ODE-TAYLOR-002]).

Main entry points:
    ``TaylorFlow``: the recorded system with ``integrate``, ``crossing`` and
        ``steps``.
    ``TaylorSolution``: values at any time, final state and derivatives.

Assumptions:
    The right-hand side is analytic along the solution and written with
    operators and :class:`~uncertis.numerics.admath`. It may not branch on the
    state. For a system with jumps, integrate the parts separately.

Common pitfalls:
    - The method is explicit. On a stiff system the step is limited by
      stability as for any explicit method.
    - Recording takes about as long as one step. Keep the ``TaylorFlow`` when
      the same system is integrated many times.

References:
    [EQ-ODE-TAYLOR-001], [EQ-ODE-TAYLOR-002], [EQ-AD-TAYLOR-001],
    [REF-JORBA-ZOU-2005], [REF-FARIN-2002].

"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.recurrences import SolutionSeries, TaylorRecurrence

__all__ = [
    "SectionCrossing",
    "TaylorFlow",
    "TaylorSolution",
    "TaylorStep",
    "polynomial_roots_on_unit",
]

Matrix = tuple[tuple[float, ...], ...]
Section = Callable[[Sequence[Any]], Any]


@lru_cache(maxsize=64)
@_source("REF-FARIN-2002", where=None, relation="background")
def _bernstein_weights(degree: int) -> tuple[tuple[float, ...], ...]:
    """Return ``C(j, i) / C(degree, i)`` for the change of basis.

    References:
        [REF-FARIN-2002]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(math.comb(j, i) / math.comb(degree, i) for i in range(j + 1))
        for j in range(degree + 1)
    )


@_equation("EQ-ODE-TAYLOR-002")
@_source("REF-FARIN-2002", where=None, relation="background")
def polynomial_roots_on_unit(coefficients: Sequence[float]) -> list[float]:
    """Return the zeros of a polynomial in ``(0, 1]`` where its sign changes.

    The number of sign changes of the Bernstein coefficients is never smaller
    than the number of zeros inside. Pieces without a change are dropped,
    pieces with one are bisected and the others are divided.

    Args:
        coefficients: Coefficients of the powers, lowest first.

    Returns:
        The zeros in increasing order. A zero at which the sign does not change
        is not reported.

    Raises:
        ValueError: If a number is missing or infinite.

    Equation:
        [EQ-ODE-TAYLOR-002].

    References:
        [EQ-ODE-TAYLOR-002], [REF-FARIN-2002].

    """
    finite_entries(coefficients, "coefficients")
    degree = len(coefficients) - 1
    if degree < 1:
        return []
    first = [
        math.fsum(w * c for w, c in zip(row, coefficients, strict=False))
        for row in _bernstein_weights(degree)
    ]
    # Values below the rounding error have no sign.
    noise = 4e-16 * sum(map(abs, coefficients))
    roots: list[float] = []
    if abs(first[-1]) <= noise < abs(first[-1] - first[-2]):
        roots.append(1.0)
    waiting = [(0.0, 1.0, first)]
    while waiting:
        a, b, points = waiting.pop()
        signs = [v > 0.0 for v in points if abs(v) > noise]
        changes = sum(1 for u, v in zip(signs, signs[1:], strict=False) if u != v)
        if changes == 0:
            continue
        clear = min(abs(points[0]), abs(points[-1])) > noise
        if clear and points[0] * points[-1] < 0.0 and (changes == 1 or b - a < 1e-9):
            roots.append(_bracketed_root(coefficients, a, b))
            continue
        if b - a < 1e-9:
            continue
        # A point of division that is itself a zero is moved.
        for t in (0.5, 0.4375, 0.5625, 0.375):
            left, right = [points[0]], [points[-1]]
            row = points
            while len(row) > 1:
                row = [
                    (1.0 - t) * u + t * v for u, v in zip(row, row[1:], strict=False)
                ]
                left.append(row[0])
                right.append(row[-1])
            if abs(row[0]) > noise:
                break
        middle = a + t * (b - a)
        waiting.append((middle, b, right[::-1]))
        waiting.append((a, middle, left))
    return sorted(roots)


@_equation("EQ-ODE-TAYLOR-002")
def _bracketed_root(coefficients: Sequence[float], a: float, b: float) -> float:
    """Return the zero of a polynomial between two points with different signs.

    References:
        [EQ-ODE-TAYLOR-002]. Newton steps are kept inside the bracket.

    """
    slopes = [k * c for k, c in enumerate(coefficients)][1:]
    rising = _horner(coefficients, b) > 0.0
    s = 0.5 * (a + b)
    for _ in range(100):
        value = _horner(coefficients, s)
        if value == 0.0:
            return s
        if (value > 0.0) == rising:
            b = s
        else:
            a = s
        slope = _horner(slopes, s)
        after = s - value / slope if slope else a
        if not a < after < b:
            after = 0.5 * (a + b)
        if abs(after - s) <= 1e-16 * max(b, 1e-300) or not a < after < b:
            return after
        s = after
    return s


@_equation("EQ-ODE-TAYLOR-001")
def _horner(coefficients: Sequence[float], s: float) -> float:
    """Return the value of a polynomial.

    References:
        [EQ-ODE-TAYLOR-001]. The scheme of Horner is used.

    """
    total = 0.0
    for c in reversed(coefficients):
        total = total * s + c
    return total


@dataclass(frozen=True, slots=True)
class TaylorSolution:
    """A solution as one polynomial in time per step.

    Attributes:
        times: Ends of the steps, beginning with the initial time.
        coefficients: For each step and state the Taylor coefficients about
            the start of the step; empty if dense output was not kept.
        final: State at the final time.
        derivative: Derivatives of the final state with respect to the initial
            state, or its products with the given tangents.
        parameter_derivative: Derivatives with respect to the parameters.

    References:
        [EQ-ODE-TAYLOR-001], [REF-JORBA-ZOU-2005].

    """

    times: tuple[float, ...]
    coefficients: tuple[tuple[tuple[float, ...], ...], ...] = field(repr=False)
    final: tuple[float, ...]
    derivative: Matrix | None = None
    parameter_derivative: Matrix | None = None

    @_equation("EQ-ODE-TAYLOR-001")
    def __call__(self, time: float) -> tuple[float, ...]:
        """Return the state at a time inside the span.

        Raises:
            ValueError: If the time lies outside or no dense output was kept.

        References:
            [EQ-ODE-TAYLOR-001]. The polynomial of the step is evaluated.

        """
        if not self.coefficients:
            raise ValueError("no dense output was kept")
        first, last = self.times[0], self.times[-1]
        slack = 4e-15 * max(abs(first), abs(last), 1e-300)
        low, high = min(first, last) - slack, max(first, last) + slack
        if not low <= time <= high:
            raise ValueError("time lies outside the solution")
        if last >= first:
            k = bisect_right(self.times, time) - 1
        else:
            k = bisect_right([-t for t in self.times], -time) - 1
        k = min(max(k, 0), len(self.coefficients) - 1)
        s = time - self.times[k]
        return tuple(_horner(c, s) for c in self.coefficients[k])

    @property
    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def step_count(self) -> int:
        """Return the number of steps.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        return len(self.times) - 1


@dataclass(frozen=True, slots=True)
class SectionCrossing:
    """A transversal crossing of a section.

    Attributes:
        time: Time of the crossing.
        state: State on the section.
        rate: Rate of the section function there.
        derivative: Derivatives of the crossing point with respect to the
            initial state, or its products with the given tangents.
        time_derivative: The same for the time of the crossing.

    References:
        [EQ-ODE-TAYLOR-002], [REF-JORBA-ZOU-2005].

    """

    time: float
    state: tuple[float, ...]
    rate: float
    derivative: Matrix | None = None
    time_derivative: tuple[float, ...] | None = None


@dataclass(slots=True)
class TaylorStep:
    """One step of an integration before it is taken.

    Attributes:
        time: Time at the start.
        length: Signed length of the step.
        values: State, then the tangents row by row, at the start.
        coefficients: Taylor coefficients of the same quantities.
        restart: Set by the caller to go on from other values than those at
            the end of the step, for example with new tangents.

    References:
        [EQ-ODE-TAYLOR-001].

    """

    time: float
    length: float
    values: list[float]
    coefficients: list[list[float]]
    restart: list[float] | None = None

    @_equation("EQ-ODE-TAYLOR-001")
    def at(self, s: float, count: int | None = None) -> list[float]:
        """Return the first values at the time ``s`` after the start.

        References:
            [EQ-ODE-TAYLOR-001]. The polynomials are evaluated.

        """
        return [_horner(c, s) for c in self.coefficients[:count]]


@_equation("EQ-ODE-TAYLOR-001")
@_source("REF-JORBA-ZOU-2005", where="Section 3.2", relation="background")
def proposed_step(
    coefficients: Sequence[Sequence[float]],
    peaks: Sequence[float],
    order: int,
    tolerance: float,
) -> float:
    """Return the step at which the last two terms of all series are small enough.

    They are compared with the largest present value of all quantities, and for each
    quantity also with its own largest value so far. Without the second rule a
    small quantity would be lost beside a large one in another unit.

    Args:
        coefficients: Taylor coefficients of every quantity.
        peaks: The largest magnitude that each quantity has had.
        order: Order ``p`` of the polynomials.
        tolerance: Size of the last two terms relative to these values.

    Returns:
        The step; infinite for polynomials, ``nan`` for overflowing terms.

    Equation:
        [EQ-ODE-TAYLOR-001].

    References:
        [EQ-ODE-TAYLOR-001], [REF-JORBA-ZOU-2005, Section 3.2].

    """
    size = max(abs(c[0]) for c in coefficients) or max(
        max(map(abs, c)) for c in coefficients
    )
    step = math.inf
    powers = [k for k in (order - 1, order) if k > 0]
    for k in powers:
        last = [abs(c[k]) for c in coefficients]
        if not all(map(math.isfinite, last)):
            return math.nan
        top = max(last)
        if top > 0.0:
            ratio = size / top * tolerance
            if ratio == 0.0:
                return 0.0
            step = min(step, ratio ** (1.0 / k))
    if step == math.inf:
        return step
    for c, peak in zip(coefficients, peaks, strict=True):
        for k in powers:
            last_one = abs(c[k])
            if last_one * step**k <= tolerance * peak:
                continue
            # A quantity that begins at zero is measured by its first terms.
            allowed = 0.0
            for j, v in enumerate((peak, *c[1 : min(3, k)])):
                ratio = abs(v) / last_one * tolerance
                allowed = max(allowed, ratio ** (1.0 / (k - j)))
            if allowed > 0.0:
                step = min(step, allowed)
    return step


class TaylorFlow:
    """A recorded system ``x' = f(t, x)`` with its Taylor integrator.

    Args:
        rhs: ``f(t, x)``, or ``f(t, x, p)`` if there are parameters. It is
            called once with recorded variables.
        dimension: Number of states.
        parameters: Number of parameters.
        order: Order of the Taylor polynomials.
        tolerance: Truncation error of a step relative to the state.

    Raises:
        ValueError: If the numbers of values and states differ.

    References:
        [EQ-ODE-TAYLOR-001], [REF-JORBA-ZOU-2005].

    """

    __slots__ = (
        "_plain",
        "_sections",
        "_tangent",
        "dimension",
        "order",
        "parameters",
        "program",
        "tolerance",
    )

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def __init__(
        self,
        rhs: Callable[..., Sequence[Any]],
        dimension: int,
        *,
        parameters: int = 0,
        order: int = 20,
        tolerance: float = 1e-16,
    ) -> None:
        """Record the right-hand side.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        n = self.dimension = integer_at_least(dimension, "dimension")
        m = self.parameters = integer_at_least(parameters, "parameters", minimum=0)
        self.order = integer_at_least(order, "order", minimum=2)
        self.tolerance = positive_real(tolerance, "tolerance")
        self.program: Program = trace_program(
            lambda z: (
                rhs(z[0], z[1 : n + 1], z[n + 1 :]) if m else rhs(z[0], z[1 : n + 1])
            ),
            1 + n + m,
        )
        if len(self.program.outputs) != n:
            raise ValueError("the right-hand side needs one value per state")
        self._plain = SolutionSeries(self.program, states=range(1, n + 1), time=0)
        self._tangent: dict[int, SolutionSeries] = {}
        self._sections: dict[int, tuple[Section, Program, TaylorRecurrence]] = {}

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def _with_tangents(self, width: int) -> SolutionSeries:
        """Return the series of the states and of ``width`` tangents.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        if width not in self._tangent:
            n, m = self.dimension, self.parameters
            wrt = range(1, 1 + n + m)
            program = self.program.variational(wrt, width)
            offset = 1 + n + m
            states = [*range(1, n + 1), *range(offset, offset + n * width)]
            self._tangent[width] = SolutionSeries(program, states=states, time=0)
        return self._tangent[width]

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def rhs(
        self, time: float, state: Sequence[float], parameters: Sequence[float] = ()
    ) -> tuple[float, ...]:
        """Return the right-hand side at a point.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        return tuple(
            float(v) for v in self.program.evaluate([time, *state, *parameters])
        )

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def jacobian(
        self, time: float, state: Sequence[float], parameters: Sequence[float] = ()
    ) -> Matrix:
        """Return the derivatives of the right-hand side in the state.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        n = self.dimension
        program = self.program.jacobian(range(1, n + 1))
        flat = [float(v) for v in program.evaluate([time, *state, *parameters])]
        return tuple(tuple(flat[n * i : n * (i + 1)]) for i in range(n))

    @_equation("EQ-ODE-TAYLOR-001")
    @_source("REF-JORBA-ZOU-2005", where="Section 3", relation="background")
    def steps(
        self,
        initial: Sequence[float],
        duration: float,
        *,
        start: float = 0.0,
        parameters: Sequence[float] = (),
        tangents: Sequence[Sequence[float]] | None = None,
        parameter_tangents: Sequence[Sequence[float]] | None = None,
        max_steps: int = 1_000_000,
    ) -> Iterator[TaylorStep]:
        """Yield the steps of an integration one after another.

        The end of a step is computed with a compensated sum. The caller may
        reduce ``length`` in the step that was yielded, or set ``restart`` to go
        on from other values.

        Args:
            initial: State at ``start``.
            duration: Signed length of the time span.
            start: Initial time.
            parameters: Values of the parameters.
            tangents: Matrix ``V`` with one row per state; its products with
                the derivative of the flow are integrated along.
            parameter_tangents: One row per parameter with the same columns.
            max_steps: Largest number of steps.

        Raises:
            ArithmeticError: If the step becomes too small, which is the sign of
                a singularity, or the number of steps is exceeded.

        Equation:
            [EQ-ODE-TAYLOR-001], [EQ-AD-TAYLOR-001].

        References:
            [EQ-ODE-TAYLOR-001], [EQ-AD-TAYLOR-001],
            [REF-JORBA-ZOU-2005, Section 3].

        """
        n, m = self.dimension, self.parameters
        if len(initial) != n or len(parameters) != m:
            raise ValueError("initial or parameters have the wrong length")
        values = [float(v) for v in initial]
        constants = [float(v) for v in parameters]
        tail: list[float] = []
        series = self._plain
        if tangents is not None:
            width = len(tangents[0])
            if len(tangents) != n or any(len(row) != width for row in tangents):
                raise ValueError("tangents need one row per state")
            values.extend(float(v) for row in tangents for v in row)
            rows = parameter_tangents or [[0.0] * width for _ in range(m)]
            if len(rows) != m or any(len(row) != width for row in rows):
                raise ValueError("parameter_tangents need one row per parameter")
            tail = [float(v) for row in rows for v in row]
            series = self._with_tangents(width)
        if not all(map(math.isfinite, (*values, *constants, *tail, start, duration))):
            raise ValueError("the initial data must be finite")
        carry = [0.0] * len(values)
        peaks = [abs(v) for v in values]
        elapsed, late = 0.0, 0.0
        sign = -1.0 if duration < 0.0 else 1.0
        span = abs(duration)
        for _ in range(max_steps):
            left = span - elapsed + late
            if left <= 0.0:
                return
            time = start + sign * (elapsed - late)
            table = series.expand(
                [time, *values[:n], *constants, *values[n:], *tail], self.order
            )
            coefficients = [list(c) for c in table]
            length = self._length(coefficients, peaks)
            if not length > 0.0 or not math.isfinite(length):
                if length == math.inf:
                    length = left
                else:
                    raise ArithmeticError(f"the solution is singular near t = {time:g}")
            if length >= left:
                length = left
            elif length > 0.5 * left:
                length = 0.5 * left
            elif elapsed + length == elapsed:
                raise ArithmeticError(f"the solution is singular near t = {time:g}")
            h = sign * length
            step = TaylorStep(time, h, values, coefficients)
            yield step
            h, length = step.length, abs(step.length)
            if step.restart is None:
                fresh = []
                for i, (value, c) in enumerate(zip(values, coefficients, strict=True)):
                    gain = _horner(c[1:], h) * h - carry[i]
                    total = value + gain
                    carry[i] = (total - value) - gain
                    fresh.append(total)
                values = fresh
                peaks = [max(a, abs(b)) for a, b in zip(peaks, values, strict=True)]
            else:
                values = step.restart
                carry = [0.0] * len(values)
                peaks = [abs(v) for v in values]
            gain = length - late
            total = elapsed + gain
            late = (total - elapsed) - gain
            elapsed = total
            if length == left:
                return
        raise ArithmeticError(f"the final time was not reached in {max_steps} steps")

    @_equation("EQ-ODE-TAYLOR-001")
    @_source("REF-JORBA-ZOU-2005", where="Section 3.2", relation="background")
    def _length(
        self, coefficients: Sequence[Sequence[float]], peaks: Sequence[float]
    ) -> float:
        """Return the step at which the last two terms reach the tolerance.

        States and tangents are measured separately.

        Equation:
            [EQ-ODE-TAYLOR-001].

        References:
            [EQ-ODE-TAYLOR-001], [REF-JORBA-ZOU-2005, Section 3.2].

        """
        n = self.dimension
        best = math.inf
        for group in (slice(0, n), slice(n, None)):
            if coefficients[group]:
                step = proposed_step(
                    coefficients[group], peaks[group], self.order, self.tolerance
                )
                if step != step:
                    return math.nan
                best = min(best, step)
        return best

    @_equation("EQ-ODE-TAYLOR-001")
    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def integrate(
        self,
        initial: Sequence[float],
        duration: float,
        *,
        start: float = 0.0,
        parameters: Sequence[float] = (),
        derivative: bool = False,
        tangents: Sequence[Sequence[float]] | None = None,
        dense: bool = True,
    ) -> TaylorSolution:
        """Return the solution over a time span.

        Args:
            initial: State at ``start``.
            duration: Length of the span; negative for backward time.
            start: Initial time.
            parameters: Values of the parameters.
            derivative: Also return the derivatives of the final state with
                respect to the initial state and the parameters.
            tangents: Return only the products of the derivative with the
                columns of this matrix.
            dense: Keep the polynomials of all steps.

        Returns:
            The solution.

        Raises:
            ArithmeticError: If the solution ends within the span.
            ValueError: If an argument has the wrong shape.

        Equation:
            [EQ-ODE-TAYLOR-001].

        References:
            [EQ-ODE-TAYLOR-001], [REF-JORBA-ZOU-2005].

        """
        n, m = self.dimension, self.parameters
        vectors, extra, width = self._seeds(derivative, tangents)
        times = [start]
        pieces = []
        last: TaylorStep | None = None
        for step in self.steps(
            initial,
            duration,
            start=start,
            parameters=parameters,
            tangents=vectors,
            parameter_tangents=extra,
        ):
            if dense:
                pieces.append(tuple(tuple(c) for c in step.coefficients[:n]))
            times.append(step.time + step.length)
            last = step
        if last is None:
            values = [float(v) for v in initial]
            if vectors is not None:
                values += [v for row in vectors for v in row]
        else:
            values = last.at(last.length)
            times[-1] = start + duration
        first = _rows(values[n:], width) if vectors is not None else None
        both = first is not None and tangents is None and m > 0
        return TaylorSolution(
            times=tuple(times),
            coefficients=tuple(pieces),
            final=tuple(values[:n]),
            derivative=(
                tuple(row[:n] for row in first) if both and first else first
            ),
            parameter_derivative=(
                tuple(row[n:] for row in first) if both and first else None
            ),
        )

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def _seeds(
        self, derivative: bool, tangents: Sequence[Sequence[float]] | None
    ) -> tuple[Sequence[Sequence[float]] | None, list[list[float]] | None, int]:
        """Return the tangents of the states and parameters and their number.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        n, m = self.dimension, self.parameters
        if tangents is not None:
            return tangents, None, len(tangents[0])
        if not derivative:
            return None, None, 0
        width = n + m
        identity = [[float(i == j) for j in range(width)] for i in range(width)]
        return identity[:n], identity[n:], width

    @_equation("EQ-ODE-TAYLOR-002")
    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def crossing(
        self,
        initial: Sequence[float],
        section: Section,
        *,
        horizon: float,
        direction: int = 0,
        crossings: int = 1,
        start: float = 0.0,
        parameters: Sequence[float] = (),
        derivative: bool = False,
        tangents: Sequence[Sequence[float]] | None = None,
    ) -> SectionCrossing:
        """Return a crossing of a section, the value of a Poincare map.

        Args:
            initial: State at ``start``. A start on the section does not count
                as a crossing.
            section: Function ``g(x)`` that is zero on the section.
            horizon: Longest time to search; negative for backward time.
            direction: ``1`` counts only crossings from negative to positive
                values in the direction of integration, ``-1`` the others,
                ``0`` all.
            crossings: Number of the crossing to return.
            start: Initial time.
            parameters: Values of the parameters.
            derivative: Also return the derivatives of the crossing point and
                time with respect to the initial state, then the parameters.
            tangents: Return only their products with these columns.

        Returns:
            The crossing.

        Raises:
            ArithmeticError: If there is no such crossing before the horizon.
            ValueError: If an argument is out of range.

        Equation:
            [EQ-ODE-TAYLOR-002].

        References:
            [EQ-ODE-TAYLOR-002], [REF-JORBA-ZOU-2005].

        """
        if direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or 1")
        wanted = integer_at_least(crossings, "crossings")
        n = self.dimension
        program, recurrence = self._section(section)
        vectors, extra, width = self._seeds(derivative, tangents)
        begin = True
        for step in self.steps(
            initial,
            horizon,
            start=start,
            parameters=parameters,
            tangents=vectors,
            parameter_tangents=extra,
        ):
            level = _along(recurrence, step.coefficients[:n], self.order)
            end = abs(step.time + step.length - start) >= abs(horizon)
            for _ in range(8):
                scaled = [c * step.length**k for k, c in enumerate(level)]
                if begin and abs(scaled[0]) <= 1e-13 * max(map(abs, scaled)):
                    # The start lies on the section: divide the zero out.
                    scaled = scaled[1:]
                roots = polynomial_roots_on_unit(scaled)
                if end or not roots or roots[-1] < 1.0:
                    break
                # The next step should not begin on the section.
                step.length *= 0.875
            begin = False
            for root in roots:
                s = root * step.length
                values = step.at(s)
                state = values[:n]
                time = step.time + s
                slopes = self.rhs(time, state, parameters)
                gradient = [
                    float(v) for v in program.jacobian().evaluate(state)
                ]
                rate = math.fsum(a * b for a, b in zip(gradient, slopes, strict=True))
                rising = 1 if rate * step.length > 0.0 else -1
                if direction not in (0, rising):
                    continue
                wanted -= 1
                if wanted:
                    continue
                if vectors is None:
                    return SectionCrossing(time, tuple(state), rate)
                rows = _rows(values[n:], width)
                delay = tuple(
                    -math.fsum(map(mul, gradient, column)) / rate
                    for column in zip(*rows, strict=True)
                )
                return SectionCrossing(
                    time=time,
                    state=tuple(state),
                    rate=rate,
                    derivative=tuple(
                        tuple(v + f * d for v, d in zip(row, delay, strict=True))
                        for row, f in zip(rows, slopes, strict=True)
                    ),
                    time_derivative=delay,
                )
        raise ArithmeticError("the section was not crossed before the horizon")

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def _section(self, section: Section) -> tuple[Program, TaylorRecurrence]:
        """Return the recorded section function and its recurrence.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        key = id(section)
        known = self._sections.get(key)
        if known is None or known[0] is not section:
            program = trace_program(lambda x: section(x), self.dimension)
            if len(program.outputs) != 1:
                raise ValueError("the section function needs one value")
            if len(self._sections) > 32:
                self._sections.clear()
            known = (section, program, TaylorRecurrence(program))
            self._sections[key] = known
        return known[1], known[2]


@_equation("EQ-AD-TAYLOR-001")
def _along(
    recurrence: TaylorRecurrence, states: Sequence[Sequence[float]], order: int
) -> list[float]:
    """Return the Taylor coefficients of a function along a solution.

    References:
        [EQ-AD-TAYLOR-001]. The recurrences are run on the known series.

    """
    recurrence.start([c[0] for c in states])
    for k in range(1, order + 1):
        for series, c in zip(recurrence.inputs, states, strict=True):
            series.append(c[k])
        recurrence.advance(k)
    values = [float(v) for v in recurrence.outputs[0]]
    return values + [0.0] * (order + 1 - len(values))


@_source("REF-JORBA-ZOU-2005", where=None, relation="background")
def _rows(values: Sequence[float], width: int) -> Matrix:
    """Return a flat list as rows of a matrix.

    References:
        [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(values[i : i + width]) for i in range(0, len(values), width)
    )
