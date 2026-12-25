"""Differential equations with proved error bounds.

:func:`verified_flow` encloses the solutions of ``x' = f(t, x)`` for all initial
states in a set. Each step has two parts. First a box is found that certainly
contains the solutions during the whole step ([EQ-VER-ODE-001]). Then the
Taylor polynomial in time and a mean-value form in the initial state give the
set at the end of the step, with the remainder taken from the box
([EQ-VER-ODE-002]). The set is stored as ``c + C r0 + B r``: ``C r0`` carries the
linear dependence on the initial state and ``B r``, in an orthogonal frame that
moves with the flow, the accumulated errors. A box in fixed axes would grow in
every step when the flow rotates (the wrapping effect).

The result is a theorem about the equation: the solutions exist up to the final
time and end in the given box. On top of it,

- ``derivative=True`` encloses the derivatives with respect to the initial
  state;
- :func:`verified_crossing` encloses the first crossing of a section, that is a
  Poincare map, and its derivative ([EQ-VER-ODE-003]);
- :func:`verify_shooting` proves that a boundary-value problem has a solution
  near an approximate one, and :func:`verify_periodic_orbit` that an equation
  has a periodic orbit ([EQ-VER-ODE-004]).

Assumptions:
    The right-hand side is analytic along the solutions and written with
    operators and :class:`~uncertis.numerics.admath`. Constants are the stored
    doubles; an :class:`~uncertis.numerics.verified.Interval` in the function
    makes the statement hold for all values in it.

Common pitfalls:
    - A wide initial set is stretched by the flow, and the mean-value form
      overestimates by the square of its size. Split wide sets.
    - A Hamiltonian system has periodic orbits in families. A shooting problem
      that does not fix the member has a singular Jacobian and no proof; use the
      symmetry or fix one coordinate.
    - A failed proof says nothing about the orbit.

References:
    [EQ-VER-ODE-001], [EQ-VER-ODE-002], [EQ-VER-ODE-003], [EQ-VER-ODE-004],
    [REF-ZGLICZYNSKI-2002], [REF-NEDIALKOV-JACKSON-CORLISS-1999],
    [REF-KAPELA-ETAL-2021], [REF-TUCKER-2011].

"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from operator import mul
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number, positive_real
from uncertis.numerics.autodiff.forward import admath
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.recurrences import SolutionSeries
from uncertis.numerics.linalg import eigen_nonsymmetric
from uncertis.numerics.ode.taylor_series import TaylorFlow, proposed_step
from uncertis.numerics.verified.interval import (
    Interval,
    _coerce,
    _make,
    as_box,
    enclose_constant,
)
from uncertis.numerics.verified.matrix import (
    IntervalMatrix,
    IntervalVector,
    VerificationError,
    VerifiedEigenpair,
    approximate_inverse,
    interval_dot,
    interval_product,
    matrix_norm,
    midpoints,
    verified_eigenpair,
)
from uncertis.numerics.verified.roots import (
    ZeroCertificate,
    prove_zero,
)
from uncertis.numerics.verified.taylor_model import (
    TaylorModel,
    taylor_model_variables,
)

__all__ = [
    "FlowSegment",
    "FlowSet",
    "PeriodicOrbitCertificate",
    "ShootingCertificate",
    "VerifiedCrossing",
    "VerifiedFlow",
    "VerifiedFlowMap",
    "verified_crossing",
    "verified_flow",
    "verified_flow_map",
    "verify_periodic_orbit",
    "verify_shooting",
]

Rhs = Callable[[Any, Sequence[Any]], Sequence[Any]]
FloatRows = tuple[tuple[float, ...], ...]
_NIL: Final = 1e-300


@_equation("EQ-VER-ODE-002")
@_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
def _orthogonal_rows(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return orthonormal rows that span the given ones in their order.

    Rows that depend on earlier ones are replaced by unit vectors, so the
    result is always a complete basis.

    Equation:
        [EQ-VER-ODE-002].

    References:
        [EQ-VER-ODE-002], [REF-ZGLICZYNSKI-2002].

    """
    n = len(rows[0])
    units = [[float(i == j) for j in range(n)] for i in range(n)]
    basis: list[list[float]] = []
    for row in [*rows, *units]:
        if len(basis) == n:
            break
        size = math.sqrt(math.fsum(v * v for v in row))
        if not 0.0 < size < math.inf:
            continue
        v = [x / size for x in row]
        for _ in range(2):
            for q in basis:
                along = math.fsum(a * b for a, b in zip(q, v, strict=True))
                v = [a - along * b for a, b in zip(v, q, strict=True)]
        left = math.sqrt(math.fsum(x * x for x in v))
        if left > 1e-8:
            basis.append([x / left for x in v])
    return basis


@_equation("EQ-VER-ODE-002")
@_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
def _frame(
    images: Sequence[Sequence[Interval]], weights: Sequence[float]
) -> tuple[FloatRows, IntervalMatrix]:
    """Return an orthogonal matrix near the images and an enclosure of its inverse.

    The columns of the image matrix are orthogonalized from the longest
    weighted one to the shortest. The transpose ``Q'`` is almost the inverse:
    with ``e = |I - Q' Q|`` the difference is at most ``e |Q'| / (1 - e)``.

    Args:
        images: Enclosure of the image matrix, row by row.
        weights: Size of the variable that belongs to each column.

    Equation:
        [EQ-VER-ODE-002].

    References:
        [EQ-VER-ODE-002], [REF-ZGLICZYNSKI-2002].

    """
    n = len(images)
    columns = [[row[j].midpoint for row in images] for j in range(len(images[0]))]
    order = sorted(
        range(len(columns)),
        key=lambda j: -weights[j] * math.sqrt(math.fsum(v * v for v in columns[j])),
    )
    transpose = _orthogonal_rows([columns[j] for j in order])
    frame = tuple(tuple(row[i] for row in transpose) for i in range(n))
    points = [[_make(v, v) for v in row] for row in transpose]
    defect = [
        [
            float(i == j) - interval_dot([frame[k][j] for k in range(n)], points[i])
            for j in range(n)
        ]
        for i in range(n)
    ]
    e = matrix_norm(defect)
    if not e < 0.5:
        raise VerificationError("the frame of the error set is not orthogonal")
    slack = (Interval(e) * matrix_norm(points) / (1.0 - Interval(e))).hi
    ball = _make(-slack, slack)
    return frame, tuple(tuple(v + ball for v in row) for row in points)


@dataclass(frozen=True, slots=True)
class FlowSet:
    """The set ``c + C r0 + B r`` with ``r0`` and ``r`` in boxes.

    Attributes:
        centre: The point ``c``.
        shape: The matrix ``C``, one row per state.
        parameters: The box of ``r0``, which is the same during an integration.
        frame: The matrix ``B``.
        errors: The box of ``r``.

    References:
        [EQ-VER-ODE-002], [REF-ZGLICZYNSKI-2002].

    """

    centre: tuple[float, ...]
    shape: FloatRows
    parameters: IntervalVector
    frame: FloatRows
    errors: IntervalVector

    @classmethod
    @_equation("EQ-VER-ODE-002")
    def from_box(cls, box: Sequence[object]) -> FlowSet:
        """Return a box as a set, with one parameter per state of positive width.

        References:
            [EQ-VER-ODE-002]. The centre and the radii are evaluated.

        """
        sides = as_box(box, "initial")
        if any(math.isinf(s.magnitude) for s in sides):
            raise ValueError("the initial set must be bounded")
        n = len(sides)
        wide = [i for i, s in enumerate(sides) if s.radius > 0.0]
        identity = tuple(tuple(float(i == j) for j in range(n)) for i in range(n))
        return cls(
            centre=tuple(s.midpoint for s in sides),
            shape=tuple(tuple(float(i == j) for j in wide) for i in range(n)),
            parameters=tuple(_make(-sides[i].radius, sides[i].radius) for i in wide),
            frame=identity,
            errors=(_make(0.0, 0.0),) * n,
        )

    @classmethod
    @_equation("EQ-VER-ODE-002")
    def from_map(
        cls,
        centre: Sequence[float],
        matrix: Sequence[Sequence[float]],
        parameters: Sequence[object],
    ) -> FlowSet:
        """Return the image ``c + C r0`` of a box, for example for correlated states.

        Raises:
            ValueError: If the shapes do not agree.

        References:
            [EQ-VER-ODE-002]. The parts of the set are stored.

        """
        n = len(centre)
        box = as_box(parameters, "parameters")
        rows = tuple(tuple(float(v) for v in row) for row in matrix)
        if len(rows) != n or any(len(row) != len(box) for row in rows):
            raise ValueError("matrix needs one row per state, one column per parameter")
        return cls(
            centre=tuple(float(v) for v in centre),
            shape=rows,
            parameters=box,
            frame=tuple(tuple(float(i == j) for j in range(n)) for i in range(n)),
            errors=(_make(0.0, 0.0),) * n,
        )

    @_equation("EQ-VER-ODE-002")
    def deviation(self) -> IntervalVector:
        """Return an enclosure of ``C r0 + B r``.

        References:
            [EQ-VER-ODE-002]. The two products are evaluated.

        """
        return tuple(
            (interval_dot(row, self.parameters) if row else _make(0.0, 0.0))
            + interval_dot(turn, self.errors)
            for row, turn in zip(self.shape, self.frame, strict=True)
        )

    @_equation("EQ-VER-ODE-002")
    def hull(self) -> IntervalVector:
        """Return the smallest computed box around the set.

        References:
            [EQ-VER-ODE-002]. The centre is added to the deviation.

        """
        return tuple(
            c + d for c, d in zip(self.centre, self.deviation(), strict=True)
        )

    @_equation("EQ-VER-ODE-002")
    @_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
    def image(self, function: Callable[[tuple[Any, ...]], Any] | Program) -> Any:
        """Return an enclosure of a function over the set.

        The mean-value form keeps the linear dependence on the parameters. It
        is intersected with the direct evaluation on the hull.

        Args:
            function: Of the state vector, or its recorded program.

        Returns:
            One interval, or a tuple for a function with several values.

        Equation:
            [EQ-VER-ODE-002].

        References:
            [EQ-VER-ODE-002], [REF-ZGLICZYNSKI-2002].

        """
        program = (
            function
            if isinstance(function, Program)
            else trace_program(function, len(self.centre))
        )
        box = [h.hull(c) for h, c in zip(self.hull(), self.centre, strict=True)]
        point = [_make(c, c) for c in self.centre]
        at_centre = program.evaluate(point, constant=enclose_constant)
        direct = program.evaluate(box, constant=enclose_constant)
        n = len(self.centre)
        flat = program.jacobian().evaluate(box, constant=enclose_constant)
        slopes = [
            [enclose_constant(v) for v in flat[n * i : n * (i + 1)]]
            for i in range(len(program.outputs))
        ]
        values = []
        for a, d, row in zip(at_centre, direct, slopes, strict=True):
            form = enclose_constant(a) + self._apply(row)
            both = form.intersection(enclose_constant(d))
            values.append(form if both is None else both)
        return values[0] if program.scalar else tuple(values)

    @_equation("EQ-VER-ODE-002")
    def _apply(self, row: Sequence[Interval]) -> Interval:
        """Return an enclosure of ``g'(C r0 + B r)`` for a vector ``g``.

        References:
            [EQ-VER-ODE-002]. The products are formed before the boxes enter.

        """
        total = _make(0.0, 0.0)
        for j, p in enumerate(self.parameters):
            total = total + interval_dot([line[j] for line in self.shape], row) * p
        for j, e in enumerate(self.errors):
            total = total + interval_dot([line[j] for line in self.frame], row) * e
        return total

    @_equation("EQ-VER-ODE-002")
    @_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
    def advanced(
        self, centre: Sequence[Interval], slope: Sequence[Sequence[Interval]]
    ) -> FlowSet:
        """Return the set around ``a + J (C r0 + B r)``.

        Args:
            centre: Enclosure of the image of the centre, with all remainders.
            slope: Enclosure of the matrix ``J``.

        Equation:
            [EQ-VER-ODE-002].

        References:
            [EQ-VER-ODE-002], [REF-ZGLICZYNSKI-2002].

        """
        middle = tuple(v.midpoint for v in centre)
        rest = [v - m for v, m in zip(centre, middle, strict=True)]
        shape = self.shape
        if self.parameters:
            moved = [
                [
                    interval_dot([line[j] for line in self.shape], row)
                    for j in range(len(self.parameters))
                ]
                for row in slope
            ]
            shape = tuple(tuple(v.midpoint for v in row) for row in moved)
            rest = [
                r
                + interval_dot(
                    [_make(1.0, 1.0)] * len(row),
                    [
                        (v - m) * p
                        for v, m, p in zip(row, mid, self.parameters, strict=True)
                    ],
                )
                for r, row, mid in zip(rest, moved, shape, strict=True)
            ]
        turned = [
            [
                interval_dot([line[j] for line in self.frame], row)
                for j in range(len(self.errors))
            ]
            for row in slope
        ]
        frame, inverse = _frame(turned, [e.magnitude for e in self.errors])
        carried = interval_product(inverse, turned)
        errors = tuple(
            interval_dot(row, self.errors) + interval_dot(back, rest)
            for row, back in zip(carried, inverse, strict=True)
        )
        return FlowSet(middle, shape, self.parameters, frame, errors)


@dataclass(frozen=True, slots=True)
class FlowSegment:
    """A box that contains all solutions during one step.

    Attributes:
        start: Time at the beginning.
        end: Time at the end.
        enclosure: One interval per state.

    References:
        [EQ-VER-ODE-001].

    """

    start: float
    end: float
    enclosure: IntervalVector


@dataclass(frozen=True, slots=True)
class VerifiedFlow:
    """Enclosure of all solutions that start in a set.

    Attributes:
        time: The final time.
        final: The set of final states.
        derivative: Enclosure of the derivatives of the final state with
            respect to the initial state, if they were requested.
        segments: Boxes for the time between, one per step.

    References:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002].

    """

    time: Interval
    final: FlowSet
    derivative: IntervalMatrix | None
    segments: tuple[FlowSegment, ...] = field(repr=False)

    @property
    @_equation("EQ-VER-ODE-002")
    def state(self) -> IntervalVector:
        """Return a box around the final states.

        References:
            [EQ-VER-ODE-002]. The hull of the final set is evaluated.

        """
        return self.final.hull()

    @property
    @_equation("EQ-VER-ODE-001")
    def range(self) -> IntervalVector:
        """Return a box around the states at all times.

        References:
            [EQ-VER-ODE-001]. The hull of the segments is formed.

        """
        box = self.segments[0].enclosure
        for segment in self.segments[1:]:
            box = tuple(
                a.hull(b) for a, b in zip(box, segment.enclosure, strict=True)
            )
        return box


@_equation("EQ-VER-ODE-002")
def _polynomial(series: Sequence[Any], step: Interval) -> Any:
    """Return ``sum_k a_k h^k`` by the scheme of Horner.

    References:
        [EQ-VER-ODE-002]. The Taylor polynomial is evaluated.

    """
    total = series[-1]
    for coefficient in series[-2::-1]:
        total = total * step + coefficient
    return total


@dataclass(slots=True)
class _Step:
    """The coefficients of one step and its validated length.

    Attributes:
        time: Time at the start.
        length: Longest validated step.
        point: Taylor coefficients of the solution from the centre.
        spread: Taylor coefficients of state and derivatives on the set.
        remainder: The next coefficient on the box of the whole step.
        tube: Box around the solutions during the step.

    References:
        [EQ-VER-ODE-001].

    """

    time: Interval
    length: float
    point: list[list[Any]]
    spread: list[list[Interval]]
    remainder: list[Interval]
    tube: IntervalVector


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _united(boxes: Sequence[Sequence[Interval]]) -> list[Interval]:
    """Return the smallest box around several boxes.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No mathematical equation is evaluated.

    """
    return [
        _make(min(v.lo for v in side), max(v.hi for v in side))
        for side in zip(*boxes, strict=True)
    ]


class _Integrator:
    """A set that is moved by the flow, one validated step after another.

    References:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002].

    """

    @_equation("EQ-VER-ODE-001")
    @_equation("EQ-VER-ODE-002")
    def __init__(
        self,
        rhs: Rhs,
        initial: Sequence[object] | FlowSet,
        start: float,
        order: int,
        tolerance: float,
        derivative: bool,
        backward: bool,
    ) -> None:
        """Record the right-hand side and set the initial state.

        References:
            [EQ-VER-ODE-001], [EQ-VER-ODE-002]. The programs are prepared.

        """
        self.current = (
            initial if isinstance(initial, FlowSet) else FlowSet.from_box(initial)
        )
        n = self.size = len(self.current.centre)
        self.order = integer_at_least(order, "order")
        self.tolerance = positive_real(tolerance, "tolerance")

        @_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
        def field(z: tuple[Any, ...]) -> Sequence[Any]:
            """Return the slopes, with the opposite sign for backward time.

            References:
                [REF-ZGLICZYNSKI-2002]. No mathematical equation is evaluated.

            """
            if backward:
                return [-v for v in rhs(-z[0], z[1:])]
            return rhs(z[0], z[1:])

        self.program = trace_program(field, n + 1)
        if len(self.program.outputs) != n:
            raise ValueError("the right-hand side needs one value per state")
        states = range(1, n + 1)
        self.variational = self.program.variational(states)
        self.point = SolutionSeries(
            self.program, states=states, time=0, constant=enclose_constant
        )
        everything = range(1, n + 1 + n * n)
        self.whole = SolutionSeries(
            self.variational, states=everything, time=0, constant=enclose_constant
        )
        self.origin = -start if backward else start
        self.backward = backward
        self.elapsed = Fraction(0)
        self.segments: list[FlowSegment] = []
        one = _make(1.0, 1.0)
        zero = _make(0.0, 0.0)
        self.identity = [one if i == j else zero for i in range(n) for j in range(n)]
        self.derivative = derivative
        # The derivatives are D + F S with an orthogonal F and an interval S.
        self.matrix: FloatRows = tuple(
            tuple(float(i == j) for j in range(n)) for i in range(n)
        )
        self.turn: FloatRows = self.matrix
        self.spread: IntervalMatrix = ((zero,) * n,) * n
        self.guess = math.inf
        self.peaks = [0.0] * (n + n * n)

    @_equation("EQ-VER-ODE-002")
    def occupied(self) -> list[Interval]:
        """Return a box around the set and its centre.

        References:
            [EQ-VER-ODE-002]. The hull of the set is evaluated.

        """
        return [
            h.hull(c)
            for h, c in zip(self.current.hull(), self.current.centre, strict=True)
        ]

    @_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
    def centre(self) -> list[Any]:
        """Return the point from which the polynomial in time is expanded.

        References:
            [REF-ZGLICZYNSKI-2002]. No mathematical equation is evaluated.

        """
        return [_make(c, c) for c in self.current.centre]

    @_equation("EQ-VER-ODE-001")
    @_source("REF-NEDIALKOV-JACKSON-CORLISS-1999", where=None, relation="background")
    def prepare(self, limit: float) -> _Step:
        """Find a step and a box that contains all solutions during it.

        With the Taylor coefficients ``x_k`` on the set ``X`` and ``Y`` a guess,
        ``sum_{k < K} [0, h]^k x_k(X) + [0, h]^K x_K(Y)`` strictly inside ``Y``
        proves that the solutions exist on ``[0, h]`` and stay in ``Y``. A
        solution that left ``Y`` would be on its boundary for the first time at
        some ``s <= h``, but until then the formula holds with its remainder in
        ``Y``, which puts it into the interior.

        Args:
            limit: Longest step wanted.

        Raises:
            VerificationError: If no step can be validated.

        Equation:
            [EQ-VER-ODE-001].

        References:
            [EQ-VER-ODE-001], [REF-NEDIALKOV-JACKSON-CORLISS-1999].

        """
        n, order = self.size, self.order
        time = Interval(self.origin) + _enclosed(self.elapsed)
        start = [time, *self.occupied(), *self.identity]
        spread = [list(s) for s in self.whole.expand(start, order)]
        point = [list(s) for s in self.point.expand([time, *self.centre()], order)]
        used = len(spread) if self.derivative else n
        proposed = min(1.5 * self.guess, self._estimate(spread[:used]))
        length = beginning = min(limit, proposed)
        # Steps that shrink without end never reach the time at which they add up.
        hopeless = proposed <= 1e-12 * float(self.elapsed)
        for _ in range(0 if hopeless else 60):
            span = _make(0.0, length)
            rough = [_polynomial(s, span) for s in spread[:used]]
            if any(math.isinf(v.magnitude) for v in rough):
                length *= 0.1
                continue
            margin = [self.tolerance * v.magnitude + _NIL for v in rough]
            guess = [
                v + _make(-m, m) for v, m in zip(rough, margin, strict=True)
            ]
            try:
                series = (self.whole if self.derivative else self.point).expand(
                    [time + span, *guess], order + 1
                )
                last = [s[order + 1] for s in series]
                power = span ** (order + 1)
                bounds = [(power * v).magnitude for v in last]
                if all(b < 0.999 * m for b, m in zip(bounds, margin, strict=True)):
                    self.guess = length
                    tube = tuple(
                        v + _make(-b, b)
                        for v, b in zip(rough[:n], bounds[:n], strict=True)
                    )
                    return _Step(time, length, point, spread, list(last), tube)
                excess = max(b / m for b, m in zip(bounds, margin, strict=True))
                shrink = min(0.9, 0.9 * excess ** (-1.0 / (order + 1)))
            except (ValueError, ArithmeticError):
                shrink = 0.5
            length *= max(shrink, 0.1) if shrink == shrink else 0.1
            if length < 1e-12 * max(beginning, float(self.elapsed)):
                break
        raise VerificationError(
            f"no step could be validated at time {self._clock(time):g}; the set may "
            "be too wide or the solution may leave the domain"
        )

    @_equation("EQ-VER-ODE-001")
    @_source("REF-JORBA-ZOU-2005", where="Section 3.2", relation="background")
    def _estimate(self, series: Sequence[Sequence[Interval]]) -> float:
        """Return the step at which the last Taylor terms reach the tolerance.

        Equation:
            [EQ-VER-ODE-001] (proposal of the step, not a part of the proof).

        References:
            [EQ-VER-ODE-001], [REF-JORBA-ZOU-2005, Section 3.2].

        """
        table = [[c.magnitude for c in s] for s in series]
        self.peaks = [max(a, c[0]) for a, c in zip(self.peaks, table, strict=False)]
        steps = [
            proposed_step(table[group], self.peaks[group], self.order, self.tolerance)
            for group in (slice(0, self.size), slice(self.size, len(table)))
            if table[group]
        ]
        # The missing term of order K is estimated by the same rate.
        return min(steps) if all(v == v for v in steps) else 0.0

    @_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
    def _clock(self, time: Interval) -> float:
        """Return a time on the clock of the caller.

        References:
            [REF-ZGLICZYNSKI-2002]. No mathematical equation is evaluated.

        """
        return -time.midpoint if self.backward else time.midpoint

    @_equation("EQ-VER-ODE-002")
    @_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
    def moved(self, step: _Step, length: Interval) -> tuple[FlowSet, IntervalMatrix]:
        """Return the set after a time within a validated step, and the matrix ``J``.

        ``x(h)`` lies in ``p(h; c) + h^K x_K(Y) + J (X - c)``, where ``J`` is
        the Taylor polynomial of the derivatives on the whole set. The matrix
        that is returned contains the remainder of the derivatives if they are
        integrated.

        Equation:
            [EQ-VER-ODE-002].

        References:
            [EQ-VER-ODE-002], [REF-ZGLICZYNSKI-2002].

        """
        n = self.size
        power = length ** (self.order + 1)
        centre = [
            _polynomial(s, length) + power * r
            for s, r in zip(step.point, step.remainder[:n], strict=True)
        ]
        flat = [_polynomial(s, length) for s in step.spread[n:]]
        slope = [flat[n * i : n * (i + 1)] for i in range(n)]
        after = self.current.advanced(centre, slope)
        if self.derivative:
            flat = [
                v + power * r for v, r in zip(flat, step.remainder[n:], strict=True)
            ]
            slope = [flat[n * i : n * (i + 1)] for i in range(n)]
        return after, tuple(map(tuple, slope))

    @_equation("EQ-VER-ODE-002")
    @_source("REF-KAPELA-ETAL-2021", where=None, relation="background")
    def turned(
        self, slope: IntervalMatrix
    ) -> tuple[FloatRows, FloatRows, IntervalMatrix]:
        """Return the parts of ``J (D + F S)`` in a new orthogonal frame.

        Equation:
            [EQ-VER-ODE-002] (derivatives).

        References:
            [EQ-VER-ODE-002], [REF-KAPELA-ETAL-2021].

        """
        n = self.size
        points = [[_make(v, v) for v in row] for row in self.matrix]
        moved = interval_product(slope, points)
        matrix = tuple(tuple(v.midpoint for v in row) for row in moved)
        rest = [
            [v - m for v, m in zip(row, mid, strict=True)]
            for row, mid in zip(moved, matrix, strict=True)
        ]
        lines = [[_make(v, v) for v in row] for row in self.turn]
        image = interval_product(slope, lines)
        weights = [max(v.magnitude for v in row) for row in self.spread]
        frame, inverse = _frame(image, weights)
        first = interval_product(interval_product(inverse, image), self.spread)
        second = interval_product(inverse, rest)
        spread = tuple(
            tuple(first[i][j] + second[i][j] for j in range(n)) for i in range(n)
        )
        return matrix, frame, spread

    @_equation("EQ-VER-ODE-002")
    def total_derivative(self) -> IntervalMatrix:
        """Return the enclosure of the derivatives up to now.

        References:
            [EQ-VER-ODE-002]. ``D + F S`` is evaluated.

        """
        lines = [[_make(v, v) for v in row] for row in self.turn]
        rest = interval_product(lines, self.spread)
        return tuple(
            tuple(m + r for m, r in zip(row, other, strict=True))
            for row, other in zip(self.matrix, rest, strict=True)
        )

    @_equation("EQ-VER-ODE-002")
    def commit(self, step: _Step, length: Interval, advance: Fraction) -> None:
        """Move the set to the end of a step.

        References:
            [EQ-VER-ODE-002]. The step is performed and its tube is kept.

        """
        before = self._clock(step.time)
        self.current, slope = self.moved(step, length)
        if self.derivative:
            self.matrix, self.turn, self.spread = self.turned(slope)
        self.elapsed += advance
        after = self.origin + float(self.elapsed)
        self.segments.append(
            FlowSegment(before, -after if self.backward else after, step.tube)
        )

    @_equation("EQ-VER-ODE-002")
    def swept(self, step: _Step, length: float) -> _Integrator:
        """Return a copy that holds the states at all times of a step.

        References:
            [EQ-VER-ODE-002]. The step is performed with an interval as length.

        """
        other = copy.copy(self)
        other.segments = []
        other.commit(step, _make(0.0, length), Fraction(0))
        return other

    @_equation("EQ-VER-ODE-002")
    def unite(self, parts: Sequence[Any]) -> None:
        """Replace the set and the derivatives by boxes around those of all parts.

        References:
            [EQ-VER-ODE-002]. The dependence between the states is lost.

        """
        self.current = FlowSet.from_box(
            _united([part.current.hull() for part in parts])
        )
        if self.derivative:
            rows = [
                _united(row)
                for row in zip(*(p.total_derivative() for p in parts), strict=True)
            ]
            self.matrix = tuple(tuple(v.midpoint for v in row) for row in rows)
            self.turn = tuple(
                tuple(float(i == j) for j in range(self.size)) for i in range(self.size)
            )
            self.spread = tuple(
                tuple(v - m for v, m in zip(row, mid, strict=True))
                for row, mid in zip(rows, self.matrix, strict=True)
            )


@_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
def _enclosed(value: Fraction) -> Interval:
    """Return the interval of neighbouring doubles around a fraction.

    References:
        [REF-ZGLICZYNSKI-2002]. No mathematical equation is evaluated.

    """
    operand = _coerce(value)
    if operand is None:  # pragma: no cover - fractions always convert
        raise TypeError("a fraction was expected")
    return operand


@_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
def _checked_span(duration: object) -> tuple[Interval, bool]:
    """Return the length of the time span and whether it runs backward.

    References:
        [REF-ZGLICZYNSKI-2002]. No mathematical equation is evaluated.

    """
    span = _coerce(duration)
    if span is None:
        raise TypeError("duration must be a number or an Interval")
    if span.lo < 0.0 < span.hi or math.isinf(span.magnitude):
        raise ValueError("duration must be finite and have a definite sign")
    return (-span, True) if span.lo < 0.0 else (span, False)


@_equation("EQ-VER-ODE-001")
@_equation("EQ-VER-ODE-002")
def _advance(integrator: _Integrator, span: Interval, count: int) -> None:
    """Move the set of an integrator to the end of a time span.

    For an interval of durations the result covers all of them. One step does this
    if it reaches the last one. Otherwise a step ends at the first one, and the sets
    of all further steps are united.

    Raises:
        VerificationError: If the end is not reached in ``count`` steps.

    References:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002]. Validated steps are performed.

    """
    first, last = Fraction(span.lo), Fraction(span.hi)
    parts: list[_Integrator] = []
    for _ in range(count):
        left = _enclosed(last - integrator.elapsed).hi
        if left <= 0.0:
            break
        early = _enclosed(first - integrator.elapsed)
        step = integrator.prepare(left)
        if step.length >= left and not parts:
            # One step reaches all durations that are still wanted.
            integrator.commit(
                step, _make(max(early.lo, 0.0), left), last - integrator.elapsed
            )
            return
        length = min(step.length, left)
        if 0.9 * left < length < left:
            length = 0.5 * left  # A tiny rest would need a step of its own.
        if early.hi <= 0.0:
            parts.append(integrator.swept(step, length))
        elif length >= early.hi:
            # The step may not pass the first wanted duration, so it ends there.
            integrator.commit(step, early, first - integrator.elapsed)
            continue
        integrator.commit(step, _make(length, length), Fraction(length))
    if last > integrator.elapsed:
        raise VerificationError(f"the final time was not reached in {count} steps")
    if parts:
        integrator.unite(parts)


@_equation("EQ-VER-ODE-001")
@_equation("EQ-VER-ODE-002")
@_source("REF-ZGLICZYNSKI-2002", where=None, relation="background")
@_source("REF-NEDIALKOV-JACKSON-CORLISS-1999", where=None, relation="background")
def verified_flow(
    rhs: Rhs,
    initial: Sequence[object] | FlowSet,
    duration: object,
    *,
    start: float = 0.0,
    order: int = 20,
    tolerance: float = 1e-17,
    derivative: bool = False,
    max_steps: int = 10_000,
) -> VerifiedFlow:
    """Enclose the solutions of ``x' = f(t, x)`` for all initial states of a set.

    Args:
        rhs: ``f(t, x)``, written with operators and
            :class:`~uncertis.numerics.admath`.
        initial: One number, interval or ``(lo, hi)`` pair per state, or a
            :class:`FlowSet`.
        duration: Length of the time span, a number or an interval; negative for
            backward time.
        start: Initial time.
        order: Order of the Taylor polynomial in time.
        tolerance: Remainder of one step relative to the size of the state.
        derivative: Also enclose the derivatives with respect to the initial
            state.
        max_steps: Largest number of steps.

    Returns:
        The final set, the derivatives and the boxes of all steps.

    Raises:
        VerificationError: If the enclosure cannot be continued to the final
            time. The solution may end, or the set has become too wide.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002].

    References:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002], [REF-ZGLICZYNSKI-2002],
        [REF-NEDIALKOV-JACKSON-CORLISS-1999].

    """
    span, backward = _checked_span(duration)
    integrator = _Integrator(
        rhs, initial, start, order, tolerance, derivative, backward
    )
    _advance(integrator, span, integer_at_least(max_steps, "max_steps"))
    final_time = Interval(start) + (-span if backward else span)
    return VerifiedFlow(
        time=final_time,
        final=integrator.current,
        derivative=integrator.total_derivative() if derivative else None,
        segments=tuple(integrator.segments),
    )


@dataclass(frozen=True, slots=True)
class VerifiedFlowMap:
    """The final states as polynomials in the initial state with proved errors.

    Attributes:
        time: The final time.
        models: One :class:`~uncertis.numerics.verified.TaylorModel` per state in
            the scaled initial variables ``s`` in ``[-1, 1]``.
        variables: For each variable ``s_j`` the position of the state, or of
            the parameter of a :class:`FlowSet`, that it scales.
        segments: Boxes for the time between, one per step.

    References:
        [EQ-VER-ODE-005], [REF-MAKINO-BERZ-1999].

    """

    time: Interval
    models: tuple[TaylorModel, ...]
    variables: tuple[int, ...]
    segments: tuple[FlowSegment, ...] = field(repr=False)

    @property
    @_equation("EQ-VER-ODE-005")
    def state(self) -> IntervalVector:
        """Return a box around the final states.

        References:
            [EQ-VER-ODE-005]. The models are bounded.

        """
        return tuple(m.tight_bound() for m in self.models)


class _MapIntegrator(_Integrator):
    """A set ``P(s) + B r`` with polynomials ``P`` that is moved by the flow.

    References:
        [EQ-VER-ODE-005], [REF-MAKINO-BERZ-1999].

    """

    @_equation("EQ-VER-ODE-005")
    def __init__(
        self,
        rhs: Rhs,
        models: Sequence[TaylorModel],
        start: float,
        order: int,
        tolerance: float,
        backward: bool,
    ) -> None:
        """Take the polynomials and put their remainders into the error set.

        References:
            [EQ-VER-ODE-005]. The initial set is formed.

        """
        errors = self._errors(models)
        super().__init__(rhs, errors, start, order, tolerance, False, backward)
        self.models = [TaylorModel(m.polynomial, _make(0.0, 0.0)) for m in models]

    @staticmethod
    @_equation("EQ-VER-ODE-005")
    def _errors(models: Sequence[TaylorModel]) -> FlowSet:
        """Return the remainders of models as a set around the origin.

        References:
            [EQ-VER-ODE-005]. The part ``B r`` of the set is formed.

        """
        return replace(
            FlowSet.from_box([m.remainder for m in models]),
            centre=(0.0,) * len(models),
            shape=((),) * len(models),
            parameters=(),
            errors=tuple(m.remainder.hull(0.0) for m in models),
        )

    @_equation("EQ-VER-ODE-005")
    def occupied(self) -> list[Interval]:
        """Return a box around the set.

        References:
            [EQ-VER-ODE-005]. The polynomials and the errors are bounded.

        """
        return [
            m.bound() + d.hull(0.0)
            for m, d in zip(self.models, self.current.deviation(), strict=True)
        ]

    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def centre(self) -> list[Any]:
        """Return the polynomials, from which the series in time are expanded.

        References:
            [REF-MAKINO-BERZ-1999]. No mathematical equation is evaluated.

        """
        return list(self.models)

    @_equation("EQ-VER-ODE-005")
    @_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
    def commit(self, step: _Step, length: Interval, advance: Fraction) -> None:
        """Move the polynomials and the error set to the end of a step.

        With ``x = P(s) + e`` the end point is ``p(h; P(s)) + J e + h^K x_K``. The
        first term is computed in the arithmetic of Taylor models; its interval
        part and the remainder are added to the errors ``J e``.

        Equation:
            [EQ-VER-ODE-005].

        References:
            [EQ-VER-ODE-005], [REF-MAKINO-BERZ-1999].

        """
        n = self.size
        before = self._clock(step.time)
        power = length ** (self.order + 1)
        zero = _make(0.0, 0.0)
        self.models, rest = [], []
        for series, last in zip(step.point, step.remainder[:n], strict=True):
            model = _polynomial(series, length)
            # The centre of the interval part goes into the constant term, so
            # the error set stays centred at the origin.
            shifted = TaylorModel(model.polynomial, zero) + (
                model.remainder + power * last
            )
            size = shifted.remainder.magnitude
            self.models.append(TaylorModel(shifted.polynomial, zero))
            rest.append(_make(-size, size))
        flat = [_polynomial(series, length) for series in step.spread[n:]]
        slope = [flat[n * i : n * (i + 1)] for i in range(n)]
        self.current = self.current.advanced(rest, slope)
        self.elapsed += advance
        end = self.origin + float(self.elapsed)
        self.segments.append(
            FlowSegment(before, -end if self.backward else end, step.tube)
        )

    @_equation("EQ-VER-ODE-005")
    def unite(self, parts: Sequence[Any]) -> None:
        """Take one part as reference and put the others into the errors.

        References:
            [EQ-VER-ODE-005]. The differences between the models are bounded.

        """
        found = [part.result() for part in parts]
        zero = _make(0.0, 0.0)
        middle = [TaylorModel(m.polynomial, zero) for m in found[len(found) // 2]]
        rests = _united(
            [
                [(m - c).bound() for m, c in zip(models, middle, strict=True)]
                for models in found
            ]
        )
        self.models = middle
        self.current = self._errors(
            [TaylorModel(c.polynomial, r) for c, r in zip(middle, rests, strict=True)]
        )

    @_equation("EQ-VER-ODE-005")
    def result(self) -> tuple[TaylorModel, ...]:
        """Return the models with the error set as their remainders.

        References:
            [EQ-VER-ODE-005]. The errors are bounded in the axes of the state.

        """
        return tuple(
            TaylorModel(m.polynomial, d)
            for m, d in zip(self.models, self.current.deviation(), strict=True)
        )


@_equation("EQ-VER-ODE-005")
def _initial_models(
    initial: Sequence[object] | FlowSet, degree: int
) -> tuple[list[TaylorModel], tuple[int, ...]]:
    """Return the initial states as models with the meaning of their variables.

    Raises:
        ValueError: If no side of the initial set has a positive width.

    References:
        [EQ-VER-ODE-005]. Given models are used as they are; numbers beside them
        become constant models.

    """
    if not isinstance(initial, FlowSet):
        first = next((v for v in initial if isinstance(v, TaylorModel)), None)
        if first is not None:
            given_models = [
                v if isinstance(v, TaylorModel) else first * 0.0 + v for v in initial
            ]
            return given_models, tuple(range(first.polynomial.basis.dimension))
    given = initial if isinstance(initial, FlowSet) else FlowSet.from_box(initial)
    wide = [j for j, p in enumerate(given.parameters) if p.radius > 0.0]
    if not wide:
        raise ValueError("the initial set needs at least one side of positive width")
    scaled = taylor_model_variables(
        [given.parameters[j] for j in wide], integer_at_least(degree, "degree")
    )
    models = []
    for c, row in zip(given.centre, given.shape, strict=True):
        model = scaled[0] * 0.0 + c
        for j, variable in zip(wide, scaled, strict=True):
            model = model + variable * row[j]
        models.append(model)
    for i, extra in enumerate(
        FlowSet(
            given.centre, ((),) * len(models), (), given.frame, given.errors
        ).deviation()
    ):
        models[i] = models[i] + extra
    states = [i for i, row in enumerate(given.shape) for v in row if v != 0.0]
    boxed = not isinstance(initial, FlowSet)
    return models, tuple(states if boxed else wide)


@_equation("EQ-VER-ODE-001")
@_equation("EQ-VER-ODE-005")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def verified_flow_map(
    rhs: Rhs,
    initial: Sequence[object] | FlowSet,
    duration: object,
    *,
    degree: int = 4,
    start: float = 0.0,
    order: int = 12,
    tolerance: float = 1e-11,
    max_steps: int = 10_000,
) -> VerifiedFlowMap:
    """Return the flow as polynomials in the initial state with proved errors.

    A wide initial set is bent by a nonlinear flow. :func:`verified_flow` keeps
    only the linear part and puts the rest into the errors; here the
    polynomials of the given degree are carried along, and only the terms above
    it are bounded. The result can be bounded, evaluated or put into another
    function without a further integration.

    Args:
        rhs: ``f(t, x)``, as in :func:`verified_flow`.
        initial: One number, interval or ``(lo, hi)`` pair per state, a
            :class:`FlowSet` for correlated states, or
            :class:`~uncertis.numerics.verified.TaylorModel` objects for states that
            are functions of other variables; numbers may stand beside them.
        duration: Length of the time span, a number or an interval; negative for
            backward time.
        degree: Largest degree in the initial state. Given models keep their own.
        start: Initial time.
        order: Order of the Taylor polynomial in time.
        tolerance: Remainder of one step relative to the size of the state.
        max_steps: Largest number of steps.

    Returns:
        The models of the final states in variables scaled to ``[-1, 1]``.

    Raises:
        VerificationError: If the enclosure cannot be continued to the final
            time.
        ValueError: If no side of the initial set has a positive width, or an
            argument is out of range.

    Equation:
        [EQ-VER-ODE-001], [EQ-VER-ODE-005].

    References:
        [EQ-VER-ODE-001], [EQ-VER-ODE-005], [REF-MAKINO-BERZ-1999].

    """
    integer_at_least(degree, "degree", 0)
    models, variables = _initial_models(initial, degree)
    span, backward = _checked_span(duration)
    integrator = _MapIntegrator(rhs, models, start, order, tolerance, backward)
    _advance(integrator, span, integer_at_least(max_steps, "max_steps"))
    return VerifiedFlowMap(
        time=Interval(start) + (-span if backward else span),
        models=integrator.result(),
        variables=variables,
        segments=tuple(integrator.segments),
    )


@dataclass(frozen=True, slots=True)
class VerifiedCrossing:
    """Enclosure of the crossings of a section by all solutions from a set.

    Attributes:
        time: The times of the crossings.
        final: The set of crossing points.
        derivative: Enclosure of the derivatives of the crossing point with
            respect to the initial state, if they were requested. It is the
            derivative of the Poincare map in the coordinates of the state.
        segments: Boxes for the time before the crossing.

    References:
        [EQ-VER-ODE-003], [REF-TUCKER-2011].

    """

    time: Interval
    final: FlowSet
    derivative: IntervalMatrix | None
    segments: tuple[FlowSegment, ...] = field(repr=False)

    @property
    @_equation("EQ-VER-ODE-003")
    def state(self) -> IntervalVector:
        """Return a box around the crossing points.

        References:
            [EQ-VER-ODE-003]. The hull of the final set is evaluated.

        """
        return self.final.hull()


@dataclass(slots=True)
class _Piece:
    """A part of a step during which the section function is monotone.

    Attributes:
        step: The validated step.
        before: The set at the start of the step.
        frames: The derivatives at the start of the step.
        elapsed: Time of the start since the initial time.
        first: Start of the part within the step.
        last: End of the part within the step.
        tube: Box around the solutions during the part.
        speed: Enclosure of the rate of the section function.

    References:
        [EQ-VER-ODE-003].

    """

    step: _Step
    before: FlowSet
    frames: tuple[FloatRows, FloatRows, IntervalMatrix]
    elapsed: Fraction
    first: float
    last: float
    tube: IntervalVector
    speed: Interval


class _Section:
    """A section function with its rate along the solutions.

    References:
        [EQ-VER-ODE-003].

    """

    @_equation("EQ-VER-ODE-003")
    def __init__(
        self, section: Callable[[Sequence[Any]], Any], integrator: _Integrator
    ) -> None:
        """Record the function, its gradient and its rate.

        Raises:
            ValueError: If the section function has more than one value.

        References:
            [EQ-VER-ODE-003]. The rate ``g_x f`` is formed.

        """
        n = integrator.size
        self.value = trace_program(lambda x: section(x), n)
        if len(self.value.outputs) != 1:
            raise ValueError("the section function needs one value")
        self.gradient = self.value.jacobian()
        field_ = integrator.program

        @_equation("EQ-VER-ODE-003")
        def rate(z: tuple[Any, ...]) -> Any:
            """Return ``g_x(x) f(t, x)``.

            References:
                [EQ-VER-ODE-003]. One product is evaluated.

            """
            slopes = field_.evaluate(z, constant=_as_is)
            gradient = self.gradient.evaluate(z[1:], constant=_as_is)
            return admath.fsum([a * b for a, b in zip(gradient, slopes, strict=True)])

        self.rate = trace_program(rate, n + 1)

    @_equation("EQ-VER-ODE-003")
    def at(self, box: Sequence[Interval]) -> Interval:
        """Return the values on a box.

        References:
            [EQ-VER-ODE-003]. The section function is evaluated.

        """
        return enclose_constant(
            self.value.evaluate(box, constant=enclose_constant)[0]
        )

    @_equation("EQ-VER-ODE-003")
    def speed(self, time: Interval, box: Sequence[Interval]) -> Interval:
        """Return the rates on a box during a time.

        References:
            [EQ-VER-ODE-003]. The rate is evaluated.

        """
        return enclose_constant(
            self.rate.evaluate([time, *box], constant=enclose_constant)[0]
        )


@_source("REF-TUCKER-2011", where=None, relation="background")
def _as_is(value: Any) -> Any:
    """Return a constant without a conversion.

    References:
        [REF-TUCKER-2011]. No mathematical equation is evaluated.

    """
    return value


@_equation("EQ-VER-ODE-003")
def _definite(value: Interval) -> int:
    """Return the sign of an interval, or 0 if it contains zero.

    References:
        [EQ-VER-ODE-003]. The sign is read from the bounds.

    """
    return 1 if value.lo > 0.0 else -1 if value.hi < 0.0 else 0


@_equation("EQ-VER-ODE-003")
@_source("REF-TUCKER-2011", where=None, relation="background")
def _scan(
    integrator: _Integrator, step: _Step, section: _Section
) -> list[_Piece | int]:
    """Split a step into parts without a zero and monotone parts.

    Returns:
        In the order of time, the sign for a part in which the section function
        has no zero, and a :class:`_Piece` for a part in which it is strictly
        monotone along every solution.

    Raises:
        VerificationError: If some part is neither.

    Equation:
        [EQ-VER-ODE-003].

    References:
        [EQ-VER-ODE-003], [REF-TUCKER-2011].

    """
    n = integrator.size
    parts: list[_Piece | int] = []
    waiting = [(0.0, step.length)]
    while waiting:
        a, b = waiting.pop()
        span = _make(a, b)
        power = span ** (integrator.order + 1)
        tube = tuple(
            _polynomial(s, span) + power * r
            for s, r in zip(step.spread[:n], step.remainder[:n], strict=True)
        )
        sign = _definite(section.at(tube))
        if sign:
            parts.append(sign)
            continue
        speed = section.speed(step.time + span, tube)
        if _definite(speed):
            parts.append(
                _Piece(
                    step=step,
                    before=integrator.current,
                    frames=(integrator.matrix, integrator.turn, integrator.spread),
                    elapsed=integrator.elapsed,
                    first=a,
                    last=b,
                    tube=tube,
                    speed=speed,
                )
            )
            continue
        middle = 0.5 * (a + b)
        if b - a < step.length / 4096.0 or not a < middle < b:
            raise VerificationError(
                "a solution may touch the section without crossing it"
            )
        waiting.extend(((middle, b), (a, middle)))
    return parts


@_equation("EQ-VER-ODE-003")
@_source("REF-TUCKER-2011", where=None, relation="background")
def _land(
    integrator: _Integrator, run: Sequence[_Piece], section: _Section
) -> VerifiedCrossing:
    """Return the enclosure of the crossing inside a monotone run.

    The set is moved to the time at which its centre meets the section. The
    crossing of ``x`` then lies ``d = -g(x)/(g_x f)`` away. With a box ``B``
    that contains ``X + [0, d] f(B)`` in its interior every point of ``X`` has
    exactly one crossing in ``B``, and the map ``x -> P(x)`` onto the section has
    the derivative ``(I - f g_x'/(g_x f)) Phi`` there, with ``Phi`` the
    derivative of the flow over the short time ``d``.

    Raises:
        VerificationError: If no such box is found.

    Equation:
        [EQ-VER-ODE-003].

    References:
        [EQ-VER-ODE-003], [REF-TUCKER-2011].

    """

    @_equation("EQ-VER-ODE-003")
    def level(piece: _Piece, s: float) -> float:
        """Return the section function on the centre solution.

        References:
            [EQ-VER-ODE-003]. The Taylor polynomial is evaluated in doubles.

        """
        point = [
            _make(v.midpoint, v.midpoint)
            for v in (_polynomial(c, _make(s, s)) for c in piece.step.point)
        ]
        return section.at(point).midpoint

    chosen, moment = run[0], run[0].first
    for piece in run:
        low, high = level(piece, piece.first), level(piece, piece.last)
        if (low <= 0.0 <= high) or (high <= 0.0 <= low):
            a, b = piece.first, piece.last
            for _ in range(200):
                middle = 0.5 * (a + b)
                if not a < middle < b:
                    break
                value = level(piece, middle)
                if (value <= 0.0) == (low <= 0.0):
                    a = middle
                else:
                    b = middle
            chosen, moment = piece, 0.5 * (a + b)
            break
        if abs(high) < abs(level(chosen, moment)):
            chosen, moment = piece, piece.last

    # A copy of the integrator at the start of the chosen step is moved there.
    saved = (
        integrator.current,
        integrator.matrix,
        integrator.turn,
        integrator.spread,
    )
    integrator.current = chosen.before
    integrator.matrix, integrator.turn, integrator.spread = chosen.frames
    near, slope = integrator.moved(chosen.step, _make(moment, moment))
    total = None
    if integrator.derivative:
        integrator.matrix, integrator.turn, integrator.spread = integrator.turned(slope)
        total = integrator.total_derivative()
    (
        integrator.current,
        integrator.matrix,
        integrator.turn,
        integrator.spread,
    ) = saved
    # The set must be convex and contain its centre.
    near = replace(
        near,
        parameters=tuple(v.hull(0.0) for v in near.parameters),
        errors=tuple(v.hull(0.0) for v in near.errors),
    )
    start = chosen.step.time + _make(moment, moment)
    states = near.hull()
    levels = enclose_constant(near.image(section.value))
    field_ = integrator.program
    around = tuple(chosen.tube)
    speed = chosen.speed
    for piece in run:
        speed = speed.hull(piece.speed)
    delay = -(levels / speed)
    box = states
    for _ in range(8):
        slopes = _values(field_, [start + delay.hull(0.0), *around])
        box = tuple(
            (x + delay.hull(0.0) * v).inflate(0.1, 1e-300)
            for x, v in zip(states, slopes, strict=True)
        )
        try:
            clock = start + delay.hull(0.0).inflate(0.1, 1e-300)
            rate = section.speed(clock, box)
            if not _definite(rate):
                around = box
                continue
            again = -(levels / rate)
            slopes = _values(field_, [clock, *box])
            inner = tuple(
                x + again.hull(0.0) * v for x, v in zip(states, slopes, strict=True)
            )
        except (ValueError, ArithmeticError):
            break
        inside = (start + again.hull(0.0)).lo >= clock.lo and (
            start + again.hull(0.0)
        ).hi <= clock.hi
        if inside and all(
            a.interior_contains(b) for a, b in zip(box, inner, strict=True)
        ):
            return _project(
                integrator, near, total, start, again, inner, section
            )
        around, delay = box, again
    raise VerificationError("the crossing could not be enclosed; split the set")


@_equation("EQ-VER-ODE-003")
def _values(program: Program, point: Sequence[Interval]) -> list[Interval]:
    """Return the outputs of a program as intervals.

    References:
        [EQ-VER-ODE-003]. The program is run on intervals.

    """
    return [
        enclose_constant(v)
        for v in program.evaluate(point, constant=enclose_constant)
    ]


@_equation("EQ-VER-ODE-003")
@_source("REF-TUCKER-2011", where=None, relation="background")
def _project(
    integrator: _Integrator,
    near: FlowSet,
    total: IntervalMatrix | None,
    start: Interval,
    delay: Interval,
    box: IntervalVector,
    section: _Section,
) -> VerifiedCrossing:
    """Return the image of a set near the section under the crossing map.

    Equation:
        [EQ-VER-ODE-003].

    References:
        [EQ-VER-ODE-003], [REF-TUCKER-2011].

    """
    n = integrator.size
    clock = start + delay.hull(0.0)
    slopes = _values(integrator.program, [clock, *box])
    gradient = _values(section.gradient, box)
    rate = section.speed(clock, box)
    flat = _values(integrator.program.jacobian(range(1, n + 1)), [clock, *box])
    norm = matrix_norm([flat[n * i : n * (i + 1)] for i in range(n)])
    # |Phi - I| <= exp(|A| |d|) - 1 for the derivative over the time d.
    change: Interval = admath.expm1(Interval(norm) * delay.magnitude)  # type: ignore[arg-type,assignment]
    ball = _make(-change.hi, change.hi)
    projection = [
        [float(i == j) - slopes[i] * gradient[j] / rate for j in range(n)]
        for i in range(n)
    ]
    short = [[float(i == j) + ball for j in range(n)] for i in range(n)]
    slope = interval_product(projection, short)
    points = [_make(c, c) for c in near.centre]
    own = -(section.at(points) / rate)
    centre = [c + own * v for c, v in zip(points, slopes, strict=True)]
    time = start + delay
    return VerifiedCrossing(
        time=-time if integrator.backward else time,
        final=near.advanced(centre, slope),
        derivative=None if total is None else interval_product(slope, total),
        segments=tuple(integrator.segments),
    )


@_equation("EQ-VER-ODE-001")
@_equation("EQ-VER-ODE-002")
@_equation("EQ-VER-ODE-003")
@_source("REF-TUCKER-2011", where=None, relation="background")
def verified_crossing(
    rhs: Rhs,
    initial: Sequence[object] | FlowSet,
    section: Callable[[Sequence[Any]], Any],
    *,
    horizon: float,
    direction: int = 0,
    crossings: int = 1,
    start: float = 0.0,
    order: int = 20,
    tolerance: float = 1e-17,
    derivative: bool = False,
    max_steps: int = 10_000,
) -> VerifiedCrossing:
    """Enclose the crossing of a section by all solutions from a set.

    The proof covers that every solution crosses, that the crossing is
    transversal and that no earlier crossing was passed over. A crossing at
    the initial time, for a set that touches the section, is not counted.

    Args:
        rhs: ``f(t, x)``, as in :func:`verified_flow`.
        initial: Set of initial states.
        section: Function ``g(x)`` that is zero on the section.
        horizon: Longest time to search; negative for backward time.
        direction: ``1`` counts only crossings from negative to positive
            values of ``g`` in the direction of integration, ``-1`` the
            others, ``0`` all.
        crossings: Number of the crossing to return.
        start: Initial time.
        order: Order of the Taylor polynomial in time.
        tolerance: Relative remainder of one step.
        derivative: Also enclose the derivative of the crossing point.
        max_steps: Largest number of steps.

    Returns:
        Time, crossing points and derivative.

    Raises:
        VerificationError: If the crossing is not reached, or not proved to be
            transversal.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002], [EQ-VER-ODE-003].

    References:
        [EQ-VER-ODE-001], [EQ-VER-ODE-002], [EQ-VER-ODE-003],
        [REF-TUCKER-2011].

    """
    if direction not in (-1, 0, 1):
        raise ValueError("direction must be -1, 0 or 1")
    if horizon == 0.0 or not math.isfinite(horizon):
        raise ValueError("horizon must be finite and not zero")
    wanted = integer_at_least(crossings, "crossings")
    integrator = _Integrator(
        rhs, initial, start, order, tolerance, derivative, horizon < 0.0
    )
    surface = _Section(section, integrator)
    side = _definite(enclose_constant(integrator.current.image(surface.value)))
    run: list[_Piece] = []
    for _ in range(integer_at_least(max_steps, "max_steps")):
        left = abs(horizon) - float(integrator.elapsed)
        if left <= 0.0:
            break
        step = integrator.prepare(left)
        parts = _scan(integrator, step, surface)
        integrator.commit(
            step, _make(step.length, step.length), Fraction(step.length)
        )
        for part in parts:
            if isinstance(part, _Piece):
                if run and _definite(run[-1].speed) != _definite(part.speed):
                    raise VerificationError(
                        "a solution may touch the section without crossing it"
                    )
                run.append(part)
                continue
            if side == -part and direction in (0, part):
                wanted -= 1
                if wanted == 0:
                    return _land(integrator, run, surface)
            side, run = part, []
    raise VerificationError("the section was not crossed within the horizon")


@dataclass(frozen=True, slots=True)
class ShootingCertificate:
    """A proof that a boundary-value problem has exactly one solution nearby.

    Attributes:
        unknowns: The certificate of the zero in the space of the unknowns.
        initial: Enclosure of the initial state.
        duration: Enclosure of the length of the time span.

    References:
        [EQ-VER-ODE-004], [REF-RUMP-2010].

    """

    unknowns: ZeroCertificate
    initial: IntervalVector
    duration: Interval


@_equation("EQ-VER-ZERO-001")
@_equation("EQ-VER-ODE-004")
@_source("REF-RUMP-2010", where="Section 13", relation="background")
@_source("REF-TUCKER-2011", where=None, relation="background")
def verify_shooting(
    rhs: Rhs,
    guess: Sequence[float],
    *,
    initial: Callable[[Sequence[Any]], Sequence[Any]],
    duration: Callable[[Sequence[Any]], Any],
    residual: Callable[[Sequence[Any], Sequence[Any], Sequence[Any]], Sequence[Any]],
    start: float = 0.0,
    order: int = 20,
    tolerance: float = 1e-17,
) -> ShootingCertificate:
    """Prove that a boundary-value problem has a solution near a guess.

    The unknowns ``p`` determine the initial state and the time span. The
    operator of Krawczyk is applied to ``R(p) = residual(x(0), x(T), p)``, where
    the final state and its derivatives come from the validated integrator.
    The guess is refined by a Newton iteration first.

    Args:
        rhs: ``f(t, x)``, as in :func:`verified_flow`.
        guess: Approximate unknowns.
        initial: Initial state for given unknowns.
        duration: Length of the time span for given unknowns; positive.
        residual: ``len(guess)`` conditions on the initial state, the final
            state and the unknowns.
        start: Initial time.
        order: Order of the Taylor polynomial in time.
        tolerance: Relative remainder of one step.

    Returns:
        Enclosures of the unknowns, the initial state and the time span.

    Raises:
        VerificationError: If the proof fails.
        ValueError: If the shapes do not agree.

    Equation:
        [EQ-VER-ODE-004], [EQ-VER-ZERO-001].

    References:
        [EQ-VER-ODE-004], [EQ-VER-ZERO-001], [REF-RUMP-2010, Section 13],
        [REF-TUCKER-2011].

    """
    known_number(start, "start")
    m = len(guess)
    first = trace_program(lambda p: tuple(initial(p)), m)
    span = trace_program(lambda p: duration(p), m)
    n = len(first.outputs)
    conditions = trace_program(
        lambda z: tuple(residual(z[:n], z[n : 2 * n], z[2 * n :])), 2 * n + m
    )
    if len(conditions.outputs) != m:
        raise ValueError("one condition per unknown is needed")
    first_slope, span_slope = first.jacobian(), span.jacobian()
    condition_slope = conditions.jacobian()

    @_equation("EQ-VER-ODE-004")
    def scaled(s: Any, y: Sequence[Any]) -> list[Any]:
        """Return the equation on the unit interval with the span as a state.

        References:
            [EQ-VER-ODE-004]. ``dx/ds = T f(t0 + s T, x)`` is evaluated.

        """
        slopes = rhs(start + s * y[n], y[:n])
        return [y[n] * v for v in slopes] + [0.0 * y[n]]

    @_equation("EQ-VER-ODE-004")
    def shoot(
        p: Sequence[Interval], derivative: bool
    ) -> tuple[IntervalVector, IntervalVector, IntervalMatrix | None]:
        """Return the two end states and the derivative of the flow.

        References:
            [EQ-VER-ODE-004]. One validated integration is made.

        """
        begin = tuple(_values(first, p))
        flow = verified_flow(
            scaled,
            [*begin, *_values(span, p)],
            1.0,
            order=order,
            tolerance=tolerance,
            derivative=derivative,
        )
        return begin, flow.state[:n], flow.derivative

    @_equation("EQ-VER-ODE-004")
    def value(p: Sequence[Interval]) -> list[Interval]:
        """Return the conditions for the unknowns in a box.

        References:
            [EQ-VER-ODE-004]. The residual is evaluated.

        """
        begin, end, _ = shoot(p, False)
        return _values(conditions, [*begin, *end, *p])

    @_equation("EQ-VER-ODE-004")
    def slope(p: Sequence[Interval]) -> list[list[Interval]]:
        """Return the derivatives of the conditions by the chain rule.

        References:
            [EQ-VER-ODE-004]. The products of the derivatives are formed.

        """
        begin, end, flow = shoot(p, True)
        if flow is None:  # pragma: no cover - derivatives were requested
            raise VerificationError("no derivatives")
        flat = _values(first_slope, p)
        to_start = [flat[m * i : m * (i + 1)] for i in range(n)]
        to_start.append(_values(span_slope, p))
        to_end = interval_product(flow, to_start)
        flat = _values(condition_slope, [*begin, *end, *p])
        width = 2 * n + m
        rows = []
        for i in range(m):
            row = flat[width * i : width * (i + 1)]
            rows.append(
                [
                    interval_dot([to_start[k][j] for k in range(n)], row[:n])
                    + interval_dot([to_end[k][j] for k in range(n)], row[n : 2 * n])
                    + row[2 * n + j]
                    for j in range(m)
                ]
            )
        return rows

    centre = _refined(
        TaylorFlow(scaled, n + 1, order=order),
        [float(v) for v in guess],
        (first, span, conditions),
        (first_slope, span_slope, condition_slope),
    )
    certificate = prove_zero(value, slope, centre)
    box = certificate.box
    return ShootingCertificate(
        unknowns=certificate,
        initial=tuple(_values(first, box)),
        duration=_values(span, box)[0],
    )


@_equation("EQ-VER-ODE-004")
@_source("REF-RUMP-2010", where="Section 13", relation="background")
def _refined(
    flow: TaylorFlow,
    guess: list[float],
    maps: tuple[Program, Program, Program],
    slopes: tuple[Program, Program, Program],
) -> list[float]:
    """Return the guess after Newton steps in floating point.

    Args:
        flow: The equation on the unit interval with the span as last state.
        guess: Approximate unknowns.
        maps: Programs of the initial state, the span and the conditions.
        slopes: Programs of their derivatives.

    Equation:
        [EQ-VER-ODE-004].

    References:
        [EQ-VER-ODE-004], [REF-RUMP-2010, Section 13].

    """
    m, n = len(guess), flow.dimension - 1
    centre, smallest = guess, math.inf
    for _ in range(20):
        try:
            begin = [float(v) for v in maps[0].evaluate(centre)]
            length = float(maps[1].evaluate(centre)[0])
            run = flow.integrate([*begin, length], 1.0, derivative=True, dense=False)
            end = list(run.final[:n])
            rest = [float(v) for v in maps[2].evaluate([*begin, *end, *centre])]
            flat = [float(v) for v in slopes[0].evaluate(centre)]
            to_start = [flat[m * i : m * (i + 1)] for i in range(n)]
            to_start.append([float(v) for v in slopes[1].evaluate(centre)])
            columns = list(zip(*to_start, strict=True))
            to_end = [
                [math.fsum(map(mul, row, column)) for column in columns]
                for row in run.derivative or ()
            ]
            flat = [float(v) for v in slopes[2].evaluate([*begin, *end, *centre])]
            width = 2 * n + m
            rows = [flat[width * i : width * (i + 1)] for i in range(m)]
            matrix = [
                [
                    math.fsum(
                        [
                            *(row[k] * to_start[k][j] for k in range(n)),
                            *(row[n + k] * to_end[k][j] for k in range(n)),
                            row[2 * n + j],
                        ]
                    )
                    for j in range(m)
                ]
                for row in rows
            ]
            inverse = approximate_inverse(matrix)
        except (ArithmeticError, ValueError):
            break
        move = [math.fsum(map(mul, row, rest)) for row in inverse]
        size = max(
            abs(d) / max(abs(c), 1e-3 * (abs(g) or 1.0))
            for d, c, g in zip(move, centre, guess, strict=True)
        )
        if not size < smallest:
            break
        centre = [c - d for c, d in zip(centre, move, strict=True)]
        smallest = size
        if size < 1e-15:
            break
    return centre


@dataclass(frozen=True, slots=True)
class PeriodicOrbitCertificate:
    """A proof that a periodic orbit exists.

    Attributes:
        state: Enclosure of the point of the orbit on the section through the
            guess.
        period: Enclosure of the period.
        monodromy: Enclosure of the derivative of the flow over one period.
        multipliers: Enclosures of the simple Floquet multipliers that could be
            proved, by decreasing modulus.
        certificate: The certificate of the zero.

    References:
        [EQ-VER-ODE-004], [EQ-VER-LIN-003].

    """

    state: IntervalVector
    period: Interval
    monodromy: IntervalMatrix
    multipliers: tuple[VerifiedEigenpair, ...]
    certificate: ZeroCertificate


@_equation("EQ-VER-LIN-003")
@_equation("EQ-VER-ODE-004")
@_source("REF-TUCKER-2011", where=None, relation="background")
def verify_periodic_orbit(
    rhs: Rhs,
    state: Sequence[float],
    period: float,
    *,
    order: int = 20,
    tolerance: float = 1e-17,
) -> PeriodicOrbitCertificate:
    """Prove that an autonomous equation has a periodic orbit near a guess.

    The unknowns are the initial state on the plane through ``state`` normal to
    the velocity there, and the period. The proof needs an isolated orbit: with
    a conserved quantity the orbits form families and the test must fail. Use
    :func:`verify_shooting` with a condition that selects the member then.

    Args:
        rhs: ``f(t, x)`` without explicit time.
        state: Approximate point of the orbit.
        period: Approximate period.
        order: Order of the Taylor polynomial in time.
        tolerance: Relative remainder of one step.

    Returns:
        Enclosures of the orbit, its period and its Floquet multipliers.

    Raises:
        VerificationError: If the proof fails.
        ValueError: If the right-hand side depends on time.

    Equation:
        [EQ-VER-ODE-004], [EQ-VER-LIN-003].

    References:
        [EQ-VER-ODE-004], [EQ-VER-LIN-003], [REF-TUCKER-2011].

    """
    n = len(state)
    program = trace_program(lambda z: rhs(z[0], z[1:]), n + 1)
    graph = program.graph
    if any(
        graph.names[v] == "input" and graph.data[v] == 0
        for v in graph.live(program.outputs)
    ):
        raise ValueError("a periodic orbit needs an equation without explicit time")
    centre = [float(v) for v in state]
    velocity = [float(v) for v in program.evaluate([0.0, *centre])]
    scale = math.sqrt(math.fsum(v * v for v in velocity))
    if scale == 0.0:
        raise ValueError("the state is an equilibrium")
    normal = [v / scale for v in velocity]

    @_equation("EQ-VER-ODE-004")
    def closure(
        begin: Sequence[Any], end: Sequence[Any], _: Sequence[Any]
    ) -> list[Any]:
        """Return the closing conditions and the phase condition.

        References:
            [EQ-VER-ODE-004]. The residual of a periodic orbit is evaluated.

        """
        phase = admath.fsum(
            [q * (b - c) for q, b, c in zip(normal, begin, centre, strict=True)]
        )
        return [*(e - b for e, b in zip(end, begin, strict=True)), phase]

    proof = verify_shooting(
        rhs,
        [*centre, positive_real(period, "period")],
        initial=lambda p: p[:n],
        duration=lambda p: p[n],
        residual=closure,
        order=order,
        tolerance=tolerance,
    )
    flow = verified_flow(
        rhs,
        proof.initial,
        proof.duration,
        order=order,
        tolerance=tolerance,
        derivative=True,
    )
    if flow.derivative is None:  # pragma: no cover - derivatives were requested
        raise VerificationError("no derivatives")
    values, vectors = eigen_nonsymmetric(midpoints(flow.derivative))
    pairs = []
    for value, vector in zip(values, vectors, strict=True):
        if value.imag < 0.0:
            continue
        try:
            pairs.append(verified_eigenpair(flow.derivative, value, vector))
        except (VerificationError, ValueError):
            continue
    return PeriodicOrbitCertificate(
        state=proof.initial,
        period=proof.duration,
        monodromy=flow.derivative,
        multipliers=tuple(pairs),
        certificate=proof.unknowns,
    )
