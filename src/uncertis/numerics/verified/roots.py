"""Zeros of nonlinear systems, proved to exist, to be unique and to be all.

A Newton iteration returns a point with a small residual. Whether an exact zero
is near it, and whether there are others, is a separate question that interval
arithmetic can settle. :func:`verify_zero` encloses one zero by the operator

``K(X) = -R f(c) + (I - R J(c + X)) X``

with an approximate inverse ``R`` of the Jacobian: if ``K(X)`` lies in the
interior of ``X``, the box ``c + X`` holds exactly one zero ([EQ-VER-ZERO-001]).
:func:`find_all_zeros` combines this test with bisection and with the exclusion
of boxes whose image does not contain zero ([EQ-VER-ZERO-002]). When it ends
without undecided boxes, the list is complete: a proof that the system has
these solutions in the search box and no other.

Main entry points:
    ``verify_zero`` and ``ZeroCertificate``.
    ``find_all_zeros`` and ``ZeroSearch``.

Assumptions:
    The function has as many values as variables, is differentiable on the box
    and is written with operators and :class:`~uncertis.numerics.admath`; it is
    recorded once and must not branch on its variables.

Common pitfalls:
    - A multiple zero cannot be proved by these tests, because its Jacobian is
      singular; it stays in ``undecided``.
    - The work grows quickly with the number of variables. Systems of a few
      variables with a moderate box are the intended use.

References:
    [EQ-VER-ZERO-001], [EQ-VER-ZERO-002], [REF-KRAWCZYK-1969],
    [REF-RUMP-2010], [REF-MOORE-KEARFOTT-CLOUD-2009].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.verified.interval import (
    Interval,
    _coerce,
    _make,
    as_box,
    extended_quotient,
)
from uncertis.numerics.verified.matrix import (
    _TRIES,
    IntervalVector,
    VerificationError,
    _defect,
    approximate_inverse,
    interval_dot,
    interval_product,
    midpoints,
)

__all__ = ["ZeroCertificate", "ZeroSearch", "find_all_zeros", "verify_zero"]


@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def enclose_constant(value: Any) -> Interval:
    """Return a constant of a recorded program as an interval.

    References:
        [REF-MOORE-KEARFOTT-CLOUD-2009]. No mathematical equation is evaluated.

    """
    result = _coerce(value)
    if result is None:
        raise TypeError(f"{type(value).__name__} constant has no interval enclosure")
    return result


class IntervalSystem:
    """A recorded map with interval enclosures of its values and derivatives.

    References:
        [EQ-VER-INT-001], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """

    __slots__ = ("columns", "dimension", "jacobian_program", "program", "rows")

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def __init__(
        self, function: Callable[[tuple[Any, ...]], Any] | Program, dimension: int
    ) -> None:
        """Record the function and its Jacobian.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        self.program = (
            function
            if isinstance(function, Program)
            else trace_program(function, dimension)
        )
        if self.program.dimension != dimension:
            raise ValueError("the program has another number of variables")
        self.jacobian_program = self.program.jacobian()
        self.rows = len(self.program.outputs)
        self.columns = self.dimension = dimension

    @_equation("EQ-VER-INT-001")
    def value(self, box: Sequence[Interval]) -> IntervalVector:
        """Return an enclosure of the values on a box.

        References:
            [EQ-VER-INT-001]. The program is run on intervals.

        """
        values = self.program.evaluate(box, constant=enclose_constant)
        return tuple(enclose_constant(v) for v in values)

    @_equation("EQ-VER-INT-001")
    def jacobian(self, box: Sequence[Interval]) -> tuple[IntervalVector, ...]:
        """Return an enclosure of all Jacobian matrices on a box.

        References:
            [EQ-VER-INT-001]. The program of the derivative is run on intervals.

        """
        flat = self.jacobian_program.evaluate(box, constant=enclose_constant)
        n = self.columns
        return tuple(
            tuple(enclose_constant(v) for v in flat[n * i : n * (i + 1)])
            for i in range(self.rows)
        )

    @_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
    def refine(self, point: Sequence[float], steps: int = 50) -> list[float]:
        """Return the end of a Newton iteration in floating point.

        References:
            [REF-MOORE-KEARFOTT-CLOUD-2009]. No equation is evaluated.

        """
        x = list(point)
        n = self.dimension
        best, smallest = x, math.inf
        for _ in range(steps):
            try:
                f = [float(v) for v in self.program.evaluate(x)]
                flat = [float(v) for v in self.jacobian_program.evaluate(x)]
                rows = [flat[n * i : n * (i + 1)] for i in range(n)]
                inverse = approximate_inverse(rows)
            except (ArithmeticError, ValueError):
                break
            step = [sum(r * v for r, v in zip(row, f, strict=True)) for row in inverse]
            size = max(
                abs(s) / max(abs(c), 1e-300) for s, c in zip(step, x, strict=True)
            )
            change = max(map(abs, step))
            if not math.isfinite(change) or change >= smallest:
                break
            x = [c - s for c, s in zip(x, step, strict=True)]
            best, smallest = x, change
            if size < 1e-15:
                break
        return best


@dataclass(frozen=True, slots=True)
class ZeroCertificate:
    """A proof that a system has exactly one zero in a box.

    Attributes:
        box: Enclosure of the zero.
        unique_in: A larger box in which there is no other zero.
        iterations: Number of applications of the operator.

    References:
        [EQ-VER-ZERO-001], [REF-RUMP-2010].

    """

    box: IntervalVector
    unique_in: IntervalVector
    iterations: int

    @property
    @_source("REF-RUMP-2010", where=None, relation="background")
    def midpoint(self) -> tuple[float, ...]:
        """Return the centre of the enclosure.

        References:
            [REF-RUMP-2010]. No mathematical equation is evaluated.

        """
        return tuple(v.midpoint for v in self.box)

    @property
    @_source("REF-RUMP-2010", where=None, relation="background")
    def width(self) -> float:
        """Return the largest width of the enclosure.

        References:
            [REF-RUMP-2010]. No mathematical equation is evaluated.

        """
        return max(v.width for v in self.box)


@_equation("EQ-VER-ZERO-001")
@_source("REF-KRAWCZYK-1969", where=None, relation="background")
@_source("REF-RUMP-2010", where="Section 13", relation="background")
def prove_zero(
    value: Callable[[Sequence[Interval]], Sequence[Interval]],
    jacobian: Callable[[Sequence[Interval]], Sequence[Sequence[Interval]]],
    centre: Sequence[float],
    *,
    widen: float = 0.0,
) -> ZeroCertificate:
    """Apply the operator of Krawczyk until a box is mapped into itself.

    Args:
        value: Enclosure of the function at a point or on a box.
        jacobian: Enclosure of its derivatives on a box.
        centre: An approximate zero.
        widen: Radius that is tried first for the region of uniqueness.

    Returns:
        The certificate.

    Raises:
        VerificationError: If no box is mapped into its interior.

    Equation:
        [EQ-VER-ZERO-001].

    References:
        [EQ-VER-ZERO-001], [REF-KRAWCZYK-1969], [REF-RUMP-2010, Section 13].

    """
    points = [_make(c, c) for c in centre]
    inverse = approximate_inverse(midpoints(jacobian(points)))
    start = [-interval_dot(row, value(points)) for row in inverse]

    @_equation("EQ-VER-ZERO-001")
    def image(shift: Sequence[Interval]) -> tuple[Interval, ...]:
        """Return ``-R f(c) + (I - R J(c + X)) X``.

        The mean-value form needs the derivatives on the segments from ``c`` to
        all points of ``c + X``, so ``c`` itself is added to the box.

        References:
            [EQ-VER-ZERO-001]. The operator is evaluated.

        """
        slope = jacobian([c + s.hull(0.0) for c, s in zip(points, shift, strict=True)])
        defect = _defect(inverse, slope)
        return tuple(
            z + interval_dot(row, shift) for z, row in zip(start, defect, strict=True)
        )

    unique: Sequence[Interval] | None = None
    radius = widen
    # In small units the region is small too, so it shrinks until it meets the zero.
    for _ in range(100 if widen > 0.0 else 0):
        reach = [radius * max(abs(c), 1.0) for c in centre]
        if all(r <= v.magnitude for r, v in zip(reach, start, strict=True)):
            break
        region = [_make(-r, r) for r in reach]
        try:
            inside = image(region)
        except (ValueError, ArithmeticError):
            radius *= 0.25
            continue
        if all(a.interior_contains(b) for a, b in zip(region, inside, strict=True)):
            unique = region
            break
        radius *= 0.25
    box = tuple(start)
    for count in range(1, _TRIES + 1):
        larger = tuple(v.inflate(0.1, 1e-300) for v in box)
        try:
            box = image(larger)
        except (ValueError, ArithmeticError) as error:
            raise VerificationError(
                f"the function is not defined nearby: {error}"
            ) from None
        if any(math.isinf(v.magnitude) for v in larger):
            break
        if all(a.interior_contains(b) for a, b in zip(larger, box, strict=True)):
            # The wide region counts only if it holds the box of the zero.
            around: Sequence[Interval] = larger
            if unique is not None and all(
                a.contains(b) for a, b in zip(unique, larger, strict=True)
            ):
                around = unique
            return ZeroCertificate(
                box=tuple(c + v for c, v in zip(points, box, strict=True)),
                unique_in=tuple(c + v for c, v in zip(points, around, strict=True)),
                iterations=count,
            )
    raise VerificationError(
        "no zero could be proved near the given point; the Jacobian may be singular"
    )


@_equation("EQ-VER-ZERO-001")
@_source("REF-KRAWCZYK-1969", where=None, relation="background")
@_source("REF-RUMP-2010", where="Section 13", relation="background")
def verify_zero(
    function: Callable[[tuple[Any, ...]], Any], guess: Sequence[float]
) -> ZeroCertificate:
    """Prove that a square nonlinear system has a zero near a point.

    Args:
        function: ``n`` values of ``n`` variables. Interval constants are
            allowed; the statement then holds for every value inside them.
        guess: A point near the zero; it is refined by a Newton iteration
            first.

    Returns:
        Enclosures of the zero and of a region without a second one.

    Raises:
        VerificationError: If the proof fails.
        ValueError: If the numbers of values and variables differ.

    Equation:
        [EQ-VER-ZERO-001].

    References:
        [EQ-VER-ZERO-001], [REF-KRAWCZYK-1969], [REF-RUMP-2010, Section 13].

    """
    point = [float(v) for v in guess]
    system = IntervalSystem(function, len(point))
    if system.rows != system.columns:
        raise ValueError("verify_zero needs as many values as variables")
    centre = system.refine(point)
    return prove_zero(system.value, system.jacobian, centre, widen=1e-2)


@dataclass(frozen=True, slots=True)
class ZeroSearch:
    """All zeros of a system in a box, with the boxes that stayed open.

    Attributes:
        zeros: One certificate per zero, ordered by position.
        on_boundary: Certificates of zeros whose enclosure touches the boundary
            of the search box, so that it is open on which side they lie.
        undecided: Boxes that hold an unknown number of zeros.
        boxes_examined: Number of boxes taken from the list.

    References:
        [EQ-VER-ZERO-002], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """

    zeros: tuple[ZeroCertificate, ...]
    on_boundary: tuple[ZeroCertificate, ...]
    undecided: tuple[IntervalVector, ...]
    boxes_examined: int

    @property
    @_equation("EQ-VER-ZERO-002")
    def complete(self) -> bool:
        """Tell whether the number of zeros in the box is proved.

        References:
            [EQ-VER-ZERO-002]. No open box is left.

        """
        return not self.undecided and not self.on_boundary


@_equation("EQ-VER-ZERO-002")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _newton_box(
    system: IntervalSystem, box: IntervalVector
) -> tuple[list[IntervalVector], bool]:
    """Apply one interval Newton step to a box.

    Returns:
        The boxes that can still hold a zero (none, one, or two around a gap)
        and whether exactly one zero is proved in the box.

    Equation:
        [EQ-VER-ZERO-002].

    References:
        [EQ-VER-ZERO-002], [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    n = system.dimension
    slope = system.jacobian(box)
    centre = [_make(v.midpoint, v.midpoint) for v in box]
    try:
        inverse = approximate_inverse(midpoints(slope))
    except VerificationError:
        return [box], False
    matrix = interval_product(inverse, slope)
    value = system.value(centre)
    shifted = [interval_dot(row, value) for row in inverse]
    current = list(box)
    inside = True
    gap: tuple[int, list[Interval]] | None = None
    for i in range(n):
        rest = shifted[i]
        for j in range(n):
            if j != i:
                rest = rest + matrix[i][j] * (current[j] - centre[j])
        pieces = []
        for quotient in extended_quotient(-rest, matrix[i][i]):
            part = (centre[i] + quotient).intersection(current[i])
            if part is not None:
                pieces.append(part)
        if not pieces:
            return [], False
        if len(pieces) == 2:
            inside = False
            gap = gap or (i, pieces)
            continue
        inside = inside and box[i].interior_contains(pieces[0])
        current[i] = pieces[0]
    if gap is None:
        return [tuple(current)], inside
    i, pieces = gap
    return [(*current[:i], piece, *current[i + 1 :]) for piece in pieces], False


@_equation("EQ-VER-ZERO-001")
@_equation("EQ-VER-ZERO-002")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def find_all_zeros(
    function: Callable[[tuple[Any, ...]], Any],
    box: Sequence[object],
    *,
    tolerance: float = 1e-8,
    max_boxes: int = 200_000,
) -> ZeroSearch:
    """Find every zero of a square nonlinear system in a box, with proof.

    Args:
        function: ``n`` values of ``n`` variables.
        box: One interval or ``(lo, hi)`` pair per variable.
        tolerance: Boxes narrower than this in every direction, relative to ``|x|``
            or to a tenth of the side of the whole box, at most one, are given up as
            undecided.
        max_boxes: Largest number of boxes to examine.

    Returns:
        The zeros with their enclosures. ``complete`` tells whether the list is
        proved to hold all of them.

    Raises:
        ValueError: If the numbers of values and variables differ, or the box is
            unbounded.

    Equation:
        [EQ-VER-ZERO-001], [EQ-VER-ZERO-002].

    References:
        [EQ-VER-ZERO-001], [EQ-VER-ZERO-002],
        [REF-MOORE-KEARFOTT-CLOUD-2009].

    """
    whole = as_box(box)
    if any(math.isinf(v.lo) or math.isinf(v.hi) for v in whole):
        raise ValueError("the search box must be bounded")
    system = IntervalSystem(function, len(whole))
    if system.rows != system.columns:
        raise ValueError("find_all_zeros needs as many values as variables")
    small = positive_real(tolerance, "tolerance")
    limit = integer_at_least(max_boxes, "max_boxes")
    found: list[ZeroCertificate] = []
    undecided: list[IntervalVector] = []
    waiting: list[IntervalVector] = [whole]
    examined = 0
    sides = [v.width or 1.0 for v in whole]

    @_equation("EQ-VER-ZERO-002")
    def sizes(candidate: IntervalVector) -> list[float]:
        """Return the size by which each width is measured.

        References:
            [EQ-VER-ZERO-002]. The variables can have different units.

        """
        return [
            max(min(1.0, 0.1 * side), v.magnitude)
            for side, v in zip(sides, candidate, strict=True)
        ]

    @_equation("EQ-VER-ZERO-002")
    def settled(candidate: IntervalVector) -> bool:
        """Tell whether a box lies where one known zero is the only one.

        References:
            [EQ-VER-ZERO-002]. Regions of uniqueness are compared.

        """
        return any(
            all(u.contains(v) for u, v in zip(z.unique_in, candidate, strict=True))
            for z in found
        )

    @_equation("EQ-VER-ZERO-001")
    def register(candidate: IntervalVector) -> None:
        """Try to prove a zero near the centre of a box and keep a new one.

        References:
            [EQ-VER-ZERO-001]. The operator of Krawczyk is applied.

        """
        middle = system.refine([v.midpoint for v in candidate])
        reach = [
            max(4.0 * v.width, 1e-6 * size)
            for v, size in zip(candidate, sizes(candidate), strict=True)
        ]
        if any(
            not math.isfinite(m) or abs(m - v.midpoint) > r
            for m, v, r in zip(middle, candidate, reach, strict=True)
        ):
            return
        try:
            proof = prove_zero(system.value, system.jacobian, middle, widen=0.1)
        except (VerificationError, ValueError, ArithmeticError):
            return
        if not settled(proof.box):
            found.append(proof)

    while waiting and examined < limit:
        candidate = waiting.pop()
        examined += 1
        if settled(candidate):
            continue
        try:
            value = system.value(candidate)
            if any(not v.contains(0.0) for v in value):
                continue
            parts, unique = _newton_box(system, candidate)
        except (ValueError, ArithmeticError):
            parts, unique = [candidate], False
        if not parts:
            continue
        if unique:
            register(parts[0])
            if settled(parts[0]):
                continue
        before = max(v.width / a for v, a in zip(candidate, sides, strict=True))
        for part in parts:
            width = max(v.width / a for v, a in zip(part, sizes(part), strict=True))
            if width <= small:
                register(part)
                if not settled(part):
                    undecided.append(part)
                continue
            shares = [v.width / a for v, a in zip(part, sides, strict=True)]
            if len(parts) == 1 and max(shares) > 0.6 * before:
                if width < 1e-2:
                    register(part)
                    if settled(part):
                        continue
                k = shares.index(max(shares))
                lower, upper = part[k].bisect()
                waiting.append((*part[:k], upper, *part[k + 1 :]))
                waiting.append((*part[:k], lower, *part[k + 1 :]))
            else:
                waiting.append(part)
    undecided.extend(waiting)
    inside, boundary = [], []
    for proof in found:
        if all(w.contains(v) for w, v in zip(whole, proof.box, strict=True)):
            inside.append(proof)
        elif all(w.intersection(v) for w, v in zip(whole, proof.box, strict=True)):
            boundary.append(proof)
    inside.sort(key=lambda z: z.midpoint)
    return ZeroSearch(tuple(inside), tuple(boundary), tuple(undecided), examined)
