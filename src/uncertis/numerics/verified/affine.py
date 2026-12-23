"""Affine forms and zonotopes: enclosures that remember dependence.

Interval arithmetic treats two occurrences of a quantity as unrelated. An
:class:`AffineForm` writes a quantity as

``x = c + a_1 e_1 + ... + a_k e_k + r e``, with every ``e`` in ``[-1, 1]``,

where the noise symbols ``e_i`` are shared between quantities that come from
the same source ([EQ-VER-AFF-001]). Differences of related quantities then
cancel: ``x - x`` is zero. The symbol ``e`` with coefficient ``r`` is private and
collects rounding and linearization errors.

Several forms over the same symbols describe a :class:`Zonotope`, a centrally
symmetric polytope ``{c + G e}``. Zonotopes are mapped exactly by matrices and
added exactly, which makes them the usual sets for reachability of linear
systems with bounded inputs ([EQ-VER-ZON-001]);
:func:`linear_reachable_sets` computes such tubes.

Main entry points:
    ``AffineForm``: arithmetic and the functions of
        :class:`~uncertis.numerics.admath`.
    ``Zonotope``: ``linear_map``, ``minkowski_sum``, ``interval_hull``,
        ``support``, ``reduce``.
    ``linear_reachable_sets``.

Assumptions:
    Coefficients are doubles; the rounding error of every operation is bounded
    and added to the private term, so the enclosure is proved.

Common pitfalls:
    - A nonlinear function is replaced by a line plus an error that grows with
      the square of the radius. Wide forms of strongly curved functions can be
      worse than intervals; intersect both when in doubt.
    - A noise symbol belongs to one ``AffineForm.from_interval`` call. Two calls
      for the same physical quantity create two unrelated quantities.

References:
    [EQ-VER-AFF-001], [EQ-VER-ZON-001], [REF-DEFIGUEIREDO-STOLFI-2004],
    [REF-GIRARD-2005].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    _TapeOperand,
    admath,
)
from uncertis.numerics.autodiff.graph import UNARY_FUNCTIONS, Program, trace_program
from uncertis.numerics.autodiff.recurrences import univariate_coefficients
from uncertis.numerics.verified.interval import _RULES, Interval, _coerce, _make
from uncertis.numerics.verified.matrix import (
    IntervalMatrix,
    interval_dot,
    interval_matrix,
    interval_product,
    matrix_norm,
)
from uncertis.numerics.verified.roots import enclose_constant

__all__ = ["AffineForm", "Zonotope", "linear_reachable_sets"]

_UNIT: Final = 2.0**-53
_TINY: Final = 5e-324
_SYMBOLS = itertools.count(1)


@_source("REF-RUMP-2010", where=None, relation="background")
def _upward(value: float, operations: int) -> float:
    """Return a bound of a sum of positive terms computed in floating point.

    Every operation has a relative error of at most ``2**-53``, so ``n``
    operations are covered by the factor ``1 + (n + 2) 2**-52``.

    References:
        [REF-RUMP-2010]. No mathematical equation is evaluated.

    """
    return value * (1.0 + (operations + 3) * 2.0 * _UNIT) + _TINY


@lru_cache(maxsize=256)
@_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
def scalar_program(name: str, exponent: float | None = None) -> Program:
    """Return the recorded program of a function of one variable.

    Args:
        name: An ``admath`` name, ``"reciprocal"`` or ``"power"``.
        exponent: Exponent of the power.

    References:
        [REF-DEFIGUEIREDO-STOLFI-2004]. No mathematical equation is evaluated.

    """
    if name == "reciprocal":
        return trace_program(lambda x: 1 / x[0], 1)
    if name == "power":
        return trace_program(lambda x: x[0] ** exponent, 1)
    return trace_program(lambda x: getattr(admath, name)(x[0]), 1)


class AffineForm(_TapeOperand):
    """A quantity ``c + sum_i a_i e_i + r e`` with symbols in ``[-1, 1]``.

    Args:
        centre: The number ``c``.
        terms: Coefficients of the shared noise symbols by their number.
        error: The coefficient ``r >= 0`` of the private symbol.

    References:
        [EQ-VER-AFF-001], [REF-DEFIGUEIREDO-STOLFI-2004].

    """

    __slots__ = ("centre", "error", "terms")

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __init__(
        self, centre: float, terms: dict[int, float] | None = None, error: float = 0.0
    ) -> None:
        """Store the coefficients.

        Raises:
            ValueError: If a coefficient is not finite or the error is
                negative.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        self.centre = float(centre)
        self.terms = {k: float(v) for k, v in (terms or {}).items() if v != 0.0}
        self.error = float(error)
        if not self.error >= 0.0 or not math.isfinite(
            self.centre + self.error + sum(map(abs, self.terms.values()))
        ):
            raise ValueError("an affine form needs finite coefficients and error >= 0")

    @classmethod
    @_equation("EQ-VER-AFF-001")
    def from_interval(cls, interval: object) -> AffineForm:
        """Return a form with one new symbol that covers an interval.

        References:
            [EQ-VER-AFF-001]. The centre and the radius are evaluated.

        """
        operand = _coerce(interval)
        if operand is None:
            raise TypeError("from_interval needs a number or an Interval")
        radius = operand.radius
        return cls(operand.midpoint, {next(_SYMBOLS): radius} if radius else {})

    @property
    @_equation("EQ-VER-AFF-001")
    def radius(self) -> float:
        """Return an upper bound of the distance from the centre.

        References:
            [EQ-VER-AFF-001]. The absolute coefficients are added.

        """
        total = sum(map(abs, self.terms.values())) + self.error
        return 0.0 if total == 0.0 else _upward(total, len(self.terms) + 1)

    @property
    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def value(self) -> float:  # type: ignore[override]
        """Return the centre, which the predicates of ``admath`` read.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return self.centre

    @_equation("EQ-VER-AFF-001")
    def to_interval(self) -> Interval:
        """Return the smallest interval that this form proves.

        References:
            [EQ-VER-AFF-001]. The centre and the radius are added.

        """
        radius = self.radius
        return Interval(self.centre) + _make(-radius, radius)

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def _nonzero(self) -> bool:
        """Tell whether any coefficient differs from zero.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return self.centre != 0.0 or self.error != 0.0 or bool(self.terms)

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def _operand(self, other: object) -> AffineForm | None:
        """Return a number, an interval or a form as a form.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        if isinstance(other, AffineForm):
            return other
        operand = _coerce(other)
        if operand is None:
            return None
        return AffineForm(operand.midpoint, {}, operand.radius)

    @_equation("EQ-VER-AFF-001")
    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def _combine(self, a: float, other: AffineForm, b: float) -> AffineForm:
        """Return ``a self + b other`` with the rounding error in the private term.

        Equation:
            [EQ-VER-AFF-001].

        References:
            [EQ-VER-AFF-001], [REF-DEFIGUEIREDO-STOLFI-2004].

        """
        size = 0.0
        lost = 0.0
        # A product of numbers that are not zero can still be stored as zero.
        rounded = False

        @_equation("EQ-VER-AFF-001")
        def add(u: float, v: float) -> float:
            """Return ``u + v`` and note the exact error of the sum.

            References:
                [EQ-VER-AFF-001]. One coefficient is evaluated.

            """
            nonlocal lost
            total = u + v
            back = total - u
            lost += abs((u - (total - back)) + (v - back))
            return total

        first, second = a * self.centre, b * other.centre
        centre = add(first, second)
        if abs(a) == 1.0:
            terms = {k: v if a > 0.0 else -v for k, v in self.terms.items()}
        else:
            terms = {k: a * v for k, v in self.terms.items()}
            size += abs(first) + sum(map(abs, terms.values()))
            rounded = a != 0.0 and self._nonzero()
        for k, v in other.terms.items():
            part = b * v
            terms[k] = add(terms[k], part) if k in terms else part
        if abs(b) != 1.0:
            size += abs(second) + abs(b) * sum(map(abs, other.terms.values()))
            rounded = rounded or (b != 0.0 and other._nonzero())
        # The products are rounded unless the factor is one.
        error = abs(a) * self.error + abs(b) * other.error + lost + _UNIT * size
        if error == 0.0 and not rounded:
            return AffineForm(centre, terms)
        count = len(terms) + 4
        return AffineForm(centre, terms, _upward(error, 2 * count) + count * _TINY)

    @_equation("EQ-VER-AFF-001")
    def __add__(self, other: object) -> AffineForm:
        """Return the sum.

        References:
            [EQ-VER-AFF-001]. The coefficients are added.

        """
        operand = self._operand(other)
        return NotImplemented if operand is None else self._combine(1.0, operand, 1.0)

    __radd__ = __add__

    @_equation("EQ-VER-AFF-001")
    def __neg__(self) -> AffineForm:
        """Return the negative, which is exact.

        References:
            [EQ-VER-AFF-001]. The coefficients change their sign.

        """
        return AffineForm(
            -self.centre, {k: -v for k, v in self.terms.items()}, self.error
        )

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __pos__(self) -> AffineForm:
        """Return the form itself.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return self

    @_equation("EQ-VER-AFF-001")
    def __sub__(self, other: object) -> AffineForm:
        """Return the difference.

        References:
            [EQ-VER-AFF-001]. The coefficients are subtracted.

        """
        operand = self._operand(other)
        return NotImplemented if operand is None else self._combine(1.0, operand, -1.0)

    @_equation("EQ-VER-AFF-001")
    def __rsub__(self, other: object) -> AffineForm:
        """Return ``other - self``.

        References:
            [EQ-VER-AFF-001]. The coefficients are subtracted.

        """
        operand = self._operand(other)
        return NotImplemented if operand is None else operand._combine(1.0, self, -1.0)

    @_equation("EQ-VER-AFF-001")
    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __mul__(self, other: object) -> AffineForm:
        """Return the product.

        The product of the deviations is quadratic in the symbols. For a shared
        symbol ``e^2`` lies in ``[0, 1]``, which moves the centre by half of
        ``a_i b_i``; the rest goes to the private term.

        Equation:
            [EQ-VER-AFF-001].

        References:
            [EQ-VER-AFF-001], [REF-DEFIGUEIREDO-STOLFI-2004].

        """
        if isinstance(other, int | float) and not isinstance(other, bool):
            scale = _coerce(other)
            if scale is not None and scale.lo == scale.hi:
                return self._combine(scale.lo, _NOTHING, 0.0)
        operand = self._operand(other)
        if operand is None:
            return NotImplemented
        linear = self._combine(operand.centre, operand, self.centre)
        # _combine counted the product of the centres twice.
        centre = self.centre * operand.centre
        shift = 0.5 * sum(
            v * operand.terms[k] for k, v in self.terms.items() if k in operand.terms
        )
        shared = sum(
            abs(v * operand.terms[k])
            for k, v in self.terms.items()
            if k in operand.terms
        )
        count = len(self.terms) + len(operand.terms) + 4
        spread = self.radius * operand.radius
        error = (
            linear.error
            + max(spread - 0.5 * shared, 0.0)
            + (count + 4.0) * 2.0 * _UNIT * (spread + shared + abs(centre))
        )
        return AffineForm(
            centre + shift, linear.terms, _upward(error, count) + count * _TINY
        )

    __rmul__ = __mul__

    @_equation("EQ-VER-AFF-001")
    def square(self) -> AffineForm:
        """Return the square.

        References:
            [EQ-VER-AFF-001]. The product with itself is evaluated.

        """
        return self * self

    @_equation("EQ-VER-AFF-001")
    def __truediv__(self, other: object) -> AffineForm:
        """Return the quotient.

        Raises:
            ZeroDivisionError: If the divisor may be zero.

        References:
            [EQ-VER-AFF-001]. The product with the reciprocal is evaluated.

        """
        operand = self._operand(other)
        if operand is None:
            return NotImplemented
        inverse = operand._apply(scalar_program("reciprocal"))
        return AffineForm(1.0) if operand is self else self * inverse

    @_equation("EQ-VER-AFF-001")
    def __rtruediv__(self, other: object) -> AffineForm:
        """Return ``other / self``.

        References:
            [EQ-VER-AFF-001]. The product with the reciprocal is evaluated.

        """
        operand = self._operand(other)
        if operand is None:
            return NotImplemented
        return operand * self._apply(scalar_program("reciprocal"))

    @_equation("EQ-VER-AFF-001")
    def __pow__(self, exponent: object) -> AffineForm:
        """Return the power for a constant real exponent.

        References:
            [EQ-VER-AFF-001]. The power is linearized.

        """
        if isinstance(exponent, bool) or not isinstance(exponent, int | float):
            return NotImplemented
        if exponent == 0:
            return AffineForm(1.0)
        if exponent == 1:
            return self
        if exponent == 2:
            return self * self
        return self._apply(scalar_program("power", float(exponent)))

    @_equation("EQ-VER-AFF-001")
    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def _apply(self, program: Program) -> AffineForm:
        """Return the enclosure of a function of one variable.

        ``f(x) = f(c) + s (x - c) + R`` with a double ``s`` near ``f'(c)`` and
        ``R`` in ``(f'(c) - s) d + (f''/2)([x]) d^2``. The interval of ``R`` is
        centred, which leaves half of its width as the error.

        Equation:
            [EQ-VER-AFF-001].

        References:
            [EQ-VER-AFF-001], [REF-DEFIGUEIREDO-STOLFI-2004].

        """
        whole = self.to_interval()
        point = Interval(self.centre)
        near = univariate_coefficients(program, point, 1, constant=enclose_constant)[0]
        far = univariate_coefficients(program, whole, 2, constant=enclose_constant)[0]
        first = enclose_constant(near[1]) if len(near) > 1 else Interval(0)
        second = enclose_constant(far[2]) if len(far) > 2 else Interval(0)
        slope = first.midpoint
        radius = self.radius
        deviation = _make(-radius, radius)
        rest = (first - slope) * deviation + second * deviation.square()
        value = enclose_constant(near[0]) + rest
        scaled = AffineForm(0.0, self.terms, self.error)._combine(slope, _NOTHING, 0.0)
        return AffineForm(
            value.midpoint, scaled.terms, _upward(scaled.error + value.radius, 2)
        )

    @_equation("EQ-VER-AFF-001")
    def __abs__(self) -> AffineForm:
        """Return the absolute value.

        References:
            [EQ-VER-AFF-001]. The sign decides, or the hull is taken.

        """
        whole = self.to_interval()
        if whole.lo >= 0.0:
            return self
        if whole.hi <= 0.0:
            return -self
        bound = abs(whole)
        return AffineForm(bound.midpoint, {}, bound.radius)

    @_equation("EQ-VER-AFF-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Evaluate ``admath.<name>(*arguments)`` on affine forms.

        Raises:
            AutodiffUnsupportedError: For a function without an enclosure.

        References:
            [EQ-VER-AFF-001]. The function is linearized.

        """
        operands = [self._operand(a) for a in arguments]
        if any(o is None for o in operands):
            raise AutodiffUnsupportedError(f"admath.{name}: unsupported operand")
        forms = [o for o in operands if o is not None]
        if name in UNARY_FUNCTIONS:
            return forms[0]._apply(scalar_program(name))
        if name == "fabs":
            return abs(forms[0])
        if name in ("fsum", "hypot"):
            total = AffineForm(0.0)
            for form in forms:
                total = total + (form if name == "fsum" else form * form)
            return total if name == "fsum" else total._apply(scalar_program("sqrt"))
        if name == "atan2" and forms[1].to_interval().lo > 0.0:
            return (forms[0] / forms[1])._apply(scalar_program("atan"))
        raise AutodiffUnsupportedError(f"admath.{name} has no affine enclosure here")

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def _compared(self, other: object) -> Interval:
        """Return the enclosure of ``self - other`` for a comparison.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        difference = self - other
        if difference is NotImplemented:
            raise TypeError(f"cannot compare with {type(other).__name__}")
        return difference.to_interval()

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __lt__(self, other: object) -> bool:
        """Return whether the form is certainly smaller; raise when undecided.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return self._compared(other) < 0.0

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __gt__(self, other: object) -> bool:
        """Return whether the form is certainly larger; raise when undecided.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return self._compared(other) > 0.0

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __le__(self, other: object) -> bool:
        """Return whether the form is certainly not larger; raise when undecided.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return self._compared(other) <= 0.0

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __ge__(self, other: object) -> bool:
        """Return whether the form is certainly not smaller; raise when undecided.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return self._compared(other) >= 0.0

    @_source("REF-DEFIGUEIREDO-STOLFI-2004", where=None, relation="background")
    def __repr__(self) -> str:
        """Return the centre, the number of symbols and the radius.

        References:
            [REF-DEFIGUEIREDO-STOLFI-2004]. No equation is evaluated.

        """
        return (
            f"AffineForm(centre={self.centre!r}, symbols={len(self.terms)}, "
            f"radius={self.radius!r})"
        )


_NOTHING = AffineForm(0.0)
_RULE_EXPM1: Final = _RULES["expm1"]


@dataclass(frozen=True, slots=True)
class Zonotope:
    """The set ``{c + G e : |e_i| <= 1}``.

    Attributes:
        centre: The point ``c``.
        generators: The columns of ``G``, each a vector of the dimension.

    References:
        [EQ-VER-ZON-001], [REF-GIRARD-2005].

    """

    centre: tuple[float, ...]
    generators: tuple[tuple[float, ...], ...]

    @_source("REF-GIRARD-2005", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the shapes.

        Raises:
            ValueError: If a generator has another length or an entry is not
                finite.

        References:
            [REF-GIRARD-2005]. No mathematical equation is evaluated.

        """
        n = len(self.centre)
        if n == 0 or any(len(g) != n for g in self.generators):
            raise ValueError("generators must have the length of the centre")
        rows = (self.centre, *self.generators)
        if not all(math.isfinite(v) for row in rows for v in row):
            raise ValueError("a zonotope needs finite entries")

    @classmethod
    @_equation("EQ-VER-ZON-001")
    def from_box(cls, box: Sequence[object]) -> Zonotope:
        """Return a box as a zonotope with one generator per wide side.

        References:
            [EQ-VER-ZON-001]. The centre and the half widths are evaluated.

        """
        sides = []
        for side in box:
            operand = _coerce(side) if not isinstance(side, tuple) else Interval(*side)
            if operand is None:
                raise TypeError("from_box needs intervals, numbers or pairs")
            sides.append(operand)
        n = len(sides)
        return cls(
            tuple(s.midpoint for s in sides),
            tuple(
                tuple(s.radius if i == j else 0.0 for j in range(n))
                for i, s in enumerate(sides)
                if s.radius > 0.0
            ),
        )

    @property
    @_source("REF-GIRARD-2005", where=None, relation="background")
    def dimension(self) -> int:
        """Return the dimension of the space.

        References:
            [REF-GIRARD-2005]. No mathematical equation is evaluated.

        """
        return len(self.centre)

    @property
    @_source("REF-GIRARD-2005", where=None, relation="background")
    def order(self) -> float:
        """Return the number of generators per dimension.

        References:
            [REF-GIRARD-2005]. No mathematical equation is evaluated.

        """
        return len(self.generators) / len(self.centre)

    @_equation("EQ-VER-ZON-001")
    def interval_hull(self) -> tuple[Interval, ...]:
        """Return the smallest box around the set.

        References:
            [EQ-VER-ZON-001]. The absolute generators are added.

        """
        count = len(self.generators)
        radii = [
            _upward(sum(abs(g[i]) for g in self.generators), count) if count else 0.0
            for i in range(self.dimension)
        ]
        return tuple(
            Interval(c) + _make(-r, r) for c, r in zip(self.centre, radii, strict=True)
        )

    @_equation("EQ-VER-ZON-001")
    @_source("REF-GIRARD-2005", where=None, relation="background")
    def support(self, direction: Sequence[float]) -> Interval:
        """Return an enclosure of ``max d'x`` over the set.

        Equation:
            [EQ-VER-ZON-001].

        References:
            [EQ-VER-ZON-001], [REF-GIRARD-2005].

        """
        d = [Interval(v) for v in direction]
        total = interval_dot(list(self.centre), d)
        for g in self.generators:
            total = total + abs(interval_dot(list(g), d))
        return total

    @_equation("EQ-VER-ZON-001")
    @_source("REF-GIRARD-2005", where=None, relation="background")
    def linear_map(self, matrix: Sequence[Sequence[object]]) -> Zonotope:
        """Return a zonotope around the image under a matrix.

        The image of a zonotope is a zonotope. The rounding errors, and the
        radii when the matrix has interval entries, are covered by one more
        generator per dimension.

        Equation:
            [EQ-VER-ZON-001].

        References:
            [EQ-VER-ZON-001], [REF-GIRARD-2005].

        """
        a = interval_matrix(matrix, "matrix")
        if len(a[0]) != self.dimension:
            raise ValueError("matrix columns must equal the dimension")
        columns = [
            [interval_dot(list(v), row) for row in a]
            for v in (self.centre, *self.generators)
        ]
        extra = [0.0] * len(a)
        points = []
        for column in columns:
            points.append(tuple(v.midpoint for v in column))
            extra = [
                _upward(e + v.radius, 1) for e, v in zip(extra, column, strict=True)
            ]
        return Zonotope(points[0], tuple(points[1:]))._padded(extra)

    @_source("REF-GIRARD-2005", where=None, relation="background")
    def _padded(self, radii: Sequence[float]) -> Zonotope:
        """Return the sum with a box around the origin.

        References:
            [REF-GIRARD-2005]. No mathematical equation is evaluated.

        """
        n = self.dimension
        box = tuple(
            tuple(r if i == j else 0.0 for j in range(n))
            for i, r in enumerate(radii)
            if r > 0.0
        )
        return Zonotope(self.centre, self.generators + box)

    @_equation("EQ-VER-ZON-001")
    def minkowski_sum(self, other: Zonotope) -> Zonotope:
        """Return ``{x + y}`` for ``x`` and ``y`` in the two sets.

        References:
            [EQ-VER-ZON-001]. Centres are added, generators are joined.

        """
        if other.dimension != self.dimension:
            raise ValueError("the zonotopes have different dimensions")
        sums = [
            Interval(a) + Interval(b)
            for a, b in zip(self.centre, other.centre, strict=True)
        ]
        return Zonotope(
            tuple(s.midpoint for s in sums), self.generators + other.generators
        )._padded([s.radius for s in sums])

    @_equation("EQ-VER-ZON-001")
    @_source("REF-GIRARD-2005", where="Section 3.4", relation="background")
    def reduce(self, order: int) -> Zonotope:
        """Return a zonotope around the set with at most ``order n`` generators.

        The generators whose 1-norm is closest to their maximum norm are nearly
        parallel to an axis; they are replaced by their box.

        Equation:
            [EQ-VER-ZON-001].

        References:
            [EQ-VER-ZON-001], [REF-GIRARD-2005, Section 3.4].

        """
        n = self.dimension
        kept = integer_at_least(order, "order") * n
        if len(self.generators) <= kept:
            return self
        ranked = sorted(
            self.generators, key=lambda g: sum(map(abs, g)) - max(map(abs, g))
        )
        cut = len(ranked) - (kept - n)
        boxed, rest = ranked[:cut], ranked[cut:]
        radii = [_upward(sum(abs(g[i]) for g in boxed), cut) for i in range(n)]
        return Zonotope(self.centre, tuple(rest))._padded(radii)


@_equation("EQ-VER-ZON-002")
@_source("REF-GIRARD-2005", where=None, relation="background")
def _exponential_enclosure(
    matrix: IntervalMatrix, terms: int = 24
) -> tuple[IntervalMatrix, float]:
    """Return an enclosure of ``exp(M)`` by its series with a remainder.

    The tail after ``K`` terms is at most ``||M||^(K+1)/(K+1)! / (1 - ||M||/(K +
    2))`` in the maximum norm.

    Equation:
        [EQ-VER-ZON-002].

    References:
        [EQ-VER-ZON-002], [REF-GIRARD-2005].

    """
    n = len(matrix)
    norm = Interval(matrix_norm(matrix))
    one = tuple(
        tuple(_make(float(i == j), float(i == j)) for j in range(n)) for i in range(n)
    )
    total, term = one, one
    size = Interval(1)
    for k in range(1, terms + 1):
        product = interval_product(term, matrix)
        term = tuple(tuple(v / k for v in row) for row in product)
        total = tuple(
            tuple(a + b for a, b in zip(r, s, strict=True))
            for r, s in zip(total, term, strict=True)
        )
        size = size * norm / k
    ratio = norm / (terms + 2)
    if not ratio.hi < 1.0:
        raise ValueError("the step is too long for the exponential series")
    tail = (size * norm / (terms + 1) / (1.0 - ratio)).hi
    spread = _make(-tail, tail)
    return tuple(tuple(v + spread for v in row) for row in total), norm.hi


@_equation("EQ-VER-ZON-001")
@_equation("EQ-VER-ZON-002")
@_source("REF-GIRARD-2005", where=None, relation="background")
def linear_reachable_sets(
    matrix: Sequence[Sequence[object]],
    initial: Zonotope,
    disturbance: Sequence[object] | None = None,
    *,
    step: float,
    count: int,
    order: int = 10,
) -> tuple[tuple[Zonotope, ...], tuple[Zonotope, ...]]:
    """Enclose all solutions of ``x' = A x + w`` with a bounded disturbance.

    Args:
        matrix: The matrix ``A``, with numbers or intervals.
        initial: The set of initial states.
        disturbance: One interval per state for ``w(t)``, which may change
            arbitrarily in time inside it; none by default.
        step: Time step ``h``.
        count: Number of steps.
        order: Generators per dimension after reduction.

    Returns:
        The sets at the times ``0, h, ..., count h``, and the sets that hold the
        solutions during each of the ``count`` steps.

    Raises:
        ValueError: If the shapes do not agree or the step is too long.

    Equation:
        [EQ-VER-ZON-001], [EQ-VER-ZON-002].

    References:
        [EQ-VER-ZON-001], [EQ-VER-ZON-002], [REF-GIRARD-2005].

    """
    a = interval_matrix(matrix, "matrix")
    n = len(a)
    h = Interval(positive_real(step, "step"))
    steps = integer_at_least(count, "count")
    if n != len(a[0]) or initial.dimension != n:
        raise ValueError("matrix and initial set have different dimensions")
    scaled = tuple(tuple(v * h for v in row) for row in a)
    transition, norm = _exponential_enclosure(scaled)
    bounds = [Interval(0)] * n if disturbance is None else []
    for entry in disturbance or ():
        operand = _coerce(entry) if not isinstance(entry, tuple) else Interval(*entry)
        if operand is None:
            raise TypeError("disturbance needs intervals, numbers or pairs")
        bounds.append(operand)
    if len(bounds) != n:
        raise ValueError("disturbance must have one entry per state")
    largest = max(b.magnitude for b in bounds)
    # With M = |A h|: e^M - 1 - M and (e^M - 1)/M, both at least their limits.
    growth = Interval(norm)
    change: Interval = _RULE_EXPM1(growth)
    curvature = max((change - growth).hi, 0.0)
    ratio = (change / growth).hi if norm > 0.0 else 1.0
    # The integral of exp(A s) w(h - s) lies in h w and a ball of the radius
    # h (e^M - 1 - M)/M |w|.
    bulge = (Interval(ratio) * h * largest - h * largest).hi if largest else 0.0
    push = Zonotope.from_box([h * b + _make(-bulge, bulge) for b in bounds])
    sets = [initial]
    tubes = []
    # x(t) - x(0) - (t/h)(x(h) - x(0)) for the free motion is at most
    # (e^M - 1 - M) |x(0)|, by the series of the exponential.
    speed = (Interval(ratio) * h * largest).hi
    for _ in range(steps):
        current = sets[-1]
        free = current.linear_map(transition)
        extent = max(v.magnitude for v in current.interval_hull())
        slack = _upward(curvature * extent + speed, 3)
        tubes.append(_segment(current, free)._padded([slack] * n).reduce(order))
        sets.append(free.minkowski_sum(push).reduce(order))
    return tuple(sets), tuple(tubes)


@_equation("EQ-VER-ZON-002")
@_source("REF-GIRARD-2005", where="Section 3.2", relation="background")
def _segment(first: Zonotope, second: Zonotope) -> Zonotope:
    """Return a zonotope around all segments from ``c + G e`` to ``d + H e``.

    ``second`` is the image of ``first``, so its leading generators belong to the
    same symbols: the hull has the generators ``(g + h)/2``, ``(g - h)/2`` and
    ``(c - d)/2``.

    Equation:
        [EQ-VER-ZON-002].

    References:
        [EQ-VER-ZON-002], [REF-GIRARD-2005, Section 3.2].

    """
    n = first.dimension
    count = len(first.generators)
    extra = [0.0] * n
    halves: list[tuple[float, ...]] = []

    @_equation("EQ-VER-ZON-001")
    def half(u: Sequence[float], v: Sequence[float], sign: float) -> tuple[float, ...]:
        """Return ``(u + s v)/2`` and note its rounding error.

        References:
            [EQ-VER-ZON-001]. One vector is evaluated.

        """
        sums = [(Interval(a) + sign * b) * 0.5 for a, b in zip(u, v, strict=True)]
        for i, s in enumerate(sums):
            extra[i] = _upward(extra[i] + s.radius, 1)
        return tuple(s.midpoint for s in sums)

    centre = half(first.centre, second.centre, 1.0)
    halves.append(half(first.centre, second.centre, -1.0))
    for g, h in zip(first.generators, second.generators[:count], strict=True):
        halves.append(half(g, h, 1.0))
        halves.append(half(g, h, -1.0))
    halves.extend(second.generators[count:])
    return Zonotope(centre, tuple(halves))._padded(extra)
