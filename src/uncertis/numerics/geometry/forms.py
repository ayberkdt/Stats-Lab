"""Differential forms: wedge product, exterior derivative, pullback and integrals.

A form of the degree ``k`` is an antisymmetric field with ``k`` lower indices. It is
stored by its components with increasing indices. Forms are what can be integrated over
curves, surfaces and volumes without a metric. The exterior derivative contains the
gradient, the curl and the divergence of vector analysis, in any coordinates and any
dimension, and the theorem of Stokes connects it with integrals over the boundary
([EQ-GEO-FORM-002]).

Main entry points:
    ``DifferentialForm``: a form with ``wedge``, ``derivative``, ``contracted_with``,
        ``pullback`` and ``integral``.
    ``FormIntegral``: the value of an integral with an estimate of its error.

Assumptions:
    As for :class:`~uncertis.numerics.geometry.TensorField`.

Common pitfalls:
    - The orientation matters: the integral over a surface changes its sign with the
      order of its two parameters.
    - ``wedge`` has no factorial: ``(a ^ b)(u, v) = a(u) b(v) - a(v) b(u)``.

References:
    [EQ-GEO-FORM-001], [EQ-GEO-FORM-002], [REF-LEE-2012].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.geometry import _entries as entries
from uncertis.numerics.geometry._entries import Entry, slope, times, total
from uncertis.numerics.geometry.charts import (
    Chart,
    CoordinateMap,
    Point,
    substituted,
    variables,
)
from uncertis.numerics.geometry.fields import TensorField
from uncertis.numerics.geometry.tensors import DOWN, UP, Tensor
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule

__all__ = ["DifferentialForm", "FormIntegral"]

Index = tuple[int, ...]


@_equation("EQ-GEO-FORM-001")
def increasing(dimension: int, degree: int) -> list[Index]:
    """Return all increasing lists of indices in their usual order.

    References:
        [EQ-GEO-FORM-001]. No equation is evaluated.

    """
    return list(itertools.combinations(range(dimension), degree))


@dataclass(frozen=True, slots=True)
class FormIntegral:
    """The integral of a form.

    Attributes:
        value: The value of the finer rule.
        error: Difference to the rule with fewer points. This is an estimate.
        evaluations: Number of points.

    References:
        [EQ-GEO-FORM-002].

    """

    value: float
    error: float
    evaluations: int


class DifferentialForm:
    """An antisymmetric field with lower indices.

    Args:
        chart: The coordinate system.
        degree: The number of indices, from zero to the dimension.
        function: Components as a function of the list of all coordinates: a mapping
            from increasing tuples of indices to values, a sequence in the order of
            these tuples, or a number for the degree zero.

    Raises:
        TypeError: If the function is not callable.
        ValueError: If the degree is negative.

    References:
        [EQ-GEO-FORM-001], [REF-LEE-2012].

    """

    __slots__ = ("_expansion", "_known", "chart", "degree")

    @_equation("EQ-GEO-FORM-001")
    def __init__(
        self,
        chart: Chart,
        degree: int,
        function: Callable[[Sequence[Any]], Any],
    ) -> None:
        """Store the parts.

        References:
            [EQ-GEO-FORM-001]. No equation is evaluated.

        """
        if not callable(function):
            raise TypeError("function must be callable")
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
            raise ValueError("degree must be a whole number that is not negative")
        self.chart, self.degree = chart, degree
        places = increasing(chart.dimension, degree)

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the components of the given function.

            References:
                [EQ-GEO-FORM-001]. No equation is evaluated.

            """
            found = function(variables(point, order))
            if isinstance(found, Mapping):
                unknown = set(found) - set(places)
                if unknown:
                    raise ValueError(
                        f"components are named by increasing indices, not {unknown}"
                    )
                found = [found.get(index, 0) for index in places]
            elif not isinstance(found, Sequence):
                found = [found]
            if len(found) != len(places):
                raise ValueError(f"a form of this degree has {len(places)} components")
            return [v for k in found for v in entries.flattened(k, 1, 0)]

        self._expansion: Callable[[Point, int], list[Entry]] = expansion
        self._known: dict[Point, tuple[int, list[Entry]]] = {}

    @classmethod
    @_equation("EQ-GEO-FORM-001")
    def _made(
        cls, chart: Chart, degree: int, expansion: Callable[[Point, int], list[Entry]]
    ) -> DifferentialForm:
        """Return a form that is given by its expansions.

        References:
            [EQ-GEO-FORM-001]. No equation is evaluated.

        """
        form = object.__new__(cls)
        form.chart, form.degree = chart, degree
        form._expansion, form._known = expansion, {}
        return form

    @classmethod
    @_equation("EQ-GEO-FORM-001")
    def from_field(cls, field: TensorField) -> DifferentialForm:
        """Return the antisymmetric part of a field with lower indices as a form.

        A field that is antisymmetric already keeps its components.

        Raises:
            ValueError: If the field has an upper index.

        Equation:
            [EQ-GEO-FORM-001].

        References:
            [EQ-GEO-FORM-001].

        """
        if UP in field.indices:
            raise ValueError("a form has lower indices only")
        n, k = field.chart.dimension, field.rank
        orders = [(entries.parity(p), p) for p in itertools.permutations(range(k))]
        share = Fraction(1, math.factorial(k))

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return means over the permutations of the indices.

            References:
                [EQ-GEO-FORM-001].

            """
            flat = field.expand(point, order)
            return [
                times(
                    total(
                        times(sign, flat[entries.position([index[i] for i in p], n)])
                        for sign, p in orders
                    ),
                    share if isinstance(point[0], Fraction) else float(share),
                )
                for index in increasing(n, k)
            ]

        return cls._made(field.chart, k, expansion)

    @_equation("EQ-GEO-FIELD-001")
    def expand(self, point: Point, order: int) -> list[Entry]:
        """Return the components near a point as power series in the displacement.

        Args:
            point: A checked point of the chart.
            order: The coefficients are right up to this order at least.

        References:
            [EQ-GEO-FIELD-001].

        """
        known = self._known.get(point)
        if known is not None and known[0] >= order:
            return known[1]
        found = self._expansion(point, order)
        if len(self._known) >= 6:
            self._known.pop(next(iter(self._known)))
        self._known[point] = order, found
        return found

    @_equation("EQ-GEO-FORM-001")
    def components(self, point: Sequence[Any]) -> dict[Index, entries.Number]:
        """Return the components with increasing indices at a point.

        References:
            [EQ-GEO-FORM-001].

        """
        place = self.chart.point(point)
        numbers = [entries.number(v) for v in self.expand(place, 0)]
        if not isinstance(place[0], Fraction):
            numbers = [float(v) for v in numbers]
        return dict(
            zip(increasing(self.chart.dimension, self.degree), numbers, strict=True)
        )

    @_equation("EQ-GEO-FORM-001")
    def field(self) -> TensorField:
        """Return the form as a tensor field with all its components.

        Equation:
            [EQ-GEO-FORM-001].

        References:
            [EQ-GEO-FORM-001].

        """
        n, k = self.chart.dimension, self.degree
        lookup = {index: i for i, index in enumerate(increasing(n, k))}

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return every component with its sign.

            References:
                [EQ-GEO-FORM-001].

            """
            flat = self.expand(point, order)
            return [
                times(sign, flat[lookup[tuple(sorted(index))]]) if sign else 0
                for index in itertools.product(range(n), repeat=k)
                for sign in (entries.parity(index),)
            ]

        return TensorField._made(self.chart, DOWN * k, expansion)

    @_equation("EQ-GEO-FORM-001")
    def at(self, point: Sequence[Any]) -> Tensor:
        """Return the form at a point as a tensor.

        References:
            [EQ-GEO-FORM-001].

        """
        return self.field().at(point)

    # Algebra.

    @_equation("EQ-GEO-FORM-001")
    def _sum(self, other: object, sign: int) -> Any:
        """Return a sum or difference.

        Raises:
            ValueError: If the charts or degrees differ.

        References:
            [EQ-GEO-FORM-001].

        """
        if not isinstance(other, DifferentialForm):
            return NotImplemented
        if other.chart != self.chart or other.degree != self.degree:
            raise ValueError("the forms have different charts or degrees")
        return DifferentialForm._made(
            self.chart,
            self.degree,
            lambda point, order: [
                total((a, times(sign, b)))
                for a, b in zip(
                    self.expand(point, order), other.expand(point, order), strict=True
                )
            ],
        )

    @_equation("EQ-GEO-FORM-001")
    def __add__(self, other: object) -> DifferentialForm:
        """Return the sum of two forms of the same degree.

        References:
            [EQ-GEO-FORM-001].

        """
        found: DifferentialForm = self._sum(other, 1)
        return found

    @_equation("EQ-GEO-FORM-001")
    def __sub__(self, other: object) -> DifferentialForm:
        """Return the difference.

        References:
            [EQ-GEO-FORM-001].

        """
        found: DifferentialForm = self._sum(other, -1)
        return found

    @_equation("EQ-GEO-FORM-001")
    def __neg__(self) -> DifferentialForm:
        """Return the negative.

        References:
            [EQ-GEO-FORM-001].

        """
        return self * -1

    @_equation("EQ-GEO-FORM-001")
    def __mul__(self, factor: object) -> DifferentialForm:
        """Return the product with a number.

        References:
            [EQ-GEO-FORM-001].

        """
        if isinstance(factor, bool) or not isinstance(factor, int | float | Fraction):
            return NotImplemented
        return DifferentialForm._made(
            self.chart,
            self.degree,
            lambda point, order: [times(v, factor) for v in self.expand(point, order)],
        )

    __rmul__ = __mul__

    @_equation("EQ-GEO-FORM-001")
    @_source("REF-LEE-2012", where=None, relation="background")
    def wedge(self, other: DifferentialForm) -> DifferentialForm:
        """Return the wedge product.

        Raises:
            ValueError: If the charts differ.

        Equation:
            [EQ-GEO-FORM-001].

        References:
            [EQ-GEO-FORM-001], [REF-LEE-2012].

        """
        if other.chart != self.chart:
            raise ValueError("the forms belong to different charts")
        n = self.chart.dimension
        first, second = increasing(n, self.degree), increasing(n, other.degree)
        table: dict[Index, list[tuple[int, int, int]]] = {}
        for i, a in enumerate(first):
            for j, b in enumerate(second):
                sign = entries.parity(a + b)
                if sign:
                    table.setdefault(tuple(sorted(a + b)), []).append((sign, i, j))

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the sums over all divisions of the indices.

            References:
                [EQ-GEO-FORM-001].

            """
            left, right = self.expand(point, order), other.expand(point, order)
            return [
                total(
                    times(sign, times(left[i], right[j]))
                    for sign, i, j in table.get(index, ())
                )
                for index in increasing(n, self.degree + other.degree)
            ]

        return DifferentialForm._made(self.chart, self.degree + other.degree, expansion)

    __xor__ = wedge

    @_equation("EQ-GEO-FORM-001")
    @_source("REF-LEE-2012", where=None, relation="background")
    def contracted_with(self, vector: TensorField) -> DifferentialForm:
        """Return the form with a vector field in its first place.

        Raises:
            ValueError: If the degree is zero, the field is no vector field, or the
                charts differ.

        Equation:
            [EQ-GEO-FORM-001].

        References:
            [EQ-GEO-FORM-001], [REF-LEE-2012]. The interior product.

        """
        if not self.degree or vector.indices != UP or vector.chart != self.chart:
            raise ValueError("a form and a vector field on the same chart are needed")
        n, k = self.chart.dimension, self.degree
        lookup = {index: i for i, index in enumerate(increasing(n, k))}

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the sums over the first index.

            References:
                [EQ-GEO-FORM-001].

            """
            flat, flow = self.expand(point, order), vector.expand(point, order)
            return [
                total(
                    times(
                        entries.parity((i, *index)),
                        times(flow[i], flat[lookup[tuple(sorted((i, *index)))]]),
                    )
                    for i in range(n)
                    if i not in index
                )
                for index in increasing(n, k - 1)
            ]

        return DifferentialForm._made(self.chart, k - 1, expansion)

    # Calculus.

    @_equation("EQ-GEO-FORM-002")
    @_source("REF-LEE-2012", where=None, relation="background")
    def derivative(self) -> DifferentialForm:
        """Return the exterior derivative.

        Equation:
            [EQ-GEO-FORM-002].

        References:
            [EQ-GEO-FORM-002], [REF-LEE-2012].

        """
        n, k = self.chart.dimension, self.degree
        lookup = {index: i for i, index in enumerate(increasing(n, k))}

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return sums of partial derivatives with alternating signs.

            References:
                [EQ-GEO-FORM-002].

            """
            flat = self.expand(point, order + 1)
            return [
                total(
                    times(
                        -1 if j % 2 else 1,
                        slope(flat[lookup[index[:j] + index[j + 1 :]]], i),
                    )
                    for j, i in enumerate(index)
                )
                for index in increasing(n, k + 1)
            ]

        return DifferentialForm._made(self.chart, k + 1, expansion)

    @_equation("EQ-GEO-FORM-002")
    @_source("REF-LEE-2012", where=None, relation="background")
    def pullback(self, change: CoordinateMap) -> DifferentialForm:
        """Return the form on the source of a map.

        Raises:
            ValueError: If the form does not live on the target of the map.

        Equation:
            [EQ-GEO-FORM-002].

        References:
            [EQ-GEO-FORM-002], [REF-LEE-2012]. Minors of the matrix of derivatives.

        """
        if change.target != self.chart:
            raise ValueError("the form must live on the target of the map")
        n, m, k = change.source.dimension, self.chart.dimension, self.degree
        outside = increasing(m, k)

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the components on the source.

            References:
                [EQ-GEO-FORM-002].

            """
            inner = change.expand(point, order + 1)
            place = self.chart.point([entries.number(v) for v in inner])
            shifts = [total((v, -a)) for v, a in zip(inner, place, strict=True)]
            flat = [substituted(v, shifts) for v in self.expand(place, order)]
            rows = [[slope(v, i) for i in range(n)] for v in inner]
            return [
                total(
                    times(
                        value,
                        entries.determinant([[rows[a][i] for i in index] for a in big]),
                    )
                    for value, big in zip(flat, outside, strict=True)
                    if not entries.is_zero(value)
                )
                for index in increasing(n, k)
            ]

        return DifferentialForm._made(change.source, k, expansion)

    @_equation("EQ-GEO-FORM-002")
    @_source("REF-LEE-2012", where=None, relation="background")
    def integral(
        self,
        cell: CoordinateMap,
        box: Sequence[tuple[float, float]],
        *,
        points: int = 12,
    ) -> FormIntegral:
        """Return the integral over the image of a box.

        Args:
            cell: Map from the parameters of a curve, a surface or a volume to the
                chart of the form.
            box: One interval per parameter.
            points: Points of the Gauss rule per parameter. The error is estimated with
                a rule of two thirds of this number.

        Returns:
            The value with an estimate of its error.

        Raises:
            ValueError: If the number of parameters is not the degree of the form or an
                argument is out of range.

        Equation:
            [EQ-GEO-FORM-002].

        References:
            [EQ-GEO-FORM-002], [REF-LEE-2012].

        """
        n = cell.source.dimension
        if n != self.degree or len(box) != n:
            raise ValueError("a form of degree k is integrated over k parameters")
        if points < 2:
            raise ValueError("points must be two or more")
        form = self.pullback(cell)
        values, count = [], 0
        for size in (points, max(1, 2 * points // 3)):
            rules = [uniform_gauss_rule(size, a, b) for a, b in box]
            terms = []
            for places in itertools.product(range(size), repeat=n):
                point = tuple(r[0][i] for r, i in zip(rules, places, strict=True))
                weight = math.prod(r[1][i] for r, i in zip(rules, places, strict=True))
                found = form._expansion(cell.source.point(point), 0)[0]
                terms.append(weight * float(entries.number(found)))
                count += 1
            volume = math.prod(b - a for a, b in box)
            values.append(volume * math.fsum(terms))
        return FormIntegral(values[0], abs(values[0] - values[1]), count)
