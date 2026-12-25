"""Tensor fields and their derivatives that need no metric.

A field is a function of the coordinates that returns components. Near a point it is
expanded into power series, with the function itself as the only source. All
derivatives, also of fields that are made from other fields, are read from these series
and are exact up to rounding ([EQ-GEO-FIELD-001]). No symbolic algebra and no difference
quotient is needed. With fractions as coordinates and rational functions nothing is
rounded at all.

Main entry points:
    ``TensorField``: a field with ``at``, products, contractions and ``transformed``.
    ``scalar_field``, ``vector_field``: fields without and with one upper index.
    ``lie_bracket``, ``lie_derivative``: derivatives along the flow of a vector field.
    ``pullback``: a field with lower indices on the source of a map.

Assumptions:
    Functions are written with operators and :class:`~uncertis.numerics.admath` and have
    as many derivatives as are needed: two for a curvature, three for its derivative.

Common pitfalls:
    - The partial derivatives of the components are not a tensor. Use the covariant
      derivative of a :class:`~uncertis.numerics.geometry.Metric`, a Lie derivative or
      the exterior derivative of a form.

References:
    [EQ-GEO-FIELD-001], [EQ-GEO-FIELD-002], [REF-LEE-2012], [REF-BERZ-1999].

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
from uncertis.numerics.geometry.tensors import (
    DOWN,
    UP,
    Tensor,
    checked_kinds,
    checked_pair,
    from_flat,
    multiplied,
)

__all__ = [
    "TensorField",
    "lie_bracket",
    "lie_derivative",
    "pullback",
    "scalar_field",
    "vector_field",
]

Expansion = Callable[[Point, int], list[Entry]]

# Expansions that are kept per field. Curvature asks for the same ones several times.
_KEPT = 6


class TensorField:
    """A tensor at every point of a chart.

    Args:
        chart: The coordinate system.
        indices: One letter per index, ``u`` for upper and ``d`` for lower ones.
        function: Nested sequences of components as a function of the list of all
            coordinates.

    Raises:
        TypeError: If the function is not callable.
        ValueError: If ``indices`` has another letter.

    References:
        [EQ-GEO-FIELD-001], [REF-LEE-2012].

    """

    __slots__ = ("_expansion", "_known", "chart", "indices")

    @_equation("EQ-GEO-FIELD-001")
    def __init__(
        self, chart: Chart, indices: str, function: Callable[[Sequence[Any]], Any]
    ) -> None:
        """Store the parts.

        References:
            [EQ-GEO-FIELD-001]. No equation is evaluated.

        """
        if not callable(function):
            raise TypeError("function must be callable")
        self.chart, self.indices = chart, checked_kinds(indices)
        rank, n = len(indices), chart.dimension
        self._expansion: Expansion = lambda point, order: entries.flattened(
            function(variables(point, order)), n, rank
        )
        self._known: dict[Point, tuple[int, list[Entry]]] = {}

    @classmethod
    @_equation("EQ-GEO-FIELD-001")
    def _made(cls, chart: Chart, indices: str, expansion: Expansion) -> TensorField:
        """Return a field that is given by its expansions.

        References:
            [EQ-GEO-FIELD-001]. No equation is evaluated.

        """
        field = object.__new__(cls)
        field.chart, field.indices = chart, checked_kinds(indices)
        field._expansion, field._known = expansion, {}
        return field

    @property
    @_equation("EQ-GEO-FIELD-001")
    def rank(self) -> int:
        """Return the number of indices.

        References:
            [EQ-GEO-FIELD-001]. No equation is evaluated.

        """
        return len(self.indices)

    @_equation("EQ-GEO-FIELD-001")
    def expand(self, point: Point, order: int) -> list[Entry]:
        """Return the components near a point as power series in the displacement.

        Args:
            point: A checked point of the chart.
            order: The coefficients are right up to this order at least.

        Returns:
            Series and plain numbers; the last index changes first.

        Equation:
            [EQ-GEO-FIELD-001].

        References:
            [EQ-GEO-FIELD-001].

        """
        known = self._known.get(point)
        if known is not None and known[0] >= order:
            return known[1]
        found = self._expansion(point, order)
        if len(self._known) >= _KEPT:
            self._known.pop(next(iter(self._known)))
        self._known[point] = order, found
        return found

    @_equation("EQ-GEO-FIELD-001")
    def at(self, point: Sequence[Any]) -> Tensor:
        """Return the tensor at a point.

        Args:
            point: The coordinates. Whole numbers and fractions with at least one
                ``Fraction`` give exact components if the field is rational.

        Equation:
            [EQ-GEO-FIELD-001].

        References:
            [EQ-GEO-FIELD-001].

        """
        place = self.chart.point(point)
        return from_flat(self.chart, place, self.indices, self.expand(place, 0))

    @_equation("EQ-GEO-FIELD-001")
    def __call__(self, point: Sequence[Any]) -> Any:
        """Return the components at a point as nested tuples, or a single number.

        References:
            [EQ-GEO-FIELD-001].

        """
        return self.at(point).nested()

    # Algebra at every point.

    @_equation("EQ-GEO-TENSOR-001")
    def _same_chart(self, other: TensorField) -> None:
        """Check that two fields have the same coordinates.

        Raises:
            ValueError: If the charts differ.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        if other.chart != self.chart:
            raise ValueError("the fields belong to different charts")

    @_equation("EQ-GEO-TENSOR-002")
    def _sum(self, other: object, sign: int) -> Any:
        """Return a sum or difference.

        Raises:
            ValueError: If the charts or the kinds of the indices differ.

        References:
            [EQ-GEO-TENSOR-002].

        """
        if not isinstance(other, TensorField):
            return NotImplemented
        self._same_chart(other)
        if other.indices != self.indices:
            raise ValueError(
                f"a sum of fields of the kinds {self.indices!r} and "
                f"{other.indices!r} has no meaning"
            )
        return TensorField._made(
            self.chart,
            self.indices,
            lambda point, order: [
                total((a, times(sign, b)))
                for a, b in zip(
                    self.expand(point, order), other.expand(point, order), strict=True
                )
            ],
        )

    @_equation("EQ-GEO-TENSOR-002")
    def __add__(self, other: object) -> TensorField:
        """Return the sum of two fields of the same kind.

        References:
            [EQ-GEO-TENSOR-002].

        """
        found: TensorField = self._sum(other, 1)
        return found

    @_equation("EQ-GEO-TENSOR-002")
    def __sub__(self, other: object) -> TensorField:
        """Return the difference.

        References:
            [EQ-GEO-TENSOR-002].

        """
        found: TensorField = self._sum(other, -1)
        return found

    @_equation("EQ-GEO-TENSOR-002")
    def __neg__(self) -> TensorField:
        """Return the negative.

        References:
            [EQ-GEO-TENSOR-002].

        """
        return self * -1

    @_equation("EQ-GEO-TENSOR-002")
    def __mul__(self, factor: object) -> TensorField:
        """Return the product with a number or a scalar field.

        References:
            [EQ-GEO-TENSOR-002].

        """
        if isinstance(factor, TensorField):
            if factor.indices and self.indices:
                raise ValueError("use outer for the product of two tensor fields")
            return self.outer(factor) if self.indices else factor.outer(self)
        if isinstance(factor, bool) or not isinstance(factor, int | float | Fraction):
            return NotImplemented
        return TensorField._made(
            self.chart,
            self.indices,
            lambda point, order: [times(v, factor) for v in self.expand(point, order)],
        )

    __rmul__ = __mul__

    @_equation("EQ-GEO-TENSOR-002")
    def outer(self, other: TensorField) -> TensorField:
        """Return the tensor product. The indices of the other field come last.

        Equation:
            [EQ-GEO-TENSOR-002].

        References:
            [EQ-GEO-TENSOR-002].

        """
        self._same_chart(other)
        return TensorField._made(
            self.chart,
            self.indices + other.indices,
            lambda point, order: entries.outer(
                self.expand(point, order), other.expand(point, order)
            ),
        )

    @_equation("EQ-GEO-TENSOR-002")
    def contracted(self, first: int, second: int) -> TensorField:
        """Return the sum over an upper and a lower index.

        Raises:
            ValueError: If both are upper or both are lower indices.

        Equation:
            [EQ-GEO-TENSOR-002].

        References:
            [EQ-GEO-TENSOR-002].

        """
        kinds = checked_pair(self.indices, first, second)
        n, rank = self.chart.dimension, self.rank
        return TensorField._made(
            self.chart,
            kinds,
            lambda point, order: entries.contracted(
                self.expand(point, order), n, rank, first, second
            ),
        )

    @_equation("EQ-GEO-TENSOR-002")
    def permuted(self, order: Sequence[int]) -> TensorField:
        """Return the field whose index ``k`` is the index ``order[k]`` of this one.

        Raises:
            ValueError: If ``order`` is not a permutation.

        References:
            [EQ-GEO-TENSOR-002].

        """
        places = list(order)
        if sorted(places) != list(range(self.rank)):
            raise ValueError("order must be a permutation of the positions")
        n, rank = self.chart.dimension, self.rank
        return TensorField._made(
            self.chart,
            "".join(self.indices[k] for k in places),
            lambda point, wanted: entries.permuted(
                self.expand(point, wanted), n, rank, places
            ),
        )

    # Other coordinates.

    @_equation("EQ-GEO-TENSOR-001")
    @_equation("EQ-GEO-FIELD-001")
    @_source("REF-LEE-2012", where=None, relation="background")
    def transformed(self, change: CoordinateMap) -> TensorField:
        """Return the same field in other coordinates.

        For vector fields this is the pushforward.

        Args:
            change: Map from the chart of this field to the new one, with its inverse.

        Raises:
            ValueError: If the charts do not fit or the inverse is missing.

        Equation:
            [EQ-GEO-TENSOR-001], [EQ-GEO-FIELD-001].

        References:
            [EQ-GEO-TENSOR-001], [EQ-GEO-FIELD-001], [REF-LEE-2012].

        """
        if change.source != self.chart:
            raise ValueError("the map must start in the chart of the field")
        if change.target.dimension != self.chart.dimension:
            raise ValueError("a change of coordinates keeps the dimension")
        back = change.inverted()
        n = self.chart.dimension

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the components in the new coordinates.

            References:
                [EQ-GEO-TENSOR-001], [EQ-GEO-FIELD-001].

            """
            inner = back.expand(point, order + 1)
            place = self.chart.point([entries.number(v) for v in inner])
            shifts = [total((v, -a)) for v, a in zip(inner, place, strict=True)]
            components = [substituted(v, shifts) for v in self.expand(place, order)]
            lower = [[slope(v, k) for v in inner] for k in range(n)]
            upper = entries.inverted(list(zip(*lower, strict=True)))
            return multiplied(
                components, n, [upper if k == UP else lower for k in self.indices]
            )

        return TensorField._made(change.target, self.indices, expansion)


@_equation("EQ-GEO-FIELD-001")
def scalar_field(chart: Chart, function: Callable[[Sequence[Any]], Any]) -> TensorField:
    """Return a function on a chart as a field without indices.

    Args:
        chart: The coordinate system.
        function: The value as a function of the list of all coordinates.

    References:
        [EQ-GEO-FIELD-001]. No equation is evaluated.

    """
    return TensorField(chart, "", function)


@_equation("EQ-GEO-FIELD-001")
def vector_field(chart: Chart, function: Callable[[Sequence[Any]], Any]) -> TensorField:
    """Return a vector field, with one upper index.

    Args:
        chart: The coordinate system.
        function: One component per coordinate as a function of all coordinates.

    References:
        [EQ-GEO-FIELD-001]. No equation is evaluated.

    """
    return TensorField(chart, UP, function)


@_equation("EQ-GEO-FIELD-001")
@_source("REF-LEE-2012", where=None, relation="background")
def pullback(change: CoordinateMap, field: TensorField) -> TensorField:
    """Return a field with lower indices on the source of a map.

    For an embedding and the Euclidean metric this is the induced metric.

    Args:
        change: The map. Its charts can have different dimensions.
        field: A field on the target without upper indices.

    Raises:
        ValueError: If the field has an upper index or another chart.

    Equation:
        [EQ-GEO-FIELD-001].

    References:
        [EQ-GEO-FIELD-001], [REF-LEE-2012].

    """
    if field.chart != change.target:
        raise ValueError("the field must live on the target of the map")
    if UP in field.indices:
        raise ValueError(
            "only lower indices can be pulled back; use transformed for a map with an "
            "inverse"
        )
    n, m = change.source.dimension, change.target.dimension

    def expansion(point: Point, order: int) -> list[Entry]:
        """Return the components on the source.

        References:
            [EQ-GEO-FIELD-001].

        """
        inner = change.expand(point, order + 1)
        place = change.target.point([entries.number(v) for v in inner])
        shifts = [total((v, -a)) for v, a in zip(inner, place, strict=True)]
        components = [substituted(v, shifts) for v in field.expand(place, order)]
        rows = [[slope(v, k) for v in inner] for k in range(n)]
        return multiplied(components, m, [rows] * field.rank)

    return TensorField._made(change.source, DOWN * field.rank, expansion)


@_equation("EQ-GEO-FIELD-002")
@_source("REF-LEE-2012", where=None, relation="background")
def lie_derivative(vector: TensorField, field: TensorField) -> TensorField:
    """Return the rate of change of a field along the flow of a vector field.

    A vector field whose flow keeps a metric gives zero for this metric.

    Args:
        vector: A vector field.
        field: Any tensor field on the same chart.

    Raises:
        ValueError: If the first field is no vector field or the charts differ.

    Equation:
        [EQ-GEO-FIELD-002].

    References:
        [EQ-GEO-FIELD-002], [REF-LEE-2012].

    """
    if vector.indices != UP:
        raise ValueError("a Lie derivative needs a vector field")
    vector._same_chart(field)
    n, rank = field.chart.dimension, field.rank

    def expansion(point: Point, order: int) -> list[Entry]:
        """Return the components of the derivative.

        References:
            [EQ-GEO-FIELD-002].

        """
        flow = vector.expand(point, order + 1)
        rows = field.expand(point, order + 1)
        slopes = [[slope(v, k) for k in range(n)] for v in flow]
        steps = [n ** (rank - 1 - k) for k in range(rank)]
        found = []
        for place, value in enumerate(rows):
            terms = [times(flow[k], slope(value, k)) for k in range(n)]
            for kind, step in zip(field.indices, steps, strict=True):
                i = place // step % n
                for k in range(n):
                    other = rows[place + (k - i) * step]
                    if kind == UP:
                        terms.append(times(-1, times(other, slopes[i][k])))
                    else:
                        terms.append(times(other, slopes[k][i]))
            found.append(total(terms))
        return found

    return TensorField._made(field.chart, field.indices, expansion)


@_equation("EQ-GEO-FIELD-002")
@_source("REF-LEE-2012", where=None, relation="background")
def lie_bracket(first: TensorField, second: TensorField) -> TensorField:
    """Return the commutator of two vector fields.

    Raises:
        ValueError: If one of them is no vector field.

    Equation:
        [EQ-GEO-FIELD-002].

    References:
        [EQ-GEO-FIELD-002], [REF-LEE-2012].

    """
    if second.indices != UP:
        raise ValueError("a bracket needs two vector fields")
    return lie_derivative(first, second)
