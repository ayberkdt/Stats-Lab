"""Metrics: lengths, connection, covariant derivative and curvature.

A metric gives lengths and angles in any coordinates. From it follow the connection of
Levi-Civita, the derivative of fields that does not depend on the coordinates, and the
curvature. Everything is computed from the power series of the components of the metric,
so that second and third derivatives have no error but rounding
([EQ-GEO-METRIC-002], [EQ-GEO-METRIC-003]). Metrics with any signature are allowed.

Conventions: ``R^i_jkl = d_k G^i_lj - d_l G^i_kj + G^i_km G^m_lj - G^i_lm G^m_kj`` with
the kinds ``"uddd"``, ``R_jl = R^i_jil``, and the scalar ``g^jl R_jl``. A sphere has a
positive curvature. The derivative index of a covariant derivative is the last one.

Main entry points:
    ``Metric``: from a matrix of functions, or with ``Metric.induced`` from an embedding
        or from curvilinear coordinates.
    ``Metric.covariant_derivative``, ``riemann``, ``ricci``, ``scalar_curvature``,
        ``einstein``, ``weyl``, ``sectional_curvature``.
    ``Metric.gradient``, ``divergence``, ``laplacian``: vector analysis in any
        coordinates.
    ``Metric.hodge``, ``codifferential``: the metric acting on forms.
    ``ConnectionCoefficients``: Christoffel symbols with their own rule for a change of
        coordinates.

Assumptions:
    The metric is symmetric and not singular where it is used.

Common pitfalls:
    - Components in curvilinear coordinates are not the physical ones: the gradient in
      polar coordinates has the component ``f_phi / r^2``, not ``f_phi / r``.
    - Christoffel symbols are not the components of a tensor.

References:
    [EQ-GEO-METRIC-001], [EQ-GEO-METRIC-002], [EQ-GEO-METRIC-003],
    [EQ-GEO-METRIC-004], [REF-LEE-2018], [REF-WALD-1984].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.differential_algebra import TruncatedSeries
from uncertis.numerics.geometry import _entries as entries
from uncertis.numerics.geometry._entries import (
    Entry,
    Number,
    slope,
    times,
    total,
)
from uncertis.numerics.geometry.charts import Chart, CoordinateMap, Point
from uncertis.numerics.geometry.fields import TensorField, pullback
from uncertis.numerics.geometry.forms import DifferentialForm, increasing
from uncertis.numerics.geometry.tensors import DOWN, UP, Tensor
from uncertis.numerics.linalg import symmetric_eigen

__all__ = ["ConnectionCoefficients", "Metric"]

Half = Fraction(1, 2)


@dataclass(frozen=True, slots=True)
class ConnectionCoefficients:
    """The Christoffel symbols of a metric at a point.

    ``symbols[k][i][j]`` is the component ``k`` of the derivative of the basis vector
    ``j`` in the direction ``i``. They are not a tensor: in Cartesian coordinates of a
    plane all are zero, in polar coordinates they are not.

    Attributes:
        chart: The coordinate system.
        point: The coordinates of the point.
        symbols: The numbers.

    References:
        [EQ-GEO-METRIC-002], [REF-LEE-2018].

    """

    chart: Chart
    point: Point
    symbols: tuple[tuple[tuple[Number, ...], ...], ...]

    @_equation("EQ-GEO-METRIC-002")
    @_source("REF-LEE-2018", where=None, relation="background")
    def transformed(self, change: CoordinateMap) -> ConnectionCoefficients:
        """Return the symbols in other coordinates.

        Args:
            change: Map from the chart of these symbols to the new one.

        Raises:
            ArithmeticError: If the map is singular at the point.
            ValueError: If the charts do not fit.

        Equation:
            [EQ-GEO-METRIC-002].

        References:
            [EQ-GEO-METRIC-002], [REF-LEE-2018]. The second derivatives of the map
            enter, which is not so for tensors.

        """
        if change.source != self.chart:
            raise ValueError("the map must start in the chart of the symbols")
        n = self.chart.dimension
        rows = change.expand(self.point, 2)
        first = [[slope(v, i) for i in range(n)] for v in rows]
        forward = [[entries.number(v) for v in row] for row in first]
        back = entries.inverted(forward)
        every = range(n)
        mixed = [
            [
                [
                    total(
                        (
                            *(
                                times(forward[c][k], self.symbols[k][i][j])
                                for k in every
                            ),
                            -entries.number(slope(first[c][i], j)),
                        )
                    )
                    for j in every
                ]
                for i in every
            ]
            for c in every
        ]
        found = tuple(
            tuple(
                tuple(
                    entries.number(
                        total(
                            times(times(mixed[c][i][j], back[i][a]), back[j][b])
                            for i in every
                            for j in every
                        )
                    )
                    for b in every
                )
                for a in every
            )
            for c in every
        )
        return ConnectionCoefficients(change.target, change(self.point), found)


class Metric:
    """A metric on a chart.

    Args:
        chart: The coordinate system.
        function: The matrix of the components as a function of the list of all
            coordinates.

    References:
        [EQ-GEO-METRIC-001], [REF-LEE-2018].

    """

    __slots__ = (
        "_connection",
        "_curvature",
        "chart",
        "inverse",
        "source",
        "tensor",
    )

    @_equation("EQ-GEO-METRIC-001")
    def __init__(self, chart: Chart, function: Callable[[Sequence[Any]], Any]) -> None:
        """Store the components as a field.

        References:
            [EQ-GEO-METRIC-001]. No equation is evaluated.

        """
        self._start(TensorField(chart, DOWN + DOWN, function), function)

    @_equation("EQ-GEO-METRIC-001")
    def _start(
        self, field: TensorField, source: Callable[[Sequence[Any]], Any] | None
    ) -> None:
        """Prepare the fields that follow from the metric.

        References:
            [EQ-GEO-METRIC-001]. No equation is evaluated.

        """
        n = field.chart.dimension
        self.chart = field.chart
        # The matrix as a function of any kind of numbers, if there is one.
        self.source = source

        def checked(point: Point, order: int) -> list[Entry]:
            """Return the components after a check of their symmetry.

            References:
                [EQ-GEO-METRIC-001]. No equation is evaluated.

            """
            flat = field.expand(point, order)
            size = max(abs(float(entries.number(v))) for v in flat)
            for i in range(n):
                for j in range(i):
                    a, b = (entries.number(flat[k]) for k in (i * n + j, j * n + i))
                    if not abs(float(a - b)) <= 1e-12 * size:
                        raise ValueError("the matrix of a metric must be symmetric")
                    flat[j * n + i] = flat[i * n + j]
            return flat

        self.tensor = TensorField._made(field.chart, DOWN + DOWN, checked)
        self.inverse = TensorField._made(
            field.chart,
            UP + UP,
            lambda point, order: [
                v
                for row in entries.inverted(
                    _matrix(self.tensor.expand(point, order), n)
                )
                for v in row
            ],
        )
        self._connection: dict[Point, tuple[int, list[Entry]]] = {}
        self._curvature: TensorField | None = None

    @classmethod
    @_equation("EQ-GEO-METRIC-001")
    def of_field(cls, field: TensorField) -> Metric:
        """Return the metric with the components of a field with two lower indices.

        Raises:
            ValueError: If the field is of another kind.

        References:
            [EQ-GEO-METRIC-001]. No equation is evaluated.

        """
        if field.indices != DOWN + DOWN:
            raise ValueError("a metric has two lower indices")
        metric = object.__new__(cls)
        metric._start(field, None)
        return metric

    @classmethod
    @_equation("EQ-GEO-METRIC-001")
    def euclidean(cls, chart: Chart) -> Metric:
        """Return the metric whose matrix is one in this chart.

        References:
            [EQ-GEO-METRIC-001]. No equation is evaluated.

        """
        n = chart.dimension
        rows = [[int(i == j) for j in range(n)] for i in range(n)]
        return cls(chart, lambda _: rows)

    @classmethod
    @_equation("EQ-GEO-METRIC-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def induced(cls, change: CoordinateMap, ambient: Metric | None = None) -> Metric:
        """Return the metric that a map brings to its source.

        Args:
            change: An embedding, such as a surface with two parameters in space, or a
                change of coordinates.
            ambient: Metric of the target. The default is the Euclidean one.

        Raises:
            ValueError: If the charts do not fit.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001], [REF-LEE-2018].

        """
        outer = cls.euclidean(change.target) if ambient is None else ambient
        metric = object.__new__(cls)
        metric._start(pullback(change, outer.tensor), _recordable(change, outer))
        return metric

    # Lengths and indices.

    @_equation("EQ-GEO-METRIC-001")
    def inner(self, first: Tensor, second: Tensor) -> Number:
        """Return the scalar product of two tensors of the same kind at a point.

        Raises:
            ValueError: If the tensors do not fit.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001].

        """
        if first.indices != second.indices:
            raise ValueError("a scalar product needs two tensors of the same kind")
        first._same_place(second)
        other = second
        for k in range(second.rank):
            other = (
                self.lowered(other, k)
                if other.indices[k] == UP
                else self.raised(other, k)
            )
        found = total(
            times(a, b) for a, b in zip(first.components, other.components, strict=True)
        )
        return entries.number(found)

    @_equation("EQ-GEO-METRIC-001")
    def size(self, value: Tensor) -> float:
        """Return the length of a tensor, the root of its scalar product with itself.

        Raises:
            ValueError: If this product is negative, as for some vectors in a metric of
                another signature.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001].

        """
        square = float(self.inner(value, value))
        if square < 0.0:
            raise ValueError("the square of this length is negative")
        return math.sqrt(square)

    @_equation("EQ-GEO-METRIC-001")
    def lowered(self, value: Tensor, index: int) -> Tensor:
        """Return a tensor with an upper index made a lower one, in its place.

        Raises:
            ValueError: If the index is a lower one already or the chart differs.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001].

        """
        return self._moved(value, index, UP, self.tensor)

    @_equation("EQ-GEO-METRIC-001")
    def raised(self, value: Tensor, index: int) -> Tensor:
        """Return a tensor with a lower index made an upper one, in its place.

        Raises:
            ValueError: If the index is an upper one already or the chart differs.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001].

        """
        return self._moved(value, index, DOWN, self.inverse)

    @_equation("EQ-GEO-METRIC-001")
    def _moved(
        self, value: Tensor, index: int, kind: str, matrix: TensorField
    ) -> Tensor:
        """Return a tensor with one index multiplied by a matrix.

        References:
            [EQ-GEO-METRIC-001].

        """
        if value.chart != self.chart:
            raise ValueError("the tensor belongs to another chart")
        if not 0 <= index < value.rank or value.indices[index] != kind:
            raise ValueError(f"index {index} is not of the kind {kind!r}")
        other = matrix.at(value.point)
        found = other.outer(value).contracted(1, index + 2)
        order = [*range(1, index + 1), 0, *range(index + 1, value.rank)]
        return found.permuted(order)

    @_equation("EQ-GEO-METRIC-001")
    def field_lowered(self, field: TensorField, index: int) -> TensorField:
        """Return a field with an upper index made a lower one, in its place.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001].

        """
        return self._field_moved(field, index, self.tensor)

    @_equation("EQ-GEO-METRIC-001")
    def field_raised(self, field: TensorField, index: int) -> TensorField:
        """Return a field with a lower index made an upper one, in its place.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001].

        """
        return self._field_moved(field, index, self.inverse)

    @staticmethod
    @_equation("EQ-GEO-METRIC-001")
    def _field_moved(
        field: TensorField, index: int, matrix: TensorField
    ) -> TensorField:
        """Return a field with one index multiplied by a matrix.

        References:
            [EQ-GEO-METRIC-001].

        """
        if not 0 <= index < field.rank:
            raise ValueError("there is no such index")
        found = matrix.outer(field).contracted(1, index + 2)
        order = [*range(1, index + 1), 0, *range(index + 1, field.rank)]
        return found.permuted(order)

    @_equation("EQ-GEO-METRIC-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def signature(self, point: Sequence[Any]) -> tuple[int, int]:
        """Return how many directions have a positive and a negative square.

        References:
            [EQ-GEO-METRIC-001], [REF-LEE-2018].

        """
        rows = [[float(v) for v in row] for row in self.tensor.at(point).nested()]
        values, _ = symmetric_eigen(tuple(map(tuple, rows)))
        return sum(v > 0.0 for v in values), sum(v < 0.0 for v in values)

    @_equation("EQ-GEO-METRIC-001")
    @_source("REF-LEE-2018", where=None, relation="background")
    def volume_density(self) -> TensorField:
        """Return the root of the absolute value of the determinant.

        It is the volume of the unit of the coordinates. It is a scalar field on the
        chart, but it changes with the chart.

        Equation:
            [EQ-GEO-METRIC-001].

        References:
            [EQ-GEO-METRIC-001], [REF-LEE-2018].

        """
        n = self.chart.dimension

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the root of the determinant.

            References:
                [EQ-GEO-METRIC-001].

            """
            value = entries.determinant(_matrix(self.tensor.expand(point, order), n))
            positive = entries.number(value) > 0
            return [_root(value if positive else -value)]

        return TensorField._made(self.chart, "", expansion)

    # Connection.

    @_equation("EQ-GEO-METRIC-002")
    def _symbols(self, point: Point, order: int) -> list[Entry]:
        """Return the Christoffel symbols as power series, ``k`` first.

        References:
            [EQ-GEO-METRIC-002].

        """
        known = self._connection.get(point)
        if known is not None and known[0] >= order:
            return known[1]
        n = self.chart.dimension
        rows = self.tensor.expand(point, order + 1)
        inverse = self.inverse.expand(point, order)
        # slopes[i][j][k] is the derivative of g_ij in the direction k.
        slopes = [
            [[slope(rows[i * n + j], k) for k in range(n)] for j in range(n)]
            for i in range(n)
        ]
        exact = isinstance(point[0], Fraction)
        half = Half if exact else 0.5
        lower = [
            [
                [
                    times(
                        half,
                        total(
                            (
                                slopes[j][m][i],
                                slopes[i][m][j],
                                times(-1, slopes[i][j][m]),
                            )
                        ),
                    )
                    for m in range(n)
                ]
                for j in range(i + 1)
            ]
            for i in range(n)
        ]
        found = [
            total(
                times(inverse[k * n + m], lower[max(i, j)][min(i, j)][m])
                for m in range(n)
            )
            if j <= i
            else 0
            for k in range(n)
            for i in range(n)
            for j in range(n)
        ]
        for k, i in itertools.product(range(n), repeat=2):
            for j in range(i):
                found[(k * n + j) * n + i] = found[(k * n + i) * n + j]
        if len(self._connection) >= 6:
            self._connection.pop(next(iter(self._connection)))
        self._connection[point] = order, found
        return found

    @_equation("EQ-GEO-METRIC-002")
    @_source("REF-LEE-2018", where=None, relation="background")
    def christoffel(self, point: Sequence[Any]) -> ConnectionCoefficients:
        """Return the Christoffel symbols at a point.

        Equation:
            [EQ-GEO-METRIC-002].

        References:
            [EQ-GEO-METRIC-002], [REF-LEE-2018].

        """
        place = self.chart.point(point)
        numbers = [entries.number(v) for v in self._symbols(place, 0)]
        if not isinstance(place[0], Fraction):
            numbers = [float(v) for v in numbers]
        return ConnectionCoefficients(
            self.chart, place, entries.nested(numbers, self.chart.dimension, 3)
        )

    @_equation("EQ-GEO-METRIC-002")
    @_source("REF-LEE-2018", where=None, relation="background")
    def covariant_derivative(self, field: TensorField) -> TensorField:
        """Return the covariant derivative. Its lower index comes last.

        Args:
            field: Any tensor field on the chart of the metric.

        Raises:
            ValueError: If the charts differ.

        Equation:
            [EQ-GEO-METRIC-002].

        References:
            [EQ-GEO-METRIC-002], [REF-LEE-2018].

        """
        if field.chart != self.chart:
            raise ValueError("the field belongs to another chart")
        n, rank = self.chart.dimension, field.rank
        steps = [n ** (rank - 1 - k) for k in range(rank)]

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the partial derivatives with one term per index.

            References:
                [EQ-GEO-METRIC-002].

            """
            rows = field.expand(point, order + 1)
            symbols = self._symbols(point, order) if rank else []
            found = []
            for place, value in enumerate(rows):
                for k in range(n):
                    terms = [slope(value, k)]
                    for kind, step in zip(field.indices, steps, strict=True):
                        i = place // step % n
                        for m in range(n):
                            other = rows[place + (m - i) * step]
                            if kind == UP:
                                terms.append(times(symbols[(i * n + k) * n + m], other))
                            else:
                                terms.append(
                                    times(
                                        -1,
                                        times(symbols[(m * n + k) * n + i], other),
                                    )
                                )
                    found.append(total(terms))
            return found

        return TensorField._made(self.chart, field.indices + DOWN, expansion)

    # Curvature.

    @property
    @_equation("EQ-GEO-METRIC-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    @_source("REF-WALD-1984", where=None, relation="background")
    def riemann(self) -> TensorField:
        """Return the curvature tensor ``R^i_jkl``.

        Equation:
            [EQ-GEO-METRIC-003].

        References:
            [EQ-GEO-METRIC-003], [REF-LEE-2018], [REF-WALD-1984].

        """
        if self._curvature is None:
            self._curvature = TensorField._made(self.chart, UP + DOWN * 3, self._curved)
        return self._curvature

    @_equation("EQ-GEO-METRIC-003")
    def _curved(self, point: Point, order: int) -> list[Entry]:
        """Return the components of the curvature tensor.

        References:
            [EQ-GEO-METRIC-003].

        """
        n = self.chart.dimension
        symbols = self._symbols(point, order + 1)

        def symbol(k: int, i: int, j: int) -> Entry:
            """Return a Christoffel symbol with the upper index ``k``.

            References:
                [EQ-GEO-METRIC-002]. No equation is evaluated.

            """
            return symbols[(k * n + i) * n + j]

        found: list[Entry] = [0] * n**4
        for i, j in itertools.product(range(n), repeat=2):
            for k, m in itertools.combinations(range(n), 2):
                value = total(
                    (
                        slope(symbol(i, m, j), k),
                        times(-1, slope(symbol(i, k, j), m)),
                        *(times(symbol(i, k, p), symbol(p, m, j)) for p in range(n)),
                        *(
                            times(-1, times(symbol(i, m, p), symbol(p, k, j)))
                            for p in range(n)
                        ),
                    )
                )
                found[((i * n + j) * n + k) * n + m] = value
                found[((i * n + j) * n + m) * n + k] = times(-1, value)
        return found

    @property
    @_equation("EQ-GEO-METRIC-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def ricci(self) -> TensorField:
        """Return the Ricci tensor ``R_jl = R^i_jil``.

        Equation:
            [EQ-GEO-METRIC-003].

        References:
            [EQ-GEO-METRIC-003], [REF-LEE-2018].

        """
        return self.riemann.contracted(0, 2)

    @property
    @_equation("EQ-GEO-METRIC-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def scalar_curvature(self) -> TensorField:
        """Return the scalar curvature, the trace of the Ricci tensor.

        Equation:
            [EQ-GEO-METRIC-003].

        References:
            [EQ-GEO-METRIC-003], [REF-LEE-2018].

        """
        return self.field_raised(self.ricci, 0).contracted(0, 1)

    @property
    @_equation("EQ-GEO-METRIC-003")
    @_source("REF-WALD-1984", where=None, relation="background")
    def einstein(self) -> TensorField:
        """Return the Einstein tensor ``R_ij - g_ij R / 2``.

        Equation:
            [EQ-GEO-METRIC-003].

        References:
            [EQ-GEO-METRIC-003], [REF-WALD-1984]. Its divergence is zero.

        """
        return self.ricci - self.tensor * self.scalar_curvature * Half

    @property
    @_equation("EQ-GEO-METRIC-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def weyl(self) -> TensorField:
        """Return the part of the curvature without traces, with lower indices.

        Raises:
            ValueError: If the dimension is less than three.

        Equation:
            [EQ-GEO-METRIC-003].

        References:
            [EQ-GEO-METRIC-003], [REF-LEE-2018]. It is zero exactly for metrics that
            are flat up to a factor, for four dimensions and more.

        """
        n = self.chart.dimension
        if n < 3:
            raise ValueError("this tensor needs three dimensions")
        whole = self.field_lowered(self.riemann, 0)
        # (g . h)_ijkl = g_ik h_jl + g_jl h_ik - g_il h_jk - g_jk h_il.
        part = self.ricci * Fraction(1, n - 2) - (
            self.tensor * self.scalar_curvature * Fraction(1, 2 * (n - 1) * (n - 2))
        )
        product = self.tensor.outer(part)
        return (
            whole
            - product.permuted((0, 2, 1, 3))
            - product.permuted((2, 0, 3, 1))
            + product.permuted((0, 2, 3, 1))
            + product.permuted((2, 0, 1, 3))
        )

    @_equation("EQ-GEO-METRIC-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def sectional_curvature(self, first: Tensor, second: Tensor) -> float:
        """Return the curvature of the surface that two vectors span.

        Raises:
            ArithmeticError: If the vectors span no area.
            ValueError: If they are no vectors at the same point.

        Equation:
            [EQ-GEO-METRIC-003].

        References:
            [EQ-GEO-METRIC-003], [REF-LEE-2018].

        """
        if first.indices != UP or second.indices != UP:
            raise ValueError("two vectors are needed")
        first._same_place(second)
        a, b = float(self.inner(first, first)), float(self.inner(second, second))
        c = float(self.inner(first, second))
        area = a * b - c * c
        if not abs(area) > 1e-14 * (abs(a * b) + c * c):
            raise ArithmeticError("the vectors span no area")
        whole = self.lowered(self.riemann.at(first.point), 0)
        return float(whole(first, second, first, second)) / area

    # Vector analysis.

    @_equation("EQ-GEO-METRIC-004")
    @_source("REF-LEE-2018", where=None, relation="background")
    def gradient(self, scalar: TensorField) -> TensorField:
        """Return the gradient of a scalar field as a vector field.

        Raises:
            ValueError: If the field has an index.

        Equation:
            [EQ-GEO-METRIC-004].

        References:
            [EQ-GEO-METRIC-004], [REF-LEE-2018].

        """
        if scalar.indices:
            raise ValueError("a gradient needs a scalar field")
        return self.field_raised(self.covariant_derivative(scalar), 0)

    @_equation("EQ-GEO-METRIC-004")
    @_source("REF-LEE-2018", where=None, relation="background")
    def divergence(self, field: TensorField) -> TensorField:
        """Return the divergence over the first index.

        Args:
            field: A field whose first index is an upper one.

        Raises:
            ValueError: If the first index is not an upper one.

        Equation:
            [EQ-GEO-METRIC-004].

        References:
            [EQ-GEO-METRIC-004], [REF-LEE-2018].

        """
        if not field.indices.startswith(UP):
            raise ValueError("a divergence needs an upper index in front")
        return self.covariant_derivative(field).contracted(0, field.rank)

    @_equation("EQ-GEO-METRIC-004")
    @_source("REF-LEE-2018", where=None, relation="background")
    def laplacian(self, scalar: TensorField) -> TensorField:
        """Return the operator of Laplace and Beltrami for a scalar field.

        Equation:
            [EQ-GEO-METRIC-004].

        References:
            [EQ-GEO-METRIC-004], [REF-LEE-2018]. The divergence of the gradient.

        """
        return self.divergence(self.gradient(scalar))

    # Forms.

    @_equation("EQ-GEO-FORM-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    @_source("REF-WALD-1984", where=None, relation="background")
    def hodge(self, form: DifferentialForm) -> DifferentialForm:
        """Return the Hodge dual, a form of the complementary degree.

        The orientation is that of the order of the coordinates.

        Raises:
            ValueError: If the charts differ or the degree is above the dimension.

        Equation:
            [EQ-GEO-FORM-003].

        References:
            [EQ-GEO-FORM-003], [REF-LEE-2018], [REF-WALD-1984].

        """
        n, k = self.chart.dimension, form.degree
        if form.chart != self.chart or k > n:
            raise ValueError("the form does not fit the metric")
        density = self.volume_density()
        places = increasing(n, k)

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the raised components with the sign of the other indices.

            References:
                [EQ-GEO-FORM-003].

            """
            flat = form.expand(point, order)
            inverse = _matrix(self.inverse.expand(point, order), n)
            scale = density.expand(point, order)[0]
            upper = {
                index: total(
                    times(
                        value,
                        entries.determinant(
                            [[inverse[i][j] for j in other] for i in index]
                        ),
                    )
                    for value, other in zip(flat, places, strict=True)
                    if not entries.is_zero(value)
                )
                for index in places
            }
            found = []
            for index in increasing(n, n - k):
                other = tuple(i for i in range(n) if i not in index)
                sign = entries.parity(other + index)
                found.append(times(sign, times(scale, upper[other])))
            return found

        return DifferentialForm._made(self.chart, n - k, expansion)

    @_equation("EQ-GEO-FORM-003")
    @_source("REF-LEE-2018", where=None, relation="background")
    def codifferential(self, form: DifferentialForm) -> DifferentialForm:
        """Return the adjoint of the exterior derivative, a form of one degree less.

        For a form of degree one it is the negative divergence of the vector field with
        the same components.

        Raises:
            ValueError: If the degree is zero.

        Equation:
            [EQ-GEO-FORM-003].

        References:
            [EQ-GEO-FORM-003], [REF-LEE-2018].

        """
        n, k = self.chart.dimension, form.degree
        if not k:
            raise ValueError("a form of degree zero has no codifferential")
        found = self.hodge(self.hodge(form).derivative())
        plain = -1 if (n * (k + 1) + 1) % 2 else 1

        def expansion(point: Point, order: int) -> list[Entry]:
            """Return the components with the sign of the determinant.

            References:
                [EQ-GEO-FORM-003].

            """
            flat = self.tensor.expand(point, 0)
            value = entries.number(entries.determinant(_matrix(flat, n)))
            sign = plain if value > 0 else -plain
            return [times(sign, v) for v in found.expand(point, order)]

        return DifferentialForm._made(self.chart, k - 1, expansion)


@_equation("EQ-GEO-METRIC-001")
def _recordable(
    change: CoordinateMap, outer: Metric
) -> Callable[[Sequence[Any]], Any] | None:
    """Return an induced metric as a function of any kind of numbers.

    References:
        [EQ-GEO-METRIC-001]. Derivatives of the recorded map.

    """
    inside = outer.source
    if inside is None:
        return None
    n, m = change.source.dimension, change.target.dimension
    path = trace_program(lambda x: list(change.function(x)), n)
    slopes = path.jacobian(range(n))

    def source(x: Sequence[Any]) -> list[list[Any]]:
        """Return the matrix at a point.

        References:
            [EQ-GEO-METRIC-001].

        """
        flat = slopes.evaluate(list(x))
        rows = inside(path.evaluate(list(x)))
        found: list[list[Any]] = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                terms = [
                    rows[a][b] * flat[a * n + i] * flat[b * n + j]
                    for a in range(m)
                    for b in range(m)
                    if not (isinstance(rows[a][b], int | float) and rows[a][b] == 0)
                ]
                found[i][j] = found[j][i] = admath.fsum(terms)
        return found

    return source


@_equation("EQ-GEO-METRIC-001")
def _matrix(flat: Sequence[Entry], n: int) -> list[list[Entry]]:
    """Return a flat list as rows.

    References:
        [EQ-GEO-METRIC-001]. No equation is evaluated.

    """
    return [list(flat[i * n : (i + 1) * n]) for i in range(n)]


@_equation("EQ-GEO-METRIC-001")
def _root(value: Entry) -> Entry:
    """Return a root. Exact numbers need an exact root.

    Raises:
        ArithmeticError: If the root of a fraction or of an exact series is not
            rational.

    References:
        [EQ-GEO-METRIC-001]. No equation is evaluated.

    """
    if isinstance(value, TruncatedSeries):
        if not value.exact:
            return value**0.5
        start = _root(value.taylor_coefficient((0,) * value.dimension))
        # Newton steps double the number of exact orders.
        found = value * 0 + start
        for _ in range(value.order.bit_length() + 1):
            found = (found + value / found) * Half
        return found
    if isinstance(value, float):
        return math.sqrt(value)
    whole = Fraction(value)
    top, bottom = math.isqrt(whole.numerator), math.isqrt(whole.denominator)
    if top * top != whole.numerator or bottom * bottom != whole.denominator:
        raise ArithmeticError(
            "the root of the determinant is not rational here; use floats"
        )
    return Fraction(top, bottom)
