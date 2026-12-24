"""Tensors at a point, with the kind of every index.

A tensor of the kind ``"udd"`` has one upper and two lower indices. An upper index
belongs to vectors, a lower one to linear functions of vectors. In other coordinates
the components change with the derivatives of the map, upper indices with the matrix of
derivatives and lower ones with its inverse ([EQ-GEO-TENSOR-001]). The chart, the point
and the kinds of the indices are part of the object, and operations that make no sense
raise an error: a sum of tensors at different points, or a contraction of two lower
indices.

These tensors have a geometric meaning. For tables with many indices and small ranks see
:mod:`uncertis.numerics.tensor`.

Main entry points:
    ``Tensor``: components at a point with ``outer``, ``contracted``, ``permuted``,
        ``symmetric_part``, ``antisymmetric_part``, ``transformed`` and evaluation.

Assumptions:
    Components are real numbers, floats or fractions.

Common pitfalls:
    - The position of an index matters. ``T[i, j]`` of the kind ``"ud"`` has the upper
      index first.
    - Indices are lowered and raised with a metric. This is an operation of
      :class:`~uncertis.numerics.geometry.Metric`.

References:
    [EQ-GEO-TENSOR-001], [EQ-GEO-TENSOR-002], [REF-LEE-2012], [REF-WALD-1984].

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
from uncertis.numerics.geometry import _entries as entries
from uncertis.numerics.geometry._entries import Number
from uncertis.numerics.geometry.charts import Chart, CoordinateMap, Point

__all__ = ["Tensor", "tensor"]

UP, DOWN = "u", "d"


@_equation("EQ-GEO-TENSOR-001")
def checked_kinds(indices: str) -> str:
    """Return the kinds of the indices of a tensor.

    Raises:
        ValueError: If a letter is not ``u`` or ``d``.

    References:
        [EQ-GEO-TENSOR-001]. No equation is evaluated.

    """
    if not isinstance(indices, str) or set(indices) - {UP, DOWN}:
        raise ValueError("indices are given as a string of 'u' (upper) and 'd' (lower)")
    return indices


@_equation("EQ-GEO-TENSOR-001")
def same_point(first: Point, second: Point) -> bool:
    """Return whether two points are the same up to rounding.

    Points of two integrations that end at the same place differ in their last digits.

    References:
        [EQ-GEO-TENSOR-001]. No equation is evaluated.

    """
    if first == second:
        return True
    if isinstance(first[0], Fraction) and isinstance(second[0], Fraction):
        return False
    size = 1.0 + max(abs(float(v)) for v in first)
    return all(
        abs(float(a) - float(b)) <= 1e-12 * size
        for a, b in zip(first, second, strict=True)
    )


@_equation("EQ-GEO-TENSOR-001")
def multiplied(
    components: Sequence[Any], dimension: int, matrices: Sequence[Sequence[Any]]
) -> list[Any]:
    """Return ``sum M_1[i, a] M_2[j, b] ... T[a, b, ...]``.

    The matrices may have another number of rows than columns.

    References:
        [EQ-GEO-TENSOR-001]. One index after the other.

    """
    found = list(components)
    rank = len(matrices)
    for k in range(rank - 1, -1, -1):
        matrix = matrices[k]
        # The last index is multiplied and becomes the first one.
        rows = [found[i : i + dimension] for i in range(0, len(found), dimension)]
        found = [
            entries.total(entries.times(m, v) for m, v in zip(line, row, strict=True))
            for line in matrix
            for row in rows
        ]
    return found


@dataclass(frozen=True, slots=True)
class Tensor:
    """The components of a tensor at a point.

    Attributes:
        chart: The coordinate system.
        point: The coordinates of the point.
        indices: One letter per index, ``u`` for upper and ``d`` for lower ones.
        components: All components; the last index changes first.

    References:
        [EQ-GEO-TENSOR-001], [REF-LEE-2012].

    """

    chart: Chart
    point: Point
    indices: str
    components: tuple[Number, ...]

    @_equation("EQ-GEO-TENSOR-001")
    def __post_init__(self) -> None:
        """Check the shape.

        Raises:
            ValueError: If the number of components does not fit the indices.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        checked_kinds(self.indices)
        if len(self.components) != self.chart.dimension ** len(self.indices):
            raise ValueError("the number of components does not fit the indices")

    @property
    @_equation("EQ-GEO-TENSOR-001")
    def rank(self) -> int:
        """Return the number of indices.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        return len(self.indices)

    @_equation("EQ-GEO-TENSOR-001")
    def __getitem__(self, index: int | tuple[int, ...]) -> Number:
        """Return a component.

        Raises:
            IndexError: If the number of indices is wrong or one is out of range.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        places = index if isinstance(index, tuple) else (index,)
        n = self.chart.dimension
        if len(places) != self.rank or not all(0 <= i < n for i in places):
            raise IndexError(f"{self.rank} indices from 0 to {n - 1} are needed")
        return self.components[entries.position(places, n)]

    @_equation("EQ-GEO-TENSOR-001")
    def nested(self) -> Any:
        """Return the components as nested tuples.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        return entries.nested(self.components, self.chart.dimension, self.rank)

    @property
    @_equation("EQ-GEO-TENSOR-001")
    def largest(self) -> float:
        """Return the largest absolute value of a component.

        It depends on the coordinates. For a size that does not, use a metric.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        return max(abs(float(v)) for v in self.components)

    @_equation("EQ-GEO-TENSOR-001")
    def _like(self, components: Sequence[Any], indices: str | None = None) -> Tensor:
        """Return a tensor at the same point.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        kinds = self.indices if indices is None else indices
        return from_flat(self.chart, self.point, kinds, components)

    @_equation("EQ-GEO-TENSOR-001")
    def _same_place(self, other: Tensor) -> None:
        """Check that two tensors belong to the same point, up to rounding.

        Raises:
            ValueError: If the chart or the point differs.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        if other.chart != self.chart or not same_point(self.point, other.point):
            raise ValueError(
                "tensors at different points or in different charts cannot be "
                "combined; transport or transform one of them first"
            )

    @_equation("EQ-GEO-TENSOR-002")
    def _sum(self, other: object, sign: int) -> Any:
        """Return a sum or difference.

        Raises:
            ValueError: If points or indices differ.

        References:
            [EQ-GEO-TENSOR-002].

        """
        if not isinstance(other, Tensor):
            return NotImplemented
        self._same_place(other)
        if other.indices != self.indices:
            raise ValueError(
                f"a sum of tensors of the kinds {self.indices!r} and "
                f"{other.indices!r} has no meaning"
            )
        pairs = zip(self.components, other.components, strict=True)
        return self._like([a + sign * b for a, b in pairs])

    @_equation("EQ-GEO-TENSOR-002")
    def __add__(self, other: object) -> Tensor:
        """Return the sum of two tensors of the same kind at the same point.

        References:
            [EQ-GEO-TENSOR-002].

        """
        found: Tensor = self._sum(other, 1)
        return found

    @_equation("EQ-GEO-TENSOR-002")
    def __sub__(self, other: object) -> Tensor:
        """Return the difference.

        References:
            [EQ-GEO-TENSOR-002].

        """
        found: Tensor = self._sum(other, -1)
        return found

    @_equation("EQ-GEO-TENSOR-002")
    def __neg__(self) -> Tensor:
        """Return the negative.

        References:
            [EQ-GEO-TENSOR-002].

        """
        return self._like([-v for v in self.components])

    @_equation("EQ-GEO-TENSOR-002")
    def __mul__(self, factor: object) -> Tensor:
        """Return the product with a number.

        References:
            [EQ-GEO-TENSOR-002].

        """
        if isinstance(factor, bool) or not isinstance(factor, int | float | Fraction):
            return NotImplemented
        return self._like([v * factor for v in self.components])

    __rmul__ = __mul__

    @_equation("EQ-GEO-TENSOR-002")
    def __truediv__(self, divisor: object) -> Tensor:
        """Return the quotient with a number.

        References:
            [EQ-GEO-TENSOR-002].

        """
        if isinstance(divisor, bool) or not isinstance(divisor, int | float | Fraction):
            return NotImplemented
        return self._like([v / divisor for v in self.components])

    @_equation("EQ-GEO-TENSOR-002")
    def outer(self, other: Tensor) -> Tensor:
        """Return the tensor product. The indices of the other tensor come last.

        Raises:
            ValueError: If the points differ.

        Equation:
            [EQ-GEO-TENSOR-002].

        References:
            [EQ-GEO-TENSOR-002].

        """
        self._same_place(other)
        return self._like(
            entries.outer(self.components, other.components),
            self.indices + other.indices,
        )

    @_equation("EQ-GEO-TENSOR-002")
    def contracted(self, first: int, second: int) -> Tensor:
        """Return the sum over an upper and a lower index.

        Args:
            first: Position of one index.
            second: Position of the other one.

        Raises:
            ValueError: If both are upper or both are lower indices.

        Equation:
            [EQ-GEO-TENSOR-002].

        References:
            [EQ-GEO-TENSOR-002].

        """
        kinds = checked_pair(self.indices, first, second)
        return self._like(
            entries.contracted(
                self.components, self.chart.dimension, self.rank, first, second
            ),
            kinds,
        )

    @_equation("EQ-GEO-TENSOR-002")
    def permuted(self, order: Sequence[int]) -> Tensor:
        """Return the tensor whose index ``k`` is the index ``order[k]`` of this one.

        Raises:
            ValueError: If ``order`` is not a permutation.

        References:
            [EQ-GEO-TENSOR-002].

        """
        if sorted(order) != list(range(self.rank)):
            raise ValueError("order must be a permutation of the positions")
        return self._like(
            entries.permuted(self.components, self.chart.dimension, self.rank, order),
            "".join(self.indices[k] for k in order),
        )

    @_equation("EQ-GEO-TENSOR-002")
    def symmetric_part(self, positions: Sequence[int] | None = None) -> Tensor:
        """Return the mean over all exchanges of some indices of the same kind.

        Args:
            positions: The indices; all of them by default.

        Raises:
            ValueError: If the indices are of different kinds.

        Equation:
            [EQ-GEO-TENSOR-002].

        References:
            [EQ-GEO-TENSOR-002].

        """
        return self._mean(positions, lambda _: 1)

    @_equation("EQ-GEO-TENSOR-002")
    def antisymmetric_part(self, positions: Sequence[int] | None = None) -> Tensor:
        """Return the mean over all exchanges of some indices with their signs.

        Args:
            positions: The indices; all of them by default.

        Raises:
            ValueError: If the indices are of different kinds.

        Equation:
            [EQ-GEO-TENSOR-002].

        References:
            [EQ-GEO-TENSOR-002].

        """
        return self._mean(positions, entries.parity)

    @_equation("EQ-GEO-TENSOR-002")
    def _mean(
        self, positions: Sequence[int] | None, sign: Callable[[Sequence[int]], int]
    ) -> Tensor:
        """Return a mean over permutations with signs.

        References:
            [EQ-GEO-TENSOR-002].

        """
        chosen = list(range(self.rank)) if positions is None else list(positions)
        if len({self.indices[k] for k in chosen}) > 1:
            raise ValueError("only indices of the same kind can be exchanged")
        parts = []
        for places in itertools.permutations(range(len(chosen))):
            order = list(range(self.rank))
            for k, i in zip(chosen, places, strict=True):
                order[k] = chosen[i]
            row = entries.permuted(
                self.components, self.chart.dimension, self.rank, order
            )
            parts.append([sign(places) * v for v in row])
        count = math.factorial(len(chosen))
        return self._like(
            [entries.total(column) / count for column in zip(*parts, strict=True)]
        )

    @_equation("EQ-GEO-TENSOR-002")
    def __call__(self, *arguments: Tensor) -> Number:
        """Return the value for one vector or covector per index.

        Args:
            arguments: A vector for every lower index and a covector for every upper
                one, in the order of the indices.

        Raises:
            ValueError: If the number, a kind or a point does not fit.

        Equation:
            [EQ-GEO-TENSOR-002].

        References:
            [EQ-GEO-TENSOR-002].

        """
        if len(arguments) != self.rank:
            raise ValueError(f"{self.rank} arguments are needed")
        found: list[Any] = list(self.components)
        n = self.chart.dimension
        for kind, argument in zip(self.indices, arguments, strict=True):
            self._same_place(argument)
            if argument.indices != (UP if kind == DOWN else DOWN):
                raise ValueError(
                    "a lower index takes a vector 'u', an upper one a covector 'd'"
                )
            width = len(found) // n
            found = [
                entries.total(
                    entries.times(v, found[i * width + j])
                    for i, v in enumerate(argument.components)
                )
                for j in range(width)
            ]
        return entries.number(found[0])

    @_equation("EQ-GEO-TENSOR-001")
    @_source("REF-LEE-2012", where=None, relation="background")
    def transformed(self, change: CoordinateMap) -> Tensor:
        """Return the components of the same tensor in other coordinates.

        Args:
            change: Map from the chart of this tensor to the new one. Both have the
                same dimension.

        Raises:
            ArithmeticError: If the map is singular at the point.
            ValueError: If the charts do not fit.

        Equation:
            [EQ-GEO-TENSOR-001].

        References:
            [EQ-GEO-TENSOR-001], [REF-LEE-2012].

        """
        if change.source != self.chart:
            raise ValueError("the map must start in the chart of the tensor")
        if change.target.dimension != self.chart.dimension:
            raise ValueError("a change of coordinates keeps the dimension")
        forward = change.jacobian(self.point)
        back = entries.inverted(forward)
        lower = list(zip(*back, strict=True))
        components = multiplied(
            self.components,
            self.chart.dimension,
            [forward if kind == UP else lower for kind in self.indices],
        )
        return from_flat(change.target, change(self.point), self.indices, components)


@_equation("EQ-GEO-TENSOR-002")
def checked_pair(indices: str, first: int, second: int) -> str:
    """Return the kinds that are left after a contraction.

    Raises:
        ValueError: If the positions do not name one upper and one lower index.

    References:
        [EQ-GEO-TENSOR-002]. No equation is evaluated.

    """
    rank = len(indices)
    if not (0 <= first < rank and 0 <= second < rank) or first == second:
        raise ValueError("a contraction needs the positions of two indices")
    if indices[first] == indices[second]:
        raise ValueError(
            "a contraction needs an upper and a lower index; use a metric to raise or "
            "lower one of them"
        )
    return "".join(k for i, k in enumerate(indices) if i not in (first, second))


@_equation("EQ-GEO-TENSOR-001")
def from_flat(
    chart: Chart, place: Point, indices: str, components: Sequence[Any]
) -> Tensor:
    """Return a tensor from a flat list of numbers or power series.

    References:
        [EQ-GEO-TENSOR-001]. No equation is evaluated.

    """
    numbers = [entries.number(v) for v in components]
    if isinstance(place[0], Fraction) and all(isinstance(v, Fraction) for v in numbers):
        return Tensor(chart, place, indices, tuple(numbers))
    return Tensor(chart, place, indices, tuple(float(v) for v in numbers))


@_equation("EQ-GEO-TENSOR-001")
def tensor(chart: Chart, point: Sequence[Any], indices: str, components: Any) -> Tensor:
    """Return a tensor from its components.

    Args:
        chart: The coordinate system.
        point: The coordinates of the point.
        indices: One letter per index, ``u`` for upper and ``d`` for lower ones.
        components: Nested sequences with one level per index, or a number if there is
            no index.

    Raises:
        TypeError: If a component is not a real number.
        ValueError: If a shape does not fit.

    Equation:
        [EQ-GEO-TENSOR-001].

    References:
        [EQ-GEO-TENSOR-001].

    """
    kinds, place = checked_kinds(indices), chart.point(point)
    flat = entries.flattened(components, chart.dimension, len(kinds))
    return from_flat(chart, place, kinds, flat)
