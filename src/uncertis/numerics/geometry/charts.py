"""Coordinate systems and maps between them.

A chart is a name with an ordered list of coordinates. Every tensor belongs to a chart
and to a point, so that components in different coordinates cannot be mixed by mistake.
A :class:`CoordinateMap` gives the coordinates of one chart as functions of those of
another one. Its derivatives, of any order, follow from the function itself.

Main entry points:
    ``Chart``: a coordinate system.
    ``CoordinateMap``: a smooth map between two charts, for example an embedding.
    ``cartesian``, ``polar_map``, ``cylindrical_map``, ``spherical_map``: the usual
        coordinates of the plane and of space.

Assumptions:
    Maps are written with operators and :class:`~uncertis.numerics.admath` and are
    smooth near the points where they are used.

Common pitfalls:
    - Many charts have places where they are not coordinates, such as the axis of
      spherical coordinates. ``valid`` can exclude them; otherwise singular matrices
      raise an error there.
    - A point with a ``Fraction`` and otherwise whole numbers and fractions is treated
      exactly. Functions such as ``sin`` then raise an error.

References:
    [EQ-GEO-TENSOR-001], [EQ-GEO-FIELD-001], [REF-LEE-2012].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis.numerics import admath
from uncertis.numerics.differential_algebra import TruncatedSeries, series_variables
from uncertis.numerics.geometry._entries import (
    Entry,
    Number,
    flattened,
    number,
    slope,
)

__all__ = [
    "Chart",
    "CoordinateMap",
    "cartesian",
    "cylindrical_map",
    "polar_map",
    "spherical_map",
]

Point = tuple[Number, ...]
Function = Callable[[Sequence[Any]], Any]


@dataclass(frozen=True, slots=True)
class Chart:
    """A coordinate system.

    Attributes:
        name: Name of the chart.
        coordinates: Names of the coordinates in their order.
        valid: Function that says whether a point belongs to the chart, or ``None``.

    References:
        [EQ-GEO-TENSOR-001], [REF-LEE-2012].

    """

    name: str
    coordinates: tuple[str, ...]
    valid: Callable[[Sequence[Any]], bool] | None = field(default=None, compare=False)

    @_equation("EQ-GEO-TENSOR-001")
    def __post_init__(self) -> None:
        """Check the names.

        Raises:
            ValueError: If there is no coordinate or a name occurs twice.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        names = tuple(self.coordinates)
        if not names or not all(isinstance(v, str) and v for v in names):
            raise ValueError("a chart needs the names of its coordinates")
        if len(set(names)) < len(names):
            raise ValueError("the names of the coordinates must differ")
        object.__setattr__(self, "coordinates", names)

    @property
    @_equation("EQ-GEO-TENSOR-001")
    def dimension(self) -> int:
        """Return the number of coordinates.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        return len(self.coordinates)

    @_equation("EQ-GEO-TENSOR-001")
    def point(self, values: Sequence[Any]) -> Point:
        """Return checked coordinates of a point.

        Args:
            values: One number per coordinate. If they are whole numbers and fractions
                with at least one ``Fraction``, everything at this point is exact.

        Raises:
            ValueError: If the length is wrong, a number is not finite, or the point
                does not belong to the chart.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        given = list(values)
        if len(given) != self.dimension:
            raise ValueError(
                f"a point of the chart {self.name!r} has {self.dimension} coordinates"
            )
        rational = all(isinstance(v, int | Fraction) for v in given)
        if rational and any(isinstance(v, Fraction) for v in given):
            found: Point = tuple(Fraction(v) for v in given)
        else:
            found = tuple(float(v) for v in given)
            if not all(map(math.isfinite, found)):
                raise ValueError("the coordinates must be finite")
        if self.valid is not None and not self.valid(found):
            raise ValueError(f"the point does not belong to the chart {self.name!r}")
        return found


@_equation("EQ-GEO-FIELD-001")
def variables(point: Point, order: int) -> Sequence[Any]:
    """Return the coordinates near a point as power series, or as numbers.

    References:
        [EQ-GEO-FIELD-001].

    """
    exact = isinstance(point[0], Fraction)
    if order == 0 and not exact:
        return point
    # An exact series refuses functions whose values are not rational.
    return series_variables(point, order, exact=exact)


class CoordinateMap:
    """A smooth map from one chart to another.

    Args:
        source: Chart of the argument.
        target: Chart of the value. Its dimension can be another one.
        function: Coordinates of the target as functions of those of the source.
        inverse: The inverse function, or ``None``. It is needed for vector fields and
            for fields that are to be expressed in the target chart.

    Raises:
        TypeError: If the function is not callable.

    References:
        [EQ-GEO-TENSOR-001], [EQ-GEO-FIELD-001], [REF-LEE-2012].

    """

    __slots__ = ("function", "inverse", "source", "target")

    @_equation("EQ-GEO-TENSOR-001")
    def __init__(
        self,
        source: Chart,
        target: Chart,
        function: Function,
        inverse: Function | None = None,
    ) -> None:
        """Store the parts.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        if not callable(function) or (inverse is not None and not callable(inverse)):
            raise TypeError("function and inverse must be callable")
        self.source, self.target = source, target
        self.function, self.inverse = function, inverse

    @_equation("EQ-GEO-TENSOR-001")
    def __call__(self, point: Sequence[Any]) -> Point:
        """Return the image of a point.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        return self.target.point(
            [number(v) for v in self.expand(self.source.point(point), 0)]
        )

    @_equation("EQ-GEO-FIELD-001")
    def expand(self, point: Point, order: int) -> list[Entry]:
        """Return the coordinates of the target as power series about a point.

        Args:
            point: Checked point of the source.
            order: Order of the series; zero gives numbers.

        References:
            [EQ-GEO-FIELD-001].

        """
        found = self.function(variables(point, order))
        return flattened(list(found), self.target.dimension, 1)

    @_equation("EQ-GEO-TENSOR-001")
    def jacobian(self, point: Sequence[Any]) -> tuple[tuple[Number, ...], ...]:
        """Return the derivatives of the target coordinates, one row for each.

        Equation:
            [EQ-GEO-TENSOR-001].

        References:
            [EQ-GEO-TENSOR-001].

        """
        rows = self.expand(self.source.point(point), 1)
        return tuple(
            tuple(number(slope(v, k)) for k in range(self.source.dimension))
            for v in rows
        )

    @_equation("EQ-GEO-TENSOR-001")
    def inverted(self) -> CoordinateMap:
        """Return the inverse map.

        Raises:
            ValueError: If the inverse function was not given.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        if self.inverse is None:
            raise ValueError("this map was made without its inverse function")
        return CoordinateMap(self.target, self.source, self.inverse, self.function)

    @_equation("EQ-GEO-TENSOR-001")
    def then(self, other: CoordinateMap) -> CoordinateMap:
        """Return the map that applies this one first and another one afterwards.

        Raises:
            ValueError: If the charts do not fit.

        References:
            [EQ-GEO-TENSOR-001]. No equation is evaluated.

        """
        if other.source != self.target:
            raise ValueError("the second map must start in the target of the first one")
        inverse: Function | None = None
        if self.inverse is not None and other.inverse is not None:
            first, second = self.inverse, other.inverse

            def inverse(y: Sequence[Any]) -> Any:
                """Return the coordinates in the source of the first map.

                References:
                    [EQ-GEO-TENSOR-001]. No equation is evaluated.

                """
                return first(second(y))

        return CoordinateMap(
            self.source,
            other.target,
            lambda x: other.function(self.function(x)),
            inverse,
        )


@_equation("EQ-GEO-FIELD-001")
def substituted(entry: Entry, inner: Sequence[Entry]) -> Entry:
    """Return a power series with series without a constant term as arguments.

    References:
        [EQ-GEO-FIELD-001].

    """
    if not isinstance(entry, TruncatedSeries):
        return entry
    if any(isinstance(v, TruncatedSeries) for v in inner):
        return entry.substitute(inner)
    return entry.taylor_coefficient((0,) * entry.dimension)


@_equation("EQ-GEO-TENSOR-001")
def cartesian(dimension: int, names: Sequence[str] | None = None) -> Chart:
    """Return a chart of Cartesian coordinates.

    Args:
        dimension: Number of coordinates.
        names: Their names. The default is ``x, y, z`` or ``x1, x2, ...``.

    Raises:
        ValueError: If the number is not positive or does not fit the names.

    References:
        [EQ-GEO-TENSOR-001]. No equation is evaluated.

    """
    if names is None:
        names = (
            ("x", "y", "z")[:dimension]
            if 1 <= dimension <= 3
            else tuple(f"x{k + 1}" for k in range(dimension))
        )
    if len(names) != dimension:
        raise ValueError("one name per coordinate is needed")
    return Chart("Cartesian", tuple(names))


@_equation("EQ-GEO-TENSOR-001")
def polar_map() -> CoordinateMap:
    """Return the map from polar coordinates ``r, phi`` to ``x, y``.

    References:
        [EQ-GEO-TENSOR-001]. No numbered equation is evaluated.

    """
    chart = Chart("polar", ("r", "phi"), lambda x: x[0] > 0)
    return CoordinateMap(
        chart,
        cartesian(2),
        lambda x: (x[0] * admath.cos(x[1]), x[0] * admath.sin(x[1])),
        lambda y: (admath.hypot(y[0], y[1]), admath.atan2(y[1], y[0])),
    )


@_equation("EQ-GEO-TENSOR-001")
def cylindrical_map() -> CoordinateMap:
    """Return the map from cylindrical coordinates ``r, phi, z`` to ``x, y, z``.

    References:
        [EQ-GEO-TENSOR-001]. No numbered equation is evaluated.

    """
    chart = Chart("cylindrical", ("r", "phi", "z"), lambda x: x[0] > 0)
    return CoordinateMap(
        chart,
        cartesian(3),
        lambda x: (x[0] * admath.cos(x[1]), x[0] * admath.sin(x[1]), x[2]),
        lambda y: (admath.hypot(y[0], y[1]), admath.atan2(y[1], y[0]), y[2]),
    )


@_equation("EQ-GEO-TENSOR-001")
def spherical_map() -> CoordinateMap:
    """Return the map from spherical coordinates ``r, theta, phi`` to ``x, y, z``.

    The angle ``theta`` is measured from the ``z`` axis.

    References:
        [EQ-GEO-TENSOR-001]. No numbered equation is evaluated.

    """
    chart = Chart(
        "spherical",
        ("r", "theta", "phi"),
        lambda x: x[0] > 0 and 0 < x[1] < math.pi,
    )

    def forward(x: Sequence[Any]) -> tuple[Any, ...]:
        """Return the Cartesian coordinates.

        References:
            [EQ-GEO-TENSOR-001]. The definition of the coordinates.

        """
        s = x[0] * admath.sin(x[1])
        return s * admath.cos(x[2]), s * admath.sin(x[2]), x[0] * admath.cos(x[1])

    def back(y: Sequence[Any]) -> tuple[Any, ...]:
        """Return the spherical coordinates.

        References:
            [EQ-GEO-TENSOR-001]. The inverse of ``forward``.

        """
        s = admath.hypot(y[0], y[1])
        return admath.hypot(s, y[2]), admath.atan2(s, y[2]), admath.atan2(y[1], y[0])

    return CoordinateMap(chart, cartesian(3), forward, back)
