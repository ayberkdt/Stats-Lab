"""Meshes of intervals and triangles that can be refined where it matters.

A mesh is a list of points and a list of cells, with names for the parts of the
boundary. Refinement cuts a triangle at the edge opposite to its newest vertex
([EQ-PDE-MESH-001]). This keeps the angles away from zero however often it is
repeated, and it never leaves a point in the middle of an edge.

Main entry points:
    ``interval_mesh``, ``rectangle_mesh``: regular meshes to start from.
    ``SimplexMesh``: ``without`` cuts parts out, ``mapped`` bends the mesh,
        ``refined`` cuts cells.

Assumptions:
    One or two dimensions.

Common pitfalls:
    - A curved boundary is a polygon first. Give its curve in ``mapped``; new points
      are then moved onto it.
    - Boundary parts that ``without`` creates are called ``"cut"``.

References:
    [EQ-PDE-MESH-001], [REF-MITCHELL-1989].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least

__all__ = ["SimplexMesh", "interval_mesh", "rectangle_mesh"]

Point = tuple[float, ...]
Cell = tuple[int, ...]
Curve = Callable[[Point], Sequence[float]]


class SimplexMesh:
    """Points, cells and named parts of the boundary.

    Args:
        points: Coordinates of the points, with one or two numbers each.
        cells: Two points per interval or three per triangle. A triangle is cut at
            the edge between its last two points.
        labels: The name of boundary facets, a point in one dimension and an edge in
            two. Facets without a name are called ``"boundary"``.
        curves: For a name, a function that moves a point onto the curve.

    Attributes:
        parents: The two ends of the edge for every point that the last refinement
            has added. These points are the last ones in ``points``.

    References:
        [EQ-PDE-MESH-001], [REF-MITCHELL-1989].

    """

    __slots__ = ("cells", "curves", "dimension", "labels", "parents", "points")

    @_equation("EQ-PDE-MESH-001")
    def __init__(
        self,
        points: Sequence[Sequence[float]],
        cells: Sequence[Sequence[int]],
        labels: Mapping[Cell, str] | None = None,
        *,
        curves: Mapping[str, Curve] | None = None,
    ) -> None:
        """Check the cells and find the boundary.

        Raises:
            ValueError: If a cell is flat, or an edge has more than two cells.

        References:
            [EQ-PDE-MESH-001]. A facet with one cell belongs to the boundary.

        """
        self.points: tuple[Point, ...] = tuple(
            tuple(float(v) for v in x) for x in points
        )
        self.cells: tuple[Cell, ...] = tuple(tuple(c) for c in cells)
        if not self.points or not self.cells:
            raise ValueError("a mesh needs points and cells")
        d = self.dimension = len(self.points[0])
        if d not in (1, 2) or any(len(c) != d + 1 for c in self.cells):
            raise ValueError(
                "cells must be intervals in one or triangles in two states"
            )
        seen: dict[Cell, int] = {}
        for index, cell in enumerate(self.cells):
            if not self.measure(index) > 0.0:
                raise ValueError(f"cell {index} is flat")
            for facet in facets_of(cell):
                seen[facet] = seen.get(facet, 0) + 1
        if max(seen.values()) > 2:
            raise ValueError("a facet belongs to more than two cells")
        given = {tuple(sorted(f)): name for f, name in (labels or {}).items()}
        self.labels: dict[Cell, str] = {
            facet: given.get(facet, "boundary")
            for facet, count in seen.items()
            if count == 1
        }
        self.curves: dict[str, Curve] = dict(curves or {})
        self.parents: tuple[tuple[int, int], ...] = ()

    @_equation("EQ-PDE-MESH-001")
    def __repr__(self) -> str:
        """Return a short description.

        References:
            [EQ-PDE-MESH-001]. No equation is evaluated.

        """
        return (
            f"SimplexMesh(dimension={self.dimension}, points={len(self.points)}, "
            f"cells={len(self.cells)})"
        )

    @_equation("EQ-PDE-MESH-001")
    def measure(self, index: int) -> float:
        """Return the length or area of a cell.

        References:
            [EQ-PDE-MESH-001]. Half of a determinant for a triangle.

        """
        corners = [self.points[i] for i in self.cells[index]]
        if self.dimension == 1:
            return abs(corners[1][0] - corners[0][0])
        a, b, c = corners
        return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))

    @_equation("EQ-PDE-MESH-001")
    def center(self, index: int) -> Point:
        """Return the center of a cell.

        References:
            [EQ-PDE-MESH-001]. The mean of the corners.

        """
        corners = [self.points[i] for i in self.cells[index]]
        return tuple(math.fsum(v) / len(corners) for v in zip(*corners, strict=True))

    @_equation("EQ-PDE-MESH-001")
    def without(self, inside: Callable[[Point], bool]) -> SimplexMesh:
        """Return the mesh without the cells whose center is in a region.

        References:
            [EQ-PDE-MESH-001]. New parts of the boundary are called ``"cut"``.

        """
        kept = [cell for i, cell in enumerate(self.cells) if not inside(self.center(i))]
        used = sorted({i for cell in kept for i in cell})
        fresh = {old: new for new, old in enumerate(used)}
        cells = [tuple(fresh[i] for i in cell) for cell in kept]
        labels = {
            facet: "cut" for cell in kept for facet in facets_of(cell)
        } | self.labels
        return SimplexMesh(
            [self.points[i] for i in used],
            cells,
            {
                tuple(fresh[i] for i in facet): name
                for facet, name in labels.items()
                if all(i in fresh for i in facet)
            },
            curves=self.curves,
        )

    @_equation("EQ-PDE-MESH-001")
    def mapped(
        self,
        function: Callable[[Point], Sequence[float]],
        *,
        curves: Mapping[str, Curve] | None = None,
    ) -> SimplexMesh:
        """Return the mesh with all points moved.

        Args:
            function: New coordinates of a point.
            curves: For the name of a curved part, a function that moves a point onto
                the curve. It is used for the points of later refinements.

        References:
            [EQ-PDE-MESH-001]. The cells stay the same.

        """
        return SimplexMesh(
            [function(x) for x in self.points],
            self.cells,
            self.labels,
            curves={**self.curves, **(curves or {})},
        )

    @_equation("EQ-PDE-MESH-001")
    @_source("REF-MITCHELL-1989", where=None, relation="background")
    def refined(self, marked: Collection[int] | None = None) -> SimplexMesh:
        """Return a finer mesh.

        Args:
            marked: Cells to cut. Neighbours are cut as well where this is needed.
                ``None`` halves the size of all cells.

        Equation:
            [EQ-PDE-MESH-001].

        References:
            [EQ-PDE-MESH-001], [REF-MITCHELL-1989].

        """
        if marked is None:
            whole = self.refined(range(len(self.cells)))
            return (
                whole if self.dimension == 1 else whole.refined(range(len(whole.cells)))
            )
        cut = {tuple(sorted(self.cells[i][-2:])) for i in marked}
        if self.dimension == 2:
            cut = self._closed(cut)
        points = list(self.points)
        labels = dict(self.labels)
        middle: dict[Cell, int] = {}
        for edge in sorted(cut):
            a, b = (self.points[i] for i in edge)
            x: Point = tuple(0.5 * (p + q) for p, q in zip(a, b, strict=True))
            name = labels.pop(edge, None) if self.dimension == 2 else None
            middle[edge] = len(points)
            if name is not None:
                if name in self.curves:
                    x = tuple(float(v) for v in self.curves[name](x))
                for i in edge:
                    labels[(i, len(points))] = name
            points.append(x)
        cells: list[Cell] = []
        for cell in self.cells:
            cells += _bisected(cell, middle)
        finer = SimplexMesh(points, cells, labels, curves=self.curves)
        finer.parents = tuple((edge[0], edge[1]) for edge in middle)
        return finer

    @_equation("EQ-PDE-MESH-001")
    def _closed(self, cut: set[Cell]) -> set[Cell]:
        """Return the edges to cut so that no hanging point remains.

        References:
            [EQ-PDE-MESH-001]. A triangle with a cut edge is cut at its own edge
            first.

        """
        around: dict[Cell, list[Cell]] = {}
        for cell in self.cells:
            own = tuple(sorted(cell[-2:]))
            for edge in facets_of(cell):
                around.setdefault(edge, []).append(own)
        waiting = list(cut)
        while waiting:
            for own in around[waiting.pop()]:
                if own not in cut:
                    cut.add(own)
                    waiting.append(own)
        return cut


@_equation("EQ-PDE-MESH-001")
def facets_of(cell: Cell) -> list[Cell]:
    """Return the facets of a cell, each with increasing numbers.

    References:
        [EQ-PDE-MESH-001]. No equation is evaluated.

    """
    if len(cell) == 2:
        return [(cell[0],), (cell[1],)]
    a, b, c = cell
    return [(min(p), max(p)) for p in ((b, c), (a, c), (a, b))]


@_equation("EQ-PDE-MESH-001")
def _bisected(cell: Cell, middle: Mapping[Cell, int]) -> list[Cell]:
    """Return the parts of a cell for given midpoints of edges.

    References:
        [EQ-PDE-MESH-001]. The midpoint is the newest point of both parts, and the
        parts are cut again if their own edge has a midpoint.

    """
    m = middle.get((min(cell[-2:]), max(cell[-2:])))
    if m is None:
        return [cell]
    if len(cell) == 2:
        return [(cell[0], m), (m, cell[1])]
    a, b, c = cell
    return [*_bisected((m, a, b), middle), *_bisected((m, c, a), middle)]


@_equation("EQ-PDE-MESH-001")
def interval_mesh(low: float, high: float, cells: int) -> SimplexMesh:
    """Return a mesh of an interval with the ends ``"left"`` and ``"right"``.

    Raises:
        ValueError: If the interval is empty.

    References:
        [EQ-PDE-MESH-001]. Points at equal distances.

    """
    n = integer_at_least(cells, "cells")
    if not low < high:
        raise ValueError("the interval is empty")
    points = [(low + (high - low) * k / n,) for k in range(n + 1)]
    return SimplexMesh(
        points, [(k, k + 1) for k in range(n)], {(0,): "left", (n,): "right"}
    )


@_equation("EQ-PDE-MESH-001")
def rectangle_mesh(
    low: Sequence[float], high: Sequence[float], cells: Sequence[int]
) -> SimplexMesh:
    """Return a mesh of a rectangle.

    The sides are called ``"left"``, ``"right"``, ``"bottom"`` and ``"top"``.

    Args:
        low: The corner with the smallest coordinates.
        high: The corner with the largest coordinates.
        cells: Number of rectangles along both axes; each is cut into two triangles.

    Raises:
        ValueError: If the rectangle is empty.

    References:
        [EQ-PDE-MESH-001]. Both triangles of a rectangle share their longest edge.

    """
    nx, ny = (integer_at_least(n, "cells") for n in cells)
    (x0, y0), (x1, y1) = low, high
    if not (x0 < x1 and y0 < y1):
        raise ValueError("the rectangle is empty")
    points = [
        (x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny)
        for j in range(ny + 1)
        for i in range(nx + 1)
    ]
    row = nx + 1
    triangles: list[Cell] = []
    for j in range(ny):
        for i in range(nx):
            a = j * row + i
            triangles += [(a + 1, a, a + row + 1), (a + row, a + row + 1, a)]
    labels: dict[Cell, str] = {}
    for i in range(nx):
        labels[(i, i + 1)] = "bottom"
        labels[(ny * row + i, ny * row + i + 1)] = "top"
    for j in range(ny):
        labels[(j * row, (j + 1) * row)] = "left"
        labels[(j * row + nx, (j + 1) * row + nx)] = "right"
    return SimplexMesh(points, triangles, labels)
