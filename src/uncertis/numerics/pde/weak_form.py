"""Second-order equations in weak form and their finite element solution.

An equation ``-div F(x, u, grad u) = f(x, u, grad u)`` is given by its two functions
and its boundary conditions, as they stand on paper. The derivatives for the method
of Newton, for the adjoint problem and for unknown parameters follow from the
recording of these functions. Heat conduction, seepage, elasticity and nonlinear
diffusion are the same program with different functions ([EQ-PDE-FEM-001]).

Main entry points:
    ``WeakForm``: the equation with its conditions.
    ``Goal``: the number that the calculation is about.
    ``solve_weak_form``: the solution on a given mesh.

Assumptions:
    Elliptic problems in one or two dimensions with one or more unknown functions.

Common pitfalls:
    - ``boundary`` is what enters: ``F . n = g``. A part of the boundary that is
      named neither in ``fixed`` nor in ``boundary`` is closed, ``F . n = 0``.
    - Convection that dominates over a whole cell gives oscillations. Refine the
      mesh; no stabilization is added silently.
    - A mesh replaces a curved boundary by a polygon. This error is of second order
      in the size of the cells, also for quadratic elements.

References:
    [EQ-PDE-FEM-001], [EQ-PDE-GOAL-001], [REF-BRENNER-SCOTT-2008],
    [REF-HINZE-ETAL-2009].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.linalg.sparse import CSRMatrix
from uncertis.numerics.linalg.sparse_factorization import sparse_cholesky
from uncertis.numerics.linalg.sparse_lu import sparse_lu_factor
from uncertis.numerics.pde.mesh import Cell, Point, SimplexMesh

__all__ = ["FiniteElementSolution", "Goal", "WeakForm", "solve_weak_form"]

Function = Callable[..., Any]
Rows = list[dict[int, float]]

_ROOT: Final = math.sqrt(10.0)
_SPLIT: Final = math.sqrt(38.0 - 44.0 * math.sqrt(0.4))
_WEIGHT: Final = math.sqrt(213125.0 - 53320.0 * _ROOT)


@_equation("EQ-PDE-FEM-001")
def _cell_rule(dimension: int) -> list[tuple[tuple[float, ...], float]]:
    """Return points in barycentric coordinates with weights that add to one.

    References:
        [EQ-PDE-FEM-001]. Three points of Gauss on an interval, and the six points
        of degree four on a triangle.

    """
    if dimension == 1:
        s = 0.5 * math.sqrt(0.6)
        return [
            ((0.5, 0.5), 4 / 9),
            ((0.5 - s, 0.5 + s), 5 / 18),
            ((0.5 + s, 0.5 - s), 5 / 18),
        ]
    rule: list[tuple[tuple[float, ...], float]] = []
    for sign in (1.0, -1.0):
        a = (8.0 - _ROOT + sign * _SPLIT) / 18.0
        w = (620.0 + sign * _WEIGHT) / 3720.0
        b = 1.0 - 2.0 * a
        rule += [((b, a, a), w), ((a, b, a), w), ((a, a, b), w)]
    return rule


@_equation("EQ-PDE-FEM-001")
def _shapes(
    barycentric: Sequence[float], degree: int
) -> tuple[list[float], list[list[float]]]:
    """Return all shape functions and their derivatives by the coordinates.

    The corners come first, then the middle of the edges; in a triangle the middle
    ``k`` is opposite to the corner ``k``.

    References:
        [EQ-PDE-FEM-001]. ``l_i``, or ``l_i (2 l_i - 1)`` and ``4 l_i l_j``.

    """
    n = len(barycentric)
    unit = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if degree == 1:
        return list(barycentric), unit
    values = [v * (2.0 * v - 1.0) for v in barycentric]
    slopes = [[(4.0 * barycentric[i] - 1.0) * u for u in unit[i]] for i in range(n)]
    for i, j in _sides(n):
        values.append(4.0 * barycentric[i] * barycentric[j])
        line = [0.0] * n
        line[i], line[j] = 4.0 * barycentric[j], 4.0 * barycentric[i]
        slopes.append(line)
    return values, slopes


@_equation("EQ-PDE-FEM-001")
def _sides(corners: int) -> list[tuple[int, int]]:
    """Return the local corners of every edge.

    References:
        [EQ-PDE-FEM-001]. No equation is evaluated.

    """
    return [(0, 1)] if corners == 2 else [(1, 2), (0, 2), (0, 1)]


@dataclass(frozen=True, slots=True)
class Place:
    """One integration point with the shape functions of its cell.

    Attributes:
        nodes: The nodes of the cell.
        corners: The corners of the cell.
        barycentric: The point in barycentric coordinates.
        shapes: Values of the shape functions, then their derivatives by every
            coordinate.
        weight: Weight of the point times the size of the cell.
        x: The point.
        tilts: Gradients of the barycentric coordinates.

    References:
        [EQ-PDE-FEM-001].

    """

    nodes: Cell
    corners: Cell
    barycentric: tuple[float, ...]
    shapes: tuple[list[float], ...]
    weight: float
    x: list[float]
    tilts: list[tuple[float, ...]]


_Point = tuple[tuple[float, ...], float, list[float], list[list[float]]]


class Space:
    """The nodes of piecewise linear or quadratic functions on a mesh.

    References:
        [EQ-PDE-FEM-001], [REF-BRENNER-SCOTT-2008].

    """

    __slots__ = ("_places", "cell_nodes", "degree", "edges", "mesh", "nodes")

    @_equation("EQ-PDE-FEM-001")
    def __init__(self, mesh: SimplexMesh, degree: int) -> None:
        """Assign numbers to the nodes, to the points of the mesh first.

        References:
            [EQ-PDE-FEM-001]. Quadratic functions have a node in every edge too.

        """
        self.mesh = mesh
        self.degree = degree
        nodes = list(mesh.points)
        self.edges: dict[Cell, int] = {}
        self.cell_nodes: list[Cell] = []
        for cell in mesh.cells:
            local = list(cell)
            if degree == 2:
                for i, j in _sides(len(cell)):
                    edge = (min(cell[i], cell[j]), max(cell[i], cell[j]))
                    if edge not in self.edges:
                        self.edges[edge] = len(nodes)
                        a, b = mesh.points[edge[0]], mesh.points[edge[1]]
                        nodes.append(
                            tuple(0.5 * (p + q) for p, q in zip(a, b, strict=True))
                        )
                    local.append(self.edges[edge])
            self.cell_nodes.append(tuple(local))
        self.nodes: tuple[Point, ...] = tuple(nodes)
        self._places: list[Place] = []

    @_equation("EQ-PDE-FEM-001")
    def places(self) -> list[Place]:
        """Return the integration points of all cells, one cell after another.

        References:
            [EQ-PDE-FEM-001]. The gradient of a shape function follows from the
            gradients of the barycentric coordinates.

        """
        if self._places:
            return self._places
        table = [
            (b, w, *_shapes(b, self.degree)) for b, w in _cell_rule(self.mesh.dimension)
        ]
        for index in range(len(self.cell_nodes)):
            self._places += self._inside(index, table, self.mesh.measure(index))
        return self._places

    @_equation("EQ-PDE-FEM-001")
    def _inside(self, index: int, table: Sequence[_Point], size: float) -> list[Place]:
        """Return points of one cell with the shape functions there.

        References:
            [EQ-PDE-FEM-001]. The gradient of a shape function follows from the
            gradients of the barycentric coordinates.

        """
        mesh, nodes = self.mesh, self.cell_nodes[index]
        corners = mesh.cells[index]
        points = [mesh.points[i] for i in corners]
        tilts = _tilts(points)
        turned = list(zip(*tilts, strict=True))
        across = list(zip(*points, strict=True))
        out = []
        for b, w, values, by_corner in table:
            slopes = [
                [sum(map(mul, line, tilt)) for line in by_corner] for tilt in turned
            ]
            x = [sum(map(mul, b, line)) for line in across]
            out.append(Place(nodes, corners, b, (values, *slopes), w * size, x, tilts))
        return out

    @_equation("EQ-PDE-FEM-001")
    def beside(self, facets: Collection[Cell]) -> list[tuple[Cell, Place, list[float]]]:
        """Return integration points on edges as points of the cells beside them.

        They have the gradients that a flow through the edge needs.

        Args:
            facets: Edges on the boundary of a plane mesh.

        Returns:
            The edge, the point and the outer normal for every point.

        References:
            [EQ-PDE-FEM-001]. The barycentric coordinate of the corner opposite to the
            edge decreases along the outer normal.

        """
        out: list[tuple[Cell, Place, list[float]]] = []
        for index, cell in enumerate(self.mesh.cells):
            for apart, (i, j) in enumerate(_sides(3)):
                facet = (min(cell[i], cell[j]), max(cell[i], cell[j]))
                if facet not in facets:
                    continue
                table = []
                for (a, b), w in _cell_rule(1):
                    at = [0.0] * 3
                    at[i], at[j] = a, b
                    table.append((tuple(at), w, *_shapes(at, self.degree)))
                size = math.dist(self.mesh.points[cell[i]], self.mesh.points[cell[j]])
                for place in self._inside(index, table, size):
                    tilt = place.tilts[apart]
                    length = math.hypot(*tilt)
                    out.append((facet, place, [-v / length for v in tilt]))
        return out

    @_equation("EQ-PDE-FEM-001")
    def nodes_on(self, label: str) -> list[int]:
        """Return the nodes on a named part of the boundary.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        found: set[int] = set()
        for facet, name in self.mesh.labels.items():
            if name == label:
                found.update(facet)
                if facet in self.edges:
                    found.add(self.edges[facet])
        return sorted(found)

    @_equation("EQ-PDE-FEM-001")
    def raised(self, values: Sequence[float], states: int) -> list[float]:
        """Return piecewise linear values at the nodes of quadratic functions.

        References:
            [EQ-PDE-FEM-001]. The value in the middle of an edge is the mean.

        """
        m = states
        out = list(values) + [0.0] * (m * len(self.nodes) - len(values))
        for (a, b), k in self.edges.items():
            for i in range(m):
                out[m * k + i] = 0.5 * (values[m * a + i] + values[m * b + i])
        return out


@dataclass(frozen=True, slots=True)
class Goal:
    """The number that a calculation is about.

    Attributes:
        volume: ``j(x, u, g)`` to integrate over the domain; ``p`` is the fourth
            argument if the equation has parameters.
        boundary: For the name of a part of the boundary the function ``s(x, u)`` to
            integrate over it.
        through: For the name of a part with fixed values the factor of the total
            ``F . n`` through it, for example a reaction force or a heat flow. With
            several unknown functions one factor for each, zero where the function
            is free.

    References:
        [EQ-PDE-GOAL-001].

    """

    volume: Function | None = None
    boundary: Mapping[str, Function] = field(default_factory=dict)
    through: Mapping[str, float | Sequence[float]] = field(default_factory=dict)


class WeakForm:
    """``-div F(x, u, g) = f(x, u, g)`` with ``g = grad u`` and its conditions.

    With one unknown function ``u`` is a number and ``g`` a vector, and ``F`` returns
    a vector. With several, ``u`` is a vector, ``g[i]`` the gradient of ``u[i]``, and
    ``F`` returns one vector for each. Parameters are passed as a last argument.

    Args:
        flux: ``F(x, u, g)``.
        source: ``f(x, u, g)``; ``None`` for zero.
        fixed: Values of ``u`` on named parts of the boundary: a number, a function
            of ``x``, or with several unknown functions one entry for each, where
            ``None`` leaves a component free. At a corner the first name decides.
        boundary: ``F . n`` on named parts of the boundary, as a function
            ``g(x, u)``.
        states: Number of unknown functions.
        parameters: Number of parameters.

    References:
        [EQ-PDE-FEM-001], [REF-BRENNER-SCOTT-2008].

    """

    __slots__ = (
        "_boundary",
        "_cache",
        "_fixed",
        "_flux",
        "_source",
        "parameters",
        "states",
    )

    @_equation("EQ-PDE-FEM-001")
    def __init__(
        self,
        flux: Function,
        source: Function | None = None,
        *,
        fixed: Mapping[str, Any] | None = None,
        boundary: Mapping[str, Function] | None = None,
        states: int = 1,
        parameters: int = 0,
    ) -> None:
        """Store the functions.

        Raises:
            ValueError: If a part of the boundary is named twice or none is fixed.

        References:
            [EQ-PDE-FEM-001]. The functions are recorded when the first mesh is
            known.

        """
        self.states = integer_at_least(states, "states")
        self.parameters = integer_at_least(parameters, "parameters", minimum=0)
        self._flux, self._source = flux, source
        self._fixed = dict(fixed or {})
        self._boundary = dict(boundary or {})
        self._cache: dict[Any, Any] = {}

    @_equation("EQ-PDE-FEM-001")
    def _arguments(self, z: Sequence[Any], d: int) -> tuple[Any, ...]:
        """Return ``x, u, g`` and the parameters from one list.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        m = self.states
        u: Any = z[d : d + m]
        g: Any = [z[d + m + d * i : d + m + d * (i + 1)] for i in range(m)]
        if m == 1:
            u, g = u[0], g[0]
        extra = (z[d + m + m * d :],) if self.parameters else ()
        return (z[:d], u, g, *extra)

    @_equation("EQ-PDE-FEM-001")
    def _listed(self, value: Any, count: int, name: str) -> list[Any]:
        """Return the values of a function as a flat list.

        Raises:
            ValueError: If the number of values is wrong.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        flat: list[Any] = []
        waiting = [value]
        while waiting:
            item = waiting.pop(0)
            if isinstance(item, (list, tuple)):
                waiting = list(item) + waiting
            else:
                flat.append(item)
        if len(flat) != count:
            raise ValueError(f"{name} must return {count} values, not {len(flat)}")
        return flat

    @_equation("EQ-PDE-FEM-001")
    def inner(self, d: int) -> tuple[Program, Program, Program | None]:
        """Return the programs of ``(F, -f)``, with derivatives and by parameters.

        References:
            [EQ-PDE-FEM-001]. The second program returns values and derivatives by
            ``(u, g)``, the third one the derivatives by the parameters.

        """
        if ("inner", d) not in self._cache:
            m, q = self.states, self.parameters

            @_equation("EQ-PDE-FEM-001")
            def both(z: Sequence[Any]) -> tuple[Any, ...]:
                """Return the flux and the negative source.

                References:
                    [EQ-PDE-FEM-001]. The functions of the user are called.

                """
                given = self._arguments(z, d)
                flux = self._listed(self._flux(*given), m * d, "flux")
                if self._source is None:
                    return (*flux, *([0.0] * m))
                source = self._listed(self._source(*given), m, "source")
                return (*flux, *(-v for v in source))

            self._cache["inner", d] = _with_slopes(both, d, m + m * d, q)
        found: tuple[Program, Program, Program | None] = self._cache["inner", d]
        return found

    @_equation("EQ-PDE-FEM-001")
    def outer(self, d: int, label: str) -> tuple[Program, Program, Program | None]:
        """Return the programs of what enters through a part of the boundary.

        References:
            [EQ-PDE-FEM-001]. ``g(x, u)`` with its derivatives.

        """
        if ("outer", d, label) not in self._cache:
            m = self.states

            @_equation("EQ-PDE-FEM-001")
            def entering(z: Sequence[Any]) -> tuple[Any, ...]:
                """Return the negative values of the function of the user.

                References:
                    [EQ-PDE-FEM-001]. The sign is that of the residual.

                """
                u: Any = z[d] if m == 1 else z[d : d + m]
                extra = (z[d + m :],) if self.parameters else ()
                value = self._boundary[label](z[:d], u, *extra)
                return tuple(-v for v in self._listed(value, m, "boundary"))

            self._cache["outer", d, label] = _with_slopes(
                entering, d, m, self.parameters
            )
        found: tuple[Program, Program, Program | None] = self._cache["outer", d, label]
        return found

    @_equation("EQ-PDE-FEM-001")
    def closed_values(
        self, space: Space, p: Sequence[float]
    ) -> tuple[dict[int, float], dict[int, list[float]]]:
        """Return the fixed unknowns with their values and derivatives by ``p``.

        Raises:
            ValueError: If a name is not on the boundary.

        References:
            [EQ-PDE-FEM-001]. The values hold at the nodes.

        """
        m, d, q = self.states, space.mesh.dimension, self.parameters
        values: dict[int, float] = {}
        slopes: dict[int, list[float]] = {}
        names = set(space.mesh.labels.values())
        for label in [*self._fixed, *self._boundary]:
            if label not in names:
                raise ValueError(f"no part of the boundary is called {label!r}")
        for label, given in self._fixed.items():
            nodes = space.nodes_on(label)
            free, program, slope = self._closed_program(
                label, given, d, space.nodes[nodes[0]]
            )
            for k in nodes:
                here = [*space.nodes[k], *p]
                found = program.evaluate(here)
                turned = slope.evaluate(here) if slope is not None else ()
                for i in range(m):
                    if i in free or m * k + i in values:
                        continue
                    values[m * k + i] = float(found[i])
                    slopes[m * k + i] = [float(v) for v in turned[q * i : q * (i + 1)]]
        return values, slopes

    @_equation("EQ-PDE-FEM-001")
    def held(self, space: Space, label: str) -> tuple[int, ...]:
        """Return the unknown functions with fixed values on a part of the boundary.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        if label not in self._fixed:
            return ()
        x = space.nodes[space.nodes_on(label)[0]]
        free, _, _ = self._closed_program(
            label, self._fixed[label], space.mesh.dimension, x
        )
        return tuple(i for i in range(self.states) if i not in free)

    @_equation("EQ-PDE-FEM-001")
    def _closed_program(
        self, label: str, given: Any, d: int, x: Point
    ) -> tuple[frozenset[int], Program, Program | None]:
        """Return the free components and the programs of the fixed values.

        References:
            [EQ-PDE-FEM-001]. ``None`` marks a free component.

        """
        key = ("fixed", d, label)
        if key not in self._cache:
            m, q = self.states, self.parameters

            @_equation("EQ-PDE-FEM-001")
            def raw(z: Sequence[Any]) -> list[Any]:
                """Return the entries as the user gives them.

                References:
                    [EQ-PDE-FEM-001]. The function of the user is called.

                """
                if callable(given):
                    extra = (z[d:],) if q else ()
                    return self._listed(given(z[:d], *extra), m, "fixed")
                return self._listed(given, m, "fixed")

            sample = raw([*x, *([1.0] * q)])
            free = frozenset(i for i, v in enumerate(sample) if v is None)
            program = trace_program(
                lambda z: tuple(0.0 if v is None else v for v in raw(z)), d + q
            )
            slope = program.jacobian(range(d, d + q)) if q else None
            self._cache[key] = (free, program, slope)
        found: tuple[frozenset[int], Program, Program | None] = self._cache[key]
        return found

    @property
    @_equation("EQ-PDE-FEM-001")
    def inflows(self) -> tuple[str, ...]:
        """Return the names of the parts with a given inflow.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        return tuple(self._boundary)


@_equation("EQ-PDE-FEM-001")
def _with_slopes(
    function: Callable[[Sequence[Any]], tuple[Any, ...]], d: int, n: int, q: int
) -> tuple[Program, Program, Program | None]:
    """Return a program, one with derivatives, and one by the parameters.

    References:
        [EQ-PDE-FEM-001]. Inputs are ``d`` coordinates, ``n`` unknowns and ``q``
        parameters.

    """
    plain = trace_program(function, d + n + q)
    slope = plain.jacobian(range(d, d + n))
    joint = trace_program(lambda z: (*plain.evaluate(z), *slope.evaluate(z)), d + n + q)
    return plain, joint, plain.jacobian(range(d + n, d + n + q)) if q else None


@_equation("EQ-PDE-FEM-001")
def cell_inputs(
    space: Space, u: Sequence[float], m: int, p: Sequence[float]
) -> list[tuple[Place, list[float]]]:
    """Return all integration points with ``x, u, grad u, p`` in one list each.

    References:
        [EQ-PDE-FEM-001]. The shape functions are summed with the nodal values.

    """
    return place_inputs(space.places(), u, m, p)


@_equation("EQ-PDE-FEM-001")
def place_inputs(
    places: Sequence[Place], u: Sequence[float], m: int, p: Sequence[float]
) -> list[tuple[Place, list[float]]]:
    """Return given points of cells with ``x, u, grad u, p`` in one list each.

    References:
        [EQ-PDE-FEM-001]. The shape functions are summed with the nodal values.

    """
    out = []
    last: Cell | None = None
    local: list[list[float]] = []
    for at in places:
        if at.nodes is not last:
            last = at.nodes
            local = [[u[m * k + i] for k in at.nodes] for i in range(m)]
        here = [sum(map(mul, at.shapes[0], v)) for v in local]
        tilt = [sum(map(mul, line, v)) for v in local for line in at.shapes[1:]]
        out.append((at, [*at.x, *here, *tilt, *p]))
    return out


@_equation("EQ-PDE-FEM-001")
def _tilts(points: Sequence[Point]) -> list[tuple[float, ...]]:
    """Return the gradients of the barycentric coordinates of a cell.

    References:
        [EQ-PDE-FEM-001]. They are constant in a cell and add to zero.

    """
    if len(points) == 2:
        h = points[1][0] - points[0][0]
        return [(-1.0 / h,), (1.0 / h,)]
    (x0, y0), (x1, y1), (x2, y2) = points
    twice = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return [
        ((y1 - y2) / twice, (x2 - x1) / twice),
        ((y2 - y0) / twice, (x0 - x2) / twice),
        ((y0 - y1) / twice, (x1 - x0) / twice),
    ]


@_equation("EQ-PDE-FEM-001")
def edge_inputs(
    space: Space, u: Sequence[float], m: int, p: Sequence[float], label: str
) -> list[tuple[Place, list[float]]]:
    """Return all integration points on a named part of the boundary.

    References:
        [EQ-PDE-FEM-001]. Three points of Gauss on an edge, and the point itself in
        one dimension.

    """
    mesh = space.mesh
    out = []
    for facet, name in mesh.labels.items():
        if name != label:
            continue
        points = [mesh.points[i] for i in facet]
        nodes = facet
        rule: list[tuple[tuple[float, ...], float]] = [((1.0,), 1.0)]
        size = 1.0
        if len(facet) == 2:
            size = math.dist(*points)
            rule = _cell_rule(1)
            if facet in space.edges:
                nodes = (*facet, space.edges[facet])
        for b, w in rule:
            values = [1.0] if len(facet) == 1 else _shapes(b, space.degree)[0]
            x = [sum(map(mul, b, line)) for line in zip(*points, strict=True)]
            here = [
                sum(v * u[m * k + i] for v, k in zip(values, nodes, strict=True))
                for i in range(m)
            ]
            place = Place(nodes, facet, b, (values,), w * size, x, [])
            out.append((place, [*x, *here, *p]))
    return out


@_equation("EQ-PDE-FEM-001")
def assemble(
    form: WeakForm,
    space: Space,
    u: Sequence[float],
    p: Sequence[float],
    matrix: bool,
    *,
    points: Sequence[tuple[Place, list[float]]] | None = None,
) -> tuple[list[float], Rows]:
    """Return the residual for all shape functions and its derivative.

    Args:
        form: The equation.
        space: The nodes.
        u: Values at the nodes.
        p: Parameters.
        matrix: Whether the derivative is needed.
        points: The result of ``cell_inputs`` if it is known.

    Equation:
        [EQ-PDE-FEM-001].

    References:
        [EQ-PDE-FEM-001]. ``int F . grad v - f v`` minus the inflow.

    """
    m, d = form.states, space.mesh.dimension
    size = m * len(space.nodes)
    residual = [0.0] * size
    rows: Rows = [{} for _ in range(size)] if matrix else []
    plain, joint, _ = form.inner(d)
    # Output of the program: the flux of every state, then the negative sources.
    parts = [(i, 1 + c) for i in range(m) for c in range(d)] + [
        (i, 0) for i in range(m)
    ]
    # Its derivatives: by the states, then by the gradient of every state.
    sides = [(j, 0) for j in range(m)] + [
        (j, 1 + c) for j in range(m) for c in range(d)
    ]
    batches = [
        (
            joint if matrix else plain,
            parts,
            sides,
            points or cell_inputs(space, u, m, p),
        )
    ]
    for label in form.inflows:
        plain, joint, _ = form.outer(d, label)
        single = [(i, 0) for i in range(m)]
        batches.append(
            (
                joint if matrix else plain,
                single,
                single,
                edge_inputs(space, u, m, p, label),
            )
        )
    for program, tests, trials, places in batches:
        last: Cell | None = None
        local: list[list[float]] = []
        for at, inputs in places:
            found = program.evaluate(inputs)
            for (i, r), v in zip(tests, found, strict=False):
                v *= at.weight
                if v:
                    for k, s in zip(at.nodes, at.shapes[r], strict=True):
                        residual[m * k + i] += v * s
            if not matrix:
                continue
            if at.nodes is not last:
                _scatter(rows, last, local, m)
                last = at.nodes
                local = [[0.0] * (m * len(last)) for _ in range(m * len(last))]
            place = len(tests)
            for i, r in tests:
                for j, c in trials:
                    v = at.weight * found[place]
                    place += 1
                    if v:
                        right = [v * s for s in at.shapes[c]]
                        for a, s in enumerate(at.shapes[r]):
                            line = local[m * a + i]
                            for b, t in enumerate(right):
                                line[m * b + j] += s * t
        if matrix:
            _scatter(rows, last, local, m)
    return residual, rows


@_equation("EQ-PDE-FEM-001")
def _scatter(rows: Rows, nodes: Cell | None, local: list[list[float]], m: int) -> None:
    """Add the matrix of one cell to the whole matrix.

    References:
        [EQ-PDE-FEM-001]. No equation is evaluated.

    """
    if nodes is None:
        return
    columns = [m * k + i for k in nodes for i in range(m)]
    for k, line in zip(columns, local, strict=True):
        row = rows[k]
        for c, v in zip(columns, line, strict=True):
            row[c] = row.get(c, 0.0) + v


class Factor:
    """The factors of a matrix for the unknowns that are not fixed.

    References:
        [EQ-PDE-FEM-001]. Symmetric positive definite matrices use the method of
        Cholesky, all others an elimination with pivots.

    """

    __slots__ = ("_free", "_lower", "_other", "_size")

    @_equation("EQ-PDE-FEM-001")
    def __init__(self, rows: Rows, fixed: Mapping[int, float]) -> None:
        """Factorize the matrix without the fixed rows and columns.

        Raises:
            ArithmeticError: If the matrix is singular.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        self._size = len(rows)
        self._free = [i for i in range(len(rows)) if i not in fixed]
        place = {i: k for k, i in enumerate(self._free)}
        even = all(
            abs(v - rows[j].get(i, 0.0)) <= 1e-11 * abs(rows[i][i])
            for i in self._free
            for j, v in rows[i].items()
            if j in place and j < i
        )
        pointer, columns, data = [0], [], []
        for i in self._free:
            row = rows[i]
            for j in sorted(row):
                if j in place:
                    columns.append(place[j])
                    data.append(
                        0.5 * (row[j] + rows[j].get(i, 0.0)) if even else row[j]
                    )
            pointer.append(len(columns))
        n = len(self._free)
        matrix = CSRMatrix((n, n), pointer, columns, data)
        self._lower = sparse_cholesky(matrix, "min_degree") if even else None
        self._other = None
        if self._lower is None or not self._lower.converged:
            self._lower = None
            self._other = sparse_lu_factor(matrix)
            if not self._other.converged:
                raise ArithmeticError(
                    "the equations are singular; is enough of the boundary fixed?"
                )

    @_equation("EQ-PDE-FEM-001")
    def solve(self, right: Sequence[float], *, transposed: bool = False) -> list[float]:
        """Return the solution, with zero for the fixed unknowns.

        References:
            [EQ-PDE-FEM-001]. The factors are used for both matrices.

        """
        side = [right[i] for i in self._free]
        if self._lower is not None:
            found: Sequence[float] = self._lower.solve(side)
        elif self._other is not None:
            found = (
                self._other.solve_transpose(side)
                if transposed
                else self._other.solve(side)
            )
        out = [0.0] * self._size
        for i, v in zip(self._free, found, strict=True):
            out[i] = float(v)
        return out


@dataclass(frozen=True, slots=True)
class FiniteElementSolution:
    """A solution as values at the nodes.

    Attributes:
        space: The nodes and cells.
        values: The unknown functions at the nodes, one after another for each node.
        states: Number of unknown functions.
        parameters: The parameters of the equation.
        iterations: Newton iterations.

    References:
        [EQ-PDE-FEM-001].

    """

    space: Space = field(repr=False)
    values: tuple[float, ...] = field(repr=False)
    states: int
    parameters: tuple[float, ...]
    iterations: int

    @property
    @_equation("EQ-PDE-FEM-001")
    def mesh(self) -> SimplexMesh:
        """Return the mesh.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        return self.space.mesh

    @property
    @_equation("EQ-PDE-FEM-001")
    def nodes(self) -> tuple[Point, ...]:
        """Return the points whose values are stored.

        References:
            [EQ-PDE-FEM-001]. No equation is evaluated.

        """
        return self.space.nodes

    @_equation("EQ-PDE-FEM-001")
    def __call__(self, point: Sequence[float]) -> tuple[float, ...]:
        """Return all unknown functions at a point.

        Raises:
            ValueError: If the point is outside of the mesh.

        References:
            [EQ-PDE-FEM-001]. The shape functions of the cell are evaluated.

        """
        mesh, m = self.space.mesh, self.states
        best = -math.inf
        spot: tuple[int, tuple[float, ...]] = (0, (1.0,))
        for index, cell in enumerate(mesh.cells):
            corners = [mesh.points[i] for i in cell]
            tilts = _tilts(corners)
            b = [
                1.0 / len(cell)
                + sum(
                    t[k] * (point[k] - sum(q[k] for q in corners) / len(cell))
                    for k in range(mesh.dimension)
                )
                for t in tilts
            ]
            if min(b) > best:
                best, spot = min(b), (index, tuple(b))
                if best >= 0.0:
                    break
        if best < -1e-9:
            raise ValueError(f"the point {tuple(point)} is outside of the mesh")
        values, _ = _shapes(spot[1], self.space.degree)
        nodes = self.space.cell_nodes[spot[0]]
        return tuple(
            math.fsum(
                v * self.values[m * k + i] for v, k in zip(values, nodes, strict=True)
            )
            for i in range(m)
        )


@_equation("EQ-PDE-FEM-001")
@_source("REF-BRENNER-SCOTT-2008", where=None, relation="background")
def solve_weak_form(
    form: WeakForm,
    mesh: SimplexMesh,
    *,
    parameters: Sequence[float] = (),
    degree: int = 1,
    guess: Callable[[Point], Any] | None = None,
    tolerance: float = 1e-10,
) -> FiniteElementSolution:
    """Solve an equation on a mesh.

    Args:
        form: The equation.
        mesh: The mesh.
        parameters: Values of the parameters.
        degree: One for linear or two for quadratic elements.
        guess: First guess for a nonlinear equation.
        tolerance: Size of the last Newton step relative to the solution.

    Returns:
        The solution.

    Raises:
        ArithmeticError: If the equations are singular or Newton's method fails.
        ValueError: If the number of parameters does not fit.

    Equation:
        [EQ-PDE-FEM-001].

    References:
        [EQ-PDE-FEM-001], [REF-BRENNER-SCOTT-2008].

    """
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    space = Space(mesh, degree)
    start = [0.0] * (form.states * len(space.nodes))
    if guess is not None:
        for k, x in enumerate(space.nodes):
            value = guess(x)
            entries = value if isinstance(value, (list, tuple)) else [value]
            for i, v in enumerate(entries):
                start[form.states * k + i] = float(v)
    p = checked_parameters(form, parameters)
    values, count, _ = newton(form, space, start, p, tolerance)
    return FiniteElementSolution(space, tuple(values), form.states, p, count)


@_equation("EQ-PDE-FEM-001")
def checked_parameters(form: WeakForm, given: Sequence[float]) -> tuple[float, ...]:
    """Return the parameters as numbers.

    Raises:
        ValueError: If their number does not fit.

    References:
        [EQ-PDE-FEM-001]. No equation is evaluated.

    """
    p = tuple(float(v) for v in given)
    if len(p) != form.parameters:
        raise ValueError(f"the equation has {form.parameters} parameters, not {len(p)}")
    return p


@_equation("EQ-PDE-FEM-001")
def newton(
    form: WeakForm,
    space: Space,
    start: Sequence[float],
    p: Sequence[float],
    tolerance: float,
) -> tuple[list[float], int, Factor]:
    """Return the nodal values, the iterations and the factors at the solution.

    Raises:
        ArithmeticError: If the iteration does not converge.

    References:
        [EQ-PDE-FEM-001]. A step is shortened until the residual decreases. A linear
        equation needs one step.

    """
    fixed, _ = form.closed_values(space, p)
    u = list(start)
    for i, v in fixed.items():
        u[i] = v

    @_equation("EQ-PDE-FEM-001")
    def level(r: Sequence[float]) -> float:
        """Return the size of the residual of the free unknowns.

        References:
            [EQ-PDE-FEM-001]. A norm.

        """
        return math.sqrt(math.fsum(v * v for i, v in enumerate(r) if i not in fixed))

    residual, rows = assemble(form, space, u, p, True)
    for count in range(1, 51):
        factor = Factor(rows, fixed)
        step = factor.solve([-v for v in residual])
        now, length = level(residual), 1.0
        while True:
            trial = [a + length * b for a, b in zip(u, step, strict=True)]
            try:
                fresh, _ = assemble(form, space, trial, p, False)
                size = level(fresh)
            except (ArithmeticError, ValueError):
                size = math.inf
            change = length * max(map(abs, step))
            small = change <= tolerance * (max(map(abs, trial)) + 1e-300)
            if size <= (1.0 - 0.1 * length) * now or (small and size < math.inf):
                break
            length *= 0.5
            if length < 1e-6:
                raise ArithmeticError("Newton's method does not converge")
        u = trial
        if small or size <= 1e-11 * now:
            return u, count, factor
        residual, rows = assemble(form, space, u, p, True)
    raise ArithmeticError("Newton's method does not converge")
