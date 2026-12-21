"""Graph colorings that group derivative directions.

A coloring assigns each vertex a color ``0, 1, ...``. Three kinds are used.

* A *proper* (distance-1) coloring gives adjacent vertices different colors.
  On the column intersection graph of a Jacobian pattern it is a partition
  of the columns into groups without a common row, so the columns of a group
  can share one directional derivative [EQ-AD-COLOR-001].
* A *star* coloring is proper and uses at least three colors on every path
  on four vertices. On the adjacency graph of a symmetric pattern it lets
  every entry be read off one compressed column directly [EQ-AD-COLOR-002].
* An *acyclic* coloring is proper and uses at least three colors on every
  cycle. It needs fewer colors than a star coloring in general; the entries
  are then recovered by substitution along trees [EQ-AD-COLOR-003].

Finding a coloring with the fewest colors is NP-hard for each kind, so all
routines here are greedy: vertices are taken in a chosen order and each
receives the smallest color that keeps the property. A greedy proper
coloring never uses more than the maximum degree plus one colors; no routine
claims to be optimal. Every result can be checked by the ``is_*`` functions,
which test the definitions directly and share no code with the routines.

Experimental (unreleased; ADR-0560).

References:
    [EQ-AD-COLOR-001], [EQ-AD-COLOR-002], [EQ-AD-COLOR-003],
    [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.sparse.pattern import Graph, SparsityPattern

__all__ = [
    "ORDERINGS",
    "Coloring",
    "acyclic_coloring",
    "column_coloring",
    "greedy_coloring",
    "is_acyclic_coloring",
    "is_column_partition",
    "is_proper_coloring",
    "is_star_coloring",
    "row_coloring",
    "star_coloring",
    "static_order",
]

ORDERINGS = (
    "natural",
    "largest_first",
    "smallest_last",
    "incidence_degree",
    "saturation",
)
"""Vertex orders of the greedy colorings."""


@dataclass(frozen=True)
class Coloring:
    """A coloring and how it was obtained.

    Attributes:
        colors: Color of each vertex, numbered from zero without gaps.
        count: Number of colors used.
        kind: ``"proper"``, ``"star"`` or ``"acyclic"``.
        order: The vertex order that was used.

    References:
        [EQ-AD-COLOR-001].

    """

    colors: tuple[int, ...]
    count: int
    kind: str
    order: str

    @_equation("EQ-AD-COLOR-001")
    def groups(self) -> tuple[tuple[int, ...], ...]:
        """Return the vertices of each color, in increasing order.

        References:
            [EQ-AD-COLOR-001].

        """
        groups: list[list[int]] = [[] for _ in range(self.count)]
        for vertex, color in enumerate(self.colors):
            groups[color].append(vertex)
        return tuple(tuple(group) for group in groups)


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_order(order: str) -> None:
    """Refuse an unknown order name.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if order not in ORDERINGS:
        raise ValueError(f"order must be one of {ORDERINGS}, got {order!r}")


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_graph(graph: Graph) -> None:
    """Refuse a graph that is not symmetric or has a loop.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    size = len(graph)
    for vertex, neighbours in enumerate(graph):
        for other in neighbours:
            if not 0 <= other < size:
                raise ValueError(
                    f"vertex {vertex} has a neighbour {other} out of range"
                )
            if other == vertex:
                raise ValueError(f"vertex {vertex} is its own neighbour")
            if vertex not in graph[other]:
                raise ValueError(
                    f"the graph is not symmetric: {other} lacks neighbour {vertex}"
                )


@_equation("EQ-AD-COLOR-001")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 11.1, pp. 690-693",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the largest-first and smallest-last policies and discusses "
        "alternatives. Deterministic tie and natural order handling are local."
    ),
)
@_scientific_method(
    "uncertis.static_order", operation="numerics.autodiff.vertex_ordering"
)
def static_order(graph: Graph, order: str) -> tuple[int, ...]:
    """Return the vertices in one of the three static orders.

    ``natural`` keeps the index order.

    ``largest_first`` sorts by decreasing degree (ties by index).
    ``smallest_last`` removes a vertex of smallest degree in the remaining
    graph again and again and colors in the reverse order of removal, so
    each vertex has few neighbours among those colored before it.

    Raises:
        ValueError: For another order name.

    Equation:
        [EQ-AD-COLOR-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    size = len(graph)
    if order == "natural":
        return tuple(range(size))
    if order == "largest_first":
        return tuple(sorted(range(size), key=lambda v: (-len(graph[v]), v)))
    if order != "smallest_last":
        raise ValueError(f"{order!r} is not a static order")
    degree = [len(neighbours) for neighbours in graph]
    heap = [(degree[v], v) for v in range(size)]
    heapq.heapify(heap)
    removed = [False] * size
    sequence: list[int] = []
    while heap:
        current, vertex = heapq.heappop(heap)
        if removed[vertex] or current != degree[vertex]:
            continue
        removed[vertex] = True
        sequence.append(vertex)
        for other in graph[vertex]:
            if not removed[other]:
                degree[other] -= 1
                heapq.heappush(heap, (degree[other], other))
    sequence.reverse()
    return tuple(sequence)


@_equation("EQ-AD-COLOR-001")
def _smallest_free(forbidden: set[int]) -> int:
    """Return the smallest non-negative integer that is not forbidden.

    References:
        [EQ-AD-COLOR-001].

    """
    color = 0
    while color in forbidden:
        color += 1
    return color


# ---------------------------------------------------------------------------
# Proper colorings
# ---------------------------------------------------------------------------


@_equation("EQ-AD-COLOR-001")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Sections 2.2 and 3.5.3",
    review="equation_read",
    relation="background",
    note=(
        "Gives proper distance-one coloring and assignment of the first color "
        "not used by already colored neighbors."
    ),
)
@_scientific_method(
    "uncertis.greedy_coloring", operation="numerics.autodiff.sparse_coloring"
)
def greedy_coloring(graph: Graph, *, order: str = "largest_first") -> Coloring:
    """Color a graph greedily so that adjacent vertices differ.

    Each vertex, taken in the chosen order, receives the smallest color not
    used by a neighbour. The result uses at most ``max degree + 1`` colors.
    ``incidence_degree`` takes next the vertex with the most colored
    neighbours; ``saturation`` takes the vertex whose neighbours already use
    the most distinct colors (ties by degree, then index).

    Args:
        graph: Symmetric adjacency sets without loops.
        order: One of :data:`ORDERINGS`.

    Returns:
        The coloring, of kind ``"proper"``.

    Raises:
        ValueError: For an unknown order or a graph that is not symmetric.

    Equation:
        [EQ-AD-COLOR-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    _check_order(order)
    _check_graph(graph)
    size = len(graph)
    colors = [-1] * size
    if order in ("incidence_degree", "saturation"):
        _dynamic(graph, colors, saturation=order == "saturation")
    else:
        for vertex in static_order(graph, order):
            colors[vertex] = _smallest_free({colors[w] for w in graph[vertex]})
    return Coloring(tuple(colors), max(colors, default=-1) + 1, "proper", order)


@_equation("EQ-AD-COLOR-001")
@_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
def _dynamic(graph: Graph, colors: list[int], *, saturation: bool) -> None:
    """Color in incidence-degree or saturation-degree order, in place.

    The priority of a vertex is the number of its colored neighbours
    (incidence degree) or the number of distinct colors among them
    (saturation degree). Stale heap entries are skipped.

    Equation:
        [EQ-AD-COLOR-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    size = len(graph)
    key = [0] * size
    seen: list[set[int]] = [set() for _ in range(size)]
    heap = [(0, -len(graph[v]), v) for v in range(size)]
    heapq.heapify(heap)
    while heap:
        priority, _, vertex = heapq.heappop(heap)
        if colors[vertex] >= 0 or -priority != key[vertex]:
            continue
        color = _smallest_free({colors[w] for w in graph[vertex]})
        colors[vertex] = color
        for other in graph[vertex]:
            if colors[other] >= 0:
                continue
            if saturation:
                if color in seen[other]:
                    continue
                seen[other].add(color)
            key[other] += 1
            heapq.heappush(heap, (-key[other], -len(graph[other]), other))


@_equation("EQ-AD-COLOR-001")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 3.1, Definition 3.2; Section 3.3, Lemma 3.7",
    review="equation_read",
    relation="background",
    note=(
        "Gives structural column orthogonality and the equivalence to proper "
        "coloring of the column intersection graph."
    ),
)
@_scientific_method(
    "uncertis.column_coloring", operation="numerics.autodiff.sparse_coloring"
)
def column_coloring(
    pattern: SparsityPattern, *, order: str = "largest_first"
) -> Coloring:
    """Partition the columns of a pattern into structurally orthogonal groups.

    Two columns may share a color only when no row has a structural nonzero
    in both. This is a proper coloring of the column intersection graph.
    For the orders ``natural`` and ``largest_first`` the graph is not built:
    each row keeps the set of colors of its colored columns as a bit set, and
    a column takes the smallest color absent from the rows it meets
    (``largest_first`` then sorts by the number of entries that share a row
    with the column, counted with multiplicity). The other orders build the
    intersection graph, which costs the sum of the squared row lengths.

    Args:
        pattern: Pattern of an ``m x n`` matrix.
        order: One of :data:`ORDERINGS`.

    Returns:
        A coloring of the ``n`` columns, of kind ``"proper"``.

    Equation:
        [EQ-AD-COLOR-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    _check_order(order)
    if order not in ("natural", "largest_first"):
        return greedy_coloring(pattern.column_intersection_graph(), order=order)
    rows = pattern.rows
    columns = pattern.columns
    size = len(columns)
    if order == "natural":
        sequence: Sequence[int] = range(size)
    else:
        weight = [sum(len(rows[i]) - 1 for i in column) for column in columns]
        sequence = sorted(range(size), key=lambda j: (-weight[j], j))
    used = [0] * len(rows)
    colors = [-1] * size
    for j in sequence:
        mask = 0
        for i in columns[j]:
            mask |= used[i]
        free = ~mask & (mask + 1)
        color = free.bit_length() - 1
        colors[j] = color
        for i in columns[j]:
            used[i] |= free
    return Coloring(tuple(colors), max(colors, default=-1) + 1, "proper", order)


@_equation("EQ-AD-COLOR-001")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 3.2, text after Problem 3.3",
    review="locator_checked",
    relation="background",
    note=(
        "Identifies the analogous row partition by exchanging sides of the "
        "bipartite graph, as the implementation does by transposition."
    ),
)
@_scientific_method(
    "uncertis.row_coloring", operation="numerics.autodiff.sparsity_coloring"
)
def row_coloring(pattern: SparsityPattern, *, order: str = "largest_first") -> Coloring:
    """Partition the rows of a pattern into structurally orthogonal groups.

    The rows of a group have no common column and can share one reverse
    sweep. This is :func:`column_coloring` of the transposed pattern.

    Equation:
        [EQ-AD-COLOR-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    return column_coloring(pattern.transpose(), order=order)


# ---------------------------------------------------------------------------
# Star and acyclic colorings
# ---------------------------------------------------------------------------


@_equation("EQ-AD-COLOR-002")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 4.2, Definition 4.5; Section 4.3.1, Algorithm 4.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the star constraint and a greedy construction. The library uses "
        "its own ordering and conflict checks."
    ),
)
@_scientific_method(
    "uncertis.star_coloring", operation="numerics.autodiff.sparse_coloring"
)
def star_coloring(graph: Graph, *, order: str = "largest_first") -> Coloring:
    """Color a graph so that every path on four vertices has three colors.

    Vertices are taken in a static order (``incidence_degree`` and
    ``saturation`` fall back to ``smallest_last``). When vertex ``v`` is
    colored, a color ``c`` is refused if it would complete a path on four
    colored vertices with two colors. With ``v`` at an end, ``v - w - x - y``
    with ``color(w) = color(y)``, the color of ``x`` is refused; this is the
    case exactly when ``x`` has two neighbours of the color of ``w``. With
    ``v`` inside, ``a - v - w - x`` with ``color(a) = color(w)``, the colors
    of the colored neighbours of ``a`` and of ``w`` are refused. Since every
    such path is excluded when its last vertex is colored, the result is a
    star coloring.

    Args:
        graph: Symmetric adjacency sets without loops.
        order: One of :data:`ORDERINGS`.

    Returns:
        The coloring, of kind ``"star"``.

    Equation:
        [EQ-AD-COLOR-002].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    _check_order(order)
    _check_graph(graph)
    size = len(graph)
    colors = [-1] * size
    counts: list[dict[int, int]] = [{} for _ in range(size)]
    static = order if order in ("natural", "largest_first") else "smallest_last"
    for vertex in static_order(graph, static):
        forbidden: set[int] = set()
        by_color: dict[int, list[int]] = {}
        for w in graph[vertex]:
            if colors[w] < 0:
                continue
            forbidden.add(colors[w])
            by_color.setdefault(colors[w], []).append(w)
            for x in graph[w]:
                if x != vertex and colors[x] >= 0 and counts[x].get(colors[w], 0) >= 2:
                    forbidden.add(colors[x])
        for group in by_color.values():
            if len(group) < 2:
                continue
            for w in group:
                forbidden.update(
                    colors[x] for x in graph[w] if x != vertex and colors[x] >= 0
                )
        color = _smallest_free(forbidden)
        colors[vertex] = color
        for w in graph[vertex]:
            counts[w][color] = counts[w].get(color, 0) + 1
    return Coloring(tuple(colors), max(colors, default=-1) + 1, "star", order)


@_equation("EQ-AD-COLOR-003")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 6.1.2, Definition 6.3; Section 6.1.3",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the proper coloring and no-two-colored-cycle requirements and a "
        "greedy construction. The implementation checks them with its own data "
        "structures."
    ),
)
@_scientific_method(
    "uncertis.acyclic_coloring", operation="numerics.autodiff.sparse_coloring"
)
def acyclic_coloring(graph: Graph, *, order: str = "largest_first") -> Coloring:
    """Color a graph so that every cycle has at least three colors.

    Vertices are taken in a static order (``incidence_degree`` and
    ``saturation`` fall back to ``smallest_last``). A color ``c`` is refused
    for vertex ``v`` when two neighbours of ``v`` with one color ``b`` are
    joined by a path whose vertices alternate between ``b`` and ``c``:
    coloring ``v`` with ``c`` would close a cycle with two colors. The
    search walks the vertices of colors ``b`` and ``c`` from one such
    neighbour. Its cost grows with the size of the two-colored trees; the
    routine is meant for patterns with short rows.

    Args:
        graph: Symmetric adjacency sets without loops.
        order: One of :data:`ORDERINGS`.

    Returns:
        The coloring, of kind ``"acyclic"``.

    Equation:
        [EQ-AD-COLOR-003].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    _check_order(order)
    _check_graph(graph)
    size = len(graph)
    colors = [-1] * size
    static = order if order in ("natural", "largest_first") else "smallest_last"
    for vertex in static_order(graph, static):
        by_color: dict[int, list[int]] = {}
        for w in graph[vertex]:
            if colors[w] >= 0:
                by_color.setdefault(colors[w], []).append(w)
        repeated = [group for group in by_color.values() if len(group) > 1]
        color = 0
        while color in by_color or any(
            _closes_cycle(graph, colors, group, color) for group in repeated
        ):
            color += 1
        colors[vertex] = color
    return Coloring(tuple(colors), max(colors, default=-1) + 1, "acyclic", order)


@_equation("EQ-AD-COLOR-003")
@_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
def _closes_cycle(
    graph: Graph, colors: Sequence[int], group: Sequence[int], candidate: int
) -> bool:
    """Tell whether two vertices of ``group`` are joined through two colors.

    ``group`` holds neighbours of the vertex being colored that share one
    color ``b``. The search covers the component, in the subgraph of the
    colors ``b`` and ``candidate``, of each member in turn.

    Equation:
        [EQ-AD-COLOR-003].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    base = colors[group[0]]
    members = set(group)
    reached: set[int] = set()
    for start in group:
        if start in reached:
            return True
        stack = [start]
        component = {start}
        while stack:
            node = stack.pop()
            wanted = candidate if colors[node] == base else base
            for other in graph[node]:
                if colors[other] == wanted and other not in component:
                    if other in members:
                        return True
                    component.add(other)
                    stack.append(other)
        reached |= component
    return False


# ---------------------------------------------------------------------------
# Validators: the definitions, tested directly
# ---------------------------------------------------------------------------


@_equation("EQ-AD-COLOR-001")
def _complete(graph: Graph, colors: Sequence[int]) -> bool:
    """Tell whether every vertex has a non-negative integer color.

    References:
        [EQ-AD-COLOR-001].

    """
    return len(colors) == len(graph) and all(
        isinstance(color, int) and color >= 0 for color in colors
    )


@_equation("EQ-AD-COLOR-001")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 2.2, definition of distance-one coloring",
    review="equation_read",
    relation="background",
    note="Gives the adjacent-vertex color inequality checked by the function.",
)
def is_proper_coloring(graph: Graph, colors: Sequence[int]) -> bool:
    """Tell whether adjacent vertices have different colors.

    Equation:
        [EQ-AD-COLOR-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    if not _complete(graph, colors):
        return False
    return all(
        colors[v] != colors[w] for v, neighbours in enumerate(graph) for w in neighbours
    )


@_equation("EQ-AD-COLOR-001")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 3.1, Definition 3.2",
    review="equation_read",
    relation="background",
    note=(
        "Gives the structural orthogonality condition of at most one entry per "
        "group in every row."
    ),
)
@_scientific_method(
    "uncertis.is_column_partition",
    operation="numerics.autodiff.sparsity_coloring_check",
)
def is_column_partition(pattern: SparsityPattern, colors: Sequence[int]) -> bool:
    """Tell whether no row has two structural nonzeros in columns of one color.

    Equation:
        [EQ-AD-COLOR-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    if len(colors) != pattern.shape[1] or any(
        not isinstance(color, int) or color < 0 for color in colors
    ):
        return False
    for row in pattern.rows:
        seen = {colors[j] for j in row}
        if len(seen) != len(row):
            return False
    return True


@_equation("EQ-AD-COLOR-002")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 4.2, Definition 4.5",
    review="equation_read",
    relation="background",
    note=(
        "Gives the proper coloring and four-vertex path conditions tested by "
        "the function."
    ),
)
def is_star_coloring(graph: Graph, colors: Sequence[int]) -> bool:
    """Tell whether the coloring is proper and no path on four vertices has two colors.

    Every path ``a - v - w - x`` is enumerated from its middle edge.

    Equation:
        [EQ-AD-COLOR-002].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    if not is_proper_coloring(graph, colors):
        return False
    for v, neighbours in enumerate(graph):
        for w in neighbours:
            for a in neighbours:
                if a == w or colors[a] != colors[w]:
                    continue
                for x in graph[w]:
                    if x != v and x != a and colors[x] == colors[v]:
                        return False
    return True


@_equation("EQ-AD-COLOR-003")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 6.1.2, Definition 6.3",
    review="equation_read",
    relation="background",
    note=(
        "Defines acyclic coloring as proper coloring with every two-color "
        "induced subgraph a forest."
    ),
)
def is_acyclic_coloring(graph: Graph, colors: Sequence[int]) -> bool:
    """Tell whether the coloring is proper and every two colors induce a forest.

    A graph is a forest when its number of edges equals its number of
    vertices minus its number of components; this is checked for the
    subgraph of every pair of colors.

    Equation:
        [EQ-AD-COLOR-003].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    if not is_proper_coloring(graph, colors):
        return False
    count = max(colors, default=-1) + 1
    by_color: list[list[int]] = [[] for _ in range(count)]
    for vertex, color in enumerate(colors):
        by_color[color].append(vertex)
    for first in range(count):
        for second in range(first + 1, count):
            vertices = by_color[first] + by_color[second]
            inside = set(vertices)
            edges = sum(len(graph[v] & inside) for v in vertices) // 2
            components = 0
            seen: set[int] = set()
            for start in vertices:
                if start in seen:
                    continue
                components += 1
                stack = [start]
                seen.add(start)
                while stack:
                    node = stack.pop()
                    for other in graph[node]:
                        if other in inside and other not in seen:
                            seen.add(other)
                            stack.append(other)
            if edges != len(vertices) - components:
                return False
    return True
