"""Graeco-Latin squares of orders 2 modulo 4 by a search for an orthogonal mate.

Experimental.

The constructions of :mod:`uncertis.measurement.design.blocking.mixture_crossover`
refuse every order that is 2 modulo 4 (6, 10, 14, ...), because the direct product needs
an orthogonal pair of order 2. This module finds an orthogonal mate of a given Latin
square by an exhaustive search, and uses it to find a Graeco-Latin square of order 10
from a seeded sequence of starting squares.

What is derived here, what is classical and not read, and what each test
checks:

* **Transversals and mates** [EQ-MEAS-DOE-120] (derived here). A transversal of
  a Latin square ``L`` of order ``n`` is a set of ``n`` cells, one in every row
  and column, with ``n`` distinct symbols. A Latin square ``M`` is orthogonal
  to ``L`` exactly when the cells where ``M`` has the symbol ``s`` form a
  transversal of ``L`` for every ``s``; so a mate is the same thing as a
  partition of the ``n^2`` cells into ``n`` disjoint transversals, and the
  symbol of ``M`` in a cell is the index of the transversal through it. The
  tests check the equivalence in both directions on the Graeco-Latin squares
  of orders 5 and 7 built by :func:`uncertis.measurement.design.mols` and on the found
  order-10 pair.
* **Search** [EQ-MEAS-DOE-121]. The transversals are listed by backtracking
  over the rows with the columns and symbols already used held in bit masks. Then ``n``
  pairwise disjoint transversals are chosen by an exact-cover search that branches on
  the uncovered cell lying on the fewest remaining transversals (the idea of Knuth's
  algorithm X, classical, not read; this is an own implementation with bit masks, not
  dancing links). The search returns one of three results: ``"found"`` with the mate,
  ``"no_mate"`` when the whole search tree was explored without a mate (then the search
  is exhaustive), or ``"not_found_within_budget"`` when the node budget stopped it,
  which says nothing about existence. The nodes are the recursive calls of the two
  searches. A square with fewer than ``n`` transversals, in particular the cyclic square
  of even order (no transversal, classical, not read and here only confirmed by the
  enumeration for the orders tried), has no mate. The tests check the transversal counts
  of cyclic squares of orders 3 to 8 against an independent enumeration over
  permutations, every found mate with :func:`uncertis.measurement.design.check_mols` or
  :func:`uncertis.measurement.design.is_graeco_latin_square`, the finite-field squares
  of orders 3, 5 and 7 (the search finds a mate that passes the pair count), and the
  budget result. Mate existence is compared with an independent row-by-row search on
  squares of orders 4, 5 (randomly filled, outside the cyclic class) and 6, including
  one square of order 6 with 32 transversals and no mate that needs backtracking.
* **Starting squares** [EQ-MEAS-DOE-122] (derived here). A cycle switch of two
  rows (swap the entries of two rows along one cycle of the permutation that
  takes a column of the first row to the column of the second row holding the
  same symbol) keeps a Latin square. A seeded sequence of squares is obtained
  from the cyclic square by a fixed number of random cycle switches, with
  ``random.Random`` seeded by the seed of the square. The walk is not claimed to
  sample Latin squares uniformly. The tests check that every single step keeps a
  Latin square and changes the square.
* **Order 10.** The first square of the seeded sequence of order 10 that has a
  mate is stored together with its mate as :data:`ORDER_10_LATIN` and
  :data:`ORDER_10_GREEK`, so that
  :func:`graeco_latin_square_search` returns instantly for ``order = 10``. The
  tests check the stored pair with ``check_mols`` and by counting all 100
  ordered symbol pairs, rerun the search from the documented seed and find the
  same pair, and run :func:`uncertis.measurement.design.analyze_graeco_latin_square` on
  it.
* **Order 6.** The search over the transversals of a Latin square of order 6
  is exhaustive; the module reports ``"no_mate"`` for each square it tries.
  That no orthogonal pair of order 6 exists at all is Tarry's result, quoted
  and not re-derived: the search over a finite list of squares proves nothing
  about the other squares and the module does not claim it.

Assumptions:
    Latin squares are given with any hashable symbols; they are relabelled
    ``0 .. n - 1`` in the order of the first row. The node budget counts
    recursive calls and is a limit on recursive calls, not on time or on work
    (the work of a cover node grows with the number of candidates).

Common pitfalls:
    - ``"not_found_within_budget"`` is not a proof of non-existence, and a
      list of squares without a mate is not a proof that no orthogonal pair
      exists: having a mate is an isotopy invariant, and it says nothing about
      a non-isotopic square.
    - Randomising the rows, columns and symbols of a square does not change
      whether it has a mate; the starting squares are therefore changed by
      cycle switches. At a prime order this does not help: every cycle of two
      rows of a square isotopic to the cyclic square is a full row, so the
      walk of :func:`random_latin_square` stays in the isotopy class of the
      cyclic square. The search is meant for even orders (10, 14, ...), where
      the walk leaves the class (the cyclic square of even order has no
      transversal, the squares of the walk of order 10 have 796 and 844).
    - The number of transversals of a square of order 14 is so large that the
      pure Python enumeration does not finish within a test budget; order 14 is
      reported through the budget result, not found here.

References:
    [EQ-MEAS-DOE-120], [EQ-MEAS-DOE-121], [EQ-MEAS-DOE-122],
    [EQ-MEAS-DOE-063], [EQ-MEAS-DOE-032].

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import integer_at_least, integer_seed, seeded_generator
from uncertis.measurement.design.blocking.incomplete_blocks import (
    is_graeco_latin_square,
)
from uncertis.measurement.design.blocking.mixture_crossover import graeco_latin_square
from uncertis.measurement.design.blocking.protocols import is_latin_square

Square = tuple[tuple[int, ...], ...]

STATUS_FOUND = "found"
STATUS_NO_MATE = "no_mate"
STATUS_BUDGET = "not_found_within_budget"
STATUS_NONE_AMONG_TRIED = "no_mate_among_squares_tried"

DEFAULT_NODE_BUDGET = 2_000_000
DEFAULT_WALK_STEPS = 200

__all__ = [
    "DEFAULT_NODE_BUDGET",
    "DEFAULT_WALK_STEPS",
    "ORDER_10_GREEK",
    "ORDER_10_LATIN",
    "ORDER_10_SEED",
    "STATUS_BUDGET",
    "STATUS_FOUND",
    "STATUS_NONE_AMONG_TRIED",
    "STATUS_NO_MATE",
    "GraecoLatinSearch",
    "MateSearch",
    "OrthogonalMateNotFound",
    "TransversalEnumeration",
    "enumerate_transversals",
    "find_orthogonal_mate",
    "graeco_latin_square_search",
    "latin_cycle_switch",
    "random_latin_square",
    "search_graeco_latin_square",
]


class OrthogonalMateNotFound(RuntimeError):
    """No orthogonal mate was found within the budget of a search.

    The message always says that this is a limit of the search and not a
    statement about existence.

    References:
        [EQ-MEAS-DOE-121]. No mathematical equation is evaluated.

    """


class _BudgetStop(Exception):
    """Internal signal that the node budget is used up.

    References:
        [EQ-MEAS-DOE-121]. No mathematical equation is evaluated.

    """


@dataclass(frozen=True)
class TransversalEnumeration:
    """The transversals of a Latin square.

    Args:
        order: Order ``n`` of the square.
        transversals: Each transversal as the tuple of its columns, one per
            row, in lexicographic order. Incomplete when ``complete`` is false.
        count: Number of transversals listed.
        nodes: Number of backtracking calls made.
        complete: Whether the enumeration ran to the end (not stopped by the
            budget).

    References:
        [EQ-MEAS-DOE-120].

    """

    order: int
    transversals: tuple[tuple[int, ...], ...]
    count: int
    nodes: int
    complete: bool


@dataclass(frozen=True)
class MateSearch:
    """Result of a search for an orthogonal mate of one Latin square.

    Args:
        order: Order ``n``.
        status: ``"found"``, ``"no_mate"`` (the whole search tree was explored
            and no mate exists) or ``"not_found_within_budget"`` (the budget
            stopped the search; nothing is known about existence).
        mate: The mate, symbols ``0 .. n - 1`` labelled by the column of the
            transversal in row 0, or ``None``.
        transversal_count: Number of transversals listed (partial when the
            budget stopped the enumeration).
        transversal_nodes: Backtracking calls of the enumeration.
        cover_nodes: Recursive calls of the exact-cover search.
        exhaustive: Whether the whole search tree was explored without a mate,
            true exactly when ``status`` is ``"no_mate"``.
        reason: A sentence stating why the status holds.

    References:
        [EQ-MEAS-DOE-121].

    """

    order: int
    status: str
    mate: Square | None
    transversal_count: int
    transversal_nodes: int
    cover_nodes: int
    exhaustive: bool
    reason: str

    @property
    @_equation("EQ-MEAS-DOE-121")
    def nodes(self) -> int:
        """Total number of nodes visited by the two searches.

        Returns:
            ``transversal_nodes + cover_nodes``.

        References:
            [EQ-MEAS-DOE-121]. No other equation is evaluated.

        """
        return self.transversal_nodes + self.cover_nodes


@dataclass(frozen=True)
class GraecoLatinSearch:
    """Result of a search over a seeded sequence of starting Latin squares.

    Args:
        order: Order ``n``.
        status: ``"found"``, ``"not_found_within_budget"`` (some square was
            stopped by the budget or the number of squares ran out without a
            mate) or ``"no_mate_among_squares_tried"`` (every square tried was
            searched exhaustively and has no mate; this says nothing about
            other squares).
        latin: The starting square with a mate, or ``None``.
        greek: Its mate, or ``None``.
        square_index: Position of the found square in the sequence, or
            ``None``.
        squares_tried: Number of squares searched.
        transversal_counts: Number of transversals of each square tried.
        outcomes: Status of the mate search of each square tried.
        nodes: Total nodes visited over all squares.
        reason: A sentence stating why the status holds.

    References:
        [EQ-MEAS-DOE-121], [EQ-MEAS-DOE-122].

    """

    order: int
    status: str
    latin: Square | None
    greek: Square | None
    square_index: int | None
    squares_tried: int
    transversal_counts: tuple[int, ...]
    outcomes: tuple[str, ...]
    nodes: int
    reason: str


@_equation("EQ-MEAS-DOE-120")
def _normalize(square: Sequence[Sequence[object]]) -> list[list[int]]:
    """Relabel a Latin square with the symbols ``0 .. n - 1``.

    Args:
        square: A Latin square of order at least 2 with hashable symbols.

    Returns:
        The square with each symbol replaced by its position in the first row.

    Raises:
        ValueError: If the input is not a Latin square or has order below 2.

    References:
        [EQ-MEAS-DOE-120]. No other equation is evaluated.

    """
    n = len(square)
    if n < 2:
        raise ValueError("the order must be at least 2")
    if not is_latin_square(square):
        raise ValueError("the input is not a Latin square")
    label = {symbol: k for k, symbol in enumerate(square[0])}
    return [[label[symbol] for symbol in row] for row in square]


@_equation("EQ-MEAS-DOE-120")
@_scientific_method(
    "uncertis.enumerate_transversals",
    operation="measurement.design.transversal_enumeration",
)
def enumerate_transversals(
    square: Sequence[Sequence[object]], *, node_budget: int | None = None
) -> TransversalEnumeration:
    """List the transversals of a Latin square by backtracking over the rows.

    Row ``r`` receives a column not used before whose symbol is not used
    before; a full assignment of ``n`` rows is a transversal
    [EQ-MEAS-DOE-120]. A node is one call of the row recursion.

    Args:
        square: A Latin square with hashable symbols.
        node_budget: Largest number of nodes, or ``None`` for no limit. When
            it is exceeded the enumeration stops and ``complete`` is false.

    Returns:
        The transversals found, their number, the nodes visited and whether
        the enumeration ran to the end.

    Raises:
        ValueError: If the input is not a Latin square of order at least 2, or
            the budget is negative.

    References:
        [EQ-MEAS-DOE-120].

    """
    if node_budget is not None:
        integer_at_least(node_budget, "node_budget", 0)
    sq = _normalize(square)
    n = len(sq)
    found: list[tuple[int, ...]] = []
    chosen = [0] * n
    nodes = 0

    def place(row: int, used_cols: int, used_syms: int) -> None:
        """Extend a partial transversal by the cells of one row.

        Args:
            row: Row to fill.
            used_cols: Bit mask of the columns already used.
            used_syms: Bit mask of the symbols already used.

        References:
            [EQ-MEAS-DOE-120]. No other equation is evaluated.

        """
        nonlocal nodes
        nodes += 1
        if node_budget is not None and nodes > node_budget:
            raise _BudgetStop
        if row == n:
            found.append(tuple(chosen))
            return
        for col in range(n):
            symbol = sq[row][col]
            if not (used_cols >> col) & 1 and not (used_syms >> symbol) & 1:
                chosen[row] = col
                place(row + 1, used_cols | (1 << col), used_syms | (1 << symbol))

    complete = True
    try:
        place(0, 0, 0)
    except _BudgetStop:
        complete = False
    return TransversalEnumeration(n, tuple(found), len(found), nodes, complete)


@_equation("EQ-MEAS-DOE-120")
@_equation("EQ-MEAS-DOE-121")
@_scientific_method(
    "uncertis.find_orthogonal_mate",
    operation="measurement.design.orthogonal_mate_search",
)
def find_orthogonal_mate(
    square: Sequence[Sequence[object]], *, node_budget: int | None = DEFAULT_NODE_BUDGET
) -> MateSearch:
    """Search for a Latin square orthogonal to a given one.

    The transversals are listed by :func:`enumerate_transversals`; then ``n``
    pairwise disjoint ones are chosen so that every cell is covered, branching
    on the uncovered cell with the fewest remaining transversals
    [EQ-MEAS-DOE-121]. The mate has, in each cell, the rank of the
    transversal through it, the transversals being ordered by their column in
    row 0 [EQ-MEAS-DOE-120]. The node budget is shared by both searches. A
    stop by the budget is returned as ``"not_found_within_budget"`` and is
    never an exception.

    Args:
        square: A Latin square with hashable symbols.
        node_budget: Largest total number of nodes of the two searches, or
            ``None`` for no limit.

    Returns:
        The result with the transversal count, the nodes and whether the
        search was exhaustive.

    Raises:
        ValueError: If the input is not a Latin square of order at least 2, or
            the budget is negative.

    References:
        [EQ-MEAS-DOE-120], [EQ-MEAS-DOE-121].

    """
    if node_budget is not None:
        integer_at_least(node_budget, "node_budget", 0)
    sq = _normalize(square)
    n = len(sq)
    listing = enumerate_transversals(sq, node_budget=node_budget)
    if not listing.complete:
        return MateSearch(
            n,
            STATUS_BUDGET,
            None,
            listing.count,
            listing.nodes,
            0,
            False,
            f"the node budget {node_budget} stopped the enumeration of the "
            "transversals; this says nothing about the existence of a mate",
        )
    if listing.count == 0:
        return MateSearch(
            n,
            STATUS_NO_MATE,
            None,
            0,
            listing.nodes,
            0,
            True,
            "the square has no transversal (the enumeration was complete), so "
            "no Latin square is orthogonal to it",
        )
    if listing.count < n:
        return MateSearch(
            n,
            STATUS_NO_MATE,
            None,
            listing.count,
            listing.nodes,
            0,
            True,
            f"the square has {listing.count} transversals, fewer than the {n} "
            "needed to cover the cells, so no Latin square is orthogonal to it",
        )
    cell_lists = [
        tuple(r * n + col for r, col in enumerate(t)) for t in listing.transversals
    ]
    masks = [sum(1 << cell for cell in cells) for cells in cell_lists]
    total_cells = n * n
    cover_nodes = 0
    chosen: list[int] = []
    cover_budget = None if node_budget is None else node_budget - listing.nodes

    def cover(candidates: list[int], covered: int) -> bool:
        """Choose disjoint transversals until every cell is covered.

        Args:
            candidates: Indices of the transversals disjoint from every one
                chosen so far.
            covered: Bit mask of the cells covered by the chosen ones.

        Returns:
            ``True`` when a cover was completed (the choice is in ``chosen``).

        References:
            [EQ-MEAS-DOE-121]. No other equation is evaluated.

        """
        nonlocal cover_nodes
        cover_nodes += 1
        if cover_budget is not None and cover_nodes > cover_budget:
            raise _BudgetStop
        if len(chosen) == n:
            return True
        counts = [0] * total_cells
        for k in candidates:
            for cell in cell_lists[k]:
                counts[cell] += 1
        best_cell = -1
        best_count = len(candidates) + 1
        for cell in range(total_cells):
            if not (covered >> cell) & 1 and counts[cell] < best_count:
                best_cell, best_count = cell, counts[cell]
                if best_count == 0:
                    return False
        for k in candidates:
            if not (masks[k] >> best_cell) & 1:
                continue
            rest = [j for j in candidates if not masks[j] & masks[k]]
            chosen.append(k)
            if cover(rest, covered | masks[k]):
                return True
            chosen.pop()
        return False

    try:
        success = cover(list(range(listing.count)), 0)
    except _BudgetStop:
        return MateSearch(
            n,
            STATUS_BUDGET,
            None,
            listing.count,
            listing.nodes,
            cover_nodes,
            False,
            f"the node budget {node_budget} stopped the exact-cover search "
            f"after {listing.count} transversals were listed; this says "
            "nothing about the existence of a mate",
        )
    if not success:
        return MateSearch(
            n,
            STATUS_NO_MATE,
            None,
            listing.count,
            listing.nodes,
            cover_nodes,
            True,
            f"the exact-cover search over the {listing.count} transversals was "
            "complete and found no set of disjoint transversals covering every cell",
        )
    ordered = sorted(chosen, key=lambda k: listing.transversals[k][0])
    mate = [[-1] * n for _ in range(n)]
    for symbol, k in enumerate(ordered):
        for row, col in enumerate(listing.transversals[k]):
            mate[row][col] = symbol
    return MateSearch(
        n,
        STATUS_FOUND,
        tuple(tuple(row) for row in mate),
        listing.count,
        listing.nodes,
        cover_nodes,
        False,
        f"{n} disjoint transversals cover the {total_cells} cells",
    )


@_equation("EQ-MEAS-DOE-122")
@_scientific_method(
    "uncertis.latin_cycle_switch", operation="measurement.design.latin_square_neighbour"
)
def latin_cycle_switch(
    square: Sequence[Sequence[int]], row_a: int, row_b: int, column: int
) -> Square:
    """Switch the cycle of two rows that passes through a column.

    In rows ``a`` and ``b`` the map ``c -> c'`` sends a column ``c`` to the
    column ``c'`` of row ``b`` that holds the symbol of row ``a`` in column
    ``c``. It is a permutation of the columns; the entries of the two rows are
    exchanged in the columns of the cycle through ``column``. Each row keeps
    its symbols (the cycle carries the same symbols in both rows) and each
    column keeps its symbols (only two entries of it are swapped), so the
    result is a Latin square [EQ-MEAS-DOE-122].

    Args:
        square: A Latin square with integer symbols (kept as given).
        row_a: First row.
        row_b: Second row, different from the first.
        column: A column of the cycle to switch.

    Returns:
        The new square.

    Raises:
        ValueError: If the rows are equal, an index is out of range, or the
            input is not a Latin square.

    References:
        [EQ-MEAS-DOE-122].

    """
    if len(square) < 2 or not is_latin_square(square):
        raise ValueError("the input is not a Latin square of order at least 2")
    sq = [list(row) for row in square]
    n = len(sq)
    if row_a == row_b or not (0 <= row_a < n and 0 <= row_b < n):
        raise ValueError("two different rows of the square are required")
    if not 0 <= column < n:
        raise ValueError("column is out of range")
    position_b = {symbol: col for col, symbol in enumerate(sq[row_b])}
    cycle = []
    col = column
    while True:
        cycle.append(col)
        col = position_b[sq[row_a][col]]
        if col == column:
            break
    for col in cycle:
        sq[row_a][col], sq[row_b][col] = sq[row_b][col], sq[row_a][col]
    return tuple(tuple(row) for row in sq)


@_equation("EQ-MEAS-DOE-122")
@_scientific_method(
    "uncertis.random_latin_square",
    operation="measurement.design.latin_square_generation",
)
def random_latin_square(
    order: int, *, seed: int, steps: int = DEFAULT_WALK_STEPS
) -> Square:
    """Return a Latin square after a seeded walk of cycle switches.

    The walk starts at the cyclic square ``L(i, j) = (i + j) mod n`` and
    applies ``steps`` cycle switches (see :func:`latin_cycle_switch`) with
    two distinct rows and a column drawn from ``random.Random(seed)``
    [EQ-MEAS-DOE-122]. The walk is not claimed to be uniform on the Latin
    squares. For a prime order every cycle switch of two rows of a square
    isotopic to the cyclic square swaps two whole rows (the row permutation is
    one ``n``-cycle), so the walk never leaves the isotopy class of the cyclic
    square; at a prime order use another generator. At even orders it leaves
    the class.

    Args:
        order: Order, at least 2.
        seed: Seed of the generator.
        steps: Number of cycle switches, non-negative.

    Returns:
        A Latin square with symbols ``0 .. order - 1``.

    Raises:
        ValueError: If ``order`` is below 2 or ``steps`` is negative.

    References:
        [EQ-MEAS-DOE-122].

    """
    if order < 2:
        raise ValueError("the order must be at least 2")
    if steps < 0:
        raise ValueError("steps must not be negative")
    rng = seeded_generator(seed)
    square: Square = tuple(
        tuple((i + j) % order for j in range(order)) for i in range(order)
    )
    for _ in range(steps):
        row_a, row_b = rng.sample(range(order), 2)
        square = latin_cycle_switch(square, row_a, row_b, rng.randrange(order))
    return square


@_equation("EQ-MEAS-DOE-120")
@_equation("EQ-MEAS-DOE-121")
@_equation("EQ-MEAS-DOE-122")
@_scientific_method(
    "uncertis.search_graeco_latin_square",
    operation="measurement.design.orthogonal_mate_search",
)
def search_graeco_latin_square(
    order: int,
    *,
    seed: int = 0,
    max_squares: int = 10,
    steps: int = DEFAULT_WALK_STEPS,
    node_budget: int | None = DEFAULT_NODE_BUDGET,
) -> GraecoLatinSearch:
    """Search a seeded sequence of Latin squares for one with an orthogonal mate.

    Square ``k`` is ``random_latin_square(order, seed=seed + k, steps=steps)``
    for ``k = 0, 1, ...``; each is searched by :func:`find_orthogonal_mate`
    with the node budget (per square) until one has a mate or ``max_squares``
    are tried [EQ-MEAS-DOE-121], [EQ-MEAS-DOE-122]. The result is the pair
    (square, mate), checked to be a Graeco-Latin square.

    Args:
        order: Order, at least 2.
        seed: Seed of the first square.
        max_squares: Number of squares to try, at least 1.
        steps: Cycle switches of each starting square.
        node_budget: Node budget of each square, or ``None``.

    Returns:
        The search record. ``"no_mate_among_squares_tried"`` means that every
        square was searched exhaustively and has no mate (as expected for order
        6); it does not say anything about other squares.

    Raises:
        ValueError: If an argument is out of range.
        RuntimeError: If a returned mate fails the orthogonality count (never
            for a correct search).

    References:
        [EQ-MEAS-DOE-120], [EQ-MEAS-DOE-121], [EQ-MEAS-DOE-122].

    """
    if max_squares < 1:
        raise ValueError("max_squares must be at least 1")
    counts: list[int] = []
    outcomes: list[str] = []
    nodes = 0
    for k in range(max_squares):
        start = random_latin_square(order, seed=seed + k, steps=steps)
        result = find_orthogonal_mate(start, node_budget=node_budget)
        counts.append(result.transversal_count)
        outcomes.append(result.status)
        nodes += result.nodes
        if result.status == STATUS_FOUND and result.mate is not None:
            if not is_graeco_latin_square(start, result.mate):
                raise RuntimeError("the mate is not orthogonal to the square")
            return GraecoLatinSearch(
                order,
                STATUS_FOUND,
                start,
                result.mate,
                k,
                k + 1,
                tuple(counts),
                tuple(outcomes),
                nodes,
                f"square {k} of the sequence from seed {seed} has an orthogonal mate",
            )
    exhaustive = all(o == STATUS_NO_MATE for o in outcomes)
    if exhaustive:
        return GraecoLatinSearch(
            order,
            STATUS_NONE_AMONG_TRIED,
            None,
            None,
            None,
            max_squares,
            tuple(counts),
            tuple(outcomes),
            nodes,
            f"each of the {max_squares} squares was searched exhaustively and has "
            "no mate; this is no statement about other squares",
        )
    return GraecoLatinSearch(
        order,
        STATUS_BUDGET,
        None,
        None,
        None,
        max_squares,
        tuple(counts),
        tuple(outcomes),
        nodes,
        f"no mate was found among {max_squares} squares and at least one search "
        "was stopped by the node budget; this says nothing about existence",
    )


ORDER_10_SEED = 1
"""Seed of the stored starting square of order 10 (walk of 200 cycle switches)."""

# Found by search_graeco_latin_square(10, seed=0): square 1 of the sequence
# (seed 1, 844 transversals); square 0 was searched exhaustively and has no mate.
ORDER_10_LATIN: Square = (
    (6, 2, 0, 3, 9, 7, 1, 5, 8, 4),
    (3, 4, 5, 0, 1, 8, 6, 2, 7, 9),
    (4, 3, 6, 1, 5, 2, 7, 9, 0, 8),
    (8, 1, 2, 5, 0, 3, 9, 6, 4, 7),
    (1, 5, 3, 2, 8, 4, 0, 7, 9, 6),
    (2, 8, 7, 6, 3, 9, 4, 0, 1, 5),
    (9, 0, 8, 4, 7, 1, 5, 3, 6, 2),
    (7, 9, 1, 8, 6, 5, 2, 4, 3, 0),
    (5, 6, 9, 7, 4, 0, 3, 8, 2, 1),
    (0, 7, 4, 9, 2, 6, 8, 1, 5, 3),
)
ORDER_10_GREEK: Square = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (9, 6, 8, 1, 3, 7, 5, 0, 4, 2),
    (2, 8, 7, 0, 9, 6, 1, 5, 3, 4),
    (1, 9, 4, 5, 6, 2, 7, 3, 0, 8),
    (7, 4, 6, 8, 5, 3, 0, 2, 9, 1),
    (5, 0, 3, 4, 7, 1, 8, 9, 2, 6),
    (8, 5, 9, 7, 0, 4, 2, 1, 6, 3),
    (6, 3, 1, 2, 8, 0, 9, 4, 5, 7),
    (3, 2, 0, 9, 1, 8, 4, 6, 7, 5),
    (4, 7, 5, 6, 2, 9, 3, 8, 1, 0),
)


@_equation("EQ-MEAS-DOE-063")
@_equation("EQ-MEAS-DOE-121")
@_scientific_method(
    "uncertis.graeco_latin_square_search",
    operation="measurement.design.orthogonal_mate_search",
)
def graeco_latin_square_search(
    order: int,
    *,
    seed: int = 0,
    max_squares: int = 10,
    node_budget: int | None = DEFAULT_NODE_BUDGET,
) -> tuple[Square, Square]:
    """Return a Graeco-Latin square of any order that is searched or built.

    Order 10 returns the stored pair :data:`ORDER_10_LATIN`,
    :data:`ORDER_10_GREEK` at once. Another order that is 2 modulo 4 above 6 is
    searched by :func:`search_graeco_latin_square`. Any other order is built by
    :func:`uncertis.measurement.design.graeco_latin_square` [EQ-MEAS-DOE-063],
    [EQ-MEAS-DOE-121].

    Args:
        order: The order.
        seed: Seed of the first starting square of a search.
        max_squares: Number of starting squares of a search.
        node_budget: Node budget per starting square of a search.

    Returns:
        Two orthogonal Latin squares with symbols ``0 .. order - 1``.

    Raises:
        ValueError: If the order is 2 or 6 (no pair exists, Tarry's result,
            quoted and not re-derived here) or is not constructed by
            :func:`uncertis.measurement.design.graeco_latin_square`.
        OrthogonalMateNotFound: If a search of an order other than 10 found no
            mate; the message says that this is a limit of the search.

    References:
        [EQ-MEAS-DOE-063], [EQ-MEAS-DOE-121].

    """
    integer_seed(seed)
    integer_at_least(max_squares, "max_squares", 0)
    if node_budget is not None:
        integer_at_least(node_budget, "node_budget", 0)
    if order in (2, 6):
        raise ValueError(
            f"no pair of orthogonal Latin squares of order {order} exists "
            "(for order 6 Tarry's result, quoted and not re-derived here)"
        )
    if order == 10:
        return ORDER_10_LATIN, ORDER_10_GREEK
    if order > 2 and order % 4 == 2:
        record = search_graeco_latin_square(
            order, seed=seed, max_squares=max_squares, node_budget=node_budget
        )
        if record.latin is None or record.greek is None:
            raise OrthogonalMateNotFound(
                f"no orthogonal mate of order {order} was found: {record.reason}"
            )
        return record.latin, record.greek
    return graeco_latin_square(order)
