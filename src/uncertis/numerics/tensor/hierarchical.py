"""The hierarchical Tucker form: ranks for the nodes of a balanced tree.

A train splits the indices of a table one after the other. The hierarchical form splits
them in halves, the halves again in halves, and so on. Every node of this tree has its
own rank, and a node with two children has a small table with three indices
([EQ-TEN-HT-001]). No path from the root to an index is longer than the logarithm of
their number. For tables in which groups of indices belong together the ranks can be
smaller than those of the train, for others they are larger.

Main entry points:
    ``hierarchical_decomposition``: the form of a complete table with its error.

Assumptions:
    The whole table fits into memory. Indices that belong together are neighbours.

Common pitfalls:
    - ``2 d - 2`` nodes share the allowed error, about twice as many as the bonds of a
      train.

References:
    [EQ-TEN-HT-001], [REF-GRASEDYCK-2010].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.tensor._kernels import Block, active_kernels
from uncertis.numerics.tensor._sweeps import balanced, split
from uncertis.numerics.tensor.decompositions import _nested
from uncertis.numerics.tensor.train import _check, _flattened

__all__ = ["HierarchicalForm", "hierarchical_decomposition"]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
# The indices from the first one up to, but without, the second one.
Node = tuple[int, int]


@_equation("EQ-TEN-HT-001")
def _children(node: Node) -> tuple[Node, Node]:
    """Return the two halves of a node.

    References:
        [EQ-TEN-HT-001]. No equation is evaluated.

    """
    middle = (node[0] + node[1] + 1) // 2
    return (node[0], middle), (middle, node[1])


@dataclass(frozen=True, slots=True)
class HierarchicalForm:
    """A table as a tree of small tables.

    Attributes:
        shape: Length of every index.
        leaves: For every index a matrix with orthonormal columns.
        transfers: For every node with children the table ``B[a][b][c]`` that combines
            the bases of the children, ``a`` and ``b``, to its own basis, ``c``. A node
            is given by its first index and the one behind its last. The root has a
            single ``c``.
        relative_error: Frobenius norm of the difference, relative to the table.
        tolerance: The relative error that was allowed, or ``None``.
        limited: Nodes at which the rank limit dropped more than the tolerance allows.

    References:
        [EQ-TEN-HT-001], [REF-GRASEDYCK-2010].

    """

    shape: tuple[int, ...]
    leaves: tuple[Matrix, ...] = field(repr=False)
    transfers: dict[Node, tuple[Matrix, ...]] = field(repr=False)
    relative_error: float
    tolerance: float | None
    limited: tuple[Node, ...]

    @property
    @_equation("EQ-TEN-HT-001")
    def met(self) -> bool:
        """Return whether the error is within the tolerance.

        References:
            [EQ-TEN-HT-001]. The error is compared with the tolerance.

        """
        return self.tolerance is None or self.relative_error <= self.tolerance

    @property
    @_equation("EQ-TEN-HT-001")
    def ranks(self) -> dict[Node, int]:
        """Return the rank of every node but the root.

        References:
            [EQ-TEN-HT-001]. No equation is evaluated.

        """
        found = {(k, k + 1): len(leaf[0]) for k, leaf in enumerate(self.leaves)}
        for node, table in self.transfers.items():
            if node != (0, len(self.shape)):
                found[node] = len(table[0][0])
        return found

    @property
    @_equation("EQ-TEN-HT-001")
    def stored_numbers(self) -> int:
        """Return the number of stored entries.

        References:
            [EQ-TEN-HT-001]. The sizes of all small tables are added.

        """
        return sum(len(leaf) * len(leaf[0]) for leaf in self.leaves) + sum(
            len(table) * len(table[0]) * len(table[0][0])
            for table in self.transfers.values()
        )

    @_equation("EQ-TEN-HT-001")
    def __getitem__(self, index: Sequence[int]) -> float:
        """Return one entry of the table.

        Raises:
            IndexError: If the index does not fit.

        References:
            [EQ-TEN-HT-001]. The tree is evaluated from the leaves to the root.

        """
        if len(index) != len(self.shape):
            raise IndexError(f"an index needs {len(self.shape)} parts")

        @_equation("EQ-TEN-HT-001")
        def row(node: Node) -> Sequence[float]:
            """Return the coefficients of the node for the given index.

            References:
                [EQ-TEN-HT-001].

            """
            if node[1] - node[0] == 1:
                return self.leaves[node[0]][index[node[0]]]
            first, second = map(row, _children(node))
            table = self.transfers[node]
            return [
                math.fsum(
                    a * b * line[c]
                    for a, part in zip(first, table, strict=True)
                    for b, line in zip(second, part, strict=True)
                )
                for c in range(len(table[0][0]))
            ]

        if len(self.shape) == 1:
            return self.leaves[0][index[0]][0]
        return row((0, len(self.shape)))[0]

    @_equation("EQ-TEN-HT-001")
    def to_array(self) -> Any:
        """Return the whole table as nested tuples, only for small ones.

        References:
            [EQ-TEN-HT-001]. The bases of all nodes are formed.

        """
        kernels = active_kernels()

        @_equation("EQ-TEN-HT-001")
        def basis(node: Node) -> Block:
            """Return the basis of a node, one row per entry of its indices.

            References:
                [EQ-TEN-HT-001].

            """
            if node[1] - node[0] == 1:
                leaf = self.leaves[node[0]]
                return kernels.matrix([v for row in leaf for v in row], len(leaf))
            first, second = map(basis, _children(node))
            table = self.transfers[node]
            flat = [v for part in table for line in part for v in line]
            # (a, b, c) times the first basis, then the second one.
            block = kernels.product(first, kernels.matrix(flat, len(table)))
            m, _ = kernels.size(first)
            n, inner = kernels.size(second)
            block = kernels.exchanged(block, 1, m, inner, len(table[0][0]))
            block = kernels.product(second, kernels.folded(block, inner))
            block = kernels.exchanged(block, 1, n, m, len(table[0][0]))
            return kernels.folded(block, m * n)

        return _nested(self.shape, kernels.numbers(basis((0, len(self.shape)))))


@_equation("EQ-TEN-HT-001")
@_source("REF-GRASEDYCK-2010", where=None, relation="background")
def hierarchical_decomposition(
    array: Any, *, tolerance: float | None = 1e-12, max_rank: int | None = None
) -> HierarchicalForm:
    """Return the hierarchical form of a complete table.

    The leaves come first, then the nodes above them. Every step is a projection of the
    table that the last one left, so that the squared errors add up.

    Args:
        array: Nested sequences of numbers, or an object with a method ``tolist``.
        tolerance: Largest error relative to the Frobenius norm, or ``None``.
        max_rank: Largest rank of a node, or ``None``.

    Returns:
        The form with its error.

    Raises:
        ValueError: If the nesting is not regular or an option has no meaning.

    Equation:
        [EQ-TEN-HT-001].

    References:
        [EQ-TEN-HT-001], [REF-GRASEDYCK-2010].

    """
    _check(tolerance, max_rank)
    shape, numbers = _flattened(array)
    d = len(shape)
    kernels = active_kernels()
    table, exponent = balanced(kernels, kernels.matrix(numbers, 1))
    whole = kernels.norm(table) or 1.0
    levels: list[list[Node]] = []
    current = [(0, d)]
    while current:
        inner = [node for node in current if node[1] - node[0] > 1]
        levels.append(inner)
        current = [child for node in inner for child in _children(node)]
    steps = [(k, k + 1) for k in range(d)] if d > 1 else []
    for level in reversed(levels[1:]):
        steps += level
    left = 0.0 if tolerance is None else tolerance * tolerance
    lost = 0.0
    limited: list[Node] = []
    # The nodes that are the indices of the present table, with their lengths.
    nodes, sizes = [(k, k + 1) for k in range(d)], list(shape)
    leaves: list[Matrix] = []
    transfers: dict[Node, tuple[Matrix, ...]] = {}
    for count, node in enumerate(steps):
        first = next(k for k, own in enumerate(nodes) if own[0] == node[0])
        width = 1 if node[1] - node[0] == 1 else 2
        pair = sizes[first : first + width]
        n = math.prod(pair)
        before, after = math.prod(sizes[:first]), math.prod(sizes[first + width :])
        rows = kernels.folded(kernels.exchanged(table, 1, before, n, after), n)
        u, carry, _, wanted, loss = split(
            kernels, rows, whole, left / (len(steps) - count), max_rank
        )
        rank = kernels.size(carry)[0]
        if rank < wanted and tolerance is not None:
            limited.append(node)
        lost += loss
        left = max(0.0, left - loss)
        table = kernels.folded(kernels.exchanged(carry, 1, rank, before, after), 1)
        nodes[first : first + width] = [node]
        sizes[first : first + width] = [rank]
        entries = kernels.numbers(u)
        matrix = tuple(tuple(entries[r * rank : (r + 1) * rank]) for r in range(n))
        if width == 1:
            leaves.append(matrix)
        else:
            transfers[node] = tuple(
                matrix[a * pair[1] : (a + 1) * pair[1]] for a in range(pair[0])
            )
    rest = [math.ldexp(v, exponent) for v in kernels.numbers(table)]
    if d == 1:
        leaves = [tuple((v,) for v in rest)]
    else:
        transfers[(0, d)] = tuple(
            tuple((v,) for v in rest[a * sizes[1] : (a + 1) * sizes[1]])
            for a in range(sizes[0])
        )
    return HierarchicalForm(
        shape=tuple(shape),
        leaves=tuple(leaves),
        transfers=transfers,
        relative_error=math.sqrt(lost),
        tolerance=tolerance,
        limited=tuple(limited),
    )
