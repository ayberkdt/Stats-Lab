"""Matrices in train form as blocks that can be applied quickly.

The cores of a matrix in train form have four indices ``(before, row, column,
after)``. Most of them consist of zeros: identity, tridiagonal and diagonal parts.
:class:`Acting` keeps them in the form in which the active kernels multiply fastest,
once for each way in which the algorithms contract them.

Main entry points:
    ``Acting``: products with trains, and the interfaces of a projected system.

Assumptions:
    An interface is a block ``(ket, operator, bra)``: the part of ``y'A x`` on one
    side of a bond, with the open sizes of ``x``, ``A`` and ``y``. It is held as a
    matrix with ``ket`` rows.

Common pitfalls:
    - Interfaces to the left of a core are those of the mirrored train.

References:
    [EQ-TEN-MPO-001], [EQ-TEN-ALS-001], [REF-OSELEDETS-2011].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis.numerics.tensor._kernels import Block, Kernels, exponent_of
from uncertis.numerics.tensor._sweeps import Matrix, Working, balanced

__all__ = [
    "Acting",
    "extended",
    "extended_side",
    "facing",
    "local_product",
    "local_side",
    "summed_core",
]

# For every row of the matrix one small matrix per column.
MatrixCore = tuple[tuple[Matrix, ...], ...]


class Acting:
    """A matrix in train form, prepared for products.

    Attributes:
        kernels: The implementation of the blocks.
        ranks: The sizes between the cores, with the two ones at the ends.
        rows: Number of rows of every core.
        columns: Number of columns of every core.
        exponent: The matrix is ``2^exponent`` times what the cores describe.

    References:
        [EQ-TEN-MPO-001]. No equation of its own is evaluated.

    """

    @_equation("EQ-TEN-MPO-001")
    def __init__(self, kernels: Kernels, cores: Sequence[MatrixCore]) -> None:
        """Scale the cores and store their numbers.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        self.kernels = kernels
        self.rows = [len(core) for core in cores]
        self.columns = [len(core[0]) for core in cores]
        self.ranks = [1, *(len(core[0][0][0]) for core in cores)]
        self.exponent = 0
        # Order of the numbers: before, row, column, after.
        self._numbers: list[list[float]] = []
        for k, core in enumerate(cores):
            numbers = [
                v
                for a in range(self.ranks[k])
                for line in core
                for m in line
                for v in m[a]
            ]
            shift = exponent_of(max(map(abs, numbers)))
            if not -8 < shift < 8:
                numbers = [math.ldexp(v, -shift) for v in numbers]
                self.exponent += shift
            self._numbers.append(numbers)
        self._links: dict[tuple[str, int], Any] = {}

    @_equation("EQ-TEN-MPO-001")
    def link(self, k: int, mirrored: bool = False) -> Any:
        """Return core ``k`` as a matrix from ``(column, after)`` to ``(before, row)``.

        With ``mirrored`` the two outer indices are exchanged.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        key = ("mirrored" if mirrored else "forward", k)
        if key not in self._links:
            numbers = self._numbers[k]
            before, after = self.ranks[k], self.ranks[k + 1]
            rows, columns = self.rows[k], self.columns[k]
            if mirrored:
                step = rows * columns * after
                numbers = [
                    numbers[a * step + (i * columns + j) * after + b]
                    for b in range(after)
                    for i in range(rows)
                    for j in range(columns)
                    for a in range(before)
                ]
                before = after
            self._links[key] = self.kernels.linked(
                self.kernels.matrix(numbers, before * rows),
                [[a * rows + i for a in range(before)] for i in range(rows)],
            )
        return self._links[key]

    @_equation("EQ-TEN-MPO-001")
    def _by_column(self, k: int) -> Any:
        """Return core ``k`` as a matrix from ``column`` to ``(before, row, after)``.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        key = ("column", k)
        if key not in self._links:
            before, after = self.ranks[k], self.ranks[k + 1]
            block = self.kernels.matrix(self._numbers[k], before * self.rows[k])
            moved = self.kernels.exchanged(
                block, before * self.rows[k], self.columns[k], after, 1
            )
            rows = self.rows[k]
            self._links[key] = self.kernels.linked(
                self.kernels.folded(moved, before * rows * after),
                [
                    [
                        (a * rows + i) * after + b
                        for a in range(before)
                        for b in range(after)
                    ]
                    for i in range(rows)
                ],
            )
        return self._links[key]

    @_equation("EQ-TEN-MPO-001")
    def core(self, k: int) -> Block:
        """Return the numbers of core ``k`` with the bond in front as rows.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        return self.kernels.matrix(self._numbers[k], self.ranks[k])

    @_equation("EQ-TEN-MPO-001")
    def by_pair(self, k: int) -> Any:
        """Return core ``k`` as a matrix from ``(row, column)`` to ``(before, after)``.

        References:
            [EQ-TEN-MPO-001]. No equation is evaluated.

        """
        key = ("pair", k)
        if key not in self._links:
            before, after = self.ranks[k], self.ranks[k + 1]
            count = self.rows[k] * self.columns[k]
            moved = self.kernels.exchanged(
                self.kernels.matrix(self._numbers[k], before), before, count, after, 1
            )
            self._links[key] = self.kernels.linked(
                self.kernels.folded(moved, before * after), [range(before * after)]
            )
        return self._links[key]

    @_equation("EQ-TEN-ALS-002")
    def averaged(self, k: int, left: Block, right: Block) -> Block:
        """Return ``sum_(a, b) left_a A[a, i, j, b] right_b`` for core ``k``.

        Args:
            k: The core.
            left: One row with a weight per value of the bond in front.
            right: One column with a weight per value of the bond behind.

        References:
            [EQ-TEN-ALS-002]. No equation of its own is evaluated.

        """
        kernels = self.kernels
        block = kernels.product(left, self.core(k))
        block = kernels.product(
            kernels.folded(block, self.rows[k] * self.columns[k]), right
        )
        return kernels.folded(block, self.rows[k])

    @_equation("EQ-TEN-ALS-002")
    def traced(self, k: int) -> Block:
        """Return ``sum_i A[a, i, i, b]`` for core ``k``.

        References:
            [EQ-TEN-ALS-002]. No equation of its own is evaluated.

        """
        key = ("trace", k)
        if key not in self._links:
            before, after, n = self.ranks[k], self.ranks[k + 1], self.columns[k]
            numbers = self._numbers[k]
            self._links[key] = self.kernels.matrix(
                [
                    math.fsum(
                        numbers[((a * n + i) * n + i) * after + b] for i in range(n)
                    )
                    for a in range(before)
                    for b in range(after)
                ],
                before,
            )
        return self._links[key]

    @_equation("EQ-TEN-MPO-001")
    def applied(self, x: Working, inner: Sequence[int] | None = None) -> Working:
        """Return the product with a train, with the products of the ranks.

        Args:
            x: The train. Its index ``k`` has the length ``columns[k] * inner[k]``
                with the part that is summed in front.
            inner: Lengths of the parts of the indices that are not summed, or
                ``None`` for a plain product with a vector.

        References:
            [EQ-TEN-MPO-001]. Every pair of cores is summed over one index.

        """
        kernels = self.kernels
        cores = []
        shape = []
        for k, core in enumerate(x.cores):
            small, after = x.ranks[k], x.ranks[k + 1]
            free = 1 if inner is None else inner[k]
            before, behind, rows = self.ranks[k], self.ranks[k + 1], self.rows[k]
            # (small, column, free * after) -> (column, small * free * after)
            block = kernels.exchanged(core, 1, small, self.columns[k], free * after)
            block = kernels.folded(block, self.columns[k])
            block = kernels.through(self._by_column(k), block)
            # (before, row * behind, small, free * after)
            block = kernels.exchanged(block, before, rows * behind, small, free * after)
            if free > 1:
                block = kernels.exchanged(
                    block, before * small * rows, behind, free, after
                )
            cores.append(kernels.folded(block, before * small))
            shape.append(rows * free)
        ranks = [r * s for r, s in zip(self.ranks, x.ranks, strict=True)]
        return Working(kernels, cores, shape, ranks, self.exponent + x.exponent)


@_equation("EQ-TEN-ALS-001")
def extended(
    acting: Acting,
    k: int,
    interface: Block,
    ket: Block,
    bra: Block,
    mirrored: bool = False,
) -> tuple[Block, int]:
    """Return the interface of ``y'A x`` one core further.

    Args:
        acting: The matrix.
        k: The core that is contracted.
        interface: Block ``(ket, operator, bra)`` at the bond behind the core.
        ket: Core of ``x`` with the size of its new bond as the number of rows.
        bra: Core of ``y`` in the same form.
        mirrored: Whether the sweep goes from the left to the right. Then both cores
            are given with their outer indices exchanged.

    Returns:
        The block at the bond in front of the core, and the power of two that was
        taken out.

    References:
        [EQ-TEN-ALS-001]. The sum runs over one core of each train.

    """
    kernels = acting.kernels
    block = _through_core(acting, k, interface, ket, mirrored)
    before, _ = kernels.size(ket)
    _, columns = kernels.size(bra)
    size, _ = kernels.size(block)
    # (before * operator', m * bra) x (m * bra, bra')
    block = kernels.product(kernels.folded(block, size // columns), kernels.turned(bra))
    return balanced(kernels, kernels.folded(block, before))


@_equation("EQ-TEN-ALS-001")
def _through_core(
    acting: Acting, k: int, interface: Block, ket: Block, mirrored: bool
) -> Block:
    """Return ``(before, operator', m, bra)`` as a single column.

    References:
        [EQ-TEN-ALS-001]. The core of ``x`` and the one of the matrix are summed.

    """
    kernels = acting.kernels
    before, _ = kernels.size(ket)
    n = acting.columns[k]
    block = kernels.product(kernels.folded(ket, before * n), interface)
    return summed_core(acting, k, block, before, mirrored)


@_equation("EQ-TEN-ALS-001")
def summed_core(
    acting: Acting, k: int, block: Block, free: int, mirrored: bool
) -> Block:
    """Return ``(free, operator', m, rest)`` for a block ``(free, n, operator, rest)``.

    The result has one column.

    References:
        [EQ-TEN-ALS-001]. One core of the matrix is summed.

    """
    kernels = acting.kernels
    n = acting.columns[k]
    behind = acting.ranks[k] if mirrored else acting.ranks[k + 1]
    before = acting.ranks[k + 1] if mirrored else acting.ranks[k]
    # (n * operator, rest * free) becomes (operator' * m, rest * free).
    block = kernels.turned(kernels.folded(block, free))
    block = kernels.through(acting.link(k, mirrored), kernels.folded(block, n * behind))
    rest = kernels.size(block)[1] // free
    block = kernels.turned(kernels.folded(block, before * acting.rows[k] * rest))
    return kernels.folded(block, free * before * acting.rows[k] * rest)


@_equation("EQ-TEN-ALS-001")
def extended_side(
    kernels: Kernels, side: Block, b: Block, bra: Block
) -> tuple[Block, int]:
    """Return the interface ``(b, bra)`` of ``y'b`` one core further.

    References:
        [EQ-TEN-ALS-001]. The sum runs over one core of each train.

    """
    before, columns = kernels.size(b)
    behind, _ = kernels.size(side)
    block = kernels.product(kernels.folded(b, before * columns // behind), side)
    block = kernels.product(kernels.folded(block, before), kernels.turned(bra))
    return balanced(kernels, block)


@_equation("EQ-TEN-ALS-001")
def facing(kernels: Kernels, interface: Block, bra: int) -> Block:
    """Return an interface from the left with ``bra`` rows.

    The rows of the result are the index of ``y``; its columns are ``(ket,
    operator)``, or the index of ``b``.

    References:
        [EQ-TEN-ALS-001]. No equation is evaluated.

    """
    rows, columns = kernels.size(interface)
    return kernels.turned(kernels.folded(interface, rows * columns // bra))


@_equation("EQ-TEN-ALS-001")
def local_product(
    acting: Acting,
    positions: Sequence[int],
    left: Block,
    right: Block,
    x: Block,
    mirrored: bool = False,
) -> Block:
    """Return the product of a projected matrix and a core.

    Args:
        acting: The matrix.
        positions: The neighbouring cores between the two interfaces.
        left: Interface at the left bond in the form of :func:`facing`.
        right: Interface ``(ket, operator, bra)`` at the right bond.
        x: The core, or the product of neighbouring cores, with the size of its
            left bond as the number of rows.
        mirrored: Whether the trains are given from the right to the left.

    Returns:
        The product, with the left size of ``y`` as the number of rows.

    References:
        [EQ-TEN-ALS-001]. The contraction goes from the right to the left.

    """
    kernels = acting.kernels
    before, columns = kernels.size(x)
    behind, _ = kernels.size(right)
    block = kernels.product(kernels.folded(x, before * columns // behind), right)
    free = before * columns // behind
    for k in reversed(positions):
        free //= acting.columns[k]
        block = summed_core(acting, k, block, free, mirrored)
    return kernels.product(left, kernels.folded(block, kernels.size(left)[1]))


@_equation("EQ-TEN-ALS-001")
def local_side(
    kernels: Kernels, left: Block, cores: Sequence[Block], right: Block
) -> Block:
    """Return the projection of a right-hand side on the bases of two bonds.

    Args:
        kernels: The implementation of the blocks.
        left: Interface ``y'b`` at the left bond in the form of :func:`facing`.
        cores: The cores of ``b`` between the bonds.
        right: Interface ``(b, bra)`` at the right bond.

    References:
        [EQ-TEN-ALS-001]. The contraction goes from the right to the left.

    """
    block = right
    for core in reversed(cores):
        before, columns = kernels.size(core)
        behind, _ = kernels.size(block)
        block = kernels.product(kernels.folded(core, before * columns // behind), block)
        block = kernels.folded(block, before)
    return kernels.product(left, block)
