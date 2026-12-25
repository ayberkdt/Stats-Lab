"""Sweeps over the cores of a train: orthogonal cores and truncation with its error.

A train is changed here into blocks of the active kernels, one matrix with ``before``
rows and ``n * after`` columns per core. The size of the whole table is kept apart as
a power of two, so that neither squares nor products of many cores leave the range
of the floats.

Main entry points:
    ``Working``: a train in blocks, with the sweeps as methods.
    ``kept_values``: how many singular values a remaining error allows to drop.

Assumptions:
    The numbers are finite.

Common pitfalls:
    - ``truncate`` needs orthonormal rows in all cores but the first one; the
      singular values of a bond are those of the whole table only then.

References:
    [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.tensor._kernels import Block, Kernels, exponent_of

__all__ = [
    "Working",
    "balanced",
    "kept_values",
    "split",
    "split_array",
    "split_sketched",
]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
# One matrix per value of the index.
Core = tuple[Matrix, ...]


@_equation("EQ-TEN-TT-002")
def balanced(kernels: Kernels, block: Block) -> tuple[Block, int]:
    """Return a block with entries of size one and the power of two taken out.

    Raises:
        OverflowError: If an entry is not finite.

    References:
        [EQ-TEN-TT-002]. A power of two changes no digit.

    """
    shift = exponent_of(kernels.largest(block))
    if -8 < shift < 8:
        return block, 0
    if shift < -1000:
        # Two factors, because 2^1074 is not a float.
        block, shift = kernels.scaled(block, 2.0**512), shift + 512
        block, more = balanced(kernels, block)
        return block, more - 512
    return kernels.scaled(block, math.ldexp(1.0, -shift)), shift


@_equation("EQ-TEN-TT-002")
def kept_values(
    values: Sequence[float], budget: float, limit: int | None
) -> tuple[int, int, float]:
    """Return how many singular values to keep, how many are needed, and the loss.

    Args:
        values: Singular values in descending order.
        budget: Largest sum of the squares of the dropped values.
        limit: Largest number to keep, or ``None``.

    Returns:
        The number that is kept, the number that the budget asks for, and the sum
        of the squares of all dropped values.

    References:
        [EQ-TEN-TT-002]. The smallest singular values are dropped.

    """
    keep, loss = len(values), 0.0
    while keep > 1 and loss + values[keep - 1] ** 2 <= budget:
        loss += values[keep - 1] ** 2
        keep -= 1
    wanted = keep
    if limit is not None and keep > limit:
        loss += math.fsum(v * v for v in values[limit:keep])
        keep = limit
    return keep, wanted, loss


class Working:
    """A train as blocks of the active kernels.

    Attributes:
        cores: One block per index with ``ranks[k]`` rows.
        shape: Length of every index.
        ranks: The sizes between the cores, with the two ones at the ends.
        exponent: The table is ``2^exponent`` times what the cores describe.

    References:
        [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

    """

    @_equation("EQ-TEN-TT-002")
    def __init__(
        self,
        kernels: Kernels,
        cores: list[Block],
        shape: Sequence[int],
        ranks: Sequence[int],
        exponent: int = 0,
    ) -> None:
        """Store the parts.

        References:
            [EQ-TEN-TT-002]. No equation is evaluated.

        """
        self.kernels = kernels
        self.cores = cores
        self.shape = list(shape)
        self.ranks = list(ranks)
        self.exponent = exponent

    @classmethod
    @_equation("EQ-TEN-TT-002")
    def of(cls, kernels: Kernels, cores: Sequence[Core]) -> Working:
        """Return the working form of nested cores.

        References:
            [EQ-TEN-TT-002]. No equation is evaluated.

        """
        blocks = []
        ranks = [1]
        exponent = 0
        for core in cores:
            before = ranks[-1]
            numbers = [v for a in range(before) for m in core for v in m[a]]
            block, shift = balanced(kernels, kernels.matrix(numbers, before))
            exponent += shift
            blocks.append(block)
            ranks.append(len(core[0][0]))
        return cls(kernels, blocks, [len(core) for core in cores], ranks, exponent)

    @_equation("EQ-TEN-TT-002")
    def copy(self) -> Working:
        """Return a train that can be changed without changing this one.

        References:
            [EQ-TEN-TT-002]. No equation is evaluated.

        """
        return Working(
            self.kernels, list(self.cores), self.shape, self.ranks, self.exponent
        )

    @_equation("EQ-TEN-TT-002")
    def nested(self) -> list[Core]:
        """Return the cores as nested tuples, the scale in the first one.

        Raises:
            OverflowError: If a number is too large for a float.

        References:
            [EQ-TEN-TT-002]. No equation is evaluated.

        """
        found = []
        for k, block in enumerate(self.cores):
            n, before, after = self.shape[k], self.ranks[k], self.ranks[k + 1]
            numbers = self.kernels.numbers(block)
            if k == 0 and self.exponent:
                numbers = [math.ldexp(v, self.exponent) for v in numbers]
            width = n * after
            found.append(
                tuple(
                    tuple(
                        tuple(
                            numbers[a * width + i * after : a * width + (i + 1) * after]
                        )
                        for a in range(before)
                    )
                    for i in range(n)
                )
            )
        return found

    @_equation("EQ-TEN-TT-002")
    @_equation("EQ-TEN-TT-001")
    def minus(self, other: Working) -> Working:
        """Return the difference of two trains; the ranks are added.

        References:
            [EQ-TEN-TT-001]. The cores form blocks on the diagonal.

        """
        kernels, d = self.kernels, len(self.cores)
        shift = other.exponent - self.exponent
        if shift > 0:
            # The larger scale is the common one, so that nothing overflows.
            first, second, exponent = math.ldexp(1.0, -shift), -1.0, other.exponent
        else:
            first, second, exponent = 1.0, -math.ldexp(1.0, shift), self.exponent
        a, b = list(self.cores), list(other.cores)
        a[0] = kernels.scaled(a[0], first)
        b[0] = kernels.scaled(b[0], second)
        if d == 1:
            total = kernels.combined(a[0], 1.0, b[0])
            return Working(kernels, [total], self.shape, [1, 1], exponent)
        cores = []
        for k, n in enumerate(self.shape):
            r, s = self.ranks[k], other.ranks[k]
            upper, lower = kernels.folded(a[k], r * n), kernels.folded(b[k], s * n)
            if k == 0:
                cores.append(kernels.folded(kernels.beside(upper, lower), 1))
                continue
            if k < d - 1:
                columns = kernels.size(upper)[1], kernels.size(lower)[1]
                upper = kernels.beside(upper, kernels.zeros(r * n, columns[1]))
                lower = kernels.beside(kernels.zeros(s * n, columns[0]), lower)
            cores.append(kernels.folded(kernels.above(upper, lower), r + s))
        inner = [
            r + s for r, s in zip(self.ranks[1:-1], other.ranks[1:-1], strict=True)
        ]
        return Working(kernels, cores, self.shape, [1, *inner, 1], exponent)

    @_equation("EQ-TEN-TT-002")
    def _pass_left(self, k: int, factor: Block) -> None:
        """Multiply a factor into the core to the left.

        References:
            [EQ-TEN-TT-002]. The table does not change.

        """
        kernels = self.kernels
        block = kernels.folded(self.cores[k - 1], self.ranks[k - 1] * self.shape[k - 1])
        block = kernels.product(block, factor)
        block, shift = balanced(kernels, kernels.folded(block, self.ranks[k - 1]))
        self.cores[k - 1] = block
        self.exponent += shift

    @_equation("EQ-TEN-TT-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def orthogonal_rows(self, stop: int = 0) -> None:
        """Give all cores behind the position ``stop`` orthonormal rows.

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011]. The triangular factors move to
            the left.

        """
        kernels = self.kernels
        for k in range(len(self.cores) - 1, stop, -1):
            q, r = kernels.qr(kernels.turned(self.cores[k]))
            self.cores[k] = kernels.turned(q)
            self._pass_left(k, kernels.turned(r))
            self.ranks[k] = kernels.size(q)[1]

    @_equation("EQ-TEN-TT-002")
    def norm(self) -> float:
        """Return the norm of the table; the cores are made orthogonal.

        Raises:
            OverflowError: If it is too large for a float.

        References:
            [EQ-TEN-TT-002]. The norm of the first core.

        """
        self.orthogonal_rows()
        return math.ldexp(self.size(), self.exponent)

    @_equation("EQ-TEN-TT-002")
    def size(self) -> float:
        """Return the norm of the first core, without the power of two.

        References:
            [EQ-TEN-TT-002]. It is the norm of the table when the others have
            orthonormal rows.

        """
        return self.kernels.norm(self.cores[0])

    @_equation("EQ-TEN-TT-002")
    @_source("REF-OSELEDETS-2011", where=None, relation="background")
    def truncate(
        self, relative: float | None, limit: int | Sequence[int] | None
    ) -> tuple[float, list[int], list[Vector]]:
        """Reduce the ranks from the left to the right.

        Args:
            relative: Allowed error relative to the norm, or ``None`` when only the
                rank limit counts.
            limit: Largest rank, one for every bond, or ``None``.

        Returns:
            The error relative to the norm, the bonds at which the limit dropped
            more than the tolerance allows, and the singular values of every bond
            relative to the norm.

        References:
            [EQ-TEN-TT-002], [REF-OSELEDETS-2011]. The errors of the bonds are
            orthogonal to each other, so that their squares add up. What a bond
            does not use is left to the next ones.

        """
        kernels, d = self.kernels, len(self.cores)
        whole = self.size()
        if not whole:
            for k in range(d):
                self.cores[k] = kernels.zeros(1, self.shape[k])
            self.ranks = [1] * (d + 1)
            return 0.0, [], [(0.0,)] * (d - 1)
        # Values far below the rounding errors are noise, not structure.
        left = 0.0 if relative is None else relative * relative
        lost = 0.0
        limited: list[int] = []
        spectra: list[Vector] = []
        for k in range(d - 1):
            block = kernels.folded(self.cores[k], self.ranks[k] * self.shape[k])
            most = limit if limit is None or isinstance(limit, int) else limit[k]
            u, carry, scaled, wanted, loss = split(
                kernels, block, whole, left / (d - 1 - k), most
            )
            keep = kernels.size(carry)[0]
            if keep < wanted:
                limited.append(k)
            lost += loss
            left = max(0.0, left - loss)
            spectra.append(scaled)
            self.cores[k] = kernels.folded(u, self.ranks[k])
            self.ranks[k + 1] = keep
            self.cores[k + 1] = kernels.product(carry, self.cores[k + 1])
        return math.sqrt(lost), limited, spectra


@_equation("EQ-TEN-TT-002")
def split(
    kernels: Kernels, block: Block, whole: float, budget: float, limit: int | None
) -> tuple[Block, Block, Vector, int, float]:
    """Return two factors of a matrix, the left one with orthonormal columns.

    Args:
        kernels: The implementation of the blocks.
        block: The matrix.
        whole: The norm that errors refer to.
        budget: Largest squared error relative to it.
        limit: Largest number of columns of the left factor, or ``None``.

    Returns:
        Both factors, the singular values relative to the norm, how many of them
        the budget asks for, and the squared relative error.

    References:
        [EQ-TEN-TT-002]. A truncated singular value decomposition.

    """
    u, values, v = kernels.svd(block)
    scaled = tuple(s / whole for s in values)
    keep, wanted, loss = kept_values(scaled, budget, limit)
    if keep < len(values):
        u = kernels.turned(kernels.first_rows(kernels.turned(u), keep))
        v = kernels.first_rows(v, keep)
    carry = kernels.turned(kernels.times_columns(kernels.turned(v), values[:keep]))
    return u, carry, scaled, wanted, loss


@_equation("EQ-TEN-RND-001")
@_source("REF-HALKO-MARTINSSON-TROPP-2011", where=None, relation="background")
def split_sketched(
    kernels: Kernels,
    block: Block,
    whole: float,
    budget: float,
    limit: int | None,
    rng: random.Random,
) -> tuple[Block, Block, Vector, int, float]:
    """Return the factors of :func:`split` from products with random vectors.

    Args:
        kernels: The implementation of the blocks.
        block: The matrix.
        whole: The norm that errors refer to.
        budget: Largest squared error relative to it.
        limit: Largest number of columns of the left factor, or ``None``.
        rng: Source of the random vectors.

    Returns:
        As for :func:`split`. The error is measured on the matrix, so that it does not
        depend on the luck of the draw. With a limit the number of columns that the
        budget asks for is known only as larger than the limit.

    References:
        [EQ-TEN-RND-001], [REF-HALKO-MARTINSSON-TROPP-2011]. The part of the matrix
        that is not found yet is kept, and its norm is the error.

    """
    rows, columns = kernels.size(block)
    full = min(rows, columns)
    goal = full if limit is None else min(full, limit + 8)
    rest = block
    basis: Block | None = None
    while True:
        count = 0 if basis is None else kernels.size(basis)[1]
        missing = (kernels.norm(rest) / whole) ** 2
        # Half of the budget is left for the truncation of what was found.
        if missing <= 0.5 * budget or count >= goal:
            break
        width = min(goal - count, max(8, count // 2))
        sample = kernels.product(rest, kernels.gaussian(rng, columns, width))
        if basis is not None:
            overlap = kernels.product(kernels.turned(basis), sample)
            sample = kernels.combined(sample, -1.0, kernels.product(basis, overlap))
        fresh, _ = kernels.qr(sample)
        if basis is not None:
            # A second pass; the sample can be almost in the old basis.
            overlap = kernels.product(kernels.turned(basis), fresh)
            fresh, _ = kernels.qr(
                kernels.combined(fresh, -1.0, kernels.product(basis, overlap))
            )
        part = kernels.product(kernels.turned(fresh), rest)
        rest = kernels.combined(rest, -1.0, kernels.product(fresh, part))
        basis = fresh if basis is None else kernels.beside(basis, fresh)
    if basis is None:
        # Nothing is needed for the tolerance; one row is kept.
        basis = kernels.matrix([float(r == 0) for r in range(rows)], rows)
        part = kernels.product(kernels.turned(basis), rest)
        rest = kernels.combined(rest, -1.0, kernels.product(basis, part))
        missing = (kernels.norm(rest) / whole) ** 2
    small = kernels.product(kernels.turned(basis), block)
    if count >= full:
        missing = 0.0
    u, carry, values, wanted, loss = split(
        kernels, small, whole, max(0.0, budget - missing), limit
    )
    if missing > 0.5 * budget and limit is not None:
        wanted = max(wanted, limit + 1)
    return kernels.product(basis, u), carry, values, wanted, loss + missing


@_equation("EQ-TEN-TT-002")
@_source("REF-OSELEDETS-2011", where=None, relation="background")
def split_array(
    kernels: Kernels,
    numbers: Sequence[float],
    shape: Sequence[int],
    relative: float | None,
    limit: int | None,
    rng: random.Random | None = None,
) -> tuple[Working, float, float, list[int], list[Vector]]:
    """Return a train for a complete table.

    Args:
        kernels: The implementation of the blocks.
        numbers: The entries, the last index running fastest.
        shape: Length of every index.
        relative: Allowed error relative to the norm, or ``None``.
        limit: Largest rank, or ``None``.
        rng: Source of random vectors, or ``None`` for complete singular value
            decompositions.

    Returns:
        The train, the norm of the table, and error, limited bonds and singular
        values as in :meth:`Working.truncate`.

    References:
        [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

    """
    d = len(shape)
    rest, exponent = balanced(kernels, kernels.matrix(numbers, shape[0]))
    whole = kernels.norm(rest)
    left = 0.0 if relative is None else relative * relative
    lost = 0.0
    limited: list[int] = []
    spectra: list[Vector] = []
    cores: list[Block] = []
    ranks = [1]
    for k in range(d - 1):
        rest = kernels.folded(rest, ranks[k] * shape[k])
        share = left / (d - 1 - k)
        if rng is None:
            u, rest, scaled, wanted, loss = split(
                kernels, rest, whole or 1.0, share, limit
            )
        else:
            u, rest, scaled, wanted, loss = split_sketched(
                kernels, rest, whole or 1.0, share, limit, rng
            )
        ranks.append(kernels.size(rest)[0])
        if ranks[-1] < wanted:
            limited.append(k)
        lost += loss
        left = max(0.0, left - loss)
        spectra.append(scaled)
        cores.append(kernels.folded(u, ranks[k]))
    cores.append(kernels.folded(rest, ranks[-1]))
    found = Working(kernels, cores, shape, [*ranks, 1], exponent)
    return found, whole, math.sqrt(lost), limited, spectra
