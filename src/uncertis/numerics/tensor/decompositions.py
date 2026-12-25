"""Decompositions of a full table: train, Tucker and canonical form.

Three ways to compress a table that is known completely. The train is found by a
singular value decomposition at every bond, or by products with random vectors when
the ranks are much smaller than the table ([EQ-TEN-RND-001]). The Tucker form keeps
the directions of every index that matter and a small table between them
([EQ-TEN-TUCKER-001]); it is the counterpart of principal components for more than
two indices. The canonical form writes the table as a sum of products of vectors
([EQ-TEN-CP-001]); under mild conditions it is unique, so that its terms can have a
meaning of their own. With nonnegative factors ([EQ-TEN-CP-002]) the terms are parts
that add up and never cancel.

Main entry points:
    ``train_decomposition``: a tensor train with its error.
    ``tucker_decomposition``: orthonormal factors, small table, error.
    ``canonical_decomposition``: a sum of rank-one terms.

Assumptions:
    The whole table fits into memory.

Common pitfalls:
    - The best canonical approximation of a given rank need not exist. Terms that
      grow and cancel each other are the sign of that; ``condition`` shows it.
    - ``converged`` of an iterative form means that the error does not fall any more,
      not that it is small.

References:
    [EQ-TEN-TT-002], [EQ-TEN-RND-001], [EQ-TEN-TUCKER-001], [EQ-TEN-CP-001],
    [EQ-TEN-CP-002], [REF-DELATHAUWER-ETAL-2000], [REF-KOLDA-BADER-2009].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    integer_at_least,
    integer_seed,
    non_negative_real,
    seeded_generator,
)
from uncertis.numerics.linalg.svd import pseudo_inverse
from uncertis.numerics.tensor._kernels import Block, Kernels, active_kernels
from uncertis.numerics.tensor._sweeps import (
    balanced,
    split,
)
from uncertis.numerics.tensor.train import (
    TensorTrain,
    Truncation,
    _flattened,
    decomposed,
)

__all__ = [
    "CanonicalForm",
    "TuckerForm",
    "canonical_decomposition",
    "train_decomposition",
    "tucker_decomposition",
]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


@_equation("EQ-TEN-TUCKER-001")
def _unfolded(kernels: Kernels, flat: Block, shape: Sequence[int], axis: int) -> Block:
    """Return the table as a matrix with one index as the rows.

    The columns run through the other indices in their order.

    References:
        [EQ-TEN-TUCKER-001]. The entries are only arranged anew.

    """
    before, after = math.prod(shape[:axis]), math.prod(shape[axis + 1 :])
    moved = kernels.exchanged(flat, 1, before, shape[axis], after)
    return kernels.folded(moved, shape[axis])


@_equation("EQ-TEN-TUCKER-001")
def _folded(kernels: Kernels, rows: Block, shape: Sequence[int], axis: int) -> Block:
    """Return the entries in their order from the matrix of one index.

    References:
        [EQ-TEN-TUCKER-001]. The inverse of the unfolding.

    """
    before, after = math.prod(shape[:axis]), math.prod(shape[axis + 1 :])
    return kernels.folded(kernels.exchanged(rows, 1, shape[axis], before, after), 1)


@_equation("EQ-TEN-TUCKER-001")
def _nested(shape: Sequence[int], flat: Sequence[float]) -> Any:
    """Return entries as nested tuples.

    References:
        [EQ-TEN-TUCKER-001]. No equation is evaluated.

    """
    level: list[Any] = list(flat)
    for n in reversed(shape[1:]):
        level = [tuple(level[k : k + n]) for k in range(0, len(level), n)]
    return tuple(level)


@_equation("EQ-TEN-TUCKER-001")
def _matrix(kernels: Kernels, block: Block) -> Matrix:
    """Return a block as nested tuples.

    References:
        [EQ-TEN-TUCKER-001]. No equation is evaluated.

    """
    rows, columns = kernels.size(block)
    numbers = kernels.numbers(block)
    return tuple(tuple(numbers[r * columns : (r + 1) * columns]) for r in range(rows))


@_equation("EQ-TEN-TUCKER-001")
def _block(kernels: Kernels, matrix: Matrix) -> Block:
    """Return nested tuples as a block.

    References:
        [EQ-TEN-TUCKER-001]. No equation is evaluated.

    """
    return kernels.matrix([v for row in matrix for v in row], len(matrix))


@_equation("EQ-TEN-TT-002")
@_equation("EQ-TEN-RND-001")
@_source("REF-OSELEDETS-2011", where=None, relation="background")
@_source("REF-HALKO-MARTINSSON-TROPP-2011", where=None, relation="background")
def train_decomposition(
    array: Any,
    *,
    tolerance: float | None = 1e-12,
    max_rank: int | None = None,
    method: str = "svd",
    seed: int = 0,
) -> Truncation:
    """Return the train of a complete table together with its error.

    Args:
        array: Nested sequences of numbers, or an object with a method ``tolist``.
        tolerance: Largest error relative to the Frobenius norm, or ``None``.
        max_rank: Largest rank, or ``None``.
        method: ``"svd"`` gives the smallest ranks that this algorithm can prove.
            ``"randomized"`` multiplies every unfolding with a few random vectors
            first. It is faster when the ranks are small compared with the table, and
            its error is known just as well; the ranks can be a little larger.
        seed: Seed of the random vectors.

    Returns:
        The report. ``ranks_before`` holds the largest ranks that a train of this
        shape can have. With random vectors the singular values are those of the part
        of the table that the vectors have found.

    Raises:
        ValueError: If the nesting is not regular or an option has no meaning.

    Equation:
        [EQ-TEN-TT-002], [EQ-TEN-RND-001].

    References:
        [EQ-TEN-TT-002], [EQ-TEN-RND-001], [REF-OSELEDETS-2011],
        [REF-HALKO-MARTINSSON-TROPP-2011].

    """
    integer_seed(seed)
    if method not in ("svd", "randomized"):
        raise ValueError('method must be "svd" or "randomized"')
    if method == "randomized" and tolerance is None and max_rank is None:
        raise ValueError("random vectors need a tolerance or a rank")
    rng = seeded_generator(seed) if method == "randomized" else None
    return decomposed(array, tolerance, max_rank, rng)


@dataclass(frozen=True, slots=True)
class TuckerForm:
    """A small table with one orthonormal factor per index.

    Attributes:
        core: The small table as nested tuples.
        factors: For every index a matrix with orthonormal columns.
        spectra: Singular values of every unfolding, including the dropped ones, of
            the first pass.
        error: Frobenius norm of the difference, relative to the table.
        tolerance: The relative error that was allowed.
        limited: Indices whose limit dropped more than the tolerance allows.
        iterations: Passes that improved the factors for fixed lengths.

    References:
        [EQ-TEN-TUCKER-001], [REF-DELATHAUWER-ETAL-2000].

    """

    core: Any = field(repr=False)
    factors: tuple[Matrix, ...] = field(repr=False)
    spectra: tuple[Vector, ...] = field(repr=False)
    error: float
    tolerance: float = 0.0
    limited: tuple[int, ...] = ()
    iterations: int = 0

    @property
    @_equation("EQ-TEN-TUCKER-001")
    def met(self) -> bool:
        """Return whether the error is within the tolerance.

        References:
            [EQ-TEN-TUCKER-001]. The error is compared with the tolerance.

        """
        return self.error <= self.tolerance

    @property
    @_equation("EQ-TEN-TUCKER-001")
    def ranks(self) -> tuple[int, ...]:
        """Return the lengths of the small table.

        References:
            [EQ-TEN-TUCKER-001]. No equation is evaluated.

        """
        return tuple(len(f[0]) for f in self.factors)

    @property
    @_equation("EQ-TEN-TUCKER-001")
    def stored_numbers(self) -> int:
        """Return the number of stored entries.

        References:
            [EQ-TEN-TUCKER-001]. The small table and all factors.

        """
        ranks = self.ranks
        return math.prod(ranks) + sum(
            len(f) * r for f, r in zip(self.factors, ranks, strict=True)
        )

    @_equation("EQ-TEN-TUCKER-001")
    def to_array(self) -> Any:
        """Return the approximated table as nested tuples.

        References:
            [EQ-TEN-TUCKER-001]. The small table is multiplied by all factors.

        """
        kernels = active_kernels()
        shape, flat = _flattened(self.core)
        block = kernels.matrix(flat, 1)
        for axis, factor in enumerate(self.factors):
            rows = _unfolded(kernels, block, shape, axis)
            rows = kernels.product(_block(kernels, factor), rows)
            shape[axis] = len(factor)
            block = _folded(kernels, rows, shape, axis)
        return _nested(shape, kernels.numbers(block))


@_equation("EQ-TEN-TUCKER-001")
@_source("REF-DELATHAUWER-ETAL-2000", where=None, relation="background")
@_source("REF-DELATHAUWER-ETAL-2000B", where=None, relation="background")
def tucker_decomposition(
    array: Any,
    *,
    tolerance: float = 1e-10,
    max_ranks: tuple[int, ...] | None = None,
    sweeps: int = 0,
) -> TuckerForm:
    """Return the Tucker form of a table.

    The first pass truncates one index after the other. Its squared error is at most
    ``d`` times the best one for the same lengths. Further passes choose the factor of
    one index anew while the others are fixed; the error never grows.

    Args:
        array: Nested sequences of numbers.
        tolerance: Largest error relative to the Frobenius norm.
        max_ranks: Largest length of every index of the small table.
        sweeps: Largest number of further passes. They matter only if the limits cut
            off something that is not small.

    Returns:
        The decomposition.

    Raises:
        ValueError: If the nesting is not regular or the ranks do not fit.

    Equation:
        [EQ-TEN-TUCKER-001].

    References:
        [EQ-TEN-TUCKER-001], [REF-DELATHAUWER-ETAL-2000],
        [REF-DELATHAUWER-ETAL-2000B].

    """
    shape, numbers = _flattened(array)
    d = len(shape)
    if max_ranks is not None and (len(max_ranks) != d or min(max_ranks) < 1):
        raise ValueError("max_ranks needs one positive number per index")
    integer_at_least(sweeps, "sweeps", 0)
    for limit in max_ranks or ():
        integer_at_least(limit, "max_ranks")
    kernels = active_kernels()
    table, exponent = balanced(kernels, kernels.matrix(numbers, 1))
    whole = kernels.norm(table) or 1.0
    left, lost = tolerance * tolerance, 0.0
    small, sizes = table, list(shape)
    factors: list[Block] = []
    spectra: list[Vector] = []
    limited: list[int] = []
    for axis in range(d):
        rows = _unfolded(kernels, small, sizes, axis)
        # What an index leaves of the allowed error goes to the next ones.
        u, carry, values, wanted, loss = split(
            kernels,
            rows,
            whole,
            left / (d - axis),
            None if max_ranks is None else max_ranks[axis],
        )
        lost += loss
        left = max(0.0, left - loss)
        sizes[axis] = kernels.size(carry)[0]
        if sizes[axis] < wanted:
            limited.append(axis)
        factors.append(u)
        spectra.append(tuple(math.ldexp(v * whole, exponent) for v in values))
        small = _folded(kernels, carry, sizes, axis)
    error, used = math.sqrt(lost), 0
    for _ in range(sweeps if error else 0):
        fresh, small = _improved(kernels, table, shape, factors, sizes)
        used += 1
        better = _tucker_error(kernels, table, shape, fresh, small, sizes) / whole
        gain, factors = error - better, fresh
        error = min(error, better)
        if gain <= 1e-9 * error:
            break
    return TuckerForm(
        core=_nested(sizes, [math.ldexp(v, exponent) for v in kernels.numbers(small)]),
        factors=tuple(_matrix(kernels, u) for u in factors),
        spectra=tuple(spectra),
        error=error,
        tolerance=tolerance,
        limited=tuple(limited),
        iterations=used,
    )


@_equation("EQ-TEN-TUCKER-001")
@_source("REF-DELATHAUWER-ETAL-2000B", where=None, relation="background")
def _improved(
    kernels: Kernels,
    table: Block,
    shape: Sequence[int],
    factors: Sequence[Block],
    sizes: Sequence[int],
) -> tuple[list[Block], Block]:
    """Return better factors after one pass, and the small table for them.

    References:
        [EQ-TEN-TUCKER-001], [REF-DELATHAUWER-ETAL-2000B]. For fixed other factors the
        leading singular vectors of the projected table are the best factor.

    """
    fresh = list(factors)
    small = table
    for axis in range(len(shape)):
        small, lengths = table, list(shape)
        for k, u in enumerate(fresh):
            if k == axis:
                continue
            rows = _unfolded(kernels, small, lengths, k)
            rows = kernels.product(kernels.turned(u), rows)
            lengths[k] = kernels.size(rows)[0]
            small = _folded(kernels, rows, lengths, k)
        rows = _unfolded(kernels, small, lengths, axis)
        u, carry, _, _, _ = split(kernels, rows, 1.0, 0.0, sizes[axis])
        fresh[axis] = u
        lengths[axis] = kernels.size(carry)[0]
        small = _folded(kernels, carry, lengths, axis)
    return fresh, small


@_equation("EQ-TEN-TUCKER-001")
def _tucker_error(
    kernels: Kernels,
    table: Block,
    shape: Sequence[int],
    factors: Sequence[Block],
    small: Block,
    sizes: Sequence[int],
) -> float:
    """Return the distance of a Tucker form to the table.

    References:
        [EQ-TEN-TUCKER-001]. The difference is formed, so that small errors keep their
        digits.

    """
    lengths = list(sizes)
    for axis, u in enumerate(factors):
        rows = kernels.product(u, _unfolded(kernels, small, lengths, axis))
        lengths[axis] = shape[axis]
        small = _folded(kernels, rows, lengths, axis)
    return kernels.norm(kernels.combined(table, -1.0, small))


@dataclass(frozen=True, slots=True)
class CanonicalForm:
    """A sum of products of vectors.

    Attributes:
        weights: Size of every term, in descending order.
        factors: For every index a matrix whose columns are unit vectors, one per
            term.
        error: Frobenius norm of the difference, relative to the table. The difference
            is formed; no digits cancel.
        iterations: Sweeps of the best run.
        condition: Sum of the sizes of the terms relative to the size of the
            table. A large value means that terms cancel.
        converged: Whether the error of the best run had stopped falling.

    References:
        [EQ-TEN-CP-001], [REF-KOLDA-BADER-2009].

    """

    weights: Vector
    factors: tuple[Matrix, ...] = field(repr=False)
    error: float
    iterations: int
    condition: float
    converged: bool = True

    @_equation("EQ-TEN-CP-001")
    def to_train(self) -> TensorTrain:
        """Return the sum as a tensor train with diagonal matrices.

        References:
            [EQ-TEN-CP-001]. The rank is the number of terms.

        """
        count = len(self.weights)
        last = len(self.factors) - 1
        cores = []
        for k, factor in enumerate(self.factors):
            core: list[list[list[float]]] = []
            for row in factor:
                if last == 0:
                    core.append([[math.fsum(map(mul, self.weights, row))]])
                elif k == 0:
                    core.append([list(map(mul, self.weights, row))])
                elif k == last:
                    core.append([[v] for v in row])
                else:
                    core.append(
                        [
                            [row[a] if a == b else 0.0 for b in range(count)]
                            for a in range(count)
                        ]
                    )
            cores.append(core)
        return TensorTrain(cores)


@_equation("EQ-TEN-CP-001")
@_equation("EQ-TEN-CP-002")
@_source("REF-KOLDA-BADER-2009", where=None, relation="background")
@_source("REF-CICHOCKI-PHAN-2009", where=None, relation="background")
def canonical_decomposition(
    array: Any,
    rank: int,
    *,
    nonnegative: bool = False,
    starts: int = 4,
    tolerance: float = 1e-10,
    max_iterations: int = 500,
    seed: int = 0,
) -> CanonicalForm:
    """Fit a sum of ``rank`` products of vectors by alternating least squares.

    Args:
        array: Nested sequences of numbers with at least two indices.
        rank: Number of terms.
        nonnegative: Whether all factors must be nonnegative. The terms are then parts
            that add up. A table with negative entries keeps an error.
        starts: Number of random starts; the best result is returned.
        tolerance: A run ends when the relative error changes less than this.
        max_iterations: Largest number of sweeps of a run.
        seed: Seed of the starts.

    Returns:
        The decomposition with the smallest error.

    Raises:
        ValueError: If the nesting is not regular or an argument is out of range.

    Equation:
        [EQ-TEN-CP-001], [EQ-TEN-CP-002].

    References:
        [EQ-TEN-CP-001], [EQ-TEN-CP-002], [REF-KOLDA-BADER-2009],
        [REF-CICHOCKI-PHAN-2009].

    """
    shape, numbers = _flattened(array)
    d, r = len(shape), integer_at_least(rank, "rank")
    if d < 2:
        raise ValueError("array needs at least two indices")
    integer_at_least(starts, "starts")
    non_negative_real(tolerance, "tolerance")
    integer_at_least(max_iterations, "max_iterations")
    kernels = active_kernels()
    flat, exponent = balanced(kernels, kernels.matrix(numbers, 1))
    whole = kernels.norm(flat)
    if whole == 0.0:
        raise ValueError("the table is zero")
    unfolded = [_unfolded(kernels, flat, shape, axis) for axis in range(d)]
    draw = seeded_generator(seed)
    best: CanonicalForm | None = None
    for _ in range(starts):
        found = _canonical_run(
            kernels, unfolded, whole, r, nonnegative, draw, tolerance, max_iterations
        )
        if best is None or found.error < best.error:
            best = found
    if best is None:  # pragma: no cover - starts is at least one
        raise RuntimeError("no run was made")
    return CanonicalForm(
        weights=tuple(math.ldexp(w, exponent) for w in best.weights),
        factors=best.factors,
        error=best.error,
        iterations=best.iterations,
        condition=best.condition,
        converged=best.converged,
    )


@_equation("EQ-TEN-CP-001")
@_equation("EQ-TEN-CP-002")
def _canonical_run(
    kernels: Kernels,
    unfolded: Sequence[Block],
    whole: float,
    r: int,
    nonnegative: bool,
    draw: random.Random,
    tolerance: float,
    max_iterations: int,
) -> CanonicalForm:
    """Return the result of one start.

    References:
        [EQ-TEN-CP-001], [EQ-TEN-CP-002].

    """
    d = len(unfolded)
    shape = [kernels.size(rows)[0] for rows in unfolded]
    factors: list[list[list[float]]] = [
        [[draw.gauss(0.0, 1.0) for _ in range(r)] for _ in range(n)] for n in shape
    ]
    if nonnegative:
        factors = [[[abs(v) for v in row] for row in factor] for factor in factors]
    weights = [1.0] * r
    error, used, settled = math.inf, 0, False
    for _ in range(max_iterations):
        used += 1
        gap = 0.0
        for axis in range(d):
            gram = _grams(factors, axis, r)
            table = _joint(kernels, factors, axis)
            # One row per value of the index, one column per term.
            right = _matrix(
                kernels, kernels.product(unfolded[axis], kernels.turned(table))
            )
            if nonnegative:
                start = [
                    [v * w for v, w in zip(row, weights, strict=True)]
                    for row in factors[axis]
                ]
                fresh = _nonnegative_factor(start, gram, right)
            else:
                inverse = pseudo_inverse(tuple(map(tuple, gram)))
                fresh = [[sum(map(mul, row, c)) for c in inverse] for row in right]
            weights = [math.hypot(*(row[j] for row in fresh)) for j in range(r)]
            factors[axis] = [
                [v / w if w else 0.0 for v, w in zip(row, weights, strict=True)]
                for row in fresh
            ]
            if axis == d - 1:
                # The difference is formed, so that small errors keep their digits.
                rows = kernels.product(_block(kernels, tuple(map(tuple, fresh))), table)
                rows = kernels.combined(unfolded[axis], -1.0, rows)
                gap = kernels.norm(rows) / whole
        settled = abs(error - gap) <= tolerance
        error = gap
        if settled:
            break
    order = sorted(range(r), key=lambda j: -weights[j])
    return CanonicalForm(
        weights=tuple(weights[j] for j in order),
        factors=tuple(
            tuple(tuple(row[j] for j in order) for row in factor) for factor in factors
        ),
        error=error,
        iterations=used,
        condition=math.fsum(weights) / whole,
        converged=settled,
    )


@_equation("EQ-TEN-CP-001")
def _joint(
    kernels: Kernels, factors: Sequence[Sequence[Sequence[float]]], axis: int
) -> Block:
    """Return the products of the entries of all other factors, one row per term.

    References:
        [EQ-TEN-CP-001]. The columns run through the other indices in their order.

    """
    found: Block | None = None
    for k, factor in enumerate(factors):
        if k == axis:
            continue
        block = kernels.turned(_block(kernels, tuple(map(tuple, factor))))
        found = block if found is None else kernels.faces(found, block)
    return found


@_equation("EQ-TEN-CP-001")
def _grams(
    factors: Sequence[Sequence[Sequence[float]]], axis: int, r: int
) -> list[list[float]]:
    """Return the product, entry by entry, of ``A'A`` for all other factors.

    References:
        [EQ-TEN-CP-001].

    """
    gram = [[1.0] * r for _ in range(r)]
    for k, factor in enumerate(factors):
        if k == axis:
            continue
        columns = list(zip(*factor, strict=True))
        gram = [
            [gram[i][j] * sum(map(mul, columns[i], columns[j])) for j in range(r)]
            for i in range(r)
        ]
    return gram


@_equation("EQ-TEN-CP-002")
@_source("REF-CICHOCKI-PHAN-2009", where=None, relation="background")
def _nonnegative_factor(
    start: list[list[float]], gram: list[list[float]], right: Matrix
) -> list[list[float]]:
    """Return the nonnegative factor with the smallest squared error.

    References:
        [EQ-TEN-CP-002], [REF-CICHOCKI-PHAN-2009]. Every column has a closed solution
        for fixed other columns; the columns are repeated until they settle.

    """
    r = len(gram)
    top = max(gram[j][j] for j in range(r)) or 1.0
    for row, goal in zip(start, right, strict=True):
        for _ in range(100):
            change = 0.0
            for j in range(r):
                if gram[j][j] <= 1e-14 * top:
                    row[j] = 0.0
                    continue
                slope = goal[j] - sum(map(mul, gram[j], row))
                fresh = max(0.0, row[j] + slope / gram[j][j])
                change = max(change, abs(fresh - row[j]))
                row[j] = fresh
            if change <= 1e-12 * (max(row) or 1.0):
                break
    return start
