"""Decompositions of a full table: Tucker and canonical form.

Two other ways to compress a table that is known completely. The Tucker form keeps
the directions of every index that matter and a small table between them
([EQ-TEN-TUCKER-001]); it is the counterpart of principal components for more than
two indices. The canonical form writes the table as a sum of products of vectors
([EQ-TEN-CP-001]); under mild conditions it is unique, so that its terms can have a
meaning of their own.

Main entry points:
    ``tucker_decomposition``: orthonormal factors, small table, error.
    ``canonical_decomposition``: a sum of rank-one terms.

Assumptions:
    The whole table fits into memory.

Common pitfalls:
    - The best canonical approximation of a given rank need not exist. Terms that
      grow and cancel each other are the sign of that; ``condition`` shows it.

References:
    [EQ-TEN-TUCKER-001], [EQ-TEN-CP-001], [REF-DELATHAUWER-ETAL-2000],
    [REF-KOLDA-BADER-2009].

"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.linalg.svd import pseudo_inverse
from uncertis.numerics.tensor._kernels import active_kernels
from uncertis.numerics.tensor._sweeps import balanced, split
from uncertis.numerics.tensor.train import (
    TensorTrain,
    Truncation,
    _flattened,
    decomposed,
)

__all__ = [
    "train_decomposition",
    "CanonicalForm",
    "TuckerForm",
    "canonical_decomposition",
    "tucker_decomposition",
]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


@_equation("EQ-TEN-TUCKER-001")
def _unfolded(shape: list[int], flat: list[float], axis: int) -> list[list[float]]:
    """Return the table as a matrix with one index as the rows.

    The columns run through the other indices in their order.

    References:
        [EQ-TEN-TUCKER-001]. The entries are only arranged anew.

    """
    after = math.prod(shape[axis + 1 :])
    n = shape[axis]
    rows: list[list[float]] = [[] for _ in range(n)]
    for start in range(0, len(flat), after):
        rows[(start // after) % n].extend(flat[start : start + after])
    return rows


@_equation("EQ-TEN-TUCKER-001")
def _folded(shape: list[int], rows: list[list[float]], axis: int) -> list[float]:
    """Return the entries in their order from the matrix of one index.

    References:
        [EQ-TEN-TUCKER-001]. The inverse of the unfolding.

    """
    after = math.prod(shape[axis + 1 :])
    before = math.prod(shape[:axis])
    flat: list[float] = []
    for block in range(before):
        for row in rows:
            flat += row[block * after : (block + 1) * after]
    return flat


@_equation("EQ-TEN-TUCKER-001")
def _nested(shape: list[int], flat: list[float]) -> Any:
    """Return entries as nested tuples.

    References:
        [EQ-TEN-TUCKER-001]. No equation is evaluated.

    """
    level: list[Any] = list(flat)
    for n in reversed(shape[1:]):
        level = [tuple(level[k : k + n]) for k in range(0, len(level), n)]
    return tuple(level)


@dataclass(frozen=True, slots=True)
class TuckerForm:
    """A small table with one orthonormal factor per index.

    Attributes:
        core: The small table as nested tuples.
        factors: For every index a matrix with orthonormal columns.
        spectra: Singular values of every unfolding, including the dropped ones.
        error: Frobenius norm of the difference, relative to the table.

    References:
        [EQ-TEN-TUCKER-001], [REF-DELATHAUWER-ETAL-2000].

    """

    core: Any = field(repr=False)
    factors: tuple[Matrix, ...] = field(repr=False)
    spectra: tuple[Vector, ...] = field(repr=False)
    error: float

    @property
    @_equation("EQ-TEN-TUCKER-001")
    def ranks(self) -> tuple[int, ...]:
        """Return the lengths of the small table.

        References:
            [EQ-TEN-TUCKER-001]. No equation is evaluated.

        """
        return tuple(len(f[0]) for f in self.factors)

    @_equation("EQ-TEN-TUCKER-001")
    def to_array(self) -> Any:
        """Return the approximated table as nested tuples.

        References:
            [EQ-TEN-TUCKER-001]. The small table is multiplied by all factors.

        """
        shape, flat = _flattened(self.core)
        for axis, factor in enumerate(self.factors):
            rows = _unfolded(shape, flat, axis)
            columns = list(zip(*rows, strict=True))
            fresh = [[sum(map(mul, line, c)) for c in columns] for line in factor]
            shape[axis] = len(factor)
            flat = _folded(shape, fresh, axis)
        return _nested(shape, flat)


@_equation("EQ-TEN-TT-002")
@_source("REF-OSELEDETS-2011", where=None, relation="background")
def train_decomposition(
    array: Any, *, tolerance: float | None = 1e-12, max_rank: int | None = None
) -> Truncation:
    """Return the train of a complete table together with its error.

    Args:
        array: Nested sequences of numbers, or an object with a method ``tolist``.
        tolerance: Largest error relative to the Frobenius norm, or ``None``.
        max_rank: Largest rank, or ``None``.

    Returns:
        The report. ``ranks_before`` holds the largest ranks that a train of this
        shape can have.

    Raises:
        ValueError: If the nesting is not regular or an option has no meaning.

    Equation:
        [EQ-TEN-TT-002].

    References:
        [EQ-TEN-TT-002], [REF-OSELEDETS-2011].

    """
    return decomposed(array, tolerance, max_rank)


@_equation("EQ-TEN-TUCKER-001")
@_source("REF-DELATHAUWER-ETAL-2000", where=None, relation="background")
def tucker_decomposition(
    array: Any, *, tolerance: float = 1e-10, max_ranks: tuple[int, ...] | None = None
) -> TuckerForm:
    """Return the Tucker form of a table by successive truncation.

    Args:
        array: Nested sequences of numbers.
        tolerance: Largest error relative to the Frobenius norm.
        max_ranks: Largest length of every index of the small table.

    Returns:
        The decomposition.

    Raises:
        ValueError: If the nesting is not regular or the ranks do not fit.

    Equation:
        [EQ-TEN-TUCKER-001].

    References:
        [EQ-TEN-TUCKER-001], [REF-DELATHAUWER-ETAL-2000].

    """
    shape, flat = _flattened(array)
    d = len(shape)
    if max_ranks is not None and (len(max_ranks) != d or min(max_ranks) < 1):
        raise ValueError("max_ranks needs one positive number per index")
    kernels = active_kernels()
    block, exponent = balanced(kernels, kernels.matrix(flat, 1))
    flat, whole = kernels.numbers(block), kernels.norm(block)
    left, lost = tolerance * tolerance, 0.0
    factors, spectra = [], []
    for axis in range(d):
        rows = _unfolded(shape, flat, axis)
        table = kernels.matrix([v for row in rows for v in row], shape[axis])
        limit = None if max_ranks is None else max_ranks[axis]
        # What an index leaves of the allowed error goes to the next ones.
        u, carry, values, _, loss = split(
            kernels, table, whole or 1.0, left / (d - axis), limit
        )
        lost += loss
        left = max(0.0, left - loss)
        keep, numbers = kernels.size(carry)[0], kernels.numbers(u)
        factors.append(
            tuple(tuple(numbers[r * keep : (r + 1) * keep]) for r in range(shape[axis]))
        )
        spectra.append(tuple(math.ldexp(v * whole, exponent) for v in values))
        shape[axis] = keep
        numbers = kernels.numbers(carry)
        width = len(numbers) // keep
        flat = _folded(
            shape, [numbers[r * width : (r + 1) * width] for r in range(keep)], axis
        )
    return TuckerForm(
        core=_nested(shape, [math.ldexp(v, exponent) for v in flat]),
        factors=tuple(factors),
        spectra=tuple(spectra),
        error=math.sqrt(lost),
    )


@dataclass(frozen=True, slots=True)
class CanonicalForm:
    """A sum of products of vectors.

    Attributes:
        weights: Size of every term, in descending order.
        factors: For every index a matrix whose columns are unit vectors, one per
            term.
        error: Frobenius norm of the difference, relative to the table.
        iterations: Sweeps of the best run.
        condition: Sum of the sizes of the terms relative to the size of the
            table. A large value means that terms cancel.

    References:
        [EQ-TEN-CP-001], [REF-KOLDA-BADER-2009].

    """

    weights: Vector
    factors: tuple[Matrix, ...] = field(repr=False)
    error: float
    iterations: int
    condition: float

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
@_source("REF-KOLDA-BADER-2009", where=None, relation="background")
def canonical_decomposition(
    array: Any,
    rank: int,
    *,
    starts: int = 4,
    tolerance: float = 1e-10,
    max_iterations: int = 500,
    seed: int = 0,
) -> CanonicalForm:
    """Fit a sum of ``rank`` products of vectors by alternating least squares.

    Args:
        array: Nested sequences of numbers with at least two indices.
        rank: Number of terms.
        starts: Number of random starts; the best result is returned.
        tolerance: A run ends when the relative error changes less than this.
        max_iterations: Largest number of sweeps of a run.
        seed: Seed of the starts.

    Returns:
        The decomposition with the smallest error.

    Raises:
        ValueError: If the nesting is not regular or an argument is out of range.

    Equation:
        [EQ-TEN-CP-001].

    References:
        [EQ-TEN-CP-001], [REF-KOLDA-BADER-2009].

    """
    shape, flat = _flattened(array)
    d, r = len(shape), integer_at_least(rank, "rank")
    if d < 2:
        raise ValueError("array needs at least two indices")
    integer_at_least(starts, "starts")
    whole = math.sqrt(math.fsum(v * v for v in flat))
    if whole == 0.0:
        raise ValueError("the table is zero")
    unfolded = [_unfolded(shape, flat, axis) for axis in range(d)]
    draw = random.Random(seed)
    best: CanonicalForm | None = None
    for _ in range(starts):
        factors = [
            [[draw.gauss(0.0, 1.0) for _ in range(r)] for _ in range(n)] for n in shape
        ]
        weights = [1.0] * r
        error = math.inf
        used = 0
        for sweep in range(1, integer_at_least(max_iterations, "max_iterations") + 1):
            for axis in range(d):
                others = [factors[k] for k in range(d) if k != axis]
                # Products of the entries of the other factors, column by column.
                table = [[1.0] * r]
                for factor in others:
                    table = [list(map(mul, a, b)) for a in table for b in factor]
                gram = [[1.0] * r for _ in range(r)]
                for factor in others:
                    columns = list(zip(*factor, strict=True))
                    gram = [
                        [
                            gram[i][j] * sum(map(mul, columns[i], columns[j]))
                            for j in range(r)
                        ]
                        for i in range(r)
                    ]
                inverse = pseudo_inverse(tuple(map(tuple, gram)))
                turned = list(zip(*table, strict=True))
                right = [
                    [sum(map(mul, row, c)) for c in turned] for row in unfolded[axis]
                ]
                fresh = [[sum(map(mul, row, c)) for c in inverse] for row in right]
                weights = [
                    math.sqrt(math.fsum(row[j] ** 2 for row in fresh)) or 1.0
                    for j in range(r)
                ]
                factors[axis] = [
                    [v / w for v, w in zip(row, weights, strict=True)] for row in fresh
                ]
            # The last least-squares step gives the scalar product directly.
            inner = math.fsum(
                a * w * b
                for row, line in zip(right, factors[-1], strict=True)
                for a, w, b in zip(row, weights, line, strict=True)
            )
            gram = [
                [
                    gram[i][j] * math.fsum(line[i] * line[j] for line in factors[-1])
                    for j in range(r)
                ]
                for i in range(r)
            ]
            square = math.fsum(
                weights[i] * weights[j] * gram[i][j] for i in range(r) for j in range(r)
            )
            fresh_error = math.sqrt(max(0.0, whole**2 - 2.0 * inner + square)) / whole
            used = sweep
            done = abs(error - fresh_error) <= tolerance
            error = fresh_error
            if done:
                break
        if best is None or error < best.error:
            order = sorted(range(r), key=lambda j: -weights[j])
            best = CanonicalForm(
                weights=tuple(weights[j] for j in order),
                factors=tuple(
                    tuple(tuple(row[j] for j in order) for row in factor)
                    for factor in factors
                ),
                error=error,
                iterations=used,
                condition=math.fsum(weights) / whole,
            )
    assert best is not None
    return best
